from __future__ import annotations

import logging
import os
import secrets
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import APIKeyHeader
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict

from bikeshare.data import ForecastInput, RentalCount
from bikeshare.model import predict
from bikeshare.registry import Bundle, Registry
from bikeshare.store import Conflict, Store

LOG = logging.getLogger("uvicorn.error")
LABEL_KEY = APIKeyHeader(name="X-Label-Token", auto_error=False)


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rentals: RentalCount


class ForecastResponse(BaseModel):
    id: UUID
    model_version: str
    forecast: float
    lower: float
    upper: float
    issued_at: datetime


class OutcomeResponse(BaseModel):
    id: UUID
    rentals: RentalCount


class ActiveModel:
    def __init__(self, registry: Registry):
        self.registry = registry
        self.cached: Bundle | None = None
        self.lock = Lock()

    def load(self) -> Bundle:
        with self.lock:
            active = self.registry.active_version()
            if self.cached is None or self.cached.version != active:
                self.cached = self.registry.load(active)
            return self.cached


def create_app(
    registry_path: Path | None = None,
    database: Path | None = None,
    label_token: str | None = None,
) -> FastAPI:
    state = Path(os.getenv("BIKESHARE_STATE", "var"))
    registry = Registry(registry_path or Path(os.getenv("BIKESHARE_REGISTRY", state / "registry")))
    store = Store(database or state / "events.sqlite3")
    model = ActiveModel(registry)
    token = label_token if label_token is not None else os.getenv("BIKESHARE_LABEL_TOKEN")
    telemetry = CollectorRegistry()
    requests = Counter(
        "bikeshare_http_requests",
        "HTTP responses",
        ("route", "status"),
        registry=telemetry,
    )
    duration = Histogram(
        "bikeshare_http_duration_seconds",
        "HTTP duration",
        ("route",),
        registry=telemetry,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        store.initialize()
        yield

    app = FastAPI(title="Bikeshare Demand API", version="1.0.0", lifespan=lifespan)

    def active_bundle() -> Bundle:
        try:
            return model.load()
        except (OSError, ValueError, KeyError) as error:
            LOG.error("model_unavailable reason=%s", type(error).__name__)
            raise HTTPException(503, "active model unavailable") from error

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        start = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            if route != "/metrics":
                requests.labels(route, str(status)).inc()
                duration.labels(route).observe(perf_counter() - start)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz", responses={503: {"description": "Model or event store unavailable"}})
    def readiness() -> dict[str, str]:
        bundle = active_bundle()
        try:
            store.ready()
        except sqlite3.Error as error:
            raise HTTPException(503, "event store unavailable") from error
        return {"status": "ready", "model_version": bundle.version}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        try:
            monitor_metrics = (store.path.parent / "monitor.prom").read_bytes()
        except FileNotFoundError:
            monitor_metrics = b""
        return Response(
            generate_latest(telemetry) + monitor_metrics, media_type=CONTENT_TYPE_LATEST
        )

    @app.post(
        "/v1/forecasts",
        response_model=ForecastResponse,
        status_code=201,
        responses={
            200: {"model": ForecastResponse, "description": "Existing forecast"},
            409: {"description": "Forecast exists with different inputs"},
            503: {"description": "Model or event store unavailable"},
        },
    )
    def forecast(features: ForecastInput, response: Response) -> dict:
        bundle = active_bundle()
        estimate = float(predict(bundle.model, [features])[0])
        radius = bundle.evidence["interval"]["radius"]
        try:
            result, created = store.record_forecast(
                bundle.version,
                features,
                (estimate, max(0.0, estimate - radius), estimate + radius),
                datetime.now(UTC),
            )
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        except sqlite3.Error as error:
            LOG.error("forecast_write_failed reason=%s", type(error).__name__)
            raise HTTPException(503, "event store unavailable") from error
        response.status_code = 201 if created else 200
        return result

    @app.put(
        "/v1/forecasts/{forecast_id}/outcome",
        response_model=OutcomeResponse,
        status_code=201,
        responses={
            200: {"model": OutcomeResponse, "description": "Existing outcome"},
            401: {"description": "Collector token required"},
            404: {"description": "Forecast ID unknown"},
            409: {"description": "A different outcome already exists"},
            503: {"description": "Outcome collector or event store unavailable"},
        },
    )
    def outcome(
        forecast_id: UUID,
        payload: Outcome,
        response: Response,
        supplied: Annotated[str | None, Depends(LABEL_KEY)],
    ) -> dict:
        if not token:
            raise HTTPException(503, "outcome collection is disabled")
        if supplied is None or not secrets.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(401, "collector token required")
        try:
            created = store.record_outcome(str(forecast_id), payload.rentals, datetime.now(UTC))
        except KeyError as error:
            raise HTTPException(404, "forecast not found") from error
        except Conflict as error:
            raise HTTPException(409, str(error)) from error
        except sqlite3.Error as error:
            LOG.error("outcome_write_failed reason=%s", type(error).__name__)
            raise HTTPException(503, "event store unavailable") from error
        response.status_code = 201 if created else 200
        return {"id": forecast_id, "rentals": payload.rentals}

    return app
