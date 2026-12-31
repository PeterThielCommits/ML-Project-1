from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from bikeshare.data import ForecastInput

SERVICE_ZONE = ZoneInfo("America/New_York")
SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    id TEXT PRIMARY KEY,
    model_version TEXT NOT NULL,
    service_date TEXT NOT NULL,
    hour INTEGER NOT NULL CHECK(hour BETWEEN 0 AND 23),
    features TEXT NOT NULL,
    forecast REAL NOT NULL,
    lower REAL NOT NULL,
    upper REAL NOT NULL,
    issued_at TEXT NOT NULL,
    UNIQUE(model_version, service_date, hour)
);
CREATE INDEX IF NOT EXISTS forecast_hour ON forecasts(service_date, hour);
CREATE TABLE IF NOT EXISTS outcomes (
    forecast_id TEXT PRIMARY KEY REFERENCES forecasts(id) ON DELETE CASCADE,
    rentals INTEGER NOT NULL CHECK(rentals >= 0),
    received_at TEXT NOT NULL
);
"""


class Conflict(ValueError):
    pass


@dataclass(frozen=True)
class Observation:
    features: ForecastInput
    forecast: float
    lower: float
    upper: float
    rentals: int | None


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("timezone-aware timestamp required")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def service_hour_start(day: date, hour: int) -> datetime:
    return datetime(day.year, day.month, day.day, hour, tzinfo=SERVICE_ZONE)


class Store:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    def ready(self) -> None:
        with self.connect() as conn:
            conn.execute("SELECT id FROM forecasts LIMIT 1").fetchone()

    def record_forecast(
        self,
        version: str,
        features: ForecastInput,
        quantiles: tuple[float, float, float],
        at: datetime,
    ) -> tuple[dict, bool]:
        prediction_id = str(uuid4())
        payload = features.model_dump_json()
        key = version, features.service_date.isoformat(), features.hour
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO forecasts (id, model_version, service_date, hour, features,
                   forecast, lower, upper, issued_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (model_version, service_date, hour) DO NOTHING""",
                (prediction_id, *key, payload, *quantiles, _timestamp(at)),
            )
            row = conn.execute(
                """SELECT id, model_version, features, forecast, lower, upper, issued_at
                   FROM forecasts WHERE model_version = ? AND service_date = ? AND hour = ?""",
                key,
            ).fetchone()
            if ForecastInput.model_validate_json(row["features"]) != features:
                raise Conflict("this model has a forecast for the hour with different inputs")
            response = dict(row)
            del response["features"]
        return response, response["id"] == prediction_id

    def record_outcome(self, forecast_id: str, rentals: int, at: datetime) -> bool:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            forecast = conn.execute(
                "SELECT service_date, hour FROM forecasts WHERE id = ?",
                (forecast_id,),
            ).fetchone()
            if forecast is None:
                raise KeyError(forecast_id)
            end = service_hour_start(
                date.fromisoformat(forecast["service_date"]),
                forecast["hour"],
            ) + timedelta(hours=1)
            if _timestamp(at) < _timestamp(end):
                raise Conflict("the target hour has not ended")
            row = conn.execute(
                "SELECT rentals FROM outcomes WHERE forecast_id = ?",
                (forecast_id,),
            ).fetchone()
            if row is not None:
                if row["rentals"] != rentals:
                    raise Conflict("a different outcome is already recorded")
                return False
            conflict = conn.execute(
                """SELECT 1 FROM forecasts f JOIN outcomes o ON o.forecast_id = f.id
                   WHERE f.service_date = ? AND f.hour = ? AND o.rentals <> ? LIMIT 1""",
                (forecast["service_date"], forecast["hour"], rentals),
            ).fetchone()
            if conflict is not None:
                raise Conflict("a different outcome already exists for this service hour")
            conn.execute(
                "INSERT INTO outcomes (forecast_id, rentals, received_at) VALUES (?, ?, ?)",
                (forecast_id, rentals, _timestamp(at)),
            )
        return True

    def observations(
        self,
        version: str | None,
        start: date,
        end: date,
        as_of: datetime,
    ) -> list[Observation]:
        """Return one on-time snapshot per hour, with outcomes visible at as_of."""
        cutoff = _timestamp(as_of)
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT f.features, f.forecast, f.lower, f.upper, o.rentals,
                          f.issued_at, f.service_date, f.hour
                   FROM forecasts f LEFT JOIN outcomes o
                   ON f.id = o.forecast_id AND o.received_at <= ?
                   WHERE f.service_date >= ? AND f.service_date < ?
                   AND f.issued_at <= ? AND (f.model_version = ? OR ? IS NULL)
                   ORDER BY f.service_date, f.hour, o.rentals IS NOT NULL DESC,
                            f.issued_at DESC, f.model_version""",
                (cutoff, start.isoformat(), end.isoformat(), cutoff, version, version),
            ).fetchall()
        selected = {}
        for row in rows:
            key = row["service_date"], row["hour"]
            target = service_hour_start(date.fromisoformat(key[0]), key[1])
            if key not in selected and row["issued_at"] <= _timestamp(target):
                selected[key] = Observation(
                    ForecastInput.model_validate_json(row["features"]),
                    row["forecast"],
                    row["lower"],
                    row["upper"],
                    row["rentals"],
                )
        return list(selected.values())
