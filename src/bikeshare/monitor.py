from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from prometheus_client import CollectorRegistry, Gauge, generate_latest

from bikeshare.data import atomic_write
from bikeshare.drift import drift_distances
from bikeshare.model import metrics, slice_metrics
from bikeshare.registry import Bundle, canonical_json
from bikeshare.store import SERVICE_ZONE, Observation, Store


@dataclass(frozen=True)
class MonitorPolicy:
    min_forecasts: int = 100
    min_labels: int = 100
    min_label_coverage: float = 0.75
    drift_threshold: float = 0.25
    quality_wape_floor: float = 0.28
    quality_wape_multiplier: float = 1.35
    maturity_hours: int = 24


def _window(
    observations: list[Observation],
    bundle: Bundle,
    policy: MonitorPolicy,
    start: date,
    end: date,
) -> dict:
    found = len(observations)
    labeled = [row for row in observations if row.rentals is not None]
    coverage = len(labeled) / found if found else 0.0
    drift = None
    if found >= policy.min_forecasts:
        drift = drift_distances(
            bundle.evidence["drift"],
            [row.features for row in observations],
            np.asarray([row.forecast for row in observations]),
        )
    limit = max(
        policy.quality_wape_floor,
        bundle.evidence["quality_reference"]["wape"] * policy.quality_wape_multiplier,
    )
    quality = {"status": "insufficient_labels", "wape_limit": limit, "statistics": None}
    if len(labeled) >= policy.min_labels and coverage >= policy.min_label_coverage:
        actual = np.asarray([row.rentals for row in labeled])
        estimates = np.asarray([row.forecast for row in labeled])
        scores = metrics(actual, estimates)
        quality |= {
            "statistics": scores,
            "slices": slice_metrics([row.features for row in labeled], actual, estimates),
            "interval_coverage": float(
                np.mean([row.lower <= row.rentals <= row.upper for row in labeled])
            ),
        }
        wape = scores["wape"]
        if wape is None:
            quality["status"] = "undefined_wape"
        else:
            quality["status"] = "degraded" if wape > limit else "healthy"
    return {
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "forecasts": found,
        "labeled": len(labeled),
        "label_coverage": coverage,
        "drift": drift,
        "drift_alerts": []
        if drift is None
        else [name for name, distance in drift.items() if distance >= policy.drift_threshold],
        "quality": quality,
    }


def evaluate(
    bundle: Bundle,
    store: Store,
    as_of: datetime,
    policy: MonitorPolicy = MonitorPolicy(),
) -> dict:
    # Evaluate complete Monday-to-Monday local weeks after an outcome arrival grace period.
    mature_at = as_of.astimezone(UTC) - timedelta(hours=policy.maturity_hours)
    effective = mature_at.astimezone(SERVICE_ZONE).date()
    end = effective - timedelta(days=effective.weekday())
    windows = []
    for offset in (0, 7):
        right = end - timedelta(days=offset)
        left = right - timedelta(days=7)
        rows = store.observations(bundle.version, left, right, as_of)
        windows.append(_window(rows, bundle, policy, left, right))
    latest, previous = windows
    quality = latest["quality"]["status"]
    if quality == "degraded":
        status = (
            "retrain_recommended"
            if previous["quality"]["status"] == "degraded"
            else "quality_watch"
        )
    elif latest["drift_alerts"]:
        status = "data_drift"
    elif quality == "healthy":
        status = "healthy"
    else:
        status = "insufficient_evidence"
    return {
        "model_version": bundle.version,
        "as_of": as_of.isoformat(),
        "status": status,
        "policy": asdict(policy),
        "windows": windows,
    }


def write_report(state: Path, report: dict) -> None:
    atomic_write(state / "monitor.json", canonical_json(report))
    telemetry = CollectorRegistry()

    def gauge(name: str, help_text: str) -> Gauge:
        return Gauge(f"bikeshare_monitor_{name}", help_text, registry=telemetry)

    latest = report["windows"][0]
    timestamp = datetime.fromisoformat(report["as_of"]).timestamp()
    gauge("last_run_timestamp_seconds", "As-of timestamp of the last monitor run").set(timestamp)
    gauge("forecasts", "On-time forecasts in the latest complete week").set(latest["forecasts"])
    gauge("label_coverage_ratio", "Fraction of forecasts with an outcome").set(
        latest["label_coverage"]
    )
    gauge("refresh_recommended", "Two consecutive weeks exceed the WAPE limit").set(
        report["status"] == "retrain_recommended",
    )
    gauge("drift_signals", "Reference distributions exceeding the drift threshold").set(
        len(latest["drift_alerts"]),
    )
    drift = Gauge(
        "bikeshare_monitor_js_distance",
        "Jensen-Shannon distance from reference",
        ["feature"],
        registry=telemetry,
    )
    for name, distance in (latest["drift"] or {}).items():
        drift.labels(name).set(distance)
    scores = latest["quality"]["statistics"]
    if scores and scores["wape"] is not None:
        gauge("wape_ratio", "WAPE of observed forecasts in the latest week").set(scores["wape"])
    atomic_write(state / "monitor.prom", generate_latest(telemetry))
