from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

from bikeshare.data import load_hourly
from bikeshare.model import predict
from bikeshare.monitor import evaluate, write_report
from bikeshare.refresh import train_challenger
from bikeshare.registry import Registry
from bikeshare.store import SERVICE_ZONE, Store, service_hour_start

SCENARIOS = {
    "stable": (date(2012, 8, 6), date(2012, 8, 20)),
    "covariate": (date(2012, 8, 6), date(2012, 8, 20)),
    "label_delay": (date(2012, 8, 6), date(2012, 8, 20)),
    "demand_shock": (date(2012, 9, 3), date(2012, 10, 29)),
}


def run_replay(
    source: Path,
    state: Path,
    registry: Registry,
    scenario: str,
    revision: str,
) -> dict:
    start, end = SCENARIOS[scenario]
    rows = [row for row in load_hourly(source) if start <= row.features.service_date < end]
    if not rows:
        raise ValueError("the source snapshot does not cover the selected replay")
    champion = registry.load(registry.active_version())
    simulated = [
        row.features.model_copy(update={"wind_speed": 0.99})
        if scenario == "covariate"
        else row.features
        for row in rows
    ]
    estimates = predict(champion.model, simulated)
    radius = champion.evidence["interval"]["radius"]
    store = Store(state / "events.sqlite3")
    store.initialize()
    for row, features, raw in zip(rows, simulated, estimates, strict=True):
        estimate = float(raw)
        target = service_hour_start(features.service_date, features.hour)
        record, _ = store.record_forecast(
            champion.version,
            features,
            (estimate, max(0.0, estimate - radius), estimate + radius),
            target - timedelta(minutes=30),
        )
        rentals = row.rentals if scenario != "demand_shock" else round(row.rentals * 1.9)
        lag = timedelta(days=21) if scenario == "label_delay" else timedelta(hours=4)
        store.record_outcome(record["id"], rentals, target + lag)
    # A Tuesday afternoon gives the previous Monday boundary over 24 hours to mature.
    as_of = datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=SERVICE_ZONE)
    report = evaluate(champion, store, as_of)
    report["scenario"] = scenario
    if report["status"] == "retrain_recommended" and scenario == "demand_shock":
        candidate = train_challenger(registry, champion, store, report, revision)
        report["refresh"] = {
            "candidate": candidate.version,
            "approved": candidate.evidence["approved"],
            "validation": candidate.evidence["validation"],
        }
    write_report(state, report)
    return report
