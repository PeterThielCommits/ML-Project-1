from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np

from bikeshare.data import LabeledHour, sha256
from bikeshare.drift import reference_profile
from bikeshare.model import (
    FEATURE_NAMES,
    INTERVAL_LEVEL,
    MODEL_CONFIG,
    fit,
    inputs_of,
    interval_radius,
    labels_of,
    metrics,
    paired_mae_interval,
    predict,
    slice_metrics,
)
from bikeshare.registry import Bundle, Registry, canonical_json
from bikeshare.store import Observation, Store

MIN_RELATIVE_GAIN = 0.05
PEAK_REGRESSION_LIMIT = 1.05


class InsufficientEvidence(ValueError):
    pass


def _eligible_rows(
    rows: list[Observation],
    name: str,
    minimum: int,
    minimum_days: int,
) -> list[LabeledHour]:
    labels = [
        LabeledHour(features=item.features, rentals=item.rentals)
        for item in rows
        if item.rentals is not None
    ]
    days = {item.features.service_date for item in labels}
    if len(labels) < minimum or len(labels) / len(rows) < 0.75 or len(days) < minimum_days:
        raise InsufficientEvidence(f"insufficient mature outcomes in the {name} period")
    return labels


def train_challenger(
    registry: Registry,
    champion: Bundle,
    store: Store,
    report: dict,
    code_revision: str,
) -> Bundle:
    if report["model_version"] != champion.version or report["status"] != "retrain_recommended":
        raise InsufficientEvidence("two degraded windows for this champion are required")
    now = datetime.fromisoformat(report["as_of"])
    end = date.fromisoformat(report["windows"][0]["end_exclusive"])
    boundaries = [end - timedelta(days=days) for days in (56, 21, 14, 0)]
    parts = {}
    for idx, (name, minimum, days) in enumerate(
        (
            ("train", 450, 20),
            ("calibration", 100, 5),
            ("validation", 180, 10),
        )
    ):
        rows = store.observations(champion.version, boundaries[idx], boundaries[idx + 1], now)
        parts[name] = _eligible_rows(rows, name, minimum, days)
    candidate = fit(parts["train"], "absolute_error")
    cal_features = inputs_of(parts["calibration"])
    cal_y = labels_of(parts["calibration"])
    cal_predictions = predict(candidate, cal_features)
    quality_reference = metrics(cal_y, cal_predictions)
    if quality_reference["wape"] is None:
        raise InsufficientEvidence("calibration outcomes contain no positive demand")
    validation_features = inputs_of(parts["validation"])
    actual = labels_of(parts["validation"])
    incumbent = predict(champion.model, validation_features)
    proposed = predict(candidate, validation_features)
    incumbent_score = metrics(actual, incumbent)
    proposed_score = metrics(actual, proposed)
    gain = 1 - proposed_score["mae"] / incumbent_score["mae"] if incumbent_score["mae"] else 0.0
    bounds = paired_mae_interval(
        np.abs(actual - incumbent),
        np.abs(actual - proposed),
        [item.service_date for item in validation_features],
    )
    current_slices = slice_metrics(validation_features, actual, incumbent)
    candidate_slices = slice_metrics(validation_features, actual, proposed)
    peak = current_slices.get("weekday_peak")
    peak_ok = (
        peak is not None
        and peak["n"] >= 30
        and candidate_slices["weekday_peak"]["mae"] <= peak["mae"] * PEAK_REGRESSION_LIMIT
    )
    approved = gain >= MIN_RELATIVE_GAIN and bounds[0] > 0 and peak_ok
    radius = interval_radius(cal_y, cal_predictions)
    return registry.publish(
        candidate,
        {
            "kind": "challenger",
            "champion": champion.version,
            "code_revision": code_revision,
            "data_sha256": sha256(
                canonical_json(
                    {
                        name: [row.model_dump(mode="json") for row in rows]
                        for name, rows in parts.items()
                    }
                )
            ),
            "feature_names": list(FEATURE_NAMES),
            "config": MODEL_CONFIG | {"loss": "absolute_error"},
            "trigger_window_end_exclusive": end.isoformat(),
            "split": {
                name: {
                    "n": len(parts[name]),
                    "start": boundaries[idx].isoformat(),
                    "end_exclusive": boundaries[idx + 1].isoformat(),
                }
                for idx, name in enumerate(parts)
            },
            "interval": {
                "nominal": INTERVAL_LEVEL,
                "radius": radius,
                "validation_coverage": float(np.mean(np.abs(actual - proposed) <= radius)),
            },
            "quality_reference": quality_reference,
            "drift": reference_profile(cal_features, cal_predictions),
            "validation": {
                "champion": incumbent_score,
                "challenger": proposed_score,
                "relative_mae_gain": gain,
                "paired_mae_gain_ci95": bounds,
                "champion_slices": current_slices,
                "challenger_slices": candidate_slices,
                "peak_guard_passed": peak_ok,
            },
            "approved": approved,
        },
    )
