from __future__ import annotations

from pathlib import Path

import numpy as np

from bikeshare.data import load_hourly, sha256, split_snapshot
from bikeshare.model import (
    FEATURE_NAMES,
    INTERVAL_LEVEL,
    MODEL_CONFIG,
    calendar_baseline,
    fit,
    inputs_of,
    interval_radius,
    labels_of,
    metrics,
    paired_mae_interval,
    predict,
    slice_metrics,
)

MIN_BASELINE_GAIN = 0.10
CANDIDATES = {
    "absolute_error": ("absolute_error", None),
    "poisson": ("poisson", None),
    "poisson_recent": ("poisson", 90),
    "absolute_error_recent": ("absolute_error", 90),
}


def train_snapshot(csv: Path) -> tuple:
    split = split_snapshot(load_hourly(csv))
    selection_inputs = inputs_of(split.selection)
    selection_labels = labels_of(split.selection)
    selection = {
        name: metrics(
            selection_labels,
            predict(fit(split.train, loss, half_life), selection_inputs),
        )
        for name, (loss, half_life) in CANDIDATES.items()
    }
    winner = min(CANDIDATES, key=lambda name: selection[name]["mae"])
    loss, half_life = CANDIDATES[winner]
    train_rows = split.train + split.selection
    model = fit(train_rows, loss, half_life)
    calibration_inputs = inputs_of(split.calibration)
    calibration_y = labels_of(split.calibration)
    calibration_predictions = predict(model, calibration_inputs)
    radius = interval_radius(calibration_y, calibration_predictions)
    test_inputs = inputs_of(split.holdout)
    actual = labels_of(split.holdout)
    estimate = predict(model, test_inputs)
    baseline = calendar_baseline(train_rows, test_inputs)
    baseline_scores = metrics(actual, baseline)
    model_scores = metrics(actual, estimate)
    gain = 1 - model_scores["mae"] / baseline_scores["mae"] if baseline_scores["mae"] else 0.0
    ci = paired_mae_interval(
        np.abs(actual - baseline),
        np.abs(actual - estimate),
        [item.service_date for item in test_inputs],
    )
    model_slices = slice_metrics(test_inputs, actual, estimate)
    baseline_slices = slice_metrics(test_inputs, actual, baseline)
    peak_pass = model_slices["weekday_peak"]["mae"] <= baseline_slices["weekday_peak"]["mae"]
    return (
        model,
        {
            "kind": "bootstrap",
            "data_sha256": sha256(csv.read_bytes()),
            "config": MODEL_CONFIG | {"loss": loss, "half_life_days": half_life},
            "selected_candidate": winner,
            "feature_names": list(FEATURE_NAMES),
            "selection": selection,
            "split": {
                name: {
                    "n": len(rows),
                    "first": rows[0].features.service_date.isoformat(),
                    "last": rows[-1].features.service_date.isoformat(),
                }
                for name in ("train", "selection", "calibration", "holdout")
                if (rows := getattr(split, name))
            },
            "interval": {
                "nominal": INTERVAL_LEVEL,
                "radius": radius,
                "holdout_coverage": float(np.mean(np.abs(actual - estimate) <= radius)),
            },
            "holdout": {
                "model": model_scores,
                "calendar_baseline": baseline_scores,
                "relative_mae_gain": gain,
                "paired_mae_gain_ci95": ci,
                "model_slices": model_slices,
                "baseline_slices": baseline_slices,
            },
            "quality_reference": metrics(calibration_y, calibration_predictions),
            "approved": gain >= MIN_BASELINE_GAIN and ci[0] > 0.0 and peak_pass,
        },
        calibration_inputs,
        calibration_predictions,
    )
