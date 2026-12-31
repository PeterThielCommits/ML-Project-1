from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, cos, pi, sin
from statistics import median

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor

from bikeshare.data import ForecastInput, LabeledHour

SEED = 42
INTERVAL_LEVEL = 0.90
FEATURE_NAMES = (
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "season_sin",
    "season_cos",
    "working_day",
    "holiday",
    "weather",
    "temperature",
    "humidity",
    "wind_speed",
)
MODEL_CONFIG = {
    "max_iter": 220,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 25,
    "l2_regularization": 2.0,
    "early_stopping": False,
    "random_state": SEED,
}
FloatArray = NDArray[np.float64]


def matrix(inputs: Sequence[ForecastInput]) -> FloatArray:
    features = []
    for item in inputs:
        daily = 2 * pi * item.hour / 24
        annual = 2 * pi * (item.service_date.timetuple().tm_yday - 1) / 365.25
        features.append(
            (
                item.hour,
                sin(daily),
                cos(daily),
                item.service_date.weekday(),
                sin(annual),
                cos(annual),
                item.working_day,
                item.holiday,
                item.weather,
                item.temperature,
                item.humidity,
                item.wind_speed,
            )
        )
    return np.asarray(features, dtype=float).reshape((-1, len(FEATURE_NAMES)))


def inputs_of(rows: Sequence[LabeledHour]) -> list[ForecastInput]:
    return [row.features for row in rows]


def labels_of(rows: Sequence[LabeledHour]) -> FloatArray:
    return np.asarray([row.rentals for row in rows], dtype=float)


def peak(item: ForecastInput) -> bool:
    return item.working_day and (7 <= item.hour <= 9 or 16 <= item.hour <= 19)


def fit(
    rows: list[LabeledHour],
    loss: str,
    half_life_days: int | None = None,
) -> HistGradientBoostingRegressor:
    inputs = inputs_of(rows)
    newest = max(item.service_date for item in inputs)
    weights = None
    if half_life_days is not None:
        ages = np.asarray([(newest - item.service_date).days for item in inputs])
        weights = np.exp2(-ages / half_life_days)
    return HistGradientBoostingRegressor(loss=loss, **MODEL_CONFIG).fit(
        matrix(inputs),
        labels_of(rows),
        sample_weight=weights,
    )


def predict(model: HistGradientBoostingRegressor, inputs: Sequence[ForecastInput]) -> FloatArray:
    return np.maximum(0.0, model.predict(matrix(inputs)))


def calendar_baseline(
    train: Sequence[LabeledHour],
    inputs: Sequence[ForecastInput],
) -> FloatArray:
    counts: dict[tuple[int, bool], list[int]] = defaultdict(list)
    for row in train:
        counts[row.features.hour, row.features.working_day].append(row.rentals)
    by_hour = {key: median(values) for key, values in counts.items()}
    fallback = median(row.rentals for row in train)
    return np.asarray(
        [by_hour.get((item.hour, item.working_day), fallback) for item in inputs],
        dtype=float,
    )


def interval_radius(y: FloatArray, predictions: FloatArray, level: float = INTERVAL_LEVEL) -> float:
    residuals = np.abs(y - predictions)
    rank = ceil((len(residuals) + 1) * level)
    if not 1 <= rank <= len(residuals):
        raise ValueError("calibration sample is too small for the nominal coverage")
    return float(np.partition(residuals, rank - 1)[rank - 1])


def metrics(y: FloatArray, estimates: FloatArray) -> dict:
    if not len(y):
        return {"n": 0, "mae": None, "wape": None, "bias": None}
    residuals = estimates - y
    absolute = np.abs(residuals)
    return {
        "n": len(y),
        "mae": float(absolute.mean()),
        "wape": float(absolute.sum() / y.sum()) if y.sum() else None,
        "bias": float(residuals.mean()),
    }


def slice_metrics(
    inputs: list[ForecastInput],
    actual: FloatArray,
    estimates: FloatArray,
) -> dict:
    selectors = {
        "weekday_peak": [peak(item) for item in inputs],
        "non_working_day": [not item.working_day for item in inputs],
        "adverse_weather": [item.weather >= 3 for item in inputs],
    }
    return {
        name: metrics(actual[mask], estimates[mask])
        for name, items in selectors.items()
        if (mask := np.asarray(items, dtype=bool)).any()
    }


def paired_mae_interval(
    reference_error: FloatArray,
    candidate_error: FloatArray,
    groups: Sequence,
) -> list[float]:
    """Percentile interval for paired MAE gain, resampling whole service days."""
    labels, inverse = np.unique(groups, return_inverse=True)
    if len(labels) < 2:
        raise ValueError("at least two service days are required for block bootstrap")
    totals = np.bincount(inverse, weights=reference_error - candidate_error)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(SEED).integers(0, len(labels), size=(600, len(labels)))
    estimate = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(estimate, [0.025, 0.975]).tolist()
