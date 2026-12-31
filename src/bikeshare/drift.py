from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon

from bikeshare.data import ForecastInput
from bikeshare.model import FloatArray


def _series(inputs: list[ForecastInput], estimates: FloatArray) -> dict[str, FloatArray]:
    return {
        "temperature": np.asarray([item.temperature for item in inputs]),
        "humidity": np.asarray([item.humidity for item in inputs]),
        "wind_speed": np.asarray([item.wind_speed for item in inputs]),
        "weather": np.asarray([item.weather for item in inputs]),
        "prediction": estimates,
    }


def _frequencies(values: FloatArray, edges: list[float]) -> list[float]:
    locations = np.searchsorted(edges, values, side="right")
    return (np.bincount(locations, minlength=len(edges) + 1) / len(values)).tolist()


def reference_profile(inputs: list[ForecastInput], estimates: FloatArray) -> dict:
    profile = {}
    for name, values in _series(inputs, estimates).items():
        if name == "weather":
            edges = [1.5, 2.5, 3.5]
        elif values.min() == values.max():
            edges = [float(values[0]), float(np.nextafter(values[0], np.inf))]
        else:
            edges = np.unique(np.quantile(values, np.arange(1, 10) / 10)).tolist()
        profile[name] = {"edges": edges, "frequencies": _frequencies(values, edges)}
    return profile


def drift_distances(
    profile: dict,
    inputs: list[ForecastInput],
    estimates: FloatArray,
) -> dict[str, float]:
    return {
        name: float(
            jensenshannon(
                profile[name]["frequencies"],
                _frequencies(values, profile[name]["edges"]),
                base=2,
            )
        )
        for name, values in _series(inputs, estimates).items()
    }
