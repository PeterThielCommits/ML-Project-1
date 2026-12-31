from datetime import UTC, date, datetime, timedelta

from bikeshare.data import ForecastInput
from bikeshare.drift import reference_profile
from bikeshare.monitor import MonitorPolicy, evaluate
from bikeshare.registry import Registry
from bikeshare.store import Store, service_hour_start


def features(day, hour, humidity=0.5):
    return ForecastInput(
        service_date=day,
        hour=hour,
        holiday=False,
        weather=1,
        temperature=0.5,
        humidity=humidity,
        wind_speed=0.2,
    )


def build_windows(tmp_path, shifted, levels):
    import numpy as np

    registry = Registry(tmp_path / "registry")
    bundle = registry.publish(
        None,
        {
            "approved": True,
            "kind": "bootstrap",
            "quality_reference": {"wape": 0.20},
            "drift": reference_profile(
                [features(date(2012, 8, 6), hour) for hour in range(24)],
                np.full(24, 50.0),
            ),
        },
    )
    store = Store(tmp_path / "events.sqlite3")
    store.initialize()
    for days_back, rentals in zip((12, 5), levels, strict=True):
        day = date(2012, 8, 20) - timedelta(days=days_back)
        for hour in range(8):
            item = features(day, hour, 0.95 if shifted else 0.5)
            target = service_hour_start(day, hour)
            row, _ = store.record_forecast(
                bundle.version,
                item,
                (50.0, 40.0, 60.0),
                target - timedelta(minutes=5),
            )
            if rentals is not None:
                store.record_outcome(row["id"], rentals, target + timedelta(hours=3))
    return bundle, store


def test_distinguishes_covariate_drift_from_quality_loss(tmp_path):
    bundle, store = build_windows(tmp_path, shifted=True, levels=(50, 50))
    report = evaluate(
        bundle,
        store,
        datetime(2012, 8, 21, 18, tzinfo=UTC),
        MonitorPolicy(
            min_forecasts=5,
            min_labels=5,
        ),
    )
    assert report["status"] == "data_drift"
    assert report["windows"][0]["drift"]["humidity"] > 0.99
    assert report["windows"][0]["quality"]["statistics"]["wape"] == 0


def test_requires_two_mature_labeled_windows(tmp_path):
    bundle, store = build_windows(tmp_path, shifted=False, levels=(None, 120))
    report = evaluate(
        bundle,
        store,
        datetime(2012, 8, 21, 18, tzinfo=UTC),
        MonitorPolicy(
            min_forecasts=5,
            min_labels=5,
        ),
    )
    assert report["status"] == "quality_watch"
    assert report["windows"][1]["quality"]["status"] == "insufficient_labels"


def test_two_bad_windows_recommend_refresh(tmp_path):
    bundle, store = build_windows(tmp_path, shifted=False, levels=(120, 120))
    report = evaluate(
        bundle,
        store,
        datetime(2012, 8, 21, 18, tzinfo=UTC),
        MonitorPolicy(
            min_forecasts=5,
            min_labels=5,
        ),
    )
    assert report["status"] == "retrain_recommended"
    assert not report["windows"][0]["drift_alerts"]
