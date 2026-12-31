from datetime import date, timedelta

import pytest

from bikeshare.data import ForecastInput
from bikeshare.store import Conflict, Store, service_hour_start


def test_refresh_history_uses_one_on_time_forecast_per_hour_and_known_labels(tmp_path):
    store = Store(tmp_path / "events.sqlite3")
    store.initialize()
    day = date(2012, 8, 6)
    target = service_hour_start(day, 8)
    features = ForecastInput(
        service_date=day,
        hour=8,
        holiday=False,
        weather=1,
        temperature=0.5,
        humidity=0.5,
        wind_speed=0.2,
    )
    records = {}
    for version, minutes in (("old", -60), ("new", -10), ("late", 5)):
        records[version], _ = store.record_forecast(
            version,
            features,
            (50.0, 40.0, 60.0),
            target + timedelta(minutes=minutes),
        )
    with pytest.raises(Conflict, match="has not ended"):
        store.record_outcome(records["old"]["id"], 50, target)
    store.record_outcome(records["old"]["id"], 50, target + timedelta(hours=4))
    store.record_outcome(records["late"]["id"], 50, target + timedelta(hours=3))
    with pytest.raises(Conflict, match="different outcome"):
        store.record_outcome(records["new"]["id"], 51, target + timedelta(hours=5))
    tomorrow = day + timedelta(days=1)
    before_label = store.observations(None, day, tomorrow, target + timedelta(hours=3))
    assert len(before_label) == 1 and before_label[0].rentals is None
    after_label = store.observations(None, day, tomorrow, target + timedelta(hours=5))
    assert len(after_label) == 1 and after_label[0].rentals == 50
    new_only = store.observations("new", day, tomorrow, target + timedelta(hours=5))
    assert len(new_only) == 1 and new_only[0].rentals is None
