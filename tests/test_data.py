from datetime import date

import pytest
from pydantic import ValidationError

from bikeshare.data import ForecastInput, load_hourly

HEADER = "dteday,hr,holiday,weathersit,temp,hum,windspeed,casual,registered,cnt\n"
ROW = "2011-01-01,8,0,1,0.24,0.81,0.1,12,34,46\n"


def test_explicit_features_exclude_label_components(tmp_path):
    source = tmp_path / "hour.csv"
    source.write_text(HEADER + ROW)
    row = load_hourly(source)[0]
    assert row.rentals == 46
    assert row.features.service_date == date(2011, 1, 1)
    assert set(row.features.model_dump()) == {
        "service_date",
        "hour",
        "holiday",
        "weather",
        "temperature",
        "humidity",
        "wind_speed",
    }


def test_reject_duplicate_or_invalid_source_hour(tmp_path):
    source = tmp_path / "hour.csv"
    source.write_text(HEADER + ROW + ROW)
    with pytest.raises(ValueError, match="duplicate"):
        load_hourly(source)
    source.write_text(HEADER + ROW.replace("0.81", "NaN"))
    with pytest.raises(ValueError, match="row 2"):
        load_hourly(source)


def test_input_rejects_extra_fields_and_string_hour():
    payload = {
        "service_date": date(2011, 1, 1),
        "hour": 8,
        "holiday": False,
        "weather": 1,
        "temperature": 0.24,
        "humidity": 0.81,
        "wind_speed": 0.1,
    }
    with pytest.raises(ValidationError):
        ForecastInput(**(payload | {"hour": "8"}))
    with pytest.raises(ValidationError):
        ForecastInput(**(payload | {"rentals": 46}))
