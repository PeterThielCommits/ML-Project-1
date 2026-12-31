from datetime import date

import pytest
from fastapi.testclient import TestClient

from bikeshare.api import create_app
from bikeshare.data import ForecastInput, LabeledHour
from bikeshare.drift import reference_profile
from bikeshare.model import fit, predict
from bikeshare.registry import Registry


@pytest.fixture
def api(tmp_path):
    registry = Registry(tmp_path / "registry")
    rows = [
        LabeledHour(
            features=ForecastInput(
                service_date=date(2012, 8, 1),
                hour=hour,
                holiday=False,
                weather=1,
                temperature=0.45,
                humidity=0.6,
                wind_speed=0.1,
            ),
            rentals=hour + 1,
        )
        for hour in range(24)
    ]
    features = [row.features for row in rows]
    model = fit(rows, "absolute_error")
    bundle = registry.publish(
        model,
        {
            "kind": "bootstrap",
            "approved": True,
            "interval": {"radius": 5.0},
            "drift": reference_profile(features, predict(model, features)),
        },
    )
    registry.promote(bundle.version)
    with TestClient(create_app(registry.root, tmp_path / "events.sqlite3", "token")) as client:
        yield client, features[8].model_dump(mode="json")


def test_ready_forecast_retry_and_authenticated_label(api):
    client, payload = api
    assert client.get("/readyz").status_code == 200
    response = client.post("/v1/forecasts", json=payload)
    assert response.status_code == 201
    score = response.json()
    retry = client.post("/v1/forecasts", json=payload)
    assert retry.status_code == 200
    assert retry.json() == score
    assert score["lower"] <= score["forecast"] <= score["upper"]
    assert client.post("/v1/forecasts", json=payload | {"weather": 3}).status_code == 409
    label = f"/v1/forecasts/{score['id']}/outcome"
    assert client.put(label, json={"rentals": 20}).status_code == 401
    headers = {"X-Label-Token": "token"}
    assert client.put(label, headers=headers, json={"rentals": 20}).status_code == 201
    assert client.put(label, headers=headers, json={"rentals": 20}).status_code == 200
    assert client.put(label, headers=headers, json={"rentals": 21}).status_code == 409
    assert "bikeshare_http_requests_total" in client.get("/metrics").text


def test_uninitialized_registry_is_not_ready(tmp_path):
    with TestClient(create_app(tmp_path / "registry", tmp_path / "events.sqlite3")) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
