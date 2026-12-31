"""Verify serving, idempotent feedback, and metrics over HTTP."""

import json
import os
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

BASE = os.environ.get("BIKESHARE_SMOKE_URL", "http://127.0.0.1:8090")
TOKEN = os.environ["BIKESHARE_LABEL_TOKEN"]


def call(path, method="GET", payload=None, headers=None):
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json", **(headers or {})}
    with urlopen(Request(BASE + path, headers=headers, data=body, method=method), timeout=3) as res:
        return res.status, res.read()


if __name__ == "__main__":
    for attempt in range(45):
        try:
            _, body = call("/readyz")
            active = json.loads(body)["model_version"]
            break
        except (URLError, ConnectionError, TimeoutError):
            if attempt == 44:
                raise
            time.sleep(1)
    sample = {
        "service_date": "2012-09-10",
        "hour": 8,
        "holiday": False,
        "weather": 1,
        "temperature": 0.54,
        "humidity": 0.68,
        "wind_speed": 0.15,
    }
    status, body = call("/v1/forecasts", "POST", sample)
    forecast = json.loads(body)
    assert status in (200, 201)
    assert forecast["model_version"] == active
    assert 0 <= forecast["lower"] <= forecast["forecast"] <= forecast["upper"]
    status, repeat = call("/v1/forecasts", "POST", sample)
    assert status == 200 and json.loads(repeat) == forecast
    label_path = "/v1/forecasts/" + forecast["id"] + "/outcome"
    for expected in ((200, 201), (200,)):
        status, _ = call(label_path, "PUT", {"rentals": 530}, {"X-Label-Token": TOKEN})
        assert status in expected
    _, metrics = call("/metrics")
    assert b"bikeshare_http_requests_total" in metrics
    print(f"HTTP smoke passed for model {active}")
