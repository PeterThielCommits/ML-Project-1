# Bikeshare Demand Pipeline

Hourly rental forecasts for Capital Bikeshare in Washington, DC, with a reproducible experiment and an operational loop for delayed outcomes, drift, retraining and rollback.

On the September–December 2012 holdout, the selected model reached **86.81 rentals/hour MAE** versus **97.78** for a calendar median, an **11.2% reduction**. In a replay with a simulated demand shock, the monitor detected two degraded weeks. A challenger reduced MAE from **374.21 to 84.46** on the same two validation weeks and passed the peak-hour guardrail. The experiment report includes the time split, uncertainty, negative bias and replay limitations. [Evaluation and evidence](docs/evaluation.md)

```mermaid
flowchart LR
    UCI["Pinned UCI snapshot"] --> Fit["Time-split training and evaluation"]
    Fit --> Registry["Versioned champion registry"]
    Registry --> API["Forecast API"]
    API --> Ledger["SQLite forecasts and outcomes"]
    Ledger --> Monitor["Weekly drift and quality analysis"]
    Monitor --> Prometheus["Prometheus alerts"]
    Monitor --> Refresh["Gated challenger training"]
    Refresh -->|operator promotion| Registry
```

## Quick start

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker with Compose v2 and BuildKit.

```bash
make check
make bootstrap
make replays
make image

# Use a local secret to exercise the outcome endpoint.
export BIKESHARE_LABEL_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
make compose
uv run --locked python scripts/smoke.py
```

OpenAPI is available at [localhost:8090/docs](http://localhost:8090/docs). Prometheus alerts are at [localhost:9090/alerts](http://localhost:9090/alerts). The first live monitoring report shows insufficient evidence until a complete week of eligible forecasts and outcomes arrives. The replay produces immediate reports under `var/verification/`.

```bash
curl -sS http://localhost:8090/v1/forecasts \
  -H 'Content-Type: application/json' \
  -d '{"service_date":"2027-01-14","hour":8,"holiday":false,"weather":1,"temperature":0.54,"humidity":0.68,"wind_speed":0.15}'
```

Use the returned UUID to submit the realized hourly count after the target hour closes. Set the date to the local service day you intend to forecast.

```bash
curl -sS -X PUT "http://localhost:8090/v1/forecasts/${FORECAST_ID}/outcome" \
  -H "X-Label-Token: ${BIKESHARE_LABEL_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"rentals":530}'
```

## What to read

- Prediction contract, source fields, delayed outcome ingestion, alerts and release rollback. [Operations runbook](docs/operations.md)
- Time splits, baseline comparison, uncertainty and controlled drift scenarios. [Evaluation](docs/evaluation.md)
- Scope, architecture and release criteria. [Design](docs/design.md)
- Verification on pull requests and OCI publication from `main`. [GitHub Actions workflow](.github/workflows/pipeline.yml)
