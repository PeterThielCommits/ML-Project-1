# Operations runbook

## Data and API contract

The forecast grain is one whole-system count per local service hour and model version. The UCI data uses wall-clock hours. The repeated fall-back hour is treated as one slot and issuance is compared with the first occurrence of its opening time. Forecasts issued after the hour starts can be used for manual experiments and are excluded from monitoring and retraining.

| Input | Meaning |
| --- | --- |
| `service_date` | ISO calendar day in America/New_York |
| `hour` | Local integer hour from 0 to 23 |
| `holiday` | Boolean DC holiday flag |
| `weather` | UCI category 1 for clear or partly cloudy, 2 for mist or cloud, 3 for light precipitation, 4 for severe precipitation |
| `temperature`, `humidity`, `wind_speed` | Finite normalized values in [0, 1], on the same scale as the pinned UCI CSV |

Use the UCI source definition and validate live source conversions against known observations. A trusted upstream collector sends the feature snapshot available when a forecast is issued and joins realized rentals to the returned UUID after the target hour closes. An exact retry returns the existing record. A retry with changed inputs or a conflicting outcome returns HTTP 409. The outcome route requires `X-Label-Token` and is disabled when `BIKESHARE_LABEL_TOKEN` is empty.

The response carries the model version, prediction, interval and issue timestamp. The interval is a global empirical uncertainty estimate. `/healthz` checks process liveness. `/readyz` verifies the active model and event-store schema. `/metrics` serves HTTP counters, latency histograms and the latest monitor metrics using bounded metric labels.

## Alerts and operating response

The monitor checks two adjacent Monday-to-Monday local weeks after a 24-hour maturity allowance. The latest report is in `/var/lib/bikeshare/monitor.json` inside the containers.

| Condition | Response |
| --- | --- |
| API unavailable or forecast errors | Inspect `docker compose logs api`. Check model integrity and SQLite access using `/readyz`. |
| Monitor stale | Inspect `docker compose logs monitor` and confirm the monitor and API share the same state volume. |
| Distribution drift | Check normalized units, upstream category mappings and seasonal changes. Drift alone does not trigger a model refresh. |
| Low label coverage | Repair the outcome collector. A quality verdict requires at least 100 outcomes and 75% coverage of on-time forecasts. |
| Degraded quality | Check signed bias, slice errors and label provenance. Two consecutive mature windows with WAPE greater than the larger of 28% or 1.35× calibration WAPE trigger challenger training. |

The distribution score is Jensen–Shannon distance on per-model reference bins. The monitor requires at least 100 on-time forecasts before testing distributions and flags distances of 0.25 or greater. Production baselines should establish normal seasonal variability.

## Candidate review and rollback

```bash
docker compose exec monitor cat /var/lib/bikeshare/monitor.json
docker compose exec monitor bikeshare inspect "$CANDIDATE_VERSION"
docker compose exec monitor bikeshare promote "$CANDIDATE_VERSION"
curl -sS http://localhost:8090/readyz
docker compose exec monitor bikeshare rollback
```

The monitor trains for the active champion and latest eligible window. Training draws on eligible history across model versions and uses one point-in-time feature snapshot per hour. It records one completed attempt per champion and window, and retries while waiting for more mature labels. A challenger must deliver at least 5% lower MAE, a positive lower 95% paired day-bootstrap bound and at most 5% MAE regression in working-day peaks. The API reloads the atomic registry pointer on the next model access. Promotion rejects a challenger evaluated against a different champion. Rollback restores the previous verified bundle.

## Image delivery and deployment

Each PR runs lint, tests, real-data replay, Prometheus configuration validation and HTTP smoke. Each successful `main` push builds and smoke-tests the release image and publishes a `sha-<commit>` tag to GHCR. The job summary records the image digest for deployment and rollback. The workflow uses repository-scoped GitHub credentials and requires package write access.

The Compose setup uses local persistent volumes named `events`, `models` and `telemetry`. Keep them on single-host local storage. Before upgrading, take a consistent SQLite backup using its backup API and snapshot the model registry. Compose seeds the model volume from the image on first startup. Existing deployments continue using their persisted champion after an image upgrade. A changed model format or dependency lock requires a compatible registry migration validated in staging. To revert an image update, redeploy the previous digest with its compatible registry and data state.

Compose binds the API and Prometheus to loopback. A hosted installation needs an ingress with TLS, caller authentication, body and rate limits, Outcome Collector credentials stored as a secret, and alert routing to the on-call team. Keep registry write access exclusive to trusted process identities. Joblib model artifacts are executable during loading. Digests detect corruption while trust comes from the registry write boundary. The project uses a single API worker and one monitor, with SQLite WAL on local disk. Monitor volume growth and set retention and backup policy for the deployment. A live hosting target, alert delivery destination, current weather feed and network-wide rentals collector are deployment integrations.

## Implementation references

- FastAPI application lifespan and structured request validation. [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)
- SQLite transaction control and backup. [Python SQLite documentation](https://docs.python.org/3/library/sqlite3.html)
- Prometheus scrape format and alert rules. [Client Python](https://prometheus.github.io/client_python/) · [Alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/)
- GitHub Actions OCI publishing. [Publishing Docker images](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images)
