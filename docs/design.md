# Design and acceptance criteria

The forecast estimates total Capital Bikeshare rentals for one local hour in Washington, DC. It helps an operations planner identify busy periods across the network. The UCI archive provides historical system-wide counts and weather observations. An operator supplying forecasts in production must use the weather forecast available at issue time and measure the resulting change in error.

| Milestone | Acceptance |
| --- | --- |
| Data contract | Fetch the pinned UCI snapshot, verify its digest, reject malformed inputs and duplicate hours, and exclude contemporaneous target components. |
| Experiment | Compare two tree models against a calendar median. Separate fitting, selection, interval calibration and the final holdout chronologically. Report overall and slice errors with block-bootstrap uncertainty. |
| Serving | Build an OCI image, serve a versioned forecast, persist one record per model and target hour, and accept idempotent delayed outcomes from an authenticated collector. |
| Monitoring | Measure input and prediction distributions separately from realized error. Withhold quality judgments if outcomes are sparse. Require two bad windows before recommending retraining. |
| Refresh | Compare champion and challenger on the same later labeled days. Require a practically and statistically meaningful improvement, protect the peak-hour slice and allow rollback. |
| Delivery | Run lint, unit and integration tests, real-data replay, and a container smoke test. Publish commit-addressed images to GHCR on the default branch. |

Python, scikit-learn, FastAPI and SQLite keep the demo reproducible on a single machine. The filesystem registry is local to one deployment and model switches are atomic. Prometheus scrapes the service and evaluates alerts. The operating instructions define the boundary between this topology and an externally managed deployment.
