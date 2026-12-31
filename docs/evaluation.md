# Evaluation

## Data and method

The UCI Bike Sharing Dataset contains 17,379 aggregated hourly counts from 2011–2012. The source archive is verified by SHA-256 before its `hour.csv` member is read. The sole target is `cnt`. Its contemporaneous components `casual` and `registered`, the CSV row ID and future demand observations are excluded from features. Local date and hour yield cyclic time features and working-day status. The remaining inputs are weather category, temperature, humidity and wind speed.

The calendar baseline predicts the median for the target hour and working-day flag. HistGradientBoosting compares absolute-error and Poisson objectives, with uniform weights or a 90-day half-life. The June–July MAE selects the candidate. The winner is refit through July. August residuals determine a 90% split-conformal-style interval using the finite-sample residual rank. No claim of 90% forward coverage is made under temporal dependence or shift.

| Period | Dates | Hours | Purpose |
| --- | --- | ---: | --- |
| Fitting | 2011-01-01 to 2012-05-31 | 12,283 | Fit models for selection |
| Selection | 2012-06-01 to 2012-07-31 | 1,464 | Select hyperparameters and refit |
| Calibration | 2012-08-01 to 2012-08-31 | 744 | Estimate interval radius and monitoring reference |
| Holdout | 2012-09-01 to 2012-12-31 | 2,888 | Compare model with the calendar baseline |

## Observed results

| Slice | Hours | Calendar median MAE | Selected model MAE |
| --- | ---: | ---: | ---: |
| All hours | 2,888 | 97.78 | 86.81 |
| Working-day peak | 557 | 190.98 | 178.55 |
| Non-working day | 983 | 101.25 | 81.05 |
| Adverse weather | 204 | 93.29 | 70.79 |

On all holdout hours the baseline WAPE was 40.70% and the model WAPE was 36.13%. With whole service days resampled in pairs, the estimated 95% interval for MAE reduction was 5.52 to 17.03 rentals/hour. Day blocks preserve within-day correlation. Correlation across days can still affect the interval. Mean signed error was −79.62 rentals/hour for the model, indicating systematic underprediction during the holdout. The ±203.80 rental residual interval covered 88.40% of the holdout after clipping its lower endpoint at zero. A planner should inspect peak-hours bias before using these predictions for capacity allocation.

The first uniform-weight experiment improved overall MAE by 10.15% and failed the peak-hour gate. The recency-weighted variants were added after that diagnosis and the winner was selected using only the selection period. The holdout was reused for that second experiment, so the final figures are retrospective. UCI weather entries are observed values from the target hour. Accuracy with point-in-time weather forecasts and current demand remains unmeasured.

## Monitoring replay

`make replays` executes four scenarios. It uses an isolated copy of the champion registry and writes machine-readable evidence to `var/replay-summary.json`. The stable control overlaps the August calibration reference by design. The demand shock uses later historical rows.

| Scenario | Intervention | Latest-week WAPE | Monitor decision |
| --- | --- | ---: | --- |
| Stable | August weather and counts | 32.47% | Healthy |
| Covariate shift | Set normalized wind input to 0.99 | 36.18% | Wind drift, labeled quality healthy |
| Delayed labels | Deliver outcomes 21 days late | Unavailable | Insufficient evidence |
| Demand shock | Multiply realized demand by 1.9 | 68.59% | Two degraded weeks, train a challenger |

For the demand shock, model refresh uses 35 fitting days, 7 calibration days and 14 later evaluation days. Both models are rescored on the same 336 validation hours. The challenger reached 84.46 MAE and 15.23% WAPE versus the original model's 374.21 MAE and 67.49% WAPE. The paired day-bootstrap interval for MAE improvement was 255.16 to 318.19 rentals/hour and the candidate passed the peak-hour guard. The intervention was simulated. It tests operating decisions under a controlled shock.

## Sources

- Hadi Fanaee-T, *Bike Sharing*, UCI Machine Learning Repository, DOI 10.24432/C5W894. Dataset licensed CC BY 4.0. [UCI dataset card](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- Hadi Fanaee-T and João Gama, *Event labeling combining ensemble detectors and background knowledge*. [DOI](https://doi.org/10.1007/s13748-013-0040-3)
- Scikit-learn histogram-based gradient boosting model and persistence requirements. [Regressor API](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) · [Model persistence](https://scikit-learn.org/stable/model_persistence.html)
