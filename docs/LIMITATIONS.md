# Limitations and next experiments

## Interpretation limits

- **Retrospective evaluation.** Full-sample descriptive results and successive forecast comparisons were inspected. Reusing 2024–2026 makes these exploratory findings, even with past-only feature formulas.
- **Selection and multiplicity.** The percentile intervals are pointwise, not corrected for choosing models or comparing several features. They resample saved losses without retraining the complete research/model-selection pipeline.
- **Temporal stability.** Contiguous blocks approximate dependence locally; full-sample resampling assumes enough stability. Three yearly averages, with partial 2026, do not establish stable performance in every regime.
- **Measured target.** Five-minute RV is a proxy constructed from one venue's spot prices. Bar sampling, microstructure noise and source corrections matter. GARCH's conditional-return-variance target is not identical to this measurement.
- **Incomplete days.** Correctly retaining missing values changes available training rows and can exclude dates. Matched comparisons address sample differences within experiments, not all possible missingness mechanisms.
- **Forecast timing.** Inputs are lagged and reconstructed from history. Archived data and origin labels do not establish live publication, exchange delivery latency or actual trading executability.
- **Extreme observations.** QLIKE can sharply penalize variance underprediction. The audited stress day is retained; diagnostics that omit a day are influence checks, not alternative headline results.
- **Event interpretation.** Threshold exceedances on five-minute bars are not individual trades or identified shocks. Count/recency/clustering tests do not fit a Hawkes process or identify endogenous activity or causal excitation.
- **Reproduction package.** Included result CSVs are rounded transcriptions of shared console summaries. The package does not contain the original all-date forecasts, full original manifests or exact original environment locks. Offline tests are not a complete historical reproduction.
- **Economic value.** No position-sizing rule, transaction-cost model, execution study, portfolio backtest or profitability claim has been evaluated.

## Next experiments

First declare a new evaluation period and scoring protocol before inspecting its outcomes, then collect forecasts from the frozen specifications. A prospective period must begin after the actual specification freeze; uninspected historical dates must be described separately. Retain fixed refit rules and record every forecast's input cutoff and creation time.

A Hawkes or discrete-time self-excitation experiment would need a model suited to the event-time resolution, explicit baseline intensity/seasonality controls, and incremental comparison against the existing count, recency and recent-variance predictors. A separate risk-control application would need a fixed decision rule and costs. Each belongs in its own documented experiment rather than a reinterpretation of the current retrospective results.
