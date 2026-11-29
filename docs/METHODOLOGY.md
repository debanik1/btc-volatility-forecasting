# Methodology

## Data and target

The forecasting asset is Binance spot **BTCUSDT**. Monthly five-minute kline archives and their `.CHECKSUM` companions are cached locally. Archive SHA256 digests are checked before reuse and recorded in run manifests. Timestamp magnitude determines whether the source uses milliseconds or microseconds; Binance documents the spot-data change from January 2025.

The initial descriptive pilot also downloads a cached Yahoo Finance SPY daily chart snapshot and uses adjusted closes for SPY returns. SPY is context for return-distribution and stationarity diagnostics, not a second intraday forecasting experiment. New York session dates and crypto UTC dates do not represent identical observation windows, and venue volume units differ.

For complete UTC day `d`, the 288 five-minute return increments are:

$$r_{d,1}=\log(C_{d,1}/O_{d,1}),\qquad r_{d,j}=\log(C_{d,j}/C_{d,j-1}),\ j=2,\ldots,288.$$

Daily realized variance is $RV_d=\sum_{j=1}^{288}r_{d,j}^2$. The displayed daily volatility percentage is $100\sqrt{RV_d}$; it is not annualized. The first increment uses the first bar's open. The stress audit also reports the alternative using the previous day's final close, so the midnight boundary convention is explicit.

The forecast target for day `t` is `RV_t`. Inputs use dates through `t-1`. A final 23:55 bar is fully known at its interval end, 00:00 UTC of day `t`; the project does not model provider publication or computation latency. `origin_date` labels the preceding UTC calendar day and is not a historical publication timestamp.

## Missingness and descriptive checks

A complete day must contain exactly the expected 288 distinct five-minute slots. RV for incomplete days remains missing. Calendar rows remain present: a missing day is never removed before constructing 7/30-calendar-day windows. Daily closing returns can remain valid when an incomplete day has a verified final close. Partial-day volume is not treated as a complete predictor.

The reported audit found 15 incomplete days among 2,496 days, no unverified incomplete-day closes and no incomplete days retaining RV. The pilot also examined return distributions, annual summaries, lagged absolute-return correlation and ADF/KPSS diagnostics. These are exploratory diagnostics; rejecting a unit-root null does not establish full distributional stationarity, and disagreement between tests is retained rather than resolved by choosing one test.

## Historical forecasting protocol

- Initial history begins 2020-01-01; forecasts start in 2023.
- EWMA decay is selected using 2023 only, from `0.80, 0.90, 0.94, 0.97, 0.985`; selected decay: `0.985`.
- The reported evaluation is 2024-01-01 through 2026-10-31, with 1,035 common dates. 2026 is partial.
- HAR and GARCH refit at each calendar month's first target date, using the preceding 1,095 calendar days and targets strictly earlier than the refit date.
- Models are scored on common valid target dates. Incremental nested models also use identical training rows; the saved earlier HAR is separately labeled as a reference.
- HAR models log RV by least squares and transforms back with the training-only smearing factor $\operatorname{mean}\{\exp(\hat\epsilon_i)\}$. Positive forecasts have a fixed `1e-12` floor.

The model inputs are lagged in time, but **evaluation is retrospective**: descriptive information and successive forecasting results were inspected. This distinction is separate from whether a formula itself uses future data.

## Benchmarks

| Model | Forecast construction |
| --- | --- |
| Persistence | Previous UTC day's observed RV |
| EWMA | Recursive RV average; emit forecast before incorporating the target day's value; hold state across a missing observation |
| GARCH(1,1) | Zero-mean Gaussian QMLE on daily close-to-close returns; monthly fits and daily variance updates |
| Log-HAR | Intercept plus log previous-day RV and log mean RV over preceding 7 and 30 calendar days |

Crypto HAR uses **1/7/30 calendar days**, an adaptation of the heterogeneous-horizon idea rather than an exact implementation of every specification in Corsi (2009). The 7/30 means must contain every required RV observation. GARCH fits returns scaled by 100 and converts forecast variance back by dividing by 10,000. GARCH forecasts conditional daily-return variance, which is scored against intraday RV; proxy and target differences remain a limitation.

## Event features and matched controls

Before event day `d` begins, fix the threshold:

$$u_d=2\sqrt{\frac{1}{288}\frac{1}{30}\sum_{k=1}^{30}RV_{d-k}}.$$

All preceding 30 calendar-day RV observations must be present. An event is a five-minute bar with $|r_{d,j}|>u_d$. Incomplete event days and days without an available threshold have missing counts, not zero counts.

| Predictor | Definition, before lagging one day |
| --- | --- |
| Event count | `log(1 + N_d)`, where `N_d` is the day's event count |
| Event recency | Fraction of events in 22:00–24:00 UTC; zero on a complete zero-event day |
| Event clustering | Fraction of unordered event pairs at most 6 slots apart, minus the probability for uniformly placed distinct events on 288 slots |
| Late RV | Sum of all 24 squared returns in 22:00–24:00 UTC, including returns below the event threshold; log transformed |

For clustering, the uniform pair probability is $\sum_{\ell=1}^{6}(288-\ell)/\binom{288}{2}$. Days with fewer than two events get zero clustering. Pairs never wrap across midnight. Missing event days retain missing timing features. This uniform reference removes a count-dependent expectation; it does not estimate intraday seasonal intensity.

Late RV uses complete source days. An observed zero uses the fixed log floor; missing late RV remains missing. The final control models contain the daily HAR inputs and previous-day event count. The primary conditional comparison adds event recency to this late-RV control. Fixed thresholds/windows were not searched within each experiment, but the sequence of experiments was informed by previous results.

Every event becomes known at its bar's end. These are bar-level summaries, not trade-level events, fitted Hawkes intensities, branching ratios or causal self-excitation estimates.

## Evaluation and uncertainty

For positive target variance `y` and forecast `f`, the primary loss is:

$$L(y,f)=\frac{y}{f}-\log\left(\frac{y}{f}\right)-1.$$

Tiny negative numerical residues are clipped to zero. Lower QLIKE is better. Other diagnostics include variance RMSE/MAE and mean absolute error in daily volatility percentage points.

For each comparison, use paired dates and define `gain = comparator loss - candidate loss`. Positive gain favors the candidate. Exploratory 95% percentile moving-block intervals use 5,000 repetitions and 7/14/30-day contiguous blocks. Resampling is over saved paired losses; models are not refitted inside each bootstrap replicate. The common evaluation calendar is checked for gaps before these procedures are used.

Intervals approximate temporal dependence within blocks. Full-sample resampling assumes sufficient stability; yearly summaries are reported alongside it. Intervals are pointwise, not adjusted for model selection or multiple comparisons. Counts of positive-gain days and influence diagnostics are descriptive, not substitutes for these limitations.

## References

- Corsi, F. (2009). [A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001). *Journal of Financial Econometrics*, 7(2), 174–196.
- Patton, A. J. (2011). [Volatility forecast comparison using imperfect volatility proxies](https://doi.org/10.1016/j.jeconom.2010.03.034). *Journal of Econometrics*, 160(1), 246–256. [Author-hosted paper](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf).
- Binance. [Official public-data documentation](https://github.com/binance/binance-public-data), including kline fields, timestamp units and checksums.
- `arch` documentation: [Univariate volatility modeling](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_modeling.html). The code uses `arch.arch_model` for GARCH estimation.

References identify the methods and source conventions; the empirical results in this repository come from the project's own reported runs.
