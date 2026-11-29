# Experiment sequence and findings

All values below concern the same reported 1,035 evaluation dates, 2024-01-01 through 2026-10-31. Tables are rounded console transcriptions; see [`provenance.json`](../results/reported/provenance.json). They are not independently reconstructed all-date forecast artifacts in this draft.

## 1. Establish a useful benchmark

HAR achieved mean QLIKE **0.270929**, compared with GARCH **0.320400**, EWMA **0.392025** and persistence **0.436966**. HAR had the lowest mean QLIKE in each reported year. Its exploratory paired comparisons against the three baselines favored HAR at every reported block length. For example, the 30-day-block interval for GARCH loss minus HAR loss was **[0.030025, 0.067401]**, with mean **0.049470**.

The model ranking was inspected before the review; the intervals do not undo that selection. HAR beat persistence on only about 49.76% of individual dates despite its lower average loss: magnitudes matter as well as win counts.

## 2. Counts alone provide no detected increment

| Model | QLIKE |
| --- | ---: |
| Saved original HAR | 0.270929 |
| Matched HAR | 0.270960 |
| Matched HAR + event count | 0.271044 |

Counts slightly worsened average loss relative to matched HAR. All three block-length intervals for the primary count comparison included zero. This finding applies to the fixed event definition and the tested lagged count feature; it is not a general rejection of event-based forecasting.

## 3. Recency helps relative to HAR; clustering adds little

Adding the prior day's late-event fraction to the count model reduced QLIKE to **0.262923**. Adding the clustering summary further reduced it to **0.262899**, an approximately **0.009%** improvement over the recency control. Every primary clustering interval included zero. Clustering helped the 2024 yearly mean and worsened 2025's, so the tiny overall difference is not interpreted as a reliable added benefit.

The direct recency-versus-HAR intervals were computed in the subsequent intraday-control experiment: mean improvement **0.008006**, with positive exploratory intervals at all three block lengths. These are direct comparisons, rather than an inference from intervals for a different model.

## 4. Test a stronger recent-volatility control

| Model | QLIKE | Daily-volatility MAE, percentage points |
| --- | ---: | ---: |
| HAR reference | 0.270929 | 0.684373 |
| HAR + count + recency | 0.262923 | 0.667173 |
| HAR + count + late RV | **0.249020** | **0.639526** |
| Previous row + recency | 0.249084 | 0.640013 |

Late RV achieved the best point estimate in this comparison, **8.09% below HAR's mean QLIKE**. However, all three exploratory intervals for its gain over HAR included zero. For 14-day blocks, the mean gain was **0.021910**, with interval **[-0.005448, 0.040899]**.

The primary conditional test found no detectable event-recency increment beyond late RV: mean gain **-0.000065** and 14-day-block interval **[-0.001412, 0.001177]**. It would overstate these results to call late RV a statistically established winner or to say that it causally explains recency's behavior. The tested conditional forecast comparison is narrower.

## Stress-day and influence audits

The late-RV model beat HAR on **60%** of dates. The five largest absolute paired differences accounted for **14.95%** of the sum of absolute paired differences. Removing any single date left its mean gain positive, ranging from **0.01980 to 0.03291**. These diagnostics do not change the original score or confidence intervals.

One large unfavorable observation was **10 October 2025**:

| Date | Actual daily volatility | HAR forecast | Late-RV forecast |
| --- | ---: | ---: | ---: |
| 2025-10-09 | 1.82% | 2.07% | 1.76% |
| 2025-10-10 | 10.09% | 2.07% | 1.69% |
| 2025-10-11 | 2.85% | 5.65% | 5.52% |

On the stress day, HAR loss was **19.521636**, while late-RV loss was **30.870038**. The additional late-RV loss of **11.348402** exceeded the net additional loss of its entire worst 30-day window, **11.200023**; the other 29 dates together had a small positive gain.

The two bars starting at 21:15 and 21:20 UTC contributed **57.07%** and **15.73%** of daily RV, respectively. Their values were known at interval ends 21:20 and 21:25 UTC, well after the day's forecast-input cutoff.

The author-reported stress audit passed cached archive checks, OHLC/timestamp/completeness checks, daily/hourly/late-RV reconstruction, event-feature reconstruction, lag checks, independent monthly refits and saved-forecast comparisons for all four final specifications. It then saved a specifications snapshot. It did not independently verify exchange ticks or establish contemporaneous forecast publication. The observation remains in the evaluation.

## Scope of the conclusion

The project demonstrates a forecasting workflow with source integrity, matched incremental tests and explicit uncertainty. It supports HAR as the strongest initial benchmark and identifies late RV as a promising but uncertain extension. The tested count, clustering and conditional-recency additions did not demonstrate their proposed increments. No Hawkes fit, causal mechanism, profitable strategy or prospective forecasting success is claimed.
