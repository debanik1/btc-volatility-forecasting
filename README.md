# Bitcoin volatility forecasting

**Walk-forward forecasts, intraday controls, and an audit of an extreme forecast error.**

Can simple summaries of large intraday moves improve next-day Bitcoin volatility forecasts beyond a strong statistical baseline? This project builds the data pipeline, establishes benchmarks, tests incremental predictors on matched samples, and investigates the observations behind uncertain average improvements.

The main finding is useful even where the extra predictors fail: HAR is a strong benchmark; late-day realized variance improves average loss, but its uncertainty remains substantial; event recency adds no detectable benefit after that control.

## Results at a glance

Target: next UTC day's realized variance from BTCUSDT five-minute prices. Historical data span **1 January 2020 to 31 October 2026**. The reported evaluation contains **1,035 dates from 1 January 2024 to 31 October 2026**.

| Baseline | Mean QLIKE, lower is better |
| --- | ---: |
| Persistence | 0.436966 |
| EWMA | 0.392025 |
| GARCH(1,1) | 0.320400 |
| HAR with 1/7/30-calendar-day inputs | **0.270929** |

HAR reduced mean QLIKE by approximately **38.0% relative to persistence**. This is a loss reduction, not a percentage increase in forecast accuracy or an investment return.

| Intraday specification | Mean QLIKE | Change versus plain HAR |
| --- | ---: | ---: |
| Plain HAR reference | 0.270929 | Reference |
| HAR + event count + event recency | 0.262923 | 2.95% lower |
| HAR + event count + late RV | **0.249020** | **8.09% lower** |
| Previous row + event recency | 0.249084 | 8.06% lower |

The 8.09% is a **point estimate**: every reported 7/14/30-day block-bootstrap interval for late RV versus HAR includes zero. Adding event recency to late RV slightly worsened average loss, with intervals spanning zero. Event counts alone and a separate clustering summary also gave no detectable incremental improvement in their respective matched comparisons.

These are **retrospective, exploratory results**. Full-sample diagnostics were inspected before the forecasting exercises, and successive experiments reused the evaluation period. The intervals are pointwise and do not adjust for model selection or multiple comparisons. 2026 is partial. A Hawkes model and a trading strategy have not been fitted or evaluated.

## What was done

1. **Build and audit the data.** Cache Binance five-minute archives, verify SHA256 checksums, handle millisecond/microsecond timestamps, and preserve missing calendar days. Fifteen of 2,496 BTC days had incomplete intraday data; their RV stayed missing. An initial descriptive comparison also used SPY daily data.
2. **Establish benchmarks.** Compare persistence, validation-selected EWMA, GARCH(1,1), and log-HAR using past-only inputs. HAR/GARCH refit monthly over preceding 1,095-calendar-day windows.
3. **Test incremental information.** Add threshold-event counts, then recency and clustering summaries, using matched training rows and scoring dates. Check reproduction of earlier forecasts before interpreting new comparisons.
4. **Add a stronger intraday control.** Compare event recency with realized variance from the previous day's final two UTC hours.
5. **Audit uncertainty and an extreme day.** Inspect paired losses and reconstruct raw prices, RV, features, monthly fits, and forecasts around 10 October 2025. Keep the stress day in the evaluation and snapshot the specifications.

## Why the stress-day audit matters

On 10 October 2025, realized daily volatility was **10.09%**. Plain HAR forecast **2.07%** and the late-RV model forecast **1.69%**. The latter incurred **11.35 additional QLIKE units** that day. Two five-minute bars starting at 21:15 and 21:20 UTC contributed **72.8%** of the day's realized variance.

The reported audit reproduced the calculations and forecast chronology from cached inputs. It checks internal consistency and source integrity; it is not an independent verification of exchange ticks or evidence that historical forecasts were published live. See [the stress-day analysis](docs/RESULTS.md#stress-day-and-influence-audits).

## Try the repository without downloading market data

Python 3.10+ is required; the CI configuration targets Python 3.11/3.12.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\summarize_results.py
```

This runs offline numerical checks and displays the included reported tables. It does **not** reproduce the historical forecasts. The tables in `results/reported/` are transcribed from author-supplied console summaries at their displayed precision; full raw data, prediction files, and original environment locks are not bundled.

## Reproduce the historical pipeline

On Windows PowerShell 5.1, from the repository directory:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Run-Project.ps1 -ProjectRoot 'H:\My Drive\Project with Lee' -Through stress
```

The launcher creates a local Python environment, installs the research dependencies and saves data, scripts, package versions and results under the specified external project folder. Use a writable ordinary folder on computers without this drive. The Python runner also works without PowerShell:

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py --root /absolute/path/to/btc-reproduction --through stress
```

The default historical endpoint is fixed at **2026-10-31**. Live source access is needed for uncached files; provider responses, revisions and package versions can affect reproduction. Start with `--through data` to check access. See [reproduction instructions](docs/REPRODUCIBILITY.md), including resuming an identified run.

## Repository guide

| Path | Contents |
| --- | --- |
| [`research/`](research/) | Preserved standalone Python research scripts |
| [`scripts/`](scripts/) | Pipeline runner, PowerShell launcher, influence audit and result-table viewer |
| [`tests/`](tests/) | Offline mathematical, calendar and chronology checks |
| [`results/reported/`](results/reported/) | Clearly labeled, rounded result transcriptions and provenance |
| [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) | Targets, models, features, missingness, refits and loss definitions |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Experiment sequence, uncertainty and negative findings |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Limits on inference and planned next work |

The research filenames retain the original `lee_` prefix to connect them to saved experiment manifests. Repository packaging adds entry points and documentation without changing the model calculations. A configured GitHub Actions workflow runs offline checks; its presence is not a claim that a hosted CI run has already passed.

## Publish your copy

See [PUBLISHING.md](docs/PUBLISHING.md). The included PowerShell publisher creates a new private repository by default and uploads only the release's verified file list. Public visibility is an explicit option.

## Next work

Evaluate the frozen specifications on a separately declared period of newly collected data. Treat a Hawkes or discrete-time self-excitation model as a new experiment, with the existing recency and variance controls. A portfolio-risk application would require an explicit decision rule, execution timing and transaction-cost evaluation.

## References and license

Method and data references are listed in [METHODOLOGY.md](docs/METHODOLOGY.md#references). This draft has no selected open-source license yet; choose one before distributing the code under an open-source license. Third-party market data retain their providers' terms.
