# Reproduction and validation

## Three different levels of evidence

1. **Offline checks:** synthetic mathematical and chronology tests, plus validation of the small included tables. No historical forecasts are regenerated.
2. **Reported historical results:** the author shared run summaries and audit PASS outputs. `results/reported/` transcribes those summaries at displayed precision. Original full prediction CSVs, original lockfiles and historical manifests are not present in this repository draft.
3. **A new historical reproduction:** run the preserved code against cached or downloaded market data. This generates its own source hashes, forecasts, fits, reports and environment records. Compare those artifacts with the original run artifacts when available; agreement cannot be promised from rounded summary tables alone.

## Offline quick start

```bash
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python scripts/summarize_results.py --check
python scripts/summarize_results.py
```

The tests cover timestamp units; known return/RV arithmetic; incomplete-day exclusion; missing calendar windows; EWMA state retention; loss scaling; past-only event, recency and variance features; non-wrapping pairs; and a constant-difference bootstrap check. They do not test live downloads, GARCH optimizer behavior on the full dataset or the exact historical environment.

The configured CI workflow runs these offline checks on Windows/Linux and Python 3.11/3.12. A local check result is not a hosted CI result. The full requirements have bounded ranges rather than an exact original environment lock; each new run records its installed versions.

## Full historical pipeline

Keep the repository separate from raw data and generated results. On the author's Windows machine the writable Google Drive location is `H:\My Drive\Project with Lee`, rather than the drive root. On another machine choose an ordinary writable directory.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Run-Project.ps1 -ProjectRoot 'H:\My Drive\Project with Lee' -Through data
```

The execution-policy option applies to that launched process. The wrapper creates a dedicated environment under local application data. To choose the initial interpreter, supply `-PythonExe 'C:\path\to\python.exe'`. It saves raw files and scientific outputs under `-ProjectRoot`.

The cross-platform equivalent is:

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py --root /absolute/path/to/btc-reproduction --through data
```

`--through` choices, in order, are `data`, `audit`, `baselines`, `review`, `counts`, `timing`, `intraday`, and `stress`. The default is `stress`, with historical endpoint 2026-10-31 and stress day 2025-10-10. The start date is fixed at 2020-01-01. An alternate endpoint must be a completed calendar month; the research data loader also rejects dates in the current UTC month or later. A stress audit needs both neighboring dates available.

The initial pilot checks SPY availability before downloading the larger BTC archive. If Yahoo access fails, the pilot stops; it does not replace SPY with another source or claim a completed run. Reuse cached source files when available. Provider availability, revised archives and software differences can affect a fresh reproduction. The paper methods are not a guarantee of identical provider snapshots.

## Resume an identified session

The runner prints `SESSION: <absolute path>` and records each stage's output directory. To continue after `data`, use that exact session file:

```bash
python scripts/run_pipeline.py --root /absolute/path/to/btc-reproduction --resume /absolute/path/to/pipeline_state_TIMESTAMP.json --through stress
```

Supply the same root, start/end and stress-day arguments as the original session; the defaults already match the standard historical run. Research code hashes must also match. The runner detects each newly created output directory rather than silently selecting the newest historical run. Run one pipeline at a time per project directory. Original source snapshots and run-level hash checks remain in effect when a downstream stage reuses files.

Each stage runs in a fresh Python process. This preserves the scripts' logging behavior and artifact formats. The runner does not use an existing reported score to choose a new feature or parameter.

## Inspect the loss-influence diagnostics

The full runner includes the stress audit. The separate influence review is available on Windows:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Audit-LossInfluence.ps1 -Run 'H:\My Drive\Project with Lee\intraday_control_experiments\YOUR_RUN'
```

It verifies hashes and reproduces the saved scores before producing paired daily gains, concentration, leave-one-day-out means and overlapping 30-day summaries. These diagnostics are descriptive and retain the original all-date evaluation.

## What to publish and what to keep external

Commit source code, documentation, tests and the small, labeled result summaries. `.gitignore` excludes raw data, environments, logs, generated run trees and compressed arrays. The original market snapshots and complete local reports remain external. Review any additional exports before committing: run files may contain absolute local paths. The code license, once selected, does not license third-party market data.

## Research-code provenance

The eight `research/lee_*.py` files are copied from the working research sources with line endings normalized to LF. Packaging has not changed their scientific calculations. Filenames are retained because scripts snapshot their own names and later audits verify those snapshots. `research_source_manifest.json` records both original and packaged hashes; `scripts/run_pipeline.py` and the repository PowerShell wrappers are new orchestration code.
