"""Lee project, stage 1. Invoked by the self-contained PowerShell launcher."""
from __future__ import annotations
import argparse, calendar, hashlib, html, importlib.metadata, io, json, logging
import platform, shutil, sys, time, traceback, urllib.request, warnings, zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = "1.0.0"
LOG = logging.getLogger("lee")
COLORS = ["#2563eb", "#d97706"]

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding="utf-8")

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def fetch(url, target):
    if target.exists(): return target
    target.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 LeeResearchPilot/1.0"})
            with urllib.request.urlopen(req, timeout=45) as response:
                payload = response.read()
            if not payload: raise ValueError("Empty response")
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(target)
            return target
        except Exception as exc:
            last = exc
            LOG.warning("Download attempt %s/3 failed: %s: %s", attempt + 1, url, exc)
            if attempt < 2: time.sleep(attempt + 1)
    raise RuntimeError(f"Download failed: {url}. Cached data are retained. Cause: {last}")

def timestamps(values):
    v = pd.to_numeric(values, errors="raise").astype("int64")
    # Binance changed spot timestamps from milliseconds to microseconds in 2025.
    micro = v.abs() >= 100_000_000_000_000
    out = pd.Series(pd.NaT, index=v.index, dtype="datetime64[ns, UTC]")
    out.loc[~micro] = pd.to_datetime(v.loc[~micro], unit="ms", utc=True)
    out.loc[micro] = pd.to_datetime(v.loc[micro], unit="us", utc=True)
    return out

def parse_binance(path):
    names = ["time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "buy_base", "buy_quote", "ignore"]
    with zipfile.ZipFile(path) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1: raise ValueError(f"Expected one CSV: {path}")
        with z.open(members[0]) as f: df = pd.read_csv(f, header=None, names=names)
    # Some archive products contain a header; record only valid numeric rows.
    header = pd.to_numeric(df["time"], errors="coerce").isna()
    if header.any(): raise ValueError(f"Unexpected non-numeric timestamp/header in {path}")
    df["timestamp"] = timestamps(df["time"])
    if df["timestamp"].duplicated().any(): raise ValueError(f"Duplicate bars: {path}")
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if not np.isfinite(df[["open", "high", "low", "close", "volume", "quote_volume"]]).all().all():
        raise ValueError(f"Non-finite Binance values: {path}")
    if (df[["open", "high", "low", "close"]] <= 0).any().any() or (df[["volume", "quote_volume"]] < 0).any().any():
        raise ValueError(f"Invalid prices or volumes: {path}")
    if ((df.high < df[["open", "close", "low"]].max(axis=1)) | (df.low > df[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError(f"Invalid OHLC ordering: {path}")
    return df.sort_values("timestamp")

def aggregate_btc(df):
    rows = []
    for day, g in df.groupby(df.timestamp.dt.floor("D")):
        expected = pd.date_range(day, periods=288, freq="5min")
        complete = len(g) == 288 and pd.DatetimeIndex(g.timestamp).equals(expected)
        close = g.close.to_numpy(float)
        increments = np.r_[np.log(close[0] / float(g.open.iloc[0])), np.diff(np.log(close))]
        rows.append({"date": day.tz_localize(None), "close": float(close[-1]),
                     "volume": float(g.volume.sum()), "quote_volume": float(g.quote_volume.sum()),
                     "rv_5m": float(increments @ increments) if complete else np.nan,
                     "bars": len(g), "complete_day": complete})
    return pd.DataFrame(rows).set_index("date")

def load_btc(start, end, root, provenance):
    chunks = []
    for month in pd.period_range(start, end, freq="M"):
        fname = f"BTCUSDT-5m-{month}.zip"
        url = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/" + fname
        LOG.info("BTCUSDT five-minute archive %s", month)
        archive = fetch(url, root / "data/raw/binance" / fname)
        checksum = fetch(url + ".CHECKSUM", archive.with_suffix(".zip.CHECKSUM"))
        expected = checksum.read_text(encoding="utf-8-sig").split()[0].lower()
        actual = sha(archive)
        if len(expected) != 64 or expected != actual: raise ValueError(f"Checksum mismatch: {archive}")
        frame = parse_binance(archive)
        mstart = pd.Timestamp(month.start_time).tz_localize("UTC")
        mend = pd.Timestamp((month + 1).start_time).tz_localize("UTC")
        if not ((frame.timestamp >= mstart) & (frame.timestamp < mend)).all():
            raise ValueError(f"Archive contains bars outside its month: {archive}")
        chunks.append(aggregate_btc(frame))
        provenance.append({"source": "Binance spot", "url": url, "path": str(archive), "sha256": actual, "bars": len(frame)})
    df = pd.concat(chunks).sort_index()
    if df.index.duplicated().any(): raise ValueError("Duplicate Bitcoin dates")
    return df.loc[str(start):str(end)]

def load_spy(start, end, root, provenance):
    begin = int(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc).timestamp())
    finish = int(datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).timestamp())
    fname = f"SPY_{start}_{end}.json"
    raw = root / "data/raw/yahoo" / fname
    errors = []
    for host in ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]:
        url = f"https://{host}/v8/finance/chart/SPY?period1={begin}&period2={finish}&interval=1d&events=div%2Csplits"
        try:
            fetch(url, raw)
            payload = json.loads(raw.read_text(encoding="utf-8"))
            chart = payload["chart"]
            if chart.get("error"): raise ValueError(str(chart["error"]))
            result = chart["result"][0]
            q = result["indicators"]["quote"][0]
            adjusted = result["indicators"]["adjclose"][0]["adjclose"]
            ix = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
            df = pd.DataFrame({"close": q["close"], "adjusted_close": adjusted, "volume": q["volume"]}, index=ix)
            df.index.name = "date"
            if df.index.duplicated().any(): raise ValueError("Duplicate SPY dates")
            numeric = df[["close", "adjusted_close", "volume"]]
            if numeric.isna().any().any() or not np.isfinite(numeric).all().all() or (numeric <= 0).any().any():
                raise ValueError("Missing/nonpositive SPY observations; inspect cached JSON")
            provenance.append({"source": "Yahoo Finance daily chart; snapshot", "url": url, "path": str(raw), "sha256": sha(raw)})
            return df.sort_index().loc[str(start):str(end)]
        except Exception as exc:
            errors.append(str(exc))
            if raw.exists():
                # Retain malformed provider responses as evidence, without reusing them.
                invalid = raw.with_name(raw.stem + f".invalid_{time.time_ns()}.json")
                raw.rename(invalid)
    raise RuntimeError("SPY download/validation failed: " + " | ".join(errors))

def features(df, asset):
    df = df.copy()
    price = df.adjusted_close if asset == "SPY" else df.close
    df["log_return"] = np.log(price).diff()
    if asset == "BTCUSDT":
        df.loc[df.index.to_series().diff().dt.days.ne(1), "log_return"] = np.nan
    # Calendar windows avoid confusing 90 trading observations with 90 crypto days.
    df["vol_90d"] = df.log_return.rolling("90D", min_periods=40).std(ddof=1)
    df["volume_relative"] = df.volume / df.volume.rolling(60, min_periods=30).median().shift(1)
    past_sigma = df.log_return.rolling(60, min_periods=40).std(ddof=1).shift(1)
    df["return_scaled_by_past_vol"] = df.log_return / past_sigma
    return df

def stationarity_tests(series):
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except ImportError:
        return {"status": "NOT RUN: statsmodels unavailable"}
    x = series.dropna().to_numpy(float)
    if len(x) < 120 or np.std(x) == 0: return {"status": "NOT RUN: fewer than 120 values or constant series"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a = adfuller(x, regression="c", autolag="AIC", maxlag=min(20, len(x)//10))
        k = kpss(x, regression="c", nlags="auto")
    return {"status": "ok", "n": len(x), "adf_stat": float(a[0]), "adf_p": float(a[1]), "adf_lags": int(a[2]),
            "kpss_stat": float(k[0]), "kpss_p": float(k[1]), "kpss_lags": int(k[2]),
            "warnings": " | ".join(str(w.message) for w in caught)}

def finite_rows(df):
    return json.loads(df.to_json(orient="records", date_format="iso"))

def line_svg(series, title, color, height=220, log=False):
    s = series.replace([np.inf, -np.inf], np.nan)
    if log: s = np.log10(s.where(s > 0))
    valid = s.dropna()
    if valid.empty: return "<p>No valid observations</p>"
    width, left, right, top, bottom = 900, 80, 20, 35, 40
    lo, hi = float(valid.min()), float(valid.max())
    if hi == lo: hi = lo + 1
    pad = .06 * (hi-lo); lo -= pad; hi += pad
    x0, x1 = s.index.min().value, s.index.max().value
    def xx(t): return left + (t.value-x0)/max(x1-x0, 1)*(width-left-right)
    def yy(v): return top + (hi-v)/(hi-lo)*(height-top-bottom)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}"><rect width="100%" height="100%" fill="white"/><text x="{left}" y="22" font-size="15" fill="#172033">{html.escape(title)}</text>']
    for val in np.linspace(lo, hi, 5):
        y = yy(val)
        parts.append(f'<line x1="{left}" x2="{width-right}" y1="{y:.2f}" y2="{y:.2f}" stroke="#e2e8f0"/><text x="{left-8}" y="{y+4:.2f}" text-anchor="end" font-size="11" fill="#475569">{val:.3g}</text>')
    path, pen = [], False
    for t, val in s.items():
        if not np.isfinite(val): pen = False; continue
        path.append(f'{"L" if pen else "M"}{xx(t):.2f},{yy(val):.2f}')
        pen = True
    parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="1.2"/>')
    for t in pd.date_range(s.index.min(), s.index.max(), periods=5):
        parts.append(f'<text x="{xx(t):.2f}" y="{height-12}" text-anchor="middle" font-size="11" fill="#475569">{t:%Y-%m}</text>')
    return "".join(parts) + "</svg>"

def distribution_svg(frames):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 340" role="img" aria-label="Return distributions by year"><rect width="100%" height="100%" fill="white"/><text x="60" y="25" font-size="16">Daily return distribution by year: 5th, 25th, 50th, 75th, 95th percentiles</text>']
    groups = [(asset, int(y), g.log_return.dropna()) for asset, df in frames.items() for y, g in df.groupby(df.index.year) if len(g) >= 30]
    quants = [s.quantile([.05,.25,.5,.75,.95]).to_numpy()*100 for _,_,s in groups]
    lim = max(1., max(abs(q).max() for q in quants))*1.15
    yy = lambda v: 150 - v/lim*100
    parts.append('<line x1="60" x2="880" y1="150" y2="150" stroke="#94a3b8"/>')
    for i, ((asset, year, s), q) in enumerate(zip(groups, quants)):
        x = 70 + (i+.5)*800/max(len(groups),1); color = COLORS[list(frames).index(asset)]
        parts.append(f'<line x1="{x}" x2="{x}" y1="{yy(q[0])}" y2="{yy(q[4])}" stroke="{color}"/><rect x="{x-9}" y="{yy(q[3])}" width="18" height="{max(yy(q[1])-yy(q[3]),.5)}" fill="{color}" opacity=".55"/><line x1="{x-9}" x2="{x+9}" y1="{yy(q[2])}" y2="{yy(q[2])}" stroke="#172033"/><text x="{x}" y="280" text-anchor="middle" font-size="10">{year}</text><text x="{x}" y="295" text-anchor="middle" font-size="9">{asset}</text>')
    for v in [-lim, 0, lim]: parts.append(f'<text x="50" y="{yy(v)+4}" text-anchor="end" font-size="11">{v:.1f}%</text>')
    return "".join(parts) + '</svg>'

def acf_svg(frames):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 400" role="img" aria-label="Autocorrelations"><rect width="100%" height="100%" fill="white"/>']
    for k, (asset, df) in enumerate(frames.items()):
        base = 180 + k*190
        parts.append(f'<text x="60" y="{base-150}" font-size="15">{asset}: autocorrelation of returns (blue) and absolute returns (orange)</text><line x1="60" x2="880" y1="{base}" y2="{base}" stroke="#94a3b8"/>')
        for lag in range(1,31):
            for j, series in enumerate([df.log_return, df.log_return.abs()]):
                value = series.autocorr(lag=lag)
                if not np.isfinite(value): continue
                x = 65 + lag*25 + j*8; y = base-value*130
                parts.append(f'<rect x="{x}" y="{min(base,y)}" width="7" height="{abs(base-y)}" fill="{COLORS[j]}"/>')
            if lag % 5 == 0: parts.append(f'<text x="{65+lag*25}" y="{base+18}" font-size="10">{lag}</text>')
        for v in [0,.5,1]: parts.append(f'<text x="50" y="{base-v*130+4}" text-anchor="end" font-size="11">{v}</text>')
    return "".join(parts) + '</svg>'

def analyze(frames, run, config, provenance, synthetic=False):
    for name in ["figures", "tables", "data", "scripts"]: (run/name).mkdir(exist_ok=True)
    frames = {asset: features(df, asset) for asset, df in frames.items()}
    summaries, annual, tests, acfs, quality = [], [], [], [], []
    for asset, df in frames.items():
        df.to_csv(run/"data"/f"{asset}_daily_features.csv", index_label="date")
        r = df.log_return.dropna()
        summaries.append({"asset": asset, "observations": len(df), "first": str(df.index.min().date()), "last": str(df.index.max().date()), "mean_daily_log_return": r.mean(), "daily_return_std": r.std(), "return_skew": r.skew(), "return_excess_kurtosis": r.kurt(), "absolute_return_acf_1": r.abs().autocorr(1)})
        quality.append({"asset": asset, "duplicate_dates": int(df.index.duplicated().sum()), "return_na": int(df.log_return.isna().sum()), "max_observed_gap_days": int(df.index.to_series().diff().dt.days.max()), "incomplete_5m_days": int((~df.complete_day).sum()) if "complete_day" in df else "not applicable: daily source", "intraday_RV_available": "rv_5m" in df})
        series = {"daily_log_return": df.log_return, "absolute_daily_return": df.log_return.abs(), "log_volume": np.log(df.volume.where(df.volume > 0)), "log_relative_volume": np.log(df.volume_relative.where(df.volume_relative > 0)), "past_vol_scaled_return": df.return_scaled_by_past_vol}
        if "rv_5m" in df: series["log_realized_variance_5m"] = np.log(df.rv_5m.where(df.rv_5m > 0))
        for key, s in series.items():
            tests.append({"asset": asset, "series": key, "period": "full", **stationarity_tests(s)})
            for year, sub in s.groupby(s.index.year):
                tests.append({"asset": asset, "series": key, "period": str(year), **stationarity_tests(sub)})
        for year, g in df.groupby(df.index.year):
            rr = g.log_return.dropna()
            annual.append({"asset": asset, "year": int(year), "n": len(rr), "mean_return": rr.mean(), "return_std": rr.std(), "abs_return_acf1": rr.abs().autocorr(1), "volume_median": g.volume.median(), "rv_5m_median": g.rv_5m.median() if "rv_5m" in g else np.nan})
        for lag in range(1,31): acfs.append({"asset": asset, "lag_observations": lag, "return_acf": df.log_return.autocorr(lag), "abs_return_acf": df.log_return.abs().autocorr(lag)})
    tables = {"summary": pd.DataFrame(summaries), "annual_statistics": pd.DataFrame(annual), "stationarity_tests": pd.DataFrame(tests), "autocorrelations": pd.DataFrame(acfs), "data_quality": pd.DataFrame(quality)}
    common = frames["BTCUSDT"].index.intersection(frames["SPY"].index)
    tables["common_dates_return_comparison"] = pd.DataFrame({asset: df.loc[common,"log_return"] for asset, df in frames.items()})
    for name, table in tables.items(): table.to_csv(run/"tables"/f"{name}.csv", index=(name=="common_dates_return_comparison"))
    figures = {}
    for key, title, multiplier in [("log_return","Daily log return (%)",100), ("vol_90d","90-calendar-day rolling daily return standard deviation (%)",100), ("volume_relative","Volume / preceding 60-observation median",1)]:
        for i, (asset, df) in enumerate(frames.items()):
            figures[f"{asset}_{key}"] = line_svg(df[key]*multiplier, f"{asset}: {title}", COLORS[i])
    figures["annual_return_distributions"] = distribution_svg(frames)
    figures["autocorrelations"] = acf_svg(frames)
    btc = frames["BTCUSDT"]
    figures["BTCUSDT_realized_variance"] = line_svg(btc.rv_5m, "BTCUSDT: log10 daily realized variance from five-minute bars", COLORS[0], log=True)
    for name, svg in figures.items(): (run/"figures"/f"{name}.svg").write_text(svg, encoding="utf-8")
    missing_tests = any(str(t["status"]).startswith("NOT RUN: statsmodels") for t in tests)
    label = "SYNTHETIC VALIDATION ONLY - NOT MARKET RESULTS" if synthetic else "Historical market data: descriptive pilot"
    report = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Project with Lee | Stage 1</title><style>body{{font:16px system-ui;color:#172033;background:#f1f5f9;margin:0}}main{{max-width:1100px;margin:auto;padding:32px}}section{{background:white;border-radius:12px;padding:22px;margin:20px 0;overflow:auto}}svg{{width:100%;height:auto}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:right}}h1{{font-size:32px}}.label{{font-weight:bold;color:#9a3412}}li{{margin:9px 0}}p{{line-height:1.6}}</style><main><h1>Project with Lee</h1><p>Stage 1: returns, volatility, volume and stability over time</p><p class="label">{label}</p><p>{html.escape(str(config['start']))} to {html.escape(str(config['end']))}</p><section><h2>Definitions and limits</h2><ul><li>BTCUSDT: Binance spot, UTC calendar days. SPY: Yahoo daily adjusted-close returns, New York trading-session dates. SPY is an ETF benchmark, not all equities.</li><li>The comparable volatility diagnostic is the unannualized standard deviation of daily returns over 90 calendar days, with at least 40 observations. Different session lengths and weekends remain a limitation.</li><li>SPY adjusted-close returns include distribution adjustments. BTCUSDT is priced in USDT; USDT is not identical to USD. These are different return conventions.</li><li>Bitcoin realized variance is the sum of squared five-minute log returns within a complete 288-bar UTC day. The first bar uses log(first close / first open); later bars use consecutive closes. Incomplete days have missing RV. SPY intraday realized variance is unavailable and is not inferred from daily OHLC.</li><li>Relative volume divides raw volume by its preceding 60-observation median (minimum 30). SPY share volume and BTC base-asset volume are not directly comparable market-wide liquidity measures.</li><li>ADF: unit-root null. KPSS: level-stationary null. Full-sample and yearly tests are exploratory, unadjusted for multiple testing, and cannot establish which market is generally more stationary. KPSS boundary p-values are flagged in the test warnings.</li><li>Scaling by past volatility uses only previous observations. These plots and tests describe the sample; no forecasting performance or trading profitability has been tested.</li><li>Common-date returns are a sensitivity table only: matching date labels does not align the actual trading hours.</li></ul><p><strong>Formal stationarity tests: {'UNAVAILABLE in this validation environment; install statsmodels for the full run.' if missing_tests else 'completed where sample size permits; see stationarity_tests.csv.'}</strong></p></section><section><h2>Coverage and daily returns</h2>{tables['summary'].to_html(index=False,float_format=lambda x:f'{x:.5g}')}<h2>Data quality</h2>{tables['data_quality'].to_html(index=False)}</section>'''
    for name, svg in figures.items(): report += '<section>' + svg + '</section>'
    report += '<section><h2>Next decision</h2><p>Inspect changes across years and data coverage. Then freeze a chronological forecasting evaluation and implement persistence, EWMA, HAR-RV and GARCH. Obtain comparable intraday equity data before comparing realized-variance forecast accuracy across markets.</p></section></main></html>'
    (run/"report.html").write_text(report, encoding="utf-8")
    (run/"README.txt").write_text(f"{label}\nOpen report.html. Tables and processed inputs are CSV files. Figures are standalone SVG files.\nNo model forecasts, Hawkes estimates, investment recommendations or empirical stationarity verdict are produced by this stage.\nRaw source files remain in the project data/raw cache; the manifest records hashes and URLs.\nFormal tests available: {not missing_tests}\n", encoding="utf-8")
    packages = {}
    for package in ["numpy", "pandas", "scipy", "statsmodels"]:
        try: packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: packages[package] = "not installed"
    write_json(run/"manifest.json", {"version":VERSION,"synthetic":synthetic,"configuration":config,"sources":provenance,"formal_tests_available":not missing_tests,"summary":finite_rows(tables["summary"]),"python":sys.version,"platform":platform.platform(),"packages":packages,"outputs":[{"path":str(p.relative_to(run)),"sha256":sha(p)} for p in sorted(run.rglob("*")) if p.is_file()]})
    LOG.info("Report ready: %s", run/"report.html")
    print(tables["summary"].to_string(index=False), flush=True)

def self_test(root, run, config):
    # Deterministic fixtures exercise real calculations without pretending to be market data.
    rng = np.random.default_rng(1701)
    frames = {}
    for asset, freq, sigma in [("BTCUSDT","D",.03),("SPY","B",.012)]:
        ix = pd.date_range("2020-01-01","2025-12-31",freq=freq)
        r = rng.normal(.0002,sigma,len(ix)); close = 100*np.exp(np.cumsum(r))
        df = pd.DataFrame({"close":close,"volume":rng.lognormal(15,.5,len(ix))},index=ix)
        if asset == "SPY": df["adjusted_close"] = close
        else:
            df["rv_5m"] = sigma**2*rng.lognormal(0,.5,len(ix)); df["bars"]=288; df["complete_day"]=True
        frames[asset]=df
    t = timestamps(pd.Series([1704067200000,1735689600000000]))
    assert str(t.iloc[0]) == "2024-01-01 00:00:00+00:00" and str(t.iloc[1]) == "2025-01-01 00:00:00+00:00"
    fixture = pd.DataFrame({"timestamp":pd.date_range("2024-01-01",periods=288,freq="5min",tz="UTC"),"open":100.,"close":100*np.exp(np.arange(1,289)*.001),"volume":1.,"quote_volume":100.})
    agg=aggregate_btc(fixture)
    assert bool(agg.complete_day.iloc[0]) and abs(float(agg.rv_5m.iloc[0])-288*.001**2)<1e-12
    assert pd.isna(aggregate_btc(fixture.iloc[:-1]).rv_5m.iloc[0])
    f = features(frames["BTCUSDT"],"BTCUSDT")
    expected = frames["BTCUSDT"].volume.iloc[60] / frames["BTCUSDT"].volume.iloc[:60].median()
    assert np.isclose(f.volume_relative.iloc[60], expected)
    mutated=frames["BTCUSDT"].copy(); mutated.loc[mutated.index[61]:,"close"]*=9
    assert np.allclose(features(mutated,"BTCUSDT").iloc[:61].log_return, f.iloc[:61].log_return,equal_nan=True)
    config.update(start="2020-01-01",end="2025-12-31",mode="synthetic_validation")
    analyze(frames,run,config,[],synthetic=True)
    write_json(run/"validation_checks.json", {"timestamp_ms_and_us":"PASS","RV_known_log_increments":"PASS","incomplete_day_excluded":"PASS","relative_volume_past_only":"PASS","future_changes_do_not_change_past_returns":"PASS","market_data_used":False})
    LOG.info("Five numerical validation checks passed. Synthetic results are not market evidence.")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",required=True); ap.add_argument("--start",default="2020-01-01"); ap.add_argument("--end"); ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args(); root=Path(args.root).resolve(); root.mkdir(parents=True,exist_ok=True)
    today=datetime.now(timezone.utc).date(); end=date.fromisoformat(args.end) if args.end else today.replace(day=1)-timedelta(days=1); start=date.fromisoformat(args.start)
    if not args.self_test and (start>end or end>=today.replace(day=1)): raise ValueError("Choose a range ending before the current UTC month; only complete monthly archives are supported.")
    tag=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run=root/("validation" if args.self_test else "runs")/tag; run.mkdir(parents=True,exist_ok=False)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO,format="%(asctime)sZ %(levelname)s %(message)s",handlers=[logging.FileHandler(run/"run.log",encoding="utf-8"),logging.StreamHandler(sys.stdout)])
    config={"start":str(start),"end":str(end),"version":VERSION,"run_directory":str(run),"btc_symbol":"BTCUSDT","equity_symbol":"SPY","btc_interval":"5m","equity_interval":"1d"}
    write_json(run/"config.json",config)
    (run/"scripts").mkdir(exist_ok=True); shutil.copy2(Path(__file__),run/"scripts"/"lee_pilot.py")
    wrapper=root/"scripts"/"Start-LeePilot.ps1"
    if wrapper.exists(): shutil.copy2(wrapper,run/"scripts"/wrapper.name)
    for name in ["requirements.txt", "requirements.lock.txt"]:
        dependency_file=root/"scripts"/name
        if dependency_file.exists(): shutil.copy2(dependency_file,run/"scripts"/name)
    try:
        if args.self_test: self_test(root,run,config)
        else:
            provenance=[]
            # Check equity access first, before downloading the larger crypto archive.
            spy=load_spy(start,end,root,provenance)
            btc=load_btc(start,end,root,provenance)
            expected=pd.date_range(start,end,freq="D")
            if not btc.index.equals(expected): raise ValueError("Missing Bitcoin calendar dates; inspect archives")
            if len(spy)<120 or len(btc)<120: raise ValueError("At least 120 daily observations per asset are required")
            if (spy.index.min()-pd.Timestamp(start)).days>7 or (pd.Timestamp(end)-spy.index.max()).days>7:
                raise ValueError("SPY source does not cover the requested interval")
            analyze({"BTCUSDT":btc,"SPY":spy},run,config,provenance)
        write_json(run/"status.json",{"status":"SUCCESS","synthetic":args.self_test,"report":str(run/"report.html")})
    except Exception as exc:
        LOG.exception("Run failed; no successful historical analysis is claimed")
        write_json(run/"status.json",{"status":"FAILED","synthetic":args.self_test,"error":str(exc)})
        raise
    print(f"\nSAVED: {run}",flush=True)

if __name__ == "__main__": main()
