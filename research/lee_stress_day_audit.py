"""Read-only reconstruction of BTC stress-day data and forecast chronology."""
import argparse, hashlib, html, json, os, shutil, sys, traceback, zipfile
from datetime import datetime, timezone
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def features(d):
    rv = d.actual_RV
    return pd.DataFrame({
        'log_RV_lag1': np.log(rv.shift(1)),
        'log_mean_RV_7': np.log(rv.rolling(7, min_periods=7).mean().shift(1)),
        'log_mean_RV_30': np.log(rv.rolling(30, min_periods=30).mean().shift(1)),
        'log1p_count_lag1': np.log1p(d.event_count).shift(1),
        'event_recency_lag1': d.last_2h_fraction.shift(1),
        'log_last_2h_RV_lag1': np.log(d.RV_last_2h.clip(lower=1e-12)).shift(1)})


def qlike(y, f):
    r = y / f
    return max(0., r - np.log(r) - 1.)


def audit(run, out, target):
    checks, inputs = [], []
    def require(ok, label):
        checks.append({'check': label, 'status': 'PASS' if bool(ok) else 'FAIL'})
        pd.DataFrame(checks).to_csv(out/'checks.csv', index=False)
        if not bool(ok):
            raise RuntimeError(label)
    def near(a, b, label, rtol=1e-8, atol=1e-12):
        require(np.allclose(np.asarray(a, float), np.asarray(b, float),
                            rtol=rtol, atol=atol, equal_nan=True), label)
    def verified(folder, name):
        folder = Path(folder)
        require(json.loads((folder/'status.json').read_text())['status'] == 'SUCCESS',
                'Successful source: '+folder.name)
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
        entries = [e for e in manifest['outputs'] if e['path'].replace('\\', '/') == name]
        path = folder/name
        actual = sha(path)
        require(len(entries) == 1 and entries[0]['sha256'].lower() == actual,
                'Saved SHA256: '+folder.name+'/'+name)
        inputs.append({'path': str(path), 'sha256': actual})
        return path
    def table(path, index='date'):
        d = pd.read_csv(path, index_col=index, parse_dates=[index])
        require(not d.index.has_duplicates and d.index.is_monotonic_increasing,
                'Unique ordered dates: '+Path(path).name)
        return d

    root = run.parents[1]
    names = ['prepared_daily_data.csv', 'forecast_features.csv', 'predictions.csv',
             'monthly_model_fits.csv', 'hourly_RV.csv', 'specification.json', 'scripts/lee_late_rv.py']
    paths = {name: verified(run, name) for name in names}
    spec = json.loads(paths['specification.json'].read_text(encoding='utf-8-sig'))
    timing = Path(spec['source_timing_run'])
    ts = json.loads(verified(timing, 'specification.json').read_text(encoding='utf-8-sig'))
    counts = Path(ts['source_count_run'])
    cs = json.loads(verified(counts, 'specification.json').read_text(encoding='utf-8-sig'))
    baseline = Path(cs['baseline'])
    base_p = table(verified(baseline, 'predictions.csv'), 'target_date')
    base_config = verified(baseline, 'config.json')
    base_script = verified(baseline, 'scripts/lee_baselines.py')
    source_file = Path(cs['source'])/'data/BTCUSDT_daily_features.csv'
    require(sha(source_file) == cs['input_sha256'], 'Pilot daily input SHA256')
    inputs.append({'path': str(source_file), 'sha256': sha(source_file)})
    pilot = table(source_file)
    daily = table(paths['prepared_daily_data.csv'])
    saved_x = table(paths['forecast_features.csv'], 'target_date')
    pred = table(paths['predictions.csv'], 'target_date')
    hourly = table(paths['hourly_RV.csv'])
    fits = pd.read_csv(paths['monthly_model_fits.csv'])
    require(daily.index.equals(pd.date_range(daily.index.min(), daily.index.max())),
            'Full daily calendar retained')
    days = pd.date_range(target-pd.Timedelta(days=1), target+pd.Timedelta(days=1))
    begin, end = days.min()-pd.Timedelta(days=31), days.max()
    require(begin >= daily.index.min() and end <= daily.index.max(), 'Requested dates are available')
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8-sig'))
    names_raw = ['time','open','high','low','close','volume','close_time',
                 'quote_volume','trades','buy_base','buy_quote','ignore']
    frames = []
    for month in pd.period_range(begin, end, freq='M'):
        path = root/'data/raw/binance'/f'BTCUSDT-5m-{month}.zip'
        actual = sha(path)
        expected = path.with_suffix('.zip.CHECKSUM').read_text(encoding='utf-8-sig').split()[0].lower()
        original = [e for e in manifest['archives'] if Path(e['path']).name == path.name]
        require(actual == expected and len(original) == 1 and original[0]['sha256'] == actual,
                'Archive checksum and original-run SHA256: '+path.name)
        inputs.append({'path': str(path), 'sha256': actual})
        with zipfile.ZipFile(path) as z:
            members = [n for n in z.namelist() if n.lower().endswith('.csv')]
            require(len(members) == 1, 'Single source CSV: '+path.name)
            with z.open(members[0]) as f:
                frames.append(pd.read_csv(f, header=None, names=names_raw))
    bars = pd.concat(frames, ignore_index=True)
    def stamps(values):
        a = pd.to_numeric(values, errors='raise').to_numpy(np.int64)
        tick = np.where(a >= 100_000_000_000_000, 1000, 1_000_000)
        return a*tick, tick
    ns, _ = stamps(bars.time)
    close_ns, close_tick = stamps(bars.close_time)
    bars['start_UTC'] = pd.to_datetime(ns, utc=True)
    bars['known_at_UTC'] = bars.start_UTC + pd.Timedelta(minutes=5)
    require(not bars.start_UTC.duplicated().any() and np.all(ns % 300_000_000_000 == 0),
            'Unique five-minute UTC bar starts')
    require(np.all(close_ns == ns+300_000_000_000-close_tick), 'Inclusive bar close timestamps')
    bars = bars.sort_values('start_UTC').set_index('start_UTC', drop=False)
    raw_rows, detail = [], []
    for day in pd.date_range(begin, end):
        utc = day.tz_localize('UTC')
        g = bars.loc[(bars.index >= utc) & (bars.index < utc+pd.Timedelta(days=1))].copy()
        require(g.index.equals(pd.date_range(utc, periods=288, freq='5min')),
                '288 consecutive bars: '+str(day.date()))
        prices = g[['open','high','low','close']].to_numpy(float)
        require(np.isfinite(prices).all() and (prices > 0).all() and
                (g.high >= g[['open','close','low']].max(axis=1)).all() and
                (g.low <= g[['open','close','high']].min(axis=1)).all() and
                np.isfinite(g[['volume','trades']].to_numpy(float)).all() and
                (g.volume >= 0).all() and (g.trades >= 0).all(),
                'Valid OHLC, volume and trades: '+str(day.date()))
        r = np.r_[np.log(float(g.close.iloc[0])/float(g.open.iloc[0])),
                  np.diff(np.log(g.close.to_numpy(float)))]
        rv = float(r@r)
        h = np.square(r).reshape(24,12).sum(axis=1)
        require(str(daily.loc[day,'complete_day']).lower() == 'true', 'Saved complete day: '+str(day.date()))
        near(rv, daily.loc[day,'actual_RV'], 'Prepared daily RV: '+str(day.date()))
        near(rv, pilot.loc[day,'rv_5m'], 'Pilot daily RV: '+str(day.date()))
        near(h, hourly.loc[day,[f'RV_hour_{i:02d}' for i in range(24)]], 'Hourly RV: '+str(day.date()))
        near(h[-2:].sum(), daily.loc[day,'RV_last_2h'], 'Late RV: '+str(day.date()))
        near(g.close.iloc[-1], pilot.loc[day,'close'], 'UTC closing price: '+str(day.date()))
        g['log_return'] = r
        g['RV_contribution'] = r*r
        g['cumulative_RV'] = np.cumsum(r*r)
        previous = utc-pd.Timedelta(minutes=5)
        gap = np.nan
        alt_rv = np.nan
        if previous in bars.index:
            previous_close = float(bars.loc[previous,'close'])
            gap = np.log(float(g.open.iloc[0])/previous_close)
            first_return = np.log(float(g.close.iloc[0])/previous_close)
            alt_rv = float(rv-r[0]**2+first_return**2)
            near(np.log(float(g.close.iloc[-1])/previous_close), pilot.loc[day,'log_return'],
                 'Close-to-close daily return: '+str(day.date()))
        raw_rows.append({'date': day, 'RV': rv, 'RV_last_2h': float(h[-2:].sum()),
                         'midnight_open_gap_log_return': gap, 'RV_with_previous_close_boundary': alt_rv,
                         'largest_bar_share_pct': float(max(r*r)/rv*100)})
        detail.append(g)
    raw = pd.DataFrame(raw_rows).set_index('date')
    raw.to_csv(out/'recomputed_daily_RV.csv')
    for origin in days-pd.Timedelta(days=1):
        prior = raw.loc[origin-pd.Timedelta(days=30):origin-pd.Timedelta(days=1),'RV']
        require(len(prior) == 30 and prior.notna().all(), 'Raw 30-day event threshold history: '+str(origin.date()))
        threshold = 2*np.sqrt(prior.mean()/288)
        g = detail[(origin-begin).days]
        events = np.abs(g.log_return.to_numpy()) > threshold
        count = int(events.sum())
        recency = float(events[-24:].sum()/count) if count else 0.
        near(threshold, daily.loc[origin,'bar_threshold'], 'Event threshold: '+str(origin.date()))
        near(count, daily.loc[origin,'event_count'], 'Event count: '+str(origin.date()), rtol=0, atol=0)
        near(recency, daily.loc[origin,'last_2h_fraction'], 'Event recency: '+str(origin.date()))
    x = features(daily)
    require(x.index.equals(saved_x.index), 'Saved feature calendar matches')
    near(x, saved_x[x.columns], 'All saved lagged features reproduced')
    altered = daily.copy()
    altered.loc[target:, ['actual_RV','event_count','last_2h_fraction','RV_last_2h']] *= 3
    near(features(altered).loc[:target], x.loc[:target], 'Target and future changes leave current/past features unchanged')
    raw_features = []
    for day in days:
        origin = day-pd.Timedelta(days=1)
        row = x.loc[day].copy()
        for n, col in [(1,'log_RV_lag1'), (7,'log_mean_RV_7'), (30,'log_mean_RV_30')]:
            row[col] = np.log(raw.loc[day-pd.Timedelta(days=n):origin,'RV'].mean())
        row['log_last_2h_RV_lag1'] = np.log(max(raw.loc[origin,'RV_last_2h'],1e-12))
        near(row, x.loc[day], 'Forecast features checked against raw bars: '+str(day.date()))
        require(pd.Timestamp(pred.loc[day,'origin_date']) == origin, 'Saved forecast origin: '+str(day.date()))
        row['target_date'] = day
        row['latest_input_known_at_UTC'] = str(day.tz_localize('UTC'))
        raw_features.append(row)
    pd.DataFrame(raw_features).set_index('target_date').to_csv(out/'audited_forecast_features.csv')
    model_columns = {'HAR_reference':[0,1,2], 'HAR_event_recency':[0,1,2,3,4],
                     'HAR_late_RV':[0,1,2,3,5], 'HAR_late_RV_plus_event_recency':[0,1,2,3,5,4]}
    valid_all = x.notna().all(axis=1)
    fit_rows, forecasts = [], []
    for day in days:
        month = day.to_period('M').start_time
        history = (daily.index >= month-pd.Timedelta(days=1095)) & (daily.index < month)
        near(pred.loc[day,'actual_RV'], raw.loc[day,'RV'], 'Forecast target RV: '+str(day.date()))
        near(pred.loc[day,'HAR_reference'], base_p.loc[day,'HAR_logRV_1_7_30'], 'Frozen HAR provenance: '+str(day.date()))
        for model, positions in model_columns.items():
            valid = history & daily.actual_RV.notna() & (x.iloc[:,:3].notna().all(axis=1) if model == 'HAR_reference' else valid_all)
            require(valid.sum() >= 250 and daily.index[valid].max() < month, 'Training chronology: '+model+'/'+str(day.date()))
            matrix = np.column_stack([np.ones(valid.sum()), x.loc[valid].iloc[:,positions].to_numpy(float)])
            response = np.log(daily.loc[valid,'actual_RV'].to_numpy(float))
            beta, _, rank, _ = np.linalg.lstsq(matrix, response, rcond=None)
            require(rank == matrix.shape[1], 'Full rank: '+model+'/'+str(day.date()))
            smear = float(np.exp(response-matrix@beta).mean())
            forecast = max(float(np.exp(np.r_[1.,x.loc[day].iloc[positions]]@beta)*smear),1e-12)
            near(forecast, pred.loc[day,model], 'Independent monthly refit forecast: '+model+'/'+str(day.date()))
            if model != 'HAR_reference':
                saved = fits.loc[(pd.to_datetime(fits.forecast_date) == month) & (fits.model == model)]
                require(len(saved) == 1, 'Unique saved monthly fit: '+model+'/'+str(month.date()))
                saved = saved.iloc[0]
                require(int(saved.training_rows) == int(valid.sum()) and
                        pd.Timestamp(saved.last_training_target) == daily.index[valid].max(), 'Saved training rows and cutoff: '+model)
                near(beta, [saved[f'beta_{i}'] for i in range(len(beta))], 'Saved monthly coefficients: '+model, rtol=1e-6, atol=1e-8)
                near(smear, saved.smearing_factor, 'Training-only smearing: '+model)
            fit_rows.append({'target_date':day, 'model':model, 'refit_date':month,
                             'window_start':month-pd.Timedelta(days=1095),
                             'last_training_target':daily.index[valid].max(), 'training_rows':int(valid.sum()),
                             'reproduced_forecast':forecast, 'saved_forecast':float(pred.loc[day,model])})
        forecasts.append({'date':str(day.date()), 'actual_vol_pct':float(100*np.sqrt(raw.loc[day,'RV'])),
                          **{m+'_vol_pct':float(100*np.sqrt(pred.loc[day,m])) for m in model_columns},
                          'HAR_QLIKE':qlike(raw.loc[day,'RV'],pred.loc[day,'HAR_reference']),
                          'late_RV_QLIKE':qlike(raw.loc[day,'RV'],pred.loc[day,'HAR_late_RV'])})
    pd.DataFrame(fit_rows).to_csv(out/'forecast_reconstruction.csv',index=False)
    forecasts = pd.DataFrame(forecasts)
    forecasts.to_csv(out/'forecast_comparison.csv',index=False)
    focus = detail[(target-begin).days].copy()
    focus['RV_share_pct'] = focus.RV_contribution / focus.RV_contribution.sum()*100
    focus.to_csv(out/'stress_day_5m_bars.csv',index=False)
    largest = focus.nlargest(10,'RV_contribution')[['start_UTC','known_at_UTC','close','log_return','RV_share_pct']]
    largest.to_csv(out/'largest_5m_contributions.csv',index=False)
    snapshot = out/'frozen_specifications'
    snapshot.mkdir()
    frozen = []
    for path, name in [(paths['specification.json'],'intraday_specification.json'),
                       (paths['scripts/lee_late_rv.py'],'lee_late_rv.py'),
                       (base_config,'baseline_config.json'), (base_script,'lee_baselines.py')]:
        shutil.copy2(path,snapshot/name)
        frozen.append({'file':name,'sha256':sha(snapshot/name)})
    note = ('Cached archive integrity and internal data/forecast chronology were checked. '
            'The return convention uses first-bar open-to-close and subsequent close-to-close returns; '
            'the previous-close boundary alternative is reported separately. '
            'This does not independently validate exchange price ticks, establish real-time publication timestamps, '
            'or prove the absence of leakage elsewhere. Original scores and all observations are retained. '
            'All four model specifications are frozen without a new selection or parameter search. '
            'Existing results remain retrospective and exploratory; this audit creates no new test-period evidence.')
    protocol = {'frozen_at_UTC':datetime.now(timezone.utc).isoformat(), 'source_run':str(run),
                'stress_day':str(target.date()), 'models':list(model_columns), 'frozen_files':frozen,
                'input_hashes':inputs, 'note':note, 'prospective_start':'Must follow this freeze and be declared before examining new evaluation results.'}
    save(out/'frozen_protocol.json',protocol)
    text = ('BTC STRESS-DAY AUDIT COMPLETED\nAll checks: PASS\nSpecifications snapshot: SAVED\n\n'+
            forecasts.to_string(index=False)+'\n\nLARGEST FIVE-MINUTE RV CONTRIBUTIONS\n'+largest.to_string(index=False)+
            '\n\n'+note+'\n\nREPORT: '+str(out/'report.html'))
    (out/'summary.txt').write_text(text,encoding='utf-8')
    report = '<!doctype html><meta charset="utf-8"><title>BTC stress-day audit</title><style>body{font:15px system-ui;margin:30px}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd}section{overflow:auto}p{max-width:1100px;line-height:1.6}</style><h1>BTC stress-day audit</h1><p>'+html.escape(note)+'</p>'
    for title, frame in [('Forecasts',forecasts),('Largest five-minute contributions',largest),('Recomputed daily variance',raw.reset_index()),('Forecast chronology',pd.DataFrame(fit_rows)),('Checks',pd.DataFrame(checks))]:
        report += '<h2>'+title+'</h2><section>'+frame.to_html(index=False,escape=True)+'</section>'
    (out/'report.html').write_text(report,encoding='utf-8')
    save(out/'manifest.json',{'inputs':inputs,'outputs':[{'path':str(p.relative_to(out)),'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['manifest.json','status.json','powershell.log']]})
    save(out/'status.json',{'status':'SUCCESS'})
    print(text,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--day',default='2025-10-10')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    try:
        audit(Path(a.run),out,pd.Timestamp(a.day))
    except Exception as exc:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        save(out/'status.json',{'status':'FAILED','error':str(exc)})
        print('AUDIT FAILED: '+str(exc)+'\nDETAILS: '+str(out/'failure.txt'),flush=True)
        raise
