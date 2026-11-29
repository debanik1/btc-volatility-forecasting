"""Exploratory incremental test: matched HAR versus HAR plus causal event counts."""
import argparse, csv, gzip, hashlib, importlib.metadata, json, logging, os, shutil, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
import numpy as np
import pandas as pd

LOG = logging.getLogger('lee_counts')
K, LOOKBACK, WINDOW = 2.0, 30, 1095
MODELS = ['HAR_original', 'HAR_matched', 'HAR_plus_counts']
BLOCKS, REPS, SEED = [7, 14, 30], 5000, 20261115


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''): h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def threshold(rv):
    return K * np.sqrt(rv.rolling(LOOKBACK, min_periods=LOOKBACK).mean().shift(1) / 288)


def bar_returns(opens, closes):
    closes = np.asarray(closes, float)
    return np.r_[np.log(closes[0]/float(opens[0])), np.diff(np.log(closes))]


def build_counts(data, root, output):
    complete = data.complete_day.astype(str).str.lower().eq('true')
    rv = data.rv_5m.where(complete)
    daily = pd.DataFrame({'actual_RV': rv, 'complete_day': complete,
                          'bar_threshold': threshold(rv)}, index=data.index)
    daily['event_count'] = np.nan
    hashes = []
    event_file = output/'events_5m.csv.gz'
    names = ['time','open','high','low','close','volume','close_time','quote_volume','trades','buy_base','buy_quote','ignore']
    with gzip.open(event_file, 'wt', newline='', encoding='utf-8') as event_stream:
        writer = csv.writer(event_stream)
        writer.writerow(['event_day_UTC','bar_start_UTC','known_at_bar_end_UTC','log_return','absolute_threshold'])
        for month in pd.period_range(data.index.min(), data.index.max(), freq='M'):
            archive = root/'data/raw/binance'/f'BTCUSDT-5m-{month}.zip'
            expected = archive.with_suffix('.zip.CHECKSUM').read_text(encoding='utf-8-sig').split()[0].lower()
            actual = sha(archive)
            if actual != expected: raise RuntimeError(f'Archive checksum mismatch: {archive}')
            hashes.append({'path': str(archive), 'sha256': actual})
            LOG.info('Building fixed-threshold event counts: %s', month)
            with zipfile.ZipFile(archive) as zipped:
                members = [n for n in zipped.namelist() if n.lower().endswith('.csv')]
                if len(members) != 1: raise RuntimeError(f'Expected one CSV: {archive}')
                with zipped.open(members[0]) as stream:
                    frame = pd.read_csv(stream, header=None, names=names, usecols=[0,1,4])
            stamps = pd.to_numeric(frame.time, errors='raise').to_numpy(np.int64)
            ns = np.where(stamps >= 100_000_000_000_000, stamps*1000, stamps*1_000_000)
            frame['timestamp'] = pd.to_datetime(ns, utc=True)
            if frame.timestamp.duplicated().any(): raise RuntimeError(f'Duplicate bars: {archive}')
            frame = frame.sort_values('timestamp')
            for day_utc, group in frame.groupby(frame.timestamp.dt.floor('D')):
                day = day_utc.tz_localize(None)
                if day not in daily.index or not complete.loc[day] or pd.isna(daily.loc[day,'bar_threshold']):
                    continue
                expected_times = pd.date_range(day_utc, periods=288, freq='5min')
                if len(group) != 288 or not pd.DatetimeIndex(group.timestamp).equals(expected_times):
                    raise RuntimeError(f'Complete-day flag disagrees with archive on {day}')
                increments = bar_returns(group.open.to_numpy(), group.close.to_numpy())
                if not np.isfinite(increments).all(): raise RuntimeError(f'Invalid bar returns on {day}')
                if not np.isclose(float(increments@increments), float(rv.loc[day]), rtol=1e-8, atol=1e-12):
                    raise RuntimeError(f'Recomputed RV disagrees with source on {day}')
                cutoff = float(daily.loc[day,'bar_threshold'])
                flags = np.abs(increments) > cutoff
                daily.loc[day,'event_count'] = int(flags.sum())
                times = group.timestamp.tolist()
                for number in np.flatnonzero(flags):
                    start = times[number]
                    writer.writerow([str(day.date()), start.isoformat(),
                                     (start+pd.Timedelta(minutes=5)).isoformat(),
                                     float(increments[number]), cutoff])
    needed = complete & daily.bar_threshold.notna()
    if daily.loc[needed,'event_count'].isna().any():
        raise RuntimeError('Event counts are missing on eligible complete days')
    daily['log1p_count_lag1'] = np.log1p(daily.event_count).shift(1)
    daily.to_csv(output/'daily_count_features.csv', index_label='date')
    return daily, hashes


def design_features(rv, counts):
    return pd.DataFrame({'log_RV_lag1': np.log(rv.shift(1)),
        'log_mean_RV_7': np.log(rv.rolling(7,min_periods=7).mean().shift(1)),
        'log_mean_RV_30': np.log(rv.rolling(30,min_periods=30).mean().shift(1)),
        'log1p_count_lag1': np.log1p(counts).shift(1)})


def predict_pair(rv, counts, original):
    x = design_features(rv, counts)
    predictions = pd.DataFrame({'actual_RV': rv, 'HAR_original': original}, index=rv.index)
    for model in MODELS[1:]: predictions[model] = np.nan
    last_month, fitted, fit_rows = None, {}, []
    for day in rv.index[rv.index >= pd.Timestamp('2023-01-01')]:
        month = str(day.to_period('M'))
        if month != last_month:
            last_month = month
            history = (rv.index < day) & (rv.index >= day-pd.Timedelta(days=WINDOW))
            valid = history & rv.notna() & x.notna().all(axis=1)
            if valid.sum() < 250: raise RuntimeError(f'Too few matched training rows at {day}')
            response = np.log(rv.loc[valid].to_numpy(float))
            LOG.info('Monthly matched refit: %s | rows %s', day.date(), int(valid.sum()))
            for model, number in [('HAR_matched',3),('HAR_plus_counts',4)]:
                matrix = np.column_stack([np.ones(valid.sum()), x.loc[valid].iloc[:,:number].to_numpy(float)])
                beta, _, rank, _ = np.linalg.lstsq(matrix, response, rcond=None)
                if rank != number+1: raise RuntimeError(f'Rank-deficient {model} at {day}')
                smear = float(np.exp(response-matrix@beta).mean())
                fitted[model] = (beta, smear, number)
                row = {'forecast_date':day, 'model':model, 'training_rows':int(valid.sum()),
                       'last_training_target':rv.index[valid].max(), 'smearing_factor':smear}
                row.update({f'beta_{i}':float(value) for i,value in enumerate(beta)})
                fit_rows.append(row)
        if x.loc[day].notna().all():
            for model, (beta, smear, number) in fitted.items():
                value = float(np.exp(np.r_[1.,x.loc[day].iloc[:number].to_numpy(float)]@beta)*smear)
                if not np.isfinite(value) or value <= 0: raise RuntimeError(f'Invalid {model} forecast at {day}')
                predictions.loc[day,model] = max(value,1e-12)
    return predictions.loc['2023-01-01':].copy(), pd.DataFrame(fit_rows), x


def qlike(actual, forecast):
    ratio = np.asarray(actual,float)/np.asarray(forecast,float)
    return np.maximum(ratio-np.log(ratio)-1,0)


def summarize(predictions):
    rows = []
    for period, mask in [('validation_2023_descriptive',predictions.index.year==2023),
                         ('evaluation_2024_onward',predictions.index.year>=2024)]+[
                         (f'evaluation_{year}',predictions.index.year==year)
                         for year in sorted(set(predictions.index.year)) if year>=2024]:
        group = predictions.loc[mask & predictions.scored_common]
        if group.empty: continue
        y = group.actual_RV.to_numpy(float)
        reference = float(qlike(y,group.HAR_matched).mean())
        for model in MODELS:
            f = group[model].to_numpy(float)
            loss = float(qlike(y,f).mean())
            rows.append({'period':period,'model':model,'n':len(group),'QLIKE':loss,
                'QLIKE_improvement_vs_matched_HAR_pct':100*(reference-loss)/reference,
                'RMSE_variance':float(np.sqrt(np.mean((y-f)**2))),
                'MAE_daily_volatility_percentage_points':float(np.mean(np.abs(np.sqrt(y)-np.sqrt(f)))*100)})
    return pd.DataFrame(rows)


def paired_intervals(test):
    difference = np.column_stack([qlike(test.actual_RV,test[m])-qlike(test.actual_RV,test.HAR_plus_counts)
                                   for m in ['HAR_matched','HAR_original']])
    n = len(test); result = []; samples = {}
    for length in BLOCKS:
        rng = np.random.default_rng(SEED+length)
        draws = np.empty((REPS,2)); blocks = int(np.ceil(n/length))
        for begin in range(0,REPS,250):
            size = min(250,REPS-begin)
            starts = rng.integers(0,n-length+1,size=(size,blocks))
            indexes = (starts[:,:,None]+np.arange(length)).reshape(size,-1)[:,:n]
            draws[begin:begin+size] = difference[indexes].mean(axis=1)
        samples[f'block_{length}'] = draws
        for column, comparator in enumerate(['HAR_matched','HAR_original']):
            lo,hi = np.quantile(draws[:,column],[.025,.975])
            result.append({'comparator':comparator,'block_days':length,
                'mean_comparator_loss_minus_counts':float(difference[:,column].mean()),
                'CI_low_95':float(lo),'CI_high_95':float(hi),
                'interval_entirely_favors_counts':bool(lo>0),
                'counts_lower_loss_day_pct':float((difference[:,column]>0).mean()*100)})
    return pd.DataFrame(result), samples


def numerical_checks():
    dates = pd.date_range('2020-01-01',periods=100)
    rv = pd.Series(np.linspace(.0001,.001,100),index=dates)
    changed = rv.copy(); changed.iloc[60:]*=100
    assert np.allclose(threshold(rv).iloc[:61],threshold(changed).iloc[:61],equal_nan=True)
    counts = pd.Series(np.arange(100)%20,index=dates,dtype=float)
    changed_counts=counts.copy();changed_counts.iloc[60:]+=100
    assert np.allclose(design_features(rv,counts).iloc[:61],design_features(changed,changed_counts).iloc[:61],equal_nan=True)
    increments=np.r_[.005,-.005,np.full(286,.0001)]
    closes=100*np.exp(np.cumsum(increments))
    recovered=bar_returns(np.full(288,100.),closes)
    assert (np.abs(recovered)>.001).sum()==2
    return {'past_only_event_threshold':'PASS','past_only_forecast_features':'PASS','known_large_move_count':'PASS'}


def make_report(output, predictions, scores, intervals, policy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    test=predictions.loc[(predictions.index.year>=2024)&predictions.scored_common]
    fig,ax=plt.subplots(figsize=(13,4))
    reference=qlike(test.actual_RV,test.HAR_matched)
    ax.plot(test.index,np.cumsum(qlike(test.actual_RV,test.HAR_plus_counts)-reference),color='#2563eb')
    ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.2)
    ax.set(title='Counts model minus matched HAR: lower cumulative QLIKE is better',ylabel='Cumulative loss difference')
    fig.tight_layout();fig.savefig(output/'cumulative_loss_difference.png',dpi=170);plt.close(fig)
    report='<!doctype html><html><meta charset="utf-8"><title>Lee: event-count test</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd}section{overflow:auto}img{max-width:100%}p{line-height:1.6}</style><h1>HAR plus large-move counts</h1><p>'+policy+'</p>'
    for title,table in [('Overall evaluation',scores.loc[scores.period.eq('evaluation_2024_onward')]),('All periods',scores),('Exploratory paired intervals',intervals)]:
        report+='<h2>'+title+'</h2><section>'+table.to_html(index=False,float_format=lambda v:f'{v:.6g}')+'</section>'
    report+='<img src="cumulative_loss_difference.png"></html>'
    (output/'report.html').write_text(report,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--baseline',required=True);args=parser.parse_args()
    baseline=Path(args.baseline).resolve();root=baseline.parents[1]
    output=root/'count_experiments'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True,exist_ok=False)
    logging.Formatter.converter=time.gmtime
    logging.basicConfig(level=logging.INFO,format='%(asctime)sZ %(levelname)s %(message)s',handlers=[logging.FileHandler(output/'run.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    try:
        config=json.loads((baseline/'config.json').read_text(encoding='utf-8'))
        source=Path(config['source']);processed=source/'data/BTCUSDT_daily_features.csv'
        if sha(processed)!=config['input_sha256']:raise RuntimeError('Processed source changed after baseline run')
        if json.loads((baseline/'status.json').read_text())['status']!='SUCCESS':raise RuntimeError('Baseline status is not SUCCESS')
        manifest=json.loads((baseline/'manifest.json').read_text(encoding='utf-8'))
        entry=[r for r in manifest['outputs'] if r['path'].replace('\\','/')=='predictions.csv']
        if len(entry)!=1 or sha(baseline/'predictions.csv')!=entry[0]['sha256']:raise RuntimeError('Frozen baseline prediction hash mismatch')
        data=pd.read_csv(processed,index_col='date',parse_dates=['date']).sort_index()
        if data.index.duplicated().any() or not data.index.equals(pd.date_range(data.index.min(),data.index.max(),freq='D')):raise RuntimeError('Source must retain the complete daily calendar')
        frozen=pd.read_csv(baseline/'predictions.csv',index_col='target_date',parse_dates=['target_date']).sort_index()
        policy=('Fixed event definition: absolute five-minute log return exceeds 2 times sqrt(mean daily RV over the preceding 30 complete calendar days / 288). '
            'The 30-day window must have all 30 RV values; the threshold is fixed before each event day begins. '
            'Incomplete event days and days lacking a threshold have missing counts. Counts are not zero-filled. '
            'The added predictor is log(1 + previous UTC day event count). '
            'Both HAR controls use log RV lag 1 and log mean RV over 7/30 days; monthly refits use the preceding 1095 calendar days. '
            'HAR_matched and HAR_plus_counts use exactly the same training rows and scoring dates, with training-only smearing correction. '
            'HAR_original is the saved earlier forecast, not refitted. Primary incremental comparison: counts versus matched HAR. '
            'Evaluation is retrospective, 2024 through the source end date; 2026 is partial. '
            'The fixed threshold is not tuned on evaluation scores. Bootstrap intervals are exploratory, pointwise and not selection-adjusted. '
            'Bar events are known at their five-minute interval end; they are not trade-level events. This is a predictive count-feature test, not a Hawkes fit or a causal effect estimate.')
        specification={'baseline':str(baseline),'source':str(source),'input_sha256':sha(processed),'threshold_multiplier':K,
                       'threshold_lookback_calendar_days':LOOKBACK,'HAR_horizons':[1,7,30],'training_window_calendar_days':WINDOW,
                       'bootstrap_blocks':BLOCKS,'bootstrap_repetitions':REPS,'seed':SEED,'policy':policy}
        save_json(output/'specification.json',specification)
        save_json(output/'numerical_checks.json',numerical_checks())
        scripts=output/'scripts';scripts.mkdir();shutil.copy2(Path(__file__),scripts/'lee_counts.py')
        for name in ['Run-LeeCounts.ps1','count_requirements.lock.txt']:
            path=root/'scripts'/name
            if path.exists():shutil.copy2(path,scripts/name)
        daily,hashes=build_counts(data,root,output)
        rv=daily.actual_RV
        if not np.allclose(rv.reindex(frozen.index),frozen.actual_RV,rtol=1e-10,atol=1e-14,equal_nan=True):raise RuntimeError('Source target RV differs from frozen baseline')
        predictions,fits,x=predict_pair(rv,daily.event_count,frozen.HAR_logRV_1_7_30.reindex(rv.index))
        predictions['scored_common']=predictions[['actual_RV']+MODELS].notna().all(axis=1)
        values=predictions.loc[predictions.scored_common,['actual_RV']+MODELS].to_numpy(float)
        if not np.isfinite(values).all() or (values<=0).any():raise RuntimeError('Invalid scoring values')
        old_mask=frozen.scored_common.astype(str).str.lower().eq('true') & (frozen.index.year>=2024)
        old_dates=frozen.index[old_mask]
        test=predictions.loc[(predictions.index.year>=2024)&predictions.scored_common]
        if not test.index.equals(old_dates):raise RuntimeError('Evaluation dates differ from baseline; no comparison is silently changed')
        if not test.index.equals(pd.date_range(test.index.min(),test.index.max(),freq='D')):raise RuntimeError('Evaluation calendar has gaps')
        scores=summarize(predictions);intervals,samples=paired_intervals(test)
        predictions['origin_date']=predictions.index-pd.Timedelta(days=1)
        predictions.to_csv(output/'predictions.csv',index_label='target_date')
        fits.to_csv(output/'monthly_matched_fits.csv',index=False);x.to_csv(output/'forecast_features.csv',index_label='target_date')
        scores.to_csv(output/'scores.csv',index=False);intervals.to_csv(output/'paired_bootstrap_intervals.csv',index=False)
        np.savez_compressed(output/'bootstrap_mean_differences.npz',**samples)
        make_report(output,predictions,scores,intervals,policy)
        main_scores=scores.loc[scores.period.eq('evaluation_2024_onward')].sort_values('QLIKE')
        yearly=scores.loc[scores.period.str.match(r'evaluation_\d{4}$')].pivot(index='period',columns='model',values='QLIKE')
        text='BTC EVENT-COUNT TEST COMPLETED\n\n'+main_scores.to_string(index=False)+'\n\nYEARLY QLIKE\n'+yearly.to_string()+'\n\nPAIRED INTERVALS: POSITIVE FAVORS COUNTS\n'+intervals.to_string(index=False)+'\n\n'+policy+f'\n\nREPORT: {output/"report.html"}'
        (output/'summary.txt').write_text(text,encoding='utf-8')
        save_json(output/'manifest.json',{'specification':specification,'archives':hashes,'python':sys.version,
            'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','matplotlib']},
            'outputs':[{'path':str(p.relative_to(output)),'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]})
        save_json(output/'status.json',{'status':'SUCCESS'});print(text,flush=True)
    except Exception as exc:
        LOG.exception('Count experiment failed');save_json(output/'status.json',{'status':'FAILED','error':str(exc)});print(f'FAILED_RUN_FOLDER: {output}',flush=True);raise


if __name__=='__main__':main()
