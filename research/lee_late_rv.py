"""Does event recency add information beyond end-of-day realized variance?"""
import argparse, hashlib, importlib.metadata, json, logging, os, shutil, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd

LOG=logging.getLogger('lee_late_rv')
MODELS=['HAR_reference','HAR_event_recency','HAR_late_RV','HAR_late_RV_plus_event_recency']
FIT_COLUMNS={'HAR_event_recency':[0,1,2,3,4],'HAR_late_RV':[0,1,2,3,5],
             'HAR_late_RV_plus_event_recency':[0,1,2,3,5,4]}
PAIRS=[('event_recency_vs_HAR','HAR_reference','HAR_event_recency'),
       ('late_RV_vs_HAR','HAR_reference','HAR_late_RV'),
       ('event_recency_beyond_late_RV','HAR_late_RV','HAR_late_RV_plus_event_recency'),
       ('late_RV_beyond_event_recency','HAR_event_recency','HAR_late_RV_plus_event_recency')]
WINDOW,FLOOR,REPS,SEED=1095,1e-12,5000,20261115
BLOCKS=[7,14,30]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False),encoding='utf-8')


def verify_file(folder,name,manifest):
    entries=[r for r in manifest['outputs'] if r['path'].replace('\\','/')==name]
    actual=sha(folder/name)
    if len(entries)!=1 or actual!=entries[0]['sha256']:raise RuntimeError(f'Input hash mismatch: {folder/name}')
    return actual


def hourly_from_prices(opens,closes):
    closes=np.asarray(closes,float)
    increments=np.r_[np.log(closes[0]/float(opens[0])),np.diff(np.log(closes))]
    if len(increments)!=288 or not np.isfinite(increments).all():raise RuntimeError('Invalid full-day bar returns')
    return np.square(increments).reshape(24,12).sum(axis=1)


def build_hourly(daily,root,output):
    columns=[f'RV_hour_{hour:02d}' for hour in range(24)]
    hourly=pd.DataFrame(np.nan,index=daily.index,columns=columns)
    complete=daily.complete_day.astype(str).str.lower().eq('true')
    names=['time','open','high','low','close','volume','close_time','quote_volume','trades','buy_base','buy_quote','ignore']
    hashes=[]
    for month in pd.period_range(daily.index.min(),daily.index.max(),freq='M'):
        path=root/'data/raw/binance'/f'BTCUSDT-5m-{month}.zip'
        expected=path.with_suffix('.zip.CHECKSUM').read_text(encoding='utf-8-sig').split()[0].lower()
        actual=sha(path)
        if actual!=expected:raise RuntimeError(f'Archive checksum mismatch: {path}')
        hashes.append({'path':str(path),'sha256':actual});LOG.info('Computing hourly realized variance: %s',month)
        with zipfile.ZipFile(path) as zipped:
            members=[n for n in zipped.namelist() if n.lower().endswith('.csv')]
            if len(members)!=1:raise RuntimeError(f'Expected one CSV: {path}')
            with zipped.open(members[0]) as stream:frame=pd.read_csv(stream,header=None,names=names,usecols=[0,1,4])
        stamps=pd.to_numeric(frame.time,errors='raise').to_numpy(np.int64)
        micro=stamps>=100_000_000_000_000;ns=np.empty(len(stamps),dtype=np.int64)
        ns[micro]=stamps[micro]*1000;ns[~micro]=stamps[~micro]*1_000_000
        frame['timestamp']=pd.to_datetime(ns,utc=True);frame=frame.sort_values('timestamp')
        if frame.timestamp.duplicated().any():raise RuntimeError(f'Duplicate bars: {path}')
        for day_utc,group in frame.groupby(frame.timestamp.dt.floor('D')):
            day=day_utc.tz_localize(None)
            if day not in daily.index or not complete.loc[day]:continue
            if len(group)!=288 or not pd.DatetimeIndex(group.timestamp).equals(pd.date_range(day_utc,periods=288,freq='5min')):
                raise RuntimeError(f'Complete-day flag disagrees with source bars: {day}')
            values=hourly_from_prices(group.open.to_numpy(),group.close.to_numpy())
            if not np.isclose(values.sum(),float(daily.loc[day,'actual_RV']),rtol=1e-8,atol=1e-12):
                raise RuntimeError(f'Hourly RV does not sum to saved daily RV: {day}')
            hourly.loc[day]=values
    if hourly.loc[complete].isna().any().any():raise RuntimeError('Hourly RV is missing on complete days')
    hourly['RV_last_2h']=hourly[['RV_hour_22','RV_hour_23']].sum(axis=1,min_count=2)
    hourly.to_csv(output/'hourly_RV.csv',index_label='date')
    return hourly,hashes


def features(daily):
    rv=daily.actual_RV
    return pd.DataFrame({'log_RV_lag1':np.log(rv.shift(1)),
        'log_mean_RV_7':np.log(rv.rolling(7,min_periods=7).mean().shift(1)),
        'log_mean_RV_30':np.log(rv.rolling(30,min_periods=30).mean().shift(1)),
        'log1p_count_lag1':np.log1p(daily.event_count).shift(1),
        'event_recency_lag1':daily.last_2h_fraction.shift(1),
        'log_last_2h_RV_lag1':np.log(daily.RV_last_2h.clip(lower=FLOOR)).shift(1)})


def predict(daily,frozen):
    rv=daily.actual_RV;x=features(daily)
    available=x.iloc[:,:5].notna().all(axis=1)
    if not available.equals(x.notna().all(axis=1)):raise RuntimeError('Intraday control changed training-row availability')
    p=pd.DataFrame({'actual_RV':rv,'HAR_reference':frozen.HAR_reference.reindex(rv.index)},index=rv.index)
    for model in MODELS[1:]:p[model]=np.nan
    month=None;fitted={};rows=[]
    for day in rv.index[rv.index>=pd.Timestamp('2023-01-01')]:
        current_month=str(day.to_period('M'))
        if current_month!=month:
            month=current_month
            valid=(rv.index<day)&(rv.index>=day-pd.Timedelta(days=WINDOW))&rv.notna()&available
            if valid.sum()<250:raise RuntimeError(f'Too few matched training rows: {day}')
            response=np.log(rv.loc[valid].to_numpy(float))
            LOG.info('Monthly intraday-control refit: %s | rows %s',day.date(),int(valid.sum()))
            for model,positions in FIT_COLUMNS.items():
                matrix=np.column_stack([np.ones(valid.sum()),x.loc[valid].iloc[:,positions].to_numpy(float)])
                beta,_,rank,_=np.linalg.lstsq(matrix,response,rcond=None)
                if rank!=len(positions)+1:raise RuntimeError(f'Rank-deficient {model} at {day}')
                smear=float(np.exp(response-matrix@beta).mean());fitted[model]=(positions,beta,smear)
                row={'forecast_date':day,'model':model,'training_rows':int(valid.sum()),
                     'last_training_target':rv.index[valid].max(),'smearing_factor':smear}
                row.update({f'beta_{i}':float(v) for i,v in enumerate(beta)});rows.append(row)
        if available.loc[day]:
            for model,(positions,beta,smear) in fitted.items():
                value=float(np.exp(np.r_[1.,x.loc[day].iloc[positions].to_numpy(float)]@beta)*smear)
                if not np.isfinite(value) or value<=0:raise RuntimeError(f'Invalid forecast: {model} at {day}')
                p.loc[day,model]=max(value,FLOOR)
    return p.loc['2023-01-01':].copy(),pd.DataFrame(rows),x


def qlike(actual,forecast):
    ratio=np.asarray(actual,float)/np.asarray(forecast,float)
    return np.maximum(ratio-np.log(ratio)-1,0)


def score(predictions):
    rows=[]
    periods=[('validation_2023_descriptive',predictions.index.year==2023),('evaluation_2024_onward',predictions.index.year>=2024)]
    periods += [(f'evaluation_{year}',predictions.index.year==year) for year in sorted(set(predictions.index.year)) if year>=2024]
    for period,mask in periods:
        group=predictions.loc[mask&predictions.scored_common]
        if group.empty:continue
        y=group.actual_RV.to_numpy(float);reference=float(qlike(y,group.HAR_reference).mean());control=float(qlike(y,group.HAR_late_RV).mean())
        for model in MODELS:
            f=group[model].to_numpy(float);loss=float(qlike(y,f).mean())
            rows.append({'period':period,'model':model,'n':len(group),'QLIKE':loss,
                'improvement_vs_late_RV_pct':100*(control-loss)/control,
                'improvement_vs_HAR_reference_pct':100*(reference-loss)/reference,
                'MAE_daily_volatility_percentage_points':float(np.abs(np.sqrt(y)-np.sqrt(f)).mean()*100)})
    return pd.DataFrame(rows)


def bootstrap(test):
    differences=np.column_stack([qlike(test.actual_RV,test[old])-qlike(test.actual_RV,test[new]) for label,old,new in PAIRS])
    n=len(test);rows=[];samples={}
    for block in BLOCKS:
        rng=np.random.default_rng(SEED+block);draws=np.empty((REPS,len(PAIRS)))
        for begin in range(0,REPS,250):
            size=min(250,REPS-begin);starts=rng.integers(0,n-block+1,size=(size,int(np.ceil(n/block))))
            indexes=(starts[:,:,None]+np.arange(block)).reshape(size,-1)[:,:n]
            draws[begin:begin+size]=differences[indexes].mean(axis=1)
        samples[f'block_{block}']=draws
        for column,(label,old,new) in enumerate(PAIRS):
            lo,hi=np.quantile(draws[:,column],[.025,.975])
            rows.append({'comparison':label,'block_days':block,'mean_loss_improvement':float(differences[:,column].mean()),
                'CI_low_95':float(lo),'CI_high_95':float(hi),'interval_favors_candidate':bool(lo>0)})
    return pd.DataFrame(rows),samples


def checks():
    increments=np.r_[np.full(264,.001),np.full(24,.002)]
    hourly=hourly_from_prices(np.full(288,100.),100*np.exp(np.cumsum(increments)))
    assert np.isclose(hourly.sum(),.00036) and np.isclose(hourly[-2:].sum(),.000096)
    dates=pd.date_range('2020-01-01',periods=100)
    daily=pd.DataFrame({'actual_RV':np.linspace(.0001,.001,100),'event_count':np.arange(100)%20,
        'last_2h_fraction':np.arange(100)%5/5,'RV_last_2h':np.linspace(.00001,.0001,100)},index=dates)
    changed=daily.copy();changed.iloc[60:]*=3
    assert np.allclose(features(daily).iloc[:61],features(changed).iloc[:61],equal_nan=True)
    daily.iloc[50,daily.columns.get_loc('RV_last_2h')]=0
    assert np.isfinite(features(daily).iloc[51,-1])
    return {'known_hourly_RV_components':'PASS','past_only_late_RV_features':'PASS','observed_zero_late_RV_floor':'PASS'}


def report(output,predictions,table,intervals,policy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    test=predictions.loc[(predictions.index.year>=2024)&predictions.scored_common]
    fig,ax=plt.subplots(figsize=(13,4))
    for label,old,new in PAIRS:
        ax.plot(test.index,np.cumsum(qlike(test.actual_RV,test[new])-qlike(test.actual_RV,test[old])),label=label)
    ax.axhline(0,color='black',lw=.6);ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax.set(title='Intraday controls: lower cumulative loss is better',ylabel='Candidate minus comparator QLIKE')
    fig.tight_layout();fig.savefig(output/'cumulative_loss_differences.png',dpi=170);plt.close(fig)
    text='<!doctype html><html><meta charset="utf-8"><title>Lee: late-volatility control</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:13px}section{overflow:auto}p{line-height:1.6}img{max-width:100%}</style><h1>Event recency versus recent realized variance</h1><p>'+policy+'</p>'
    for title,frame in [('Overall evaluation',table.loc[table.period.eq('evaluation_2024_onward')]),('All periods',table),('Exploratory paired intervals',intervals)]:
        text+='<h2>'+title+'</h2><section>'+frame.to_html(index=False,float_format=lambda v:f'{v:.6g}')+'</section>'
    (output/'report.html').write_text(text+'<img src="cumulative_loss_differences.png"></html>',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--timing',required=True);args=parser.parse_args()
    source=Path(args.timing).resolve();root=source.parents[1]
    output=root/'intraday_control_experiments'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True,exist_ok=False)
    logging.Formatter.converter=time.gmtime
    logging.basicConfig(level=logging.INFO,format='%(asctime)sZ %(levelname)s %(message)s',handlers=[logging.FileHandler(output/'run.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    try:
        if json.loads((source/'status.json').read_text())['status']!='SUCCESS':raise RuntimeError('Timing source run is not SUCCESS')
        manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
        source_hashes={name:verify_file(source,name,manifest) for name in ['daily_timing_features.csv','predictions.csv','specification.json']}
        timing_spec=json.loads((source/'specification.json').read_text(encoding='utf-8'))
        count_source=Path(timing_spec['source_count_run'])
        count_manifest=json.loads((count_source/'manifest.json').read_text(encoding='utf-8'))
        verify_file(count_source,'specification.json',count_manifest)
        daily=pd.read_csv(source/'daily_timing_features.csv',index_col='date',parse_dates=['date']).sort_index()
        if daily.index.duplicated().any() or not daily.index.equals(pd.date_range(daily.index.min(),daily.index.max(),freq='D')):
            raise RuntimeError('Daily calendar is incomplete or duplicated')
        frozen=pd.read_csv(source/'predictions.csv',index_col='target_date',parse_dates=['target_date']).sort_index()
        policy=('The event threshold, event counts and last-two-hour event fraction are frozen from the completed timing test. '
            'The additional predictor is log realized variance in the preceding UTC day final two hours (22:00-24:00 UTC). '
            'It is computed from all 24 five-minute returns in that window, including returns below the event threshold. '
            'Only complete source days are used for hourly RV. Missing values remain missing; observed zero late RV uses a fixed 1e-12 log floor. '
            'All predictors are lagged one day. HAR_event_recency reproduces the saved HAR_counts_recency forecasts. '
            'HAR_late_RV contains daily HAR features, the previous-day event count and late RV. '
            'HAR_late_RV_plus_event_recency adds the event-recency fraction to that control. '
            'All three refitted models have the same training rows, monthly 1095-calendar-day refits and training-only smearing correction. '
            'The primary comparison is event_recency_beyond_late_RV. Direct recency-versus-HAR intervals are also computed. '
            'The two-hour window is fixed from the preceding recency experiment, with no window search. '
            'Evaluation is retrospective, on exactly the same 2024-to-source-end dates; 2026 is partial. '
            'Bootstrap intervals are exploratory and pointwise, not selection-adjusted. This is a forecasting control test, not causal attribution or a Hawkes fit.')
        spec={'source_timing_run':str(source),'source_hashes':source_hashes,'late_window_UTC':'22:00-24:00',
              'training_window_days':WINDOW,'refit':'monthly','log_floor':FLOOR,'bootstrap_blocks':BLOCKS,
              'bootstrap_repetitions':REPS,'seed':SEED,'comparisons':PAIRS,'policy':policy}
        save_json(output/'specification.json',spec);save_json(output/'numerical_checks.json',checks())
        scripts=output/'scripts';scripts.mkdir();shutil.copy2(Path(__file__),scripts/'lee_late_rv.py')
        for name in ['Run-LeeIntradayControl.ps1','intraday_control_requirements.lock.txt']:
            path=root/'scripts'/name
            if path.exists():shutil.copy2(path,scripts/name)
        hourly,hashes=build_hourly(daily,root,output)
        daily['RV_last_2h']=hourly.RV_last_2h
        daily.to_csv(output/'prepared_daily_data.csv',index_label='date')
        predictions,fits,x=predict(daily,frozen)
        target=frozen.HAR_counts_recency.reindex(predictions.index)
        if not np.allclose(predictions.HAR_event_recency,target,rtol=1e-8,atol=1e-12,equal_nan=True):
            raise RuntimeError('Re-fitted event-recency model does not reproduce saved forecasts')
        valid=target.notna()&predictions.HAR_event_recency.notna()
        save_json(output/'recency_reproduction_check.json',{'status':'PASS','dates':int(valid.sum()),
            'maximum_absolute_difference':float(np.abs(predictions.loc[valid,'HAR_event_recency']-target.loc[valid]).max())})
        predictions['scored_common']=predictions[['actual_RV']+MODELS].notna().all(axis=1)
        values=predictions.loc[predictions.scored_common,['actual_RV']+MODELS].to_numpy(float)
        if not np.isfinite(values).all() or (values<=0).any():raise RuntimeError('Invalid evaluation values')
        test=predictions.loc[(predictions.index.year>=2024)&predictions.scored_common]
        expected=frozen.index[(frozen.index.year>=2024)&frozen.scored_common.astype(str).str.lower().eq('true')]
        if not test.index.equals(expected) or not test.index.equals(pd.date_range(test.index.min(),test.index.max(),freq='D')):
            raise RuntimeError('Evaluation dates changed or are not consecutive')
        table=score(predictions);intervals,samples=bootstrap(test)
        predictions['origin_date']=predictions.index-pd.Timedelta(days=1)
        predictions.to_csv(output/'predictions.csv',index_label='target_date');fits.to_csv(output/'monthly_model_fits.csv',index=False)
        x.to_csv(output/'forecast_features.csv',index_label='target_date');table.to_csv(output/'scores.csv',index=False)
        intervals.to_csv(output/'paired_bootstrap_intervals.csv',index=False);np.savez_compressed(output/'bootstrap_mean_differences.npz',**samples)
        report(output,predictions,table,intervals,policy)
        overall=table.loc[table.period.eq('evaluation_2024_onward')].sort_values('QLIKE')
        yearly=table.loc[table.period.str.match(r'evaluation_\d{4}$')].pivot(index='period',columns='model',values='QLIKE')
        text='BTC INTRADAY CONTROL TEST COMPLETED\nEvent-recency forecast reproduction: PASS\n\n'+overall.to_string(index=False)+'\n\nYEARLY QLIKE\n'+yearly.to_string()+'\n\nPAIRED INTERVALS: POSITIVE FAVORS CANDIDATE\n'+intervals.to_string(index=False)+'\n\n'+policy+f'\n\nREPORT: {output/"report.html"}'
        (output/'summary.txt').write_text(text,encoding='utf-8')
        save_json(output/'manifest.json',{'specification':spec,'archives':hashes,'python':sys.version,
            'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','matplotlib']},
            'outputs':[{'path':str(p.relative_to(output)),'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]})
        save_json(output/'status.json',{'status':'SUCCESS'});print(text,flush=True)
    except Exception as exc:
        LOG.exception('Intraday control test failed');save_json(output/'status.json',{'status':'FAILED','error':str(exc)});print(f'FAILED_RUN_FOLDER: {output}',flush=True);raise


if __name__=='__main__':main()
