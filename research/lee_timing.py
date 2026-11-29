"""Fixed timing features: separate event recency from count-adjusted pair concentration."""
import argparse, hashlib, importlib.metadata, json, logging, os, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
import pandas as pd

LOG=logging.getLogger('lee_timing')
MODELS=['HAR_reference','HAR_counts','HAR_counts_recency','HAR_counts_recency_cluster']
CLUSTER=MODELS[-1]
COMPARATORS=['HAR_counts_recency','HAR_counts','HAR_reference']
WINDOW, SLOTS, PAIR_LAGS, LATE_SLOTS = 1095, 288, 6, 24
BLOCKS, REPS, SEED=[7,14,30],5000,20261115
UNIFORM_PAIR_PROB=sum(SLOTS-lag for lag in range(1,PAIR_LAGS+1))/(SLOTS*(SLOTS-1)/2)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False),encoding='utf-8')


def slot_features(slots):
    slots=np.asarray(slots,dtype=int)
    n=len(slots)
    if n and (slots.min()<0 or slots.max()>=SLOTS or len(np.unique(slots))!=n):
        raise ValueError('Invalid or duplicate event slots')
    late=float((slots>=SLOTS-LATE_SLOTS).sum()/n) if n else 0.
    if n<2:return late,0.,0
    indicator=np.zeros(SLOTS,dtype=np.int64);indicator[slots]=1
    pairs=sum(int(indicator[:-lag]@indicator[lag:]) for lag in range(1,PAIR_LAGS+1))
    excess=pairs/(n*(n-1)/2)-UNIFORM_PAIR_PROB
    return late,float(excess),pairs


def timing_features(daily,event_path):
    events=pd.read_csv(event_path,compression='gzip',usecols=['event_day_UTC','bar_start_UTC','known_at_bar_end_UTC'])
    events['day']=pd.to_datetime(events.event_day_UTC,format='%Y-%m-%d')
    start=pd.to_datetime(events.bar_start_UTC,utc=True,format='ISO8601')
    known=pd.to_datetime(events.known_at_bar_end_UTC,utc=True,format='ISO8601')
    if not (known==start+pd.Timedelta(minutes=5)).all():raise RuntimeError('Event availability timestamps are inconsistent')
    if not (events.day==start.dt.tz_localize(None).dt.normalize()).all():raise RuntimeError('Event-day labels disagree with UTC bars')
    if (start.dt.minute.mod(5).ne(0)|start.dt.second.ne(0)|start.dt.microsecond.ne(0)|start.dt.nanosecond.ne(0)).any():
        raise RuntimeError('Events are not on five-minute bar boundaries')
    events['slot']=start.dt.hour*12+start.dt.minute//5
    if events.duplicated(['day','slot']).any():raise RuntimeError('Duplicate event slots')
    groups={day:group.slot.to_numpy(int) for day,group in events.groupby('day')}
    for day in groups:
        if day not in daily.index or pd.isna(daily.loc[day,'event_count']):raise RuntimeError('Events found on a missing-count day')
    result=daily.copy()
    for column in ['last_2h_fraction','pair_excess_30m','pairs_within_30m']:result[column]=np.nan
    for day,row in result.iterrows():
        if pd.isna(row.event_count):continue
        n=float(row.event_count)
        if n<0 or n>SLOTS or not n.is_integer():raise RuntimeError(f'Invalid event count: {day}')
        slots=groups.get(day,np.array([],dtype=int))
        if len(slots)!=int(n):raise RuntimeError(f'Event list does not reproduce count on {day}')
        result.loc[day,['last_2h_fraction','pair_excess_30m','pairs_within_30m']]=slot_features(slots)
    return result


def features(daily):
    rv=daily.actual_RV
    return pd.DataFrame({'log_RV_lag1':np.log(rv.shift(1)),
        'log_mean_RV_7':np.log(rv.rolling(7,min_periods=7).mean().shift(1)),
        'log_mean_RV_30':np.log(rv.rolling(30,min_periods=30).mean().shift(1)),
        'log1p_count_lag1':np.log1p(daily.event_count).shift(1),
        'last_2h_fraction_lag1':daily.last_2h_fraction.shift(1),
        'pair_excess_30m_lag1':daily.pair_excess_30m.shift(1)})


def predict(daily,frozen):
    rv=daily.actual_RV;x=features(daily)
    base_valid=x.iloc[:,:4].notna().all(axis=1)
    if not base_valid.equals(x.notna().all(axis=1)):
        raise RuntimeError('Timing features changed the count-model training availability')
    p=pd.DataFrame({'actual_RV':rv,'HAR_reference':frozen.HAR_original.reindex(rv.index)},index=rv.index)
    for model in MODELS[1:]:p[model]=np.nan
    fitted={};rows=[];last_month=None
    for day in rv.index[rv.index>=pd.Timestamp('2023-01-01')]:
        month=str(day.to_period('M'))
        if month!=last_month:
            last_month=month
            valid=(rv.index<day)&(rv.index>=day-pd.Timedelta(days=WINDOW))&rv.notna()&base_valid
            if valid.sum()<250:raise RuntimeError(f'Too few training rows at {day}')
            response=np.log(rv.loc[valid].to_numpy(float))
            LOG.info('Monthly timing refit: %s | common training rows %s',day.date(),int(valid.sum()))
            for model,number in zip(MODELS[1:],[4,5,6]):
                matrix=np.column_stack([np.ones(valid.sum()),x.loc[valid].iloc[:,:number].to_numpy(float)])
                beta,_,rank,_=np.linalg.lstsq(matrix,response,rcond=None)
                if rank!=number+1:raise RuntimeError(f'Rank-deficient model {model} at {day}')
                smear=float(np.exp(response-matrix@beta).mean());fitted[model]=(beta,smear,number)
                row={'forecast_date':day,'model':model,'training_rows':int(valid.sum()),
                     'last_training_target':rv.index[valid].max(),'smearing_factor':smear}
                row.update({f'beta_{i}':float(value) for i,value in enumerate(beta)});rows.append(row)
        if base_valid.loc[day]:
            for model,(beta,smear,number) in fitted.items():
                value=float(np.exp(np.r_[1.,x.loc[day].iloc[:number].to_numpy(float)]@beta)*smear)
                if not np.isfinite(value) or value<=0:raise RuntimeError(f'Invalid forecast: {model} at {day}')
                p.loc[day,model]=max(value,1e-12)
    return p.loc['2023-01-01':].copy(),pd.DataFrame(rows),x


def qlike(actual,forecast):
    ratio=np.asarray(actual,float)/np.asarray(forecast,float)
    return np.maximum(ratio-np.log(ratio)-1,0)


def scores(predictions):
    rows=[]
    periods=[('validation_2023_descriptive',predictions.index.year==2023),
             ('evaluation_2024_onward',predictions.index.year>=2024)]
    periods += [(f'evaluation_{year}',predictions.index.year==year)
                for year in sorted(set(predictions.index.year)) if year>=2024]
    for period,mask in periods:
        group=predictions.loc[mask&predictions.scored_common]
        if group.empty:continue
        y=group.actual_RV.to_numpy(float)
        recency=float(qlike(y,group.HAR_counts_recency).mean());reference=float(qlike(y,group.HAR_reference).mean())
        for model in MODELS:
            f=group[model].to_numpy(float);loss=float(qlike(y,f).mean())
            rows.append({'period':period,'model':model,'n':len(group),'QLIKE':loss,
                'improvement_vs_recency_control_pct':100*(recency-loss)/recency,
                'improvement_vs_HAR_reference_pct':100*(reference-loss)/reference,
                'MAE_daily_volatility_percentage_points':float(np.abs(np.sqrt(y)-np.sqrt(f)).mean()*100)})
    return pd.DataFrame(rows)


def bootstrap(test):
    difference=np.column_stack([qlike(test.actual_RV,test[m])-qlike(test.actual_RV,test[CLUSTER]) for m in COMPARATORS])
    n=len(test);rows=[];samples={}
    for block in BLOCKS:
        rng=np.random.default_rng(SEED+block);draws=np.empty((REPS,len(COMPARATORS)))
        for begin in range(0,REPS,250):
            size=min(250,REPS-begin);starts=rng.integers(0,n-block+1,size=(size,int(np.ceil(n/block))))
            indexes=(starts[:,:,None]+np.arange(block)).reshape(size,-1)[:,:n]
            draws[begin:begin+size]=difference[indexes].mean(axis=1)
        samples[f'block_{block}']=draws
        for column,comparator in enumerate(COMPARATORS):
            low,high=np.quantile(draws[:,column],[.025,.975])
            rows.append({'comparator':comparator,'block_days':block,
                'mean_comparator_loss_minus_cluster':float(difference[:,column].mean()),
                'CI_low_95':float(low),'CI_high_95':float(high),
                'interval_entirely_favors_cluster':bool(low>0)})
    return pd.DataFrame(rows),samples


def checks():
    assert slot_features([])==(0.,0.,0)
    assert slot_features([287])==(1.,0.,0)
    assert np.isclose(slot_features([0,1])[1],1-UNIFORM_PAIR_PROB)
    assert np.isclose(slot_features([0,287])[1],-UNIFORM_PAIR_PROB)
    assert np.isclose(slot_features(np.arange(288))[1],0)
    dates=pd.date_range('2020-01-01',periods=100)
    daily=pd.DataFrame({'actual_RV':np.linspace(.0001,.001,100),'event_count':np.arange(100)%20,
        'last_2h_fraction':np.arange(100)%5/5,'pair_excess_30m':np.arange(100)%7/10},index=dates)
    changed=daily.copy();changed.iloc[60:]*=3
    assert np.allclose(features(daily).iloc[:61],features(changed).iloc[:61],equal_nan=True)
    return {'zero_and_single_event_cases':'PASS','known_close_and_far_pairs':'PASS',
            'uniform_full_occupancy_reference':'PASS','past_only_forecast_features':'PASS'}


def report(output,predictions,table,intervals,policy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    test=predictions.loc[(predictions.index.year>=2024)&predictions.scored_common]
    fig,ax=plt.subplots(figsize=(13,4))
    for first,second,label in [('HAR_counts_recency','HAR_counts','Recency minus counts'),
                               (CLUSTER,'HAR_counts_recency','Clustering increment beyond recency')]:
        ax.plot(test.index,np.cumsum(qlike(test.actual_RV,test[first])-qlike(test.actual_RV,test[second])),label=label)
    ax.axhline(0,color='black',lw=.6);ax.grid(alpha=.2);ax.legend()
    ax.set(title='Timing-feature increments: lower cumulative loss is better',ylabel='Cumulative QLIKE difference')
    fig.tight_layout();fig.savefig(output/'cumulative_loss_differences.png',dpi=170);plt.close(fig)
    text='<!doctype html><html><meta charset="utf-8"><title>Lee: timing-feature test</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:13px}section{overflow:auto}img{max-width:100%}p{line-height:1.6}</style><h1>Event timing beyond counts and recency</h1><p>'+policy+'</p>'
    for title,frame in [('Overall evaluation',table.loc[table.period.eq('evaluation_2024_onward')]),('All periods',table),('Exploratory paired intervals',intervals)]:
        text+='<h2>'+title+'</h2><section>'+frame.to_html(index=False,float_format=lambda v:f'{v:.6g}')+'</section>'
    (output/'report.html').write_text(text+'<img src="cumulative_loss_differences.png"></html>',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--counts',required=True);args=parser.parse_args()
    source=Path(args.counts).resolve();root=source.parents[1]
    output=root/'timing_experiments'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True,exist_ok=False)
    logging.Formatter.converter=time.gmtime
    logging.basicConfig(level=logging.INFO,format='%(asctime)sZ %(levelname)s %(message)s',handlers=[logging.FileHandler(output/'run.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    try:
        if json.loads((source/'status.json').read_text())['status']!='SUCCESS':raise RuntimeError('Count run status is not SUCCESS')
        manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
        source_hashes={}
        for name in ['daily_count_features.csv','events_5m.csv.gz','predictions.csv']:
            entries=[e for e in manifest['outputs'] if e['path'].replace('\\','/')==name]
            actual=sha(source/name)
            if len(entries)!=1 or actual!=entries[0]['sha256']:raise RuntimeError(f'Source hash check failed: {name}')
            source_hashes[name]=actual
        daily=pd.read_csv(source/'daily_count_features.csv',index_col='date',parse_dates=['date']).sort_index()
        if daily.index.duplicated().any() or not daily.index.equals(pd.date_range(daily.index.min(),daily.index.max(),freq='D')):
            raise RuntimeError('Daily input calendar is incomplete or duplicated')
        frozen=pd.read_csv(source/'predictions.csv',index_col='target_date',parse_dates=['target_date']).sort_index()
        policy=('The event threshold is unchanged from the completed count experiment. All new predictors use the previous UTC day. '
            'Recency is the fraction of that day event bars in its final two hours, with zero for a complete day containing no events. '
            'Clustering is the fraction of unordered event pairs at most 30 minutes apart, minus the corresponding pair probability '
            'for uniformly placed distinct events on the 288-slot day. Days with fewer than two events have clustering value zero. '
            'Pairs do not wrap across midnight. Missing-count days retain missing timing features. '
            'This reference removes the count-dependent expectation under uniform placement, but is not a fitted intraday-seasonality model. '
            'Both timing windows are fixed and not tuned on evaluation scores. '
            'Three nested models use identical training rows, monthly 1095-calendar-day refits and training-only smearing correction. '
            'The count-only model must reproduce the saved count forecasts. HAR_reference is the earlier saved HAR forecast. '
            'Primary clustering comparison: HAR_counts_recency_cluster versus HAR_counts_recency. '
            'The comparison with HAR_reference checks overall improvement over the strongest earlier benchmark. '
            'Evaluation is retrospective on exactly the same 2024-to-source-end dates; 2026 is partial. '
            'Bootstrap intervals are exploratory, pointwise, and not selection-adjusted. '
            'These are five-minute event-timing summaries, not fitted Hawkes parameters or evidence of causal self-excitation.')
        spec={'source_count_run':str(source),'source_hashes':source_hashes,'last_hours':2,'pair_window_minutes':30,
              'uniform_pair_probability':UNIFORM_PAIR_PROB,'refit':'monthly','training_window_days':WINDOW,
              'bootstrap_blocks':BLOCKS,'bootstrap_repetitions':REPS,'seed':SEED,'policy':policy}
        save_json(output/'specification.json',spec);save_json(output/'numerical_checks.json',checks())
        scripts=output/'scripts';scripts.mkdir();shutil.copy2(Path(__file__),scripts/'lee_timing.py')
        for name in ['Run-LeeTiming.ps1','timing_requirements.lock.txt']:
            path=root/'scripts'/name
            if path.exists():shutil.copy2(path,scripts/name)
        daily=timing_features(daily,source/'events_5m.csv.gz')
        daily.to_csv(output/'daily_timing_features.csv',index_label='date')
        predictions,fits,x=predict(daily,frozen)
        target=frozen.HAR_plus_counts.reindex(predictions.index)
        if not np.allclose(predictions.HAR_counts,target,rtol=1e-8,atol=1e-12,equal_nan=True):
            raise RuntimeError('Re-fitted count model does not reproduce saved forecasts')
        finite=target.notna()&predictions.HAR_counts.notna()
        save_json(output/'count_reproduction_check.json',{'status':'PASS','dates':int(finite.sum()),
            'max_absolute_difference':float(np.abs(predictions.loc[finite,'HAR_counts']-target.loc[finite]).max())})
        predictions['scored_common']=predictions[['actual_RV']+MODELS].notna().all(axis=1)
        values=predictions.loc[predictions.scored_common,['actual_RV']+MODELS].to_numpy(float)
        if not np.isfinite(values).all() or (values<=0).any():raise RuntimeError('Invalid scoring values')
        old_dates=frozen.index[(frozen.index.year>=2024)&frozen.scored_common.astype(str).str.lower().eq('true')]
        test=predictions.loc[(predictions.index.year>=2024)&predictions.scored_common]
        if not test.index.equals(old_dates) or not test.index.equals(pd.date_range(test.index.min(),test.index.max(),freq='D')):
            raise RuntimeError('Evaluation dates changed or are not consecutive')
        table=scores(predictions);intervals,samples=bootstrap(test)
        predictions['origin_date']=predictions.index-pd.Timedelta(days=1)
        predictions.to_csv(output/'predictions.csv',index_label='target_date');fits.to_csv(output/'monthly_model_fits.csv',index=False)
        x.to_csv(output/'forecast_features.csv',index_label='target_date');table.to_csv(output/'scores.csv',index=False)
        intervals.to_csv(output/'paired_bootstrap_intervals.csv',index=False);np.savez_compressed(output/'bootstrap_mean_differences.npz',**samples)
        report(output,predictions,table,intervals,policy)
        overall=table.loc[table.period.eq('evaluation_2024_onward')].sort_values('QLIKE')
        yearly=table.loc[table.period.str.match(r'evaluation_\d{4}$')].pivot(index='period',columns='model',values='QLIKE')
        text='BTC TIMING TEST COMPLETED\nCount-only forecast reproduction: PASS\n\n'+overall.to_string(index=False)+'\n\nYEARLY QLIKE\n'+yearly.to_string()+'\n\nPAIRED INTERVALS: POSITIVE FAVORS CLUSTER MODEL\n'+intervals.to_string(index=False)+'\n\n'+policy+f'\n\nREPORT: {output/"report.html"}'
        (output/'summary.txt').write_text(text,encoding='utf-8')
        save_json(output/'manifest.json',{'specification':spec,'python':sys.version,
            'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas','matplotlib']},
            'outputs':[{'path':str(p.relative_to(output)),'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]})
        save_json(output/'status.json',{'status':'SUCCESS'});print(text,flush=True)
    except Exception as exc:
        LOG.exception('Timing test failed');save_json(output/'status.json',{'status':'FAILED','error':str(exc)});print(f'FAILED_RUN_FOLDER: {output}',flush=True);raise


if __name__=='__main__':main()
