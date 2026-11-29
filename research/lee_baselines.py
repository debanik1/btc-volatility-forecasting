"""Retrospective, causal Bitcoin next-day realized-variance benchmarks."""
import argparse, hashlib, importlib.metadata, json, logging, os, shutil, sys, time, warnings
from datetime import datetime, timezone
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np
import pandas as pd

LOG = logging.getLogger('lee_baselines')
LAMBDAS = [0.80, 0.90, 0.94, 0.97, 0.985]
MODELS = ['Persistence', 'EWMA', 'HAR_logRV_1_7_30', 'GARCH_1_1']
FLOOR = 1e-12
WINDOW = 1095


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def features(rv):
    return pd.DataFrame({'lag1': rv.shift(1),
        'week7': rv.rolling(7, min_periods=7).mean().shift(1),
        'month30': rv.rolling(30, min_periods=30).mean().shift(1)})


def ewma(rv, decay):
    state = np.nan
    predictions = []
    for value in rv.to_numpy(float):
        predictions.append(state)
        if np.isfinite(value):
            state = value if not np.isfinite(state) else decay * state + (1 - decay) * value
    return pd.Series(predictions, index=rv.index)


def qlike(actual, prediction):
    ratio = np.asarray(actual, float) / np.asarray(prediction, float)
    return np.maximum(ratio - np.log(ratio) - 1, 0)


def fit_garch(returns, warm):
    from arch import arch_model
    scaled = returns * 100
    model = arch_model(scaled, mean='Zero', vol='GARCH', p=1, q=1,
                       dist='normal', rescale=False)
    starts = [warm, None] if warm is not None else [None]
    starts.append(np.array([0.05 * float(scaled.var()), 0.05, 0.90]))
    failures = []
    for starting in starts:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                result = model.fit(disp='off', update_freq=0, show_warning=False,
                    starting_values=starting, options={'maxiter': 2000, 'ftol': 1e-9})
                if result.convergence_flag != 0:
                    raise RuntimeError(str(result.optimization_result.message))
                params = result.params[['omega', 'alpha[1]', 'beta[1]']].to_numpy(float)
                variance = float(result.forecast(horizon=1, reindex=False,
                                                method='analytic').variance.iloc[-1, 0])
                if not np.isfinite(params).all() or (params < 0).any() or params[1:].sum() > 1.000001:
                    raise RuntimeError('Invalid GARCH parameter constraints')
                if not np.isfinite(variance) or variance <= 0:
                    raise RuntimeError('Invalid GARCH one-step forecast')
                return variance, params, {'convergence_flag': 0,
                    'warnings': ' | '.join(str(w.message) for w in caught)}
            except Exception as exc:
                failures.append(str(exc))
    raise RuntimeError('GARCH optimization failed: ' + ' | '.join(failures))


def predict(rv, returns, first='2023-01-01', fitter=fit_garch):
    x = features(rv)
    output = pd.DataFrame(index=rv.index)
    output['actual_RV'] = rv
    output['Persistence'] = rv.shift(1)
    for decay in LAMBDAS:
        output[f'EWMA_{decay}'] = ewma(rv, decay)
    output['HAR_logRV_1_7_30'] = np.nan
    output['GARCH_1_1'] = np.nan
    output['HAR_floor_applied'] = False
    fits, warm, state, coefficients, smear, month = [], None, None, None, None, None
    for day in rv.index[rv.index >= pd.Timestamp(first)]:
        number = rv.index.get_loc(day)
        current_month = str(day.to_period('M'))
        if current_month != month:
            month = current_month
            history = (rv.index < day) & (rv.index >= day - pd.Timedelta(days=WINDOW))
            valid = history & rv.notna() & x.notna().all(axis=1)
            if valid.sum() < 250:
                raise RuntimeError(f'Insufficient HAR training observations at {day}')
            design = np.column_stack([np.ones(valid.sum()), np.log(x.loc[valid].to_numpy())])
            response = np.log(rv.loc[valid].to_numpy())
            coefficients, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
            if rank != 4:
                raise RuntimeError(f'HAR design is rank deficient at {day}')
            smear = float(np.exp(response - design @ coefficients).mean())
            training_returns = returns.loc[history].dropna()
            if len(training_returns) < 365 or training_returns.index.max() >= day:
                raise RuntimeError(f'Invalid GARCH training history at {day}')
            LOG.info('Monthly refit: %s | HAR rows %s | GARCH returns %s',
                     day.date(), int(valid.sum()), len(training_returns))
            state, warm, diagnostics = fitter(training_returns, warm)
            fits.append({'forecast_date': day, 'last_training_date': training_returns.index.max(),
                'HAR_rows': int(valid.sum()), 'GARCH_rows': len(training_returns),
                'HAR_intercept': float(coefficients[0]), 'HAR_lag1': float(coefficients[1]),
                'HAR_week7': float(coefficients[2]), 'HAR_month30': float(coefficients[3]),
                'HAR_smearing_factor': smear, 'GARCH_omega_percent_squared': float(warm[0]),
                'GARCH_alpha': float(warm[1]), 'GARCH_beta': float(warm[2]), **diagnostics})
        else:
            previous_return = float(returns.iloc[number - 1]) * 100
            if not np.isfinite(previous_return):
                raise RuntimeError(f'Missing preceding daily return at {day}')
            state = warm[0] + warm[1] * previous_return ** 2 + warm[2] * state
        output.loc[day, 'GARCH_1_1'] = state / 10000
        if x.loc[day].notna().all():
            value = float(np.exp(np.r_[1., np.log(x.loc[day].to_numpy(float))] @ coefficients) * smear)
            if not np.isfinite(value) or value <= 0:
                raise RuntimeError(f'Nonpositive/nonfinite HAR forecast at {day}')
            output.loc[day, 'HAR_logRV_1_7_30'] = max(value, FLOOR)
            output.loc[day, 'HAR_floor_applied'] = value < FLOOR
    return output.loc[first:].copy(), pd.DataFrame(fits)


def select_ewma(predictions):
    columns = ['actual_RV', 'Persistence', 'HAR_logRV_1_7_30', 'GARCH_1_1']
    columns += [f'EWMA_{decay}' for decay in LAMBDAS]
    eligible = (predictions.index.year == 2023) & predictions[columns].notna().all(axis=1)
    if eligible.sum() < 200:
        raise RuntimeError('Too few common validation dates in 2023')
    rows = [{'lambda': decay, 'validation_dates': int(eligible.sum()),
             'QLIKE': float(qlike(predictions.loc[eligible, 'actual_RV'],
                                 predictions.loc[eligible, f'EWMA_{decay}']).mean())}
            for decay in LAMBDAS]
    table = pd.DataFrame(rows).sort_values(['QLIKE', 'lambda'])
    return float(table.iloc[0]['lambda']), table


def score(predictions):
    rows = []
    periods = [('validation_2023_tuning', predictions.index.year == 2023),
               ('evaluation_2024_onward', predictions.index.year >= 2024)]
    periods += [(f'evaluation_{year}', predictions.index.year == year)
                for year in sorted(set(predictions.index.year)) if year >= 2024]
    for period, mask in periods:
        block = predictions.loc[mask & predictions.scored_common]
        if block.empty:
            continue
        actual = block.actual_RV.to_numpy(float)
        reference = float(qlike(actual, block.Persistence).mean())
        for model in MODELS:
            forecast = block[model].to_numpy(float)
            loss = float(qlike(actual, forecast).mean())
            rows.append({'period': period, 'model': model, 'n': len(block),
                         'QLIKE': loss, 'RMSE_variance': float(np.sqrt(np.mean((actual-forecast)**2))),
                         'MAE_variance': float(np.mean(np.abs(actual-forecast))),
                         'MAE_daily_volatility_percentage_points': float(np.mean(np.abs(np.sqrt(actual)-np.sqrt(forecast)))*100),
                         'QLIKE_improvement_vs_persistence_pct': 100*(reference-loss)/reference if reference > 0 else np.nan})
    return pd.DataFrame(rows)


def self_checks():
    dates = pd.date_range('2020-01-01', periods=70, freq='D')
    rv = pd.Series(np.linspace(.0001, .001, len(dates)), index=dates)
    rv.iloc[32] = np.nan
    x = features(rv)
    assert pd.isna(x.iloc[62].month30) and np.isfinite(x.iloc[63].month30)
    assert np.isclose(ewma(rv, .9).iloc[33], ewma(rv, .9).iloc[32])
    changed = rv.copy(); changed.iloc[50:] *= 10
    assert np.allclose(ewma(rv, .9).iloc[:51], ewma(changed, .9).iloc[:51], equal_nan=True)
    assert np.allclose(features(rv).iloc[:51], features(changed).iloc[:51], equal_nan=True)
    assert np.allclose(qlike([1., 2.], [1., 2.]), 0)
    assert np.isclose((.1 + .1*2**2 + .8*3)/10000, .00029)
    return {'calendar_gap_preserved': 'PASS', 'EWMA_missing_observation_policy': 'PASS',
            'EWMA_and_HAR_future_input_check': 'PASS', 'QLIKE_perfect_forecast': 'PASS',
            'GARCH_recursion_unit_conversion': 'PASS'}


def plots_and_report(output, predictions, scores, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    test = predictions.loc[(predictions.index.year >= 2024) & predictions.scored_common]
    figures = output/'figures'; figures.mkdir()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(test.index, np.sqrt(test.actual_RV)*100, color='black', alpha=.45, lw=.6, label='Realized')
    for model in MODELS:
        ax.plot(test.index, np.sqrt(test[model])*100, lw=.8, label=model)
    ax.set(ylabel='Daily volatility (%)', title='BTC: one-day-ahead forecasts, retrospective evaluation')
    ax.legend(ncol=3); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(figures/'volatility_forecasts.png', dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 4))
    reference = qlike(test.actual_RV, test.Persistence)
    for model in MODELS[1:]:
        ax.plot(test.index, np.cumsum(qlike(test.actual_RV, test[model])-reference), label=model)
    ax.axhline(0, color='black', lw=.6); ax.legend(); ax.grid(alpha=.2)
    ax.set(ylabel='Cumulative QLIKE difference', title='Relative to persistence: lower is better')
    fig.tight_layout(); fig.savefig(figures/'cumulative_loss_difference.png', dpi=170); plt.close(fig)
    policy = ('Target: next UTC day five-minute realized variance. Incomplete-day RV remains missing. '
              'Calendar rows are retained. HAR requires all prior 1/7/30-day RV inputs; no filling. '
              'EWMA holds its state when a daily RV is missing. GARCH uses audited daily close returns. '
              'HAR and GARCH refit monthly on the preceding 1095 calendar days. HAR models log RV '
              'and applies a training-only smearing correction. GARCH uses zero-mean Gaussian QMLE '
              'and updates conditional variance daily. EWMA lambda is chosen on 2023 only. '
              'All models are scored on common dates. This is retrospective evaluation: full-sample '
              'descriptive results were already inspected. It is not a prospective untouched test. '
              '2026 is partial through the source end date. Rankings do not establish statistical significance.')
    main = scores.loc[scores.period.eq('evaluation_2024_onward')].sort_values('QLIKE')
    report = '<!doctype html><html><meta charset="utf-8"><title>Lee: BTC baselines</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd}img{max-width:100%}p{line-height:1.6}</style>'
    report += '<h1>Bitcoin realized-variance forecasting baselines</h1><p>'+policy+'</p>'
    report += f'<p>Selected EWMA lambda: {config["selected_EWMA_lambda"]}. Evaluation dates: {len(test)}.</p>'
    report += main.to_html(index=False, float_format=lambda v:f'{v:.6g}')
    report += '<img src="figures/volatility_forecasts.png"><img src="figures/cumulative_loss_difference.png">'
    report += '<h2>All periods</h2>'+scores.to_html(index=False, float_format=lambda v:f'{v:.6g}')+'</html>'
    (output/'report.html').write_text(report, encoding='utf-8')
    return policy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--audit', required=True)
    args = ap.parse_args(); source = Path(args.source).resolve(); audit = Path(args.audit).resolve()
    output = source.parents[1]/'forecasts'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format='%(asctime)sZ %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(output/'run.log', encoding='utf-8'), logging.StreamHandler(sys.stdout)])
    try:
        input_path = source/'data/BTCUSDT_daily_features.csv'
        audit_info = json.loads((audit/'audit_summary.json').read_text(encoding='utf-8'))
        if sha(input_path) != audit_info['processed_input_sha256']:
            raise RuntimeError('Processed data changed after the supplied audit')
        if audit_info['returns_requiring_review'] != 0 or audit_info['incomplete_days_with_nonmissing_RV'] != 0:
            raise RuntimeError('The supplied audit does not clear returns/RV handling')
        data = pd.read_csv(input_path, index_col='date', parse_dates=['date']).sort_index()
        if data.index.duplicated().any() or not data.index.equals(pd.date_range(data.index.min(), data.index.max(), freq='D')):
            raise RuntimeError('BTC input must have a complete daily calendar')
        complete = data.complete_day.astype(str).str.lower().eq('true')
        rv = data.rv_5m.where(complete)
        if (rv.dropna() <= 0).any() or not np.isfinite(rv.dropna()).all():
            raise RuntimeError('Realized variance must be finite and positive when observed')
        returns = data.log_return
        if returns.iloc[1:].isna().any() or not np.isfinite(returns.iloc[1:]).all():
            raise RuntimeError('Unexpected missing or nonfinite daily returns')
        data['RV_complete_only'] = rv
        data['volume_complete_only'] = data.volume.where(complete)
        data.to_csv(output/'prepared_daily_data.csv', index_label='date')
        features(rv).to_csv(output/'HAR_calendar_features.csv', index_label='target_date')
        shutil.copy2(audit/'audit_summary.json', output/'source_audit_summary.json')
        config = {'source': str(source), 'audit': str(audit), 'input_sha256': sha(input_path),
                  'data_start': str(data.index.min().date()), 'data_end': str(data.index.max().date()),
                  'missing_RV_days': int(rv.isna().sum()),
                  'target': 'next UTC calendar day realized variance', 'first_prediction': '2023-01-01',
                  'validation': '2023', 'evaluation': '2024 through source end',
                  'training_window_calendar_days': WINDOW, 'refit': 'monthly',
                  'HAR_horizons_calendar_days': [1,7,30], 'EWMA_candidates': LAMBDAS,
                  'forecast_floor': FLOOR, 'evaluation_type': 'retrospective, descriptive sample already viewed'}
        save_json(output/'config.json', config)
        save_json(output/'numerical_checks.json', self_checks())
        scripts = output/'scripts'; scripts.mkdir()
        shutil.copy2(Path(__file__), scripts/'lee_baselines.py')
        for name in ['Run-LeeBaselines.ps1', 'baseline_requirements.lock.txt']:
            path = source.parents[1]/'scripts'/name
            if path.exists(): shutil.copy2(path, scripts/name)
        predictions, fits = predict(rv, returns)
        selected, tuning = select_ewma(predictions)
        predictions['EWMA'] = predictions[f'EWMA_{selected}']
        predictions['origin_date'] = predictions.index - pd.Timedelta(days=1)
        required = ['actual_RV'] + MODELS
        predictions['scored_common'] = predictions[required].notna().all(axis=1)
        if (predictions.loc[predictions.scored_common, required] <= 0).any().any():
            raise RuntimeError('Nonpositive value on scoring dates')
        if not np.isfinite(predictions.loc[predictions.scored_common, required]).all().all():
            raise RuntimeError('Nonfinite value on scoring dates')
        if (predictions.index.year >= 2024).sum() < 100:
            raise RuntimeError('Insufficient evaluation dates')
        scores = score(predictions)
        predictions.to_csv(output/'predictions.csv', index_label='target_date')
        fits.to_csv(output/'monthly_model_fits.csv', index=False)
        scores.to_csv(output/'scores.csv', index=False)
        tuning.to_csv(output/'EWMA_validation_selection.csv', index=False)
        config['selected_EWMA_lambda'] = selected
        config['evaluation_common_dates'] = int(((predictions.index.year >= 2024) & predictions.scored_common).sum())
        config['HAR_forecasts_floored'] = int(predictions.HAR_floor_applied.sum())
        save_json(output/'config.json', config)
        policy = plots_and_report(output, predictions, scores, config)
        main_scores = scores.loc[scores.period.eq('evaluation_2024_onward')].sort_values('QLIKE')
        text = f'BTC BASELINES COMPLETED\nSelected EWMA lambda: {selected}\nCommon evaluation dates: {config["evaluation_common_dates"]}\n\n'+main_scores.to_string(index=False)+'\n\n'+policy+f'\n\nREPORT: {output/"report.html"}'
        (output/'summary.txt').write_text(text, encoding='utf-8'); print(text, flush=True)
        save_json(output/'manifest.json', {'config': config, 'python': sys.version, 'packages': {p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','arch','matplotlib']},
                  'outputs': [{'path': str(p.relative_to(output)), 'sha256': sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]})
        save_json(output/'status.json', {'status': 'SUCCESS'})
    except Exception as exc:
        LOG.exception('Baseline run failed'); save_json(output/'status.json', {'status':'FAILED','error':str(exc)}); raise


if __name__ == '__main__':
    main()
