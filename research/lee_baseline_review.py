"""Yearly stability and exploratory paired block-bootstrap loss intervals."""
import argparse, hashlib, importlib.metadata, json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ['Persistence', 'EWMA', 'HAR_logRV_1_7_30', 'GARCH_1_1']
HAR = 'HAR_logRV_1_7_30'
OTHERS = ['Persistence', 'EWMA', 'GARCH_1_1']
BLOCKS = [7, 14, 30]
REPS = 5000
SEED = 20261115


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def qlike(actual, forecast):
    ratio = np.asarray(actual) / np.asarray(forecast)
    return np.maximum(ratio - np.log(ratio) - 1, 0)


def bootstrap_means(differences, block, repetitions, seed):
    n, k = differences.shape
    if n < block:
        raise ValueError('Too few dates for block bootstrap')
    rng = np.random.default_rng(seed)
    number_of_blocks = int(np.ceil(n / block))
    result = np.empty((repetitions, k))
    for begin in range(0, repetitions, 250):
        size = min(250, repetitions - begin)
        starts = rng.integers(0, n - block + 1, size=(size, number_of_blocks))
        indexes = (starts[:, :, None] + np.arange(block)).reshape(size, -1)[:, :n]
        result[begin:begin+size] = differences[indexes].mean(axis=1)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    if json.loads((run/'status.json').read_text())['status'] != 'SUCCESS':
        raise RuntimeError('Baseline run does not have SUCCESS status')
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    for name in ['predictions.csv', 'scores.csv']:
        matches = [r for r in manifest['outputs'] if r['path'].replace('\\', '/') == name]
        if len(matches) != 1 or sha(run/name) != matches[0]['sha256']:
            raise RuntimeError(f'Source-file hash check failed: {name}')
    predictions = pd.read_csv(run/'predictions.csv', index_col='target_date', parse_dates=['target_date']).sort_index()
    common = predictions.scored_common.astype(str).str.lower().eq('true')
    data = predictions.loc[(predictions.index.year >= 2024) & common].copy()
    if data.empty or data.index.duplicated().any():
        raise RuntimeError('No evaluation data, or duplicate target dates')
    if not data.index.equals(pd.date_range(data.index.min(), data.index.max(), freq='D')):
        raise RuntimeError('Common evaluation dates have gaps; calendar-aware resampling is required')
    values = data[['actual_RV']+MODELS].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise RuntimeError('Evaluation values must be positive and finite')
    losses = pd.DataFrame({m: qlike(data.actual_RV, data[m]) for m in MODELS}, index=data.index)
    source_scores = pd.read_csv(run/'scores.csv')
    overall, yearly = [], []
    for model in MODELS:
        observed = float(losses[model].mean())
        saved = source_scores.loc[source_scores.period.eq('evaluation_2024_onward') & source_scores.model.eq(model)]
        if len(saved) != 1 or not np.isclose(observed, float(saved.iloc[0].QLIKE), rtol=1e-8, atol=1e-12):
            raise RuntimeError(f'Recomputed loss does not match saved scores: {model}')
        overall.append({'model': model, 'n': len(data), 'QLIKE': observed,
            'MAE_daily_volatility_percentage_points': float(np.abs(np.sqrt(data.actual_RV)-np.sqrt(data[model])).mean()*100)})
        for year, group in losses.groupby(losses.index.year):
            reference = float(group.Persistence.mean())
            yearly.append({'year': int(year), 'model': model, 'n': len(group),
                          'first_date': str(group.index.min().date()), 'last_date': str(group.index.max().date()),
                          'QLIKE': float(group[model].mean()),
                          'improvement_vs_persistence_pct': 100*(reference-group[model].mean())/reference})
    differences = pd.DataFrame({m: losses[m]-losses[HAR] for m in OTHERS}, index=data.index)
    samples = {}
    intervals = []
    for block in BLOCKS:
        boot = bootstrap_means(differences.to_numpy(), block, REPS, SEED+block)
        samples[f'block_{block}'] = boot
        for number, comparator in enumerate(OTHERS):
            low, high = np.quantile(boot[:, number], [.025, .975])
            diff = differences[comparator]
            intervals.append({'comparator': comparator, 'block_days': block, 'bootstrap_repetitions': REPS,
                'mean_other_loss_minus_HAR': float(diff.mean()), 'CI_low_95': float(low), 'CI_high_95': float(high),
                'interval_entirely_favors_HAR': bool(low > 0),
                'HAR_lower_loss_day_pct': float((diff > 0).mean()*100)})
    checks = bootstrap_means(np.tile([.1, -.2, 0.], (73, 1)), 14, 100, SEED)
    if not np.allclose(checks, [.1, -.2, 0.]):
        raise RuntimeError('Bootstrap constant-difference numerical check failed')
    output = run/'reviews'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), output/'lee_baseline_review.py')
    launcher = run.parents[1]/'scripts/Review-LeeBaselines.ps1'
    if launcher.exists(): shutil.copy2(launcher, output/launcher.name)
    overall = pd.DataFrame(overall).sort_values('QLIKE')
    yearly = pd.DataFrame(yearly)
    intervals = pd.DataFrame(intervals)
    overall.to_csv(output/'overall_recomputed.csv', index=False)
    yearly.to_csv(output/'yearly_scores.csv', index=False)
    intervals.to_csv(output/'paired_bootstrap_intervals.csv', index=False)
    losses.to_csv(output/'daily_QLIKE_losses.csv', index_label='target_date')
    differences.to_csv(output/'daily_paired_loss_differences.csv', index_label='target_date')
    np.savez_compressed(output/'bootstrap_mean_differences.npz', **samples)
    yearly_table = yearly.pivot(index='year', columns='model', values='QLIKE')[MODELS]
    note = ('Positive other-loss-minus-HAR means HAR has lower QLIKE loss. '
            'Intervals are exploratory 95% percentile moving-block bootstrap intervals, using paired dates, '
            '5000 replications and 7/14/30-day blocks. Temporal dependence is approximated within blocks. '
            'Intervals are pointwise, not adjusted for selecting HAR after inspecting the four-model ranking '
            'or for multiple comparisons. Full-sample resampling assumes sufficient stability; the yearly '
            'results should be inspected alongside it. This analysis evaluates the saved forecast losses, '
            'not the uncertainty of retraining the entire model-selection pipeline. 2026 is partial. '
            'No models are retrained and no forecast specifications are changed.')
    config = {'source_run': str(run), 'prediction_sha256': sha(run/'predictions.csv'),
        'evaluation_dates': len(data), 'first_date': str(data.index.min().date()),
        'last_date': str(data.index.max().date()), 'blocks': BLOCKS, 'repetitions': REPS,
        'seed_rule': '20261115 + block length', 'difference_column_order': OTHERS, 'interpretation': note}
    report = '<!doctype html><html><meta charset="utf-8"><title>Lee: benchmark stability</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{padding:9px;border-bottom:1px solid #ddd}section{overflow:auto}p{line-height:1.6}</style><h1>Benchmark stability review</h1><p>'+note+'</p>'
    for title, table in [('Overall', overall), ('Yearly QLIKE', yearly_table.reset_index()), ('Paired bootstrap intervals', intervals)]:
        report += '<h2>'+title+'</h2><section>'+table.to_html(index=False, float_format=lambda x:f'{x:.6g}')+'</section>'
    (output/'report.html').write_text(report+'</html>', encoding='utf-8')
    text = 'BTC BASELINE STABILITY REVIEW COMPLETED\n\nYEARLY QLIKE: LOWER IS BETTER\n'+yearly_table.to_string(float_format=lambda x:f'{x:.6f}')
    text += '\n\nPAIRED BOOTSTRAP: POSITIVE DIFFERENCE FAVORS HAR\n'+intervals.to_string(index=False)
    text += '\n\n'+note+f'\n\nREPORT: {output/"report.html"}'
    (output/'summary.txt').write_text(text, encoding='utf-8')
    (output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps({'config':config, 'python':sys.version,
        'packages':{p:importlib.metadata.version(p) for p in ['numpy','pandas']},
        'outputs':[{'path':str(p.relative_to(output)), 'sha256':sha(p)} for p in sorted(output.rglob('*')) if p.is_file()]}, indent=2), encoding='utf-8')
    print(text, flush=True)


if __name__ == '__main__':
    main()
