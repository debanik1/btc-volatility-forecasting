"""Validate and render the rounded, author-reported result tables without market data."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    with (ROOT/'results/reported'/name).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    rows = load('model_scores.csv')
    if len(rows) != 15:
        raise ValueError('Unexpected reported model-score row count')
    seen=set()
    for row in rows:
        key=(row['experiment'],row['model'])
        if key in seen or int(row['n']) != 1035 or not math.isfinite(float(row['QLIKE'])) or float(row['QLIKE']) <= 0:
            raise ValueError('Invalid or duplicate reported score')
        seen.add(key)
    baseline={r['model']:float(r['QLIKE']) for r in rows if r['experiment']=='baselines'}
    if min(baseline,key=baseline.get) != 'HAR_logRV_1_7_30':
        raise ValueError('Baseline ranking changed')
    for row in load('paired_intervals.csv'):
        low,mean,high=map(float,(row['CI_low_95'],row['mean_gain'],row['CI_high_95']))
        if not low <= mean <= high or int(row['block_days']) not in (7,14,30):
            raise ValueError('Invalid interval transcription')
    print('Reported-table checks: PASS (rounded console transcriptions; not a historical rerun)')
    if not args.check:
        print('\n| Experiment | Model | QLIKE |\n| --- | --- | ---: |')
        for row in rows:
            print(f"| {row['experiment']} | {row['model']} | {float(row['QLIKE']):.6f} |")


if __name__ == '__main__':
    main()
