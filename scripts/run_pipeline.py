"""Run the preserved research stages in separate processes and record exact outputs."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGES = ('data','audit','baselines','review','counts','timing','intraday','stress')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    temporary.replace(path)


def run_stage(script, args, parent, required):
    before = set(parent.iterdir()) if parent.exists() else set()
    subprocess.run([sys.executable, '-u', str(REPO/'research'/script), *map(str,args)], check=True)
    added = [p for p in parent.iterdir() if p.is_dir() and p not in before]
    if len(added) != 1:
        raise RuntimeError(f'Expected exactly one new output directory under {parent}; found {len(added)}')
    result = added[0]
    for name in required:
        if not (result/name).is_file():
            raise RuntimeError(f'Missing stage output: {result/name}')
    status = result/'status.json'
    if status.exists() and json.loads(status.read_text())['status'] != 'SUCCESS':
        raise RuntimeError(f'Unsuccessful stage: {result}')
    return str(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='External data/results directory; not the repository')
    parser.add_argument('--start', default='2020-01-01')
    parser.add_argument('--end', default='2026-10-31')
    parser.add_argument('--through', choices=STAGES, default='stress')
    parser.add_argument('--stress-day', default='2025-10-10')
    parser.add_argument('--resume', type=Path, help='Resume an explicitly identified session JSON')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if root == REPO or REPO in root.parents or root in REPO.parents:
        parser.error('Use a separate directory for data/results; keep large outputs outside the repository.')
    if args.start != '2020-01-01':
        parser.error('This reproduction runner fixes the historical start at 2020-01-01.')
    end = date.fromisoformat(args.end)
    import calendar
    if end.day != calendar.monthrange(end.year,end.month)[1]:
        parser.error('--end must be a calendar month end.')
    if args.through == 'stress' and date.fromisoformat(args.stress_day).toordinal()+1 > end.toordinal():
        parser.error('The stress audit needs the stress day and following day in the dataset.')
    root.mkdir(parents=True, exist_ok=True)
    snapshots = root/'scripts'
    snapshots.mkdir(exist_ok=True)
    for source in [*sorted((REPO/'research').glob('*.py')), REPO/'requirements.txt', Path(__file__)]:
        shutil.copy2(source,snapshots/source.name)
    lock = subprocess.run([sys.executable,'-m','pip','freeze'], capture_output=True,text=True,check=True).stdout
    (snapshots/'requirements.lock.txt').write_text(lock,encoding='utf-8')
    if args.resume:
        session = args.resume.resolve()
        state = json.loads(session.read_text(encoding='utf-8'))
        if state['root'] != str(root) or state['start'] != args.start or state['end'] != args.end or state['stress_day'] != args.stress_day:
            parser.error('Resume arguments must match the original session root, dates and stress day.')
        current = {str(p.relative_to(REPO)):digest(p) for p in sorted((REPO/'research').glob('*.py'))}
        if state['research_sha256'] != current:
            parser.error('Research code changed since this session; start a new session.')
    else:
        session = root/('pipeline_state_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json')
        state = {'root':str(root),'start':args.start,'end':args.end,'stress_day':args.stress_day,
                 'created_UTC':datetime.now(timezone.utc).isoformat(),'stages':{},
                 'research_sha256':{str(p.relative_to(REPO)):digest(p) for p in sorted((REPO/'research').glob('*.py'))}}
    write(session,state)
    print('SESSION: '+str(session),flush=True)
    try:
        for stage in STAGES[:STAGES.index(args.through)+1]:
            if stage in state['stages']:
                if not Path(state['stages'][stage]).is_dir():
                    raise RuntimeError(f'Saved stage directory is unavailable: {stage}')
                continue
            s = state['stages']
            if stage == 'data':
                result = run_stage('lee_pilot.py',['--root',root,'--start',args.start,'--end',args.end],root/'runs',['status.json','manifest.json'])
            elif stage == 'audit':
                result = run_stage('lee_audit.py',['--source',s['data']],Path(s['data'])/'audits',['audit_summary.json'])
            elif stage == 'baselines':
                result = run_stage('lee_baselines.py',['--source',s['data'],'--audit',s['audit']],root/'forecasts',['predictions.csv','status.json'])
            elif stage == 'review':
                result = run_stage('lee_baseline_review.py',['--run',s['baselines']],Path(s['baselines'])/'reviews',['paired_bootstrap_intervals.csv','manifest.json'])
            elif stage == 'counts':
                result = run_stage('lee_counts.py',['--baseline',s['baselines']],root/'count_experiments',['predictions.csv','status.json'])
            elif stage == 'timing':
                result = run_stage('lee_timing.py',['--counts',s['counts']],root/'timing_experiments',['predictions.csv','status.json'])
            elif stage == 'intraday':
                result = run_stage('lee_late_rv.py',['--timing',s['timing']],root/'intraday_control_experiments',['predictions.csv','status.json'])
            else:
                parent = Path(s['intraday'])/'reviews'
                output = parent/('stress_day_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
                subprocess.run([sys.executable,'-u',str(REPO/'research/lee_stress_day_audit.py'),
                                '--run',s['intraday'],'--out',str(output),'--day',args.stress_day],check=True)
                if json.loads((output/'status.json').read_text())['status'] != 'SUCCESS':
                    raise RuntimeError('Stress audit failed')
                result = str(output)
            state['stages'][stage] = result
            write(session,state)
            print(f'STAGE {stage}: {result}',flush=True)
        state['completed_through'] = args.through
        state.pop('last_error',None)
        write(session,state)
    except Exception as exc:
        state['last_error'] = str(exc)
        write(session,state)
        print('FAILED SESSION: '+str(session),file=sys.stderr)
        raise


if __name__ == '__main__':
    main()
