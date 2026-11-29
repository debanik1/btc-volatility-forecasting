"""Audit incomplete BTC days using cached source archives; standard library only."""
import argparse, csv, hashlib, io, json, math, shutil, zipfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, records, fields):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def missing_value(value):
    try:
        return not math.isfinite(float(value))
    except (ValueError, TypeError):
        return True


def clock(slot):
    return f'{slot * 5 // 60:02d}:{slot * 5 % 60:02d}'


def audit(source, output):
    processed = source / 'data/BTCUSDT_daily_features.csv'
    with processed.open(newline='', encoding='utf-8-sig') as stream:
        records = list(csv.DictReader(stream))
    if not records or 'complete_day' not in records[0]:
        raise ValueError('Processed BTC data or complete_day column is missing')
    dates = [row['date'][:10] for row in records]
    if len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError('Processed BTC dates are duplicated or unsorted')
    flagged = {row['date'][:10]: row for row in records
               if row['complete_day'].strip().lower() != 'true'}
    bars = {day: [] for day in flagged}
    archive_hashes = []
    for month in sorted({day[:7] for day in flagged}):
        path = source.parents[1] / 'data/raw/binance' / f'BTCUSDT-5m-{month}.zip'
        expected = path.with_suffix('.zip.CHECKSUM').read_text(encoding='utf-8-sig').split()[0].lower()
        actual = digest(path)
        if actual != expected:
            raise ValueError(f'Archive checksum mismatch: {path}')
        archive_hashes.append({'path': str(path), 'sha256': actual})
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith('.csv')]
            if len(names) != 1:
                raise ValueError(f'Expected one CSV: {path}')
            with archive.open(names[0]) as binary:
                for row in csv.reader(io.TextIOWrapper(binary, encoding='utf-8-sig')):
                    raw = int(row[0])
                    microseconds = raw if raw >= 100_000_000_000_000 else raw * 1000
                    stamp = datetime.fromtimestamp(microseconds / 1_000_000, timezone.utc)
                    day = stamp.date().isoformat()
                    if day in bars:
                        bars[day].append((microseconds, float(row[4])))

    details, gaps = [], []
    close_ok = {row['date'][:10]: row['complete_day'].strip().lower() == 'true' for row in records}
    for day, stored in sorted(flagged.items()):
        start = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * 1_000_000
        expected_times = {start + slot * 300_000_000 for slot in range(288)}
        counts = Counter(stamp for stamp, close in bars[day])
        missing_slots = [slot for slot in range(288) if start + slot * 300_000_000 not in counts]
        first_present = start in counts
        last_time = start + 287 * 300_000_000
        last_present = last_time in counts
        closing_matches = False
        if last_present:
            closing_matches = math.isclose(float(stored['close']),
                [close for stamp, close in bars[day] if stamp == last_time][-1], rel_tol=1e-12)
        close_ok[day] = last_present and closing_matches and counts[last_time] == 1
        ranges = []
        if missing_slots:
            begin = previous = missing_slots[0]
            for slot in missing_slots[1:] + [None]:
                if slot is not None and slot == previous + 1:
                    previous = slot
                    continue
                ranges.append(f'{clock(begin)}-{clock(previous + 1)}')
                gaps.append({'date': day, 'start_utc': clock(begin),
                             'end_utc_exclusive': clock(previous + 1),
                             'missing_bars': previous - begin + 1})
                if slot is not None:
                    begin = previous = slot
        details.append({'date': day, 'observed_bars': len(bars[day]),
                        'stored_bars': int(stored['bars']), 'missing_bars': len(missing_slots),
                        'duplicate_bars': sum(n - 1 for n in counts.values()),
                        'off_grid_bars': sum(n for t, n in counts.items() if t not in expected_times),
                        'first_bar_present': first_present, 'last_bar_present': last_present,
                        'stored_close_matches_last_bar': closing_matches,
                        'stored_RV_is_missing': missing_value(stored.get('rv_5m')),
                        'missing_intervals_utc': '; '.join(ranges)})

    affected = []
    for number, row in enumerate(records):
        if number == 0:
            continue
        day, previous = dates[number], dates[number - 1]
        consecutive = datetime.fromisoformat(day) - datetime.fromisoformat(previous) == timedelta(days=1)
        if not consecutive or not close_ok[day] or not close_ok[previous]:
            affected.append({'date': day, 'previous_date': previous,
                             'consecutive_calendar_days': consecutive,
                             'current_close_verified': close_ok[day],
                             'previous_close_verified': close_ok[previous]})

    fields = ['date', 'observed_bars', 'stored_bars', 'missing_bars', 'duplicate_bars',
              'off_grid_bars', 'first_bar_present', 'last_bar_present',
              'stored_close_matches_last_bar', 'stored_RV_is_missing', 'missing_intervals_utc']
    write_csv(output / 'incomplete_day_details.csv', details, fields)
    write_csv(output / 'missing_intervals.csv', gaps,
              ['date', 'start_utc', 'end_utc_exclusive', 'missing_bars'])
    write_csv(output / 'returns_requiring_review.csv', affected,
              ['date', 'previous_date', 'consecutive_calendar_days',
               'current_close_verified', 'previous_close_verified'])
    summary = {'source_run': str(source), 'processed_input_sha256': digest(processed),
               'daily_rows': len(records), 'incomplete_days': len(details),
               'incomplete_percent': 100 * len(details) / len(records),
               'incomplete_days_with_unverified_close': sum(not close_ok[day] for day in flagged),
               'returns_requiring_review': len(affected),
               'incomplete_days_with_nonmissing_RV': sum(not r['stored_RV_is_missing'] for r in details),
               'source_archives': archive_hashes}
    (output / 'audit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    text = [f'BTC INCOMPLETE-DAY AUDIT COMPLETED',
            f'Incomplete days: {len(details)}/{len(records)} ({summary["incomplete_percent"]:.3f}%)',
            f'Incomplete days with unverified closing price: {summary["incomplete_days_with_unverified_close"]}',
            f'Daily returns requiring review: {len(affected)}',
            f'Incomplete days incorrectly retaining RV: {summary["incomplete_days_with_nonmissing_RV"]}', '']
    for row in details:
        text.append(f'{row["date"]} | bars={row["observed_bars"]} | missing={row["missing_bars"]} | '
                    f'first={row["first_bar_present"]} | last={row["last_bar_present"]} | '
                    f'RV_missing={row["stored_RV_is_missing"]} | gaps={row["missing_intervals_utc"]}')
    text.append(f'RESULTS: {output}')
    report = '\n'.join(text)
    (output / 'audit_summary.txt').write_text(report, encoding='utf-8')
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    args = parser.parse_args()
    source = Path(args.source).resolve()
    output = source / 'audits' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), output / 'lee_audit.py')
    audit(source, output)


if __name__ == '__main__':
    main()
