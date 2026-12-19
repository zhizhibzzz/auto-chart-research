"""Audit the pure-backing negative ablation on the validation song paths.

Rebuild the guitar-only and backing-only unique flux reference sets from the
archived paths.csv, then compare full-input teacher with full-input
muted_negative at +/-25 ms by reference index.  Standard library only.
"""
import argparse
import bisect
import csv
from pathlib import Path

SONG = 'Metal madness'
SPLIT = 'validation'
GAP_MS = 50
TOL_MS = 25
MIN_SPACING_MS = 100
EXPECTED_POINTS = 431
FIELDS = ('group', 'reference_total', 'teacher_hits', 'muted_hits',
          'retained', 'lost', 'added', 'teacher_outside_both',
          'muted_outside_both')
REQUIRED = (('flux', 'no_backing'), ('flux', 'no_guitar'),
            ('teacher', 'full'), ('muted_negative', 'full'))


def load_paths(path):
    groups = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        expected = {'song', 'split', 'method', 'input', 'order', 'time_ms'}
        if reader.fieldnames is None or set(reader.fieldnames) != expected:
            raise ValueError('Unexpected paths.csv columns')
        for row in reader:
            if row['song'] != SONG or row['split'] != SPLIT:
                raise ValueError('Unexpected song or split in paths.csv')
            key = (row['method'], row['input'])
            groups.setdefault(key, []).append((int(row['order']),
                                               int(row['time_ms'])))
    paths = {}
    for key, pairs in groups.items():
        pairs.sort()
        orders = [order for order, _ in pairs]
        if orders != list(range(len(pairs))):
            raise ValueError(f'Non-contiguous path order: {key}')
        times = [time for _, time in pairs]
        if len(set(times)) != len(times):
            raise ValueError(f'Duplicate path point: {key}')
        if len(times) != EXPECTED_POINTS:
            raise ValueError(f'Expected {EXPECTED_POINTS} points: {key}')
        if any(b - a < MIN_SPACING_MS for a, b in zip(times, times[1:])):
            raise ValueError(f'Spacing below {MIN_SPACING_MS} ms: {key}')
        paths[key] = times
    missing = [key for key in REQUIRED if key not in paths]
    if missing:
        raise ValueError(f'Missing paths: {missing}')
    return paths


def unique_points(own, other, gap=GAP_MS):
    own = sorted(own)
    other = sorted(other)
    if not own or not other:
        return list(own)
    result = []
    for time in own:
        right = bisect.bisect_left(other, time)
        nearest = float('inf')
        if right < len(other):
            nearest = min(nearest, other[right] - time)
        if right:
            nearest = min(nearest, time - other[right - 1])
        if nearest > gap:
            result.append(time)
    return result


def hit_flags(picks, references, tol=TOL_MS):
    return [any(abs(pick - ref) <= tol for pick in picks)
            for ref in references]


def near_any(time, references, tol=TOL_MS):
    right = bisect.bisect_left(references, time)
    if right < len(references) and references[right] - time <= tol:
        return True
    return bool(right and time - references[right - 1] <= tol)


def outside_count(picks, references, tol=TOL_MS):
    references = sorted(references)
    return sum(not near_any(pick, references, tol) for pick in picks)


def audit(paths, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)

    guitar_refs = unique_points(paths[('flux', 'no_backing')],
                                paths[('flux', 'no_guitar')], GAP_MS)
    backing_refs = unique_points(paths[('flux', 'no_guitar')],
                                 paths[('flux', 'no_backing')], GAP_MS)
    if not guitar_refs or not backing_refs:
        raise ValueError('Empty unique reference set')
    # Unique reference sets must stay disjoint, with a margin for +/-25 ms.
    cross = min(abs(a - b) for a in guitar_refs for b in backing_refs)
    if cross <= 2 * TOL_MS:
        raise ValueError(f'Reference sets not mutually exclusive: {cross} ms')

    teacher = paths[('teacher', 'full')]
    muted = paths[('muted_negative', 'full')]
    before_g = hit_flags(teacher, guitar_refs)
    after_g = hit_flags(muted, guitar_refs)
    before_b = hit_flags(teacher, backing_refs)
    after_b = hit_flags(muted, backing_refs)
    for picks in (teacher, muted):
        for pick in picks:
            if (near_any(pick, guitar_refs) and
                    near_any(pick, backing_refs)):
                raise ValueError('A pick hits both reference sets')

    teacher_outside = outside_count(teacher, guitar_refs + backing_refs)
    muted_outside = outside_count(muted, guitar_refs + backing_refs)
    if sum(before_g) + sum(before_b) + teacher_outside != len(teacher):
        raise ValueError('teacher counts do not partition its path')
    if sum(after_g) + sum(after_b) + muted_outside != len(muted):
        raise ValueError('muted_negative counts do not partition its path')

    rows = []
    for group, references, before, after in (
            ('guitar_unique', guitar_refs, before_g, after_g),
            ('backing_unique', backing_refs, before_b, after_b)):
        retained = sum(a and b for a, b in zip(before, after))
        lost = sum(a and not b for a, b in zip(before, after))
        added = sum(not a and b for a, b in zip(before, after))
        rows.append({
            'group': group,
            'reference_total': len(references),
            'teacher_hits': sum(before),
            'muted_hits': sum(after),
            'retained': retained,
            'lost': lost,
            'added': added,
            'teacher_outside_both': teacher_outside,
            'muted_outside_both': muted_outside,
        })

    with output.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('paths', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new output path')
    try:
        rows = audit(load_paths(args.paths), args.output)
    except FileExistsError:
        cli.error('Use a new output path')
    for row in rows:
        print(row['group'], row['reference_total'],
              f"{row['teacher_hits']}->{row['muted_hits']}",
              f"retained={row['retained']}", f"lost={row['lost']}",
              f"added={row['added']}",
              f"outside={row['teacher_outside_both']}->{row['muted_outside_both']}")


if __name__ == '__main__':
    main()
