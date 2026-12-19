"""Aggregate family-level counts before computing F1, avoiding duplicated durations."""
from collections import Counter
from reproduce import read_csv


def summary(rows, tolerance=25):
    groups = {}
    for r in rows:
        if int(r['tolerance_ms']) != tolerance:
            continue
        source = r['track'].split('/')[0]
        source = source if source in ('FirstTime7KA', 'overlay') else 'drums'
        key = source, r['method']
        counts = groups.setdefault(key, Counter())
        family = 'tonal' if r['family'] in ('piano', 'bass', 'lead') else 'drum'
        for k in ('reference', 'predicted', 'hits'):
            counts[family, k] += int(r[k])
            counts['all', k] += int(r[k])
    for key, counts in groups.items():
        for family in ('drum', 'tonal', 'all'):
            n, p, h = (counts[family, k] for k in ('reference','predicted','hits'))
            yield (*key, family, n, p, h, round(2*h/(n+p), 5) if n+p else None)


if __name__ == '__main__':
    for tol in (25, 50):
        print('ms source method group reference predicted hits F1')
        for row in summary(read_csv('groove_eval.csv'), tol):
            print(tol, *row)
