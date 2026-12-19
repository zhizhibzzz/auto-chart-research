"""Summarize guitar-source common-reference motion results on four external songs.

Reads the archived 192-row per-song table, validates its keys, denominators,
and two-direction consistency, then writes 40 rows (4 models x 2 groups x
all-four / leave-one-song-out). Existing output files are never overwritten.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

INPUT_FIELDS = (
    'song', 'method', 'group', 'source', 'lag_ms', 'n',
    'original_here', 'original_shifted', 'changed_here',
    'changed_shifted', 'paired_moved', 'paired_stayed',
    'paired_both_directions',
)
INT_FIELDS = INPUT_FIELDS[4:]
OUTPUT_FIELDS = (
    'scope', 'excluded_song', 'group', 'method', 'n', 'net_pp',
    'paired_both', 'original_here', 'paired_both_over_n_macro_pct',
    'paired_both_over_n_total_pct',
    'paired_both_over_original_here_pct',
)
SONGS = ('armygeddon', 'chaos_god', 'internal_degeneration',
         'mutilated_mime')
METHODS = ('frame', 'displaced', 'teacher', 'muted_negative')
GROUPS = ('guitar_unique', 'backing_unique')
SOURCES = ('guitar', 'backing', 'both')
LAGS = (-50, 50)


def load_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != INPUT_FIELDS:
            raise ValueError('Unexpected input columns')
        rows = list(reader)
    if len(rows) != 192:
        raise ValueError(f'Expected 192 rows, found {len(rows)}')
    for line, row in enumerate(rows, 2):
        try:
            for field in INT_FIELDS:
                row[field] = int(row[field])
        except ValueError as exc:
            raise ValueError(f'Non-integer count on line {line}') from exc
        if row['lag_ms'] not in LAGS:
            raise ValueError(f'Unexpected lag on line {line}')
        if any(row[field] < 0 or row[field] > row['n']
               for field in INT_FIELDS[1:]):
            raise ValueError(f'Count outside 0..n on line {line}')

    keys = [(row['song'], row['method'], row['group'],
             row['source'], row['lag_ms']) for row in rows]
    if len(set(keys)) != 192:
        raise ValueError('Duplicate input keys')
    expected = {(song, method, group, source, lag)
                for song in SONGS for method in METHODS
                for group in GROUPS for source in SOURCES for lag in LAGS}
    if set(keys) != expected:
        raise ValueError('Input key grid is incomplete or unexpected')

    denominators = defaultdict(set)
    paired = {}
    for row in rows:
        denominators[(row['song'], row['group'])].add(row['n'])
        paired[(row['song'], row['method'], row['group'],
                row['source'], row['lag_ms'])] = row
    if any(len(values) != 1 for values in denominators.values()):
        raise ValueError('Denominator mismatch within song/group')

    for song in SONGS:
        for method in METHODS:
            for group in GROUPS:
                for source in SOURCES:
                    pair = [paired[(song, method, group, source, lag)]
                            for lag in LAGS]
                    if (pair[0]['n'] != pair[1]['n']
                            or pair[0]['paired_both_directions']
                            != pair[1]['paired_both_directions']
                            or pair[0]['original_here']
                            != pair[1]['original_here']):
                        raise ValueError(
                            'Two-direction consistency mismatch: '
                            f'{song}/{method}/{group}/{source}')
                    both = pair[0]['paired_both_directions']
                    if both > min(pair[0]['original_here'],
                                  pair[1]['original_here'],
                                  pair[0]['changed_shifted'],
                                  pair[1]['changed_shifted']):
                        raise ValueError(
                            f'Invalid paired_both_directions: '
                            f'{song}/{method}/{group}/{source}')
    return rows


def summarize(rows):
    by_key = {(row['song'], row['method'], row['group'],
               row['source'], row['lag_ms']): row for row in rows}
    output = []
    scopes = [('all', None)] + [
        (f'exclude_{song}', song) for song in SONGS]
    for scope, excluded in scopes:
        included = [song for song in SONGS if song != excluded]
        for group in GROUPS:
            for method in METHODS:
                per_song = []
                for song in included:
                    pair = [by_key[(song, method, group, 'guitar', lag)]
                            for lag in LAGS]
                    n = pair[0]['n']
                    net = sum(row['changed_shifted']
                              - row['original_shifted'] for row in pair)
                    per_song.append({
                        'n': n,
                        'net_pp': net / (2 * n) * 100,
                        'paired_both': pair[0]['paired_both_directions'],
                        'original_here': pair[0]['original_here'],
                    })
                total_n = sum(item['n'] for item in per_song)
                both = sum(item['paired_both'] for item in per_song)
                original_here = sum(
                    item['original_here'] for item in per_song)
                output.append({
                    'scope': scope,
                    'excluded_song': excluded or '',
                    'group': group,
                    'method': method,
                    'n': total_n,
                    'net_pp': f"{sum(item['net_pp'] for item in per_song) / len(per_song):.4f}",
                    'paired_both': both,
                    'original_here': original_here,
                    'paired_both_over_n_macro_pct': (
                        f"{sum(item['paired_both'] / item['n'] for item in per_song) / len(per_song) * 100:.4f}"),
                    'paired_both_over_n_total_pct': (
                        f'{both / total_n * 100:.4f}'),
                    'paired_both_over_original_here_pct': (
                        f'{both / original_here * 100:.4f}'),
                })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output}')
    if args.output.suffix.lower() != '.csv':
        raise ValueError('Output must be a .csv path')
    rows = load_rows(args.input)
    summary = summarize(rows)
    if len(summary) != 40:
        raise AssertionError('Expected 40 summary rows')
    with args.output.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f'{len(summary)} summary rows -> {args.output}')


if __name__ == '__main__':
    main()
