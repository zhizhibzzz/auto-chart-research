"""Audio-only stem displacement check for selected paths. No chart or MIDI input."""
import argparse
from bisect import bisect_left
from pathlib import Path

import numpy as np

from muldjord import external
from reproduce import write_csv
from sectoid import songs
from target_frames import infer, shift

METHODS = ('flux', 'frame', 'displaced')
SOURCES = ('guitar', 'backing', 'both')
LAGS = (-50, 50)


def measure(original, changed, lag_ms, duration_ms):
    pool = sorted(changed)
    anchors = [t for t in original if 1000 <= t < duration_ms - 1000]
    counts = dict(anchors=len(anchors), stationary=0, moved=0, neither=0, both=0)

    def present(t):
        i = bisect_left(pool, t)
        return any(0 <= j < len(pool) and abs(pool[j] - t) <= 15 for j in (i - 1, i))

    for t in anchors:
        stationary = present(t)
        moved = present(t + lag_ms)
        counts['stationary'] += int(stationary)
        counts['moved'] += int(moved)
        counts['both'] += int(stationary and moved)
        counts['neither'] += int(not stationary and not moved)
    return counts


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'frame', 'displaced'}:
            raise ValueError('Unexpected weights')
        models = {}
        for name in ('frame', 'displaced'):
            value = data[name]
            if value.ndim != 2 or value.shape[0] != 2:
                raise ValueError('Unexpected weights')
            models[name] = (value[0], value[1])
    return models


def shifted_mix(rate, guitar, backing, source, lag_ms):
    n = round(rate * lag_ms / 1000)
    if source == 'guitar':
        return (shift(guitar, n) + backing) * .5
    if source == 'backing':
        return (guitar + shift(backing, n)) * .5
    if source == 'both':
        return (shift(guitar, n) + shift(backing, n)) * .5
    raise ValueError(source)


def run(sectoid_path, muldjord_path, weights_path):
    models = load_weights(weights_path)
    rows = []
    splits = (('validation', songs(sectoid_path, 'validation')),
              ('external', external(muldjord_path)))
    for split, corpus in splits:
        for title, rate, guitar, backing, _ in corpus:
            duration_ms = len(guitar) * 1000 / rate
            original = infer((guitar + backing) * .5, rate, models)[0]
            for source in SOURCES:
                for lag_ms in LAGS:
                    mix = shifted_mix(rate, guitar, backing, source, lag_ms)
                    changed = infer(mix, rate, models)[0]
                    for method in METHODS:
                        picks = original[method][1]
                        changed_picks = changed[method][1]
                        row = dict(song=title, split=split, method=method, source=source,
                                   lag_ms=lag_ms, selected=len(picks),
                                   changed_selected=len(changed_picks))
                        row.update(measure(picks, changed_picks, lag_ms, duration_ms))
                        rows.append(row)
            print(title, flush=True)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('sectoid', type=Path)
    cli.add_argument('external', type=Path)
    cli.add_argument('weights', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix.lower() != '.csv':
        cli.error('Use a new CSV path')
    write_csv(args.output, run(args.sectoid, args.external, args.weights))
