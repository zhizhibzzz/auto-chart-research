"""Probe target-specific detections by removing only the tested triggers."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from listening import BAR, RATE, load_archive, render
from reproduce import read_csv, write_csv
from voice_audio import predict
from voice_study import family


def probe(archive, model_path):
    charts, sounds = load_archive(archive)
    swaps = {round((int(r['measure']) + Fraction(r['measure_fraction']))*BAR)
             for r in read_csv('first_time_swaps.csv') if r['keys'] == '7'}
    bass = {t for t, f, p in charts['7KA'] if p and family(f) == 'bass'}
    if len(swaps) != 6 or len(bass) != 43:
        raise ValueError('Unexpected probe count')
    with np.load(model_path, allow_pickle=False) as source:
        model = dict(source)
    output = []
    for key, targets, names in [('7KN', swaps, ('lead', 'oh', 'ch')),
                                 ('7KA', bass, ('bass', 'piano'))]:
        chart = charts[key]
        for removed in ('none', *names):
            active = [e for e in chart if e[0] not in targets or family(e[1]) != removed]
            if removed != 'none' and len(chart)-len(active) != len(targets):
                raise ValueError((key, removed))
            audio = render(active, sounds, BAR*57)[BAR:]
            found = predict(audio, RATE, model)
            for t in sorted(targets):
                ms = (t-BAR)*1000/RATE
                near = sorted({f for at, f, _ in found if abs(at-ms) <= 25})
                for name in names:
                    output.append(dict(chart=key, time_ms=round(ms, 3), removed=removed,
                                       family=name, present=int(name != removed),
                                       detected=int(name in near), nearby=' '.join(near)))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_csv(args.output, probe(args.archive, args.model))
