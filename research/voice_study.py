"""Train on random sample combinations, then evaluate on the untouched 7K A timeline."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from listening import BAR, RATE, load_archive, render
from onsets import matches
from reproduce import write_csv
from voice_audio import NAMES, features, peaks, predict


def family(filename):
    return filename.split('_')[1] if filename.startswith('b_') else 'other'


def pitch_bank(sounds):
    # Training only. Playback-rate changes affect duration as well as pitch.
    return {f: [wave] + [resample_poly(wave, round(1000*2**(-st/12)), 1000, axis=0)
                         for st in (-7, -5, -3, -2, -1, 1, 2, 3, 5, 7)]
            for f, wave in sounds.items() if family(f) in ('lead', 'bass', 'piano')}


def synthetic(sounds, seed, shifted=None):
    pitch_rng = np.random.default_rng(seed+1000)
    rng = np.random.default_rng(seed)
    banks = [[f for f in sorted(sounds) if family(f) == name] for name in NAMES]
    other = [f for f in sorted(sounds) if family(f) not in NAMES]
    audio = np.zeros((RATE*40, 2))
    y = np.zeros((4000, len(NAMES)))
    t = 10
    while t < len(y)-10:
        selected = rng.choice(len(NAMES), size=rng.integers(1, 4), replace=False)
        files = [rng.choice(banks[j]) for j in selected]
        y[t, selected] = 1
        if rng.random() < .4:
            files.append(rng.choice(other))
        start = t*441 + rng.integers(-220, 221)
        for f in files:
            source = sounds[f]
            if shifted and f in shifted and pitch_rng.random() < .75:
                source = shifted[f][pitch_rng.integers(1, len(shifted[f]))]
            wave = source[:len(audio)-start]
            audio[start:start+len(wave)] += wave * rng.uniform(.55, 1.35)
        t += rng.integers(7, 22)
    return features(audio, RATE), y


def fit(sounds, augment=False):
    shifted = pitch_bank(sounds) if augment else None
    pairs = [synthetic(sounds, seed, shifted) for seed in (11, 12, 13, 14)]
    x, y = (np.vstack(a) for a in zip(*pairs))
    center, bias = x.mean(axis=0), y.mean(axis=0)
    x -= center
    weights = np.linalg.solve(x.T@x + 10*np.eye(x.shape[1]), x.T@(y-bias))
    vx, vy = synthetic(sounds, 15)
    scores = (vx-center)@weights + bias
    thresholds = []
    for i in range(len(NAMES)):
        ref = np.flatnonzero(vy[:, i])
        def quality(th):
            pred = peaks(scores[:, i], th)
            return 2*matches(pred, ref, 2)/(len(pred)+len(ref))
        thresholds.append(max(np.arange(.01, .51, .01), key=quality))
    return dict(names=np.array(NAMES), center=center, bias=bias, weights=weights,
                thresholds=np.array(thresholds))


def evaluate(archive, model_path):
    charts, sounds = load_archive(archive)
    chart = charts['7KA']
    mix = render(chart, sounds, 57*BAR)[BAR:]
    held = set()
    for name in NAMES:
        files = sorted(f for f in sounds if family(f) == name)
        if len(files) > 1:
            held.update(files[::3])
    rows = []
    for split in ('all', 'partial', 'augmented'):
        bank = {f: s for f, s in sounds.items() if split == 'all' or f not in held}
        model = fit(bank, split == 'augmented')
        if split == 'all':
            model_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(model_path, **model)
        for variant, pcm in [('clean', mix), ('limited', np.tanh(2*mix))]:
            detections = predict(pcm, RATE, model)
            for i, name in enumerate(NAMES):
                pred = [ms for ms, f, _ in detections if f == name]
                times = {(t-BAR)*1000/RATE for t, f, _ in chart if family(f) == name}
                unseen = {(t-BAR)*1000/RATE for t, f, _ in chart if family(f) == name and f in held}
                for tol in (25, 50):
                    hits = matches(pred, times, tol)
                    rows.append(dict(bank=split, mix=variant, family=name, tolerance_ms=tol,
                                     threshold=round(model['thresholds'][i], 2),
                                     reference=len(times), predicted=len(pred), hits=hits,
                                     f1=round(2*hits/(len(pred)+len(times)), 5),
                                     subset_ref=len(unseen), subset_hits=matches(pred, unseen, tol)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive', type=Path)
    cli.add_argument('model', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    write_csv(args.output, evaluate(args.archive, args.model))
