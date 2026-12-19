"""Cross-source drum evaluation. No test labels are used in fitting or inference."""
import argparse
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from groove_data import verify
from listening import BAR, RATE, load_archive, render
from onsets import matches
from reproduce import write_csv
from voice_audio import NAMES, features, predict
from voice_study import family, synthetic

NOTES = {'kick': (36,), 'snare': (38, 40, 37), 'oh': (46, 26), 'ch': (42, 22, 44)}


def references(path):
    by_note = {note: name for name, notes in NOTES.items() for note in notes}
    times = {name: set() for name in NOTES}
    seconds = 0.
    for event in mido.MidiFile(path):
        seconds += event.time
        if event.type == 'note_on' and event.velocity and event.note in by_note:
            times[by_note[event.note]].add(round(seconds*1000, 6))
    return {name: sorted(values) for name, values in times.items()}


def recording(root, row):
    pcm, rate = sf.read(root/row['audio_filename'], always_2d=True)
    return pcm, rate, references(root/row['midi_filename'])


def train_pair(root, row, sounds=None, seed=0):
    if row['split'] != 'train':
        raise ValueError('Expected training recording')
    pcm, rate, ref = recording(root, row)
    if sounds is not None:
        rng = np.random.default_rng(seed)
        pcm = resample_poly(pcm, RATE, rate, axis=0)
        rate = RATE
        events = []
        for name in ('bass', 'piano', 'lead'):
            samples = sorted(f for f in sounds if family(f) == name)
            t = int(rng.integers(0, 30))
            ref[name] = []
            while t*441 < len(pcm):
                events.append((t*441, rng.choice(samples), 1))
                ref[name].append(t*10)
                t += int(rng.integers(10, 60))
        layer = render(sorted(events), sounds, len(pcm))
        pcm = pcm + layer*np.sqrt(np.mean(pcm**2)/np.mean(layer**2))
    x = features(pcm, rate)
    y = np.zeros((len(x), len(NAMES)))
    for name, times in ref.items():
        for t in times:
            index = round(t/10)
            if not 0 <= index < len(x):
                raise ValueError((row['id'], t))
            y[index, NAMES.index(name)] = 1
    return x, y


def fit_joint(root, records, sounds, original, mixed=False):
    # Same synthetic examples, ridge penalty and thresholds. Add only training performances.
    pairs = [synthetic(sounds, seed) for seed in (11, 12, 13, 14)]
    pairs.extend(train_pair(root, r) for r in records if r['split'] == 'train')
    if mixed:
        pairs.extend(train_pair(root, row, sounds, 101+i)
                     for i, row in enumerate(records) if row['split'] == 'train')
    x, y = (np.vstack(a) for a in zip(*pairs))
    center, bias = x.mean(axis=0), y.mean(axis=0)
    x -= center
    weights = np.linalg.solve(x.T@x + 10*np.eye(x.shape[1]), x.T@(y-bias))
    return dict(names=np.array(NAMES), center=center, bias=bias, weights=weights,
                thresholds=original['thresholds'].copy())


def score(track, pcm, rate, ref, models):
    for method, model in models.items():
        events = predict(pcm, rate, model)
        for name in NAMES:
            pred = [t for t, f, _ in events if f == name]
            times = ref.get(name, [])
            for ms in (25, 50):
                hits = matches(pred, times, ms)
                n = len(times)+len(pred)
                yield dict(track=track, method=method, family=name, tolerance_ms=ms,
                           seconds=round(len(pcm)/rate, 6), reference=len(times),
                           predicted=len(pred), hits=hits, false_positive=len(pred)-hits,
                           f1=round(2*hits/n, 6) if n else '')


def overlay(chart, sounds, bar, pcm, rate, ref):
    # Only pitched families from the original piece, no doubled percussion.
    start, length = bar*BAR, 8*BAR
    part = [(t-start, f, p) for t, f, p in chart
            if start <= t < start+length and family(f) in ('bass', 'piano', 'lead')]
    pitched = render(part, sounds, length)
    drums = resample_poly(pcm, RATE, rate, axis=0)[:length]
    if len(drums) != length or not np.any(pitched) or not np.any(drums):
        raise ValueError('Need two nonempty eight-bar layers')
    scale = np.sqrt(np.mean(drums**2)/np.mean(pitched**2))
    labels = {k: [t for t in times if t < length*1000/RATE] for k, times in ref.items()}
    for name in ('bass', 'piano', 'lead'):
        labels[name] = sorted({t*1000/RATE for t, f, _ in part if family(f) == name})
    return drums+scale*pitched, RATE, labels


def evaluate(root, archive, base_path, joint_path):
    if base_path.resolve() == joint_path.resolve():
        raise ValueError('Keep the frozen model separate')
    records = verify(root)
    charts, sounds = load_archive(archive)
    with np.load(base_path, allow_pickle=False) as source:
        base = dict(source)
    if tuple(base['names']) != NAMES:
        raise ValueError('Incompatible model')
    joint = fit_joint(root, records, sounds, base)
    joint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(joint_path, **joint)
    mixed = fit_joint(root, records, sounds, base, mixed=True)
    np.savez(joint_path.with_name(joint_path.stem+'-mixed.npz'), **mixed)
    models = {'frozen': base, 'joint': joint, 'mixed': mixed}
    rows = []
    chart = charts['7KA']
    tests = [r for r in records if r['split'] == 'test']
    for bar, row in zip((1, 9, 25, 33, 41, 49), tests, strict=True):
        track = recording(root, row)
        rows.extend(score(row['id'], *track, models))
        combined = overlay(chart, sounds, bar, *track)
        rows.extend(score('overlay/'+row['id'], *combined, models))
    ref = {name: sorted({(t-BAR)*1000/RATE for t, f, _ in chart if family(f) == name})
           for name in NAMES}
    rows.extend(score('FirstTime7KA', render(chart, sounds, 57*BAR)[BAR:], RATE, ref, models))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('root', 'archive', 'base', 'joint', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    write_csv(args.output, evaluate(args.root, args.archive, args.base, args.joint))
