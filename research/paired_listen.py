"""Paired blind clicks for the validation song (Metal madness, 30-45 s clip).

Each clip is rendered from the same copied 15 s original mix with the same
target_listen.py click parameters.  Only the click times differ: they are the
model-predicted full-mix path times (not the reference times).  The reference
times are single-guitar-stem flux path points strictly more than 50 ms from
every backing-only-stem flux path point, restricted to 31-44 s.
"""
import argparse
import csv
import secrets
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

CLIP_START_MS = 30000
CLIP_END_MS = 45000
REF_START_MS = 31000
REF_END_MS = 44000
GAP_MS = 50
TOL_MS = 25
METHODS = ('frame', 'teacher')
INPUTS = ('full', 'no_guitar', 'no_backing')


def load_paths(path):
    paths = {(method, source): [] for method in METHODS for source in INPUTS}
    paths[('flux', 'no_guitar')] = []
    paths[('flux', 'no_backing')] = []
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key = (row['method'], row['input'])
            if key not in paths:
                continue
            if row['split'] != 'validation' or row['song'] != 'Metal madness':
                raise ValueError('Unexpected song or split in paths.csv')
            paths[key].append(int(row['time_ms']))
    for key, values in paths.items():
        if not values:
            raise ValueError(f'Missing path: {key}')
        if len(set(values)) != len(values):
            raise ValueError(f'Duplicate path point: {key}')
        paths[key] = sorted(values)
    return paths


def unique_points(own, other, gap=GAP_MS):
    other = np.asarray(sorted(other), dtype=float)
    own = np.asarray(sorted(own), dtype=float)
    if not len(own):
        return own
    if not len(other):
        return own.copy()
    right = np.searchsorted(other, own)
    nearest = np.full(len(own), np.inf)
    left = right - 1
    mask = left >= 0
    nearest[mask] = np.minimum(nearest[mask], own[mask] - other[left[mask]])
    mask = right < len(other)
    nearest[mask] = np.minimum(nearest[mask], other[right[mask]] - own[mask])
    return own[nearest > gap]


def hit(picks, reference, tol=TOL_MS):
    return any(abs(t - reference) <= tol for t in picks)


def select_points(paths):
    references = unique_points(paths[('flux', 'no_backing')],
                               paths[('flux', 'no_guitar')], GAP_MS)
    references = [int(t) for t in references
                  if REF_START_MS <= t <= REF_END_MS]
    groups = {}
    for method, other in (('frame', 'teacher'), ('teacher', 'frame')):
        full = paths[(method, 'full')]
        no_guitar = paths[(method, 'no_guitar')]
        other_full = paths[(other, 'full')]
        chosen = []
        for ref in references:
            if not hit(full, ref):
                continue
            if hit(no_guitar, ref) or hit(other_full, ref):
                continue
            predicted = min(full, key=lambda t: (abs(t - ref), t))
            chosen.append((ref, int(predicted)))
        groups[method] = sorted(chosen)
    count = min(len(groups[method]) for method in METHODS)
    if count <= 0:
        raise ValueError('Insufficient paired reference points')
    return {method: groups[method][:count] for method in METHODS}


def click_wave(rate):
    tick = np.arange(round(.025 * rate)) / rate
    return .12 * np.sin(2 * np.pi * 1200 * tick) * np.exp(-tick * 150)


def add_click(audio, rate, song_ms, click):
    index = round((song_ms - CLIP_START_MS) * rate / 1000)
    if index < 0 or index >= len(audio):
        raise ValueError('Click outside clip')
    dst = audio[index:index + len(click)]
    dst += click[:len(dst), None]


def build(source, paths_file, out):
    paths = load_paths(paths_file)
    points = select_points(paths)
    source = Path(source)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    originals = {}
    infos = {}
    for name in ('original', 'guitar', 'backing'):
        data, rate = sf.read(source / (name + '.wav'), dtype='float32',
                             always_2d=True)
        info = sf.info(source / (name + '.wav'))
        if data.shape[1] != 2:
            raise ValueError('Expected stereo stems')
        if len(data) != round((CLIP_END_MS - CLIP_START_MS) * rate / 1000):
            raise ValueError('Unexpected clip duration')
        originals[name] = data
        infos[name] = (rate, info)
    for name in ('guitar', 'backing'):
        if originals[name].shape != originals['original'].shape:
            raise ValueError('Unaligned stems')
        if infos[name][0] != infos['original'][0]:
            raise ValueError('Unaligned sample rates')

    rate = infos['original'][0]
    click = click_wave(rate)
    clips = list(METHODS)
    secrets.SystemRandom().shuffle(clips)
    out.mkdir(parents=True, exist_ok=False)
    for name in ('original.wav', 'guitar.wav', 'backing.wav', 'License.txt'):
        shutil.copyfile(source / name, out / name)
    if (out / 'original.wav').read_bytes() != (source / 'original.wav').read_bytes():
        raise ValueError('Original copy mismatch')

    base = originals['original'].copy()
    rows = []
    rendered = {}
    for label, method in zip('AB', clips):
        audio = base.copy()
        for ref, predicted in points[method]:
            add_click(audio, rate, predicted, click)
            rows.append([label, method, ref, ref - CLIP_START_MS,
                         predicted, predicted - CLIP_START_MS])
        sf.write(out / (label + '.wav'), audio, rate, subtype='FLOAT')
        rendered[label] = audio
    with (out / 'key.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['clip', 'method', 'reference_song_ms', 'reference_clip_ms',
                         'predicted_song_ms', 'predicted_clip_ms'])
        writer.writerows(rows)
    with (out / 'ratings.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['听者匿名编号', '版本', '点击跟随吉他程度', '是否抢拍或拖拍', '备注'])

    # Verification of the generated assets.
    expected = len(points['frame'])
    if expected != len(points['teacher']) or expected <= 0:
        raise ValueError('Unbalanced or empty click counts')
    for label in 'AB':
        info = sf.info(out / (label + '.wav'))
        data, out_rate = sf.read(out / (label + '.wav'), dtype='float32',
                                 always_2d=True)
        if info.subtype != 'FLOAT' or out_rate != rate:
            raise ValueError('Unexpected WAV format')
        if data.shape != base.shape:
            raise ValueError('Duration mismatch')
        count = sum(1 for row in rows if row[0] == label)
        if count != expected:
            raise ValueError('Click count mismatch')
        if not np.allclose(data, rendered[label], atol=1e-7):
            raise ValueError('Rendered WAV mismatch')
        if float(np.max(np.abs(data))) >= 1.0:
            raise ValueError('Clipping risk')
    for name in ('original.wav', 'guitar.wav', 'backing.wav', 'License.txt'):
        if (out / name).read_bytes() != (source / name).read_bytes():
            raise ValueError(f'Copy mismatch: {name}')
    return expected, rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('source', type=Path)
    cli.add_argument('paths', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('Use a new output directory')
    count, rows = build(args.source, args.paths, args.out)
    print(f'clips=2 clicks_per_clip={count} rows={len(rows)}')
