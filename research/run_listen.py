"""Equal-click paired blind listening on original full-mix paths.

Scans 12 s half-open windows from 0 ms in 50 ms steps over the validation song
Metal madness.  A window is eligible when the original frame and teacher full
paths have equal point counts of at least 24 and every last click is at least
25 ms before the window end.  Eligible windows are kept greedily by earliest
start without overlap.  All original path points in a kept window are used
unchanged; each window randomly assigns frame/teacher to A/B independently.
"""
import argparse
import bisect
import csv
import secrets
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

from paired_listen import click_wave
from sectoid import songs

METHODS = ('frame', 'teacher')
LABELS = ('A', 'B')
SCAN_START_MS = 0
STEP_MS = 50
WINDOW_MS = 12000
MIN_POINTS = 24
TAIL_GUARD_MS = 25
TARGET_PEAK = .75


def load_paths(path):
    paths = {method: [] for method in METHODS}
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('method') not in METHODS or row.get('input') != 'full':
                continue
            if row.get('split') != 'validation' or row.get('song') != 'Metal madness':
                raise ValueError('Unexpected song or split in paths.csv')
            value = int(row['time_ms'])
            if value < 0:
                raise ValueError('Negative path time')
            paths[row['method']].append(value)
    for method, values in paths.items():
        if not values:
            raise ValueError(f'Missing path: {method}')
        if len(set(values)) != len(values):
            raise ValueError(f'Duplicate path point: {method}')
        paths[method] = sorted(values)
    return paths


def select_windows(frame, teacher, duration_ms, *, step_ms=STEP_MS,
                   window_ms=WINDOW_MS, min_points=MIN_POINTS,
                   tail_guard_ms=TAIL_GUARD_MS, scan_start_ms=SCAN_START_MS):
    if step_ms <= 0 or window_ms <= 0 or min_points < 0 or tail_guard_ms < 0:
        raise ValueError('Invalid window parameters')
    frame = sorted(frame)
    teacher = sorted(teacher)
    selected = []
    next_free = scan_start_ms
    start = scan_start_ms
    while start + window_ms <= duration_ms:
        if start >= next_free:
            lo_f = bisect.bisect_left(frame, start)
            hi_f = bisect.bisect_left(frame, start + window_ms)
            lo_t = bisect.bisect_left(teacher, start)
            hi_t = bisect.bisect_left(teacher, start + window_ms)
            fwin = frame[lo_f:hi_f]
            twin = teacher[lo_t:hi_t]
            limit = start + window_ms - tail_guard_ms
            if (len(fwin) == len(twin) and len(fwin) >= min_points
                    and fwin and twin
                    and fwin[-1] <= limit and twin[-1] <= limit):
                selected.append({
                    'start_ms': start,
                    'end_ms': start + window_ms,
                    'frame': tuple(fwin),
                    'teacher': tuple(twin),
                })
                next_free = start + window_ms
        start += step_ms
    return selected


def assign_labels(rng=None):
    rng = rng or secrets.SystemRandom()
    order = list(METHODS)
    rng.shuffle(order)
    return dict(zip(LABELS, order))


def full_gain(guitar, backing, target=TARGET_PEAK):
    if guitar.shape != backing.shape or guitar.ndim != 2 or guitar.shape[1] != 2:
        raise ValueError('Expected aligned stereo stems')
    if not len(guitar) or not 0 < target < 1:
        raise ValueError('Invalid audio or target peak')
    left = guitar * .5
    right = backing * .5
    mix = left + right
    peak = max(float(np.max(np.abs(left))),
               float(np.max(np.abs(right))),
               float(np.max(np.abs(mix))))
    if not np.isfinite(peak):
        raise ValueError('Non-finite audio')
    return target / max(1., peak)


def scaled_window(guitar, backing, start_ms, rate, gain):
    if guitar.shape != backing.shape or guitar.ndim != 2 or guitar.shape[1] != 2:
        raise ValueError('Expected aligned stereo stems')
    count = round(WINDOW_MS * rate / 1000)
    begin = round(start_ms * rate / 1000)
    if begin < 0 or begin + count > len(guitar) or begin + count > len(backing):
        raise ValueError('Window outside audio')
    factor = np.float32(.5 * gain)
    g = guitar[begin:begin + count].astype(np.float32, copy=False) * factor
    b = backing[begin:begin + count].astype(np.float32, copy=False) * factor
    o = g + b
    return g, b, o


def add_clicks(original, rate, relative_ms, click):
    audio = original.copy()
    if audio.ndim != 2:
        raise ValueError('Expected stereo audio')
    for value in relative_ms:
        if value != int(value) or value < 0:
            raise ValueError('Invalid click time')
        value = int(value)
        index = round(value * rate / 1000)
        if index < 0 or index + len(click) > len(audio):
            raise ValueError('Click outside clip')
        audio[index:index + len(click)] += click[:, None]
    return audio


def verify_output(out, expected_windows, license_bytes):
    out = Path(out)
    if (out / 'License.txt').read_bytes() != license_bytes:
        raise ValueError('License copy mismatch')
    with (out / 'windows.csv').open(newline='', encoding='utf-8-sig') as f:
        window_rows = list(csv.DictReader(f))
    with (out / 'key.csv').open(newline='', encoding='utf-8-sig') as f:
        key_rows = list(csv.DictReader(f))
    with (out / 'ratings.csv').open(newline='', encoding='utf-8-sig') as f:
        rating_rows = list(csv.reader(f))
    if rating_rows != [['匿名编号', '片段', '偏好A/B/无差异/不确定',
                        '跟随吉他程度', '连贯性', '意见']]:
        raise ValueError('Unexpected ratings.csv template')
    expected = {f'{i:02d}': w for i, w in enumerate(expected_windows, 1)}
    if [r['片段'] for r in window_rows] != list(expected):
        raise ValueError('Unexpected window list')
    expected_rows = 2 * sum(len(w['frame']) for w in expected_windows)
    if len(key_rows) != expected_rows:
        raise ValueError('Key row count mismatch')
    click = None
    peak = 0.
    rows_by_clip = {}
    for row in key_rows:
        if row['clip'] not in expected or row['label'] not in LABELS:
            raise ValueError('Unexpected key row')
        rows_by_clip.setdefault(row['clip'], {}).setdefault(row['label'], []).append(row)
    for clip, window in expected.items():
        row = next(r for r in window_rows if r['片段'] == clip)
        start = window['start_ms']
        end = window['end_ms']
        count = len(window['frame'])
        if len(window['frame']) != len(window['teacher']):
            raise ValueError('Unbalanced path counts')
        if (int(row['起点毫秒']) != start or int(row['终点毫秒']) != end
                or int(row['时长毫秒']) != WINDOW_MS
                or int(row['每版点击数量']) != count):
            raise ValueError('Window row mismatch')
        clip_dir = out / clip
        names = {'original.wav', 'A.wav', 'B.wav', 'guitar.wav', 'backing.wav'}
        if {p.name for p in clip_dir.iterdir()} != names:
            raise ValueError('Unexpected clip files')
        audio = {}
        rate = None
        for name in sorted(names):
            info = sf.info(clip_dir / name)
            if info.subtype != 'FLOAT' or info.channels != 2 or info.frames != round(
                    WINDOW_MS * info.samplerate / 1000):
                raise ValueError('Unexpected WAV format')
            if rate is None:
                rate = info.samplerate
            elif info.samplerate != rate:
                raise ValueError('Unaligned sample rates')
            data, read_rate = sf.read(clip_dir / name, dtype='float32',
                                      always_2d=True)
            if read_rate != rate or data.shape != (info.frames, 2):
                raise ValueError('Unexpected WAV contents')
            if not np.isfinite(data).all():
                raise ValueError('Non-finite audio')
            file_peak = float(np.max(np.abs(data)))
            if file_peak >= 1.0:
                raise ValueError(f'Clipping risk: {clip}/{name}')
            peak = max(peak, file_peak)
            audio[name] = data
        if not np.array_equal(audio['original.wav'],
                              audio['guitar.wav'] + audio['backing.wav']):
            raise ValueError('Stems do not sum to original')
        if click is None:
            click = click_wave(rate)
        clip_rows = rows_by_clip.get(clip, {})
        if list(clip_rows) != list(LABELS):
            raise ValueError('Missing A/B key rows')
        methods = {}
        for label in LABELS:
            rows = clip_rows[label]
            if len(rows) != count:
                raise ValueError('Click count mismatch')
            method = {r['method'] for r in rows}
            if len(method) != 1:
                raise ValueError('Mixed methods in label')
            methods[label] = next(iter(method))
            song_times = sorted(int(r['song_ms']) for r in rows)
            clip_times = sorted(int(r['clip_ms']) for r in rows)
            if tuple(song_times) != window[methods[label]]:
                raise ValueError('Key times changed or missing')
            if tuple(clip_times) != tuple(t - start for t in song_times):
                raise ValueError('Key relative times changed')
            if not clip_times or clip_times[0] < 0 or clip_times[-1] > WINDOW_MS - TAIL_GUARD_MS:
                raise ValueError('Click outside guarded window')
            rebuilt = add_clicks(audio['original.wav'], rate, clip_times, click)
            if not np.allclose(audio[label + '.wav'], rebuilt, atol=1e-7):
                raise ValueError('Rendered WAV mismatch')
        if set(methods.values()) != set(METHODS):
            raise ValueError('A/B mapping is not a permutation')
    return peak


def build(archive, paths_file, out, rng=None):
    archive = Path(archive)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    paths = load_paths(paths_file)
    validation = list(songs(archive, 'validation'))
    if len(validation) != 1 or validation[0][0] != 'Metal madness':
        raise ValueError('Unexpected validation split')
    title, rate, guitar, backing, _ = validation[0]
    if guitar.shape != backing.shape or guitar.ndim != 2 or guitar.shape[1] != 2:
        raise ValueError('Expected aligned stereo stems')
    duration_ms = len(guitar) * 1000 / rate
    windows = select_windows(paths['frame'], paths['teacher'], duration_ms)
    if not windows:
        raise ValueError('No eligible windows')
    gain = full_gain(guitar, backing)
    click = click_wave(rate)
    chooser = rng or secrets.SystemRandom()
    mappings = [assign_labels(chooser) for _ in windows]
    with tarfile.open(archive) as tf:
        license_name = f'fretsonfire-songs-sectoid-1.dfsg/{title}/License.txt'
        member = tf.getmember(license_name)
        if not member.isfile():
            raise ValueError('Missing License.txt')
        license_bytes = tf.extractfile(member).read()
    if not license_bytes:
        raise ValueError('Empty License.txt')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'License.txt').write_bytes(license_bytes)
    window_rows = []
    key_rows = []
    for index, (window, mapping) in enumerate(zip(windows, mappings), 1):
        clip = f'{index:02d}'
        clip_dir = out / clip
        clip_dir.mkdir(exist_ok=False)
        start = window['start_ms']
        g, b, o = scaled_window(guitar, backing, start, rate, gain)
        sf.write(clip_dir / 'guitar.wav', g, rate, subtype='FLOAT')
        sf.write(clip_dir / 'backing.wav', b, rate, subtype='FLOAT')
        sf.write(clip_dir / 'original.wav', o, rate, subtype='FLOAT')
        for label in LABELS:
            method = mapping[label]
            points = window[method]
            relative = [t - start for t in points]
            audio = add_clicks(o, rate, relative, click)
            sf.write(clip_dir / f'{label}.wav', audio, rate, subtype='FLOAT')
            for t, rel in zip(points, relative):
                key_rows.append([clip, label, method, t, rel])
        window_rows.append([clip, start, start + WINDOW_MS, WINDOW_MS,
                            len(window['frame'])])
    with (out / 'windows.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['片段', '起点毫秒', '终点毫秒', '时长毫秒', '每版点击数量'])
        writer.writerows(window_rows)
    with (out / 'key.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['clip', 'label', 'method', 'song_ms', 'clip_ms'])
        writer.writerows(key_rows)
    with (out / 'ratings.csv').open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['匿名编号', '片段', '偏好A/B/无差异/不确定',
                         '跟随吉他程度', '连贯性', '意见'])
    peak = verify_output(out, windows, license_bytes)
    total = sum(len(w['frame']) for w in windows)
    return len(windows), total, peak


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive', type=Path)
    cli.add_argument('paths', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error('Use a new output directory')
    windows, clicks, peak = build(args.archive, args.paths, args.out)
    print(f'windows={windows} clicks_per_version={clicks} max_peak={peak:.6f}')
