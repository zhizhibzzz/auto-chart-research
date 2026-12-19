import csv
import io
import random
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from paired_listen import click_wave
from run_listen import (METHODS, TAIL_GUARD_MS, WINDOW_MS, add_clicks,
                        assign_labels, build, full_gain, load_paths,
                        scaled_window, select_windows)


class RunListenTest(unittest.TestCase):
    def test_half_open_counts_and_minimum(self):
        frame = [100 * i for i in range(1, 25)]
        teacher = [50 + 100 * i for i in range(24)]
        selected = select_windows(frame, teacher, 12000)
        self.assertEqual([(w['start_ms'], len(w['frame'])) for w in selected],
                         [(0, 24)])
        self.assertEqual(selected[0]['frame'], tuple(frame))
        self.assertEqual(selected[0]['teacher'], tuple(teacher))
        self.assertEqual(select_windows(frame[1:], teacher[:23], 12000), [])
        selected = select_windows(frame + [12000], teacher + [12000], 12000)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(selected[0]['frame']), 24)
        self.assertNotIn(12000, selected[0]['frame'])
        unequal = teacher[:-1] + [12000]
        self.assertEqual(select_windows(frame, unequal, 12000), [])

    def test_tail_guard_boundary(self):
        base = [100 * i for i in range(1, 24)]
        frame_ok = base + [11975]
        teacher_ok = [50 + 100 * i for i in range(24)]
        selected = select_windows(frame_ok, teacher_ok, 12000)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]['frame'][-1], 12000 - TAIL_GUARD_MS)
        self.assertEqual(select_windows(base + [11976], teacher_ok, 12000), [])
        teacher_bad = [50 + 100 * i for i in range(23)] + [11976]
        self.assertEqual(select_windows(frame_ok, teacher_bad, 12000), [])

    def test_greedy_earliest_nonoverlap_preserves_points(self):
        def cluster(start, count=24):
            return [start + 1000 + 100 * i for i in range(count)]

        frame = cluster(0) + cluster(12000) + cluster(24000, 30)
        teacher = [t + 50 for t in frame]
        selected = select_windows(frame, teacher, 36000)
        self.assertEqual([w['start_ms'] for w in selected],
                         [0, 12000, 24000])
        self.assertEqual([len(w['frame']) for w in selected], [24, 24, 30])
        for w in selected:
            self.assertEqual(w['end_ms'], w['start_ms'] + WINDOW_MS)
            self.assertEqual(len(w['frame']), len(w['teacher']))
            self.assertEqual(
                w['frame'],
                tuple(t for t in frame if w['start_ms'] <= t < w['end_ms']))
            self.assertEqual(
                w['teacher'],
                tuple(t for t in teacher
                      if w['start_ms'] <= t < w['end_ms']))
            self.assertLessEqual(w['frame'][-1],
                                 w['end_ms'] - TAIL_GUARD_MS)
            self.assertLessEqual(w['teacher'][-1],
                                 w['end_ms'] - TAIL_GUARD_MS)
        for a, b in zip(selected, selected[1:]):
            self.assertGreaterEqual(b['start_ms'], a['end_ms'])
        # The overlapping candidate at 50 ms was eligible but skipped greedily.
        f50 = [t for t in frame if 50 <= t < 12050]
        t50 = [t for t in teacher if 50 <= t < 12050]
        self.assertEqual((len(f50), len(t50)), (24, 24))
        self.assertLessEqual(max(f50), 12050 - TAIL_GUARD_MS)
        self.assertLessEqual(max(t50), 12050 - TAIL_GUARD_MS)

    def test_assign_labels_independent_permutation(self):
        class Reverse:
            @staticmethod
            def shuffle(values):
                values.reverse()

        self.assertEqual(assign_labels(Reverse()),
                         {'A': 'teacher', 'B': 'frame'})
        seen = set()
        for seed in range(64):
            mapping = assign_labels(random.Random(seed))
            self.assertEqual(set(mapping), {'A', 'B'})
            self.assertEqual(set(mapping.values()), set(METHODS))
            seen.add((mapping['A'], mapping['B']))
        self.assertEqual(seen, {('frame', 'teacher'), ('teacher', 'frame')})

    def test_click_relative_boundaries(self):
        rate = 1000
        click = click_wave(rate)
        self.assertEqual(len(click), 25)
        base = np.zeros((12000, 2), dtype=np.float32)
        out = add_clicks(base, rate, [0, 500, 11975], click)
        self.assertEqual(out.dtype, np.float32)
        mono = click[:, None].astype(np.float32)
        self.assertTrue(np.array_equal(out[:25], np.repeat(mono, 2, axis=1)))
        self.assertTrue(np.array_equal(out[500:525],
                                       np.repeat(mono, 2, axis=1)))
        self.assertTrue(np.array_equal(out[11975:12000],
                                       np.repeat(mono, 2, axis=1)))
        self.assertTrue(np.all(out[25:500] == 0))
        with self.assertRaises(ValueError):
            add_clicks(base, rate, [11976], click)
        with self.assertRaises(ValueError):
            add_clicks(base, rate, [-1], click)

    def test_gain_stems_sum_and_no_clip(self):
        rng = np.random.default_rng(1)
        guitar = (rng.normal(size=(24000, 2)) * .2).astype(np.float32)
        backing = (rng.normal(size=(24000, 2)) * .3).astype(np.float32)
        gain = full_gain(guitar, backing)
        self.assertAlmostEqual(gain, .75)
        g, b, o = scaled_window(guitar, backing, 0, 1000, gain)
        self.assertEqual(o.dtype, np.float32)
        self.assertTrue(np.array_equal(o, g + b))
        self.assertLess(float(np.max(np.abs(o))), 1.)
        loud_g = (rng.normal(size=(12000, 2)) * 4).astype(np.float32)
        loud_b = (rng.normal(size=(12000, 2)) * 4).astype(np.float32)
        loud_gain = full_gain(loud_g, loud_b)
        self.assertLess(loud_gain, 1.)
        g2, b2, o2 = scaled_window(loud_g, loud_b, 0, 1000, loud_gain)
        self.assertTrue(np.array_equal(o2, g2 + b2))
        self.assertLessEqual(float(np.max(np.abs(o2))), .75 + 1e-6)

    def test_load_paths_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'paths.csv'
            header = 'song,split,method,input,order,time_ms\n'
            p.write_text(
                header
                + 'Metal madness,validation,frame,full,0,220\n'
                + 'Metal madness,validation,frame,full,1,10\n'
                + 'Metal madness,validation,teacher,full,0,40\n'
                + 'Metal madness,validation,flux,full,0,999\n'
                + 'Metal madness,validation,frame,no_guitar,0,555\n',
                encoding='utf-8-sig')
            self.assertEqual(load_paths(p),
                             {'frame': [10, 220], 'teacher': [40]})
            p.write_text(
                header + 'War of freedom,validation,frame,full,0,10\n'
                + 'Metal madness,validation,teacher,full,0,40\n',
                encoding='utf-8-sig')
            with self.assertRaises(ValueError):
                load_paths(p)
            p.write_text(
                header + 'Metal madness,validation,frame,full,0,10\n'
                + 'Metal madness,validation,frame,full,1,10\n'
                + 'Metal madness,validation,teacher,full,0,40\n',
                encoding='utf-8-sig')
            with self.assertRaises(ValueError):
                load_paths(p)
            p.write_text(header + 'Metal madness,validation,frame,full,0,10\n',
                         encoding='utf-8-sig')
            with self.assertRaises(ValueError):
                load_paths(p)

    def test_synthetic_build_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            archive = d / 'sectoid.tar.gz'
            license_bytes = b'Copyright (c) 2007 by Sectoid\n'
            with tarfile.open(archive, 'w:gz') as tf:
                info = tarfile.TarInfo(
                    'fretsonfire-songs-sectoid-1.dfsg/Metal madness/License.txt')
                info.size = len(license_bytes)
                tf.addfile(info, io.BytesIO(license_bytes))
            rate = 8000
            rng = np.random.default_rng(42)
            guitar = (rng.normal(size=(36 * rate, 2)) * .2).astype(np.float32)
            backing = (rng.normal(size=(36 * rate, 2)) * .3).astype(np.float32)
            frame_times, teacher_times = [], []
            for w in (0, 12000, 24000):
                frame_times.append(w)
                frame_times.extend(w + 100 * i for i in range(1, 23))
                frame_times.append(w + 11975)
                teacher_times.append(w + 50)
                teacher_times.extend(w + 50 + 100 * i for i in range(1, 23))
                teacher_times.append(w + 11950)
            paths_file = d / 'paths.csv'
            with paths_file.open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['song', 'split', 'method', 'input', 'order',
                                 'time_ms'])
                for method, times in (('frame', frame_times),
                                      ('teacher', teacher_times)):
                    for order, t in enumerate(sorted(times)):
                        writer.writerow(['Metal madness', 'validation', method,
                                         'full', order, t])
            out = d / 'run-listen'
            with patch('run_listen.songs',
                       return_value=[('Metal madness', rate, guitar, backing,
                                      b'')]) as source:
                windows, clicks, peak = build(archive, paths_file, out,
                                              rng=random.Random(7))
            source.assert_called_once_with(archive, 'validation')
            self.assertEqual((windows, clicks), (3, 72))
            self.assertLess(peak, 1.0)
            self.assertEqual((out / 'License.txt').read_bytes(), license_bytes)
            names = {'original.wav', 'A.wav', 'B.wav', 'guitar.wav',
                     'backing.wav'}
            gain = full_gain(guitar, backing)
            for index, start in enumerate((0, 12000, 24000), 1):
                clip = out / f'{index:02d}'
                self.assertEqual({p.name for p in clip.iterdir()}, names)
                for name in names:
                    info = sf.info(clip / name)
                    self.assertEqual(info.subtype, 'FLOAT')
                    self.assertEqual(info.samplerate, rate)
                    self.assertEqual(info.channels, 2)
                    self.assertEqual(info.frames, round(WINDOW_MS * rate / 1000))
                o, _ = sf.read(clip / 'original.wav', dtype='float32',
                               always_2d=True)
                g, _ = sf.read(clip / 'guitar.wav', dtype='float32',
                               always_2d=True)
                b, _ = sf.read(clip / 'backing.wav', dtype='float32',
                               always_2d=True)
                self.assertTrue(np.array_equal(o, g + b))
                expected = scaled_window(guitar, backing, start, rate, gain)[2]
                self.assertTrue(np.array_equal(o, expected))
                for name in names:
                    data, _ = sf.read(clip / name, dtype='float32',
                                      always_2d=True)
                    self.assertLess(float(np.max(np.abs(data))), 1.0)
            with (out / 'windows.csv').open(newline='', encoding='utf-8-sig') as f:
                window_rows = list(csv.reader(f))
            self.assertEqual(window_rows[0],
                             ['片段', '起点毫秒', '终点毫秒', '时长毫秒',
                              '每版点击数量'])
            self.assertEqual([int(r[1]) for r in window_rows[1:]],
                             [0, 12000, 24000])
            self.assertEqual([int(r[4]) for r in window_rows[1:]], [24, 24, 24])
            with (out / 'key.csv').open(newline='', encoding='utf-8-sig') as f:
                key_rows = list(csv.DictReader(f))
            self.assertEqual(len(key_rows), 144)
            by_clip = {}
            for row in key_rows:
                by_clip.setdefault(row['clip'], {}).setdefault(
                    row['label'], []).append(row)
            for clip, labels in by_clip.items():
                self.assertEqual(set(labels), {'A', 'B'})
                methods = {label: {r['method'] for r in rows}
                           for label, rows in labels.items()}
                self.assertEqual(methods['A'] | methods['B'], set(METHODS))
                self.assertNotEqual(methods['A'], methods['B'])
                for row in labels['A'] + labels['B']:
                    self.assertEqual(int(row['clip_ms']),
                                     int(row['song_ms'])
                                     - (int(clip) - 1) * 12000)
            with (out / 'ratings.csv').open(newline='', encoding='utf-8-sig') as f:
                rating_rows = list(csv.reader(f))
            self.assertEqual(rating_rows,
                             [['匿名编号', '片段', '偏好A/B/无差异/不确定',
                               '跟随吉他程度', '连贯性', '意见']])
            anonymous = ((out / 'windows.csv').read_text(encoding='utf-8-sig')
                         + (out / 'ratings.csv').read_text(encoding='utf-8-sig'))
            self.assertNotIn('frame', anonymous)
            self.assertNotIn('teacher', anonymous)
            before = {p: p.read_bytes() for p in out.rglob('*') if p.is_file()}
            with patch('run_listen.songs') as again:
                with self.assertRaises(FileExistsError):
                    build(archive, paths_file, out)
                again.assert_not_called()
            after = {p: p.read_bytes() for p in out.rglob('*') if p.is_file()}
            self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
