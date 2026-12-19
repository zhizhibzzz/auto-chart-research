"""Unit tests for research/sectoid.py::chart_times.

All MIDI fixtures are synthesised in memory with mido; no real chart files
are read.
"""
import io
import unittest

import mido

from sectoid import chart_times


def _save(mid):
    buffer = io.BytesIO()
    mid.save(file=buffer)
    return buffer.getvalue()


def _track(events):
    """Build a track from (absolute_tick, message) pairs."""
    ordered = sorted(enumerate(events), key=lambda item: (item[1][0], item[0]))
    track = mido.MidiTrack()
    previous = 0
    for _, (tick, message) in ordered:
        if tick < previous:
            raise ValueError("event ticks must be non-negative")
        track.append(message.copy(time=tick - previous))
        previous = tick
    return track


def _single(events, ticks_per_beat=480):
    mid = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    mid.tracks.append(_track(events))
    return _save(mid)


def _multi(tracks, ticks_per_beat=480):
    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    for events in tracks:
        mid.tracks.append(_track(events))
    return _save(mid)


def _on(pitch, tick, velocity=80, channel=0):
    message = mido.Message(
        "note_on", note=pitch, velocity=velocity, channel=channel
    )
    return tick, message


def _off(pitch, tick, velocity=0, channel=0):
    message = mido.Message(
        "note_off", note=pitch, velocity=velocity, channel=channel
    )
    return tick, message


def _tempo(bpm, tick=0):
    return tick, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))


class ChartTimesTests(unittest.TestCase):
    TOL = 1e-6

    def assertChart(self, result, expected):
        self.assertIs(type(result), dict)
        self.assertEqual(set(result), set(expected))
        for bucket in result:
            self.assertIs(type(bucket), int)
            self.assertIs(type(result[bucket]), list)
        for bucket, want in expected.items():
            got = result[bucket]
            self.assertEqual(
                len(got), len(want),
                msg=f"bucket {bucket}: {got!r} != {want!r}",
            )
            for value, target in zip(got, want):
                self.assertIs(type(value), float, msg=f"bucket {bucket}: {value!r}")
                self.assertAlmostEqual(
                    value, target, delta=self.TOL,
                    msg=f"bucket {bucket}: {got!r} != {want!r}",
                )

    def test_default_tempo_is_120_bpm(self):
        raw = _single(
            [_on(60, 0), _on(64, 96), _on(62, 288)],
            ticks_per_beat=96,
        )
        self.assertChart(
            chart_times(raw, 2000.0),
            {60: [0.0, 500.0, 1500.0]},
        )

    def test_constant_tempo_respects_bpm_and_ticks_per_beat(self):
        cases = (
            ("60_bpm", 60, 480, [0.0, 1000.0, 2000.0], 2500.0),
            ("240_bpm", 240, 480, [0.0, 250.0, 500.0], 1000.0),
            ("75_bpm", 75, 384, [0.0, 800.0, 1600.0], 2000.0),
            ("150_bpm", 150, 96, [0.0, 400.0, 800.0], 1200.0),
        )
        for name, bpm, tpb, expected, duration in cases:
            with self.subTest(name):
                raw = _single(
                    [
                        _tempo(bpm, 0),
                        _on(72, 0),
                        _on(75, tpb),
                        _on(73, 2 * tpb),
                    ],
                    ticks_per_beat=tpb,
                )
                self.assertChart(chart_times(raw, duration), {72: expected})

    def test_fractional_millisecond_values_remain_floats(self):
        raw = _single(
            [
                _tempo(120, 0),
                _on(60, 0),
                _on(61, 1),
                _on(62, 481),
            ],
            ticks_per_beat=480,
        )
        expected = [0.0, 500.0 / 480.0, 481 * 500.0 / 480.0]
        self.assertChart(chart_times(raw, 1000.0), {60: expected})

    def test_tempo_change_mid_track_maps_ticks_to_milliseconds(self):
        raw = _single(
            [
                _tempo(120, 0),
                _on(60, 0),
                (240, mido.MetaMessage("marker", text="ignored")),
                (480, mido.MetaMessage("time_signature", numerator=3, denominator=4)),
                _on(61, 480),
                _tempo(60, 960),
                _on(62, 960),
                _on(63, 1440),
                _on(64, 1920),
                _tempo(240, 1920),
                _on(60, 2400),
            ],
            ticks_per_beat=480,
        )
        self.assertChart(
            chart_times(raw, 4000.0),
            {60: [0.0, 500.0, 1000.0, 2000.0, 3000.0, 3250.0]},
        )

    def test_default_tempo_applies_before_first_tempo_event(self):
        # Standard MIDI files start at 120 BPM until the first set_tempo event.
        conductor = [
            (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
            _tempo(60, 480),
        ]
        notes = [
            _on(60, 0),
            _on(61, 480),
            _on(62, 960),
            _on(63, 1440),
        ]
        raw = _multi([conductor, notes], ticks_per_beat=480)
        self.assertChart(
            chart_times(raw, 3000.0),
            {60: [0.0, 500.0, 1500.0, 2500.0]},
        )

    def test_format_1_multitrack_chords_and_merging(self):
        conductor = [
            (0, mido.MetaMessage("track_name", name="conductor")),
            _tempo(120, 0),
            (768, mido.MetaMessage("marker", text="mid")),
            _tempo(75, 1536),
        ]
        track_a = [
            _on(61, 1536, velocity=90, channel=1),
            _on(61, 1536, velocity=1, channel=1),
            _on(62, 2304, velocity=127, channel=1),
        ]
        track_b = [
            _on(60, 384, velocity=80),
            _on(72, 384, velocity=70),
            _off(60, 768, velocity=64),
            _on(64, 1536, velocity=60),
            _on(76, 2304, velocity=60),
        ]
        raw = _multi(
            [conductor, track_a, track_b, []],
            ticks_per_beat=384,
        )
        self.assertChart(
            chart_times(raw, 4000.0),
            {
                60: [500.0, 2000.0, 3600.0],
                72: [500.0, 3600.0],
            },
        )

    def test_lane_ranges_route_all_twenty_pitches(self):
        events = [_tempo(120, 0)]
        tick = 0
        for pitch in range(60, 65):
            events.append(_on(pitch, tick))
            tick += 96
        for pitch in range(72, 77):
            events.append(_on(pitch, tick))
            tick += 96
        for pitch in range(84, 89):
            events.append(_on(pitch, tick))
            tick += 96
        for pitch in range(96, 101):
            events.append(_on(pitch, tick))
            tick += 96
        raw = _single(events, ticks_per_beat=480)
        self.assertChart(
            chart_times(raw, 2500.0),
            {
                60: [0.0, 100.0, 200.0, 300.0, 400.0],
                72: [500.0, 600.0, 700.0, 800.0, 900.0],
                84: [1000.0, 1100.0, 1200.0, 1300.0, 1400.0],
                96: [1500.0, 1600.0, 1700.0, 1800.0, 1900.0],
            },
        )

    def test_only_buckets_with_positive_onsets_are_present(self):
        raw = _single(
            [
                _on(64, 0),
                _on(76, 480, velocity=1),
                _on(76, 480, velocity=127),
            ],
            ticks_per_beat=480,
        )
        self.assertChart(
            chart_times(raw, 1000.0),
            {60: [0.0], 72: [500.0]},
        )

    def test_same_tick_chords_merge_within_bucket_not_across_buckets(self):
        raw = _single(
            [
                _tempo(120, 0),
                _on(60, 0, velocity=20),
                _on(61, 0, velocity=40),
                _on(62, 0, velocity=60),
                _on(63, 0, velocity=80),
                _on(64, 0, velocity=100),
                _on(60, 0, velocity=127, channel=1),
                _on(60, 480, velocity=1),
                _on(60, 480, velocity=90),
                _on(64, 480, velocity=64),
                _on(60, 960, velocity=70),
                _on(72, 960, velocity=70),
                _on(96, 960, velocity=70),
                _on(72, 1440, velocity=50),
                _on(76, 1440, velocity=50),
                _on(84, 1440, velocity=50),
                _on(88, 1440, velocity=50),
            ],
            ticks_per_beat=480,
        )
        self.assertChart(
            chart_times(raw, 2000.0),
            {
                60: [0.0, 500.0, 1000.0],
                72: [1000.0, 1500.0],
                84: [1500.0],
                96: [1000.0],
            },
        )

    def test_zero_velocity_note_on_and_note_off_are_ignored(self):
        raw = _single(
            [
                _on(60, 0, velocity=80),
                # Illegal pitches are fine on ignored events (note_off / velocity 0).
                _off(65, 120, velocity=127),
                _on(36, 240, velocity=0),
                _on(62, 360, velocity=0),
                _on(64, 480, velocity=100),
                _on(64, 600, velocity=0),
                _off(60, 720, velocity=64),
                _on(59, 960, velocity=0),
                _on(72, 960, velocity=1),
                _off(127, 1080, velocity=127),
                _on(100, 1320, velocity=0),
                _on(84, 1440, velocity=127),
                _off(72, 1680, velocity=0),
                _on(96, 1680, velocity=0),
            ],
            ticks_per_beat=480,
        )
        self.assertChart(
            chart_times(raw, 2000.0),
            {
                60: [0.0, 500.0],
                72: [1000.0],
                84: [1500.0],
            },
        )

    def test_empty_or_silent_chart_raises_value_error(self):
        only_meta = _single(
            [
                (0, mido.MetaMessage("track_name", name="empty")),
                _tempo(120, 0),
                (480, mido.MetaMessage("marker", text="still empty")),
                _tempo(60, 960),
            ],
            ticks_per_beat=480,
        )
        only_zero_and_off = _single(
            [
                _off(60, 0, velocity=64),
                _on(60, 0, velocity=0),
                _off(65, 120, velocity=127),
                _on(36, 240, velocity=0),
                _on(72, 480, velocity=0),
            ],
            ticks_per_beat=480,
        )
        silent_multitrack = _multi(
            [
                [(0, mido.MetaMessage("track_name", name="conductor"))],
                [_on(72, 0, velocity=0), _off(60, 480, velocity=64)],
                [],
            ],
            ticks_per_beat=480,
        )
        cases = {
            "only_meta_events": only_meta,
            "only_zero_velocity_and_note_off": only_zero_and_off,
            "silent_multitrack": silent_multitrack,
        }
        for name, raw in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    chart_times(raw, 2000.0)

    def test_illegal_positive_velocity_pitches_raise_value_error(self):
        illegal_pitches = (0, 36, 59, 65, 71, 77, 83, 89, 95, 101, 127)
        for pitch in illegal_pitches:
            for velocity in (1, 64, 127):
                with self.subTest(pitch=pitch, velocity=velocity):
                    raw = _single(
                        [_tempo(120, 0), _on(pitch, 0, velocity=velocity)],
                        ticks_per_beat=480,
                    )
                    with self.assertRaises(ValueError):
                        chart_times(raw, 1000.0)

    def test_illegal_pitch_in_valid_looking_multitrack_chart_raises(self):
        raw = _multi(
            [
                [_tempo(120, 0)],
                [_on(60, 0), _on(72, 0), _on(84, 0), _on(96, 0)],
                [_on(64, 480), _on(68, 960)],
            ],
            ticks_per_beat=480,
        )
        with self.assertRaises(ValueError):
            chart_times(raw, 2000.0)

    def test_out_of_bounds_onsets_raise_value_error(self):
        cases = {
            "one_ms_past_duration": (
                _single(
                    [_tempo(120, 0), _on(60, 960)],
                    ticks_per_beat=480,
                ),
                999.0,
            ),
            "late_note_in_populated_chart": (
                _single(
                    [
                        _tempo(120, 0),
                        _on(60, 0),
                        _on(72, 480),
                        _on(84, 720),
                        _on(96, 1440),
                    ],
                    ticks_per_beat=480,
                ),
                1200.0,
            ),
            "tempo_converted_ms_exceeds_duration": (
                _single(
                    [_tempo(60, 0), _on(60, 960)],
                    ticks_per_beat=480,
                ),
                1500.0,
            ),
            "late_note_on_another_track": (
                _multi(
                    [
                        [_tempo(120, 0)],
                        [_on(60, 0), _on(64, 480)],
                        [_on(72, 720), _on(76, 1440)],
                    ],
                    ticks_per_beat=480,
                ),
                1000.0,
            ),
        }
        for name, (raw, duration_ms) in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    chart_times(raw, duration_ms)


if __name__ == "__main__":
    unittest.main()
