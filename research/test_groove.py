"""Unit tests for research/groove_data.py and research/groove_eval.py."""
import tempfile
import unittest
from pathlib import Path

import mido

from groove_data import TEST, TRAIN
from groove_eval import references

TEMPO = 500000  # 120 BPM


def write_midi(path, events, ticks_per_beat=500):
    midi = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    previous = 0
    for tick, message in sorted(events, key=lambda item: item[0]):
        track.append(message.copy(time=tick - previous))
        previous = tick
    track.append(mido.MetaMessage('end_of_track', time=0))
    midi.save(path)


def read_references(events, ticks_per_beat=500):
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / 'test.mid'
        write_midi(path, events, ticks_per_beat)
        return references(path)


def note(tick, number, velocity=100):
    return tick, mido.Message('note_on', note=number, velocity=velocity)


def tempo(tick, value):
    return tick, mido.MetaMessage('set_tempo', tempo=value)


class GrooveDataTests(unittest.TestCase):
    def test_six_entries_per_split(self):
        self.assertEqual(len(TRAIN), 6)
        self.assertEqual(len(TEST), 6)

    def test_drummers_do_not_cross_splits(self):
        train = {entry.split('/')[0] for entry in TRAIN}
        test = {entry.split('/')[0] for entry in TEST}
        self.assertTrue(train.isdisjoint(test))


class ReferencesTests(unittest.TestCase):
    def test_note_families_and_other_notes(self):
        # ticks_per_beat=500 with a 500000 us tempo gives 1 ms per tick.
        result = read_references([
            tempo(0, TEMPO),
            note(0, 36),
            note(100, 38),
            note(200, 40),
            note(300, 37),
            note(400, 46),
            note(500, 26),
            note(600, 42),
            note(700, 22),
            note(800, 44),
            note(900, 35),
            note(1000, 39),
            note(1100, 43),
            note(1200, 49),
        ])
        self.assertEqual(result, {
            'kick': [0],
            'snare': [100, 200, 300],
            'oh': [400, 500],
            'ch': [600, 700, 800],
        })

    def test_velocity_zero_and_note_off_are_ignored(self):
        result = read_references([
            tempo(0, TEMPO),
            note(0, 36),
            note(100, 38, 80),
            (150, mido.Message('note_off', note=38, velocity=0)),
            note(200, 38, 0),
            note(300, 36, 0),
            note(400, 46, 0),
            note(500, 42, 0),
            (600, mido.Message('note_off', note=36, velocity=0)),
            (700, mido.Message('note_off', note=46, velocity=0)),
            (800, mido.Message('note_off', note=42, velocity=0)),
        ])
        self.assertEqual(result, {
            'kick': [0],
            'snare': [100],
            'oh': [],
            'ch': [],
        })

    def test_same_tick_dedup_is_per_family(self):
        result = read_references([
            tempo(0, TEMPO),
            note(100, 38),
            note(100, 40),
            note(100, 37),
            note(200, 42),
            note(200, 22),
            note(200, 44),
            note(300, 46),
            note(300, 26),
            note(400, 36),
            note(400, 36, 80),
            note(500, 36),
            note(500, 38),
        ])
        self.assertEqual(result, {
            'kick': [400, 500],
            'snare': [100, 500],
            'oh': [300],
            'ch': [200],
        })

    def test_tempo_changes_convert_ticks_to_milliseconds(self):
        result = read_references([
            tempo(0, 500000),   # 500 ticks/beat, 1 ms/tick
            note(0, 36),
            note(100, 38),
            tempo(500, 1000000),  # 2 ms/tick
            note(500, 46),
            note(650, 40),
            tempo(800, 250000),  # 0.5 ms/tick
            note(800, 42),
            note(1000, 22),
            note(1200, 37),
        ])
        self.assertEqual(result, {
            'kick': [0],
            'snare': [100, 800, 1300],
            'oh': [500],
            'ch': [1100, 1200],
        })


if __name__ == '__main__':
    unittest.main()
