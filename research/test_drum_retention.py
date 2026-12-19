"""Unit, snapshot, protection and retained-artifact tests for Study 41."""
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "drum-retention-41"
BUILD = AUDIT / "build"
RAW = BUILD / "raw"
DATA = ROOT / "research" / "data"
SNAPSHOT = DATA / "drum_retention.csv"
SCRIPT = ROOT / "research" / "drum_retention.py"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import drum_retention as dr  # noqa: E402
import groove_data  # noqa: E402
import groove_eval  # noqa: E402
import listening  # noqa: E402
from onsets import matches  # noqa: E402

EXPECTED_SNAPSHOT_SHA256 = (
    "501ad309ca44b1eb25331b115028445f982884062d287b1f271d3562853538aa")
EXPECTED_RAW_FILES = {
    "models.csv", "inputs.csv", "endpoint_alignment.csv", "predictions.csv",
    "reference_events.csv", "matched_events.csv", "failures.csv",
}
EXPECTED_RAW_COUNTS = {
    "models.csv": 6,
    "inputs.csv": 6,
    "endpoint_alignment.csv": 504,
    "predictions.csv": 5399,
    "reference_events.csv": 3264,
    "matched_events.csv": 2218,
    "failures.csv": 89,
}
EXPECTED_RAW_HEADERS = {
    "models.csv": dr.MODEL_FIELDS,
    "inputs.csv": dr.INPUT_FIELDS,
    "endpoint_alignment.csv": dr.ENDPOINT_FIELDS,
    "predictions.csv": dr.PREDICTION_FIELDS,
    "reference_events.csv": dr.REFERENCE_EVENT_FIELDS,
    "matched_events.csv": dr.MATCHED_FIELDS,
    "failures.csv": dr.FAILURE_FIELDS,
}
EXPECTED_OVERALL = {
    "orig": {
        "d_tp": 221, "d_fp": 142, "d_fn": 323, "dt_tp": 44,
        "dt_fp": 156, "dt_fn": 500, "both_hit": 32, "lost": 189,
        "added": 12, "neither": 311, "retention_rate": 0.14479638,
        "t_drum_false_positive": 325, "t_coincidental_hits": 27,
        "dt_t_hit_overlap": 17,
    },
    "mono36": {
        "d_tp": 197, "d_fp": 180, "d_fn": 347, "dt_tp": 24,
        "dt_fp": 84, "dt_fn": 520, "both_hit": 17, "lost": 180,
        "added": 7, "neither": 340, "retention_rate": 0.086294416,
        "t_drum_false_positive": 179, "t_coincidental_hits": 22,
        "dt_t_hit_overlap": 14,
    },
    "joint36": {
        "d_tp": 202, "d_fp": 175, "d_fn": 342, "dt_tp": 39,
        "dt_fp": 195, "dt_fn": 505, "both_hit": 28, "lost": 174,
        "added": 11, "neither": 331, "retention_rate": 0.138613861,
        "t_drum_false_positive": 444, "t_coincidental_hits": 26,
        "dt_t_hit_overlap": 19,
    },
    "multi38": {
        "d_tp": 184, "d_fp": 111, "d_fn": 360, "dt_tp": 33,
        "dt_fp": 112, "dt_fn": 511, "both_hit": 25, "lost": 159,
        "added": 8, "neither": 352, "retention_rate": 0.135869565,
        "t_drum_false_positive": 281, "t_coincidental_hits": 19,
        "dt_t_hit_overlap": 13,
    },
    "joint06": {
        "d_tp": 338, "d_fp": 54, "d_fn": 206, "dt_tp": 226,
        "dt_fp": 202, "dt_fn": 318, "both_hit": 217, "lost": 121,
        "added": 9, "neither": 197, "retention_rate": 0.642011834,
        "t_drum_false_positive": 508, "t_coincidental_hits": 39,
        "dt_t_hit_overlap": 24,
    },
    "mixed06": {
        "d_tp": 337, "d_fp": 45, "d_fn": 207, "dt_tp": 231,
        "dt_fp": 40, "dt_fn": 313, "both_hit": 231, "lost": 106,
        "added": 0, "neither": 207, "retention_rate": 0.685459941,
        "t_drum_false_positive": 90, "t_coincidental_hits": 9,
        "dt_t_hit_overlap": 5,
    },
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def header(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class ModelAndIdentityTests(unittest.TestCase):
    def test_six_frozen_models_hashes_groups_and_baselines(self):
        models, metas = dr.load_models()
        self.assertEqual(tuple(models), (
            "orig", "mono36", "joint36", "multi38", "joint06", "mixed06"))
        self.assertEqual(dr.METHODS, tuple(models))
        expected = {
            "orig": (
                "4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace",
                "local/voices.npz", "synthetic_only", 0, 0),
            "mono36": (
                "6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5",
                "local/paired-voice-36/models/mono.npz",
                "synthetic_only", 0, 0),
            "joint36": (
                "b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26",
                "local/paired-voice-36/models/joint.npz",
                "synthetic_only", 0, 0),
            "multi38": (
                "4dbab3c8d242ca9863ebc88b6fb1792207b9bc4fb2d04cc8957966120df2931c",
                "local/width-voice-38/models/multi.npz",
                "synthetic_only", 0, 0),
            "joint06": (
                "af139ed343d7644a91c0fe411b7bd56a2e6e52b2464279454dbb8b7ba9cdafd3",
                "local/voices-joint.npz", "real_drums_added", 1, 0),
            "mixed06": (
                "22eccf1a979fe102d9f735c9c9e0ce883160cb694831977c36ed11873adb25e7",
                "local/voices-joint-mixed.npz",
                "real_drums_and_mixed_added", 1, 1),
        }
        for meta in metas:
            digest, relative, group, real_drums, melody = expected[
                meta["model_id"]]
            self.assertEqual(meta["sha256_before"], digest)
            self.assertEqual(meta["file"], relative)
            self.assertEqual(meta["bytes"], 44506)
            self.assertEqual(meta["training_group"], group)
            self.assertEqual(meta["uses_real_drums"], real_drums)
            self.assertEqual(meta["uses_real_melody_overlay"], melody)
            model = models[meta["model_id"]]
            self.assertEqual(set(model), {
                "names", "center", "bias", "weights", "thresholds"})
            self.assertEqual(tuple(str(name) for name in model["names"]),
                             dr.ALL_FAMILIES)
            self.assertEqual(model["center"].shape, (672,))
            self.assertEqual(model["bias"].shape, (7,))
            self.assertEqual(model["weights"].shape, (672, 7))
            self.assertEqual(model["thresholds"].shape, (7,))
        unchanged = dr.verify_models_unchanged(metas)
        self.assertEqual(len(unchanged), 6)
        for row in unchanged:
            self.assertEqual(row["unchanged"], 1)
            self.assertEqual(row["sha256_before"], row["sha256_after"])
        self.assertNotEqual(
            expected["joint36"][0], expected["joint06"][0])
        self.assertEqual(
            sha256_file(DATA / dr.STUDY06_SNAPSHOT), dr.STUDY06_SHA256)
        self.assertEqual(
            sha256_file(DATA / dr.STUDY39_SNAPSHOT), dr.STUDY39_SHA256)
        local39 = (ROOT / "local" / "groove-transfer-39" / "build"
                   / dr.STUDY39_SNAPSHOT)
        self.assertEqual(sha256_file(local39), dr.STUDY39_SHA256)
        baselines = dr.load_baselines()
        self.assertEqual(len(baselines["06"]), 546)
        self.assertEqual(len(baselines["39"]), 1344)
        self.assertEqual(
            sha256_file(TEMP_ROOT / "source.zip"), listening.ARCHIVE_SHA256)
        records = groove_data.verify(TEMP_ROOT / "groove")
        self.assertEqual(
            [row["id"] for row in records if row["split"] == "test"],
            list(groove_data.TEST))


class MatchingTests(unittest.TestCase):
    def test_match_indices_same_rule_boundaries_and_unique_indices(self):
        self.assertEqual(dr.match_indices([100], [125], 25), [(0, 0)])
        self.assertEqual(dr.match_indices([100], [75], 25), [(0, 0)])
        self.assertEqual(dr.match_indices([100], [125.000001], 25), [])
        self.assertEqual(dr.match_indices([100], [74.999999], 25), [])
        self.assertEqual(dr.match_indices([], [1, 2], 25), [])
        self.assertEqual(dr.match_indices([1, 2], [], 25), [])
        with self.assertRaises(ValueError):
            dr.match_indices([1], [1], -0.001)
        self.assertEqual(dr.match_indices([0, 0, 0], [0, 0], 0),
                         [(0, 0), (1, 1)])
        self.assertEqual(dr.match_indices([10, 0], [0, 10], 0),
                         [(1, 0), (0, 1)])
        rng = np.random.default_rng(20261219)
        for _ in range(200):
            pred = sorted(rng.integers(-100, 101, size=int(rng.integers(0, 30)))
                          .astype(float).tolist())
            ref = sorted(rng.integers(-100, 101, size=int(rng.integers(0, 30)))
                         .astype(float).tolist())
            tol = float(rng.choice([0, 5, 10, 25]))
            pairs = dr.match_indices(pred, ref, tol)
            self.assertEqual(len(pairs), matches(pred, ref, tol))
            self.assertEqual(len({p for p, _ in pairs}), len(pairs))
            self.assertEqual(len({r for _, r in pairs}), len(pairs))
            pred_values = [pred[p] for p, _ in pairs]
            ref_values = [ref[r] for _, r in pairs]
            self.assertEqual(pred_values, sorted(pred_values))
            self.assertEqual(ref_values, sorted(ref_values))
            for pred_index, ref_index in pairs:
                self.assertLessEqual(abs(pred[pred_index] - ref[ref_index]),
                                     tol)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class DecompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segments, cls.input_rows = dr.collect_inputs(
            TEMP_ROOT / "groove", TEMP_ROOT / "source.zip")

    def test_six_inputs_exact_waveform_reference_and_time(self):
        self.assertEqual(len(self.segments), 6)
        self.assertEqual(len(self.input_rows), 6)
        self.assertEqual([row["segment_id"] for row in self.input_rows],
                         list(groove_data.TEST))
        self.assertEqual([row["bar"] for row in self.input_rows],
                         list(dr.TEST_BARS))
        self.assertEqual(sum(int(row["drum_ref_count"])
                             for row in self.input_rows), 544)
        self.assertEqual(sum(int(row["melody_ref_count"])
                             for row in self.input_rows), 708)
        self.assertEqual(sum(int(row["near_melody_ref_count"])
                             for row in self.input_rows), 183)
        self.assertEqual(sum(int(row["other_melody_ref_count"])
                             for row in self.input_rows), 361)
        for segment, row in zip(self.segments, self.input_rows, strict=True):
            self.assertEqual(row["frames"], 604800)
            self.assertEqual(row["rate"], 44100)
            self.assertEqual(row["seconds"], 13.714286)
            self.assertEqual(row["d_channels"], 2)
            self.assertEqual(row["t_channels"], 2)
            self.assertEqual(row["dt_channels"], 2)
            self.assertEqual(row["dt_overlay_exact"], 1)
            self.assertEqual(row["dt_overlay_max_abs_diff"], 0.0)
            self.assertEqual(row["reference_exact"], 1)
            self.assertEqual(row["dt_pcm_sha256"], row["overlay_pcm_sha256"])
            self.assertEqual(row["overlay_reference_sha256"],
                             row["rebuilt_reference_sha256"])
            self.assertGreater(float(row["scale"]), 0.0)
            self.assertEqual(
                int(row["near_melody_ref_count"])
                + int(row["other_melody_ref_count"]),
                int(row["drum_ref_count"]))
            self.assertTrue(np.array_equal(segment["D"] + segment["T"],
                                           segment["DT"]))
            self.assertEqual(segment["DT"].shape, (604800, 2))
            self.assertEqual(dr.pcm_sha256(segment["DT"]),
                             row["dt_pcm_sha256"])
            self.assertEqual(dr.pcm_sha256(segment["D"]),
                             row["d_pcm_sha256"])
            self.assertEqual(dr.pcm_sha256(segment["T"]),
                             row["t_pcm_sha256"])

    def test_mono_broadcast_and_stereo_preserved_exact(self):
        by_id = {row["segment_id"]: row for row in self.input_rows}
        mono_ids = {"drummer3/session1/11", "drummer9/session1/7"}
        for segment_id, row in by_id.items():
            if segment_id in mono_ids:
                self.assertEqual(row["source_channels"], 1)
                self.assertEqual(row["source_mono"], 1)
                self.assertEqual(row["mono_broadcast"], 1)
                self.assertEqual(row["d_channels"], 2)
                self.assertEqual(row["d_different_samples"], 0)
                self.assertEqual(row["d_max_abs_channel_diff"], 0.0)
                self.assertEqual(row["d_identical_channels"], 1)
            else:
                self.assertEqual(row["source_channels"], 2)
                self.assertEqual(row["source_mono"], 0)
                self.assertEqual(row["mono_broadcast"], 0)
                self.assertEqual(row["d_channels"], 2)
                self.assertGreater(int(row["d_different_samples"]), 0)
                self.assertGreater(float(row["d_max_abs_channel_diff"]), 0.0)
                self.assertEqual(row["d_identical_channels"], 0)
        for segment in self.segments:
            if segment["segment_id"] in mono_ids:
                self.assertTrue(np.array_equal(
                    segment["D"][:, 0], segment["D"][:, 1]))
        # Independent rebuild of one mono segment against 06 overlay.
        records = groove_data.verify(TEMP_ROOT / "groove")
        record = next(row for row in records
                      if row["id"] == "drummer3/session1/11")
        charts, sounds = listening.load_archive(TEMP_ROOT / "source.zip")
        pcm, rate, reference = groove_eval.recording(TEMP_ROOT / "groove",
                                                     record)
        rebuilt = dr.decompose_overlay(charts["7KA"], sounds, 9, pcm, rate,
                                       reference)
        official, official_rate, official_ref = groove_eval.overlay(
            charts["7KA"], sounds, 9, pcm, rate, reference)
        self.assertEqual(official_rate, listening.RATE)
        self.assertEqual(rebuilt["D"].shape, (604800, 2))
        self.assertTrue(np.array_equal(rebuilt["D"][:, 0], rebuilt["D"][:, 1]))
        self.assertTrue(np.array_equal(rebuilt["DT"], official))
        self.assertEqual(rebuilt["reference"], official_ref)
        self.assertEqual(rebuilt["source_channels"], 1)
        self.assertEqual(rebuilt["broadcast"], 1)


class SnapshotAndDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_csv(SNAPSHOT)
        cls.by_key = {
            (row["model_id"], row["segment_id"], row["family"],
             row["stratum"]): row
            for row in cls.rows
        }

    def test_snapshot_grid_closures_expected_values_and_blanks(self):
        self.assertEqual(header(SNAPSHOT), list(dr.SNAPSHOT_FIELDS))
        self.assertEqual(len(self.rows), 630)
        self.assertTrue(dr.validate_snapshot(self.rows))
        for model_id, expected in EXPECTED_OVERALL.items():
            row = self.by_key[(model_id, "TOTAL", "drums4", "all")]
            self.assertEqual(int(row["reference"]), 544)
            self.assertEqual(int(row["tolerance_ms"]), 25)
            for field, value in expected.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(float(row[field]), value,
                                           places=9, msg=(model_id, field))
                else:
                    self.assertEqual(int(row[field]), value,
                                     msg=(model_id, field))
            near = self.by_key[(model_id, "TOTAL", "drums4",
                                dr.STRATUM_NEAR)]
            other = self.by_key[(model_id, "TOTAL", "drums4",
                                 dr.STRATUM_OTHER)]
            self.assertEqual(int(near["reference"]), 183)
            self.assertEqual(int(other["reference"]), 361)
            self.assertEqual(int(near["reference"]) + int(other["reference"]),
                             544)
        self.assertAlmostEqual(
            float(self.by_key[("orig", "TOTAL", "drums4", "all")]["d_f1"]),
            0.487320838, places=9)
        self.assertAlmostEqual(
            float(self.by_key[("orig", "TOTAL", "drums4", "all")]["dt_f1"]),
            0.11827957, places=9)
        self.assertEqual(
            self.by_key[("orig", "TOTAL", "drums4", "all")]["training_group"],
            "synthetic_only")
        self.assertEqual(
            self.by_key[("mixed06", "TOTAL", "drums4", "all")][
                "training_group"],
            "real_drums_and_mixed_added")
        empty = [row for row in self.rows
                 if int(row["retention_empty"]) == 1]
        self.assertEqual(len(empty), 169)
        self.assertTrue(all(row["retention_rate"] == "" for row in empty))
        for model_id in ("orig", "joint06", "mixed06"):
            row = self.by_key[(model_id, "TOTAL", "oh", "all")]
            self.assertEqual(int(row["d_tp"]), 0)
            self.assertEqual(int(row["retention_empty"]), 1)
            self.assertEqual(row["retention_rate"], "")
        row = self.by_key[("mono36", "TOTAL", "oh", "all")]
        self.assertEqual(int(row["d_tp"]), 6)
        self.assertEqual(int(row["both_hit"]), 0)
        self.assertEqual(int(row["lost"]), 6)
        self.assertEqual(int(row["retention_empty"]), 0)
        self.assertEqual(float(row["retention_rate"]), 0.0)
        self.assertTrue(any(row["d_precision"] == "" for row in self.rows))
        self.assertTrue(any(row["dt_precision"] == "" for row in self.rows))

    def test_validate_snapshot_rejects_tampering(self):
        def clone():
            return [dict(row) for row in self.rows]

        tampered = clone()
        tampered[0]["both_hit"] = str(int(tampered[0]["both_hit"]) + 1)
        with self.assertRaises(ValueError):
            dr.validate_snapshot(tampered)
        tampered = clone()
        row = next(item for item in tampered
                   if int(item["retention_empty"]) == 0)
        row["retention_rate"] = "0.123456789"
        with self.assertRaises(ValueError):
            dr.validate_snapshot(tampered)
        tampered = clone()
        row = next(item for item in tampered
                   if int(item["retention_empty"]) == 1)
        row["retention_rate"] = "0.0"
        with self.assertRaises(ValueError):
            dr.validate_snapshot(tampered)
        tampered = clone()
        tampered[1]["model_id"] = tampered[0]["model_id"]
        tampered[1]["segment_id"] = tampered[0]["segment_id"]
        tampered[1]["family"] = tampered[0]["family"]
        tampered[1]["stratum"] = tampered[0]["stratum"]
        with self.assertRaises(ValueError):
            dr.validate_snapshot(tampered)
        with self.assertRaises(ValueError):
            dr.validate_snapshot(clone()[:-1])

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_reference_events_predictions_and_T_negative_control(self):
        events = load_csv(RAW / "reference_events.csv")
        predictions = load_csv(RAW / "predictions.csv")
        matched = load_csv(RAW / "matched_events.csv")
        self.assertEqual(len(events), 3264)
        self.assertEqual(len(predictions), 5399)
        self.assertEqual(len(matched), 2218)
        event_groups = {}
        for row in events:
            key = (row["model_id"], row["segment_id"], row["family"])
            event_groups.setdefault(key, []).append(row)
            d_hit, dt_hit, t_hit = (
                int(row["d_hit"]), int(row["dt_hit"]), int(row["t_hit"]))
            if d_hit:
                self.assertLessEqual(float(row["d_abs_diff_ms"]), 25.0)
                self.assertNotEqual(row["d_pred_index"], "")
                self.assertEqual(row["d_hit"], "1")
            else:
                self.assertEqual(row["d_pred_index"], "")
                self.assertEqual(row["d_pred_time_ms"], "")
                self.assertEqual(row["d_abs_diff_ms"], "")
            if dt_hit:
                self.assertLessEqual(float(row["dt_abs_diff_ms"]), 25.0)
                self.assertNotEqual(row["dt_pred_index"], "")
            else:
                self.assertEqual(row["dt_pred_index"], "")
                self.assertEqual(row["dt_pred_time_ms"], "")
                self.assertEqual(row["dt_abs_diff_ms"], "")
            if t_hit:
                self.assertLessEqual(float(row["t_abs_diff_ms"]), 25.0)
                self.assertNotEqual(row["t_pred_index"], "")
            else:
                self.assertEqual(row["t_pred_index"], "")
                self.assertEqual(row["t_pred_time_ms"], "")
                self.assertEqual(row["t_abs_diff_ms"], "")
            expected_status = (
                "both" if d_hit and dt_hit else
                "lost" if d_hit and not dt_hit else
                "added" if not d_hit and dt_hit else "neither")
            self.assertEqual(row["status"], expected_status)
            self.assertEqual(int(row["dt_t_hit_overlap"]),
                             int(dt_hit and t_hit))
            self.assertEqual(int(row["near_melody_le25"]),
                             int(float(row["nearest_melody_ms"]) <= 25.0))
        self.assertEqual(
            {row["model_id"] for row in events}, set(dr.METHODS))
        self.assertEqual(sum(len(group) for group in event_groups.values()),
                         3264)
        for model_id in dr.METHODS:
            model_events = [row for row in events
                            if row["model_id"] == model_id]
            self.assertEqual(len(model_events), 544)
            for segment_id in dr.SEGMENT_IDS:
                for family in dr.DRUM_FAMILIES:
                    group = event_groups.get(
                        (model_id, segment_id, family), [])
                    counts = {
                        status: sum(row["status"] == status for row in group)
                        for status in ("both", "lost", "added", "neither")
                    }
                    snap = self.by_key[
                        (model_id, segment_id, family, "all")]
                    for status, field in (
                        ("both", "both_hit"), ("lost", "lost"),
                        ("added", "added"), ("neither", "neither")):
                        self.assertEqual(counts[status], int(snap[field]))
                    self.assertEqual(int(snap["d_tp"]),
                                     counts["both"] + counts["lost"])
                    self.assertEqual(int(snap["dt_tp"]),
                                     counts["both"] + counts["added"])
            # T drum outputs are all false positives; coincidental hits are
            # tracked separately and never subtracted from D+T TP/FP.
            t_predictions = [row for row in predictions
                             if row["model_id"] == model_id
                             and row["input"] == "T"
                             and row["family"] in dr.DRUM_FAMILIES]
            snap_all = self.by_key[(model_id, "TOTAL", "drums4", "all")]
            self.assertEqual(len(t_predictions),
                             int(snap_all["t_drum_false_positive"]))
            self.assertEqual(
                sum(int(row["t_hit"]) for row in model_events),
                int(snap_all["t_coincidental_hits"]))
            self.assertEqual(
                sum(int(row["dt_t_hit_overlap"]) for row in model_events),
                int(snap_all["dt_t_hit_overlap"]))
            self.assertLessEqual(int(snap_all["t_coincidental_hits"]),
                                 int(snap_all["t_drum_false_positive"]))
            self.assertLessEqual(int(snap_all["dt_t_hit_overlap"]),
                                 min(int(snap_all["dt_tp"]),
                                     int(snap_all["t_coincidental_hits"])))
            for stratum in (dr.STRATUM_NEAR, dr.STRATUM_OTHER):
                t_part = [row for row in t_predictions
                          if row["assigned_stratum"] == stratum]
                snap_stratum = self.by_key[
                    (model_id, "TOTAL", "drums4", stratum)]
                self.assertEqual(len(t_part), int(
                    snap_stratum["t_drum_false_positive"]))
            # Matched indices in raw matched_events agree with hit fields.
            matched_t_keys = {
                (row["segment_id"], row["family"], row["ref_index"],
                 row["pred_index"])
                for row in matched
                if row["model_id"] == model_id and row["input"] == "T"}
            event_t_keys = {
                (row["segment_id"], row["family"], row["ref_index"],
                 row["t_pred_index"])
                for row in model_events if int(row["t_hit"]) == 1}
            self.assertEqual(matched_t_keys, event_t_keys)
            for input_id, prefix in (("D", "d"), ("DT", "dt")):
                matched_keys = {
                    (row["segment_id"], row["family"], row["ref_index"],
                     row["pred_index"])
                    for row in matched
                    if row["model_id"] == model_id
                    and row["input"] == input_id}
                event_keys = {
                    (row["segment_id"], row["family"], row["ref_index"],
                     row[prefix + "_pred_index"])
                    for row in model_events
                    if int(row[prefix + "_hit"]) == 1}
                self.assertEqual(matched_keys, event_keys)

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_endpoint_alignment_inputs_models_and_failures(self):
        alignment = load_csv(RAW / "endpoint_alignment.csv")
        self.assertEqual(len(alignment), 504)
        self.assertTrue(all(row["match"] == "1" for row in alignment))
        self.assertEqual(sum(row["source_study"] == "39"
                             for row in alignment), 336)
        self.assertEqual(sum(row["source_study"] == "06"
                             for row in alignment), 168)
        self.assertEqual(sum(row["source_snapshot"] == "groove_transfer.csv"
                             for row in alignment), 336)
        self.assertEqual(sum(row["source_snapshot"] == "groove_eval.csv"
                             for row in alignment), 168)
        self.assertEqual({row["model_id"] for row in alignment},
                         set(dr.METHODS))
        for model_id in dr.METHODS:
            self.assertEqual(sum(row["model_id"] == model_id
                                 for row in alignment), 84)
        self.assertEqual(sum(row["tolerance_ms"] == "25"
                             for row in alignment), 252)
        self.assertEqual(sum(row["tolerance_ms"] == "50"
                             for row in alignment), 252)
        self.assertEqual({row["family"] for row in alignment},
                         set(dr.ALL_FAMILIES))
        models = load_csv(RAW / "models.csv")
        self.assertEqual(len(models), 6)
        self.assertTrue(all(row["unchanged"] == "1" for row in models))
        self.assertEqual({row["model_id"] for row in models}, set(dr.METHODS))
        inputs = load_csv(RAW / "inputs.csv")
        self.assertEqual(len(inputs), 6)
        self.assertTrue(all(row["dt_overlay_exact"] == "1"
                            for row in inputs))
        self.assertTrue(all(row["reference_exact"] == "1"
                            for row in inputs))
        failures = load_csv(RAW / "failures.csv")
        self.assertEqual(len(failures), 89)
        self.assertEqual({row["model_id"] for row in failures},
                         set(dr.METHODS))
        for row in failures:
            rule = row["rule"]
            if "lost" in rule:
                self.assertEqual(row["status"], "lost")
                self.assertEqual(row["d_hit"], "1")
                self.assertEqual(row["dt_hit"], "0")
            elif "original_miss" in rule:
                self.assertEqual(row["status"], "neither")
                self.assertEqual(row["d_hit"], "0")
                self.assertEqual(row["dt_hit"], "0")
            elif "added" in rule:
                self.assertEqual(row["status"], "added")
                self.assertEqual(row["d_hit"], "0")
                self.assertEqual(row["dt_hit"], "1")
            if "near_melody" in rule:
                self.assertEqual(row["count_stratum"], dr.STRATUM_NEAR)
                self.assertEqual(row["stratum"], dr.STRATUM_NEAR)
            elif "other_lost" in rule:
                self.assertEqual(row["count_stratum"], dr.STRATUM_OTHER)
                self.assertEqual(row["stratum"], dr.STRATUM_OTHER)
            else:
                self.assertEqual(row["count_stratum"], "all")
            self.assertEqual(int(row["stratum"] == dr.STRATUM_NEAR),
                             int(row["near_melody_le25"]))
            snap = self.by_key[
                (row["model_id"], row["segment_id"], row["family"],
                 row["count_stratum"])]
            self.assertEqual(row["segment_family_reference"],
                             snap["reference"])
            self.assertEqual(row["segment_family_lost"], snap["lost"])
            self.assertEqual(row["segment_family_added"], snap["added"])
            self.assertEqual(row["segment_family_neither"], snap["neither"])
            self.assertEqual(row["segment_family_retention_rate"],
                             snap["retention_rate"])
        lost_examples = {
            (row["model_id"], row["segment_id"], row["family"],
             row["rule"]): row for row in failures
            if row["rule"] == "worst_lost_family_segment"}
        # The orig worst-lost overall is ch in drummer8; kick 20/20 lost is
        # retained by the per-family rule.
        kick_lost = next(
            row for row in failures
            if row["model_id"] == "orig"
            and row["rule"] == "worst_lost_segment_family"
            and row["segment_id"] == "drummer3/session1/11"
            and row["family"] == "kick")
        self.assertEqual(kick_lost["segment_family_lost"], "20")
        self.assertEqual(kick_lost["ref_time_ms"], "1287.5")
        self.assertEqual(kick_lost["d_pred_time_ms"], "1300")
        self.assertEqual(kick_lost["dt_hit"], "0")
        for model_id in ("joint06", "mixed06"):
            example = lost_examples[
                (model_id, "drummer8/eval_session/7", "ch",
                 "worst_lost_family_segment")]
            self.assertEqual(example["ref_time_ms"], "204.710329")
            self.assertEqual(example["d_pred_time_ms"], "210")
            self.assertEqual(example["nearest_melody_ms"], "97.567472")
        self.assertEqual(
            int(self.by_key[("mixed06", "TOTAL", "drums4", "all")]["added"]),
            0)
        self.assertFalse(any(row["model_id"] == "mixed06"
                             and "added" in row["rule"]
                             for row in failures))


class ArtifactAndProtectionTests(unittest.TestCase):
    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_build_and_two_fresh_recomputes_identical(self):
        self.assertEqual(sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(sha256_file(BUILD / "drum_retention.csv"),
                         EXPECTED_SNAPSHOT_SHA256)
        raw_names = {path.name for path in RAW.glob("*.csv")}
        self.assertEqual(raw_names, EXPECTED_RAW_FILES)
        for name, count in EXPECTED_RAW_COUNTS.items():
            self.assertEqual(len(load_csv(RAW / name)), count)
            self.assertEqual(header(RAW / name), list(EXPECTED_RAW_HEADERS[name]))
        relative_files = {"drum_retention.csv"} | {
            "raw/" + name for name in EXPECTED_RAW_FILES}
        for recompute in ("recompute-1", "recompute-2"):
            root = AUDIT / recompute
            actual = {
                path.relative_to(root).as_posix()
                for path in root.rglob("*") if path.is_file()}
            self.assertEqual(actual, relative_files)
            for relative in relative_files:
                expected = ((SNAPSHOT if relative == "drum_retention.csv"
                             else BUILD / relative).read_bytes())
                self.assertEqual((root / relative).read_bytes(), expected)
        model_rows = {row["model_id"]: row
                      for row in load_csv(RAW / "models.csv")}
        for model_id, row in model_rows.items():
            self.assertEqual(row["unchanged"], "1")
            self.assertEqual(row["sha256_before"], row["expected_sha256"])
            self.assertEqual(row["sha256_after"], row["expected_sha256"])
            self.assertEqual(
                sha256_file(ROOT / row["file"]), row["expected_sha256"])

    def test_refuses_existing_and_protected_outputs(self):
        AUDIT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="_test-guard-", dir=str(AUDIT)) as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            marker = existing / "marker.txt"
            marker.write_text("keep", encoding="utf8")
            with self.assertRaises(ValueError):
                dr.run(tmp / "no-root", tmp / "no-archive", existing)
            self.assertEqual(marker.read_text(encoding="utf8"), "keep")
            fresh = tmp / "fresh"
            snap = tmp / "fresh-snapshot.csv"
            snap.write_text("keep-snapshot", encoding="utf8")
            with self.assertRaises(ValueError):
                dr.run(tmp / "no-root", tmp / "no-archive", fresh, snap)
            self.assertFalse(fresh.exists())
            self.assertEqual(snap.read_text(encoding="utf8"),
                             "keep-snapshot")
            protected_out = DATA / "_unused-protected-out-41"
            self.assertFalse(protected_out.exists())
            with self.assertRaises(ValueError):
                dr.ensure_new_path(protected_out, "output directory",
                                   protected=dr._PROTECTED_OUTPUT_ROOTS)
            self.assertFalse(protected_out.exists())
            protected_old = (ROOT / "local" / "groove-transfer-39"
                             / "_unused-protected-out-41")
            self.assertFalse(protected_old.exists())
            with self.assertRaises(ValueError):
                dr.ensure_new_path(protected_old, "output directory",
                                   protected=dr._PROTECTED_OUTPUT_ROOTS)
            self.assertFalse(protected_old.exists())
            with self.assertRaises(ValueError):
                dr.ensure_new_path(marker, "snapshot")
            new_path = tmp / "not-created-yet"
            resolved = dr.ensure_new_path(new_path, "output directory",
                                          protected=dr._PROTECTED_OUTPUT_ROOTS)
            self.assertEqual(resolved, new_path.resolve())
            self.assertFalse(new_path.exists())
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "research"), str(TEMP_ROOT / "libs"), env.get("PYTHONPATH", "")])
        with tempfile.TemporaryDirectory(prefix="_test-cli-", dir=str(AUDIT)) as tmp:
            existing = Path(tmp) / "existing"
            existing.mkdir()
            marker = existing / "marker.txt"
            marker.write_text("keep", encoding="utf8")
            result = subprocess.run(
                [sys.executable, "-B", str(SCRIPT),
                 "--root", str(Path(tmp) / "no-root"),
                 "--archive", str(Path(tmp) / "no-archive"),
                 "--out", str(existing)],
                cwd=str(ROOT), capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Refusing to overwrite", result.stderr + result.stdout)
            self.assertEqual(marker.read_text(encoding="utf8"), "keep")


if __name__ == "__main__":
    unittest.main()
