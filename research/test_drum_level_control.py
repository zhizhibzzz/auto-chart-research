"""Targeted unit, snapshot, restoration, cymbal-evidence and guard tests for Study 43."""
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
AUDIT = ROOT / "local" / "drum-level-43"
BUILD = AUDIT / "build"
RAW = BUILD / "raw"
DATA = ROOT / "research" / "data"
SNAPSHOT = DATA / "drum_level_control.csv"
SCRIPT = ROOT / "research" / "drum_level_control.py"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import drum_level_control as dlc  # noqa: E402
import drum_retention as dr  # noqa: E402
import voice_audio  # noqa: E402

EXPECTED_SNAPSHOT_SHA256 = (
    "8912696b0123ab4f10d98d4f673e9f59a210ec2adb069e70a7d02c503b5ffc06")
EXPECTED_RAW_COUNTS = {
    "conditions.csv": 4,
    "endpoint_restore.csv": 72,
    "gates.csv": 144,
    "inputs.csv": 6,
    "lost_cells.csv": 840,
    "matched_events.csv": 4105,
    "mixed06_cymbal_events.csv": 226,
    "mixed06_cymbal_predictions.csv": 288,
    "models.csv": 6,
    "pattern_counts.csv": 3360,
    "predictions.csv": 7192,
    "recovery_costs.csv": 210,
    "reference_events.csv": 3264,
}
EXPECTED_RAW_HEADERS = {
    "conditions.csv": dlc.CONDITION_FIELDS,
    "endpoint_restore.csv": dlc.ENDPOINT_FIELDS,
    "gates.csv": dlc.GATE_FIELDS,
    "inputs.csv": dlc.INPUT_FIELDS,
    "lost_cells.csv": dlc.LOST_CELL_FIELDS,
    "matched_events.csv": dlc.MATCHED_FIELDS,
    "mixed06_cymbal_events.csv": dlc.REFERENCE_EVENT_FIELDS,
    "mixed06_cymbal_predictions.csv": dlc.PREDICTION_FIELDS,
    "models.csv": dr.MODEL_FIELDS,
    "pattern_counts.csv": dlc.PATTERN_COUNT_FIELDS,
    "predictions.csv": dlc.PREDICTION_FIELDS,
    "recovery_costs.csv": dlc.RECOVERY_FIELDS,
    "reference_events.csv": dlc.REFERENCE_EVENT_FIELDS,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def header(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


class FeatureAndFloorTests(unittest.TestCase):
    def test_replicated_features_exact_floor_and_cross_change(self):
        rng = np.random.default_rng(20261219)
        stereo = rng.normal(scale=0.2, size=(8192, 2)).astype(np.float64)
        mono = rng.normal(size=(8192, 1)).astype(np.float64)
        for pcm in (stereo, mono):
            resampled = dlc.resample_16k(pcm, dlc.RATE)
            divisor = dlc.normalization_divisor(resampled)
            got = dlc.features_from_resampled(resampled, divisor)
            expected = voice_audio.features(pcm, dlc.RATE)
            self.assertEqual(got.shape, expected.shape)
            self.assertTrue(np.array_equal(got, expected))

        zeros = np.zeros((256, 2), dtype=np.float64)
        self.assertEqual(dlc.audio_level(zeros), 0.0)
        self.assertEqual(dlc.normalization_divisor(zeros), dlc.LEVEL_FLOOR)
        tiny = np.full((256, 2), 1e-9, dtype=np.float64)
        self.assertLess(float(dlc.audio_level(tiny)), dlc.LEVEL_FLOOR)
        self.assertEqual(dlc.normalization_divisor(tiny), dlc.LEVEL_FLOOR)
        tiny_resampled = dlc.resample_16k(tiny, dlc.RATE)
        tiny_divisor = dlc.normalization_divisor(tiny_resampled)
        self.assertEqual(tiny_divisor, dlc.LEVEL_FLOOR)
        tiny_features = dlc.features_from_resampled(tiny_resampled, tiny_divisor)
        self.assertTrue(np.isfinite(tiny_features).all())
        self.assertTrue(np.array_equal(
            tiny_features,
            dlc.features_from_resampled(tiny_resampled, dlc.LEVEL_FLOOR)))
        with self.assertRaises(ValueError):
            dlc.features_from_resampled(tiny_resampled, dlc.LEVEL_FLOOR / 10)
        self.assertEqual(dlc.normalization_divisor(np.ones((64, 2))), 1.0)
        self.assertTrue(np.array_equal(
            dlc.features_from_resampled(
                dlc.resample_16k(zeros, dlc.RATE),
                dlc.normalization_divisor(dlc.resample_16k(zeros, dlc.RATE))),
            np.zeros_like(dlc.features_from_resampled(
                dlc.resample_16k(zeros, dlc.RATE), dlc.LEVEL_FLOOR))))
        for bad in (np.ones((64, 3)), np.ones((0, 2)), np.ones((64,))):
            with self.assertRaises(ValueError):
                dlc.resample_16k(bad, dlc.RATE)

        d_pcm = stereo
        x_pcm = np.ascontiguousarray(stereo * 2.0, dtype=np.float64)
        d16 = dlc.resample_16k(d_pcm, dlc.RATE)
        x16 = dlc.resample_16k(x_pcm, dlc.RATE)
        rD = dlc.normalization_divisor(d16)
        rX = dlc.normalization_divisor(x16)
        self.assertNotEqual(rD, rX)
        self.assertFalse(np.array_equal(
            dlc.features_from_resampled(d16, rD),
            dlc.features_from_resampled(d16, rX)))
        self.assertFalse(np.array_equal(
            dlc.features_from_resampled(x16, rX),
            dlc.features_from_resampled(x16, rD)))


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class RealSegmentFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segments, cls.input_rows_41 = dr.collect_inputs(
            TEMP_ROOT / "groove", TEMP_ROOT / "source.zip")
        cls.input_41 = {row["segment_id"]: row for row in cls.input_rows_41}
        cls.build_inputs = {
            row["segment_id"]: row for row in load_csv(RAW / "inputs.csv")}
        cls.models, cls.model_metas = dr.load_models()

    def test_all_six_segment_features_exact_and_gate_matches_voice_audio(self):
        self.assertEqual(len(self.segments), 6)
        first = True
        for segment in self.segments:
            segment_id = segment["segment_id"]
            features, d16, x16, row = dlc.build_segment_features(
                segment, self.input_41[segment_id])
            self.assertEqual(row["self_D_exact"], 1)
            self.assertEqual(row["self_X_exact"], 1)
            self.assertEqual(row["cross_D_changed"], 1)
            self.assertEqual(row["cross_X_changed"], 1)
            self.assertGreater(row["cross_D_diff_elements"], 0)
            self.assertGreater(row["cross_X_diff_elements"], 0)
            self.assertGreater(row["cross_D_max_abs_diff"], 0.0)
            self.assertGreater(row["cross_X_max_abs_diff"], 0.0)
            self.assertEqual(row["x_equals_41_overlay"], 1)
            self.assertEqual(row["rD"], float(self.build_inputs[segment_id]["rD"]))
            self.assertEqual(row["rX"], float(self.build_inputs[segment_id]["rX"]))
            for field in (
                    "d_pcm_sha256", "x_pcm_sha256",
                    "feature_D_rD_sha256", "feature_D_rX_sha256",
                    "feature_X_rD_sha256", "feature_X_rX_sha256"):
                self.assertEqual(row[field], self.build_inputs[segment_id][field])
            for field in ("cross_D_diff_elements", "cross_X_diff_elements"):
                self.assertEqual(
                    row[field], int(self.build_inputs[segment_id][field]))
            if first:
                model = self.models["orig"]
                diag_d = dlc.predict_with_diagnostics(
                    features["D/rD"], model)
                direct_d = voice_audio.predict(segment["D"], dlc.RATE, model)
                self.assertEqual(diag_d["rows"], direct_d)
                diag_x = dlc.predict_with_diagnostics(
                    features["X/rX"], model)
                direct_x = voice_audio.predict(segment["DT"], dlc.RATE, model)
                self.assertEqual(diag_x["rows"], direct_x)
                self.assertEqual(
                    diag_d["threshold_candidates"]
                    - diag_d["hat_removed"]
                    - diag_d["nonempty_gate_removed"],
                    diag_d["predictions"])
                first = False
            del features, d16, x16

    def test_inputs_and_frozen_models_artifacts(self):
        rows = load_csv(RAW / "inputs.csv")
        self.assertTrue(dlc.validate_inputs(rows))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(int(r["self_D_exact"]) for r in rows), 6)
        self.assertEqual(sum(int(r["self_X_exact"]) for r in rows), 6)
        self.assertEqual(sum(int(r["cross_D_changed"]) for r in rows), 6)
        self.assertEqual(sum(int(r["cross_X_changed"]) for r in rows), 6)
        evidence = dlc.load_study41_evidence()
        inputs41 = {r["segment_id"]: r for r in evidence["inputs.csv"]}
        for row in rows:
            base = inputs41[row["segment_id"]]
            self.assertEqual(row["d_pcm_sha256"], base["d_pcm_sha256"])
            self.assertEqual(row["x_pcm_sha256"], base["dt_pcm_sha256"])
            self.assertEqual(row["x_pcm_sha256"], base["overlay_pcm_sha256"])
            self.assertEqual(int(row["frames"]), int(base["frames"]))
        model_rows = load_csv(RAW / "models.csv")
        self.assertTrue(dlc.validate_models(model_rows))
        self.assertTrue(all(row["unchanged"] == "1" for row in model_rows))


class SnapshotClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_csv(SNAPSHOT)
        cls.by_key = {
            (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
            for r in cls.rows
        }

    def test_snapshot_grid_metrics_blanks_and_additivity(self):
        self.assertEqual(header(SNAPSHOT), list(dlc.SNAPSHOT_FIELDS))
        self.assertEqual(len(self.rows), 840)
        self.assertTrue(dlc.validate_snapshot(self.rows))
        row = self.by_key[("mixed06", "TOTAL", "drums4", "X/rX")]
        self.assertEqual(int(row["reference"]), 544)
        self.assertEqual(int(row["tp"]), 231)
        self.assertEqual(int(row["fp"]), 40)
        self.assertEqual(int(row["fn"]), 313)
        self.assertEqual(int(row["predicted"]), 271)
        self.assertAlmostEqual(float(row["precision"]), 0.852398524, places=9)
        self.assertAlmostEqual(float(row["recall"]), 0.424632353, places=9)
        self.assertAlmostEqual(float(row["f1"]), 0.566871166, places=9)
        self.assertEqual(int(row["lost41"]), 106)
        self.assertEqual(int(row["retention_denominator"]), 337)
        self.assertAlmostEqual(
            float(row["retention_vs_D_rD"]), 0.685459941, places=9)
        # Zero-reference group: all metric and retention denominators blank.
        row = self.by_key[("orig", "drummer1/eval_session/1", "oh", "D/rD")]
        self.assertEqual(int(row["reference"]), 0)
        self.assertEqual((row["precision"], row["recall"], row["f1"]), ("", "", ""))
        self.assertEqual(int(row["retention_empty"]), 1)
        self.assertEqual(row["retention_vs_D_rD"], "")
        # Zero predicted with zero reference: retention blank, F1 blank.
        row = self.by_key[("orig", "drummer1/eval_session/1", "oh", "X/rX")]
        self.assertEqual(int(row["predicted"]), 1)
        self.assertEqual(row["precision"], "0.0")
        self.assertEqual(row["recall"], "")
        self.assertEqual(row["f1"], "0.0")
        self.assertEqual(row["retention_vs_D_rD"], "")
        # Valid zero retention is different from empty denominator.
        row = self.by_key[("mono36", "TOTAL", "oh", "X/rX")]
        self.assertEqual(int(row["tp"]), 0)
        self.assertEqual(int(row["retention_denominator"]), 6)
        self.assertEqual(int(row["retention_empty"]), 0)
        self.assertEqual(row["retention_vs_D_rD"], "0.0")
        # mixed06 open hat has reference 13 but D/rD TP 0, so retention is blank.
        for condition in dlc.CONDITIONS:
            row = self.by_key[("mixed06", "TOTAL", "oh", condition)]
            self.assertEqual(int(row["reference"]), 13)
            self.assertEqual(int(row["tp"]), 0)
            self.assertEqual(int(row["retention_empty"]), 1)
            self.assertEqual(row["retention_vs_D_rD"], "")
        self.assertGreater(
            sum(int(r["retention_empty"]) for r in self.rows), 0)
        self.assertTrue(any(r["precision"] == "" for r in self.rows))
        self.assertTrue(any(r["recall"] == "" for r in self.rows))
        self.assertTrue(any(r["f1"] == "" for r in self.rows))

    def test_snapshot_validator_rejects_tampering(self):
        def clone():
            return [dict(row) for row in self.rows]

        tampered = clone()
        tampered[0]["tp"] = str(int(tampered[0]["tp"]) + 1)
        with self.assertRaises(ValueError):
            dlc.validate_snapshot(tampered)
        tampered = clone()
        row = next(item for item in tampered
                   if int(item["retention_empty"]) == 0)
        row["retention_vs_D_rD"] = "0.123456789"
        with self.assertRaises(ValueError):
            dlc.validate_snapshot(tampered)
        tampered = clone()
        row = next(item for item in tampered
                   if int(item["retention_empty"]) == 1)
        row["retention_vs_D_rD"] = "0.0"
        with self.assertRaises(ValueError):
            dlc.validate_snapshot(tampered)
        tampered = clone()
        row = next(item for item in tampered if item["precision"] == "")
        row["precision"] = "0.0"
        with self.assertRaises(ValueError):
            dlc.validate_snapshot(tampered)
        tampered = clone()
        tampered[1]["model_id"] = tampered[0]["model_id"]
        tampered[1]["segment_id"] = tampered[0]["segment_id"]
        tampered[1]["family"] = tampered[0]["family"]
        tampered[1]["condition"] = tampered[0]["condition"]
        with self.assertRaises(ValueError):
            dlc.validate_snapshot(tampered)
        with self.assertRaises(ValueError):
            dlc.validate_snapshot(clone()[:-1])


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class PatternLostAndRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = load_csv(SNAPSHOT)
        cls.patterns = load_csv(RAW / "pattern_counts.csv")
        cls.cells = load_csv(RAW / "lost_cells.csv")
        cls.recovery = load_csv(RAW / "recovery_costs.csv")
        cls.references = load_csv(RAW / "reference_events.csv")

    def test_pattern_four_cell_and_recovery_closures(self):
        self.assertEqual(len(self.patterns), 3360)
        self.assertEqual(len(self.cells), 840)
        self.assertEqual(len(self.recovery), 210)
        self.assertTrue(dlc.validate_snapshot(self.snapshot))
        self.assertTrue(dlc.validate_pattern_counts(self.patterns, self.snapshot))
        self.assertTrue(dlc.validate_lost_cells(self.cells, self.snapshot))
        self.assertTrue(dlc.validate_recovery_costs(
            self.recovery, self.snapshot, self.cells))
        self.assertTrue(dlc.validate_reference_events(
            self.references, self.snapshot, self.patterns, self.cells))
        patterns = {
            (r["model_id"], r["segment_id"], r["family"], r["pattern16"]): int(
                r["count"]) for r in self.patterns
        }
        for model_id in dlc.METHODS:
            total = sum(
                patterns[(model_id, "TOTAL", "drums4", pattern)]
                for pattern in dlc.PATTERNS)
            self.assertEqual(total, 544)
            reference_count = sum(
                1 for r in self.references if r["model_id"] == model_id)
            self.assertEqual(reference_count, 544)
        cells = {
            (r["model_id"], r["segment_id"], r["family"], r["cell"]): int(
                r["count"]) for r in self.cells
        }
        for model_id in dlc.METHODS:
            lost = sum(
                cells[(model_id, "TOTAL", "drums4", name)]
                for name, _, _ in dlc.LOST_CELLS)
            snap = next(
                r for r in self.snapshot
                if r["model_id"] == model_id and r["segment_id"] == "TOTAL"
                and r["family"] == "drums4" and r["condition"] == "D/rD")
            self.assertEqual(lost, int(snap["lost41"]))
            self.assertEqual(cells[(model_id, "TOTAL", "drums4", "only_X_rD")], 0)
        rec = {
            (r["model_id"], r["segment_id"], r["family"]): r
            for r in self.recovery
        }
        mixed = rec[("mixed06", "TOTAL", "drums4")]
        self.assertEqual(int(mixed["lost41"]), 106)
        self.assertEqual(
            [int(mixed[name]) for name in (
                "both_intermediate", "only_D_rX", "only_X_rD",
                "neither_intermediate")],
            [3, 95, 0, 8])
        self.assertEqual(int(mixed["recovered_by_D_rX"]), 98)
        self.assertEqual(int(mixed["recovered_by_X_rD"]), 3)
        self.assertEqual(int(mixed["recovered_by_either"]), 98)
        self.assertEqual(int(mixed["factorial_interaction_plus1"]), 8)
        self.assertEqual(int(mixed["factorial_interaction_zero"]), 95)
        self.assertEqual(int(mixed["factorial_interaction_minus1"]), 3)
        self.assertEqual(int(mixed["fp_D_rD"]), 45)
        self.assertEqual(int(mixed["fp_D_rX"]), 31)
        self.assertEqual(int(mixed["fp_X_rD"]), 60)
        self.assertEqual(int(mixed["fp_X_rX"]), 40)
        self.assertEqual(int(mixed["delta_fp_D_rX_vs_D_rD"]), -14)
        self.assertEqual(int(mixed["delta_fp_D_rX_vs_X_rX"]), -9)
        self.assertEqual(int(mixed["delta_fp_X_rD_vs_X_rX"]), 20)
        self.assertEqual(int(mixed["delta_fp_X_rD_vs_D_rD"]), 15)

    def test_pattern_lost_recovery_validators_reject_tampering(self):
        patterns = [dict(r) for r in self.patterns]
        patterns[0]["count"] = str(int(patterns[0]["count"]) + 1)
        with self.assertRaises(ValueError):
            dlc.validate_pattern_counts(patterns, self.snapshot)
        with self.assertRaises(ValueError):
            dlc.validate_pattern_counts([dict(r) for r in self.patterns[1:]],
                                        self.snapshot)
        cells = [dict(r) for r in self.cells]
        cells[0]["count"] = str(int(cells[0]["count"]) + 1)
        with self.assertRaises(ValueError):
            dlc.validate_lost_cells(cells, self.snapshot)
        recovery = [dict(r) for r in self.recovery]
        row = next(r for r in recovery if r["model_id"] == "mixed06"
                   and r["segment_id"] == "TOTAL" and r["family"] == "drums4")
        row["recovered_by_D_rX"] = str(int(row["recovered_by_D_rX"]) + 1)
        with self.assertRaises(ValueError):
            dlc.validate_recovery_costs(recovery, self.snapshot, self.cells)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class Study41RestorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = dlc.load_study41_evidence()
        cls.lookups = dlc.build_41_lookups(cls.evidence)
        cls.snapshot = load_csv(SNAPSHOT)
        cls.by_key = {
            (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
            for r in cls.snapshot
        }
        cls.references = load_csv(RAW / "reference_events.csv")
        cls.endpoints = load_csv(RAW / "endpoint_restore.csv")
        cls.predictions = load_csv(RAW / "predictions.csv")
        cls.matched = load_csv(RAW / "matched_events.csv")
        cls.gates = load_csv(RAW / "gates.csv")

    def test_endpoint_predictions_hit_indices_and_lost_sets_restore_41(self):
        self.assertEqual(len(self.endpoints), 72)
        self.assertTrue(dlc.validate_endpoint_restore(self.endpoints))
        self.assertTrue(dlc.validate_gates(self.gates))
        self.assertEqual(len(self.gates), 144)
        self.assertTrue(all(r["closure_ok"] == "1" for r in self.gates))
        self.assertTrue(all(r["hat_gate_available"] == "0" for r in self.gates))
        self.assertTrue(dlc.validate_prediction_rows(
            self.predictions, self.matched, self.snapshot))
        self.assertTrue(dlc.validate_reference_events(
            self.references, self.snapshot, load_csv(RAW / "pattern_counts.csv"),
            load_csv(RAW / "lost_cells.csv")))
        # Every one of the 210 Study 41 all-stratum rows: lost counts restore.
        snap41 = self.lookups["snapshot"]
        self.assertEqual(len(snap41), 210)
        checked = 0
        for (model_id, segment_id, family), base in snap41.items():
            own = self.by_key[(model_id, segment_id, family, "D/rD")]
            self.assertEqual(int(own["lost41"]), int(base["lost"]))
            self.assertEqual(int(own["reference"]), int(base["reference"]))
            own_x = self.by_key[(model_id, segment_id, family, "X/rX")]
            own_d = own_x["retention_vs_D_rD"]
            if base["retention_rate"] == "":
                self.assertEqual(own_d, "")
            else:
                self.assertAlmostEqual(
                    float(own_d), float(base["retention_rate"]), places=9)
            self.assertEqual(
                int(own_x["retention_empty"]), int(base["retention_empty"]))
            checked += 1
        self.assertEqual(checked, 210)
        self.assertEqual(dlc.verify_against_study41(
            self.snapshot, self.references, self.lookups), 210)
        # Exact lost reference-index sets, not just aggregate counts.
        expected_lost = set()
        for row in self.evidence["reference_events.csv"]:
            if row["status"] == "lost":
                expected_lost.add((
                    row["model_id"], row["segment_id"], row["family"],
                    int(row["ref_index"])))
        actual_lost = {
            (r["model_id"], r["segment_id"], r["family"], int(r["ref_index"]))
            for r in self.references if r["lost_41"] == "1"}
        self.assertEqual(actual_lost, expected_lost)
        self.assertEqual(len(actual_lost), 3264 - sum(1 for r in self.evidence["reference_events.csv"] if r["status"] != "lost"))

    def test_raw_endpoint_predictions_and_matched_indices_equal_41(self):
        # Rebuild Study 41 lookups independently from raw rows.
        pred41 = {}
        for row in self.evidence["predictions.csv"]:
            key = (row["model_id"], row["segment_id"], row["input"],
                   row["family"])
            pred41.setdefault(key, []).append(
                (int(row["pred_index"]), int(row["time_ms"]),
                 float(row["score"])))
        for model_id in dlc.METHODS:
            for segment_id in dlc.SEGMENT_IDS:
                for family in dlc.DRUM_FAMILIES:
                    for condition, input41 in (("D/rD", "D"), ("X/rX", "DT")):
                        actual = [
                            (int(r["pred_index"]), int(r["time_ms"]),
                             float(r["score"]))
                            for r in self.predictions
                            if r["model_id"] == model_id
                            and r["segment_id"] == segment_id
                            and r["condition"] == condition
                            and r["family"] == family
                        ]
                        expected = sorted(
                            pred41.get((model_id, segment_id, input41, family), []),
                            key=lambda item: item[0])
                        expected = [(idx, t, s) for idx, t, s in expected]
                        self.assertEqual(actual, expected)
        matched41 = {}
        for row in self.evidence["matched_events.csv"]:
            if row["input"] not in ("D", "DT"):
                continue
            key = (row["model_id"], row["segment_id"], row["input"])
            matched41.setdefault(key, set()).add((
                row["family"], int(row["pred_index"]), int(row["pred_time_ms"]),
                int(row["ref_index"]), float(row["ref_time_ms"]),
                float(row["abs_diff_ms"])))
        for model_id in dlc.METHODS:
            for segment_id in dlc.SEGMENT_IDS:
                for condition, input41 in (("D/rD", "D"), ("X/rX", "DT")):
                    actual = {
                        (r["family"], int(r["pred_index"]),
                         int(r["pred_time_ms"]), int(r["ref_index"]),
                         float(r["ref_time_ms"]), float(r["abs_diff_ms"]))
                        for r in self.matched
                        if r["model_id"] == model_id
                        and r["segment_id"] == segment_id
                        and r["condition"] == condition}
                    self.assertEqual(actual, matched41.get(
                        (model_id, segment_id, input41), set()))


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class Mixed06CymbalEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = load_csv(SNAPSHOT)
        cls.by_key = {
            (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
            for r in cls.snapshot}
        cls.references = load_csv(RAW / "reference_events.csv")
        cls.cymbal_events = load_csv(RAW / "mixed06_cymbal_events.csv")
        cls.cymbal_predictions = load_csv(RAW / "mixed06_cymbal_predictions.csv")
        cls.recovery = load_csv(RAW / "recovery_costs.csv")

    def test_mixed06_open_and_closed_hat_counterexamples_and_costs(self):
        oh_refs = [
            r for r in self.references
            if r["model_id"] == "mixed06" and r["family"] == "oh"]
        self.assertEqual(len(oh_refs), 13)
        self.assertTrue(all(r["pattern16"] == "0000" for r in oh_refs))
        self.assertTrue(all(r["status_41"] == "neither" for r in oh_refs))
        for condition, expected_pred, expected_fp in (
                ("D/rD", 12, 12), ("D/rX", 5, 5),
                ("X/rD", 2, 2), ("X/rX", 0, 0)):
            row = self.by_key[("mixed06", "TOTAL", "oh", condition)]
            self.assertEqual(int(row["reference"]), 13)
            self.assertEqual(int(row["tp"]), 0)
            self.assertEqual(int(row["predicted"]), expected_pred)
            self.assertEqual(int(row["fp"]), expected_fp)
            self.assertEqual(int(row["fn"]), 13)
            self.assertEqual(int(row["retention_empty"]), 1)
            self.assertEqual(row["retention_vs_D_rD"], "")
            count = sum(
                1 for r in self.cymbal_predictions
                if r["family"] == "oh" and r["condition"] == condition)
            self.assertEqual(count, expected_pred)
        for family in ("ch", "oh"):
            subset = [
                r for r in self.cymbal_events if r["family"] == family]
            self.assertTrue(all(
                r["model_id"] == "mixed06" and r["family"] == family
                for r in subset))
        # Closed-hat loss cells and raw evidence examples.
        ch_lost = [
            r for r in self.cymbal_events
            if r["family"] == "ch" and r["lost_41"] == "1"]
        self.assertEqual(len(ch_lost), 54)
        counts = {name: 0 for name, _, _ in dlc.LOST_CELLS}
        for row in ch_lost:
            counts[row["lost_cell"]] = counts.get(row["lost_cell"], 0) + 1
        self.assertEqual(counts, {
            "both_intermediate": 2, "only_D_rX": 48,
            "only_X_rD": 0, "neither_intermediate": 4})
        first = {}
        for row in ch_lost:
            first.setdefault(row["lost_cell"], row)
        self.assertNotIn("only_X_rD", first)
        both = first["both_intermediate"]
        self.assertEqual((
            both["segment_id"], both["ref_index"], both["pattern16"],
            both["ref_time_ms"], both["nearest_melody_ms"]),
            ("drummer5/eval_session/7", "5", "1110", "858.696425",
             "1.553568"))
        self.assertEqual((
            both["score_D_rD"], both["score_D_rX"], both["score_X_rD"]),
            ("0.279069", "0.265273", "0.174634"))
        only_d = first["only_D_rX"]
        self.assertEqual((
            only_d["segment_id"], only_d["ref_index"], only_d["pattern16"],
            only_d["ref_time_ms"]),
            ("drummer1/eval_session/1", "52", "1100", "11730.083021"))
        self.assertEqual((
            only_d["score_D_rD"], only_d["score_D_rX"]),
            ("0.176632", "0.171591"))
        neither = first["neither_intermediate"]
        self.assertEqual((
            neither["segment_id"], neither["ref_index"], neither["pattern16"],
            neither["ref_time_ms"]),
            ("drummer1/eval_session/1", "32", "1000", "7339.680519"))
        self.assertEqual(neither["score_D_rD"], "0.171478")
        for condition, expected_tp, expected_fp in (
                ("D/rD", 80, 2), ("D/rX", 76, 1),
                ("X/rD", 28, 34), ("X/rX", 26, 22)):
            row = self.by_key[("mixed06", "TOTAL", "ch", condition)]
            self.assertEqual((int(row["tp"]), int(row["fp"])),
                             (expected_tp, expected_fp))
        rec = next(
            r for r in self.recovery
            if r["model_id"] == "mixed06" and r["segment_id"] == "TOTAL"
            and r["family"] == "ch")
        self.assertEqual(int(rec["lost41"]), 54)
        self.assertEqual(int(rec["recovered_by_D_rX"]), 50)
        self.assertEqual(int(rec["recovered_by_X_rD"]), 2)
        self.assertEqual(int(rec["neither_intermediate"]), 4)
        self.assertEqual(int(rec["delta_fp_D_rX_vs_X_rX"]), -21)
        self.assertEqual(int(rec["delta_fp_X_rD_vs_X_rX"]), 12)
        # Evidence rows for the first examples exist in the slim raw file.
        self.assertTrue(any(
            r["family"] == "ch" and r["condition"] == "D/rD"
            and r["segment_id"] == "drummer5/eval_session/7"
            and r["time_ms"] == "860" and r["score"] == "0.279069"
            for r in self.cymbal_predictions))


class ArtifactAndProtectionTests(unittest.TestCase):
    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_build_and_two_fresh_recomputes_identical(self):
        self.assertEqual(sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(sha256_file(BUILD / "drum_level_control.csv"),
                         EXPECTED_SNAPSHOT_SHA256)
        raw_names = {path.name for path in RAW.glob("*.csv")}
        self.assertEqual(raw_names, set(EXPECTED_RAW_COUNTS))
        for name, count in EXPECTED_RAW_COUNTS.items():
            self.assertEqual(len(load_csv(RAW / name)), count)
            self.assertEqual(header(RAW / name), list(EXPECTED_RAW_HEADERS[name]))
        relative_files = {"drum_level_control.csv"} | {
            "raw/" + name for name in EXPECTED_RAW_COUNTS}
        for recompute in ("recompute-1", "recompute-2"):
            root = AUDIT / recompute
            actual = {
                path.relative_to(root).as_posix()
                for path in root.rglob("*") if path.is_file()}
            self.assertEqual(actual, relative_files)
            for relative in relative_files:
                expected = (
                    SNAPSHOT if relative == "drum_level_control.csv"
                    else BUILD / relative).read_bytes()
                self.assertEqual((root / relative).read_bytes(), expected)

    def test_refuses_existing_protected_and_cli_overwrite(self):
        AUDIT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(
                prefix="_test-guard-", dir=str(AUDIT)) as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            marker = existing / "marker.txt"
            marker.write_text("keep", encoding="utf8")
            with self.assertRaises(ValueError):
                dlc.run(tmp / "no-root", tmp / "no-archive", existing)
            self.assertEqual(marker.read_text(encoding="utf8"), "keep")
            fresh = tmp / "fresh"
            snap = tmp / "fresh-snapshot.csv"
            snap.write_text("keep-snapshot", encoding="utf8")
            with self.assertRaises(ValueError):
                dlc.run(tmp / "no-root", tmp / "no-archive", fresh, snap)
            self.assertFalse(fresh.exists())
            self.assertEqual(snap.read_text(encoding="utf8"), "keep-snapshot")
            protected_out = DATA / "_unused-protected-out-43"
            self.assertFalse(protected_out.exists())
            with self.assertRaises(ValueError):
                dlc.ensure_new_path(
                    protected_out, "output directory",
                    protected=dlc._PROTECTED_OUTPUT_ROOTS)
            self.assertFalse(protected_out.exists())
            protected_old = (ROOT / "local" / "drum-retention-41"
                             / "_unused-protected-out-43")
            self.assertFalse(protected_old.exists())
            with self.assertRaises(ValueError):
                dlc.ensure_new_path(
                    protected_old, "output directory",
                    protected=dlc._PROTECTED_OUTPUT_ROOTS)
            self.assertFalse(protected_old.exists())
            new_path = tmp / "not-created-yet"
            resolved = dlc.ensure_new_path(
                new_path, "output directory",
                protected=dlc._PROTECTED_OUTPUT_ROOTS)
            self.assertEqual(resolved, new_path.resolve())
            self.assertFalse(new_path.exists())
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "research"), str(TEMP_ROOT / "libs"), env.get("PYTHONPATH", "")])
        with tempfile.TemporaryDirectory(
                prefix="_test-cli-", dir=str(AUDIT)) as tmp:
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
            self.assertIn("Refusing to overwrite",
                          result.stderr + result.stdout)
            self.assertEqual(marker.read_text(encoding="utf8"), "keep")


if __name__ == "__main__":
    unittest.main()
