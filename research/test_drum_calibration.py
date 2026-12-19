"""Targeted tests for Study 49: drummer-held-out threshold calibration."""
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "drum-calibration-49"
BUILD = AUDIT / "build"
REC1 = AUDIT / "recompute-1"
REC2 = AUDIT / "recompute-2"
RAW = BUILD / "raw"
DATA = ROOT / "research" / "data"
SNAPSHOT = DATA / "drum_calibration.csv"
STUDY45_RAW = ROOT / "local" / "drum-consistency-45" / "build" / "raw"
SCRIPT = ROOT / "research" / "drum_calibration.py"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import drum_calibration as dcal  # noqa: E402
import drum_consistency as dc  # noqa: E402
import drum_retention as dr  # noqa: E402
import groove_data  # noqa: E402
import listening  # noqa: E402
import voice_audio  # noqa: E402

EXPECTED_SNAPSHOT_SHA256 = (
    "67b741a218c9fc4e1c536e0483c73f70d2791f33d49fe69cff4d29e8d07f21c9")
EXPECTED_MANIFEST_SHA256 = (
    "2ffeaf5d708da426b5d29ccaf06df87b41ee6c639a8f98d910cd715c38e4664e")
EXPECTED_MODEL_SHA256 = {
    "mixed06": "c0779dead4089bf143b9e98c6ac59242246d409872909d075f7311c7cae3b85c",
    "aligned": "25433ac1165a6b4d86bb157626e1c8f6811a93d037b64d644d691e353a4d3cdd",
    "mismatch": "2c832259c2f4b9210abc7f42c791e988be9bb064d8ba8e6853fff0b2e21f2271",
}
EXPECTED_SELECTED = {
    ("mixed06", "kick"): 0.16, ("mixed06", "snare"): 0.13,
    ("mixed06", "oh"): 0.10, ("mixed06", "ch"): 0.08,
    ("aligned", "kick"): 0.13, ("aligned", "snare"): 0.12,
    ("aligned", "oh"): 0.10, ("aligned", "ch"): 0.07,
    ("mismatch", "kick"): 0.10, ("mismatch", "snare"): 0.10,
    ("mismatch", "oh"): 0.09, ("mismatch", "ch"): 0.06,
}
EXPECTED_RAW_COUNTS = {
    "calibration_contrast.csv": 12,
    "calibration_fold_grid.csv": 3600,
    "calibration_grid.csv": 1200,
    "calibration_scores.csv": 18,
    "calibration_selected.csv": 12,
    "failures.csv": 9,
    "first_time_7ka.csv": 84,
    "fold_data.csv": 3,
    "fold_models.csv": 9,
    "gates.csv": 108,
    "inputs.csv": 6,
    "matched_events.csv": 3809,
    "mix_index_changes.csv": 3264,
    "model_arrays.csv": 27,
    "models.csv": 3,
    "predictions.csv": 8673,
    "reference_events.csv": 3264,
    "training_pairs.csv": 16,
}
EXPECTED_HEADERS = {
    "calibration_contrast.csv": dcal.CALIBRATION_CONTRAST_FIELDS,
    "calibration_fold_grid.csv": dcal.CALIBRATION_FOLD_GRID_FIELDS,
    "calibration_grid.csv": dcal.CALIBRATION_GRID_FIELDS,
    "calibration_scores.csv": dcal.CALIBRATION_SCORE_FIELDS,
    "calibration_selected.csv": dcal.CALIBRATION_SELECTED_FIELDS,
    "failures.csv": dcal.FAILURE_FIELDS,
    "first_time_7ka.csv": dcal.FIRST_TIME_FIELDS,
    "fold_data.csv": dcal.FOLD_DATA_FIELDS,
    "fold_models.csv": dcal.FOLD_MODEL_FIELDS,
    "gates.csv": dcal.GATE_FIELDS,
    "inputs.csv": dc.INPUT_FIELDS,
    "matched_events.csv": dcal.MATCHED_FIELDS,
    "mix_index_changes.csv": dcal.MIX_INDEX_FIELDS,
    "model_arrays.csv": dcal.MODEL_ARRAY_FIELDS,
    "models.csv": dcal.MODEL_FIELDS,
    "predictions.csv": dcal.PREDICTION_FIELDS,
    "reference_events.csv": dcal.REFERENCE_EVENT_FIELDS,
    "training_pairs.csv": dcal.TRAINING_PAIR_FIELDS,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def header(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


class SyntheticCalibrationTests(unittest.TestCase):
    def test_exact_integer_tie_policy_and_no_reference_keeps_old(self):
        records = []
        for index, threshold in zip(dcal.GRID_INDICES, dcal.GRID_THRESHOLDS):
            if index == 25:
                predicted, tp = 2, 2      # 4 / 6 = 2 / 3
            elif index == 75:
                predicted, tp = 5, 3      # 6 / 9 = 2 / 3
            elif index == 40:
                predicted, tp = 6, 2      # 4 / 10 = 0.4
            else:
                predicted, tp = 8, 1
            records.append({
                "threshold_index": index, "threshold": threshold,
                "reference": 4, "predicted": predicted, "tp": tp,
            })
        chosen = dcal.select_threshold(records, 0.19)
        self.assertEqual(chosen["selection_status"], "selected_exact_micro_f1")
        self.assertEqual(chosen["threshold_index"], 75)
        self.assertEqual(chosen["threshold"], 0.75)
        self.assertEqual(chosen["tie_count"], 2)
        self.assertEqual(chosen["tied_thresholds"], "0.25;0.75")
        self.assertEqual((chosen["best_exact_num"], chosen["best_exact_den"]), (6, 9))
        self.assertEqual((chosen["f1_exact_num"], chosen["f1_exact_den"]), (6, 9))
        self.assertEqual((chosen["tp"], chosen["fp"], chosen["fn"]), (3, 2, 1))
        # The exact tie is between 2/3 and 2/3; 0.4 is strictly lower.
        self.assertNotEqual(chosen["threshold"], 0.25)
        empty = []
        for index, threshold in zip(dcal.GRID_INDICES, dcal.GRID_THRESHOLDS):
            empty.append({
                "threshold_index": index, "threshold": threshold,
                "reference": 0, "predicted": index, "tp": 0,
            })
        kept = dcal.select_threshold(empty, 0.18000000000000002)
        self.assertEqual(kept["selection_status"], "kept_old_no_reference")
        self.assertEqual(kept["threshold"], 0.18000000000000002)
        self.assertEqual(kept["threshold_index"], 18)
        self.assertEqual(kept["tie_count"], 0)
        kept_off_grid = dcal.select_threshold(empty, 0.185)
        self.assertEqual(kept_off_grid["threshold"], 0.185)
        self.assertIsNone(kept_off_grid["threshold_index"])
        self.assertEqual(kept_off_grid["selection_status"], "kept_old_no_reference")

    def test_grid_constants_metrics_and_gated_peaks(self):
        self.assertEqual(dcal.GRID_INDICES, tuple(range(1, 101)))
        self.assertAlmostEqual(dcal.GRID_THRESHOLDS[0], 0.01, places=12)
        self.assertAlmostEqual(dcal.GRID_THRESHOLDS[-1], 1.0, places=12)
        self.assertTrue(all(
            abs((b - a) - 0.01) < 1e-9
            for a, b in zip(dcal.GRID_THRESHOLDS, dcal.GRID_THRESHOLDS[1:])))
        self.assertTrue(all(
            1 <= index <= len(dcal.GRID_INDICES)
            for index in range(1, 101)))
        base = dcal.metrics_from_counts(0, 0, 3)
        self.assertEqual((base["precision"], base["recall"], base["f1"]), ("", 0.0, 0.0))
        self.assertEqual((base["f1_exact_num"], base["f1_exact_den"]), (0, 3))
        empty = dcal.metrics_from_counts(0, 0, 0)
        self.assertEqual((empty["precision"], empty["recall"], empty["f1"]), ("", "", ""))
        self.assertEqual((empty["reference_empty"], empty["denominator_empty"]), (1, 1))
        pred_only = dcal.metrics_from_counts(0, 2, 0)
        self.assertEqual((pred_only["precision"], pred_only["recall"], pred_only["f1"]), (0.0, "", 0.0))
        x = np.ones((20, dcal.dc.FEATURE_DIM), dtype=np.float64)
        x[10] = 0.0  # empty feature row must be gated out
        scores = np.zeros(20, dtype=np.float64)
        scores[2] = 0.5
        scores[10] = 10.0
        counts = dcal.family_grid_counts(x, scores, [20.0])
        self.assertEqual(counts[0]["threshold_index"], 1)
        # At low threshold, peak at frame 10 is gated away, leaving frame 2.
        self.assertEqual((counts[0]["predicted"], counts[0]["tp"]), (1, 1))
        # At 0.60 the surviving peak at 0.5 is also below threshold.
        row60 = counts[59]
        self.assertEqual((row60["threshold"], row60["predicted"], row60["tp"]), (0.6, 0, 0))
        self.assertEqual(row60["reference"], 1)

    def test_fold_fit_excludes_heldout_in_fit_and_penalty(self):
        rng = np.random.default_rng(20261219)
        dim, classes = dcal.dc.FEATURE_DIM, len(dcal.voice_audio.NAMES)

        def pair(rows, offset):
            x = rng.normal(scale=0.3, size=(rows, dim)) + offset
            y = np.zeros((rows, classes))
            base = np.arange(rows) + int(round(offset * 10))
            y[:, 0] = (base % 2).astype(float)
            y[:, 3] = ((base + 1) % 3 == 0).astype(float)
            y[:, 4] = ((base + 2) % 4 == 0).astype(float)
            y[:, 5] = ((base + 3) % 5 == 0).astype(float)
            y[:, 6] = ((base + 4) % 3 == 1).astype(float)
            return x, y

        segment_rows = 101
        synth = [pair(6, 0.1)]
        dpairs = [pair(segment_rows, 0.2 + 0.01 * i) for i in range(6)]
        xpairs = [pair(segment_rows, 0.6 + 0.01 * i) for i in range(6)]
        specs = [
            (0, {"id": "drummer4/session1/3"}),
            (1, {"id": "drummer4/session1/4"}),
            (2, {"id": "drummer6/session1/1"}),
            (3, {"id": "drummer6/session1/3"}),
            (4, {"id": "drummer10/session1/6"}),
            (5, {"id": "drummer10/session1/7"}),
        ]
        selection = dcal.fold_selection(specs, dpairs, xpairs, "drummer6")
        self.assertEqual(selection["held_indices"], [2, 3])
        self.assertEqual(selection["remaining_indices"], [0, 1, 4, 5])
        self.assertEqual([row["id"] for _, row in selection["held_specs"]],
                         ["drummer6/session1/1", "drummer6/session1/3"])
        self.assertTrue(all(not row["id"].startswith("drummer6/")
                            for _, row in selection["remaining_specs"]))
        thresholds = np.array([0.23, 0.15, 0.24, 0.19, 0.18, 0.22, 0.17])
        fit = dcal.fit_fold_models(
            synth, selection["remaining_dpairs"], selection["remaining_xpairs"],
            selection["remaining_specs"], thresholds)
        blocks_x = ([p[0] for p in synth]
                    + [p[0] for p in selection["remaining_dpairs"]]
                    + [p[0] for p in selection["remaining_xpairs"]])
        blocks_y = ([p[1] for p in synth]
                    + [p[1] for p in selection["remaining_dpairs"]]
                    + [p[1] for p in selection["remaining_xpairs"]])
        X = np.vstack(blocks_x)
        Y = np.vstack(blocks_y)
        center = X.mean(axis=0)
        bias = Y.mean(axis=0)
        Xc = X - center
        A = Xc.T @ Xc + 10 * np.eye(dim)
        rhs = Xc.T @ (Y - bias)
        W0 = np.linalg.solve(A, rhs)
        self.assertTrue(np.array_equal(fit["center"], center))
        self.assertTrue(np.array_equal(fit["bias"], bias))
        self.assertTrue(np.allclose(fit["weights"]["mixed06"], W0, atol=1e-12))
        self.assertEqual(fit["rows"]["total"], len(X))
        self.assertEqual(fit["rows"]["total"], 6 + 4 * segment_rows + 4 * segment_rows)
        for mode in ("aligned", "mismatch"):
            delta = fit["deltas"][mode]
            self.assertEqual(len(delta), 4 * segment_rows)
            for items in (fit["meta_aligned"], fit["meta_mismatch"]):
                self.assertEqual(len(items), 4)
                self.assertTrue(all(
                    str(item["segment_id"]).split("/")[0] != "drummer6"
                    for item in items))
            P = delta.T @ delta
            self.assertTrue(np.allclose(fit["grams"][mode], P, atol=1e-12))
            W = fit["weights"][mode]
            self.assertTrue(np.array_equal(W[:, :3], W0[:, :3]))
            expected_drums = np.linalg.solve(A + P, rhs[:, 3:])
            self.assertTrue(np.allclose(W[:, 3:], expected_drums, atol=1e-10))
            self.assertFalse(np.array_equal(W[:, 3:], W0[:, 3:]))
        # Mutating the held-out drummer's pairs cannot affect the fold fit.
        for pair_ in selection["held_dpairs"] + selection["held_xpairs"]:
            pair_[0][:] = 1e6
            pair_[1][:] = 0
        fit_again = dcal.fit_fold_models(
            synth, selection["remaining_dpairs"], selection["remaining_xpairs"],
            selection["remaining_specs"], thresholds)
        for mid in dcal.MODEL_IDS:
            self.assertTrue(np.array_equal(
                fit["weights"][mid], fit_again["weights"][mid]))
        self.assertTrue(np.array_equal(fit["center"], fit_again["center"]))
        self.assertTrue(np.array_equal(fit["bias"], fit_again["bias"]))
        # Including the held-out pairs in the design changes center/bias.
        full_X = np.vstack([p[0] for p in synth] + [p[0] for p in dpairs]
                           + [p[0] for p in xpairs])
        self.assertFalse(np.allclose(full_X.mean(axis=0), fit["center"]))
        self.assertFalse(np.allclose(
            np.vstack([p[1] for p in synth] + [p[1] for p in dpairs]
                      + [p[1] for p in xpairs]).mean(axis=0), fit["bias"]))


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class ArtifactValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = dcal.load_study45_assets(ROOT)
        cls.old_thresholds = np.array(
            cls.assets["models"]["mixed06"]["thresholds"], copy=True)
        cls.snapshot = load_csv(SNAPSHOT)
        cls.raw = {name: load_csv(RAW / name) for name in EXPECTED_RAW_COUNTS}
        cls.manifest = __import__("json").loads(
            (RAW / "freeze_manifest.json").read_text(encoding="utf-8"))
        cls.calibrated = {
            mid: dcal.dc.load_model_file(BUILD / "models" / f"{mid}.npz", mid)["model"]
            for mid in dcal.MODEL_IDS
        }
        cls.cal_thresholds = {
            mid: cls.calibrated[mid]["thresholds"] for mid in dcal.MODEL_IDS
        }

    def test_artifacts_schema_and_validation(self):
        for name, count in EXPECTED_RAW_COUNTS.items():
            path = RAW / name
            self.assertTrue(path.is_file(), name)
            self.assertEqual(header(path), list(EXPECTED_HEADERS[name]), name)
            self.assertEqual(len(self.raw[name]), count, name)
        self.assertEqual(len(self.manifest["selected"]), 12)
        self.assertEqual(len(self.manifest["fold_models"]), 9)
        self.assertEqual(len(self.manifest["folds"]), 3)
        self.assertTrue(dcal.validate_fold_artifacts(
            self.raw["fold_data.csv"], self.raw["fold_models.csv"],
            self.raw["training_pairs.csv"]))
        self.assertTrue(dcal.validate_calibration_artifacts(
            self.raw["calibration_scores.csv"],
            self.raw["calibration_fold_grid.csv"],
            self.raw["calibration_grid.csv"],
            self.raw["calibration_selected.csv"],
            self.raw["calibration_contrast.csv"]))
        self.assertTrue(dcal.validate_snapshot_49(
            self.snapshot, self.old_thresholds, self.cal_thresholds,
            baseline_snapshot_rows=self.assets["snapshot"]))
        self.assertEqual(header(SNAPSHOT), list(dcal.SNAPSHOT_FIELDS))
        self.assertEqual(len(self.snapshot), 210)

    def test_restore45_item_by_item_and_manifest_freeze(self):
        self.assertEqual(sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(sha256_file(RAW / "freeze_manifest.json"), EXPECTED_MANIFEST_SHA256)
        self.assertEqual(sha256_file(RAW / "training_pairs.csv"),
                         dcal.STUDY45_RAW_SHA256["training_pairs.csv"])
        baseline06 = dcal.dc.load_study06_baseline(ROOT)
        self.assertTrue(dcal.validate_first_time_49(
            self.raw["first_time_7ka.csv"], baseline06,
            self.assets["raw"]["first_time_7ka.csv"]))
        rows_by_name = {
            "prediction_rows": self.raw["predictions.csv"],
            "matched_rows": self.raw["matched_events.csv"],
            "gate_rows": self.raw["gates.csv"],
            "reference_rows": self.raw["reference_events.csv"],
            "mix_rows": self.raw["mix_index_changes.csv"],
        }
        self.assertTrue(dcal.validate_restore_rows(rows_by_name, self.assets["raw"]))
        self.assertEqual(self.raw["inputs.csv"], self.assets["raw"]["inputs.csv"])
        manifest = self.manifest
        self.assertTrue(manifest["frozen_before_test"])
        self.assertFalse(manifest["test_inputs_used_for_calibration"])
        self.assertEqual(manifest["fold_drummers"], list(dcal.FOLD_DRUMMERS))
        self.assertEqual(manifest["threshold_grid"]["count"], 100)
        self.assertEqual(manifest["threshold_grid"]["tie_policy"], dcal.TIE_POLICY)
        test_ids = list(groove_data.TEST)
        payload = (RAW / "freeze_manifest.json").read_text(encoding="utf-8")
        self.assertTrue(all(sid not in payload for sid in test_ids))
        self.assertNotIn("local\\drum-calibration", payload)
        for relative, entry in manifest["calibration_artifacts"].items():
            path = RAW / relative
            self.assertEqual(entry["bytes"], path.stat().st_size)
            self.assertEqual(entry["sha256"], sha256_file(path))
        for mid, meta in manifest["final_models"].items():
            path = BUILD / meta["file"]
            self.assertEqual(meta["sha256"], sha256_file(path))
            self.assertEqual(meta["bytes"], path.stat().st_size)
            self.assertEqual(meta["weights_equal_study45"], 1)
            self.assertEqual(meta["thresholds_melody_equal_original"], 1)
            self.assertEqual([float(x) for x in meta["thresholds"]],
                             [float(x) for x in self.calibrated[mid]["thresholds"]])

    def test_calibration_selection_ties_and_fold_isolation(self):
        selected = {(r["model_id"], r["family"]): r
                    for r in self.raw["calibration_selected.csv"]}
        self.assertEqual(len(selected), 12)
        for key, threshold in EXPECTED_SELECTED.items():
            row = selected[key]
            self.assertAlmostEqual(float(row["calibrated_threshold"]), threshold, places=12)
            self.assertEqual(int(row["reference"]), {
                "kick": 370, "snare": 526, "oh": 49, "ch": 240}[key[1]])
            self.assertEqual(int(row["fold_count"]), 3)
            self.assertEqual(int(row["segment_count"]), 6)
            self.assertEqual(row["selection_status"], "selected_exact_micro_f1")
            self.assertEqual(row["tie_policy"], dcal.TIE_POLICY)
        tie = selected[("aligned", "oh")]
        self.assertEqual(int(tie["tie_count"]), 2)
        self.assertEqual(tie["tied_thresholds"], "0.09;0.10")
        self.assertAlmostEqual(float(tie["calibrated_threshold"]), 0.10, places=12)
        self.assertEqual((int(tie["f1_exact_num"]), int(tie["f1_exact_den"])), (20, 165))
        folds = {int(r["fold_index"]): r for r in self.raw["fold_data.csv"]}
        expected = {
            0: ("drummer4", 35320, 12276, 9660, 9660),
            1: ("drummer6", 36316, 11280, 10158, 10158),
            2: ("drummer10", 39556, 8040, 11778, 11778),
        }
        for fi, (drummer, train_rows, held_rows, delta_rows, remaining_d) in expected.items():
            row = folds[fi]
            self.assertEqual(row["held_out_drummer"], drummer)
            self.assertEqual(int(row["train_rows"]), train_rows)
            self.assertEqual(int(row["heldout_rows_total"]), held_rows)
            self.assertEqual(int(row["remaining_delta_rows_aligned"]), delta_rows)
            self.assertEqual(int(row["remaining_delta_rows_mismatch"]), delta_rows)
            self.assertEqual(int(row["remaining_d_rows"]), remaining_d)
            self.assertEqual(int(row["synthetic_rows"]), 16000)
            self.assertTrue(all(not item.startswith(drummer + "/")
                                for item in row["train_record_ids"].split(";")))
            self.assertTrue(all(item.startswith(drummer + "/")
                                for item in row["held_out_record_ids"].split(";")))
            self.assertLess(float(row["penalty_gram_deduction_max_abs_diff_aligned"]), 1e-6)
            self.assertLess(float(row["penalty_gram_deduction_max_abs_diff_mismatch"]), 1e-6)
        for row in self.raw["fold_models.csv"]:
            self.assertLess(float(row["normal_equation_max_abs_residual"]), 1e-6)
            self.assertEqual(int(row["zero_penalty_equals_fold_mixed06"]), 1)
            self.assertEqual(int(row["melody_columns_equal_fold_mixed06"]), 1)
            self.assertEqual(int(row["center_differs_from_study45"]), 1)
            self.assertEqual(int(row["bias_differs_from_study45"]), 1)
        # Real pooled tie decision and grid selected flag agree.
        grid = [r for r in self.raw["calibration_grid.csv"]
                if r["model_id"] == "aligned" and r["family"] == "oh"]
        self.assertEqual(len(grid), 100)
        self.assertEqual([int(r["selected"]) for r in grid].count(1), 1)
        chosen = next(r for r in grid if int(r["selected"]) == 1)
        self.assertEqual(chosen["threshold"], "0.1")
        self.assertEqual([r["threshold"] for r in grid if int(r["best_exact_f1"]) == 1],
                         ["0.09", "0.1"])

    def test_main_contrasts_common_denominator_and_7ka(self):
        by = {(r["threshold_variant"], r["model_id"], r["segment_id"], r["family"]): r
              for r in self.snapshot}
        expected_cal_f1 = {
            "mixed06": 0.456338028, "aligned": 0.493405741,
            "mismatch": 0.470934511,
        }
        expected_orig_f1 = {
            "mixed06": 0.566871166, "aligned": 0.543766578,
            "mismatch": 0.331288344,
        }
        for mid in dcal.MODEL_IDS:
            cal = by[(dcal.VARIANT_CALIBRATED, mid, "TOTAL", "drums4")]
            orig = by[(dcal.VARIANT_ORIGINAL, mid, "TOTAL", "drums4")]
            self.assertAlmostEqual(float(cal["dt_f1"]), expected_cal_f1[mid], places=9)
            self.assertAlmostEqual(float(orig["dt_f1"]), expected_orig_f1[mid], places=9)
            self.assertEqual(int(cal["common_denominator"]), 337)
            self.assertEqual(int(orig["common_denominator"]), 337)
            self.assertEqual(int(cal["baseline06_dt_tp"]), 231)
            self.assertEqual(int(cal["all_lost_vs_baseline06"]), 0)
        cal_aligned = float(by[(dcal.VARIANT_CALIBRATED, "aligned", "TOTAL", "drums4")]["dt_f1"])
        cal_mixed = float(by[(dcal.VARIANT_CALIBRATED, "mixed06", "TOTAL", "drums4")]["dt_f1"])
        orig_aligned = float(by[(dcal.VARIANT_ORIGINAL, "aligned", "TOTAL", "drums4")]["dt_f1"])
        orig_mixed = float(by[(dcal.VARIANT_ORIGINAL, "mixed06", "TOTAL", "drums4")]["dt_f1"])
        self.assertAlmostEqual(cal_aligned - cal_mixed, 0.037067713, places=9)
        self.assertAlmostEqual(orig_aligned - orig_mixed, -0.023104588, places=9)
        self.assertAlmostEqual(
            (cal_aligned - cal_mixed) - (orig_aligned - orig_mixed),
            0.060172301, places=9)
        for mid, common_hit, rescued, rescued_all in (
                ("mixed06", 288, 57, 93), ("aligned", 289, 58, 87),
                ("mismatch", 287, 56, 89)):
            row = by[(dcal.VARIANT_CALIBRATED, mid, "TOTAL", "drums4")]
            self.assertEqual(int(row["common_dt_hit"]), common_hit)
            self.assertEqual(int(row["common_lost"]), 0)
            self.assertEqual(int(row["common_rescued"]), rescued)
            self.assertEqual(int(row["all_rescued_vs_baseline06"]), rescued_all)
            self.assertEqual(int(row["all_lost_vs_baseline06"]), 0)
            self.assertAlmostEqual(
                int(row["common_dt_hit"]) / 337, common_hit / 337, places=9)
            self.assertEqual(row["common_retention_rate"], str(round(common_hit / 337, 9)))
        self.assertEqual(int(by[(dcal.VARIANT_CALIBRATED, "mixed06", "TOTAL", "drums4")][
            "t_drum_false_positive"]), 1029)
        self.assertEqual(int(by[(dcal.VARIANT_CALIBRATED, "aligned", "TOTAL", "drums4")][
            "t_drum_false_positive"]), 781)
        self.assertEqual(int(by[(dcal.VARIANT_CALIBRATED, "mismatch", "TOTAL", "drums4")][
            "t_drum_false_positive"]), 975)
        self.assertEqual(int(by[(dcal.VARIANT_ORIGINAL, "mixed06", "TOTAL", "drums4")][
            "t_drum_false_positive"]), 90)
        # Open hat retention blank when denominator zero; family/segment empty denominators.
        oh = by[(dcal.VARIANT_CALIBRATED, "mixed06", "TOTAL", "oh")]
        self.assertEqual((int(oh["d_tp"]), int(oh["dt_tp"])), (0, 3))
        self.assertEqual((oh["retention_rate"], int(oh["retention_empty"])), ("", 1))
        self.assertEqual((oh["common_denominator"] == "0", oh["common_retention_rate"]), (True, ""))
        ft = self.raw["first_time_7ka.csv"]
        self.assertEqual(len(ft), 84)
        orig_ft = [r for r in ft if r["threshold_variant"] == dcal.VARIANT_ORIGINAL
                   and r["model_id"] == "mixed06"]
        self.assertEqual(len(orig_ft), 14)
        self.assertTrue(all(int(r["baseline06_match"]) == 1 for r in orig_ft))
        cal_mixed_ft = {(r["family"], r["tolerance_ms"]): r for r in ft
                        if r["threshold_variant"] == dcal.VARIANT_CALIBRATED
                        and r["model_id"] == "mixed06"}
        self.assertEqual(cal_mixed_ft[("kick", "25")]["f1"], "0.853333")
        self.assertEqual(cal_mixed_ft[("snare", "25")]["f1"], "0.342105")
        self.assertEqual(cal_mixed_ft[("oh", "25")]["f1"], "0.623529")
        self.assertEqual(cal_mixed_ft[("ch", "25")]["f1"], "0.677311")
        self.assertEqual(cal_mixed_ft[("bass", "25")]["hits"], "65")
        self.assertEqual(cal_mixed_ft[("bass", "25")]["baseline06_match"], "1")
        for fam in ("bass", "piano", "lead"):
            for tol in ("25", "50"):
                vals = {(r["reference"], r["predicted"], r["hits"],
                         r["false_positive"], r["f1"])
                        for r in ft if r["family"] == fam and r["tolerance_ms"] == tol}
                self.assertEqual(len(vals), 1)

    def test_models_fixed_arrays_melody_and_failures(self):
        arrays = self.raw["model_arrays.csv"]
        self.assertEqual(len(arrays), 27)
        for row in arrays:
            if row["array"] in ("names", "center", "bias", "weights",
                                "weights_melody", "thresholds_melody"):
                for label in ("study45_build", "study45_recompute1", "study45_recompute2"):
                    self.assertEqual(int(row[f"equal_to_{label}"]), 1,
                                     (row["model_id"], row["array"], label))
            if row["array"] in ("thresholds_drums",):
                self.assertEqual(int(row["equal_to_study45_build"]), 0)
        for mid in dcal.MODEL_IDS:
            path = BUILD / "models" / f"{mid}.npz"
            self.assertEqual(sha256_file(path), EXPECTED_MODEL_SHA256[mid])
            src = self.assets["models"][mid]
            cal = self.calibrated[mid]
            for key in ("names", "center", "bias", "weights"):
                self.assertTrue(np.array_equal(cal[key], src[key]))
            self.assertTrue(np.array_equal(cal["thresholds"][:3], src["thresholds"][:3]))
            for j, fam in zip(dcal.DRUM_INDICES, dcal.DRUM_FAMILIES):
                self.assertAlmostEqual(
                    float(cal["thresholds"][j]),
                    EXPECTED_SELECTED[(mid, fam)], places=12)
        self.assertTrue(dcal.validate_failures_49(
            self.raw["failures.csv"], self.snapshot, self.raw["reference_events.csv"]))
        families = {r["family"] for r in self.raw["failures.csv"]}
        self.assertEqual(families, {"ch", "oh"})
        for row in self.raw["failures.csv"]:
            self.assertEqual(row["threshold_variant"], dcal.VARIANT_CALIBRATED)
            self.assertTrue(row["note"].startswith("calibrated"))

    def test_guards_and_recompute_identical(self):
        self.assertTrue(REC1.is_dir() and REC2.is_dir())
        same, lines = dcal.compare_outputs([BUILD, REC1, REC2])
        self.assertTrue(same, "\n".join(lines))
        self.assertEqual(lines[-1], "RESULT=IDENTICAL")
        self.assertEqual(sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        for directory in (BUILD, REC1, REC2):
            self.assertEqual((directory / "drum_calibration.csv").read_bytes(),
                             SNAPSHOT.read_bytes())
            self.assertEqual(sha256_file(directory / "raw" / "freeze_manifest.json"),
                             EXPECTED_MANIFEST_SHA256)
        for mid in dcal.MODEL_IDS:
            blobs = [(d / "models" / f"{mid}.npz").read_bytes()
                     for d in (BUILD, REC1, REC2)]
            self.assertEqual(blobs[0], blobs[1])
            self.assertEqual(blobs[0], blobs[2])
            self.assertEqual(sha256_file(BUILD / "models" / f"{mid}.npz"),
                             EXPECTED_MODEL_SHA256[mid])
        with self.assertRaises(ValueError):
            dcal.dc.ensure_new_path(BUILD, "out", dcal._PROTECTED_OUTPUT_ROOTS)
        with self.assertRaises(ValueError):
            dcal.dc.ensure_new_path(SNAPSHOT, "snapshot", ())
        for old in (
                DATA / "x-new",
                ROOT / "local/drum-consistency-45/x-new",
                ROOT / "local/drum-retention-41/x-new",
                ROOT / "local/focus-timing-47/x-new",
                ROOT / "local/drum-ranking-48/x-new",
                ROOT / "local/blind-protocol-v1/x-new",
                ROOT / "local/voices-joint-mixed.npz"):
            with self.assertRaises(ValueError):
                dcal.dc.ensure_new_path(old, "out", dcal._PROTECTED_OUTPUT_ROOTS)
        with self.assertRaises(ValueError):
            dcal.run(ROOT / "nonexistent-root", ROOT / "nonexistent.zip", BUILD)
        tmp_out = Path(tempfile.gettempdir()) / "dc49-guard-out-should-not-exist"
        if tmp_out.exists():
            raise AssertionError("temp guard path unexpectedly exists")
        with self.assertRaises(ValueError):
            dcal.run(ROOT / "nonexistent-root", ROOT / "nonexistent.zip",
                     tmp_out, SNAPSHOT)
        self.assertFalse(tmp_out.exists())
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(TEMP_ROOT / "libs"), str(ROOT / "research"), env.get("PYTHONPATH", "")])
        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPT),
             "--root", str(TEMP_ROOT / "groove"),
             "--archive", str(TEMP_ROOT / "source.zip"),
             "--out", str(BUILD)],
            cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Refusing to overwrite", proc.stderr)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class LogAndReadmeTests(unittest.TestCase):
    def test_build_log_freeze_before_test_and_readme_append(self):
        log = AUDIT / "logs" / "build.log"
        self.assertTrue(log.is_file())
        text = log.read_text(encoding="utf-8", errors="replace")
        freeze_pos = text.find("freeze_status=FROZEN_BEFORE_TEST")
        test_pos = text.find("test_evaluation_start=1")
        self.assertGreaterEqual(freeze_pos, 0)
        self.assertGreater(test_pos, freeze_pos)
        append_log = AUDIT / "logs" / "readme-append.log"
        self.assertTrue(append_log.is_file())
        atext = append_log.read_text(encoding="utf-8", errors="replace")
        self.assertIn("prefix_preserved 1", atext)
        before_bytes = int(next(
            line.split()[1] for line in atext.splitlines()
            if line.startswith("readme_before_bytes ")))
        after_bytes = int(next(
            line.split()[1] for line in atext.splitlines()
            if line.startswith("readme_after_bytes ")))
        before_sha = next(
            line.split()[1] for line in atext.splitlines()
            if line.startswith("readme_before_sha256 "))
        readme = (ROOT / "README.md").read_bytes()
        self.assertEqual(before_bytes, 9126)
        self.assertEqual(before_sha, (
            "5c1f0987338f13cab772eb97a5436fc272d6dd68b949cac241ffd939e4b663cc"))
        # Later studies may append links. Protect the complete historical prefix.
        after_sha = next(
            line.split()[1] for line in atext.splitlines()
            if line.startswith("readme_after_sha256 "))
        self.assertGreater(after_bytes, before_bytes)
        self.assertGreaterEqual(len(readme), after_bytes)
        self.assertEqual(hashlib.sha256(readme[:after_bytes]).hexdigest(), after_sha)
        self.assertEqual(hashlib.sha256(readme[:before_bytes]).hexdigest(), before_sha)
        self.assertTrue(readme[before_bytes:after_bytes].decode("utf-8").strip().endswith(
            "[49 训练鼓手留出阈值校准：配对惩罚与共同分母复测]"
            "(research/49-drum-calibration.md)"))


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class FrozenInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segments, _ = dr.collect_inputs(
            TEMP_ROOT / "groove", TEMP_ROOT / "source.zip")
        cls.segment = cls.segments[0]
        cls.sid = cls.segment["segment_id"]
        cls.models = {
            mid: dcal.dc.load_model_file(
                BUILD / "models" / f"{mid}.npz", mid)["model"]
            for mid in dcal.MODEL_IDS
        }
        cls.predictions = load_csv(RAW / "predictions.csv")

    def test_direct_predict_matches_calibrated_artifact(self):
        seg = self.segment
        for mid, model in self.models.items():
            for input_id in dcal.INPUT_KEYS:
                direct = sorted(
                    item for item in voice_audio.predict(
                        seg[input_id], listening.RATE, model)
                    if item[1] in dcal.DRUM_FAMILIES)
                artifact = sorted(
                    (int(r["time_ms"]), r["family"], round(float(r["score"]), 6))
                    for r in self.predictions
                    if r["threshold_variant"] == dcal.VARIANT_CALIBRATED
                    and r["model_id"] == mid and r["segment_id"] == self.sid
                    and r["input"] == input_id)
                self.assertEqual(artifact, direct, (mid, input_id))


if __name__ == "__main__":
    unittest.main()
