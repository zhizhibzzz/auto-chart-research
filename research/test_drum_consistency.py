"""Targeted tests for Study 45: consistency penalty, baselines and guards."""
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
AUDIT = ROOT / "local" / "drum-consistency-45"
BUILD = AUDIT / "build"
REC1 = AUDIT / "recompute-1"
REC2 = AUDIT / "recompute-2"
RAW = BUILD / "raw"
DATA = ROOT / "research" / "data"
SNAPSHOT = DATA / "drum_consistency.csv"
SCRIPT = ROOT / "research" / "drum_consistency.py"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import drum_consistency as dc  # noqa: E402
import drum_retention as dr  # noqa: E402
import groove_data  # noqa: E402
import listening  # noqa: E402
import voice_audio  # noqa: E402

EXPECTED_SNAPSHOT_SHA256 = (
    "48603cdf37ff2d1b6288ece4e87a008624aea6e647dc77d23b37c364455c136f")
EXPECTED_RAW_COUNTS = {
    "baseline41_snapshot.csv": 35,
    "endpoint_restore41.csv": 18,
    "failures.csv": 7,
    "first_time_7ka.csv": 42,
    "gates.csv": 54,
    "inputs.csv": 6,
    "matched_events.csv": 1412,
    "mix_index_changes.csv": 1632,
    "model_arrays.csv": 21,
    "models.csv": 3,
    "paired_delta.csv": 6,
    "predictions.csv": 1616,
    "reference_events.csv": 1632,
    "score_difference.csv": 105,
    "training.csv": 3,
    "training_pairs.csv": 16,
}
EXPECTED_HEADERS = {
    "baseline41_snapshot.csv": dc.BASELINE41_SNAPSHOT_FIELDS,
    "endpoint_restore41.csv": dc.ENDPOINT41_FIELDS,
    "failures.csv": dc.FAILURE_FIELDS,
    "first_time_7ka.csv": dc.FIRST_TIME_FIELDS,
    "gates.csv": dc.GATE_FIELDS,
    "inputs.csv": dc.INPUT_FIELDS,
    "matched_events.csv": dc.MATCHED_FIELDS,
    "mix_index_changes.csv": dc.MIX_INDEX_FIELDS,
    "model_arrays.csv": dc.MODEL_ARRAY_FIELDS,
    "models.csv": dc.MODEL_FILE_FIELDS,
    "paired_delta.csv": dc.PAIRED_DELTA_FIELDS,
    "predictions.csv": dc.PREDICTION_FIELDS,
    "reference_events.csv": dc.REFERENCE_EVENT_FIELDS,
    "score_difference.csv": dc.SCORE_DIFF_FIELDS,
    "training.csv": dc.TRAINING_FIELDS,
    "training_pairs.csv": dc.TRAINING_PAIR_FIELDS,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def header(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


def norm_blank(value):
    text = str(value).strip()
    return "" if text == "" else text


def norm_num(value, digits=6):
    text = norm_blank(value)
    return "" if text == "" else round(float(text), digits)


class SyntheticPenaltyAndIsolationTests(unittest.TestCase):
    def test_training_specs_isolate_test_rows_and_keep_record_order(self):
        records = (
            [{"id": x, "split": "train"} for x in groove_data.TRAIN]
            + [{"id": x, "split": "test"} for x in groove_data.TEST]
        )
        specs = dc.training_specs(records)
        self.assertEqual([i for i, _ in specs], [0, 1, 2, 3, 4, 5])
        self.assertEqual([row["id"] for _, row in specs],
                         list(groove_data.TRAIN))
        self.assertFalse({row["id"] for _, row in specs}
                         & set(groove_data.TEST))
        reordered = (
            [{"id": x, "split": "test"} for x in groove_data.TEST]
            + [{"id": x, "split": "train"} for x in groove_data.TRAIN]
        )
        specs2 = dc.training_specs(reordered)
        self.assertEqual([i for i, _ in specs2], [6, 7, 8, 9, 10, 11])
        self.assertEqual([row["id"] for _, row in specs2],
                         list(groove_data.TRAIN))
        with self.assertRaises(ValueError):
            dc.training_specs(records[:-1])
        with self.assertRaises(ValueError):
            dc.training_specs([dict(records[0], id=records[1]["id"])]
                              + records[1:])

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_real_training_artifacts_and_pair_rules(self):
        pairs = load_csv(RAW / "training_pairs.csv")
        self.assertEqual(len(pairs), 16)
        synth = [r for r in pairs if r["pair_type"] == "synthetic"]
        self.assertEqual([int(r["seed"]) for r in synth], [11, 12, 13, 14])
        self.assertTrue(all(int(r["rows"]) == 4000 for r in synth))
        self.assertFalse(any(r["segment_id"] in groove_data.TEST for r in pairs))
        d_rows = [r for r in pairs if r["pair_type"] == "train_D"]
        x_rows = [r for r in pairs if r["pair_type"] == "train_X"]
        self.assertEqual([r["segment_id"] for r in d_rows],
                         list(groove_data.TRAIN))
        self.assertEqual([r["segment_id"] for r in x_rows],
                         list(groove_data.TRAIN))
        self.assertEqual([int(r["records_index"]) for r in x_rows],
                         [0, 1, 2, 3, 4, 5])
        self.assertEqual([int(r["seed"]) for r in x_rows],
                         [101, 102, 103, 104, 105, 106])
        training = load_csv(RAW / "training.csv")
        paired = load_csv(RAW / "paired_delta.csv")
        self.assertTrue(dc.validate_training(training, paired, 47596))
        self.assertEqual(sum(int(r["rows"]) for r in pairs), 47596)
        self.assertEqual(sum(int(r["common_frames"]) for r in paired), 15798)
        self.assertTrue(all(int(r["tail_diff"]) == 0 for r in paired))
        self.assertTrue(all(int(r["drum_labels_equal_common"]) == 1
                            for r in paired))
        self.assertTrue(all(int(r["mismatch_within_segment"]) == 1
                            for r in paired))
        self.assertTrue(all(r["segment_id"] in groove_data.TRAIN
                            for r in paired))
        base = next(r for r in training if r["model_id"] == "mixed06")
        self.assertEqual(int(base["matches_local_mixed06_arrays"]), 1)
        for row in training:
            self.assertEqual(int(row["zero_penalty_equals_mixed06"]), 1)
            self.assertEqual(int(row["weights_melody_equal_mixed06"]), 1)
            self.assertEqual(int(row["thresholds_equal_original"]), 1)
            self.assertLess(float(row["normal_equation_max_abs_residual"]), 1e-6)

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_zero_penalty_augmented_lstsq_and_melody_columns_directly(self):
        rng = np.random.default_rng(20261219)
        n, d, k = 80, 12, 4
        X = rng.normal(size=(n, d))
        Y = rng.normal(size=(n, k))
        Xc = X - X.mean(axis=0)
        Yc = Y - Y.mean(axis=0)
        A = Xc.T @ Xc + 10 * np.eye(d)
        rhs = Xc.T @ Yc
        baseline = np.linalg.solve(A, rhs)
        delta = rng.normal(scale=0.1, size=(25, d))
        gram = delta.T @ delta
        zero = dc.solve_model_weights(A, rhs, baseline, gram, 0.0)
        self.assertTrue(np.array_equal(zero, baseline))
        W = dc.solve_model_weights(A, rhs, baseline, gram, 1.0)
        self.assertTrue(np.array_equal(W[:, :3], baseline[:, :3]))
        aug = np.vstack((Xc, delta))
        aug_target = np.vstack((Yc, np.zeros((len(delta), k))))
        W_aug = np.linalg.solve(aug.T @ aug + 10 * np.eye(d),
                               aug.T @ aug_target)
        W_pen = np.linalg.solve(A + gram, rhs)
        self.assertTrue(np.allclose(W_pen, W_aug, atol=1e-10))
        W_study = baseline.copy()
        W_study[:, 3:] = np.linalg.solve(A + gram, rhs[:, 3:])
        self.assertTrue(np.allclose(W_study[:, 3:], W_pen[:, 3:],
                                    atol=1e-10))
        direct_sse = float(np.sum((Xc @ W_study - Yc) ** 2))
        penalty = float(np.sum((delta @ W_study[:, 3:]) ** 2))
        aug_sse = float(np.sum((Xc @ W_study - Yc) ** 2))
        aug_pen = float(np.sum((delta @ W_study[:, 3:]) ** 2))
        self.assertAlmostEqual(direct_sse + penalty, aug_sse + aug_pen, places=9)
        local = dc.load_model_file(
            ROOT / "local" / "voices-joint-mixed.npz")["model"]
        for mid in dc.MODEL_IDS:
            frozen = dc.load_model_file(
                BUILD / "models" / f"{mid}.npz")["model"]
            self.assertTrue(np.array_equal(frozen["center"], local["center"]))
            self.assertTrue(np.array_equal(frozen["bias"], local["bias"]))
            self.assertTrue(np.array_equal(frozen["thresholds"],
                                           local["thresholds"]))
            self.assertTrue(np.array_equal(frozen["weights"][:, :3],
                                           local["weights"][:, :3]))
            if mid == "mixed06":
                for key in ("names", "center", "bias", "weights", "thresholds"):
                    self.assertTrue(np.array_equal(frozen[key], local[key]))
            else:
                self.assertFalse(np.array_equal(frozen["weights"],
                                                local["weights"]))

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_mismatch_roll_is_confined_to_each_segment(self):
        specs = [(0, {"id": "segA"}), (1, {"id": "segB"})]
        columns = np.arange(dc.FEATURE_DIM, dtype=np.float64)[None, :]
        d_a = np.arange(20, dtype=np.float64)[:, None] * 10.0 + columns
        x_a = np.full((20, dc.FEATURE_DIM), 100.0)
        d_b = (np.arange(15, dtype=np.float64)[:, None] * 10.0
               + 1000.0 + columns)
        x_b = np.full((15, dc.FEATURE_DIM), 200.0)
        aligned, _ = dc.build_delta(
            [(d_a, None), (d_b, None)],
            [(x_a, None), (x_b, None)], specs, "aligned")
        mismatch, meta_m = dc.build_delta(
            [(d_a, None), (d_b, None)],
            [(x_a, None), (x_b, None)], specs, "mismatch", 5)
        self.assertEqual(aligned.shape, (35, dc.FEATURE_DIM))
        self.assertEqual(mismatch.shape, (35, dc.FEATURE_DIM))
        self.assertTrue(np.array_equal(mismatch[0], x_a[0] - d_a[-5]))
        self.assertTrue(np.array_equal(mismatch[5], x_a[5] - d_a[0]))
        self.assertTrue(np.array_equal(mismatch[19], x_a[19] - d_a[14]))
        self.assertTrue(np.array_equal(mismatch[20], x_b[0] - d_b[-5]))
        self.assertTrue(np.array_equal(mismatch[24], x_b[4] - d_b[14]))
        self.assertTrue(np.array_equal(mismatch[25], x_b[5] - d_b[0]))
        self.assertFalse(np.array_equal(aligned, mismatch))
        self.assertTrue(all(m["within_segment"] == 1 for m in meta_m))
        for i in range(20):
            self.assertTrue(np.array_equal(
                mismatch[i], x_a[i] - d_a[(i - 5) % 20]))
        for i in range(15):
            self.assertTrue(np.array_equal(
                mismatch[20 + i], x_b[i] - d_b[(i - 5) % 15]))
        # One-frame tail difference: penalty uses only the common prefix.
        d_c = columns + np.arange(100, dtype=np.float64)[:, None]
        x_c = columns + 500.0 + np.arange(99, dtype=np.float64)[:, None]
        delta_c, meta_c = dc.build_delta(
            [(d_c, None)], [(x_c, None)],
            [(0, {"id": "segC"})], "mismatch", 5)
        self.assertEqual(delta_c.shape, (99, dc.FEATURE_DIM))
        self.assertEqual(meta_c[0]["rows"], 99)
        self.assertTrue(np.array_equal(delta_c[0], x_c[0] - d_c[94]))
        self.assertTrue(np.array_equal(delta_c[5], x_c[5] - d_c[0]))
        aligned_c, _ = dc.build_delta(
            [(d_c, None)], [(x_c, None)],
            [(0, {"id": "segC"})], "aligned")
        self.assertTrue(np.array_equal(aligned_c, x_c[:99] - d_c[:99]))
        paired = load_csv(RAW / "paired_delta.csv")
        for row in paired:
            self.assertEqual(int(row["aligned_delta_rows"]),
                             int(row["common_frames"]))
            self.assertEqual(int(row["mismatch_delta_rows"]),
                             int(row["common_frames"]))
            self.assertEqual(int(row["mismatch_within_segment"]), 1)
            self.assertEqual(int(row["roll_frames"]), 100)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class SnapshotAndBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = load_csv(SNAPSHOT)
        cls.by_key = {(r["model_id"], r["segment_id"], r["family"]): r
                      for r in cls.snapshot}
        cls.raw_reference = load_csv(RAW / "reference_events.csv")
        cls.raw_mix = load_csv(RAW / "mix_index_changes.csv")

    def test_snapshot_grid_main_results_and_common_denominator_closure(self):
        self.assertEqual(header(SNAPSHOT), list(dc.SNAPSHOT_FIELDS))
        self.assertEqual(len(self.snapshot), 105)
        self.assertTrue(dc.validate_snapshot(self.snapshot))
        for mid, dt_tp, d_tp, common_hit, clost, all_lost, own, common in (
                ("mixed06", 231, 337, 231, 0, 0, 0.685459941, 0.685459941),
                ("aligned", 205, 297, 205, 26, 26, 0.686868687, 0.608308605),
                ("mismatch", 108, 223, 108, 123, 123, 0.479820628, 0.320474777)):
            row = self.by_key[(mid, "TOTAL", "drums4")]
            self.assertEqual(int(row["d_tp"]), d_tp)
            self.assertEqual(int(row["dt_tp"]), dt_tp)
            self.assertEqual(int(row["common_denominator"]), 337)
            self.assertEqual(int(row["common_dt_hit"]), common_hit)
            self.assertEqual(int(row["common_baseline_dt_hit"]), 231)
            self.assertEqual(int(row["common_rescued"]), 0)
            self.assertEqual(int(row["common_lost"]), clost)
            self.assertEqual(int(row["all_rescued_vs_baseline06"]), 0)
            self.assertEqual(int(row["all_lost_vs_baseline06"]), all_lost)
            self.assertAlmostEqual(float(row["retention_rate"]), own, places=9)
            self.assertAlmostEqual(float(row["common_retention_rate"]),
                                   common, places=9)
        self.assertLess(
            float(self.by_key[("aligned", "TOTAL", "drums4")][
                "common_retention_rate"]),
            float(self.by_key[("aligned", "TOTAL", "drums4")][
                "retention_rate"]))
        grouped = defaultdict(lambda: defaultdict(int))
        for row in self.raw_mix:
            key = (row["model_id"], row["segment_id"], row["family"])
            for f in ("common_dt_hit", "common_rescued", "common_lost",
                      "all_rescued_vs_baseline06", "all_lost_vs_baseline06"):
                grouped[key][f] += int(row[f])
        for mid in dc.MODEL_IDS:
            rows = [r for r in self.raw_reference if r["model_id"] == mid]
            self.assertEqual(len(rows), 544)
            self.assertEqual(sum(int(r["in_common_denominator"])
                                 for r in rows), 337)
            self.assertEqual(
                sum(int(r["common_lost"]) for r in rows),
                int(self.by_key[(mid, "TOTAL", "drums4")]["common_lost"]))
        bad = [dict(r) for r in self.snapshot]
        for row in bad:
            if (row["model_id"], row["segment_id"], row["family"]) == (
                    "aligned", "TOTAL", "drums4"):
                row["common_lost"] = str(int(row["common_lost"]) + 1)
        with self.assertRaises(ValueError):
            dc.validate_snapshot(bad)
        bad2 = [dict(r) for r in self.snapshot[:-1]]
        with self.assertRaises(ValueError):
            dc.validate_snapshot(bad2)

    def test_per_family_and_segment_values(self):
        for mid, f1, kfp, sfp in (
                ("mixed06", 0.566871166, 15, 3),
                ("aligned", 0.543766578, 3, 2),
                ("mismatch", 0.331288344, 0, 0)):
            row = self.by_key[(mid, "TOTAL", "drums4")]
            self.assertAlmostEqual(float(row["dt_f1"]), f1, places=9)
            self.assertEqual(int(self.by_key[(mid, "TOTAL", "kick")][
                "dt_fp"]), kfp)
            self.assertEqual(int(self.by_key[(mid, "TOTAL", "snare")][
                "dt_fp"]), sfp)
        self.assertEqual(int(self.by_key[("mixed06", "TOTAL", "oh")][
            "dt_tp"]), 0)
        self.assertEqual(int(self.by_key[("aligned", "TOTAL", "ch")][
            "dt_tp"]), 13)
        seg = self.by_key[("aligned", "drummer3/session1/11", "drums4")]
        self.assertEqual(int(seg["dt_tp"]), 29)
        self.assertEqual(int(seg["common_lost"]), 3)
        self.assertEqual(int(self.by_key[
            ("mismatch", "drummer9/session1/7", "drums4")]["common_lost"]), 29)

    def test_baseline41_point_by_point_and_first_time06(self):
        endpoint = load_csv(RAW / "endpoint_restore41.csv")
        snap41 = load_csv(RAW / "baseline41_snapshot.csv")
        self.assertEqual(len(endpoint), 18)
        self.assertEqual(len(snap41), 35)
        self.assertTrue(dc.validate_endpoint41(endpoint, snap41))
        base_pred = load_csv(
            ROOT / "local/drum-retention-41/build/raw/predictions.csv")
        base_match = load_csv(
            ROOT / "local/drum-retention-41/build/raw/matched_events.csv")
        base_ref = load_csv(
            ROOT / "local/drum-retention-41/build/raw/reference_events.csv")
        our_pred = load_csv(RAW / "predictions.csv")
        our_match = load_csv(RAW / "matched_events.csv")
        our_ref = load_csv(RAW / "reference_events.csv")

        def pred_map(rows):
            out = defaultdict(list)
            for r in rows:
                if r["model_id"] == "mixed06":
                    out[(r["segment_id"], r["input"], r["family"])].append(
                        (int(r["pred_index"]), int(r["time_ms"]),
                         float(r["score"])))
            return {k: sorted(v) for k, v in out.items()}

        self.assertEqual(pred_map(our_pred), pred_map(base_pred))

        def match_set(rows):
            out = defaultdict(set)
            for r in rows:
                if r["model_id"] == "mixed06":
                    out[(r["segment_id"], r["input"], r["family"])].add((
                        int(r["pred_index"]), int(r["pred_time_ms"]),
                        int(r["ref_index"]), norm_num(r["ref_time_ms"]),
                        norm_num(r["abs_diff_ms"])))
            return out

        self.assertEqual(match_set(our_match), match_set(base_match))

        def ref_map(rows):
            return {(r["segment_id"], r["family"], int(r["ref_index"])): r
                    for r in rows if r["model_id"] == "mixed06"}

        ours_ref, base_ref_map = ref_map(our_ref), ref_map(base_ref)
        self.assertEqual(set(ours_ref), set(base_ref_map))
        fields = ("status", "d_hit", "dt_hit", "t_hit", "dt_t_hit_overlap",
                  "d_pred_index", "d_pred_time_ms", "dt_pred_index",
                  "dt_pred_time_ms", "t_pred_index", "t_pred_time_ms")
        for key, row in ours_ref.items():
            other = base_ref_map[key]
            for f in fields:
                self.assertEqual(norm_blank(row[f]), norm_blank(other[f]))
        ft = load_csv(RAW / "first_time_7ka.csv")
        self.assertEqual(len(ft), 42)
        self.assertTrue(dc.validate_first_time(ft))
        mixed = [r for r in ft if r["model_id"] == "mixed06"]
        self.assertEqual(len(mixed), 14)
        self.assertTrue(all(int(r["baseline06_match"]) == 1 for r in mixed))
        melody = [r for r in ft if r["family"] in dc.TONAL_FAMILIES]
        for fam in dc.TONAL_FAMILIES:
            for tol in ("25", "50"):
                vals = {(r["predicted"], r["hits"], r["f1"]) for r in melody
                        if r["family"] == fam and r["tolerance_ms"] == tol}
                self.assertEqual(len(vals), 1)

    def test_score_difference_shrinkage_failures_and_inputs(self):
        score = load_csv(RAW / "score_difference.csv")
        self.assertTrue(dc.validate_score_difference(score))
        by = {(r["model_id"], r["segment_id"], r["family"]): r for r in score}
        for mid, mse_all, mse_ref in (
                ("mixed06", 0.00292052, 0.01574557),
                ("aligned", 0.00173785, 0.00762880),
                ("mismatch", 0.00129133, 0.00508656)):
            row = by[(mid, "TOTAL", "drums4")]
            self.assertAlmostEqual(float(row["mse_all_frames"]), mse_all,
                                   places=8)
            self.assertAlmostEqual(float(row["mse_ref_nearest"]), mse_ref,
                                   places=8)
        self.assertLess(
            float(by[("aligned", "TOTAL", "drums4")]["mse_all_frames"]),
            float(by[("mixed06", "TOTAL", "drums4")]["mse_all_frames"]))
        self.assertLess(
            float(by[("aligned", "TOTAL", "drums4")]["score_std_dt"]),
            float(by[("mixed06", "TOTAL", "drums4")]["score_std_dt"]))
        self.assertEqual(dc.nearest_frame_index(0, 10), 0)
        self.assertEqual(dc.nearest_frame_index(5, 10), 1)
        self.assertEqual(dc.nearest_frame_index(25.0, 10), 3)
        self.assertEqual(dc.nearest_frame_index(1e9, 10), 9)
        failures = load_csv(RAW / "failures.csv")
        self.assertTrue(dc.validate_failures(
            failures, self.snapshot, self.raw_reference))
        rules = {(r["rule"], r["model_id"]) for r in failures}
        self.assertIn(("common_lost_worst_segment_family", "aligned"), rules)
        self.assertIn(("common_lost_worst_segment_family", "mismatch"), rules)
        self.assertIn(
            ("mismatch_lost_vs_aligned_worst_segment_family", "mismatch"),
            rules)
        inputs = load_csv(RAW / "inputs.csv")
        self.assertTrue(dc.validate_inputs(inputs))
        self.assertEqual(sum(int(r["matches_41_input"]) for r in inputs), 6)
        self.assertEqual(sum(int(r["reference_drums"]) for r in inputs), 544)
        self.assertTrue(all(int(r["feature_tail_diff"]) == 0 for r in inputs))

    def test_gates_models_and_artifacts_schema(self):
        for name, count in EXPECTED_RAW_COUNTS.items():
            path = RAW / name
            self.assertTrue(path.is_file(), name)
            self.assertEqual(header(path), list(EXPECTED_HEADERS[name]), name)
            self.assertEqual(len(load_csv(path)), count, name)
        gates = load_csv(RAW / "gates.csv")
        self.assertTrue(dc.validate_gates(gates))
        model_rows = load_csv(RAW / "models.csv")
        self.assertEqual(len(model_rows), 3)
        self.assertTrue(all(int(r["unchanged"]) == 1 for r in model_rows))
        self.assertTrue(all(int(r["thresholds_equal_original"]) == 1
                            for r in model_rows))
        self.assertTrue(all(int(r["melody_weights_equal_mixed06"]) == 1
                            for r in model_rows))
        arrays = load_csv(RAW / "model_arrays.csv")
        self.assertTrue(dc.validate_models(model_rows, arrays))
        for row in model_rows:
            path = BUILD / row["file"]
            self.assertTrue(path.is_file())
            self.assertEqual(sha256_file(path), row["sha256_before"])
        self.assertEqual(sha256_file(ROOT / "local/voices-joint-mixed.npz"),
                         dc.MIXED06_MODEL_SHA256)
        self.assertEqual(sha256_file(ROOT / "local/voices.npz"),
                         dc.ORIGINAL_MODEL_SHA256)
        self.assertEqual(sha256_file(DATA / "groove_eval.csv"),
                         dc.STUDY06_SNAPSHOT_SHA256)
        self.assertEqual(sha256_file(DATA / "drum_retention.csv"),
                         dc.STUDY41_SNAPSHOT_SHA256)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class FrozenInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segments, _ = dr.collect_inputs(
            TEMP_ROOT / "groove", TEMP_ROOT / "source.zip")
        cls.segment = cls.segments[0]
        cls.sid = cls.segment["segment_id"]
        cls.models = {
            mid: dc.load_model_file(
                BUILD / "models" / f"{mid}.npz")["model"]
            for mid in dc.MODEL_IDS
        }
        cls.pred_rows = load_csv(RAW / "predictions.csv")
        cls.inputs = {r["segment_id"]: r for r in load_csv(RAW / "inputs.csv")}

    def test_direct_voice_audio_predict_and_features_match_artifacts(self):
        seg = self.segment
        row = self.inputs[self.sid]
        for input_id, hash_field in (
                ("D", "feature_d_sha256"),
                ("DT", "feature_dt_sha256"),
                ("T", "feature_t_sha256")):
            features = voice_audio.features(seg[input_id], listening.RATE)
            self.assertEqual(dr.pcm_sha256(features), row[hash_field])
            for mid, model in self.models.items():
                direct = [item for item in voice_audio.predict(
                    seg[input_id], listening.RATE, model)
                    if item[1] in dc.DRUM_FAMILIES]
                artifact = sorted(
                    (int(r["time_ms"]), r["family"], round(float(r["score"]), 6))
                    for r in self.pred_rows
                    if r["model_id"] == mid and r["segment_id"] == self.sid
                    and r["input"] == input_id)
                self.assertEqual(artifact, sorted(direct), (mid, input_id))


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class GuardAndRecomputeTests(unittest.TestCase):
    def test_independent_recompute_identical(self):
        self.assertTrue(REC1.is_dir() and REC2.is_dir())
        same, lines = dc.compare_outputs([BUILD, REC1, REC2])
        self.assertTrue(same, "\n".join(lines))
        self.assertEqual(lines[-1], "RESULT=IDENTICAL")
        self.assertEqual(sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        for d in (BUILD, REC1, REC2):
            self.assertEqual((d / "drum_consistency.csv").read_bytes(),
                             SNAPSHOT.read_bytes())
        for mid in dc.MODEL_IDS:
            arrays = [dc.load_model_file(d / "models" / f"{mid}.npz")["model"]
                      for d in (BUILD, REC1, REC2)]
            for key in ("names", "center", "bias", "weights", "thresholds"):
                self.assertTrue(np.array_equal(arrays[0][key], arrays[1][key]))
                self.assertTrue(np.array_equal(arrays[0][key], arrays[2][key]))
            blobs = [(d / "models" / f"{mid}.npz").read_bytes()
                     for d in (BUILD, REC1, REC2)]
            self.assertEqual(blobs[0], blobs[1])
            self.assertEqual(blobs[0], blobs[2])

    def test_guards_refuse_overwrite_and_protect_old_outputs(self):
        with self.assertRaises(ValueError):
            dc.ensure_new_path(BUILD, "out", dc._PROTECTED_OUTPUT_ROOTS)
        with self.assertRaises(ValueError):
            dc.ensure_new_path(SNAPSHOT, "snapshot", ())
        with self.assertRaises(ValueError):
            dc.ensure_new_path(
                ROOT / "local/voices-joint-mixed.npz", "out", ())
        for old in (DATA / "x-new", ROOT / "local/drum-retention-41/x-new",
                    ROOT / "local/drum-level-43/x-new",
                    ROOT / "local/paired-voice-36/x-new"):
            with self.assertRaises(ValueError):
                dc.ensure_new_path(old, "out", dc._PROTECTED_OUTPUT_ROOTS)
        with self.assertRaises(ValueError):
            dc.run(ROOT / "nonexistent-root", ROOT / "nonexistent.zip", BUILD)
        tmp_out = Path(tempfile.gettempdir()) / "dc45-guard-out-should-not-exist"
        if tmp_out.exists():
            raise AssertionError("temp guard path unexpectedly exists")
        with self.assertRaises(ValueError):
            dc.run(ROOT / "nonexistent-root", ROOT / "nonexistent.zip",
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
        log = AUDIT / "logs" / "readme-append.log"
        self.assertTrue(log.is_file())
        text = log.read_text(encoding="utf-8", errors="replace")
        self.assertIn("prefix_preserved 1", text)
        before_bytes = int(next(
            line.split()[1] for line in text.splitlines()
            if line.startswith("readme_before_bytes ")))
        after_bytes = int(next(
            line.split()[1] for line in text.splitlines()
            if line.startswith("readme_after_bytes ")))
        before_sha = next(
            line.split()[1] for line in text.splitlines()
            if line.startswith("readme_before_sha256 "))
        readme = (ROOT / "README.md").read_bytes()
        # Later studies may append links. Protect the complete historical prefix.
        after_sha = next(
            line.split()[1] for line in text.splitlines()
            if line.startswith("readme_after_sha256 "))
        self.assertGreater(after_bytes, before_bytes)
        self.assertGreaterEqual(len(readme), after_bytes)
        self.assertEqual(hashlib.sha256(readme[:after_bytes]).hexdigest(), after_sha)
        self.assertEqual(
            hashlib.sha256(readme[:before_bytes]).hexdigest(), before_sha)
        self.assertTrue(readme[before_bytes:after_bytes].decode("utf-8").strip().endswith(
            "[45 训练时分数一致惩罚：真阳性保留与误报控制]"
            "(research/45-drum-consistency.md)"))


if __name__ == "__main__":
    unittest.main()
