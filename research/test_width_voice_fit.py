"""Unit, snapshot, protection and retained-artifact tests for Study 38."""
import csv
import hashlib
import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "width-voice-38"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import listening  # noqa: E402
import mix_choice_coverage as mc  # noqa: E402
import paired_voice_fit as pf  # noqa: E402
import side_ablation as sa  # noqa: E402
import voice_audio  # noqa: E402
import voice_width as vw  # noqa: E402
import width_voice_fit as wf  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
MODEL = ROOT / "local" / "voices.npz"
SCRIPT = ROOT / "research" / "width_voice_fit.py"
DATA = ROOT / "research" / "data"
RAW = AUDIT / "build" / "raw"
STUDY36_RAW = ROOT / "local" / "paired-voice-36" / "build" / "raw"
STUDY37_RAW = ROOT / "local" / "voice-width-37" / "build" / "raw"
EXPECTED_SNAPSHOT_SHA256 = (
    "519b37e9c285caaea4d88ecdf1836a1eafaa80780721befc21924432e6d1c790")
EXPECTED_SNAPSHOT_BYTES = 644258
EXPECTED_ROWS = 2356


def read_csv_rows(path, root=None):
    target = Path(root) / path if root is not None else Path(path)
    with target.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


def run_cli(*args):
    env = os.environ.copy()
    extra = os.pathsep.join([str(ROOT / "research"), str(TEMP_ROOT / "libs")])
    env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *map(str, args)],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
        env=env)


class TrainingWidthTests(unittest.TestCase):
    def test_fixed_grid_and_37_width_transform(self):
        self.assertEqual(wf.TRAIN_WIDTHS, (0.0, 0.25, 0.5, 0.75, 1.0))
        self.assertEqual(wf.TRAIN_WIDTH_TEXT, ("0", "0.25", "0.5", "0.75", "1"))
        self.assertEqual(wf.WIDTH_PENALTY, 50.0)
        self.assertEqual(wf.TRAIN_SEEDS, (11, 12, 13, 14))
        self.assertEqual(wf.CALIB_SEED, 15)
        self.assertEqual(wf.TRAIN_ROWS, 80000)
        self.assertEqual(wf.TRAIN_ROWS,
                         len(wf.TRAIN_SEEDS) * len(wf.TRAIN_WIDTHS) * 4000)
        self.assertEqual(len(wf.CONDITIONS), 9)
        self.assertEqual(wf.CONDITION_IDS, (
            "multi_w0", "multi_w1e-6", "multi_w0.01", "multi_w0.1",
            "multi_w0.25", "multi_w0.5", "multi_w0.75", "multi_w1",
            "multi_perturb"))
        for condition in wf.CONDITIONS:
            self.assertEqual(condition["model_id"], "multi")
            self.assertEqual(condition["route_mode"], "none")
            self.assertEqual(condition["source_condition"], "")
            self.assertNotIn("routed", condition["condition_id"])
        self.assertEqual(wf.REFERENCE_MODELS, ("joint", "orig", "mono", "routed"))

        window = np.array([
            [.25, -.5], [1.5, 2.0], [.0, .0], [3.25, 3.25],
            [-4.0, 1.0], [.125, .375],
        ], dtype=np.float64)
        mid = (window[:, 0] + window[:, 1]) / 2.0
        side = (window[:, 0] - window[:, 1]) / 2.0
        vw_specs = {
            spec["width"]: spec for spec in vw.INPUT_SPECS
            if spec["input_kind"] == "width"
            and spec["width"] in wf.TRAIN_WIDTHS}
        self.assertEqual(set(vw_specs), set(wf.TRAIN_WIDTHS))
        for width in wf.TRAIN_WIDTHS:
            pcm = wf.training_width_pcm(window, width)
            vw_pcm, _ = vw.construct_input(window, vw_specs[width])
            np.testing.assert_array_equal(pcm, vw_pcm)
            self.assertEqual(pcm.dtype, np.float64)
            self.assertTrue(pcm.flags.c_contiguous)
            if width == 0.0:
                np.testing.assert_array_equal(pcm, mc.mono_downmix(window))
                np.testing.assert_array_equal(pcm[:, 0], pcm[:, 1])
            elif width == 1.0:
                np.testing.assert_array_equal(pcm, window)
            else:
                np.testing.assert_allclose(
                    pcm[:, 0], mid + width * side, rtol=0, atol=1e-15)
                np.testing.assert_allclose(
                    pcm[:, 1], mid - width * side, rtol=0, atol=1e-15)
            diagnostics = vw.measure_input(window, pcm, vw_specs[width])
            self.assertLessEqual(diagnostics["max_abs_mid_error"], 1e-12)
            self.assertLessEqual(diagnostics["max_abs_side_error"], 1e-12)
            self.assertGreater(diagnostics["peak_abs_input"], 1.0)

        # High dynamic range proves w=1 is the original PCM, not M +/- S.
        extreme = np.array([[1e16, 1.0], [.1, -.2]], dtype=np.float64)
        np.testing.assert_array_equal(
            wf.training_width_pcm(extreme, 1.0), extreme)
        np.testing.assert_array_equal(
            wf.training_width_pcm(extreme, 0.0), mc.mono_downmix(extreme))
        for bad in (
                np.zeros((4, 2), dtype=np.float32),
                np.zeros((4,), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((4, 3), dtype=np.float64)):
            with self.assertRaises(ValueError):
                wf.training_width_pcm(bad, 0.0)
        with self.assertRaises(ValueError):
            wf.training_width_pcm(window, 0.1)

        # Feature extraction uses the same transformed PCM at middle widths.
        rng = np.random.default_rng(380)
        pcm = rng.normal(size=(4410, 2))
        x_stereo = voice_audio.features(pcm, listening.RATE)
        x_mono = voice_audio.features(mc.mono_downmix(pcm), listening.RATE)
        blocks = wf.width_feature_blocks(pcm, x_stereo, x_mono)
        self.assertEqual(set(blocks), set(wf.TRAIN_WIDTHS))
        np.testing.assert_array_equal(blocks[0.0], x_mono)
        np.testing.assert_array_equal(blocks[1.0], x_stereo)
        for width in wf.TRAIN_WIDTHS:
            self.assertEqual(blocks[width].shape[1], wf.FEATURE_DIM)
            if width not in (0.0, 1.0):
                expected = voice_audio.features(
                    wf.training_width_pcm(pcm, width), listening.RATE)
                np.testing.assert_array_equal(blocks[width], expected)
        self.assertEqual(list(inspect.signature(wf.build_training_data).parameters),
                         ["sounds"])
        self.assertEqual(list(inspect.signature(wf.fit_width_model).parameters),
                         ["training_data"])

    def test_regularization_equivalence_and_five_width_stacking(self):
        rng = np.random.default_rng(381)
        x = rng.normal(size=(19, 13))
        y = rng.normal(size=(19, 7))
        single = pf.center_ridge(x, y, 10.0)
        five = pf.center_ridge(
            np.vstack([x] * 5), np.vstack([y] * 5), 50.0)
        for key in ("center", "bias", "weights"):
            np.testing.assert_allclose(
                five[key], single[key], rtol=1e-10, atol=1e-11)
        doubled = pf.fit_ridge_model([x] * 10, [y] * 10, 100.0)
        one = pf.fit_ridge_model([x], [y], 10.0)
        np.testing.assert_allclose(
            doubled["weights"], one["weights"], rtol=1e-10, atol=1e-11)

        n = 22
        training = {}
        for seed in wf.TRAIN_SEEDS + (wf.CALIB_SEED,):
            labels = np.zeros((n, len(wf.NAMES)))
            for j in range(len(wf.NAMES)):
                labels[(seed + j * 3) % n, j] = 1.0
            x_by_width = {}
            for index, width in enumerate(wf.TRAIN_WIDTHS):
                x_by_width[width] = rng.normal(
                    size=(n, wf.FEATURE_DIM)) + (seed + index) * 1e-4
            training[seed] = dict(y=labels, x_by_width=x_by_width)
        with mock.patch.object(
                pf, "calibrate_thresholds",
                wraps=pf.calibrate_thresholds) as spy:
            model, records = wf.fit_width_model(training)
        self.assertEqual(spy.call_count, 1)
        scores_arg = spy.call_args.args[0]
        labels_arg = spy.call_args.args[1]
        self.assertEqual(len(scores_arg), 5)
        for scores in scores_arg:
            self.assertEqual(scores.shape, (n, len(wf.NAMES)))
        np.testing.assert_array_equal(labels_arg, training[wf.CALIB_SEED]["y"])
        self.assertEqual(len(records), len(wf.NAMES))
        for i, name in enumerate(wf.NAMES):
            self.assertEqual(records[i]["family"], name)
            self.assertEqual(
                records[i]["references"],
                5 * int(training[wf.CALIB_SEED]["y"][:, i].sum()))
            self.assertEqual(model["thresholds"][i], records[i]["threshold"])
        for i in range(len(wf.NAMES)):
            scalars = [float(scores_arg[k][:, i].max()) for k in range(5)]
            self.assertGreater(max(scalars), 0.0)

        x_blocks, y_blocks = [], []
        for seed in wf.TRAIN_SEEDS:
            for width in wf.TRAIN_WIDTHS:
                x_blocks.append(training[seed]["x_by_width"][width])
                y_blocks.append(training[seed]["y"])
        stacked_x = np.vstack(x_blocks)
        stacked_y = np.vstack(y_blocks)
        self.assertEqual(stacked_x.shape, (4 * 5 * n, wf.FEATURE_DIM))
        center = stacked_x.mean(axis=0)
        bias = stacked_y.mean(axis=0)
        xc = stacked_x - center
        yc = stacked_y - bias
        expected_weights = np.linalg.solve(
            xc.T @ xc + 50.0 * np.eye(wf.FEATURE_DIM), xc.T @ yc)
        np.testing.assert_allclose(
            model["center"], center, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            model["bias"], bias, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            model["weights"], expected_weights, rtol=1e-9, atol=1e-11)
        self.assertEqual(model["weights"].shape,
                         (wf.FEATURE_DIM, len(wf.NAMES)))
        for k, width in enumerate(wf.TRAIN_WIDTHS):
            expected_scores = pf.score_params(
                training[wf.CALIB_SEED]["x_by_width"][width],
                dict(center=center, bias=bias, weights=expected_weights))
            np.testing.assert_allclose(
                scores_arg[k], expected_scores, rtol=1e-9, atol=1e-10)
            if width != 0.0:
                self.assertFalse(np.array_equal(
                    training[wf.CALIB_SEED]["x_by_width"][width],
                    training[wf.CALIB_SEED]["x_by_width"][0.0]))

        # Collapsing all five widths to identical rows reproduces one-input lambda 10.
        same = {}
        for seed in wf.TRAIN_SEEDS + (wf.CALIB_SEED,):
            block = training[seed]
            same[seed] = dict(
                y=block["y"],
                x_by_width={w: block["x_by_width"][wf.TRAIN_WIDTHS[0]]
                            for w in wf.TRAIN_WIDTHS})
        same_model, _ = wf.fit_width_model(same)
        single_seed_model = pf.fit_ridge_model(
            [same[seed]["x_by_width"][0.0] for seed in wf.TRAIN_SEEDS],
            [same[seed]["y"] for seed in wf.TRAIN_SEEDS], 10.0)
        np.testing.assert_allclose(
            same_model["weights"], single_seed_model["weights"],
            rtol=1e-9, atol=1e-10)

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_synthetic_calibration_separate_matching_and_no_real_charts(self):
        s1 = np.zeros((120, len(wf.NAMES)))
        s2 = np.zeros((120, len(wf.NAMES)))
        s3 = np.zeros((120, len(wf.NAMES)))
        y = np.zeros((120, len(wf.NAMES)))
        y[50, 0] = 1.0
        s1[50, 0] = .4
        s2[52, 0] = .4
        s3[48, 0] = .4
        counts = pf.calibration_counts([s1, s2, s3], y, 0, .35)
        self.assertEqual(counts, dict(hits=3, predictions=3, references=3))
        pooled = []
        for scores in (s1, s2, s3):
            pooled.extend(pf.voice_audio.peaks(scores[:, 0], .35))
        self.assertEqual(
            pf.onsets.matches(pooled, [50], pf.CALIB_TOLERANCE_FRAMES), 1)
        self.assertEqual(wf.CALIB_TOLERANCE_FRAMES, 2)
        with self.assertRaises(ValueError):
            pf.calibration_counts([], y, 0, .35)

        rows = read_csv_rows("training_widths.csv", RAW)
        self.assertEqual(tuple(rows[0]), wf.TRAINING_WIDTH_FIELDS)
        self.assertEqual(len(rows), 25)
        self.assertEqual(
            {row["seed"] for row in rows},
            {str(seed) for seed in wf.TRAIN_SEEDS + (wf.CALIB_SEED,)})
        seed36 = {}
        for row in read_csv_rows("training_seeds.csv", STUDY36_RAW):
            if row["input"] == "stereo":
                seed36[row["seed"]] = row
        for seed in wf.TRAIN_SEEDS + (wf.CALIB_SEED,):
            part = [row for row in rows if row["seed"] == str(seed)]
            self.assertEqual([row["width"] for row in part],
                             list(wf.TRAIN_WIDTH_TEXT))
            self.assertEqual(len({row["pcm_sha256"] for row in part}), 1)
            self.assertEqual(len({row["labels_sha256"] for row in part}), 1)
            self.assertEqual(len({row["features_sha256"] for row in part}), 5)
            role = "train" if seed in wf.TRAIN_SEEDS else "calibration"
            self.assertEqual({row["role"] for row in part}, {role})
            base = seed36[str(seed)]
            self.assertEqual(part[0]["pcm_sha256"], base["pcm_sha256"])
            self.assertEqual(part[0]["labels_sha256"], base["labels_sha256"])
            self.assertEqual(part[0]["label_counts"], base["label_counts"])
            for row in part:
                self.assertEqual(row["frames"], "4000")
                self.assertEqual(row["feature_dim"], "672")
                if row["width"] == "0":
                    self.assertEqual(row["side_columns_nonzero"], "0")
                    self.assertEqual(float(row["side_max_abs"]), 0.0)
                else:
                    self.assertGreater(int(row["side_columns_nonzero"]), 0)
                    self.assertGreater(float(row["side_max_abs"]), 0.0)
        seed15 = next(row for row in rows if row["seed"] == "15")
        self.assertEqual(
            seed15["pcm_sha256"],
            "9d7be9e86c9196f278c58cd4a932f05edd296396c31074411487240aff7fc557")
        self.assertEqual(
            seed15["labels_sha256"],
            "1e65a84b12afabe182aadc5c2d48a26675aafe5e8334feadb5e5881db379cdf1")
        self.assertNotIn("charts", tuple(rows[0]))
        self.assertNotIn("pairs", tuple(rows[0]))


class SnapshotAndCliTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "local/voice-width-37/build/voice_width.csv").is_file(), "Study 37 frozen reference required")
    def test_snapshot_check_closures_and_key_results(self):
        result = run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        for message in (
                "Family/micro FP-FN closure: OK",
                "Coverage closure and vote-class split: OK",
                "Scope closure G6+G2: OK",
                "Prediction-diff closure: OK",
                "Comparison and width-summary closure: OK",
                "Pinned Study 37 reference snapshot and keys: OK",
                "OK - width voice fit: single model"):
            self.assertIn(message, result.stdout)
        rows = read_csv_rows(wf.SNAPSHOT, DATA)
        self.assertEqual(len(rows), EXPECTED_ROWS)
        self.assertEqual(tuple(rows[0]), wf.SNAPSHOT_FIELDS)
        self.assertEqual([wf._row_key(row) for row in rows],
                         wf.expected_main_keys())
        index = {wf._row_key(row): row for row in rows}
        self.assertEqual(len(index), EXPECTED_ROWS)

        def micro(cid, scope="G6+G2"):
            return index[("micro", "multi", "", cid, "", cid.split("_", 1)[1],
                          scope, "", "")]

        def cov(cid, vote, scope="G6+G2"):
            return index[("coverage", "multi", "", cid, "",
                          cid.split("_", 1)[1], scope, "", vote)]

        def cmp(row_type, ref, cid, scope="G6+G2", family="", vote=""):
            return index[(row_type, "multi", ref, cid, f"{ref}_{cid.split('_', 1)[1]}",
                          cid.split("_", 1)[1], scope, family, vote)]

        expected_micro = {
            "multi_w0": ("0.74409665", "0.465475782", "0.572696534",
                         "1355", "466", "1556"),
            "multi_w1e-6": ("0.74409665", "0.465475782", "0.572696534",
                            "1355", "466", "1556"),
            "multi_w0.25": ("0.843644544", "0.772930265", "0.806740767",
                            "2250", "417", "661"),
            "multi_w0.5": ("0.821971035", "0.799381656", "0.810518983",
                           "2327", "504", "584"),
            "multi_w0.75": ("0.803948264", "0.811405015", "0.807659429",
                            "2362", "576", "549"),
            "multi_w1": ("0.79393131", "0.817931982", "0.805752961",
                         "2381", "618", "530"),
            "multi_perturb": ("0.74409665", "0.465475782", "0.572696534",
                              "1355", "466", "1556"),
        }
        for cid, expected in expected_micro.items():
            row = micro(cid)
            self.assertEqual(
                tuple(row[field] for field in
                      ("precision", "recall", "f1", "tp", "fp", "fn")),
                expected, cid)
        self.assertEqual(micro("multi_w1e-6")["f1"], micro("multi_w0")["f1"])
        self.assertEqual(micro("multi_perturb")["f1"], micro("multi_w0")["f1"])
        self.assertEqual(
            (cov("multi_w0", "all")["both_detected"],
             cov("multi_w0", "all")["only_one"],
             cov("multi_w0", "all")["none_detected"]),
            ("622", "1251", "613"))
        self.assertEqual(
            (cov("multi_w1", "all")["both_detected"],
             cov("multi_w1", "all")["only_one"],
             cov("multi_w1", "all")["none_detected"]),
            ("1747", "676", "63"))
        self.assertEqual(
            (cov("multi_w1", "conflict")["both_detected"],
             cov("multi_w1", "conflict")["only_one"],
             cov("multi_w1", "conflict")["none_detected"]),
            ("50", "3", "0"))
        self.assertEqual(
            (cov("multi_w0", "conflict")["both_detected"],
             cov("multi_w0", "conflict")["only_one"],
             cov("multi_w0", "conflict")["none_detected"]),
            ("33", "18", "2"))

        # Differences vs all archived controls at key inputs.
        self.assertEqual(
            (cmp("comparison_micro", "joint", "multi_w0")["reference_f1"],
             cmp("comparison_micro", "joint", "multi_w0")["delta_f1"]),
            ("0.703084355", "-0.130387821"))
        self.assertEqual(
            (cmp("comparison_micro", "orig", "multi_w1")["reference_f1"],
             cmp("comparison_micro", "orig", "multi_w1")["delta_f1"]),
            ("0.808416766", "-0.002663805"))
        self.assertEqual(
            (cmp("comparison_micro", "mono", "multi_w0")["reference_f1"],
             cmp("comparison_micro", "mono", "multi_w0")["delta_f1"]),
            ("0.732717317", "-0.160020783"))
        self.assertEqual(
            (cmp("comparison_micro", "routed", "multi_w1e-6")["reference_f1"],
             cmp("comparison_micro", "routed", "multi_w1e-6")["delta_f1"]),
            ("0.356747552", "0.215948982"))
        self.assertEqual(
            (cmp("comparison_micro", "joint", "multi_w1")["delta_predictions"],
             cmp("comparison_micro", "joint", "multi_w1")["delta_tp"],
             cmp("comparison_micro", "joint", "multi_w1")["delta_fp"],
             cmp("comparison_micro", "joint", "multi_w1")["delta_fn"]),
            ("-378", "-129", "-249", "129"))
        self.assertEqual(
            (cmp("comparison_micro", "orig", "multi_w1")["delta_tp"],
             cmp("comparison_micro", "orig", "multi_w1")["delta_fp"],
             cmp("comparison_micro", "orig", "multi_w1")["delta_fn"]),
            ("-1", "18", "1"))
        self.assertEqual(
            (cmp("comparison_coverage", "routed", "multi_w1e-6", vote="all")[
                 "reference_both"],
             cmp("comparison_coverage", "routed", "multi_w1e-6", vote="all")[
                 "reference_only_one"],
             cmp("comparison_coverage", "routed", "multi_w1e-6", vote="all")[
                 "reference_none"],
             cmp("comparison_coverage", "routed", "multi_w1e-6", vote="all")[
                 "delta_both"]),
            ("296", "1215", "975", "326"))

        # Fixed summaries: 8-width equal-weight mean and worst F1.
        def summary(model_id, family="", scope="G6+G2"):
            return index[("width_summary", model_id, "", "", "", "", scope,
                          family, "")]

        self.assertEqual(
            (summary("multi")["mean_f1"], summary("multi")["worst_f1"],
             summary("multi")["worst_input_id"]),
            ("0.726226779", "0.572696534", "w0"))
        self.assertEqual(
            (summary("joint")["mean_f1"], summary("joint")["worst_f1"]),
            ("0.771331821", "0.703084355"))
        self.assertEqual(
            (summary("orig")["mean_f1"], summary("orig")["worst_f1"]),
            ("0.620426494", "0.356747552"))
        self.assertEqual(
            (summary("mono")["mean_f1"], summary("mono")["worst_f1"]),
            ("0.732874131", "0.732635912"))
        self.assertEqual(
            (summary("routed")["mean_f1"], summary("routed")["worst_f1"],
             summary("routed")["worst_input_id"]),
            ("0.667422714", "0.356747552", "w1e-6"))
        self.assertEqual(summary("multi")["width_count"], "8")
        self.assertEqual(
            summary("multi")["widths_included"],
            "w0|w1e-6|w0.01|w0.1|w0.25|w0.5|w0.75|w1")

        # Prediction key diffs: near-mono and perturb keep keys for multi.
        def pd(input_id, scope="G6+G2"):
            return index[("prediction_diff", "multi", "", "", "", input_id,
                          scope, "", "")]

        self.assertEqual(
            (pd("w1e-6")["added_keys"], pd("w1e-6")["removed_keys"],
             pd("w1e-6")["identical_key_set"], pd("w1e-6")["max_abs_score_diff"]),
            ("0", "0", "1", "0.000007"))
        self.assertEqual(
            (pd("perturb")["added_keys"], pd("perturb")["removed_keys"],
             pd("perturb")["identical_key_set"],
             pd("perturb")["max_abs_score_diff"]),
            ("0", "0", "1", "0.000000"))
        self.assertEqual(
            (pd("w1")["base_keys"], pd("w1")["input_keys"],
             pd("w1")["added_keys"], pd("w1")["removed_keys"]),
            ("1821", "2999", "1562", "384"))

    @unittest.skipUnless((ROOT / "local/voice-width-37/build/voice_width.csv").is_file(), "Study 37 frozen reference required")
    def test_check_rejects_tampered_snapshot(self):
        base = read_csv_rows(wf.SNAPSHOT, DATA)
        with temp_audit_dir("test-tamper-") as tmp:
            root = Path(tmp)

            def attempt(mutator):
                rows = [dict(row) for row in base]
                mutator(rows)
                wf.write_csv(root / wf.SNAPSHOT, rows)
                with self.assertRaises(ValueError):
                    wf.check(root)

            def find(rows, row_type, cid=None, scope="G6+G2", family="",
                     vote="", ref=None, model_id=None):
                return next(
                    row for row in rows
                    if row["row_type"] == row_type
                    and row["scope_id"] == scope
                    and row["family"] == family
                    and row["vote_class"] == vote
                    and (cid is None or row["condition_id"] == cid)
                    and (ref is None or row["reference_model"] == ref)
                    and (model_id is None or row["model_id"] == model_id))

            def bump(rows, row_type, field, delta, **selectors):
                row = find(rows, row_type, **selectors)
                row[field] = str(int(row[field]) + delta)

            attempt(lambda rows: rows.pop())
            attempt(lambda rows: rows[0].update(condition_order="99"))
            attempt(lambda rows: rows[0].update(label_zh="wrong"))
            attempt(lambda rows: rows[0].update(charts="wrong"))
            attempt(lambda rows: find(
                rows, "family", "multi_w1", family="bass").update(fp="17"))
            attempt(lambda rows: find(
                rows, "family", "multi_w1", family="bass").update(
                    precision="0.95"))
            attempt(lambda rows: bump(
                rows, "micro", "tp", 1, cid="multi_w1"))
            attempt(lambda rows: find(
                rows, "coverage", "multi_w0", vote="consistent").update(
                    only_one_selected="1"))
            attempt(lambda rows: find(
                rows, "coverage", "multi_w0", vote="conflict").update(
                    only_one_selected="0"))
            attempt(lambda rows: find(
                rows, "coverage", "multi_w0", vote="all").update(
                    both_rate="0.9"))
            attempt(lambda rows: find(
                rows, "coverage", "multi_w0", vote="all").update(
                    both_detected="623"))
            attempt(lambda rows: find(
                rows, "prediction_diff", scope="G6+G2").update(
                    condition_id="x"))
            attempt(lambda rows: find(
                rows, "prediction_diff", scope="G6+G2").update(
                    added_keys="1"))
            attempt(lambda rows: find(
                rows, "prediction_diff", scope="G6+G2").update(
                    base_condition="multi_w1"))
            attempt(lambda rows: find(
                rows, "prediction_diff", scope="G6+G2").update(
                    max_abs_score_diff="0.1"))
            attempt(lambda rows: find(
                rows, "comparison_family", "multi_w1", family="bass",
                ref="joint").update(delta_f1="0.1"))
            attempt(lambda rows: find(
                rows, "comparison_family", "multi_w1", family="bass",
                ref="joint").update(reference_f1="0.1"))
            attempt(lambda rows: find(
                rows, "comparison_family", "multi_w1", family="bass",
                ref="joint").update(delta_tp="5"))
            attempt(lambda rows: find(
                rows, "comparison_micro", "multi_w0", ref="orig").update(
                    delta_recall="0.1"))
            attempt(lambda rows: find(
                rows, "comparison_coverage", "multi_w0", vote="all",
                ref="mono").update(delta_both="1"))
            attempt(lambda rows: find(
                rows, "comparison_coverage", "multi_w0", vote="consistent",
                ref="joint").update(delta_only_one_selected="1"))
            attempt(lambda rows: find(
                rows, "comparison_coverage", "multi_w0", vote="all",
                ref="orig").update(reference_both_rate="0.5"))
            attempt(lambda rows: find(
                rows, "width_summary", model_id="multi").update(
                    mean_f1="0.8"))
            attempt(lambda rows: find(
                rows, "width_summary", model_id="joint").update(
                    worst_f1="0.8"))
            attempt(lambda rows: find(
                rows, "width_summary", model_id="multi").update(
                    worst_input_id="w1"))
            attempt(lambda rows: find(
                rows, "width_summary", model_id="orig").update(
                    widths_included="w0|w1"))
            attempt(lambda rows: find(
                rows, "width_summary", model_id="multi").update(
                    mean_precision="0.1"))

    @unittest.skipUnless(MODEL.is_file(), "Original trained model required")
    def test_cli_output_protection(self):
        snapshot = DATA / wf.SNAPSHOT
        before = snapshot.read_bytes()
        model_before = MODEL.read_bytes()
        ref_before = (DATA / vw.SNAPSHOT).read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / wf.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = run_cli(
                "--first-time", ARCHIVE, "--out", existing,
                "--raw-out", tmp / "raw-unused",
                "--model-dir", tmp / "models-unused")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            self.assertFalse((tmp / "raw-unused").exists())
            self.assertFalse((tmp / "models-unused").exists())

            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "predictions.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = run_cli(
                "--first-time", ARCHIVE, "--out", fresh,
                "--raw-out", raw_existing,
                "--model-dir", tmp / "models-unused2")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertFalse((tmp / "models-unused2").exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["predictions.csv"])

            model_existing = tmp / "models-existing"
            model_existing.mkdir()
            model_sentinel = model_existing / "multi.npz"
            model_sentinel.write_bytes(b"KEEP-MODEL")
            fresh2, raw2 = tmp / "fresh2", tmp / "raw2"
            result = run_cli(
                "--first-time", ARCHIVE, "--out", fresh2,
                "--raw-out", raw2, "--model-dir", model_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh2.exists())
            self.assertFalse(raw2.exists())
            self.assertEqual(model_sentinel.read_bytes(), b"KEEP-MODEL")
            self.assertEqual([p.name for p in model_existing.iterdir()],
                             ["multi.npz"])

            out_file = tmp / "out-file"
            out_file.write_bytes(b"KEEP-FILE")
            result = run_cli(
                "--first-time", ARCHIVE, "--out", out_file,
                "--raw-out", tmp / "raw-unused3",
                "--model-dir", tmp / "models-unused3")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(out_file.read_bytes(), b"KEEP-FILE")
            self.assertFalse((tmp / "raw-unused3").exists())
            self.assertFalse((tmp / "models-unused3").exists())

            protected = (
                ("data", DATA),
                ("study34", ROOT / "local" / "mix-choice-34"),
                ("study35", ROOT / "local" / "side-ablation-35"),
                ("study36", ROOT / "local" / "paired-voice-36"),
                ("study37", ROOT / "local" / "voice-width-37"),
            )
            for label, directory in protected:
                target = directory / f"width-fit-protect-{label}"
                result = run_cli(
                    "--first-time", ARCHIVE, "--out", target,
                    "--raw-out", tmp / f"raw-unused-{label}",
                    "--model-dir", tmp / f"models-unused-{label}")
                self.assertNotEqual(result.returncode, 0, label)
                self.assertFalse(target.exists(), label)
                self.assertFalse((tmp / f"raw-unused-{label}").exists(), label)
                self.assertFalse(
                    (tmp / f"models-unused-{label}").exists(), label)
        self.assertEqual(snapshot.read_bytes(), before)
        self.assertEqual(MODEL.read_bytes(), model_before)
        self.assertEqual(ref_before, (DATA / vw.SNAPSHOT).read_bytes())
        self.assertEqual(pf.sha256_bytes(model_before), mc.MODEL_SHA256)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class RealArtifactTests(unittest.TestCase):
    def test_frozen_hashes_pcm_inputs_and_model_metadata(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        raw_archive = ARCHIVE.read_bytes()
        self.assertEqual(len(raw_archive), mc.ARCHIVE_BYTES)
        self.assertEqual(pf.sha256_bytes(raw_archive), mc.ARCHIVE_SHA256)

        pcm_rows = read_csv_rows("pcm_hashes.csv", RAW)
        self.assertEqual(tuple(pcm_rows[0]), wf.PCM_FIELDS)
        self.assertEqual(len(pcm_rows), 3)
        for row in pcm_rows:
            self.assertEqual(row["pcm_sha256"],
                             mc.EXPECTED_PCM_SHA256[row["group_id"]])
            self.assertEqual((row["matches_study29"], row["matches_study34"]),
                             ("1", "1"))

        inputs = read_csv_rows("inputs.csv", RAW)
        self.assertEqual(tuple(inputs[0]), wf.INPUT_FIELDS)
        self.assertEqual(len(inputs), 27)
        index = {(row["group_id"], row["input_id"]): row for row in inputs}
        self.assertEqual(len(index), 27)
        ref_inputs = read_csv_rows("inputs.csv", STUDY37_RAW)
        ref_index = {(row["group_id"], row["input_id"]): row
                     for row in ref_inputs}
        for key, row in index.items():
            for field in wf.INPUT_REFERENCE_COMPARE_FIELDS:
                self.assertEqual(row[field], ref_index[key][field],
                                 (key, field))
            self.assertLessEqual(float(row["max_abs_mid_error"]), 1e-12)
            if row["input_kind"] == "width":
                self.assertLessEqual(float(row["max_abs_side_error"]), 1e-12)
                actual = float(row["side_mid_rms_ratio"])
                nominal = float(row["nominal_side_mid_ratio"])
                if nominal:
                    self.assertLessEqual(abs(actual - nominal) / nominal, 1e-9)
                else:
                    self.assertEqual(actual, 0.0)
                if row["width"] == "0":
                    self.assertEqual(row["identical_channels"], "1")
                    self.assertEqual(row["mismatched_samples"], "0")
                    self.assertEqual(row["max_abs_channel_diff"], "0")
                else:
                    self.assertEqual(row["identical_channels"], "0")
                    self.assertGreater(int(row["mismatched_samples"]), 0)
            else:
                self.assertEqual(row["perturb_changed_samples"], "1")
                self.assertEqual(row["changed_sample_location"], "frame0,right")
                delta = float(row["first_right_sample_delta"])
                self.assertGreater(delta, 0.0)
                self.assertLessEqual(abs(delta - 1e-12), 2e-15)
                self.assertEqual(row["nominal_side_mid_ratio"], "0")
                self.assertEqual(row["identical_channels"], "0")
                self.assertEqual(row["mismatched_samples"], "1")
                self.assertLessEqual(float(row["max_abs_channel_diff"]), 2e-12)
                self.assertLessEqual(float(row["max_abs_mid_error"]), 1e-12)
                self.assertLessEqual(float(row["max_abs_side_error"]), 1e-12)
        width_rows = [row for row in inputs if row["input_kind"] == "width"]
        self.assertLessEqual(
            max(float(row["max_abs_mid_error"]) for row in width_rows), 1e-15)
        self.assertLessEqual(
            max(float(row["max_abs_side_error"]) for row in width_rows), 1e-15)
        w1e6 = index[("G6", "w1e-6")]
        self.assertEqual(w1e6["mismatched_samples"], "4233040")
        self.assertLess(float(w1e6["max_abs_channel_diff"]), 1e-5)
        self.assertEqual(index[("G6", "w1")]["pcm_sha256"],
                         pcm_rows[0]["pcm_sha256"])

        models = read_csv_rows("models.csv", RAW)
        self.assertEqual(tuple(models[0]), wf.MODEL_FIELDS)
        self.assertEqual(len(models), 1)
        model_row = models[0]
        self.assertEqual(model_row["model_id"], "multi")
        self.assertEqual(model_row["ridge_lambda"], "50")
        self.assertEqual(model_row["train_rows"], "80000")
        self.assertEqual(model_row["train_seeds"], "11|12|13|14")
        self.assertEqual(model_row["calibration_seed"], "15")
        self.assertEqual(model_row["train_widths"], "0|0.25|0.5|0.75|1")
        self.assertEqual(model_row["frozen_before_eval"], "1")
        model_path = AUDIT / "models" / "multi.npz"
        model_bytes = model_path.read_bytes()
        self.assertEqual(model_row["model_file_bytes"], str(len(model_bytes)))
        self.assertEqual(model_row["model_file_sha256"],
                         hashlib.sha256(model_bytes).hexdigest())
        with np.load(model_path, allow_pickle=False) as archive:
            self.assertEqual(set(archive.files),
                             {"names", "center", "bias", "weights", "thresholds"})
            model = {key: np.array(archive[key]) for key in archive.files}
        sa.validate_model(model)
        self.assertEqual(model["weights"].shape,
                         (wf.FEATURE_DIM, len(wf.NAMES)))
        self.assertEqual(model_row["weights_sha256"],
                         pf.array_sha256(model["weights"]))
        self.assertEqual(model_row["center_sha256"],
                         pf.array_sha256(model["center"]))
        self.assertEqual(model_row["bias_sha256"],
                         pf.array_sha256(model["bias"]))
        self.assertEqual(model_row["thresholds_sha256"],
                         pf.array_sha256(model["thresholds"]))

        thresholds = read_csv_rows("thresholds.csv", RAW)
        self.assertEqual(tuple(thresholds[0]), wf.THRESHOLD_FIELDS)
        self.assertEqual(len(thresholds), 7)
        expected_thresholds = [.21, .15, .20, .20, .19, .23, .19]
        expected_refs = [380, 450, 355, 435, 425, 385, 370]
        expected_hits = [303, 308, 295, 408, 396, 311, 241]
        expected_preds = [337, 474, 333, 416, 457, 349, 376]
        grid = pf.threshold_grid()
        self.assertEqual(len(grid), 50)
        self.assertEqual(thresholds[0]["calibration_widths"],
                         "0|0.25|0.5|0.75|1")
        for i, (row, family) in enumerate(zip(thresholds, wf.NAMES)):
            self.assertEqual(row["model_id"], "multi")
            self.assertEqual(row["family"], family)
            self.assertAlmostEqual(
                float(row["threshold"]), expected_thresholds[i], places=12)
            self.assertEqual(int(row["calibration_references"]),
                             expected_refs[i])
            self.assertEqual(int(row["calibration_hits"]), expected_hits[i])
            self.assertEqual(int(row["calibration_predictions"]),
                             expected_preds[i])
            self.assertEqual(int(row["calibration_references"]) % 5, 0)
            self.assertEqual(row["grid_steps"], "50")
            self.assertEqual(row["calibration_f1"],
                             str(pf.ratio(2 * expected_hits[i],
                                          expected_preds[i] + expected_refs[i])))
            self.assertLess(
                np.min(np.abs(grid - float(row["threshold"]))), 1e-9)
        np.testing.assert_allclose(
            sorted(model["thresholds"].tolist()), sorted(expected_thresholds),
            atol=1e-12, rtol=0)

    def test_raw_closure_snapshot_and_examples(self):
        gate = read_csv_rows("gate_summary.csv", RAW)
        self.assertEqual(len(gate), 27)
        self.assertEqual(tuple(gate[0]), wf.GATE_FIELDS)
        for row in gate:
            self.assertTrue(row["condition"].startswith("multi_"))
            self.assertEqual(
                int(row["threshold_peak_candidates"])
                - int(row["hat_removed"])
                - int(row["nonempty_gate_removed"]),
                int(row["predictions"]))
            self.assertEqual(row["closure_ok"], "1")
            self.assertEqual(row["empty_feature_frames"], "0")
            self.assertEqual(row["nonempty_feature_frames"], "9600")
            self.assertEqual(row["hat_gate_available"], "0")
            self.assertEqual(row["hat_removed"], "0")

        matching = read_csv_rows("family_matching.csv", RAW)
        self.assertEqual(len(matching), 9 * 3 * 7)
        self.assertEqual(tuple(matching[0]), wf.FAMILY_MATCH_FIELDS)
        for row in matching:
            self.assertTrue(row["condition"].startswith("multi_"))
            refs = int(row["reference_onsets"])
            preds = int(row["predictions"])
            self.assertEqual(refs, int(row["reference_playable_onsets"])
                             + int(row["reference_background_onsets"]))
            self.assertEqual(refs, int(row["matched"])
                             + int(row["unmatched_reference"]))
            self.assertEqual(preds, int(row["matched"])
                             + int(row["unmatched_prediction"]))
        predictions = read_csv_rows("predictions.csv", RAW)
        self.assertEqual(tuple(predictions[0]), wf.PREDICTION_FIELDS)
        self.assertEqual(len(predictions),
                         sum(int(row["predictions"]) for row in matching))
        onsets = read_csv_rows("matched_onsets.csv", RAW)
        self.assertEqual(tuple(onsets[0]), wf.ONSET_FIELDS)
        self.assertEqual(len(onsets), 9 * 4493)
        for condition_id in wf.CONDITION_IDS:
            for group_id in wf.GROUP_ORDER:
                fam_rows = [row for row in matching
                            if row["condition"] == condition_id
                            and row["group_id"] == group_id]
                pred_rows = [row for row in predictions
                             if row["condition"] == condition_id
                             and row["group_id"] == group_id]
                onset_rows = [row for row in onsets
                              if row["condition"] == condition_id
                              and row["group_id"] == group_id]
                self.assertEqual(
                    len(pred_rows),
                    sum(int(row["predictions"]) for row in fam_rows))
                self.assertEqual(
                    sum(1 for row in pred_rows if row["matched"] == "1"),
                    sum(int(row["matched"]) for row in fam_rows))
                self.assertEqual(
                    len(onset_rows),
                    sum(int(row["reference_onsets"]) for row in fam_rows))
                self.assertEqual(
                    sum(1 for row in onset_rows if row["matched"] == "1"),
                    sum(int(row["matched"]) for row in fam_rows))

        pairs = read_csv_rows("pairs.csv", RAW)
        self.assertEqual(len(pairs), 9 * 3855)
        self.assertEqual(tuple(pairs[0]), wf.PAIR_LONG_FIELDS)
        family_metrics = read_csv_rows("family_metrics.csv", RAW)
        micro_metrics = read_csv_rows("micro_metrics.csv", RAW)
        coverage = read_csv_rows("coverage_summary.csv", RAW)
        self.assertEqual(tuple(family_metrics[0]), wf.FAMILY_SUMMARY_FIELDS)
        self.assertEqual(tuple(micro_metrics[0]), wf.MICRO_FIELDS)
        self.assertEqual(tuple(coverage[0]), wf.COVERAGE_SUMMARY_FIELDS)
        self.assertEqual(len(family_metrics), 9 * 4 * 7)
        self.assertEqual(len(micro_metrics), 9 * 4)
        self.assertEqual(len(coverage), 9 * 4 * 4)
        by_condition = defaultdict(list)
        for row in pairs:
            by_condition[row["condition"]].append(row)
        scope_groups = {scope["scope_id"]: scope["groups"]
                        for scope in wf.SCOPES}
        cov_index = {
            (row["condition_id"], row["scope_id"], row["vote_class"]): row
            for row in coverage}
        for condition_id in wf.CONDITION_IDS:
            cond_pairs = by_condition[condition_id]
            self.assertEqual(len(cond_pairs), 3855)
            for scope in wf.SCOPES:
                sid = scope["scope_id"]
                subset = [row for row in cond_pairs
                          if row["group_id"] in scope_groups[sid]]
                for vote_filter in wf.VOTE_FILTERS:
                    part = subset if vote_filter == "all" else [
                        row for row in subset
                        if row["vote_class"] == vote_filter]
                    counts = Counter(row["coverage"] for row in part)
                    row = cov_index[(condition_id, sid, vote_filter)]
                    self.assertEqual(int(row["pairs"]), len(part))
                    self.assertEqual(int(row["both_detected"]),
                                     counts["both"])
                    self.assertEqual(int(row["only_one"]),
                                     counts["only_one"])
                    self.assertEqual(int(row["none_detected"]),
                                     counts["none"])
                    if vote_filter == "consistent":
                        roles = Counter(row["only_role"] for row in part
                                        if row["coverage"] == "only_one")
                        self.assertEqual(int(row["only_one_selected"]),
                                         roles["selected"])
                        self.assertEqual(int(row["only_one_background"]),
                                         roles["background"])
                        self.assertEqual(
                            roles["selected"] + roles["background"],
                            counts["only_one"])

        snapshot = read_csv_rows(wf.SNAPSHOT, DATA)
        snap_index = {wf._row_key(row): row for row in snapshot}
        for row in family_metrics:
            snap = snap_index[("family", "multi", "", row["condition_id"], "",
                               row["input_id"], row["scope_id"], row["family"],
                               "")]
            for field in wf.METRIC_FIELDS:
                self.assertEqual(str(snap[field]), str(row[field]))
        for row in micro_metrics:
            snap = snap_index[("micro", "multi", "", row["condition_id"], "",
                               row["input_id"], row["scope_id"], "", "")]
            for field in wf.METRIC_FIELDS:
                self.assertEqual(str(snap[field]), str(row[field]))
        for row in coverage:
            snap = snap_index[("coverage", "multi", "", row["condition_id"], "",
                               row["input_id"], row["scope_id"], "",
                               row["vote_class"])]
            for field in wf.COVERAGE_FIELDS:
                self.assertEqual(str(snap[field]), str(row[field]))

        examples = read_csv_rows("examples.csv", RAW)
        self.assertEqual(tuple(examples[0]), wf.EXAMPLE_FIELDS)
        kinds = list(dict.fromkeys(row["example_kind"] for row in examples))
        self.assertEqual(kinds, [
            "specific_example", "improve_hard_switch_recovered",
            "improve_downmix_joint", "improve_downmix_orig",
            "fail_stereo_orig", "fail_stereo_joint", "fail_downmix_mono",
            "fail_downmix_joint",
        ])
        self.assertEqual(len(examples),
                         len(kinds) * len(wf.EXAMPLE_DISPLAY_CONDITIONS))
        for kind in kinds:
            part = [row for row in examples if row["example_kind"] == kind]
            self.assertEqual([row["condition_id"] for row in part],
                             list(wf.EXAMPLE_DISPLAY_CONDITIONS))
            base_keys = {
                (row["group_id"], str(row["measure"]), row["fraction"],
                 row["family_a"], row["family_b"]) for row in part}
            self.assertEqual(len(base_keys), 1)
        specific = {row["condition_id"]: row for row in examples
                    if row["example_kind"] == "specific_example"}
        self.assertEqual(
            (specific["multi_w0"]["group_id"],
             specific["multi_w0"]["measure"],
             specific["multi_w0"]["fraction"],
             specific["multi_w0"]["family_a"],
             specific["multi_w0"]["family_b"],
             specific["multi_w0"]["vote_class"]),
            ("G6", "13", "3/8", "lead", "oh", "conflict"))
        self.assertEqual(specific["multi_w0"]["state"], "none")
        self.assertEqual(specific["multi_w0.25"]["state"], "both")
        self.assertEqual(specific["multi_w1"]["state"], "both")
        self.assertEqual(specific["routed_w1e-6"]["state"], "none")
        self.assertEqual(specific["joint_w0"]["state"], "both")
        for row in examples:
            condition_id = row["condition_id"]
            if condition_id.startswith("multi_"):
                self.assertEqual(row["model_id"], "multi")
                self.assertEqual(row["route_mode"], "none")
            else:
                self.assertIn(condition_id, vw.CONDITION_BY_ID)
        improve = {row["condition_id"]: row for row in examples
                   if row["example_kind"] == "improve_hard_switch_recovered"}
        self.assertNotEqual(improve["routed_w1e-6"]["state"], "both")
        self.assertEqual(improve["multi_w1e-6"]["state"], "both")
        fail = {row["condition_id"]: row for row in examples
                if row["example_kind"] == "fail_stereo_orig"}
        self.assertEqual(fail["orig_w1"]["state"], "both")
        self.assertNotEqual(fail["multi_w1"]["state"], "both")

        # Random click of ordering/count fields in the raw and pinned sources.
        ref_rows = read_csv_rows(vw.SNAPSHOT, DATA)
        self.assertEqual(pf.sha256_bytes((DATA / vw.SNAPSHOT).read_bytes()),
                         wf.STUDY37_SNAPSHOT_SHA256)
        self.assertEqual(len(ref_rows), 1908)
        self.assertEqual(
            (DATA / vw.SNAPSHOT).read_bytes(),
            (ROOT / "local" / "voice-width-37" / "build" /
             vw.SNAPSHOT).read_bytes())
        for name, (digest, nrows, _fields) in wf.STUDY37_RAW_SPECS.items():
            raw = (STUDY37_RAW / name).read_bytes()
            self.assertEqual(pf.sha256_bytes(raw), digest, name)
            self.assertEqual(len(read_csv_rows(name, STUDY37_RAW)), nrows, name)

    def test_build_and_two_recomputes_identical_and_checked(self):
        snapshot_path = DATA / wf.SNAPSHOT
        self.assertTrue(snapshot_path.is_file())
        snapshot_bytes = snapshot_path.read_bytes()
        self.assertEqual(len(snapshot_bytes), EXPECTED_SNAPSHOT_BYTES)
        self.assertEqual(pf.sha256_bytes(snapshot_bytes),
                         EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(
            read_csv_rows(wf.SNAPSHOT, DATA), read_csv_rows(
                wf.SNAPSHOT, AUDIT / "build"))
        for label, folder in (("build", AUDIT / "build"),
                              ("recompute-1", AUDIT / "recompute-1"),
                              ("recompute-2", AUDIT / "recompute-2")):
            path = folder / wf.SNAPSHOT
            self.assertTrue(path.is_file(), label)
            self.assertEqual(path.read_bytes(), snapshot_bytes, label)
            self.assertEqual(len(read_csv_rows(wf.SNAPSHOT, folder)),
                             EXPECTED_ROWS, label)
        for name in wf.RAW_FILES:
            paths = [AUDIT / folder / "raw" / name
                     for folder in ("build", "recompute-1", "recompute-2")]
            for path in paths:
                self.assertTrue(path.is_file(), str(path))
            base = paths[0].read_bytes()
            self.assertEqual(paths[1].read_bytes(), base, name)
            self.assertEqual(paths[2].read_bytes(), base, name)

        model_paths = [AUDIT / "models" / "multi.npz",
                       AUDIT / "recompute-1" / "models" / "multi.npz",
                       AUDIT / "recompute-2" / "models" / "multi.npz"]
        for path in model_paths:
            self.assertTrue(path.is_file(), str(path))
        model_bytes = model_paths[0].read_bytes()
        for path in model_paths[1:]:
            self.assertEqual(path.read_bytes(), model_bytes, str(path))
        with np.load(model_paths[0], allow_pickle=False) as a, \
                np.load(model_paths[1], allow_pickle=False) as b, \
                np.load(model_paths[2], allow_pickle=False) as c:
            self.assertEqual(set(a.files),
                             {"names", "center", "bias", "weights", "thresholds"})
            for key in a.files:
                self.assertTrue(np.array_equal(a[key], b[key]), key)
                self.assertTrue(np.array_equal(a[key], c[key]), key)
            model = {key: np.array(a[key]) for key in a.files}
        sa.validate_model(model)
        model_row = read_csv_rows("models.csv", RAW)[0]
        self.assertEqual(model_row["model_file_sha256"],
                         pf.sha256_bytes(model_bytes))
        self.assertEqual(model_row["weights_sha256"],
                         pf.array_sha256(model["weights"]))

        wf.check(DATA)
        wf.check(AUDIT / "build")
        wf.check(AUDIT / "recompute-1")
        wf.check(AUDIT / "recompute-2")


if __name__ == "__main__":
    unittest.main()
