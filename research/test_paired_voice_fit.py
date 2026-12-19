"""Synthetic and real-archive tests for Study 36 paired_voice_fit."""
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "paired-voice-36"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import paired_voice_fit as pf  # noqa: E402
import listening  # noqa: E402
import mix_choice_coverage as mc  # noqa: E402
import side_ablation as sa  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
MODEL = ROOT / "local" / "voices.npz"
SCRIPT = ROOT / "research" / "paired_voice_fit.py"
DATA = ROOT / "research" / "data"
BUILD_RAW = AUDIT / "build" / "raw"
STUDY34_RAW = ROOT / "local" / "mix-choice-34" / "raw"


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class SyntheticFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARCHIVE.is_file():
            raise unittest.SkipTest(f"Missing archive: {ARCHIVE}")
        _, cls.sounds = listening.load_archive(ARCHIVE)

    def test_generator_alignment_and_paired_features(self):
        side_mask = sa.side_column_mask()
        for seed in pf.TRAIN_SEEDS + (pf.CALIB_SEED,):
            pcm, y, x_stereo, x_mono = pf.synthetic_pair(self.sounds, seed)
            old_x, old_y = pf.voice_study.synthetic(self.sounds, seed)
            self.assertEqual(pcm.shape, (listening.RATE * 40, 2))
            self.assertEqual(pcm.dtype, np.float64)
            self.assertEqual(y.shape, (4000, len(pf.NAMES)))
            self.assertEqual(x_stereo.shape, (4000, pf.FEATURE_DIM))
            self.assertEqual(x_mono.shape, (4000, pf.FEATURE_DIM))
            # Exact per-seed alignment with the Study 05 generator.
            np.testing.assert_array_equal(y, old_y)
            np.testing.assert_array_equal(x_stereo, old_x)
            # Both feature streams are paired to the same PCM and label rows.
            mono = pf.mc.mono_downmix(pcm)
            np.testing.assert_array_equal(mono[:, 0], mono[:, 1])
            np.testing.assert_array_equal(
                x_mono, pf.voice_audio.features(mono, listening.RATE))
            np.testing.assert_array_equal(
                x_stereo, pf.voice_audio.features(pcm, listening.RATE))
            self.assertTrue(np.all(x_mono[:, side_mask] == 0.0))
            self.assertTrue(np.any(x_stereo[:, side_mask] != 0.0))
            self.assertEqual(y.shape[0], x_stereo.shape[0])
            self.assertEqual(y.shape[0], x_mono.shape[0])
            self.assertGreater(int(y.sum()), 0)
            self.assertLessEqual(int(y.max()), 3)

    def test_regularization_equivalence_and_centering(self):
        rng = np.random.default_rng(360)
        x = rng.normal(size=(41, 9))
        y = rng.normal(size=(41, 7))
        params = pf.center_ridge(x, y, 10.0)
        xc = x - x.mean(axis=0)
        yc = y - y.mean(axis=0)
        expected_w = np.linalg.solve(
            xc.T @ xc + 10.0 * np.eye(x.shape[1]), xc.T @ yc)
        np.testing.assert_allclose(params["center"], x.mean(axis=0), rtol=0, atol=1e-14)
        np.testing.assert_allclose(params["bias"], y.mean(axis=0), rtol=0, atol=1e-14)
        np.testing.assert_allclose(params["weights"], expected_w, rtol=1e-12, atol=1e-12)

        # Duplicating an identical input with penalty 20 equals penalty 10 on one input.
        single = pf.center_ridge(x, y, 10.0)
        joint_same = pf.center_ridge(np.vstack([x, x]), np.vstack([y, y]), 20.0)
        np.testing.assert_allclose(joint_same["center"], single["center"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(joint_same["bias"], single["bias"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(joint_same["weights"], single["weights"], rtol=1e-11, atol=1e-11)

        # Equal-weight two-input stacking and per-event scaling equivalence.
        xs = rng.normal(size=(33, pf.FEATURE_DIM))
        xm = rng.normal(size=(33, pf.FEATURE_DIM))
        y1 = rng.integers(0, 2, size=(33, 7)).astype(float)
        y2 = rng.integers(0, 2, size=(33, 7)).astype(float)
        stacked = pf.fit_ridge_model([xs, xm], [y1, y2], 20.0)
        manual = pf.center_ridge(np.vstack([xs, xm]), np.vstack([y1, y2]), 20.0)
        for key in ("center", "bias", "weights"):
            np.testing.assert_allclose(stacked[key], manual[key], rtol=1e-12, atol=1e-12)
        doubled = pf.fit_ridge_model(
            [xs, xm, xs, xm], [y1, y2, y1, y2], 40.0)
        np.testing.assert_allclose(stacked["center"], doubled["center"], rtol=0, atol=1e-13)
        np.testing.assert_allclose(stacked["weights"], doubled["weights"], rtol=1e-11, atol=1e-11)
        with self.assertRaises(ValueError):
            pf.center_ridge(x, y, 0.0)
        with self.assertRaises(ValueError):
            pf.center_ridge(x, y[:-1], 10.0)

    def test_threshold_grid_tie_and_separate_input_calibration(self):
        grid = pf.threshold_grid()
        expected_grid = np.arange(.01, .51, .01)
        np.testing.assert_array_equal(grid, expected_grid)
        self.assertEqual(len(grid), 50)
        self.assertEqual((grid[0], grid[-1]), (expected_grid[0], expected_grid[-1]))

        # Flat quality across thresholds .01-.30: first (smallest) grid value wins.
        scores = np.zeros((120, len(pf.NAMES)))
        scores[50, 0] = 0.305
        y = np.zeros_like(scores)
        y[50, 0] = 1.0
        selected = pf.select_threshold([scores], y, 0)
        self.assertAlmostEqual(selected["threshold"], float(grid[0]), places=15)
        self.assertEqual(selected["grid_evaluated"], 50)
        self.assertEqual(selected["counts"]["hits"], 1)
        self.assertEqual(selected["counts"]["predictions"], 1)
        self.assertEqual(selected["counts"]["references"], 1)
        self.assertEqual(selected["quality"], 1.0)

        # Joint calibration matches each input separately to the same references.
        s1 = np.zeros((120, len(pf.NAMES)))
        s2 = np.zeros((120, len(pf.NAMES)))
        y2 = np.zeros((120, len(pf.NAMES)))
        y2[50, 0] = 1.0
        s1[52, 0] = 0.4   # exactly +2 frames: hit (tolerance inclusive)
        s2[48, 0] = 0.4   # exactly -2 frames: hit
        counts = pf.calibration_counts([s1, s2], y2, 0, .35)
        self.assertEqual(counts, dict(hits=2, predictions=2, references=2))
        # Pooling the two inputs into one prediction list would give only one hit,
        # so the separate per-input matching behaviour is pinned here.
        pooled_pred = list(pf.voice_audio.peaks(s1[:, 0], .35)) + list(
            pf.voice_audio.peaks(s2[:, 0], .35))
        pooled_hits = pf.onsets.matches(pooled_pred, [50], pf.CALIB_TOLERANCE_FRAMES)
        self.assertEqual(pooled_hits, 1)
        one_input = pf.calibration_counts([s1], y2, 0, .35)
        self.assertEqual(one_input, dict(hits=1, predictions=1, references=1))
        # Outside tolerance is not matched on that input.
        s3 = s1.copy()
        s3[52, 0] = 0.0
        s3[53, 0] = 0.4
        counts3 = pf.calibration_counts([s1, s3], y2, 0, .35)
        self.assertEqual(counts3, dict(hits=1, predictions=2, references=2))
        with self.assertRaises(ValueError):
            pf.calibration_counts([], y2, 0, .35)

        # Calibrate all seven families on synthetic arrays; records close.
        scores_all = np.zeros((200, len(pf.NAMES)))
        y_all = np.zeros((200, len(pf.NAMES)))
        for i in range(len(pf.NAMES)):
            scores_all[20 + i * 10, i] = 0.4
            y_all[20 + i * 10, i] = 1.0
        thresholds, records = pf.calibrate_thresholds([scores_all], y_all)
        self.assertEqual(thresholds.shape, (len(pf.NAMES),))
        self.assertEqual(len(records), len(pf.NAMES))
        self.assertTrue(np.isin(thresholds, grid).all())
        for record in records:
            self.assertEqual(record["grid_evaluated"], 50)
            self.assertEqual(record["references"], 1)
            self.assertEqual(record["hits"], 1)
            self.assertEqual(record["predictions"], 1)

        # Mono fitting ignores stereo inputs completely (calibrated only on mono).
        n = 14
        rng = np.random.default_rng(361)
        training = {}
        for seed in pf.TRAIN_SEEDS + (pf.CALIB_SEED,):
            x_orig = rng.normal(size=(n, pf.FEATURE_DIM))
            x_mono = rng.normal(size=(n, pf.FEATURE_DIM))
            labels = np.zeros((n, len(pf.NAMES)))
            for i in range(len(pf.NAMES)):
                labels[(i * 2 + seed) % n, i] = 1.0
            training[seed] = dict(
                x_stereo=x_orig, x_mono=x_mono, y=labels)
        mono_model, mono_records = pf.fit_mono_model(training)
        perturbed = {
            seed: dict(block, x_stereo=block["x_stereo"] + 12345.0)
            for seed, block in training.items()
        }
        mono_model2, mono_records2 = pf.fit_mono_model(perturbed)
        for key in ("center", "bias", "weights", "thresholds"):
            np.testing.assert_array_equal(mono_model[key], mono_model2[key])
        self.assertEqual(mono_records, mono_records2)
        joint_model, _ = pf.fit_joint_model(training)
        joint_perturbed, _ = pf.fit_joint_model(perturbed)
        self.assertFalse(np.array_equal(joint_model["weights"],
                                        joint_perturbed["weights"]))
        self.assertEqual(joint_model["weights"].shape, (pf.FEATURE_DIM, len(pf.NAMES)))
        for model in (mono_model, joint_model):
            self.assertEqual(tuple(str(x) for x in model["names"]), pf.NAMES)
            sa.validate_model(model)

    def test_routing_exact_channel_equality_only(self):
        orig = {"tag": "orig"}
        mono = {"tag": "mono"}
        base = np.linspace(-.5, .5, 100)[:, None] * np.array([[1.0, 1.0]])
        routed = pf.route_model(base, orig, mono)
        self.assertEqual(routed["model_id"], "mono")
        self.assertEqual(routed["model"], mono)
        self.assertEqual(routed["identical_channels"], 1)
        self.assertEqual(routed["mismatched_samples"], 0)
        self.assertEqual(routed["max_abs_channel_diff"], 0.0)

        near = base.copy()
        near[57, 1] += 1e-12
        routed_near = pf.route_model(near, orig, mono)
        self.assertEqual(routed_near["model_id"], "orig")
        self.assertEqual(routed_near["model"], orig)
        self.assertEqual(routed_near["identical_channels"], 0)
        self.assertEqual(routed_near["mismatched_samples"], 1)
        self.assertEqual(routed_near["max_abs_channel_diff"],
                         abs(float(near[57, 1] - base[57, 1])))
        self.assertLess(routed_near["max_abs_channel_diff"], 2e-12)

        near2 = base.copy()
        near2[0, 0] += 1e-15
        self.assertEqual(pf.route_model(near2, orig, mono)["model_id"], "orig")
        stereo = base.copy()
        stereo[:, 1] *= -1
        self.assertEqual(pf.route_model(stereo, orig, mono)["model_id"], "orig")
        # Both silent equal channels still count as identical; equality is exact.
        zeros = np.zeros((8, 2))
        self.assertEqual(pf.route_model(zeros, orig, mono)["model_id"], "mono")
        with self.assertRaises(ValueError):
            pf.route_model(base[:, :1], orig, mono)
        with self.assertRaises(ValueError):
            pf.route_model(np.zeros((0, 2)), orig, mono)


class SnapshotAndCliTests(unittest.TestCase):
    def run_cli(self, *args):
        env = os.environ.copy()
        extra = os.pathsep.join([str(ROOT / "research"), str(TEMP_ROOT / "libs")])
        env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *map(str, args)],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
            env=env)

    def test_snapshot_check_and_pinned_baselines(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Family/micro FP-FN closure: OK", result.stdout)
        self.assertIn("Coverage closure and vote-class split: OK", result.stdout)
        self.assertIn("Scope closure G6+G2: OK", result.stdout)
        self.assertIn("Routed endpoint equality closure: OK", result.stdout)
        self.assertIn("Pinned Study 34/35 baseline endpoints: OK", result.stdout)
        self.assertIn("OK - paired voice fit", result.stdout)
        rows = read_csv_rows(DATA / pf.SNAPSHOT)
        self.assertEqual(len(rows), 384)
        self.assertEqual(tuple(rows[0]), pf.MAIN_FIELDS)
        index = {pf._row_key(r): r for r in rows}
        self.assertEqual(len(index), 384)
        self.assertEqual([pf._row_key(r) for r in rows], pf.expected_main_keys())
        for cid, expected_family in pf.EXPECTED_FAMILY_G6G2.items():
            for family, expected in expected_family.items():
                row = index[("family", cid, "G6+G2", family, "")]
                actual = tuple(int(row[field]) for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions", "tp", "fp", "fn"))
                self.assertEqual(actual, expected)
        for routed, mapped in (("routed_stereo", "orig_stereo"),
                               ("routed_mono", "mono_mono")):
            for scope in ("G6", "G2", "G1", "G6+G2"):
                for family in pf.NAMES:
                    a = index[("family", routed, scope, family, "")]
                    b = index[("family", mapped, scope, family, "")]
                    self.assertEqual(
                        tuple(a[f] for f in pf.METRIC_FIELDS),
                        tuple(b[f] for f in pf.METRIC_FIELDS))
                for vote_filter in pf.VOTE_FILTERS:
                    a = index[("coverage", routed, scope, "", vote_filter)]
                    b = index[("coverage", mapped, scope, "", vote_filter)]
                    self.assertEqual(
                        tuple(a[f] for f in pf.COVERAGE_FIELDS),
                        tuple(b[f] for f in pf.COVERAGE_FIELDS))
        # The routed mono endpoint is the mono-specialist on mono, not the frozen model.
        self.assertEqual(index[("micro", "routed_mono", "G6+G2", "", "")]["tp"],
                         index[("micro", "mono_mono", "G6+G2", "", "")]["tp"])
        self.assertNotEqual(index[("micro", "routed_mono", "G6+G2", "", "")]["tp"],
                            index[("micro", "orig_mono", "G6+G2", "", "")]["tp"])

    def test_check_rejects_tampered_snapshot(self):
        base = read_csv_rows(DATA / pf.SNAPSHOT)
        with temp_audit_dir("test-tamper-") as tmp:
            root = Path(tmp)

            def attempt(mutator):
                rows = [dict(row) for row in base]
                mutator(rows)
                pf.write_csv(root / pf.SNAPSHOT, rows)
                with self.assertRaises(ValueError):
                    pf.check(root)

            def find(rows, row_type, cid, scope, family="", vote_class=""):
                return next(
                    r for r in rows
                    if r["row_type"] == row_type and r["condition_id"] == cid
                    and r["scope_id"] == scope and r["family"] == family
                    and r["vote_class"] == vote_class)

            attempt(lambda rows: rows.pop())
            attempt(lambda rows: rows[0].update(condition_order="99"))
            attempt(lambda rows: rows[0].update(label_zh="wrong"))
            attempt(lambda rows: rows[0].update(charts="wrong"))
            attempt(lambda rows: find(
                rows, "family", "orig_stereo", "G6+G2", "bass").update(fp="22"))
            # Closure passes but pinned baseline fails.
            def pinned_fail(rows):
                row = find(rows, "family", "orig_stereo", "G6+G2", "bass")
                row["predictions"] = str(int(row["predictions"]) + 1)
                row["fp"] = str(int(row["fp"]) + 1)
            attempt(pinned_fail)
            attempt(lambda rows: find(
                rows, "family", "orig_stereo", "G6+G2", "piano").update(precision="0.9"))
            attempt(lambda rows: find(
                rows, "micro", "orig_stereo", "G6+G2").update(tp="2383"))
            # Micro closure failure while family rows stay intact.
            def micro_break(rows):
                row = find(rows, "micro", "orig_stereo", "G6+G2")
                tp = int(row["tp"]) - 1
                row["tp"] = str(tp)
                row["fn"] = str(int(row["fn"]) + 1)
                row["recall"] = str(pf.ratio(tp, int(row["reference_onsets"])))
                row["f1"] = str(pf.ratio(
                    2 * tp, 2 * tp + int(row["fp"]) + int(row["fn"])))
            attempt(micro_break)
            attempt(lambda rows: find(
                rows, "coverage", "orig_stereo", "G6+G2",
                vote_class="consistent").update(only_one_background="103"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_stereo", "G6", "",
                vote_class="conflict").update(only_one_selected="0"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_stereo", "G6+G2",
                vote_class="all").update(both_rate="0.9"))
            # Scope closure failure: adjust G6+G2 counts keeping denominator and pinned? pinned also fails.
            def scope_break(rows):
                row = find(rows, "coverage", "orig_stereo", "G6+G2", vote_class="all")
                row["both_detected"] = str(int(row["both_detected"]) - 1)
                row["only_one"] = str(int(row["only_one"]) + 1)
                row["both_rate"] = str(pf.ratio(
                    int(row["both_detected"]), int(row["pairs"])))
                row["only_one_rate"] = str(pf.ratio(
                    int(row["only_one"]), int(row["pairs"])))
            attempt(scope_break)
            # Routed row diverges from mapped condition while closure remains valid.
            def routed_break(rows):
                row = find(rows, "family", "routed_mono", "G6+G2", "lead")
                tp = int(row["tp"]) + 1
                fn = int(row["fn"]) - 1
                row["tp"] = str(tp)
                row["fn"] = str(fn)
                row["precision"] = str(pf.ratio(tp, int(row["predictions"])))
                row["recall"] = str(pf.ratio(tp, int(row["reference_onsets"])))
                row["f1"] = str(pf.ratio(
                    2 * tp, 2 * tp + int(row["fp"]) + fn))
            attempt(routed_break)

    @unittest.skipUnless(MODEL.is_file(), "Original trained model required")
    def test_cli_output_protection(self):
        snapshot = DATA / pf.SNAPSHOT
        before = snapshot.read_bytes()
        model_before = MODEL.read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / pf.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", existing,
                "--raw-out", tmp / "raw-unused", "--model-dir", tmp / "models-unused")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            self.assertFalse((tmp / "raw-unused").exists())
            self.assertFalse((tmp / "models-unused").exists())

            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "predictions.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", fresh,
                "--raw-out", raw_existing, "--model-dir", tmp / "models-unused2")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertFalse((tmp / "models-unused2").exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["predictions.csv"])

            model_existing = tmp / "models-existing"
            model_existing.mkdir()
            model_sentinel = model_existing / "mono.npz"
            model_sentinel.write_bytes(b"KEEP-MODEL")
            fresh2, raw2 = tmp / "fresh2", tmp / "raw2"
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", fresh2,
                "--raw-out", raw2, "--model-dir", model_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh2.exists())
            self.assertFalse(raw2.exists())
            self.assertEqual(model_sentinel.read_bytes(), b"KEEP-MODEL")
            self.assertEqual([p.name for p in model_existing.iterdir()],
                             ["mono.npz"])

            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", DATA,
                "--raw-out", tmp / "raw-unused3", "--model-dir", tmp / "models-unused3")
            self.assertNotEqual(result.returncode, 0)
            nested = DATA / "paired-voice-protect-test"
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", nested,
                "--raw-out", tmp / "raw-unused4", "--model-dir", tmp / "models-unused4")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(nested.exists())
            for protected in (ROOT / "local" / "mix-choice-34",
                              ROOT / "local" / "side-ablation-35"):
                result = self.run_cli(
                    "--first-time", ARCHIVE, "--out", protected / "paired-voice-test")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((protected / "paired-voice-test").exists())
        self.assertEqual(before, snapshot.read_bytes())
        self.assertEqual(model_before, MODEL.read_bytes())
        self.assertEqual(pf.sha256_bytes(model_before), mc.MODEL_SHA256)


class RealRecomputeTests(unittest.TestCase):
    def run_cli(self, *args):
        env = os.environ.copy()
        extra = os.pathsep.join([str(ROOT / "research"), str(TEMP_ROOT / "libs")])
        env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *map(str, args)],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
            env=env)

    @unittest.skipUnless(ARCHIVE.is_file(), "First Time archive required")
    def test_repeated_real_recompute_arrays_csv_and_raw_closure(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        self.assertTrue(MODEL.is_file(), MODEL)
        with temp_audit_dir("test-recompute-") as tmp:
            tmp = Path(tmp)
            out1, raw1, models1 = tmp / "out1", tmp / "raw1", tmp / "models1"
            out2, raw2, models2 = tmp / "out2", tmp / "raw2", tmp / "models2"
            first = self.run_cli(
                "--first-time", ARCHIVE, "--out", out1,
                "--raw-out", raw1, "--model-dir", models1)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            self.assertIn("Matches snapshot bytes: paired_voice_fit.csv", first.stdout)
            second = self.run_cli(
                "--first-time", ARCHIVE, "--out", out2,
                "--raw-out", raw2, "--model-dir", models2)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            self.assertIn("Matches snapshot bytes: paired_voice_fit.csv", second.stdout)

            snapshot = (DATA / pf.SNAPSHOT).read_bytes()
            self.assertEqual((out1 / pf.SNAPSHOT).read_bytes(), snapshot)
            self.assertEqual((out2 / pf.SNAPSHOT).read_bytes(), snapshot)
            for name in pf.RAW_FILES:
                data1 = (raw1 / name).read_bytes()
                data2 = (raw2 / name).read_bytes()
                self.assertEqual(data1, data2, name)
            model_files = {}
            for name in ("mono.npz", "joint.npz"):
                bytes1 = (models1 / name).read_bytes()
                bytes2 = (models2 / name).read_bytes()
                self.assertEqual(bytes1, bytes2, name)
                with np.load(models1 / name, allow_pickle=False) as a, \
                        np.load(models2 / name, allow_pickle=False) as b:
                    self.assertEqual(set(a.files), set(b.files))
                    self.assertEqual(set(a.files),
                                     {"names", "center", "bias", "weights", "thresholds"})
                    model = {}
                    for key in a.files:
                        self.assertTrue(np.array_equal(a[key], b[key]), (name, key))
                        model[key] = np.array(a[key])
                    self.assertEqual(tuple(str(x) for x in model["names"]), pf.NAMES)
                    sa.validate_model(model)
                    model_files[name] = (model, bytes1)
                if (AUDIT / "models" / name).is_file():
                    with np.load(AUDIT / "models" / name, allow_pickle=False) as build:
                        for key in build.files:
                            self.assertTrue(np.array_equal(
                                build[key], model_files[name][0][key]), (name, key))
                    self.assertEqual((AUDIT / "models" / name).read_bytes(), bytes1)

            # Raw detail counts and headers.
            expected_counts = {
                "training_seeds.csv": 10, "models.csv": 3, "thresholds.csv": 21,
                "pcm_hashes.csv": 3, "routing.csv": 6, "gate_summary.csv": 18,
                "family_matching.csv": 126, "matched_onsets.csv": 26958,
                "predictions.csv": None, "pairs.csv": 23130,
                "pairs_wide.csv": 3855, "family_metrics.csv": 168,
                "micro_metrics.csv": 24, "coverage_summary.csv": 96,
                "paired_transitions.csv": 720,
                "paired_transitions_consistent_side.csv": 320,
                "examples.csv": 13, "baseline_alignment.csv": 12,
            }
            headers = {
                "training_seeds.csv": pf.TRAINING_SEED_FIELDS,
                "models.csv": pf.MODEL_FIELDS,
                "thresholds.csv": pf.THRESHOLD_FIELDS,
                "pcm_hashes.csv": pf.PCM_FIELDS,
                "routing.csv": pf.ROUTING_FIELDS,
                "gate_summary.csv": pf.GATE_FIELDS,
                "family_matching.csv": pf.FAMILY_MATCH_FIELDS,
                "matched_onsets.csv": pf.ONSET_FIELDS,
                "predictions.csv": pf.PREDICTION_FIELDS,
                "pairs.csv": pf.PAIR_LONG_FIELDS,
                "pairs_wide.csv": pf.PAIR_WIDE_FIELDS,
                "family_metrics.csv": pf.FAMILY_SUMMARY_FIELDS,
                "micro_metrics.csv": pf.MICRO_FIELDS,
                "coverage_summary.csv": pf.COVERAGE_SUMMARY_FIELDS,
                "paired_transitions.csv": pf.TRANSITION_FIELDS,
                "paired_transitions_consistent_side.csv":
                    pf.TRANSITION_CONSISTENT_FIELDS,
                "examples.csv": pf.EXAMPLE_FIELDS,
                "baseline_alignment.csv": pf.ALIGNMENT_FIELDS,
            }
            raw = {}
            for name in pf.RAW_FILES:
                rows = read_csv_rows(raw1 / name)
                raw[name] = rows
                self.assertEqual(tuple(rows[0]), headers[name], name)
                if expected_counts[name] is not None:
                    self.assertEqual(len(rows), expected_counts[name], name)
            self.assertEqual(tuple(raw["pairs_wide.csv"][0]), pf.PAIR_WIDE_FIELDS)

            # Training seeds and paired inputs.
            seed_rows = raw["training_seeds.csv"]
            self.assertEqual({(r["seed"], r["role"], r["input"]) for r in seed_rows},
                             {(str(s), "train" if s in pf.TRAIN_SEEDS else "calibration",
                               inp)
                              for s in pf.TRAIN_SEEDS + (pf.CALIB_SEED,)
                              for inp in ("stereo", "mono")})
            for seed in pf.TRAIN_SEEDS + (pf.CALIB_SEED,):
                pair_rows = [r for r in seed_rows if r["seed"] == str(seed)]
                self.assertEqual(len(pair_rows), 2)
                self.assertEqual(len({r["pcm_sha256"] for r in pair_rows}), 1)
                self.assertEqual(len({r["labels_sha256"] for r in pair_rows}), 1)
                self.assertEqual(len({r["label_counts"] for r in pair_rows}), 1)
                for row in pair_rows:
                    self.assertEqual(row["frames"], "4000")
                    self.assertEqual(row["feature_dim"], str(pf.FEATURE_DIM))
            seed15 = next(r for r in seed_rows
                          if r["seed"] == "15" and r["input"] == "stereo")
            self.assertEqual(
                seed15["pcm_sha256"],
                "9d7be9e86c9196f278c58cd4a932f05edd296396c31074411487240aff7fc557")
            self.assertEqual(
                seed15["labels_sha256"],
                "1e65a84b12afabe182aadc5c2d48a26675aafe5e8334feadb5e5881db379cdf1")

            # Model metadata, hashes and frozen baseline.
            model_rows = {r["model_id"]: r for r in raw["models.csv"]}
            self.assertEqual(set(model_rows), {"orig", "mono", "joint"})
            self.assertEqual(model_rows["orig"]["frozen_baseline"], "1")
            self.assertEqual(model_rows["orig"]["model_file_sha256"], mc.MODEL_SHA256)
            self.assertEqual(model_rows["mono"]["ridge_lambda"], "10")
            self.assertEqual(model_rows["mono"]["train_rows"], "16000")
            self.assertEqual(model_rows["joint"]["ridge_lambda"], "20")
            self.assertEqual(model_rows["joint"]["train_rows"], "32000")
            for model_id in ("mono", "joint"):
                row = model_rows[model_id]
                self.assertEqual(row["calibration_seed"], "15")
                self.assertEqual(row["train_seeds"], "11|12|13|14")
                self.assertEqual(row["frozen_baseline"], "0")
                model, model_bytes = model_files[f"{model_id}.npz"]
                self.assertEqual(row["model_file_sha256"],
                                 hashlib.sha256(model_bytes).hexdigest())
                self.assertEqual(row["model_file_bytes"], str(len(model_bytes)))
                self.assertEqual(row["weights_sha256"], pf.array_sha256(model["weights"]))
                self.assertEqual(row["center_sha256"], pf.array_sha256(model["center"]))
                self.assertEqual(row["bias_sha256"], pf.array_sha256(model["bias"]))
                self.assertEqual(row["thresholds_sha256"],
                                 pf.array_sha256(model["thresholds"]))

            # Threshold grid, frozen baseline thresholds and calibration accounting.
            thresholds = raw["thresholds.csv"]
            with np.load(MODEL, allow_pickle=False) as orig_archive:
                orig_model = {key: np.array(orig_archive[key])
                              for key in orig_archive.files}
            grid = pf.threshold_grid()
            for i, family in enumerate(pf.NAMES):
                orig_row = next(r for r in thresholds
                                if r["model_id"] == "orig" and r["family"] == family)
                self.assertAlmostEqual(
                    float(orig_row["threshold"]),
                    float(orig_model["thresholds"][i]), places=11)
                self.assertEqual(orig_row["calibration_hits"], "")
                mono_row = next(r for r in thresholds
                                if r["model_id"] == "mono" and r["family"] == family)
                joint_row = next(r for r in thresholds
                                 if r["model_id"] == "joint" and r["family"] == family)
                for row in (mono_row, joint_row):
                    threshold = float(row["threshold"])
                    self.assertTrue(np.min(np.abs(grid - threshold)) < 1e-9)
                    hits, preds, refs = (int(row["calibration_hits"]),
                                         int(row["calibration_predictions"]),
                                         int(row["calibration_references"]))
                    self.assertLessEqual(hits, min(preds, refs))
                    self.assertEqual(
                        row["calibration_f1"],
                        "" if preds + refs == 0 else str(pf.ratio(2 * hits, preds + refs)))
                self.assertEqual(mono_row["calibration_inputs"], "synthetic mono seed15")
                self.assertIn("per-input", joint_row["calibration_inputs"])
                self.assertEqual(int(joint_row["calibration_references"]),
                                 2 * int(mono_row["calibration_references"]))
                self.assertEqual(int(mono_row["calibration_references"]),
                                 int(seed15["label_counts"].split(
                                     f"{family}:")[1].split("|")[0]))

            # PCM, routing and gate diagnostics.
            for row in raw["pcm_hashes.csv"]:
                self.assertEqual(row["pcm_sha256"],
                                 mc.EXPECTED_PCM_SHA256[row["group_id"]])
                self.assertEqual((row["matches_study29"], row["matches_study34"]),
                                 ("1", "1"))
            routing = raw["routing.csv"]
            for row in routing:
                if row["input"] == "mono":
                    self.assertEqual(row["identical_channels"], "1")
                    self.assertEqual(row["mismatched_samples"], "0")
                    self.assertEqual(row["selected_model"], "mono")
                    self.assertEqual(row["routed_condition"], "mono_mono")
                    self.assertEqual(row["max_abs_channel_diff"], "0")
                else:
                    self.assertEqual(row["identical_channels"], "0")
                    self.assertGreater(int(row["mismatched_samples"]), 0)
                    self.assertEqual(row["selected_model"], "orig")
                    self.assertEqual(row["routed_condition"], "orig_stereo")
                    self.assertGreater(float(row["max_abs_channel_diff"]), 0.0)
                self.assertEqual(row["routed_condition"],
                                 row["endpoint_expected_condition"])
                self.assertEqual(row["route_rule"], "exact_equal_mono_else_orig")
            for row in raw["gate_summary.csv"]:
                self.assertEqual(int(row["threshold_peak_candidates"])
                                 - int(row["hat_removed"])
                                 - int(row["nonempty_gate_removed"]),
                                 int(row["predictions"]))
                self.assertEqual(row["closure_ok"], "1")
                self.assertEqual(row["empty_feature_frames"], "0")
                self.assertEqual(row["nonempty_feature_frames"], "9600")
                self.assertEqual(row["hat_gate_available"], "0")
                self.assertEqual(row["hat_removed"], "0")

            # Family matching / onsets / predictions closure and baseline totals.
            matching = raw["family_matching.csv"]
            for row in matching:
                refs = int(row["reference_onsets"])
                preds = int(row["predictions"])
                self.assertEqual(refs, int(row["reference_playable_onsets"])
                                 + int(row["reference_background_onsets"]))
                self.assertEqual(refs, int(row["matched"])
                                 + int(row["unmatched_reference"]))
                self.assertEqual(preds, int(row["matched"])
                                 + int(row["unmatched_prediction"]))
            for cid, expected_matched in (("orig_stereo", 3653), ("orig_mono", 1274)):
                self.assertEqual(
                    sum(int(r["matched"]) for r in matching if r["condition"] == cid),
                    expected_matched)
            self.assertEqual(
                sum(int(r["predictions"]) for r in matching
                    if r["condition"] == "orig_stereo"), 4483)
            self.assertEqual(
                sum(int(r["predictions"]) for r in matching
                    if r["condition"] == "orig_mono"), 2649)

            onsets = raw["matched_onsets.csv"]
            for row in onsets:
                if row["matched"] == "1":
                    self.assertLessEqual(int(row["abs_deviation_units"]),
                                         pf.mc.TOLERANCE_MS * pf.mc.MS_UNITS)
                    self.assertNotEqual(row["pred_time_ms"], "")
                else:
                    self.assertEqual(row["pred_time_ms"], "")
                    self.assertEqual(row["abs_deviation_units"], "")
            for condition in pf.EVAL_CONDITION_IDS:
                for group_id in pf.GROUP_ORDER:
                    fam_rows = [r for r in matching
                                if r["condition"] == condition and r["group_id"] == group_id]
                    onset_rows = [r for r in onsets
                                  if r["condition"] == condition and r["group_id"] == group_id]
                    self.assertEqual(len(onset_rows),
                                     sum(int(r["reference_onsets"]) for r in fam_rows))
                    self.assertEqual(
                        sum(1 for r in onset_rows if r["matched"] == "1"),
                        sum(int(r["matched"]) for r in fam_rows))
                    self.assertEqual(
                        sum(int(r["matched"]) for r in onset_rows),
                        sum(int(r["matched"]) for r in fam_rows))
                    self.assertEqual(
                        sum(int(r["abs_deviation_units"]) for r in onset_rows
                            if r["matched"] == "1"),
                        sum(int(r["total_abs_deviation_units"]) for r in fam_rows))
            predictions = raw["predictions.csv"]
            self.assertEqual(len(predictions),
                             sum(int(r["predictions"]) for r in matching))
            self.assertEqual(
                sum(1 for r in predictions if r["matched"] == "1"),
                sum(int(r["matched"]) for r in matching))
            for condition in pf.EVAL_CONDITION_IDS:
                for group_id in pf.GROUP_ORDER:
                    fam_rows = [r for r in matching
                                if r["condition"] == condition and r["group_id"] == group_id]
                    pred_rows = [r for r in predictions
                                 if r["condition"] == condition and r["group_id"] == group_id]
                    self.assertEqual(len(pred_rows),
                                     sum(int(r["predictions"]) for r in fam_rows))

            # Raw summary tables close and match the snapshot (including routed copies).
            snapshot = read_csv_rows(out1 / pf.SNAPSHOT)
            snap_index = {pf._row_key(r): r for r in snapshot}
            family_metrics = raw["family_metrics.csv"]
            micro_metrics = raw["micro_metrics.csv"]
            coverage_summary = raw["coverage_summary.csv"]
            self.assertEqual(len(family_metrics), 168)
            self.assertEqual(len(micro_metrics), 24)
            self.assertEqual(len(coverage_summary), 96)
            fam_match = {}
            for row in matching:
                key = (row["condition"], row["group_id"], row["family"])
                fam_match[key] = row
            scope_groups = {s["scope_id"]: s["groups"] for s in pf.SCOPES}
            for row in family_metrics:
                cid, sid = row["condition_id"], row["scope_id"]
                subset = [fam_match[(cid, g, row["family"])]
                          for g in scope_groups[sid]]
                for field_out, field_in in (
                        ("reference_onsets", "reference_onsets"),
                        ("reference_playable_onsets", "reference_playable_onsets"),
                        ("reference_background_onsets", "reference_background_onsets"),
                        ("predictions", "predictions"), ("tp", "matched"),
                        ("fp", "unmatched_prediction"),
                        ("fn", "unmatched_reference")):
                    self.assertEqual(int(row[field_out]),
                                     sum(int(r[field_in]) for r in subset))
                snap = snap_index[("family", cid, sid, row["family"], "")]
                for field in (*pf.METRIC_FIELDS,):
                    self.assertEqual(str(snap[field]), str(row[field]))
            micro_index = {(r["condition_id"], r["scope_id"]): r for r in micro_metrics}
            for cid in pf.EVAL_CONDITION_IDS:
                for sid in scope_groups:
                    fam_rows = [r for r in family_metrics
                                if r["condition_id"] == cid and r["scope_id"] == sid]
                    micro = micro_index[(cid, sid)]
                    for field in ("reference_onsets", "predictions", "tp", "fp", "fn"):
                        self.assertEqual(int(micro[field]),
                                         sum(int(r[field]) for r in fam_rows))
                    snap = snap_index[("micro", cid, sid, "", "")]
                    for field in pf.METRIC_FIELDS:
                        self.assertEqual(str(snap[field]), str(micro[field]))

            # Pair table aggregates to coverage summary and snapshot.
            pairs_long = raw["pairs.csv"]
            pairs_wide = raw["pairs_wide.csv"]
            self.assertEqual(len(pairs_long), 23130)
            self.assertEqual(len(pairs_wide), 3855)
            cov_index = {(r["condition_id"], r["scope_id"], r["vote_class"]): r
                         for r in coverage_summary}
            for condition in pf.EVAL_CONDITIONS:
                cid = condition["condition_id"]
                for scope in pf.SCOPES:
                    sid = scope["scope_id"]
                    subset = [r for r in pairs_long
                              if r["condition"] == cid and r["group_id"] in scope["groups"]]
                    for vote_filter in pf.VOTE_FILTERS:
                        part = subset if vote_filter == "all" else [
                            r for r in subset if r["vote_class"] == vote_filter]
                        counts = Counter(r["coverage"] for r in part)
                        row = cov_index[(cid, sid, vote_filter)]
                        self.assertEqual(int(row["pairs"]), len(part))
                        self.assertEqual(int(row["both_detected"]), counts["both"])
                        self.assertEqual(int(row["only_one"]), counts["only_one"])
                        self.assertEqual(int(row["none_detected"]), counts["none"])
                        snap = snap_index[("coverage", cid, sid, "", vote_filter)]
                        for field in pf.COVERAGE_FIELDS:
                            self.assertEqual(str(snap[field]), str(row[field]))
                        if vote_filter == "consistent":
                            roles = Counter(r["only_role"] for r in part
                                            if r["coverage"] == "only_one")
                            self.assertEqual(int(row["only_one_selected"]),
                                             roles["selected"])
                            self.assertEqual(int(row["only_one_background"]),
                                             roles["background"])
            for routed, mapped in (("routed_stereo", "orig_stereo"),
                                   ("routed_mono", "mono_mono")):
                for scope in pf.SCOPES:
                    sid = scope["scope_id"]
                    for family in pf.NAMES:
                        a = snap_index[("family", routed, sid, family, "")]
                        b = snap_index[("family", mapped, sid, family, "")]
                        for field in pf.METRIC_FIELDS:
                            self.assertEqual(a[field], b[field])
                    for vote_filter in pf.VOTE_FILTERS:
                        a = snap_index[("coverage", routed, sid, "", vote_filter)]
                        b = snap_index[("coverage", mapped, sid, "", vote_filter)]
                        for field in pf.COVERAGE_FIELDS:
                            self.assertEqual(a[field], b[field])
            wide_by_key = {(r["group_id"], str(r["measure"]), r["fraction"],
                            r["family_a"], r["family_b"]): r for r in pairs_wide}
            for row in pairs_long:
                key = (row["group_id"], str(row["measure"]), row["fraction"],
                       row["family_a"], row["family_b"])
                wide = wide_by_key[key]
                for suffix in pf.STATE_SUFFIXES:
                    self.assertEqual(
                        str(wide[f"{row['condition']}_{suffix}"]), str(row[suffix]))
            transitions = raw["paired_transitions.csv"]
            cons_transitions = raw["paired_transitions_consistent_side.csv"]
            for comparison in pf.COMPARISONS:
                cmp_id = comparison["comparison_id"]
                for scope in pf.SCOPES:
                    sid = scope["scope_id"]
                    for vote_filter in pf.VOTE_FILTERS:
                        rows = [r for r in transitions
                                if r["comparison_id"] == cmp_id
                                and r["scope_id"] == sid
                                and r["vote_class"] == vote_filter]
                        self.assertEqual(len(rows), 9)
                        expected = cov_index[(comparison["from_condition"], sid,
                                              vote_filter)]["pairs"]
                        self.assertEqual(sum(int(r["pairs"]) for r in rows),
                                         int(expected))
                    cons_rows = [r for r in cons_transitions
                                 if r["comparison_id"] == cmp_id
                                 and r["scope_id"] == sid]
                    self.assertEqual(len(cons_rows), 16)
                    self.assertEqual(
                        sum(int(r["pairs"]) for r in cons_rows),
                        int(cov_index[(comparison["from_condition"], sid,
                                       "consistent")]["pairs"]))

            # Baseline alignment, examples and snapshot check.
            alignment = {r["check_id"]: r for r in raw["baseline_alignment.csv"]}
            self.assertEqual(set(alignment), {
                "study34_pinned_files", "study35_snapshot_hash", "pair_collection",
                "pcm_hashes", "predictions", "family_matching", "matched_onsets",
                "pair_states", "coverage_snapshot", "snapshot35_endpoints",
                "voice_audio_direct", "baseline_model_hash",
            })
            for row in alignment.values():
                self.assertEqual(row["mismatches"], "0")
                self.assertEqual(row["result"], "match")
            expected_alignment = {
                "predictions": 7132, "matched_onsets": 8986,
                "family_matching": 42, "pair_states": 7710,
                "coverage_snapshot": 32, "snapshot35_endpoints": 88,
                "pair_collection": 3855, "pcm_hashes": 3,
                "voice_audio_direct": 6, "study34_pinned_files": 7,
                "study35_snapshot_hash": 1, "baseline_model_hash": 1,
            }
            for key, value in expected_alignment.items():
                self.assertEqual(int(alignment[key]["items_compared"]), value)

            examples = raw["examples.csv"]
            kinds = [r["example_kind"] for r in examples]
            self.assertEqual(kinds[0], "specific_example")
            for kind in (
                    "fail_stereo_only_background", "fail_stereo_none",
                    "fail_stereo_both_to_mono_none",
                    "fail_mono_only_selected_background_loss",
                    "fail_stereo_both_to_mono_only_background",
                    "fail_background_to_selected_shift",
                    "improve_mono_specialist_both",
                    "improve_mono_specialist_conflict_both",
                    "improve_joint_mono_both", "degrade_stereo_cost_joint",
                    "degrade_stereo_cost_mono_specialist",
                    "degrade_joint_mono_vs_specialist"):
                self.assertIn(kind, kinds)
            base34_examples = read_csv_rows(STUDY34_RAW / "examples.csv")
            for ours, base in zip(examples[1:7], base34_examples[1:]):
                self.assertEqual(
                    (ours["group_id"], str(ours["measure"]), ours["fraction"],
                     ours["family_a"], ours["family_b"]),
                    (base["group_id"], str(base["measure"]), base["fraction"],
                     base["family_a"], base["family_b"]))
            for row in examples:
                key = (row["group_id"], str(row["measure"]), row["fraction"],
                       row["family_a"], row["family_b"])
                wide = wide_by_key[key]
                for cid in pf.EVAL_CONDITION_IDS:
                    for suffix in pf.STATE_SUFFIXES:
                        self.assertEqual(row[f"{cid}_{suffix}"],
                                         str(wide[f"{cid}_{suffix}"]))
            self.assertIn("Matches snapshot bytes: paired_voice_fit.csv", first.stdout)
            pf.check(out1)


if __name__ == "__main__":
    unittest.main()
