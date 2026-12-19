"""Unit, snapshot, protection and retained-artifact tests for Study 37."""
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
AUDIT = ROOT / "local" / "voice-width-37"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import voice_width as vw  # noqa: E402
import mix_choice_coverage as mc  # noqa: E402
import paired_voice_fit as pf  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
MODEL = ROOT / "local" / "voices.npz"
SCRIPT = ROOT / "research" / "voice_width.py"
DATA = ROOT / "research" / "data"
RAW = AUDIT / "build" / "raw"
STUDY36_RAW = ROOT / "local" / "paired-voice-36" / "build" / "raw"
EXPECTED_SNAPSHOT_SHA256 = (
    "ea63ad6bcb3b8838c9dddb2b88e9fb0258eacdfd0570eaa12cfbf833f463e771")


def read_csv_rows(path, root=None):
    target = Path(root) / path if root is not None else Path(path)
    with target.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class WidthInputTests(unittest.TestCase):
    def test_width_construction_mid_invariance_side_scaling_and_no_clip(self):
        window = np.array([
            [.25, -.5], [1.5, 2.0], [.0, .0], [3.25, 3.25],
            [-4.0, 1.0], [.125, .375],
        ], dtype=np.float64)
        mid = (window[:, 0] + window[:, 1]) / 2.0
        side = (window[:, 0] - window[:, 1]) / 2.0
        for spec in vw.INPUT_SPECS:
            if spec["input_kind"] != "width":
                continue
            pcm, info = vw.construct_input(window, spec)
            self.assertEqual(pcm.shape, window.shape)
            self.assertEqual(pcm.dtype, np.float64)
            self.assertTrue(pcm.flags.c_contiguous)
            width = spec["width"]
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
            diagnostics = vw.measure_input(window, pcm, spec)
            self.assertLessEqual(diagnostics["max_abs_mid_error"], 1e-12)
            self.assertLessEqual(diagnostics["max_abs_side_error"], 1e-12)
            self.assertAlmostEqual(
                diagnostics["actual_ratio"], diagnostics["nominal_ratio"],
                delta=1e-12)
            # Values above 1 survive unchanged: no clipping or normalisation.
            self.assertGreater(diagnostics["peak_abs_input"], 1.0)
            self.assertEqual(info["perturb_changed_samples"], "")
            if width == 0.0:
                self.assertEqual(diagnostics["actual_ratio"], 0.0)
            if width == 1.0:
                self.assertEqual(diagnostics["max_abs_mid_error"], 0.0)
                self.assertEqual(diagnostics["max_abs_side_error"], 0.0)

    def test_width_endpoints_use_downmix_and_original_directly(self):
        # M +/- S does not round-trip 1e16 + 1.0, so exact equality proves
        # w=1 feeds the original PCM directly rather than reconstructing it.
        window = np.array(
            [[1e16, 1.0], [.1, -.2]], dtype=np.float64)
        pcm0, _ = vw.construct_input(window, vw.INPUT_BY_ID["w0"])
        np.testing.assert_array_equal(pcm0, mc.mono_downmix(window))
        self.assertEqual(pcm0[0, 0], pcm0[0, 1])
        pcm1, _ = vw.construct_input(window, vw.INPUT_BY_ID["w1"])
        np.testing.assert_array_equal(pcm1, window)
        self.assertEqual(
            pcm1.astype("<f8").tobytes(), window.astype("<f8").tobytes())
        for bad in (
                np.zeros((4, 2), dtype=np.float32),
                np.zeros((4,), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((4, 3), dtype=np.float64)):
            with self.assertRaises(ValueError):
                vw.construct_input(bad, vw.INPUT_BY_ID["w0"])
            with self.assertRaises(ValueError):
                vw.construct_input(bad, vw.INPUT_BY_ID["perturb"])

    def test_single_sample_perturb_control(self):
        window = np.array(
            [[.25, -.5], [.5, .25], [-.125, .75], [.0, .0]], dtype=np.float64)
        baseline = mc.mono_downmix(window)
        pcm, info = vw.construct_input(window, vw.INPUT_BY_ID["perturb"])
        diff = pcm - baseline
        changed = np.argwhere(diff != 0)
        self.assertEqual(changed.tolist(), [[0, 1]])
        self.assertEqual(info["perturb_changed_samples"], 1)
        self.assertEqual(info["changed_sample_location"], "frame0,right")
        np.testing.assert_array_equal(pcm[:1, 0], baseline[:1, 0])
        np.testing.assert_array_equal(pcm[:, 1][1:], baseline[:, 1][1:])
        delta = pcm[0, 1] - baseline[0, 1]
        self.assertGreater(delta, 0.0)
        self.assertLessEqual(abs(delta - 1e-12), 2e-15)
        self.assertAlmostEqual(info["first_right_sample_delta"], delta,
                               delta=1e-18)
        self.assertAlmostEqual(info["max_abs_sample_change"], abs(delta),
                               delta=1e-18)
        diagnostics = vw.measure_input(window, pcm, vw.INPUT_BY_ID["perturb"])
        self.assertAlmostEqual(
            diagnostics["max_abs_mid_error"], abs(delta) / 2.0, delta=1e-15)
        self.assertAlmostEqual(
            diagnostics["max_abs_side_error"], abs(delta) / 2.0, delta=1e-15)
        self.assertLessEqual(diagnostics["max_abs_mid_error"], 1e-12)
        self.assertLessEqual(diagnostics["max_abs_side_error"], 1e-12)
        self.assertLessEqual(diagnostics["actual_ratio"], 1e-11)
        self.assertEqual(diagnostics["nominal_ratio"], 0.0)
        self.assertAlmostEqual(
            diagnostics["max_abs_channel_diff"], abs(delta), delta=1e-18)
        base_route = pf.route_model(baseline, {"tag": "orig"}, {"tag": "mono"})
        near_route = pf.route_model(pcm, {"tag": "orig"}, {"tag": "mono"})
        self.assertEqual(base_route["model_id"], "mono")
        self.assertEqual(base_route["mismatched_samples"], 0)
        self.assertEqual(near_route["model_id"], "orig")
        self.assertEqual(near_route["mismatched_samples"], 1)
        self.assertEqual(near_route["identical_channels"], 0)
        self.assertLessEqual(near_route["max_abs_channel_diff"], 2e-12)

    def test_fixed_specs_and_condition_table(self):
        self.assertEqual(
            vw.INPUT_IDS,
            ("w0", "w1e-6", "w0.01", "w0.1", "w0.25", "w0.5", "w0.75",
             "w1", "perturb"))
        self.assertEqual(len(vw.WIDTH_VALUES), 8)
        self.assertEqual(len(vw.CONDITION_DEFS), 36)
        self.assertEqual(
            [c["condition_order"] for c in vw.CONDITION_DEFS],
            list(range(1, 37)))
        self.assertEqual(
            vw.EXPECTED_ROUTE,
            {"w0": "mono", "w1e-6": "orig", "w0.01": "orig", "w0.1": "orig",
             "w0.25": "orig", "w0.5": "orig", "w0.75": "orig", "w1": "orig",
             "perturb": "orig"})
        self.assertEqual(vw.ROUTED_SOURCE["routed_w0"], "mono_w0")
        self.assertEqual(vw.ROUTED_SOURCE["routed_w1e-6"], "orig_w1e-6")
        self.assertEqual(vw.ROUTED_SOURCE["routed_w1"], "orig_w1")
        self.assertEqual(vw.ROUTED_SOURCE["routed_perturb"], "orig_perturb")
        self.assertEqual(vw.INPUT_BY_ID["perturb"]["width"], 0.0)
        self.assertEqual(vw.INPUT_BY_ID["perturb"]["input_kind"], "perturb")
        self.assertEqual(vw.INPUT_BY_ID["w1"]["width"], 1.0)
        self.assertEqual(vw.INPUT_BY_ID["w1e-6"]["width"], 1e-6)


class PredictionDiffTests(unittest.TestCase):
    def test_prediction_key_diff_closure_stability_and_switch_counts(self):
        base = vw.prediction_key_map([
            (0, "kick", 0.100000), (0, "lead", 0.700000),
            (100, "bass", 0.250000),
        ])
        same = vw.prediction_key_map([
            (0, "kick", 0.100000), (0, "lead", 0.700004),
            (100, "bass", 0.250000),
        ])
        result = vw.diff_prediction_maps(base, same)
        self.assertEqual(result, dict(
            base_keys=3, input_keys=3, common_keys=3, added_keys=0,
            removed_keys=0, identical_key_set=1,
            max_abs_score_diff="0.000004"))
        switched = vw.prediction_key_map([
            (0, "kick", 0.100000), (200, "snare", 0.400000),
        ])
        diff = vw.diff_prediction_maps(base, switched)
        self.assertEqual((diff["base_keys"], diff["input_keys"],
                          diff["common_keys"], diff["added_keys"],
                          diff["removed_keys"], diff["identical_key_set"]),
                         (3, 2, 1, 1, 2, 0))
        with self.assertRaises(ValueError):
            vw.prediction_key_map([(0, "kick", 0.1), (0, "kick", 0.2)])
        agg = vw.aggregate_prediction_diff([
            dict(base_keys=3, input_keys=2, common_keys=1, added_keys=1,
                 removed_keys=2, identical_key_set=0,
                 max_abs_score_diff="0.100000"),
            dict(base_keys=2, input_keys=4, common_keys=2, added_keys=2,
                 removed_keys=0, identical_key_set=0,
                 max_abs_score_diff="0.400000"),
        ])
        self.assertEqual(agg, dict(
            base_keys=5, input_keys=6, common_keys=3, added_keys=3,
            removed_keys=2, identical_key_set=0,
            max_abs_score_diff="0.400000"))
        same_agg = vw.aggregate_prediction_diff([
            dict(base_keys=2, input_keys=2, common_keys=2, added_keys=0,
                 removed_keys=0, identical_key_set=1,
                 max_abs_score_diff="0.000000"),
            dict(base_keys=1, input_keys=1, common_keys=1, added_keys=0,
                 removed_keys=0, identical_key_set=1,
                 max_abs_score_diff="0.000000"),
        ])
        self.assertEqual(same_agg["identical_key_set"], 1)
        self.assertEqual(same_agg["added_keys"], 0)
        blank = vw.aggregate_prediction_diff([
            dict(base_keys=1, input_keys=0, common_keys=0, added_keys=0,
                 removed_keys=1, identical_key_set=0, max_abs_score_diff=""),
            dict(base_keys=0, input_keys=1, common_keys=0, added_keys=1,
                 removed_keys=0, identical_key_set=0, max_abs_score_diff=""),
        ])
        self.assertEqual(blank["max_abs_score_diff"], "")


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

    def test_snapshot_check_closures_and_key_results(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        for message in (
                "Family/micro FP-FN closure: OK",
                "Coverage closure and vote-class split: OK",
                "Scope closure G6+G2: OK",
                "Routed equality closure: OK",
                "Prediction-diff closure: OK",
                "Fixed-width routing boundary and perturb single-sample check: OK",
                "Pinned Study 34/35/36 endpoint closure: OK",
                "OK - voice width"):
            self.assertIn(message, result.stdout)
        rows = read_csv_rows(vw.SNAPSHOT, DATA)
        self.assertEqual(len(rows), 1908)
        self.assertEqual(tuple(rows[0]), vw.MAIN_FIELDS)
        self.assertEqual([vw._row_key(row) for row in rows],
                         vw.expected_main_keys())
        index = {vw._row_key(row): row for row in rows}
        self.assertEqual(len(index), 1908)

        def micro(cid, scope="G6+G2"):
            input_id = cid.split("_", 1)[1]
            return index[("micro", cid, "", input_id, scope, "", "")]

        def cov(cid, vote, scope="G6+G2"):
            input_id = cid.split("_", 1)[1]
            return index[("coverage", cid, "", input_id, scope, "", vote)]

        # Endpoints restore Study 36 exactly (w=0 is Study 34 downmix; w=1 stereo).
        expected_endpoints = {
            "orig_w0": ("0.468942361", "0.287873583", "0.356747552",
                        "838", "949", "2073"),
            "mono_w0": ("0.729969315", "0.735486087", "0.732717317",
                        "2141", "792", "770"),
            "joint_w0": ("0.76568191", "0.649948471", "0.703084355",
                         "1892", "579", "1019"),
            "orig_w1": ("0.798792757", "0.818275507", "0.808416766",
                        "2382", "600", "529"),
            "mono_w1": ("0.733768464", "0.733768464", "0.733768464",
                        "2136", "775", "775"),
            "joint_w1": ("0.743263251", "0.862246651", "0.798346056",
                         "2510", "867", "401"),
        }
        for cid, expected in expected_endpoints.items():
            row = micro(cid)
            self.assertEqual(
                (row["precision"], row["recall"], row["f1"],
                 row["tp"], row["fp"], row["fn"]), expected, cid)
        self.assertEqual(
            micro("routed_w0")["f1"], micro("mono_w0")["f1"])
        self.assertEqual(
            micro("routed_w1")["f1"], micro("orig_w1")["f1"])
        # Near-mono w=1e-6 keeps the w=0 predictions for every direct model,
        # yet the exact-equality router switches to orig and fails abruptly.
        for model_id in ("orig", "mono", "joint"):
            self.assertEqual(
                micro(f"{model_id}_w1e-6")["f1"], micro(f"{model_id}_w0")["f1"])
        self.assertEqual(micro("mono_w1e-6")["f1"], "0.732717317")
        self.assertEqual(micro("routed_w1e-6")["f1"], "0.356747552")
        self.assertEqual(micro("routed_w1e-6")["f1"],
                         micro("orig_w1e-6")["f1"])
        # Perturbation keeps all same-model predictions and flips the router.
        for model_id in ("orig", "mono", "joint"):
            self.assertEqual(
                micro(f"{model_id}_perturb")["f1"],
                micro(f"{model_id}_w0")["f1"])
        self.assertEqual(micro("routed_perturb")["f1"], "0.356747552")
        self.assertEqual(
            (cov("routed_w0", "all")["both_detected"],
             cov("routed_w0", "all")["only_one"],
             cov("routed_w0", "all")["none_detected"]),
            ("1487", "896", "103"))
        self.assertEqual(
            (cov("routed_perturb", "all")["both_detected"],
             cov("routed_perturb", "all")["only_one"],
             cov("routed_perturb", "all")["none_detected"]),
            ("296", "1215", "975"))
        self.assertEqual(
            (cov("routed_perturb", "conflict")["both_detected"],
             cov("routed_perturb", "conflict")["only_one"],
             cov("routed_perturb", "conflict")["none_detected"]),
            ("17", "22", "14"))

        # Routing rows select mono only at exact-equality w=0.
        for spec in vw.INPUT_SPECS:
            input_id = spec["input_id"]
            for scope in ("G6", "G2", "G1", "G6+G2"):
                row = index[("routing", "", "", input_id, scope, "", "")]
                self.assertEqual(row["groups_agree"], "1")
                self.assertEqual(row["routed_condition"], f"routed_{input_id}")
                if input_id == "w0":
                    self.assertEqual(row["selected_model"], "mono")
                    self.assertEqual(row["identical_channels"], "1")
                    self.assertEqual(row["mismatched_samples"], "0")
                    self.assertEqual(row["max_abs_channel_diff"], "0")
                else:
                    self.assertEqual(row["selected_model"], "orig")
                    self.assertEqual(row["identical_channels"], "0")
                    self.assertGreater(int(row["mismatched_samples"]), 0)
                    self.assertGreater(float(row["max_abs_channel_diff"]), 0)
                if input_id == "perturb":
                    self.assertEqual(
                        int(row["mismatched_samples"]),
                        2 if scope == "G6+G2" else 1)
                    self.assertLessEqual(
                        float(row["max_abs_channel_diff"]), 2e-12)

        # Prediction diffs: perturb direct models stable; routed perturbs churn.
        for model_id, keys in (("orig", 1787), ("mono", 2933), ("joint", 2471)):
            row = index[("prediction_diff", "", model_id, "perturb",
                         "G6+G2", "", "")]
            self.assertEqual(
                (row["base_keys"], row["input_keys"], row["common_keys"],
                 row["added_keys"], row["removed_keys"],
                 row["identical_key_set"], row["max_abs_score_diff"]),
                (str(keys), str(keys), str(keys), "0", "0", "1", "0.000000"))
            wrow = index[("prediction_diff", "", model_id, "w1e-6",
                          "G6+G2", "", "")]
            self.assertEqual(
                (wrow["added_keys"], wrow["removed_keys"],
                 wrow["identical_key_set"]), ("0", "0", "1"))
        routed_perturb = index[("prediction_diff", "", "routed", "perturb",
                                "G6+G2", "", "")]
        self.assertEqual(
            (routed_perturb["base_keys"], routed_perturb["input_keys"],
             routed_perturb["common_keys"], routed_perturb["added_keys"],
             routed_perturb["removed_keys"],
             routed_perturb["identical_key_set"]),
            ("2933", "1787", "1226", "561", "1707", "0"))
        routed_width = index[("prediction_diff", "", "routed", "w1e-6",
                              "G6+G2", "", "")]
        self.assertEqual(
            (routed_width["added_keys"], routed_width["removed_keys"]),
            ("561", "1707"))

    def test_check_rejects_tampered_snapshot(self):
        base = read_csv_rows(vw.SNAPSHOT, DATA)
        with temp_audit_dir("test-tamper-") as tmp:
            root = Path(tmp)

            def attempt(mutator):
                rows = [dict(row) for row in base]
                mutator(rows)
                vw.write_csv(root / vw.SNAPSHOT, rows)
                with self.assertRaises(ValueError):
                    vw.check(root)

            def metric(rows, row_type, cid, scope, family="", vote=""):
                return next(
                    row for row in rows
                    if row["row_type"] == row_type
                    and row["condition_id"] == cid
                    and row["scope_id"] == scope
                    and row["family"] == family
                    and row["vote_class"] == vote)

            def pred_diff(rows, model, input_id, scope):
                return next(
                    row for row in rows
                    if row["row_type"] == "prediction_diff"
                    and row["comparison_model"] == model
                    and row["input_id"] == input_id
                    and row["scope_id"] == scope)

            def routing(rows, input_id, scope):
                return next(
                    row for row in rows
                    if row["row_type"] == "routing"
                    and row["input_id"] == input_id
                    and row["scope_id"] == scope)

            def bump(rows, field, delta, **selector):
                row = next(row for row in rows if all(
                    row[key] == str(value) for key, value in selector.items()))
                row[field] = str(int(row[field]) + delta)

            def bump_family_fp(rows):
                bump(rows, "fp", 1, row_type="family",
                     condition_id="orig_w0.01", scope_id="G6+G2",
                     family="bass", vote_class="")

            def bump_micro_tp(rows):
                bump(rows, "tp", 1, row_type="micro",
                     condition_id="routed_w0", scope_id="G6",
                     family="", vote_class="")

            def bump_consistent_background(rows):
                bump(rows, "only_one_background", 1, row_type="coverage",
                     condition_id="routed_w0", scope_id="G6+G2",
                     family="", vote_class="consistent")

            def bad_rate(rows):
                metric(rows, "coverage", "routed_w0", "G6+G2", "", "all"
                       )["both_rate"] = "0.9"

            def routed_source(rows):
                metric(rows, "family", "routed_perturb", "G6", "lead"
                       )["source_condition"] = "orig_w0"

            def conflict_split(rows):
                metric(rows, "coverage", "routed_w0", "G6", "", "conflict"
                       )["only_one_selected"] = "0"

            def diff_closure(rows):
                pred_diff(rows, "routed", "perturb", "G6")["added_keys"] = "999"

            def diff_base(rows):
                pred_diff(rows, "orig", "w0", "G6")["base_condition"] = "wrong"

            def route_selected(rows):
                routing(rows, "perturb", "G6")["selected_model"] = "mono"

            def route_mismatch(rows):
                routing(rows, "w1e-6", "G6")["mismatched_samples"] = "0"

            def route_sum(rows):
                routing(rows, "w1", "G6+G2")["mismatched_samples"] = "4233040"

            attempt(lambda rows: rows.pop())
            attempt(lambda rows: rows[0].update(condition_order="99"))
            attempt(lambda rows: rows[0].update(label_zh="wrong"))
            attempt(lambda rows: rows[0].update(charts="wrong"))
            attempt(bump_family_fp)
            attempt(lambda rows: metric(
                rows, "family", "orig_w1", "G6+G2", "bass").update(precision="0.9"))
            attempt(bump_micro_tp)
            attempt(bump_consistent_background)
            attempt(bad_rate)
            attempt(routed_source)
            attempt(conflict_split)
            attempt(diff_closure)
            attempt(diff_base)
            attempt(route_selected)
            attempt(route_mismatch)
            attempt(route_sum)

    @unittest.skipUnless(MODEL.is_file(), "Original trained model required")
    def test_cli_output_protection(self):
        snapshot = DATA / vw.SNAPSHOT
        before = snapshot.read_bytes()
        model_before = MODEL.read_bytes()
        model_mono_before = (
            ROOT / "local" / "paired-voice-36" / "models" / "mono.npz"
        ).read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / vw.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", existing,
                "--raw-out", tmp / "raw-unused")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            self.assertFalse((tmp / "raw-unused").exists())

            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "predictions.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", fresh,
                "--raw-out", raw_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["predictions.csv"])

            out_file = tmp / "out-file"
            out_file.write_bytes(b"KEEP-FILE")
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", out_file)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(out_file.read_bytes(), b"KEEP-FILE")

            protected = (
                ("research_data", DATA, "voice-width-protect-test"),
                ("study34", ROOT / "local" / "mix-choice-34",
                 "voice-width-protect-test"),
                ("study35", ROOT / "local" / "side-ablation-35",
                 "voice-width-protect-test"),
                ("study36", ROOT / "local" / "paired-voice-36",
                 "voice-width-protect-test"),
            )
            for label, directory, name in protected:
                target = directory / name
                result = self.run_cli(
                    "--first-time", ARCHIVE, "--out", target,
                    "--raw-out", tmp / f"raw-unused-{label}")
                self.assertNotEqual(result.returncode, 0, label)
                self.assertFalse(target.exists(), label)
                self.assertFalse((tmp / f"raw-unused-{label}").exists(), label)
        self.assertEqual(before, snapshot.read_bytes())
        self.assertEqual(model_before, MODEL.read_bytes())
        self.assertEqual(
            pf.sha256_bytes(model_before), mc.MODEL_SHA256)
        self.assertEqual(
            model_mono_before,
            (ROOT / "local" / "paired-voice-36" / "models" / "mono.npz"
             ).read_bytes())


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class RealArtifactTests(unittest.TestCase):
    def test_frozen_hashes_pcm_and_model_metadata(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        raw_archive = ARCHIVE.read_bytes()
        self.assertEqual(len(raw_archive), mc.ARCHIVE_BYTES)
        self.assertEqual(pf.sha256_bytes(raw_archive), mc.ARCHIVE_SHA256)
        models = read_csv_rows("models.csv", RAW)
        self.assertEqual([row["model_id"] for row in models],
                         ["orig", "mono", "joint"])
        self.assertEqual(
            {row["model_id"]: row["model_file_sha256"] for row in models},
            vw.MODEL_SHA256)
        self.assertEqual(
            {row["model_id"]: row["model_file_bytes"] for row in models},
            {"orig": "44506", "mono": "44506", "joint": "44506"})
        pcm = read_csv_rows("pcm_hashes.csv", RAW)
        self.assertEqual(len(pcm), 3)
        for row in pcm:
            self.assertEqual(row["pcm_sha256"],
                             mc.EXPECTED_PCM_SHA256[row["group_id"]])
            self.assertEqual((row["matches_study29"], row["matches_study34"]),
                             ("1", "1"))
        conditions = read_csv_rows("conditions.csv", RAW)
        self.assertEqual(len(conditions), 36)
        self.assertEqual(tuple(conditions[0]), vw.CONDITION_FIELDS)

    def test_inputs_side_mid_tolerance_single_sample_and_routing(self):
        inputs = read_csv_rows("inputs.csv", RAW)
        self.assertEqual(len(inputs), 27)
        self.assertEqual(tuple(inputs[0]), vw.INPUT_FIELDS)
        index = {(row["group_id"], row["input_id"]): row for row in inputs}
        self.assertEqual(len(index), 27)
        routing36 = {
            (row["group_id"], row["input"]): row
            for row in read_csv_rows("routing.csv", STUDY36_RAW)}
        pcm = {row["group_id"]: row for row in read_csv_rows(
            "pcm_hashes.csv", RAW)}
        for group_id in vw.GROUP_ORDER:
            for spec in vw.INPUT_SPECS:
                row = index[(group_id, spec["input_id"])]
                self.assertEqual(row["width"], spec["width_text"])
                self.assertEqual(row["input_kind"], spec["input_kind"])
                self.assertEqual(row["route_rule"],
                                 "exact_equal_mono_else_orig")
                self.assertLessEqual(float(row["max_abs_mid_error"]), 1e-12)
                if spec["input_kind"] == "width":
                    self.assertLessEqual(
                        float(row["max_abs_side_error"]), 1e-12)
                    actual = float(row["side_mid_rms_ratio"])
                    nominal = float(row["nominal_side_mid_ratio"])
                    if nominal:
                        self.assertLessEqual(
                            abs(actual - nominal) / nominal, 1e-9)
                    else:
                        self.assertEqual(actual, 0.0)
                    self.assertEqual(row["perturb_changed_samples"], "")
                    width = spec["width"]
                    if width == 0.0:
                        self.assertEqual(row["identical_channels"], "1")
                        self.assertEqual(row["mismatched_samples"], "0")
                        self.assertEqual(row["max_abs_channel_diff"], "0")
                        self.assertEqual(row["selected_model"], "mono")
                        self.assertEqual(row["source_condition"], "mono_w0")
                    else:
                        self.assertEqual(row["identical_channels"], "0")
                        self.assertGreater(
                            int(row["mismatched_samples"]), 0)
                        self.assertEqual(row["selected_model"], "orig")
                        self.assertEqual(row["source_condition"],
                                         f"orig_{spec['input_id']}")
                    if width == 1.0:
                        self.assertEqual(row["pcm_sha256"],
                                         pcm[group_id]["pcm_sha256"])
                        self.assertEqual(
                            row["mismatched_samples"],
                            routing36[(group_id, "stereo")][
                                "mismatched_samples"])
                        self.assertEqual(row["selected_model"], "orig")
                    if width == 1e-6:
                        self.assertGreater(
                            float(row["max_abs_channel_diff"]), 0.0)
                        self.assertLess(
                            float(row["max_abs_channel_diff"]), 1e-5)
                else:
                    self.assertEqual(row["selected_model"], "orig")
                    self.assertEqual(row["identical_channels"], "0")
                    self.assertEqual(row["mismatched_samples"], "1")
                    self.assertEqual(row["perturb_changed_samples"], "1")
                    self.assertEqual(row["changed_sample_location"],
                                     "frame0,right")
                    delta = float(row["first_right_sample_delta"])
                    change = float(row["max_abs_sample_change"])
                    channel = float(row["max_abs_channel_diff"])
                    self.assertGreater(delta, 0.0)
                    self.assertLessEqual(abs(delta - 1e-12), 2e-15)
                    self.assertAlmostEqual(change, delta, delta=1e-18)
                    self.assertAlmostEqual(channel, delta, delta=1e-18)
                    self.assertLessEqual(channel, 2e-12)
                    self.assertLessEqual(
                        float(row["max_abs_mid_error"]), 1e-12)
                    self.assertLessEqual(
                        float(row["max_abs_side_error"]), 1e-12)
                    self.assertEqual(row["nominal_side_mid_ratio"], "0")
                    self.assertLessEqual(
                        float(row["side_mid_rms_ratio"]), 1e-12)
                    self.assertEqual(row["source_condition"], "orig_perturb")
        # Maximum width-construction errors over all groups/widths.
        width_rows = [row for row in inputs
                      if row["input_kind"] == "width"]
        self.assertLessEqual(
            max(float(row["max_abs_mid_error"]) for row in width_rows), 1e-15)
        self.assertLessEqual(
            max(float(row["max_abs_side_error"]) for row in width_rows), 1e-15)

    def test_raw_closure_alignment_prediction_switch_and_examples(self):
        gate = read_csv_rows("gate_summary.csv", RAW)
        self.assertEqual(len(gate), 81)
        for row in gate:
            self.assertEqual(
                int(row["threshold_peak_candidates"])
                - int(row["hat_removed"])
                - int(row["nonempty_gate_removed"]),
                int(row["predictions"]))
            self.assertEqual(row["closure_ok"], "1")
            self.assertEqual(row["empty_feature_frames"], "0")
            self.assertEqual(row["nonempty_feature_frames"], "9600")
            self.assertEqual(row["hat_removed"], "0")
            self.assertEqual(row["hat_gate_available"], "0")

        matching = read_csv_rows("family_matching.csv", RAW)
        self.assertEqual(len(matching), 27 * 3 * 7)
        for row in matching:
            refs = int(row["reference_onsets"])
            preds = int(row["predictions"])
            self.assertEqual(refs, int(row["reference_playable_onsets"])
                             + int(row["reference_background_onsets"]))
            self.assertEqual(refs, int(row["matched"])
                             + int(row["unmatched_reference"]))
            self.assertEqual(preds, int(row["matched"])
                             + int(row["unmatched_prediction"]))
        self.assertEqual(sum(int(row["matched"]) for row in matching
                             if row["condition"] == "orig_w1"), 3653)
        self.assertEqual(sum(int(row["matched"]) for row in matching
                             if row["condition"] == "orig_w0"), 1274)
        self.assertEqual(sum(int(row["predictions"]) for row in matching
                             if row["condition"] == "orig_w1"), 4483)
        self.assertEqual(sum(int(row["predictions"]) for row in matching
                             if row["condition"] == "orig_w0"), 2649)

        predictions = read_csv_rows("predictions.csv", RAW)
        self.assertEqual(
            len(predictions),
            sum(int(row["predictions"]) for row in matching))
        self.assertEqual(
            sum(1 for row in predictions if row["matched"] == "1"),
            sum(int(row["matched"]) for row in matching))
        onsets = read_csv_rows("matched_onsets.csv", RAW)
        self.assertEqual(len(onsets), 27 * 4493)
        for condition in vw.DIRECT_CONDITION_IDS:
            for group_id in vw.GROUP_ORDER:
                fam_rows = [row for row in matching
                            if row["condition"] == condition
                            and row["group_id"] == group_id]
                pred_rows = [row for row in predictions
                             if row["condition"] == condition
                             and row["group_id"] == group_id]
                onset_rows = [row for row in onsets
                              if row["condition"] == condition
                              and row["group_id"] == group_id]
                self.assertEqual(len(pred_rows),
                                 sum(int(row["predictions"])
                                     for row in fam_rows))
                self.assertEqual(len(onset_rows),
                                 sum(int(row["reference_onsets"])
                                     for row in fam_rows))
                self.assertEqual(
                    sum(1 for row in onset_rows if row["matched"] == "1"),
                    sum(int(row["matched"]) for row in fam_rows))

        family_metrics = read_csv_rows("family_metrics.csv", RAW)
        micro_metrics = read_csv_rows("micro_metrics.csv", RAW)
        coverage = read_csv_rows("coverage_summary.csv", RAW)
        self.assertEqual(len(family_metrics), 27 * 4 * 7)
        self.assertEqual(len(micro_metrics), 27 * 4)
        self.assertEqual(len(coverage), 27 * 4 * 4)
        snapshot = read_csv_rows(vw.SNAPSHOT, DATA)
        snap_index = {(row["row_type"], row["condition_id"], row["scope_id"],
                       row["family"], row["vote_class"]): row
                      for row in snapshot}
        for row in family_metrics:
            snap = snap_index[("family", row["condition_id"],
                               row["scope_id"], row["family"], "")]
            for field in (*vw.METRIC_FIELDS,):
                self.assertEqual(str(snap[field]), str(row[field]))
        for row in micro_metrics:
            snap = snap_index[("micro", row["condition_id"],
                               row["scope_id"], "", "")]
            for field in (*vw.METRIC_FIELDS,):
                self.assertEqual(str(snap[field]), str(row[field]))
        for row in coverage:
            snap = snap_index[("coverage", row["condition_id"],
                               row["scope_id"], "", row["vote_class"])]
            for field in (*vw.COVERAGE_FIELDS,):
                self.assertEqual(str(snap[field]), str(row[field]))

        pairs = read_csv_rows("pairs.csv", RAW)
        self.assertEqual(len(pairs), 27 * 3855)
        self.assertEqual(tuple(pairs[0]), vw.PAIR_LONG_FIELDS)
        scope_groups = {scope["scope_id"]: scope["groups"]
                        for scope in vw.SCOPES}
        cov_index = {
            (row["condition_id"], row["scope_id"], row["vote_class"]): row
            for row in coverage}
        by_condition = {}
        for row in pairs:
            by_condition.setdefault(row["condition"], []).append(row)
        for condition in vw.DIRECT_CONDITION_IDS:
            cond_pairs = by_condition[condition]
            for scope in vw.SCOPES:
                sid = scope["scope_id"]
                subset = [row for row in cond_pairs
                          if row["group_id"] in scope_groups[sid]]
                for vote_filter in vw.VOTE_FILTERS:
                    part = subset if vote_filter == "all" else [
                        row for row in subset
                        if row["vote_class"] == vote_filter]
                    counts = Counter(row["coverage"] for row in part)
                    row = cov_index[(condition, sid, vote_filter)]
                    self.assertEqual(int(row["pairs"]), len(part))
                    self.assertEqual(int(row["both_detected"]),
                                     counts["both"])
                    self.assertEqual(int(row["only_one"]),
                                     counts["only_one"])
                    self.assertEqual(int(row["none_detected"]),
                                     counts["none"])

        alignment = read_csv_rows("baseline_alignment.csv", RAW)
        self.assertEqual(tuple(alignment[0]), vw.ALIGNMENT_FIELDS)
        self.assertEqual(len(alignment), 14)
        alignment_counts = {
            row["check_id"]: int(row["items_compared"]) for row in alignment}
        self.assertEqual(alignment_counts, {
            "study34_pinned_files": 7, "study35_snapshot_hash": 1,
            "study36_snapshot_hash": 1, "source_archive_hash": 1,
            "frozen_model_hashes": 3, "pcm_hashes": 3,
            "pair_collection": 3855, "endpoint36_snapshot_rows": 384,
            "endpoint36_predictions": 24782,
            "endpoint36_family_matching": 126,
            "endpoint36_matched_onsets": 26958,
            "endpoint36_pair_states": 23130,
            "endpoint36_coverage_summary": 96,
            "study36_failure_examples": 7,
        })
        for row in alignment:
            self.assertEqual(row["mismatches"], "0")
            self.assertEqual(row["result"], "match")

        stability = read_csv_rows("stability.csv", RAW)
        self.assertEqual(len(stability), 9)
        self.assertEqual(tuple(stability[0]), vw.STABILITY_FIELDS)
        for row in stability:
            self.assertEqual(row["base_condition"],
                             f"{row['model_id']}_w0")
            self.assertEqual(row["input_condition"],
                             f"{row['model_id']}_perturb")
            self.assertEqual(
                (row["added_keys"], row["removed_keys"],
                 row["identical_key_set"],
                 row["max_abs_prediction_score_diff"]),
                ("0", "0", "1", "0.000000"))
            self.assertGreater(float(row["max_abs_raw_score_diff"]), 0.0)
            self.assertLess(float(row["max_abs_raw_score_diff"]), 1e-9)
        max_raw = {
            row["model_id"]: max(
                float(r["max_abs_raw_score_diff"]) for r in stability
                if r["model_id"] == row["model_id"])
            for row in stability}
        self.assertAlmostEqual(max_raw["orig"], 2.10947925794e-12,
                               delta=1e-15)
        self.assertAlmostEqual(max_raw["mono"], 8.82627304577e-15,
                               delta=1e-18)
        self.assertAlmostEqual(max_raw["joint"], 1.12532205776e-12,
                               delta=1e-15)

        pred_diff = read_csv_rows("prediction_diff.csv", RAW)
        self.assertEqual(len(pred_diff), 4 * 9 * 3)
        self.assertEqual(tuple(pred_diff[0]), vw.PRED_DIFF_RAW_FIELDS)
        for row in pred_diff:
            base_keys = int(row["base_keys"])
            input_keys = int(row["input_keys"])
            common = int(row["common_keys"])
            added = int(row["added_keys"])
            removed = int(row["removed_keys"])
            self.assertEqual(base_keys, common + removed)
            self.assertEqual(input_keys, common + added)
            self.assertEqual(int(row["identical_key_set"]),
                             int(added == 0 and removed == 0))
            if row["input_id"] == "w0":
                self.assertEqual((added, removed), (0, 0))
        routed_diff = {
            (row["group_id"], row["input_id"]): row
            for row in pred_diff if row["comparison_model"] == "routed"}
        self.assertEqual(
            sum(int(routed_diff[(group_id, "perturb")]["added_keys"])
                for group_id in ("G6", "G2")), 561)
        self.assertEqual(
            sum(int(routed_diff[(group_id, "perturb")]["removed_keys"])
                for group_id in ("G6", "G2")), 1707)
        self.assertEqual(
            sum(int(routed_diff[(group_id, "w1e-6")]["added_keys"])
                for group_id in ("G6", "G2")), 561)
        for input_id in ("w1e-6", "perturb"):
            for model_id in ("orig", "mono", "joint"):
                for group_id in vw.GROUP_ORDER:
                    row = next(
                        r for r in pred_diff
                        if r["comparison_model"] == model_id
                        and r["input_id"] == input_id
                        and r["group_id"] == group_id)
                    self.assertEqual(
                        (row["added_keys"], row["removed_keys"],
                         row["identical_key_set"]), ("0", "0", "1"))

        switches = read_csv_rows("switch_cost.csv", RAW)
        self.assertEqual(len(switches), 8)
        self.assertEqual(tuple(switches[0]), vw.SWITCH_FIELDS)
        switch_index = {
            (row["comparison_id"], row["scope_id"]): row
            for row in switches}
        for comparison_id in ("route_switch_w1e-6",
                              "route_switch_perturb"):
            row = switch_index[(comparison_id, "G6+G2")]
            self.assertEqual(
                (row["from_f1"], row["to_f1"], row["delta_f1"]),
                ("0.732717317", "0.356747552", "-0.375969765"))
            self.assertEqual(
                (row["delta_tp"], row["delta_fp"], row["delta_fn"]),
                ("-1303", "157", "1303"))
            self.assertEqual(
                (row["all_from_both"], row["all_to_both"],
                 row["all_delta_both"], row["all_from_none"],
                 row["all_to_none"], row["all_delta_none"]),
                ("1487", "296", "-1191", "103", "975", "872"))
            self.assertEqual(
                (row["conflict_from_both"], row["conflict_to_both"],
                 row["conflict_delta_both"], row["conflict_delta_only_one"],
                 row["conflict_from_none"], row["conflict_to_none"]),
                ("50", "17", "-33", "19", "0", "14"))
            self.assertEqual((row["added_keys"], row["removed_keys"]),
                             ("561", "1707"))
            for scope_id in ("G6", "G2", "G1", "G6+G2"):
                row = switch_index[(comparison_id, scope_id)]
                for field in ("predictions", "tp", "fp", "fn"):
                    self.assertEqual(
                        int(row[f"delta_{field}"]),
                        int(row[f"to_{field}"]) - int(row[f"from_{field}"]))
                for vote_label in ("all", "conflict"):
                    for field in ("both", "only_one", "none"):
                        self.assertEqual(
                            int(row[f"{vote_label}_delta_{field}"]),
                            int(row[f"{vote_label}_to_{field}"])
                            - int(row[f"{vote_label}_from_{field}"]))
                self.assertAlmostEqual(
                    float(row["delta_f1"]),
                    float(row["to_f1"]) - float(row["from_f1"]),
                    delta=2e-9)

        examples = read_csv_rows("examples.csv", RAW)
        self.assertEqual(tuple(examples[0]), vw.EXAMPLE_FIELDS)
        kinds = list(dict.fromkeys(row["example_kind"] for row in examples))
        expected_kinds = [
            "specific_example", "fail_stereo_only_background",
            "fail_stereo_none", "fail_stereo_both_to_mono_none",
            "fail_mono_only_selected_background_loss",
            "fail_stereo_both_to_mono_only_background",
            "fail_background_to_selected_shift",
            "routing_fail_perturb_conflict",
            "routing_fail_width_1e-6_conflict",
            "routing_fail_perturb_consistent",
            "routing_fail_width_1e-6_consistent",
        ]
        self.assertEqual(kinds, expected_kinds)
        self.assertEqual(len(examples), len(expected_kinds)
                         * len(vw.EXAMPLE_DISPLAY_CONDITIONS))
        for kind in expected_kinds:
            part = [row for row in examples if row["example_kind"] == kind]
            self.assertEqual(
                [row["condition_id"] for row in part],
                list(vw.EXAMPLE_DISPLAY_CONDITIONS))
        for kind in ("specific_example", "routing_fail_perturb_conflict",
                     "routing_fail_width_1e-6_conflict"):
            states = {
                row["condition_id"]: row["state"] for row in examples
                if row["example_kind"] == kind}
            self.assertEqual(states["routed_w0"], "both")
            self.assertEqual(states["routed_perturb"], "none")
            self.assertEqual(states["routed_w1e-6"], "none")
            self.assertEqual(states["mono_w1e-6"], "both")
        for kind in ("routing_fail_perturb_consistent",
                     "routing_fail_width_1e-6_consistent"):
            states = {
                row["condition_id"]: row["state"] for row in examples
                if row["example_kind"] == kind}
            self.assertEqual(states["routed_w0"], "both")
            self.assertEqual(states["routed_perturb"], "only_selected")
            self.assertEqual(states["routed_w1e-6"], "only_selected")
            self.assertEqual(states["mono_w1e-6"], "both")

    def test_build_and_two_recomputes_identical_and_checked(self):
        snapshot_path = DATA / vw.SNAPSHOT
        self.assertTrue(snapshot_path.is_file())
        snapshot_bytes = snapshot_path.read_bytes()
        self.assertEqual(len(snapshot_bytes), 387198)
        self.assertEqual(pf.sha256_bytes(snapshot_bytes),
                         EXPECTED_SNAPSHOT_SHA256)
        for label, path in (
                ("build", AUDIT / "build" / vw.SNAPSHOT),
                ("recompute-1", AUDIT / "recompute-1" / vw.SNAPSHOT),
                ("recompute-2", AUDIT / "recompute-2" / vw.SNAPSHOT)):
            self.assertTrue(path.is_file(), label)
            self.assertEqual(path.read_bytes(), snapshot_bytes, label)
        for name in vw.RAW_FILES:
            paths = [AUDIT / folder / "raw" / name
                     for folder in ("build", "recompute-1", "recompute-2")]
            for path in paths:
                self.assertTrue(path.is_file(), str(path))
            data0 = paths[0].read_bytes()
            self.assertEqual(paths[1].read_bytes(), data0, name)
            self.assertEqual(paths[2].read_bytes(), data0, name)
        vw.check(DATA)
        # Recompute snapshot is itself accepted by the same checker.
        vw.check(AUDIT / "recompute-1")
        vw.check(AUDIT / "recompute-2")


if __name__ == "__main__":
    unittest.main()
