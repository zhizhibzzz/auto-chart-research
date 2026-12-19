"""Synthetic and real-archive tests for Study 35 side_ablation."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "side-ablation-35"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import side_ablation as sa  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
MODEL = ROOT / "local" / "voices.npz"
SCRIPT = ROOT / "research" / "side_ablation.py"
DATA = ROOT / "research" / "data"
STUDY34_RAW = ROOT / "local" / "mix-choice-34" / "raw"


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class SyntheticFeatureTests(unittest.TestCase):
    def test_six_block_layout_and_factorial_assembly(self):
        rng = np.random.default_rng(35)
        x_orig = rng.normal(size=(5, sa.FEATURE_DIM))
        x_down = rng.normal(size=(5, sa.FEATURE_DIM))
        for k in range(sa.FEATURE_BLOCKS):
            x_down[:, sa.context_slice(k, "side")] = 0.0
        center = rng.normal(size=sa.FEATURE_DIM)
        rows = sa.feature_layout_rows(center)
        self.assertEqual(len(rows), 6)
        self.assertEqual(tuple(rows[0]), sa.LAYOUT_FIELDS)
        self.assertEqual([int(r["context_code"]) for r in rows],
                         list(sa.CONTEXT_CODES))
        for k, row in enumerate(rows):
            self.assertEqual(int(row["block_index"]), k)
            self.assertEqual((int(row["block_col_start"]),
                              int(row["block_col_end"])),
                             (k * 112, (k + 1) * 112))
            self.assertEqual((int(row["mid_col_start"]),
                              int(row["mid_col_end"])),
                             (k * 112, k * 112 + 56))
            self.assertEqual((int(row["side_col_start"]),
                              int(row["side_col_end"])),
                             (k * 112 + 56, (k + 1) * 112))
            self.assertEqual((int(row["mid_bands"]), int(row["side_bands"])),
                             (56, 56))

        built = {}
        for mid in ("orig", "down"):
            mid_source = x_orig if mid == "orig" else x_down
            for side in ("orig", "center", "zero"):
                x = sa.build_condition_features(
                    x_orig, x_down, center, mid, side)
                built[(mid, side)] = x
                self.assertEqual(x.shape, (5, sa.FEATURE_DIM))
                for k in range(sa.FEATURE_BLOCKS):
                    mid_slice = sa.context_slice(k, "mid")
                    side_slice = sa.context_slice(k, "side")
                    np.testing.assert_array_equal(
                        x[:, mid_slice], mid_source[:, mid_slice])
                    if side == "orig":
                        expected = x_orig[:, side_slice]
                    elif side == "center":
                        expected = np.broadcast_to(
                            center[side_slice], (5, sa.CHANNEL_BANDS))
                    else:
                        expected = np.zeros((5, sa.CHANNEL_BANDS))
                    np.testing.assert_array_equal(x[:, side_slice], expected)
                if side == "center":
                    for k in range(sa.FEATURE_BLOCKS):
                        np.testing.assert_array_equal(
                            x[:, sa.context_slice(k, "side")],
                            np.broadcast_to(
                                center[sa.context_slice(k, "side")],
                                (5, sa.CHANNEL_BANDS)))
        # Endpoints are exact real feature sets; down+orig still uses stereo Side.
        np.testing.assert_array_equal(built[("orig", "orig")], x_orig)
        np.testing.assert_array_equal(built[("down", "zero")], x_down)
        for k in range(sa.FEATURE_BLOCKS):
            np.testing.assert_array_equal(
                built[("down", "orig")][:, sa.context_slice(k, "side")],
                x_orig[:, sa.context_slice(k, "side")])
            np.testing.assert_array_equal(
                built[("orig", "zero")][:, sa.context_slice(k, "side")],
                np.zeros((5, 56)))
        with self.assertRaises(ValueError):
            sa.build_condition_features(x_orig[:, :-1], x_down, center, "orig", "zero")
        with self.assertRaises(ValueError):
            sa.build_condition_features(x_orig, x_down, center, "other", "zero")
        with self.assertRaises(ValueError):
            sa.build_condition_features(x_orig, x_down, center, "orig", "other")
        with self.assertRaises(ValueError):
            sa.context_slice(6, "mid")

    @unittest.skipUnless(MODEL.is_file(), "Original trained model required")
    def test_center_to_zero_constant_shift_identity(self):
        model = sa.load_model()
        center = model["center"]
        weights = model["weights"]
        shifts = sa.center_to_zero_shift(center, weights)
        expected = np.array([
            -0.011751898786, 0.014070382275, -0.005390238108,
            0.067324608069, 0.009358272107, -0.016751350184,
            -0.053054083047,
        ])
        np.testing.assert_allclose(shifts, expected, rtol=0.0, atol=5e-12)
        weighted = sa.center_side_weighted_sum(center, weights)
        np.testing.assert_allclose(shifts, -weighted, rtol=0.0, atol=1e-15)

        rng = np.random.default_rng(350)
        x_orig = rng.normal(size=(20, sa.FEATURE_DIM))
        x_down = rng.normal(size=(20, sa.FEATURE_DIM))
        for k in range(sa.FEATURE_BLOCKS):
            x_down[:, sa.context_slice(k, "side")] = 0.0
        for mid in ("orig", "down"):
            x_center = sa.build_condition_features(
                x_orig, x_down, center, mid, "center")
            x_zero = sa.build_condition_features(
                x_orig, x_down, center, mid, "zero")
            diff = (sa.score_features(x_zero, model)
                    - sa.score_features(x_center, model))
            np.testing.assert_allclose(
                diff, np.broadcast_to(shifts, (20, len(sa.NAMES))),
                rtol=0.0, atol=1e-12)
            self.assertLess(np.max(np.abs(diff - shifts)), 1e-12)

    @unittest.skipUnless(MODEL.is_file(), "Original trained model required")
    def test_predict_features_matches_voice_audio_predict(self):
        model = sa.load_model()
        rng = np.random.default_rng(3500)
        rate = 44100
        t = np.arange(rate) / rate
        left = 0.18 * np.sin(2 * np.pi * 440 * t) + 0.03 * rng.normal(size=rate)
        right = 0.18 * np.sin(2 * np.pi * 660 * t) + 0.03 * rng.normal(size=rate)
        pcm = np.stack([left, right], axis=1)
        x = sa.voice_audio.features(pcm, rate)
        direct = sa.voice_audio.predict(pcm, rate, model)
        self.assertEqual(sa.predict_features(x, model), direct)
        diag = sa.predict_with_diagnostics(x, model)
        self.assertEqual(diag["rows"], direct)
        self.assertEqual(diag["predictions"], len(direct))
        self.assertEqual(
            diag["threshold_candidates"] - diag["hat_removed"]
            - diag["nonempty_gate_removed"], diag["predictions"])
        mono = sa.mc.mono_downmix(pcm)
        xm = sa.voice_audio.features(mono, rate)
        self.assertFalse(np.any(xm[:, sa.side_column_mask()]))
        self.assertEqual(
            sa.predict_features(xm, model),
            sa.voice_audio.predict(mono, rate, model))

    def test_nonempty_silence_gate_and_diagnostics(self):
        center = np.zeros(sa.FEATURE_DIM)
        weights = np.zeros((sa.FEATURE_DIM, len(sa.NAMES)))
        bias = np.full(len(sa.NAMES), -10.0)
        thresholds = np.full(len(sa.NAMES), 0.5)
        bias[0] = 2.0
        weights[0, 0] = -1.0
        model = dict(names=np.array(sa.NAMES), center=center, bias=bias,
                     weights=weights, thresholds=thresholds)
        x = np.zeros((9, sa.FEATURE_DIM))
        x[:, 0] = 1.0
        x[1, :] = 0.0  # all-zero feature row: score 2 local peak but gated
        x[7, :] = 0.0  # second all-zero peak, 60 ms away (distance 6)
        diag = sa.predict_with_diagnostics(x, model)
        self.assertEqual(diag["empty_feature_frames"], 2)
        self.assertEqual(diag["threshold_candidates"], 2)
        self.assertEqual(diag["nonempty_gate_removed"], 2)
        self.assertEqual(diag["predictions"], 0)
        self.assertEqual(diag["hat_gate_available"], 0)
        self.assertEqual(diag["rows"], [])
        self.assertEqual(
            diag["threshold_candidates"] - diag["hat_removed"]
            - diag["nonempty_gate_removed"], diag["predictions"])

        # Gate checks all 672 columns, including a feature with zero weight.
        x[1, 100] = 1e-12
        diag2 = sa.predict_with_diagnostics(x, model)
        self.assertEqual(diag2["empty_feature_frames"], 1)
        self.assertEqual(diag2["threshold_candidates"], 2)
        self.assertEqual(diag2["nonempty_gate_removed"], 1)
        self.assertEqual(diag2["predictions"], 1)
        self.assertEqual(diag2["rows"], [(10, "bass", 2.0)])
        self.assertEqual(sa.predict_features(x, model), [(10, "bass", 2.0)])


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
        self.assertIn("OK - side ablation", result.stdout)
        self.assertIn("Pinned Study 35 baselines", result.stdout)
        rows = read_csv_rows(DATA / sa.SNAPSHOT)
        self.assertEqual(len(rows), 264)
        self.assertEqual(tuple(rows[0]), sa.MAIN_FIELDS)
        indexed = {(r["row_type"], r["condition"], r["scope_id"],
                    r["family"], r["vote_class"]): r for r in rows}
        self.assertEqual(len(indexed), 264)
        self.assertEqual(len(sa.EXPECTED_FAMILY_G6G2), 6)
        self.assertEqual(len(sa.EXPECTED_CONSISTENT_COVERAGE), 6)
        self.assertEqual(len(sa.EXPECTED_COVERAGE_ALL), 6)
        for cid in sa.CONDITION_IDS:
            for family in sa.NAMES:
                row = indexed[("family", cid, "G6+G2", family, "")]
                expected = sa.EXPECTED_FAMILY_G6G2[cid][family]
                self.assertEqual(
                    tuple(int(row[k]) for k in
                          ("predictions", "tp", "fp", "fn")),
                    expected)
                self.assertEqual(int(row["tp"]) + int(row["fp"]),
                                 int(row["predictions"]))
                self.assertEqual(int(row["tp"]) + int(row["fn"]),
                                 int(row["reference_onsets"]))
            for scope in sa.SCOPES:
                row = indexed[("coverage", cid, scope["scope_id"], "", "consistent")]
                self.assertEqual(
                    tuple(int(row[k]) for k in
                          ("both_detected", "only_one", "only_one_selected",
                           "only_one_background", "none_detected")),
                    sa.EXPECTED_CONSISTENT_COVERAGE[cid][scope["scope_id"]])

    def test_check_rejects_tampered_snapshot(self):
        base = read_csv_rows(DATA / sa.SNAPSHOT)
        with temp_audit_dir("test-tamper-") as tmp:
            root = Path(tmp)

            def attempt(mutator):
                rows = [dict(row) for row in base]
                mutator(rows)
                sa.write_csv(root / sa.SNAPSHOT, rows)
                with self.assertRaises(ValueError):
                    sa.check(root)

            def find(rows, row_type, condition, scope, family="", vote_class=""):
                return next(
                    r for r in rows
                    if r["row_type"] == row_type and r["condition"] == condition
                    and r["scope_id"] == scope and r["family"] == family
                    and r["vote_class"] == vote_class)

            attempt(lambda rows: rows.pop())
            attempt(lambda rows: find(
                rows, "family", "orig_orig", "G6+G2", "bass").update(fp="22"))
            attempt(lambda rows: find(
                rows, "family", "orig_orig", "G6+G2", "bass").update(
                    predictions="167", fp="22"))  # closure passes, pinned fails
            attempt(lambda rows: find(
                rows, "family", "orig_orig", "G6+G2", "piano").update(
                    precision="0.9"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_orig", "G6+G2",
                vote_class="consistent").update(
                    both_detected="1262", only_one="553"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_orig", "G6+G2",
                vote_class="consistent").update(only_one_background="103"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_orig", "G6+G2",
                vote_class="conflict").update(only_one_selected="0"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_orig", "G6+G2",
                vote_class="all").update(both_rate="0.9"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_orig", "G6+G2",
                vote_class="consistent").update(
                    both_detected="1262", only_one="553"))
            attempt(lambda rows: find(
                rows, "coverage", "orig_orig", "G6+G2",
                vote_class="all").update(pairs="2487"))

    def test_cli_output_protection(self):
        snapshot = DATA / sa.SNAPSHOT
        before = snapshot.read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / sa.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli("--first-time", ARCHIVE, "--out", existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "pairs.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli(
                "--first-time", ARCHIVE, "--out", fresh,
                "--raw-out", raw_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["pairs.csv"])
            result = self.run_cli("--first-time", ARCHIVE, "--out", DATA)
            self.assertNotEqual(result.returncode, 0)
            nested = DATA / "side-ablation-protect-test"
            result = self.run_cli("--first-time", ARCHIVE, "--out", nested)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(nested.exists())
        self.assertEqual(before, snapshot.read_bytes())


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
    def test_repeated_real_recompute_byte_identical_and_raw_details(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        self.assertTrue(MODEL.is_file(), MODEL)
        with temp_audit_dir("test-recompute-") as tmp:
            tmp = Path(tmp)
            out1, out2 = tmp / "out1", tmp / "out2"
            raw1, raw2 = tmp / "raw1", tmp / "raw2"
            first = self.run_cli(
                "--first-time", ARCHIVE, "--out", out1, "--raw-out", raw1)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            self.assertIn("Matches snapshot bytes: side_ablation.csv", first.stdout)
            self.assertIn("Study 34 endpoint alignment", first.stdout)
            self.assertIn("preds=1432", first.stdout)
            second = self.run_cli(
                "--first-time", ARCHIVE, "--out", out2, "--raw-out", raw2)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            self.assertIn("Matches snapshot bytes: side_ablation.csv", second.stdout)
            snapshot = (DATA / sa.SNAPSHOT).read_bytes()
            self.assertEqual((out1 / sa.SNAPSHOT).read_bytes(), snapshot)
            self.assertEqual((out2 / sa.SNAPSHOT).read_bytes(), snapshot)
            for name in sa.RAW_FILES:
                data1 = (raw1 / name).read_bytes()
                data2 = (raw2 / name).read_bytes()
                self.assertEqual(data1, data2, name)

            conditions = read_csv_rows(raw1 / "conditions.csv")
            self.assertEqual(len(conditions), 6)
            self.assertEqual(tuple(conditions[0]), sa.CONDITION_FIELDS)
            self.assertEqual([r["condition_id"] for r in conditions],
                             list(sa.CONDITION_IDS))
            layout = read_csv_rows(raw1 / "feature_layout.csv")
            self.assertEqual(len(layout), 6)
            self.assertEqual(tuple(layout[0]), sa.LAYOUT_FIELDS)
            pcm = read_csv_rows(raw1 / "pcm_hashes.csv")
            self.assertEqual(len(pcm), 3)
            self.assertEqual(tuple(pcm[0]), sa.PCM_FIELDS)
            self.assertEqual({r["pcm_sha256"] for r in pcm},
                             set(sa.mc.EXPECTED_PCM_SHA256.values()))
            self.assertTrue(all(r["matches_study29"] == "1"
                                and r["matches_study34"] == "1" for r in pcm))

            shifts = read_csv_rows(raw1 / "score_shift.csv")
            self.assertEqual(len(shifts), 7)
            self.assertEqual(tuple(shifts[0]), sa.SHIFT_FIELDS)
            expected_shifts = [
                -0.011751898786, 0.014070382275, -0.005390238108,
                0.067324608069, 0.009358272107, -0.016751350184,
                -0.053054083047,
            ]
            for row, expected in zip(shifts, expected_shifts):
                self.assertEqual(row["identity_holds"], "1")
                self.assertLessEqual(float(row["max_abs_identity_error"]), 1e-12)
                self.assertAlmostEqual(
                    float(row["center_to_zero_constant_shift"]), expected,
                    places=11)
                self.assertAlmostEqual(
                    float(row["center_to_zero_constant_shift"]),
                    -float(row["center_side_weighted_sum"]), places=11)
                self.assertEqual(row["checked_frames_per_mid_source"], "28800")
                self.assertEqual(row["checked_groups"], "3")
                self.assertEqual(row["checked_mid_sources"], "2")

            gates = read_csv_rows(raw1 / "gate_summary.csv")
            self.assertEqual(len(gates), 18)
            self.assertEqual(tuple(gates[0]), sa.GATE_FIELDS)
            for row in gates:
                self.assertEqual(int(row["threshold_peak_candidates"])
                                 - int(row["hat_removed"])
                                 - int(row["nonempty_gate_removed"]),
                                 int(row["predictions"]))
                self.assertEqual(row["closure_ok"], "1")
                self.assertEqual(row["empty_feature_frames"], "0")
                self.assertEqual(row["nonempty_feature_frames"], "9600")
                self.assertEqual(row["nonempty_gate_removed"], "0")
                self.assertEqual(row["hat_gate_available"], "0")
                self.assertEqual(row["hat_removed"], "0")

            matching = read_csv_rows(raw1 / "family_matching.csv")
            self.assertEqual(len(matching), 126)
            self.assertEqual(tuple(matching[0]), sa.FAMILY_MATCH_FIELDS)
            for row in matching:
                refs = int(row["reference_onsets"])
                self.assertEqual(refs, int(row["reference_playable_onsets"])
                                 + int(row["reference_background_onsets"]))
                self.assertEqual(refs, int(row["matched"])
                                 + int(row["unmatched_reference"]))
                self.assertEqual(int(row["predictions"]),
                                 int(row["matched"])
                                 + int(row["unmatched_prediction"]))
            self.assertEqual(
                sum(int(r["matched"]) for r in matching if r["condition"] == "orig_orig"),
                3653)
            self.assertEqual(
                sum(int(r["matched"]) for r in matching if r["condition"] == "down_zero"),
                1274)

            onsets = read_csv_rows(raw1 / "matched_onsets.csv")
            predictions = read_csv_rows(raw1 / "predictions.csv")
            pairs = read_csv_rows(raw1 / "pairs.csv")
            pairs_wide = read_csv_rows(raw1 / "pairs_wide.csv")
            transitions = read_csv_rows(raw1 / "paired_transitions.csv")
            consistent_transitions = read_csv_rows(
                raw1 / "paired_transitions_consistent_side.csv")
            examples = read_csv_rows(raw1 / "examples.csv")
            ex_preds = read_csv_rows(raw1 / "example_013_predictions.csv")
            fam_summary = read_csv_rows(raw1 / "family_metrics.csv")
            cov_summary = read_csv_rows(raw1 / "coverage_summary.csv")
            contrasts_fam = read_csv_rows(raw1 / "contrasts_family.csv")
            contrasts_cov = read_csv_rows(raw1 / "contrasts_coverage.csv")
            self.assertEqual(len(onsets), 26958)
            self.assertEqual(len(predictions), 18462)
            self.assertEqual(len(pairs), 23130)
            self.assertEqual(len(pairs_wide), 3855)
            self.assertEqual(len(transitions), 576)
            self.assertEqual(len(consistent_transitions), 256)
            self.assertEqual(len(examples), 10)
            self.assertEqual(len(fam_summary), 168)
            self.assertEqual(len(cov_summary), 96)
            self.assertEqual(len(contrasts_fam), 112)
            self.assertEqual(len(contrasts_cov), 64)
            self.assertEqual(tuple(onsets[0]), sa.ONSET_FIELDS)
            self.assertEqual(tuple(predictions[0]), sa.PREDICTION_FIELDS)
            self.assertEqual(tuple(pairs[0]), sa.PAIR_LONG_FIELDS)
            self.assertEqual(tuple(pairs_wide[0]), sa.PAIR_WIDE_FIELDS)
            self.assertEqual(tuple(transitions[0]), sa.TRANSITION_FIELDS)
            self.assertEqual(tuple(consistent_transitions[0]),
                             sa.TRANSITION_CONSISTENT_FIELDS)
            self.assertEqual(tuple(examples[0]), sa.EXAMPLE_FIELDS)
            self.assertEqual(tuple(ex_preds[0]), sa.EXAMPLE_PREDICTION_FIELDS)
            self.assertEqual(tuple(fam_summary[0]), sa.FAMILY_SUMMARY_FIELDS)
            self.assertEqual(tuple(cov_summary[0]), sa.COVERAGE_SUMMARY_FIELDS)
            self.assertEqual(tuple(contrasts_fam[0]), sa.CONTRAST_FAMILY_FIELDS)
            self.assertEqual(tuple(contrasts_cov[0]), sa.CONTRAST_COVERAGE_FIELDS)

            # Main snapshot agrees cell-by-cell with raw summaries.
            main = read_csv_rows(DATA / sa.SNAPSHOT)
            main_family = {k: r for k, r in (
                ((r["condition"], r["scope_id"], r["family"]), r)
                for r in main if r["row_type"] == "family")}
            raw_family = {k: r for k, r in (
                ((r["condition"], r["scope_id"], r["family"]), r)
                for r in fam_summary)}
            self.assertEqual(len(main_family), len(raw_family))
            for key, raw_row in raw_family.items():
                main_row = main_family[key]
                for field in (
                        "reference_onsets", "reference_playable_onsets",
                        "reference_background_onsets", "predictions", "tp", "fp",
                        "fn", "precision", "recall", "f1"):
                    self.assertEqual(main_row[field], raw_row[field], (key, field))
            main_cov = {k: r for k, r in (
                ((r["condition"], r["scope_id"], r["vote_class"]), r)
                for r in main if r["row_type"] == "coverage")}
            raw_cov = {k: r for k, r in (
                ((r["condition"], r["scope_id"], r["vote_class"]), r)
                for r in cov_summary)}
            self.assertEqual(len(main_cov), len(raw_cov))
            for key, raw_row in raw_cov.items():
                main_row = main_cov[key]
                for field in (
                        "pairs", "both_detected", "only_one",
                        "only_one_selected", "only_one_background",
                        "none_detected", "both_rate", "only_one_rate",
                        "only_one_selected_rate", "only_one_background_rate",
                        "none_detected_rate"):
                    self.assertEqual(main_row[field], raw_row[field], (key, field))

            # Raw long pair table aggregates back to coverage summary.
            by_cov = {(r["condition"], r["scope_id"], r["vote_class"]): r
                      for r in cov_summary}
            for condition in sa.CONDITION_IDS:
                for scope in sa.SCOPES:
                    subset = [r for r in pairs
                              if r["condition"] == condition
                              and r["group_id"] in scope["groups"]]
                    for vote_filter in sa.VOTE_FILTERS:
                        part = subset if vote_filter == "all" else [
                            r for r in subset if r["vote_class"] == vote_filter]
                        counts = Counter(r["coverage"] for r in part)
                        row = by_cov[(condition, scope["scope_id"], vote_filter)]
                        self.assertEqual(int(row["pairs"]), len(part))
                        self.assertEqual(int(row["both_detected"]), counts["both"])
                        self.assertEqual(int(row["only_one"]), counts["only_one"])
                        self.assertEqual(int(row["none_detected"]), counts["none"])
                        if vote_filter == "consistent":
                            roles = Counter(
                                r["only_role"] for r in part
                                if r["coverage"] == "only_one")
                            self.assertEqual(int(row["only_one_selected"]),
                                             roles["selected"])
                            self.assertEqual(int(row["only_one_background"]),
                                             roles["background"])

            # Examples include the Study 34 target and the three adjacent first changes.
            kinds = [r["example_kind"] for r in examples]
            self.assertEqual(kinds[0], "specific_example")
            self.assertEqual(kinds.count("adjacent_1_first_change"), 1)
            self.assertEqual(kinds.count("adjacent_2_first_change"), 1)
            self.assertEqual(kinds.count("adjacent_3_first_change"), 1)
            target = examples[0]
            self.assertEqual((target["group_id"], target["measure"],
                              target["fraction"], target["family_a"],
                              target["family_b"]), ("G6", "13", "3/8", "lead", "oh"))
            self.assertEqual((target["orig_orig_coverage"],
                              target["down_zero_coverage"]), ("both", "none"))
            for prefix in ("adjacent_1", "adjacent_2", "adjacent_3"):
                ex = next(r for r in examples
                          if r["example_kind"] == f"{prefix}_first_change")
                left, right = ex[f"{prefix}_state_change"].split("->")
                self.assertNotEqual(left, right)

            # Endpoint predictions/matching/pairs reproduce Study 34 row-by-row.
            pred34 = read_csv_rows(STUDY34_RAW / "predictions.csv")
            onsets34 = read_csv_rows(STUDY34_RAW / "matched_onsets.csv")
            pairs34 = read_csv_rows(STUDY34_RAW / "pairs.csv")
            for condition, input_name in (("orig_orig", "stereo"),
                                          ("down_zero", "mono")):
                for group_id in sa.GROUP_ORDER:
                    ours = [r for r in predictions
                            if r["condition"] == condition and r["group_id"] == group_id]
                    base = [r for r in pred34
                            if r["group_id"] == group_id and r["input"] == input_name]
                    self.assertEqual(len(ours), len(base))
                    for our, expected in zip(ours, base):
                        self.assertEqual(
                            (our["time_ms"], our["family"], our["score"],
                             our["matched"], our["reference_frame_offset"],
                             our["abs_deviation_units"], our["abs_deviation_ms"]),
                            (expected["time_ms"], expected["family"],
                             expected["score"], expected["matched"],
                             expected["reference_frame_offset"],
                             expected["abs_deviation_units"],
                             expected["abs_deviation_ms"]))
                    ours_onsets = [r for r in onsets
                                   if r["condition"] == condition
                                   and r["group_id"] == group_id]
                    base_onsets = [r for r in onsets34
                                   if r["group_id"] == group_id
                                   and r["input"] == input_name]
                    self.assertEqual(len(ours_onsets), len(base_onsets))
                    for our, expected in zip(ours_onsets, base_onsets):
                        self.assertEqual(
                            (our["family"], our["frame_offset"], our["time_ms"],
                             our["playable"], our["matched"], our["pred_time_ms"],
                             our["abs_deviation_units"], our["abs_deviation_ms"]),
                            (expected["family"], expected["frame_offset"],
                             expected["time_ms"], expected["playable"],
                             expected["matched"], expected["pred_time_ms"],
                             expected["abs_deviation_units"],
                             expected["abs_deviation_ms"]))
            for wide, base in zip(pairs_wide, pairs34):
                for condition, input_name in (("orig_orig", "stereo"),
                                              ("down_zero", "mono")):
                    for field in ("detect_a", "detect_b", "coverage",
                                  "only_family", "only_role", "state"):
                        self.assertEqual(wide[f"{condition}_{field}"],
                                         base[f"{input_name}_{field}"])
                self.assertEqual(wide["endpoint_state_change"], base["paired_change"])
                self.assertEqual(wide["endpoint_coverage_change"],
                                 base["paired_change_basic"])

            # Raw predictions and matched rows aggregate to the family summary;
            # all per-row false-positive / false-negative closures hold.
            fam_match_by = {(r["condition"], r["group_id"], r["family"]): r
                            for r in matching}
            for row in fam_summary:
                if row["scope_id"] not in ("G6", "G2", "G1"):
                    continue
                raw = fam_match_by[(row["condition"], row["scope_id"],
                                    row["family"])]
                self.assertEqual(row["predictions"], raw["predictions"])
                self.assertEqual(row["tp"], raw["matched"])
                self.assertEqual(row["fp"], raw["unmatched_prediction"])
                self.assertEqual(row["fn"], raw["unmatched_reference"])
            pred_counts = Counter((r["condition"], r["group_id"], r["family"])
                                  for r in predictions)
            match_counts = Counter((r["condition"], r["group_id"], r["family"])
                                   for r in matching
                                   for _ in range(int(r["predictions"])))
            self.assertEqual(pred_counts, match_counts)
            self.assertEqual(
                sum(1 for r in predictions if r["matched"] == "1"),
                sum(int(r["matched"]) for r in matching))


if __name__ == "__main__":
    unittest.main()
