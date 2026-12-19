"""Unit, snapshot, protection and retained-artifact tests for Study 39."""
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
AUDIT = ROOT / "local" / "groove-transfer-39"
BUILD = AUDIT / "build"
RAW = BUILD / "raw"
DATA = ROOT / "research" / "data"
SNAPSHOT = DATA / "groove_transfer.csv"
SCRIPT = ROOT / "research" / "groove_transfer.py"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import groove_data  # noqa: E402
import groove_transfer as gt  # noqa: E402
import voice_audio  # noqa: E402

EXPECTED_SNAPSHOT_SHA256 = (
    "9ba82c1c5b415cb2c1315af642e0df804dea08a6fe1b76428f39affec7cc3bf9")
EXPECTED_ROWS = 1344
EXPECTED_RAW_FILES = {
    "channels.csv", "models.csv", "baseline_alignment.csv", "summary.csv",
    "nondrum_outputs.csv", "drummer_summary.csv", "failures.csv",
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
class ModelAndBaselineTests(unittest.TestCase):
    def test_four_frozen_models_and_no_study06_joint_aliasing(self):
        models, metas = gt.load_models()
        self.assertEqual(tuple(models), ("orig", "mono36", "joint36", "multi38"))
        self.assertEqual(gt.METHODS, ("orig", "mono36", "joint36", "multi38"))
        expected = {
            "orig": ("4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace",
                     "local/voices.npz"),
            "mono36": ("6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5",
                       "local/paired-voice-36/models/mono.npz"),
            "joint36": ("b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26",
                        "local/paired-voice-36/models/joint.npz"),
            "multi38": ("4dbab3c8d242ca9863ebc88b6fb1792207b9bc4fb2d04cc8957966120df2931c",
                        "local/width-voice-38/models/multi.npz"),
        }
        for meta in metas:
            digest, relative = expected[meta["model_id"]]
            self.assertEqual(meta["sha256_before"], digest)
            self.assertEqual(meta["file"], relative)
            self.assertEqual(meta["bytes"], 44506)
            self.assertNotIn("voices-joint", meta["file"])
            self.assertNotIn("voices-joint-mixed", meta["file"])
        unchanged = gt.verify_models_unchanged(metas)
        self.assertEqual(len(unchanged), 4)
        for row in unchanged:
            self.assertEqual(row["unchanged"], 1)
            self.assertEqual(row["sha256_before"], row["sha256_after"])
        self.assertEqual(
            sha256_file(DATA / "paired_voice_fit.csv"),
            "b4ba74d523b788b55dd345468ffbf6514d2eec402f6c7f820b098b4d59d23e35")
        self.assertEqual(
            sha256_file(DATA / "width_voice_fit.csv"),
            "519b37e9c285caaea4d88ecdf1836a1eafaa80780721befc21924432e6d1c790")

    def test_original_model_reproduces_study06_frozen_both_tolerances(self):
        self.assertEqual(
            sha256_file(DATA / gt.STUDY06_SNAPSHOT), gt.STUDY06_SHA256)
        rows = load_csv(SNAPSHOT)
        alignment = gt.baseline_alignment(rows)
        self.assertEqual(len(alignment), 168)
        self.assertEqual(sum(int(row["match"]) for row in alignment), 168)
        keys = {(row["track"], row["family"], int(row["tolerance_ms"]))
                for row in alignment}
        expected_tracks = set(groove_data.TEST) | {
            "overlay/" + item for item in groove_data.TEST}
        self.assertEqual(len(keys), len(expected_tracks) * 7 * 2)
        with tempfile.TemporaryDirectory(prefix="_test-baseline-", dir=str(AUDIT)) as tmp:
            tampered = Path(tmp) / "groove_eval.csv"
            raw = (DATA / gt.STUDY06_SNAPSHOT).read_bytes()
            tampered.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                gt.baseline_alignment(rows, tampered)

    def test_study06_summary_values_are_reproduced_at_both_tolerances(self):
        rows = load_csv(SNAPSHOT)
        for tolerance in (25, 50):
            summaries = {
                (row["material"], row["scope"]): row
                for row in load_csv(RAW / "summary.csv")
                if row["method"] == "orig" and row["input"] == "original"
                and int(row["tolerance_ms"]) == tolerance
            }
            drums = summaries[("drums", "drums4")]
            nondrum = summaries[("drums", "drums_nondrum_outputs")]
            overlay = summaries[("overlay", "all7")]
            self.assertEqual(int(drums["reference"]), 1096)
            self.assertEqual(int(drums["hits"]),
                             sum(int(row["hits"]) for row in rows
                                 if row["material"] == "drums"
                                 and row["method"] == "orig"
                                 and row["input"] == "original"
                                 and int(row["tolerance_ms"]) == tolerance
                                 and row["family"] in gt.DRUM_FAMILIES))
            self.assertEqual(int(nondrum["predicted"]),
                             sum(int(row["predicted"]) for row in rows
                                 if row["material"] == "drums"
                                 and row["method"] == "orig"
                                 and row["input"] == "original"
                                 and int(row["tolerance_ms"]) == tolerance
                                 and row["family"] in gt.TONAL_FAMILIES))
            self.assertEqual(int(overlay["reference"]), 1252)
            if tolerance == 25:
                self.assertEqual(int(drums["hits"]), 447)
                self.assertEqual(int(drums["predicted"]), 729)
                self.assertEqual(int(nondrum["predicted"]), 555)
                self.assertEqual(int(overlay["hits"]), 676)
                self.assertEqual(int(overlay["predicted"]), 918)
                self.assertEqual(round(float(drums["f1"]), 4), 0.4899)
                self.assertEqual(round(float(overlay["f1"]), 4), 0.6230)


class DownmixAndChannelTests(unittest.TestCase):
    def test_stereo_downmix_duplicates_mean_and_records_difference(self):
        pcm = np.array([[1.0, 3.0], [2.0, 2.0], [-1.0, 1.0]], dtype=np.float64)
        inputs, diagnostics = gt.prepare_inputs(pcm)
        np.testing.assert_array_equal(inputs["original"], pcm)
        self.assertEqual(inputs["original"].shape, (3, 2))
        expected = np.array([[2.0, 2.0], [2.0, 2.0], [0.0, 0.0]])
        np.testing.assert_array_equal(inputs["mono"], expected)
        np.testing.assert_array_equal(inputs["mono"][:, 0], inputs["mono"][:, 1])
        np.testing.assert_array_equal(gt.downmix_stereo(pcm), expected)
        self.assertEqual(diagnostics, {
            **diagnostics,
            "frames": 3,
            "source_channels": 2,
            "different_samples": 2,
            "max_abs_channel_diff": 2.0,
            "identical_channels": 0,
            "source_mono": 0,
            "original_channels": 2,
            "mono_channels": 2,
            "downmix_degenerate": 0,
        })
        self.assertEqual(
            diagnostics["source_pcm_sha256"],
            diagnostics["original_pcm_sha256"])
        self.assertNotEqual(
            diagnostics["source_pcm_sha256"], diagnostics["mono_pcm_sha256"])
        for bad in (np.zeros((0, 2)), np.zeros((2, 3)), np.zeros(2),
                    np.array([[np.nan, 0.0]])):
            with self.assertRaises(ValueError):
                gt.prepare_inputs(bad)
            with self.assertRaises(ValueError):
                gt.downmix_stereo(bad)

    def test_mono_source_is_preserved_and_downmix_flagged_degenerate(self):
        mono = np.array([[0.25], [-0.5], [1.0], [0.0]], dtype=np.float32)
        inputs, diagnostics = gt.prepare_inputs(mono)
        np.testing.assert_array_equal(inputs["original"], mono)
        self.assertEqual(inputs["original"].shape, (4, 1))
        expected = np.repeat(mono.astype(np.float64), 2, axis=1)
        np.testing.assert_array_equal(inputs["mono"], expected)
        self.assertEqual(diagnostics["source_channels"], 1)
        self.assertEqual(diagnostics["different_samples"], 0)
        self.assertEqual(diagnostics["max_abs_channel_diff"], 0.0)
        self.assertEqual(diagnostics["identical_channels"], 1)
        self.assertEqual(diagnostics["source_mono"], 1)
        self.assertEqual(diagnostics["original_channels"], 1)
        self.assertEqual(diagnostics["mono_channels"], 2)
        self.assertEqual(diagnostics["downmix_degenerate"], 1)
        rng = np.random.default_rng(39)
        pcm = rng.normal(size=4410).reshape(-1, 1)
        variants, _ = gt.prepare_inputs(pcm)
        np.testing.assert_array_equal(
            voice_audio.features(variants["original"], 44100),
            voice_audio.features(variants["mono"], 44100))

    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_channel_audit_real_segments_and_overlays(self):
        rows = load_csv(RAW / "channels.csv")
        self.assertEqual(len(rows), 12)
        drums = {row["segment_id"]: row for row in rows
                 if row["material"] == "drums"}
        overlays = {row["segment_id"]: row for row in rows
                    if row["material"] == "overlay"}
        self.assertEqual(set(drums), set(groove_data.TEST))
        self.assertEqual(set(overlays), set(groove_data.TEST))
        for segment in groove_data.TEST:
            drum = drums[segment]
            overlay = overlays[segment]
            self.assertEqual(drum["track"], segment)
            self.assertEqual(overlay["track"], "overlay/" + segment)
            self.assertEqual(int(drum["rate"]), 44100)
            self.assertEqual(int(overlay["rate"]), 44100)
            self.assertEqual(int(overlay["frames"]), 604800)
            self.assertEqual(float(overlay["seconds"]), 13.714286)
            self.assertEqual(int(overlay["source_channels"]), 2)
            self.assertEqual(int(overlay["original_channels"]), 2)
            self.assertEqual(int(overlay["mono_channels"]), 2)
            self.assertGreater(int(overlay["different_samples"]), 0)
            self.assertGreater(float(overlay["max_abs_channel_diff"]), 0.0)
            self.assertEqual(int(overlay["downmix_degenerate"]), 0)
            self.assertEqual(drum["source_pcm_sha256"],
                             drum["original_pcm_sha256"])
        mono_segments = {"drummer3/session1/11", "drummer9/session1/7"}
        for segment in groove_data.TEST:
            drum = drums[segment]
            if segment in mono_segments:
                self.assertEqual(int(drum["source_channels"]), 1)
                self.assertEqual(int(drum["original_channels"]), 1)
                self.assertEqual(int(drum["mono_channels"]), 2)
                self.assertEqual(int(drum["different_samples"]), 0)
                self.assertEqual(float(drum["max_abs_channel_diff"]), 0.0)
                self.assertEqual(int(drum["identical_channels"]), 1)
                self.assertEqual(int(drum["source_mono"]), 1)
                self.assertEqual(int(drum["downmix_degenerate"]), 1)
            else:
                self.assertEqual(int(drum["source_channels"]), 2)
                self.assertEqual(int(drum["original_channels"]), 2)
                self.assertEqual(int(drum["mono_channels"]), 2)
                self.assertGreater(int(drum["different_samples"]), 0)
                self.assertGreater(float(drum["max_abs_channel_diff"]), 0.0)
                self.assertEqual(int(drum["identical_channels"]), 0)
                self.assertEqual(int(drum["source_mono"]), 0)
                self.assertEqual(int(drum["downmix_degenerate"]), 0)


@unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
class ClosureAndAggregationTests(unittest.TestCase):
    def test_snapshot_closed_grid_and_original_bar_mapping(self):
        self.assertEqual(gt.TEST_BARS, (1, 9, 25, 33, 41, 49))
        records = groove_data.verify(TEMP_ROOT / "groove")
        tests = [row["id"] for row in records if row["split"] == "test"]
        self.assertEqual(tests, list(groove_data.TEST))
        rows = load_csv(SNAPSHOT)
        self.assertEqual(len(rows), EXPECTED_ROWS)
        self.assertEqual(header(SNAPSHOT), list(gt.SCORE_FIELDS))
        self.assertTrue(gt.validate_closure(rows))
        self.assertEqual(
            sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(sha256_file(BUILD / "groove_transfer.csv"),
                         EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(len({row["segment_id"] for row in rows}), 6)
        self.assertEqual({row["material"] for row in rows},
                         {"drums", "overlay"})
        self.assertEqual({row["input"] for row in rows},
                         {"original", "mono"})
        self.assertEqual({row["method"] for row in rows}, set(gt.METHODS))
        self.assertEqual({int(row["tolerance_ms"]) for row in rows},
                         {25, 50})
        for row in rows:
            self.assertEqual(
                row["track"],
                row["segment_id"] if row["material"] == "drums"
                else "overlay/" + row["segment_id"])
            if row["material"] == "drums" and row["family"] in gt.TONAL_FAMILIES:
                self.assertEqual(int(row["reference"]), 0)
                self.assertEqual(int(row["hits"]), 0)
            if row["material"] == "drums" and row["family"] in gt.DRUM_FAMILIES:
                self.assertLessEqual(int(row["hits"]), int(row["predicted"]))
                self.assertEqual(
                    int(row["false_positive"]),
                    int(row["predicted"]) - int(row["hits"]))

    def test_summary_denominators_overlay_partition_and_nondrum_counts(self):
        rows = load_csv(SNAPSHOT)
        summaries = load_csv(RAW / "summary.csv")
        self.assertEqual(len(summaries), 80)
        self.assertEqual(header(RAW / "summary.csv"), list(gt.SUMMARY_FIELDS))
        for summary in summaries:
            material = summary["material"]
            method = summary["method"]
            input_id = summary["input"]
            tolerance = int(summary["tolerance_ms"])
            scope = summary["scope"]
            families = gt.SCOPE_FAMILIES[scope]
            subset = [row for row in rows
                      if row["material"] == material
                      and row["method"] == method
                      and row["input"] == input_id
                      and int(row["tolerance_ms"]) == tolerance
                      and row["family"] in families]
            reference = sum(int(row["reference"]) for row in subset)
            predicted = sum(int(row["predicted"]) for row in subset)
            hits = sum(int(row["hits"]) for row in subset)
            false_positive = sum(int(row["false_positive"]) for row in subset)
            self.assertEqual(int(summary["reference"]), reference)
            self.assertEqual(int(summary["predicted"]), predicted)
            self.assertEqual(int(summary["hits"]), hits)
            self.assertEqual(int(summary["false_positive"]), false_positive)
            self.assertEqual(int(summary["false_negative"]), reference - hits)
            if scope == "drums_nondrum_outputs":
                self.assertEqual(reference, 0)
                self.assertEqual(hits, 0)
                self.assertEqual(summary["precision"], "")
                self.assertEqual(summary["recall"], "")
                self.assertEqual(summary["f1"], "")
            else:
                self.assertEqual(
                    float(summary["precision"]),
                    round(hits / predicted, 9) if predicted else "")
                self.assertEqual(
                    float(summary["recall"]),
                    round(hits / reference, 9) if reference else "")
                expected_f1 = (round(2 * hits / (reference + predicted), 9)
                               if reference + predicted else "")
                if expected_f1 == "":
                    self.assertEqual(summary["f1"], "")
                else:
                    self.assertAlmostEqual(float(summary["f1"]),
                                           expected_f1, places=12)
            if material == "drums" and scope == "drums4":
                self.assertEqual(reference, 1096)
            if material == "overlay" and scope == "tonal3":
                self.assertEqual(reference, 708)
            if material == "overlay" and scope == "drums4":
                self.assertEqual(reference, 544)
            if material == "overlay" and scope == "all7":
                self.assertEqual(reference, 1252)
        by_key = {(row["material"], row["method"], row["input"],
                   int(row["tolerance_ms"]), row["scope"]): row
                  for row in summaries}
        for material in gt.MATERIALS:
            for method in gt.METHODS:
                for input_id in gt.INPUTS:
                    for tolerance in gt.TOLERANCES:
                        if material == "overlay":
                            all7 = by_key[(material, method, input_id,
                                           tolerance, "all7")]
                            drums4 = by_key[(material, method, input_id,
                                             tolerance, "drums4")]
                            tonal3 = by_key[(material, method, input_id,
                                             tolerance, "tonal3")]
                            for field in ("reference", "predicted", "hits",
                                          "false_positive", "false_negative"):
                                self.assertEqual(
                                    int(all7[field]),
                                    int(drums4[field]) + int(tonal3[field]))
        orig25 = by_key[("drums", "orig", "original", 25, "drums4")]
        nondrum25 = by_key[("drums", "orig", "original", 25,
                            "drums_nondrum_outputs")]
        self.assertEqual(int(orig25["predicted"]), 729)
        self.assertEqual(int(nondrum25["predicted"]), 555)
        self.assertEqual(int(orig25["f1"] != ""), 1)
        self.assertEqual(
            round(2 * int(orig25["hits"]) /
                  (int(orig25["reference"]) + int(orig25["predicted"])), 9),
            float(orig25["f1"]))
        self.assertNotEqual(
            round(2 * int(orig25["hits"]) /
                  (int(orig25["reference"]) + int(orig25["predicted"])
                   + int(nondrum25["predicted"])), 9),
            float(orig25["f1"]))
        nondrum = load_csv(RAW / "nondrum_outputs.csv")
        self.assertEqual(len(nondrum), 288)
        self.assertEqual(header(RAW / "nondrum_outputs.csv"),
                         list(gt.NONDRUM_FIELDS))
        for row in nondrum:
            self.assertEqual(int(row["reference"]), 0)
            self.assertEqual(int(row["hits"]), 0)
            self.assertEqual(int(row["false_positive"]),
                             int(row["predicted"]))
        for summary in summaries:
            if summary["scope"] != "drums_nondrum_outputs":
                continue
            subset = [row for row in nondrum
                      if row["method"] == summary["method"]
                      and row["input"] == summary["input"]
                      and int(row["tolerance_ms"]) ==
                      int(summary["tolerance_ms"])]
            self.assertEqual(len(subset), 18)
            self.assertEqual(int(summary["predicted"]),
                             sum(int(row["predicted"]) for row in subset))

    def test_failures_and_per_drummer_gains_losses_closure(self):
        rows = load_csv(SNAPSHOT)
        failures = load_csv(RAW / "failures.csv")
        self.assertEqual(len(failures), 96)
        self.assertEqual(header(RAW / "failures.csv"), list(gt.FAILURE_FIELDS))
        recomputed = gt.failure_rows(rows)
        self.assertEqual(len(recomputed), 96)
        normalize_fields = (
            "case", "method", "input", "tolerance_ms", "material",
            "segment_id", "drummer", "track", "family", "reference",
            "predicted", "hits", "false_positive", "false_negative", "note")
        for stored, fresh in zip(failures, recomputed, strict=True):
            for field in normalize_fields:
                self.assertEqual(str(stored[field]), str(fresh[field]))
            if fresh["case"] == "drums_nondrum_outputs":
                subset = [row for row in rows
                          if row["material"] == "drums"
                          and row["method"] == fresh["method"]
                          and row["input"] == fresh["input"]
                          and int(row["tolerance_ms"]) ==
                          int(fresh["tolerance_ms"])
                          and row["family"] in gt.TONAL_FAMILIES]
                self.assertEqual(
                    fresh["predicted"],
                    sum(int(row["predicted"]) for row in subset))
                self.assertEqual(fresh["hits"], 0)
                self.assertEqual(fresh["reference"], 0)
            else:
                matches = [row for row in rows
                           if row["material"] == fresh["material"]
                           and row["track"] == fresh["track"]
                           and row["family"] == fresh["family"]
                           and row["method"] == fresh["method"]
                           and row["input"] == fresh["input"]
                           and int(row["tolerance_ms"]) ==
                           int(fresh["tolerance_ms"])]
                self.assertEqual(len(matches), 1)
                row = matches[0]
                for field in ("reference", "predicted", "hits",
                              "false_positive"):
                    self.assertEqual(fresh[field], int(row[field]))
                self.assertEqual(fresh["false_negative"],
                                 int(row["reference"]) - int(row["hits"]))
        by_key = {
            (row["segment_id"], row["material"], row["scope"],
             row["method"], row["input"], int(row["tolerance_ms"])): row
            for row in load_csv(RAW / "drummer_summary.csv")
        }
        self.assertEqual(len(by_key), 384)
        self.assertEqual(header(RAW / "drummer_summary.csv"),
                         list(gt.DRUMMER_FIELDS))
        self.assertEqual({row["drummer"] for row in by_key.values()},
                         {"drummer1", "drummer3", "drummer5", "drummer7",
                          "drummer8", "drummer9"})
        for key, row in by_key.items():
            segment, material, scope, method, input_id, tolerance = key
            base = by_key[(segment, material, scope, "orig", input_id,
                           tolerance)]
            self.assertEqual(
                int(row["delta_hits"]),
                int(row["hits"]) - int(base["hits"]))
            self.assertEqual(
                int(row["delta_predicted"]),
                int(row["predicted"]) - int(base["predicted"]))
            self.assertEqual(
                int(row["delta_false_positive"]),
                int(row["false_positive"]) - int(base["false_positive"]))
            self.assertEqual(
                int(row["delta_false_negative"]),
                int(row["false_negative"]) - int(base["false_negative"]))
            expected_delta = round(float(row["f1"]) - float(base["f1"]), 9)
            self.assertAlmostEqual(float(row["delta_f1"]), expected_delta,
                                   places=12)
            subset = [item for item in rows
                      if item["segment_id"] == segment
                      and item["material"] == material
                      and item["method"] == method
                      and item["input"] == input_id
                      and int(item["tolerance_ms"]) == tolerance
                      and item["family"] in gt.SCOPE_FAMILIES[scope]]
            self.assertEqual(int(row["reference"]),
                             sum(int(item["reference"]) for item in subset))
            self.assertEqual(int(row["predicted"]),
                             sum(int(item["predicted"]) for item in subset))
            self.assertEqual(int(row["hits"]),
                             sum(int(item["hits"]) for item in subset))
        new_rows = [row for row in by_key.values() if row["method"] != "orig"]
        self.assertTrue(any(int(row["delta_hits"]) > 0 for row in new_rows))
        self.assertTrue(any(int(row["delta_hits"]) < 0 for row in new_rows))
        self.assertTrue(any(int(row["delta_false_positive"]) > 0
                            for row in new_rows))
        self.assertTrue(any(int(row["delta_false_positive"]) < 0
                            for row in new_rows))


class ArtifactAndProtectionTests(unittest.TestCase):
    @unittest.skipUnless((AUDIT / "build/raw").is_dir(), "Requires the retained local study run and its original inputs")
    def test_build_and_two_fresh_recomputes_identical(self):
        self.assertEqual(sha256_file(SNAPSHOT), EXPECTED_SNAPSHOT_SHA256)
        self.assertEqual(sha256_file(BUILD / "groove_transfer.csv"),
                         EXPECTED_SNAPSHOT_SHA256)
        raw_names = {path.name for path in RAW.glob("*.csv")}
        self.assertEqual(raw_names, EXPECTED_RAW_FILES)
        expected_counts = {
            "channels.csv": 12,
            "models.csv": 4,
            "baseline_alignment.csv": 168,
            "summary.csv": 80,
            "nondrum_outputs.csv": 288,
            "drummer_summary.csv": 384,
            "failures.csv": 96,
        }
        field_map = {
            "channels.csv": gt.CHANNEL_FIELDS,
            "models.csv": gt.MODEL_FIELDS,
            "baseline_alignment.csv": gt.BASELINE_FIELDS,
            "summary.csv": gt.SUMMARY_FIELDS,
            "nondrum_outputs.csv": gt.NONDRUM_FIELDS,
            "drummer_summary.csv": gt.DRUMMER_FIELDS,
            "failures.csv": gt.FAILURE_FIELDS,
        }
        for name, count in expected_counts.items():
            self.assertEqual(len(load_csv(RAW / name)), count)
            self.assertEqual(header(RAW / name), list(field_map[name]))
        model_rows = {row["model_id"]: row
                      for row in load_csv(RAW / "models.csv")}
        self.assertEqual(set(model_rows), set(gt.METHODS))
        for row in model_rows.values():
            self.assertEqual(row["unchanged"], "1")
            self.assertEqual(row["sha256_before"], row["expected_sha256"])
            self.assertEqual(row["sha256_after"], row["expected_sha256"])
        relative_files = {"groove_transfer.csv"} | {
            "raw/" + name for name in EXPECTED_RAW_FILES}
        for recompute in ("recompute-1", "recompute-2"):
            root = AUDIT / recompute
            actual = {
                path.relative_to(root).as_posix()
                for path in root.rglob("*") if path.is_file()}
            self.assertEqual(actual, relative_files)
            for relative in relative_files:
                expected = ((SNAPSHOT if relative == "groove_transfer.csv"
                             else BUILD / relative).read_bytes())
                self.assertEqual((root / relative).read_bytes(), expected)
        self.assertEqual(
            sha256_file(DATA / gt.STUDY06_SNAPSHOT), gt.STUDY06_SHA256)
        self.assertEqual(
            sha256_file(ROOT / "local" / "voices.npz"),
            model_rows["orig"]["expected_sha256"])
        self.assertEqual(
            sha256_file(ROOT / "local" / "paired-voice-36" / "models"
                        / "mono.npz"),
            model_rows["mono36"]["expected_sha256"])
        self.assertEqual(
            sha256_file(ROOT / "local" / "paired-voice-36" / "models"
                        / "joint.npz"),
            model_rows["joint36"]["expected_sha256"])
        self.assertEqual(
            sha256_file(ROOT / "local" / "width-voice-38" / "models"
                        / "multi.npz"),
            model_rows["multi38"]["expected_sha256"])

    def test_refuses_existing_and_protected_outputs(self):
        AUDIT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="_test-guard-", dir=str(AUDIT)) as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            marker = existing / "marker.txt"
            marker.write_text("keep", encoding="utf8")
            with self.assertRaises(ValueError):
                gt.run(tmp / "no-root", tmp / "no-archive", existing)
            self.assertEqual(marker.read_text(encoding="utf8"), "keep")
            fresh = tmp / "fresh"
            snap = tmp / "fresh-snapshot.csv"
            snap.write_text("keep-snapshot", encoding="utf8")
            with self.assertRaises(ValueError):
                gt.run(tmp / "no-root", tmp / "no-archive", fresh, snap)
            self.assertFalse(fresh.exists())
            self.assertEqual(snap.read_text(encoding="utf8"),
                             "keep-snapshot")
            protected_out = DATA / "_unused-protected-out-39"
            self.assertFalse(protected_out.exists())
            with self.assertRaises(ValueError):
                gt.ensure_new_path(protected_out, "output directory",
                                   protected=gt._PROTECTED_OUTPUT_ROOTS)
            self.assertFalse(protected_out.exists())
            with self.assertRaises(ValueError):
                gt.ensure_new_path(marker, "snapshot")
            new_path = tmp / "not-created-yet"
            resolved = gt.ensure_new_path(new_path, "output directory",
                                          protected=gt._PROTECTED_OUTPUT_ROOTS)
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
