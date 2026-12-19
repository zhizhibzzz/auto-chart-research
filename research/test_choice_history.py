"""Synthetic and integration tests for Study 30 choice_history."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "choice-history-30"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import choice_history as ch  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
SCRIPT = ROOT / "research" / "choice_history.py"
DATA = ROOT / "research" / "data"


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def chart(rows):
    """Build events for [(measure, Fraction, [playable filenames])] with shared BGM times."""
    events = []
    for measure, fraction, names in rows:
        events.append((measure, fraction, "bgm.wav", 0))
        for name in names:
            events.append((measure, fraction, name, 1))
    return events


def make_group(charts, gid="G2"):
    members = list(charts)
    return {"group_id": gid, "size": len(members), "charts": members}


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class HistorySyntheticTests(unittest.TestCase):
    def test_exact_multisets_duplicates_and_blank_votes(self):
        a = chart([
            (1, Fraction(0, 1), []),                    # BGM-only instant: blank vote
            (1, Fraction(1, 2), ["a.wav", "a.wav"]),    # duplicate trigger at one instant
            (2, Fraction(0, 1), []),
        ])
        b = chart([
            (1, Fraction(0, 1), []),
            (1, Fraction(1, 2), ["a.wav"]),
            (2, Fraction(0, 1), []),
        ])
        rows, points, _ = ch.evaluate(
            {"A": a, "B": b}, [make_group(["A", "B"])],
            ks=(0,), methods=("sequence",), windows=(("full", 1, 56),))
        row = rows[0]
        self.assertEqual((row["instants"], row["total_votes"], row["buckets"]), (3, 6, 3))
        self.assertEqual((row["mode_votes"], row["errors"], row["error_rate"]),
                         (5, 1, 0.166666667))
        self.assertEqual((row["conflict_buckets"], row["conflict_bucket_votes"],
                          row["single_chart_bucket_votes"]), (1, 2, 0))
        self.assertEqual(ch.selection_token(Counter({"a.wav": 2, "b.wav": 1})),
                         (("a.wav", 2), ("b.wav", 1)))
        middle = [p for p in points if p["fraction"] == "1/2"]
        self.assertEqual([(p["chart"], p["selection"]) for p in middle],
                         [("A", "a.wav*2"), ("B", "a.wav")])
        self.assertEqual([p["is_error"] for p in middle], [1, 0])
        self.assertEqual(sum(p["is_error"] for p in points), row["errors"])

    def test_strict_past_no_current_or_future_leak_and_short_start(self):
        a = chart([
            (1, Fraction(0, 1), ["old_a.wav"]),
            (2, Fraction(0, 1), ["shared.wav"]),
            (3, Fraction(0, 1), ["current_a.wav"]),
            (4, Fraction(0, 1), ["future_a.wav"]),
        ])
        b = chart([
            (1, Fraction(0, 1), ["old_b.wav"]),
            (2, Fraction(0, 1), ["shared.wav"]),
            (3, Fraction(0, 1), ["current_b.wav"]),
            (4, Fraction(0, 1), ["future_b.wav"]),
        ])
        rows, points, _ = ch.evaluate(
            {"A": a, "B": b}, [make_group(["A", "B"])],
            ks=(1, 2, 4), methods=("sequence",), windows=(("probe", 3, 3),))
        by_k = {row["k"]: row for row in rows}
        self.assertEqual((by_k[1]["total_votes"], by_k[1]["mode_votes"],
                          by_k[1]["errors"], by_k[1]["conflict_buckets"]), (2, 1, 1, 1))
        self.assertEqual((by_k[2]["buckets"], by_k[2]["single_chart_bucket_votes"],
                          by_k[2]["errors"]), (2, 2, 0))
        self.assertEqual((by_k[4]["buckets"], by_k[4]["single_chart_bucket_votes"],
                          by_k[4]["errors"]), (2, 2, 0))
        for point in points:
            self.assertEqual((point["measure"], point["fraction"]), (3, "0"))
            self.assertNotIn("current_", point["history"])
            self.assertNotIn("future_", point["history"])
            if point["k"] == 1:
                self.assertEqual(point["history"], "shared.wav")
            if point["k"] == 2:
                expected = "old_a.wav ; shared.wav" if point["chart"] == "A" else "old_b.wav ; shared.wav"
                self.assertEqual(point["history"], expected)
            if point["k"] == 4:
                self.assertEqual(point["history"].count(" ; "), 1)
        self.assertEqual(len({(p["chart"], p["k"], p["history"]) for p in points}), 6)

    def test_tail_continues_full_history_instead_of_resetting(self):
        a = chart([
            (48, Fraction(0, 1), ["past_a.wav"]),
            (49, Fraction(0, 1), ["tail_a.wav"]),
        ])
        b = chart([
            (48, Fraction(0, 1), ["past_b.wav"]),
            (49, Fraction(0, 1), ["tail_b.wav"]),
        ])
        rows, points, _ = ch.evaluate(
            {"A": a, "B": b}, [make_group(["A", "B"])],
            ks=(1,), methods=("sequence",), windows=(("tail", 49, 56),))
        row = rows[0]
        self.assertEqual((row["instants"], row["total_votes"], row["buckets"]), (1, 2, 2))
        self.assertEqual((row["mode_votes"], row["errors"], row["single_chart_bucket_votes"],
                          row["conflict_buckets"]), (2, 0, 2, 0))
        histories = {p["chart"]: p["history"] for p in points}
        self.assertEqual(histories, {"A": "past_a.wav", "B": "past_b.wav"})
        self.assertTrue(all(p["single_chart_bucket"] == 1 for p in points))

    def test_single_chart_buckets_inflate_upper_bound(self):
        different = {
            "A": chart([(1, Fraction(0, 1), ["x.wav"]),
                        (2, Fraction(0, 1), ["p.wav"])]),
            "B": chart([(1, Fraction(0, 1), ["y.wav"]),
                        (2, Fraction(0, 1), ["q.wav"])]),
        }
        rows, points, _ = ch.evaluate(
            different, [make_group(["A", "B"])],
            ks=(1,), methods=("sequence",), windows=(("probe", 2, 2),))
        inflated = rows[0]
        self.assertEqual((inflated["total_votes"], inflated["mode_votes"],
                          inflated["errors"], inflated["buckets"],
                          inflated["single_chart_buckets"],
                          inflated["single_chart_bucket_votes"],
                          inflated["multi_chart_votes"], inflated["conflict_buckets"]),
                         (2, 2, 0, 2, 2, 2, 0, 0))
        self.assertEqual(inflated["multi_chart_error_rate"], "")
        self.assertTrue(all(p["single_chart_bucket"] == 1 for p in points))

        same_past = {
            "A": chart([(1, Fraction(0, 1), ["x.wav"]),
                        (2, Fraction(0, 1), ["p.wav"])]),
            "B": chart([(1, Fraction(0, 1), ["x.wav"]),
                        (2, Fraction(0, 1), ["q.wav"])]),
        }
        rows, points, _ = ch.evaluate(
            same_past, [make_group(["A", "B"])],
            ks=(1,), methods=("sequence",), windows=(("probe", 2, 2),))
        shared = rows[0]
        self.assertEqual((shared["total_votes"], shared["mode_votes"], shared["errors"],
                          shared["buckets"], shared["single_chart_bucket_votes"],
                          shared["multi_chart_votes"], shared["multi_chart_errors"],
                          shared["multi_chart_error_rate"], shared["conflict_buckets"]),
                         (2, 1, 1, 1, 0, 2, 1, 0.5, 1))
        self.assertEqual([(p["chart"], p["bucket_mode_selection"], p["is_error"])
                          for p in points],
                         [("A", "p.wav", 0), ("B", "p.wav", 1)])

    def test_count_control_uses_total_multiplicity_not_order(self):
        a = chart([
            (1, Fraction(0, 1), ["x.wav"]),
            (2, Fraction(0, 1), ["x.wav", "x.wav"]),
            (3, Fraction(0, 1), ["p.wav"]),
        ])
        b = chart([
            (1, Fraction(0, 1), ["x.wav", "x.wav"]),
            (2, Fraction(0, 1), ["x.wav"]),
            (3, Fraction(0, 1), ["q.wav"]),
        ])
        rows, points, _ = ch.evaluate(
            {"A": a, "B": b}, [make_group(["A", "B"])],
            ks=(2,), methods=("sequence", "count"), windows=(("probe", 3, 3),))
        by_method = {row["method"]: row for row in rows}
        seq, count = by_method["sequence"], by_method["count"]
        self.assertEqual((seq["total_votes"], seq["mode_votes"], seq["errors"],
                          seq["buckets"], seq["single_chart_bucket_votes"]),
                         (2, 2, 0, 2, 2))
        self.assertEqual((count["total_votes"], count["mode_votes"], count["errors"],
                          count["buckets"], count["conflict_buckets"]),
                         (2, 1, 1, 1, 1))
        self.assertLessEqual(seq["errors"], count["errors"])
        self.assertGreater(seq["buckets"], count["buckets"])
        seq_points = [p for p in points if p["method"] == "sequence"]
        count_points = [p for p in points if p["method"] == "count"]
        self.assertEqual({p["history"] for p in seq_points},
                         {"x.wav ; x.wav*2", "x.wav*2 ; x.wav"})
        self.assertEqual({p["history"] for p in count_points}, {"3"})


class SnapshotAndCliTests(unittest.TestCase):
    def run_cli(self, *args):
        env = os.environ.copy()
        parts = [str(ROOT / "research"), str(TEMP_ROOT / "libs"),
                 env.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(part for part in parts if part)
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, env=env)

    def test_snapshot_check_and_baselines(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Matches 29 choice_modes.csv", result.stdout)
        self.assertIn("OK - choice history: 32 rows, 2 groups, k=0/1/4/16", result.stdout)
        ch.check(DATA)
        rows = read_csv_rows(DATA / ch.SNAPSHOT)
        self.assertEqual(len(rows), 32)
        by_key = {(r["group_id"], r["window"], int(r["k"]), r["method"]): r for r in rows}
        expected_k0 = {
            ("G6", "full"): (657, 3942, 3103, 839),
            ("G6", "tail"): (48, 288, 256, 32),
            ("G2", "full"): (797, 1594, 1299, 295),
            ("G2", "tail"): (96, 192, 96, 96),
        }
        for key, expected in expected_k0.items():
            for method in ch.METHODS:
                row = by_key[(*key, 0, method)]
                self.assertEqual((int(row["instants"]), int(row["total_votes"]),
                                  int(row["mode_votes"]), int(row["errors"])), expected)
        g6 = by_key[("G6", "full", 16, "sequence")]
        self.assertEqual((int(g6["errors"]), int(g6["single_chart_bucket_votes"]),
                          int(g6["conflict_buckets"])), (17, 2413, 16))
        g6_count = by_key[("G6", "full", 16, "count")]
        self.assertEqual((int(g6_count["errors"]), int(g6_count["single_chart_bucket_votes"]),
                          int(g6_count["conflict_buckets"])), (93, 2101, 92))
        g2 = by_key[("G2", "full", 16, "sequence")]
        self.assertEqual((int(g2["errors"]), int(g2["single_chart_bucket_votes"]),
                          int(g2["conflict_buckets"])), (2, 1008, 2))
        g2_tail = by_key[("G2", "tail", 1, "sequence")]
        self.assertEqual((int(g2_tail["errors"]), int(g2_tail["buckets"]),
                          int(g2_tail["single_chart_bucket_votes"]),
                          int(g2_tail["conflict_buckets"])), (0, 192, 192, 0))
        g6_tail = by_key[("G6", "tail", 4, "sequence")]
        self.assertEqual((int(g6_tail["errors"]), int(g6_tail["conflict_buckets"]),
                          int(g6_tail["single_chart_bucket_votes"])), (0, 0, 53))

    @unittest.skipUnless(ARCHIVE.is_file(), "First Time archive required")
    def test_repeated_real_recompute_byte_identical_and_residuals(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        with temp_audit_dir("test-recompute-") as tmp:
            tmp = Path(tmp)
            out1, out2 = tmp / "out1", tmp / "out2"
            raw1, raw2 = tmp / "raw1", tmp / "raw2"
            first = self.run_cli("--first-time", ARCHIVE, "--out", out1, "--raw-out", raw1)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            self.assertIn("Matches snapshot bytes: choice_history.csv", first.stdout)
            second = self.run_cli("--first-time", ARCHIVE, "--out", out2, "--raw-out", raw2)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            self.assertIn("Matches snapshot bytes: choice_history.csv", second.stdout)
            summary1 = (out1 / ch.SNAPSHOT).read_bytes()
            summary2 = (out2 / ch.SNAPSHOT).read_bytes()
            snapshot = (DATA / ch.SNAPSHOT).read_bytes()
            self.assertEqual(summary1, summary2)
            self.assertEqual(summary2, snapshot)
            for name in ch.RAW_FILES:
                self.assertEqual((raw1 / name).read_bytes(), (raw2 / name).read_bytes(), name)
            self.assertEqual(len(read_csv_rows(out1 / ch.SNAPSHOT)), 32)
            points = read_csv_rows(raw1 / "history_points.csv")
            self.assertEqual(len(points), 48128)
            self.assertEqual(tuple(points[0].keys()), ch.POINT_FIELDS)
            buckets = read_csv_rows(raw1 / "residual_buckets.csv")
            self.assertEqual(len(buckets), 18)
            self.assertEqual(Counter(r["group_id"] for r in buckets),
                             {"G6": 16, "G2": 2})
            failures = read_csv_rows(raw1 / "residual_failures.csv")
            self.assertEqual(len(failures), 49)
            self.assertEqual(Counter((r["group_id"], r["window"]) for r in failures),
                             {("G6", "full"): 45, ("G2", "full"): 4})
            self.assertTrue(all(int(r["k"]) == 16 and r["method"] == "sequence"
                                and int(r["bucket_conflict"]) == 1 for r in failures))
            self.assertEqual(sum(int(r["is_error"]) for r in failures), 19)

    def test_cli_output_protection(self):
        snapshot = DATA / ch.SNAPSHOT
        before = snapshot.read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / ch.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli("--first-time", ARCHIVE, "--out", existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "history_points.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli("--first-time", ARCHIVE, "--out", fresh,
                                  "--raw-out", raw_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()], ["history_points.csv"])
            result = self.run_cli("--first-time", ARCHIVE, "--out", DATA)
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(snapshot.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
