"""Synthetic and integration tests for Study 32 choice_errors."""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "choice-errors-32"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import choice_errors as ce  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
SCRIPT = ROOT / "research" / "choice_errors.py"
DATA = ROOT / "research" / "data"


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def tok(*names):
    return tuple(sorted((str(name), int(count))
                        for name, count in Counter(names).items()))


def chart(rows):
    """Build events for [(measure, Fraction, [playable filenames])] with shared BGM."""
    events = []
    for measure, fraction, names in rows:
        events.append((measure, fraction, "bgm.wav", 0))
        for name in names:
            events.append((measure, fraction, name, 1))
    return events


def build_charts(times, mapping):
    charts = {}
    for name, sequence in mapping.items():
        if len(sequence) != len(times):
            raise ValueError(f"Token sequence length differs from times: {name}")
        rows = [(measure, fraction, names)
                for (measure, fraction), names in zip(times, sequence)]
        charts[name] = chart(rows)
    return charts


def make_group(charts, gid="G3"):
    members = list(charts)
    return {"group_id": gid, "size": len(members), "charts": members}


def find_summary(result, gid, scope, chart_name, window, k_text, method):
    matches = [row for row in result["rows"]
               if row["group_id"] == gid and row["scope"] == scope
               and row["chart"] == chart_name and row["window"] == window
               and str(row["k"]) == str(k_text) and row["method"] == method]
    if len(matches) != 1:
        raise AssertionError(f"Expected one summary row, found {len(matches)}")
    return matches[0]


def find_vote(result, chart_name, measure, fraction, k, method):
    matches = [row for row in result["votes"]
               if row["target_chart"] == chart_name
               and row["measure"] == measure
               and row["fraction"] == str(fraction)
               and int(row["k"]) == k and row["method"] == method]
    if len(matches) != 1:
        raise AssertionError(f"Expected one vote, found {len(matches)}: "
                             f"{chart_name} {measure}+{fraction} k={k} {method}")
    return matches[0]


def find_label_vote(result, chart_name, measure, fraction):
    matches = [row for row in result["label_votes"]
               if row["target_chart"] == chart_name
               and row["measure"] == measure
               and row["fraction"] == str(fraction)]
    if len(matches) != 1:
        raise AssertionError(f"Expected one label vote, found {len(matches)}")
    return matches[0]


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class ClassificationAndShortcutSyntheticTests(unittest.TestCase):
    def test_five_mutually_exclusive_classes_blank_multiplicity_and_single_subset(self):
        a = tok("a.wav")
        b = tok("b.wav")
        blank = ()
        duplicate = tok("a.wav", "a.wav")
        duplicate_b = tok("b.wav", "b.wav")
        ab = tok("a.wav", "b.wav")
        ac = tok("a.wav", "c.wav")
        self.assertEqual(ce.classify_pair(blank, blank), "match")
        self.assertEqual(ce.classify_pair(a, a), "match")
        self.assertEqual(ce.classify_pair(duplicate, duplicate), "match")
        self.assertEqual(ce.classify_pair(a, blank), "miss")
        self.assertEqual(ce.classify_pair(blank, a), "false")
        self.assertEqual(ce.classify_pair(duplicate, a), "count_error")
        self.assertEqual(ce.classify_pair(ab, a), "count_error")
        self.assertEqual(ce.classify_pair(duplicate, duplicate_b),
                         "multiset_error")
        self.assertEqual(ce.classify_pair(a, b), "multiset_error")
        self.assertEqual(ce.classify_pair(ab, ac), "multiset_error")
        with self.assertRaises(ValueError):
            ce.classify_pair(blank, ("a.wav", 1))

        breakdown = ce.error_breakdown(a, {
            a: Fraction(1, 2), blank: Fraction(1, 4), b: Fraction(1, 4)})
        self.assertEqual(breakdown["match"], Fraction(1, 2))
        self.assertEqual(breakdown["miss"], Fraction(1, 4))
        self.assertEqual(breakdown["false"], 0)
        self.assertEqual(breakdown["count_error"], 0)
        self.assertEqual(breakdown["multiset_error"], Fraction(1, 4))
        self.assertEqual(breakdown["single_multiset_error"], Fraction(1, 4))
        self.assertEqual(breakdown["error_total"], Fraction(1, 2))
        self.assertEqual(breakdown["score"], Fraction(1, 2))
        self.assertEqual(sum((breakdown[name] for name in ce.CLASSES),
                             Fraction(0)), 1)

        blank_breakdown = ce.error_breakdown(blank, {
            blank: Fraction(1, 3), a: Fraction(2, 3)})
        self.assertEqual((blank_breakdown["match"], blank_breakdown["false"],
                          blank_breakdown["miss"]),
                         (Fraction(1, 3), Fraction(2, 3), 0))

        duplicate_breakdown = ce.error_breakdown(duplicate, {
            duplicate_b: Fraction(1), a: Fraction(0)})
        error_zero = ce.error_breakdown(duplicate, {duplicate_b: Fraction(1)})
        self.assertEqual(error_zero["multiset_error"], 1)
        self.assertEqual(error_zero["single_multiset_error"], 0)
        self.assertEqual(duplicate_breakdown["count_error"], 0)
        count_breakdown = ce.error_breakdown(duplicate, {a: Fraction(1)})
        self.assertEqual((count_breakdown["count_error"],
                          count_breakdown["single_multiset_error"]), (1, 0))
        single_breakdown = ce.error_breakdown(a, {b: Fraction(1)})
        self.assertEqual((single_breakdown["multiset_error"],
                          single_breakdown["single_multiset_error"]), (1, 1))
        with self.assertRaises(ValueError):
            ce.error_breakdown(a, {a: Fraction(1, 2)})
        with self.assertRaises(ValueError):
            ce.error_breakdown(a, {})

    def test_label_shortcut_excludes_self_and_other_difficulty_letters(self):
        instant = (1, Fraction(0))
        members = ["5KN", "5KH", "7KN", "7KH", "14KN"]
        tokens = {
            "5KN": {instant: tok("target.wav")},
            "7KN": {instant: tok("a.wav")},
            "14KN": {instant: tok("b.wav")},
            "5KH": {instant: tok("c.wav")},
            "7KH": {instant: tok("d.wav")},
        }
        self.assertEqual(ce.same_label_donors("5KN", members),
                         ("7KN", "14KN"))
        self.assertEqual(ce.label_letter("14KH"), "H")
        pred = ce.label_predict("5KN", instant, tokens, members)
        self.assertEqual(pred["donors"], ("7KN", "14KN"))
        self.assertEqual(pred["letter"], "N")
        self.assertEqual(pred["distribution"],
                         {tok("a.wav"): Fraction(1, 2),
                          tok("b.wav"): Fraction(1, 2)})
        self.assertEqual(pred["mode_votes"], 1)
        self.assertEqual(pred["modes"], (tok("a.wav"), tok("b.wav")))

        # Target current/past/future and other-letter charts never enter donors.
        mutated = {name: dict(items) for name, items in tokens.items()}
        mutated["5KN"][instant] = tok("changed_target.wav")
        mutated["5KN"][(0, Fraction(0))] = tok("target_past.wav")
        mutated["5KN"][(2, Fraction(0))] = tok("target_future.wav")
        mutated["5KH"][instant] = tok("changed_h.wav")
        mutated["7KH"][instant] = tok("changed_h2.wav")
        mutated_pred = ce.label_predict("5KN", instant, mutated, members)
        self.assertEqual(mutated_pred, pred)

        tokens["7KN"][instant] = tok("a.wav")
        tokens["14KN"][instant] = tok("a.wav")
        same = ce.label_predict("5KN", instant, tokens, members)
        self.assertEqual(same["distribution"], {tok("a.wav"): Fraction(1)})

        # Explicit exclusion also works for H charts and rejects absent donors.
        members_h = ["5KH", "7KH", "14KH", "5KN"]
        tokens_h = {
            "5KH": {instant: tok("c.wav")},
            "7KH": {instant: tok("d.wav")},
            "14KH": {instant: tok("e.wav")},
            "5KN": {instant: tok("f.wav")},
        }
        self.assertEqual(ce.same_label_donors("14KH", members_h),
                         ("5KH", "7KH"))
        self.assertEqual(ce.label_predict("14KH", instant, tokens_h, members_h)
                         ["distribution"],
                         {tok("c.wav"): Fraction(1, 2),
                          tok("d.wav"): Fraction(1, 2)})
        with self.assertRaises(ValueError):
            ce.same_label_donors("5KA", ["5KA"])
        with self.assertRaises(ValueError):
            ce.same_label_donors("5KA", ["5KA", "7KH"])
        with self.assertRaises(ValueError):
            ce.label_letter("bad")

    def test_label_shortcut_blank_multiplicity_and_mode_ties(self):
        instant = (1, Fraction(0))
        members = ["5KN", "7KN", "14KN"]

        def predict(tokens):
            return ce.label_predict("5KN", instant, {
                "5KN": {instant: tokens[0]},
                "7KN": {instant: tokens[1]},
                "14KN": {instant: tokens[2]},
            }, members)

        blank_tie = predict((tok("x.wav"), (), tok("a.wav")))
        self.assertEqual(blank_tie["distribution"],
                         {(): Fraction(1, 2), tok("a.wav"): Fraction(1, 2)})
        self.assertEqual(blank_tie["modes"], ((), tok("a.wav")))
        self.assertEqual(blank_tie["mode_votes"], 1)
        duplicate_tie = predict((tok("x.wav"), tok("a.wav", "a.wav"),
                                 tok("a.wav")))
        self.assertEqual(duplicate_tie["distribution"],
                         {tok("a.wav"): Fraction(1, 2),
                          tok("a.wav", "a.wav"): Fraction(1, 2)})
        self.assertEqual(duplicate_tie["modes"],
                         (tok("a.wav"), tok("a.wav", "a.wav")))
        triple_tie = predict((tok("x.wav"), tok("a.wav"), tok("b.wav")))
        self.assertEqual(triple_tie["distribution"],
                         {tok("a.wav"): Fraction(1, 2),
                          tok("b.wav"): Fraction(1, 2)})
        two_members = ["5KN", "7KN", "14KN", "5KH"]
        tokens = {
            "5KN": {instant: tok("x.wav")},
            "7KN": {instant: tok("a.wav")},
            "14KN": {instant: tok()},
            "5KH": {instant: tok("ignored.wav")},
        }
        odd = ce.label_predict("5KN", instant, tokens, two_members)
        self.assertEqual(odd["distribution"],
                         {(): Fraction(1, 2), tok("a.wav"): Fraction(1, 2)})
        majority = ce.label_predict("5KN", instant, {
            "5KN": {instant: tok("x.wav")},
            "7KN": {instant: tok("a.wav")},
            "14KN": {instant: tok("a.wav")},
        }, members)
        self.assertEqual(majority["distribution"], {tok("a.wav"): Fraction(1)})
        self.assertEqual(majority["mode_votes"], 2)

    def test_ambiguity_subset_condition_and_zero_denominator_blank(self):
        instant = (1, Fraction(0))
        members = ["5KN", "7KN", "14KN"]
        tokens = {
            "5KN": {instant: tok("a.wav")},
            "7KN": {instant: tok("b.wav")},
            "14KN": {instant: tok("c.wav")},
        }
        info = ce.ambiguity_info("5KN", instant, tokens, members)
        self.assertIsNotNone(info)
        self.assertEqual(info["target_token_count"], 1)
        self.assertEqual(len(info["distinct"]), 2)
        tokens_same = {
            "5KN": {instant: tok("a.wav")},
            "7KN": {instant: tok("a.wav")},
            "14KN": {instant: tok("a.wav")},
        }
        self.assertIsNone(ce.ambiguity_info("5KN", instant, tokens_same, members))
        tokens_blank = {
            "5KN": {instant: tok()},
            "7KN": {instant: tok()},
            "14KN": {instant: tok("c.wav")},
        }
        self.assertIsNone(ce.ambiguity_info("5KN", instant, tokens_blank, members))
        tokens_count = {
            "5KN": {instant: tok("a.wav")},
            "7KN": {instant: tok("b.wav", "b.wav")},
            "14KN": {instant: tok("c.wav")},
        }
        self.assertIsNone(ce.ambiguity_info("5KN", instant, tokens_count, members))
        tokens_mult = {
            "5KN": {instant: tok("a.wav", "a.wav")},
            "7KN": {instant: tok("b.wav", "b.wav")},
            "14KN": {instant: tok("c.wav", "c.wav")},
        }
        info_mult = ce.ambiguity_info("5KN", instant, tokens_mult, members)
        self.assertIsNotNone(info_mult)
        self.assertEqual(info_mult["target_token_count"], 2)

        # Evaluate a fixed ambiguity subset with denominator 2 and score 1/2.
        times = [(1, Fraction(0))]
        charts = build_charts(times, {
            "5KN": [["a.wav"]], "7KN": [["a.wav"]], "14KN": [["b.wav"]],
        })
        result = ce.evaluate_errors(charts, [make_group(charts, "G3amb")],
                                    ks=(0,), methods=("A",),
                                    windows=(("probe", 1, 1),))
        group = find_summary(result, "G3amb", "group", "ALL", "probe", 0, "A")
        self.assertEqual((group["total_votes"], group["ambiguity_votes"],
                          group["ambiguity_score_exact"],
                          group["ambiguity_score_rate"]),
                         (3, 2, "1", 0.5))
        self.assertEqual((group["match_exact"], group["multiset_error_exact"],
                          group["single_multiset_error_exact"]),
                         ("1", "2", "2"))
        for chart_name, denom, score in (("5KN", 1, "1/2"),
                                         ("7KN", 1, "1/2")):
            row = find_summary(result, "G3amb", "chart", chart_name, "probe",
                               0, "A")
            self.assertEqual((row["ambiguity_votes"],
                              row["ambiguity_score_exact"],
                              row["ambiguity_score_rate"]),
                             (denom, score, 0.5))
            self.assertEqual(row["single_multiset_error_exact"], "1/2")
        failed = find_summary(result, "G3amb", "chart", "14KN", "probe", 0, "A")
        self.assertEqual((failed["ambiguity_votes"],
                          failed["ambiguity_score_exact"],
                          failed["ambiguity_score"],
                          failed["ambiguity_score_rate"]), (0, "", "", ""))
        self.assertEqual((failed["match_exact"], failed["multiset_error_exact"],
                          failed["single_multiset_error_exact"]),
                         ("0", "1", "1"))

        # Zero denominator: two same-letter charts cannot have >=2 donor tokens.
        charts_zero = build_charts(times, {
            "5KN": [["a.wav"]], "7KN": [["a.wav"]],
        })
        result_zero = ce.evaluate_errors(charts_zero,
                                         [make_group(charts_zero, "G2zero")],
                                         ks=(0,), methods=("A",),
                                         windows=(("probe", 1, 1),))
        for row in result_zero["rows"]:
            self.assertEqual((row["ambiguity_votes"],
                              row["ambiguity_score_exact"],
                              row["ambiguity_score"],
                              row["ambiguity_score_rate"]), (0, "", "", ""))
        for row in result_zero["label_votes"]:
            self.assertEqual(row["ambiguity_subset"], 0)
        for row in result["rows"]:
            class_total = sum((Fraction(row[f"{name}_exact"])
                               for name in ce.CLASSES), Fraction(0))
            self.assertEqual(class_total, int(row["total_votes"]))


class PredictionAndClosureSyntheticTests(unittest.TestCase):
    def test_evaluate_errors_c_vs_b_gain_closure_blank_and_tie(self):
        times = [(1, Fraction(0)), (1, Fraction(1, 4)),
                 (1, Fraction(1, 2))]
        charts = build_charts(times, {
            "5KN": [["a.wav"], ["x.wav"], []],
            "7KN": [["a.wav"], ["x.wav"], []],
            "14KN": [["b.wav"], [], []],
        })
        result = ce.evaluate_errors(charts, [make_group(charts, "G3cb")],
                                    ks=(1,), methods=ce.METHODS,
                                    windows=(("probe", 1, 1),))
        b_vote = find_vote(result, "5KN", 1, Fraction(1, 4), 1, "B")
        c_vote = find_vote(result, "5KN", 1, Fraction(1, 4), 1, "C")
        self.assertEqual(b_vote["prediction_distribution"],
                         "<blank>:1/2 ; x.wav:1/2")
        self.assertEqual(c_vote["prediction_distribution"], "x.wav:1")
        self.assertEqual((b_vote["match_exact"], b_vote["miss_exact"],
                          b_vote["false_exact"], b_vote["score_exact"]),
                         ("1/2", "1/2", "0", "1/2"))
        self.assertEqual((c_vote["match_exact"], c_vote["miss_exact"],
                          c_vote["false_exact"], c_vote["score_exact"]),
                         ("1", "0", "0", "1"))
        row_b = find_summary(result, "G3cb", "chart", "5KN", "probe", 1, "B")
        row_c = find_summary(result, "G3cb", "chart", "5KN", "probe", 1, "C")
        self.assertEqual((row_c["cb_miss_reduction_exact"],
                          row_c["cb_false_reduction_exact"],
                          row_c["cb_count_reduction_exact"],
                          row_c["cb_multiset_reduction_exact"],
                          row_c["cb_total_reduction_exact"],
                          row_c["cb_improved_votes"],
                          row_c["cb_worsened_votes"],
                          row_c["cb_unchanged_votes"]),
                         ("1/2", "0", "0", "0", "1/2", 1, 0, 2))
        self.assertEqual(Fraction(row_c["cb_total_reduction_exact"]),
                         Fraction(row_c["score_exact"])
                         - Fraction(row_b["score_exact"]))
        # Blank target exercises false-press mass and blank ties.
        blank_vote = find_vote(result, "14KN", 1, Fraction(1, 4), 1, "B")
        self.assertEqual((blank_vote["target_selection"],
                          blank_vote["false_exact"],
                          blank_vote["prediction_distribution"]),
                         ("<blank>", "1", "x.wav:1"))
        label_5kn = find_label_vote(result, "5KN", 1, Fraction(1, 4))
        self.assertEqual(label_5kn["prediction_distribution"],
                         "<blank>:1/2 ; x.wav:1/2")
        self.assertEqual((label_5kn["match_exact"], label_5kn["miss_exact"]),
                         ("1/2", "1/2"))
        label_14kn = find_label_vote(result, "14KN", 1, Fraction(1, 4))
        self.assertEqual((label_14kn["target_selection"],
                          label_14kn["match_exact"],
                          label_14kn["false_exact"],
                          label_14kn["prediction_distribution"]),
                         ("<blank>", "0", "1", "x.wav:1"))

        rows = result["rows"]
        for method in ce.METHODS:
            for row in rows:
                if row["method"] != method:
                    continue
                self.assertEqual(sum((Fraction(row[f"{name}_exact"])
                                      for name in ce.CLASSES), Fraction(0)),
                                 int(row["total_votes"]))
                self.assertEqual(row["score_exact"], row["match_exact"])
        for vote in result["votes"]:
            self.assertEqual(sum((Fraction(vote[f"{name}_exact"])
                                  for name in ce.CLASSES), Fraction(0)), 1)
        for record in result["cb_votes"]:
            total = sum((Fraction(record[f"cb_{name}_reduction_exact"])
                         for name in ("miss", "false", "count",
                                      "multiset")), Fraction(0))
            self.assertEqual(total,
                             Fraction(record["cb_total_reduction_exact"]))
            self.assertEqual(total,
                             Fraction(record["delta_score_C_minus_B_exact"]))
        self.assertEqual(len(result["improvements"]), 2)
        self.assertEqual(len(result["losses"]), 0)

    def test_evaluate_errors_c_vs_b_loss_closure(self):
        times = [(1, Fraction(0)), (1, Fraction(1, 4)),
                 (1, Fraction(1, 2))]
        charts = build_charts(times, {
            "5KN": [["a.wav"], ["y.wav"], ["z.wav"]],
            "7KN": [["a.wav"], [], ["z.wav"]],
            "14KN": [["b.wav"], ["y.wav"], []],
        })
        result = ce.evaluate_errors(charts, [make_group(charts, "G3loss")],
                                    ks=(1,), methods=ce.METHODS,
                                    windows=(("probe", 1, 1),))
        b_vote = find_vote(result, "5KN", 1, Fraction(1, 4), 1, "B")
        c_vote = find_vote(result, "5KN", 1, Fraction(1, 4), 1, "C")
        self.assertEqual(b_vote["prediction_distribution"],
                         "<blank>:1/2 ; y.wav:1/2")
        self.assertEqual(c_vote["prediction_distribution"], "<blank>:1")
        row_c = find_summary(result, "G3loss", "chart", "5KN", "probe", 1, "C")
        self.assertEqual((row_c["cb_miss_reduction_exact"],
                          row_c["cb_total_reduction_exact"],
                          row_c["cb_improved_votes"],
                          row_c["cb_worsened_votes"]),
                         ("-1/2", "-1/2", 0, 1))
        self.assertEqual(len(result["losses"]), 1)
        self.assertEqual(len(result["improvements"]), 0)
        record = result["losses"][0]
        self.assertEqual((record["B_score_exact"], record["C_score_exact"],
                          record["delta_score_C_minus_B_exact"],
                          record["is_loss"]),
                         ("1/2", "0", "-1/2", 1))

    def test_strict_past_and_target_current_future_invariance(self):
        times = [(1, Fraction(0)), (1, Fraction(1, 4)),
                 (2, Fraction(0)), (2, Fraction(1, 4))]
        base_mapping = {
            "5KN": [["p.wav"], ["q.wav"], ["cur.wav"], ["fut.wav"]],
            "7KN": [["p.wav"], ["q.wav"], ["o1.wav"], ["d1f.wav"]],
            "14KN": [[], [], ["o2.wav"], ["d2f.wav"]],
        }
        variants = {
            "base": base_mapping,
            "current": {**base_mapping,
                        "5KN": [["p.wav"], ["q.wav"], ["changed.wav"],
                                ["fut.wav"]]},
            "future": {**base_mapping,
                       "5KN": [["p.wav"], ["q.wav"], ["cur.wav"],
                               ["changed_future.wav", "extra.wav"]],
                       "7KN": [["p.wav"], ["q.wav"], ["o1.wav"],
                               ["donor_future.wav"]]},
        }
        results = {}
        for name, mapping in variants.items():
            charts = build_charts(times, mapping)
            results[name] = ce.evaluate_errors(
                charts, [make_group(charts, "G3past")],
                ks=(0, 1, 2, 4), methods=ce.METHODS,
                windows=(("probe", 2, 2),))
        prediction_fields = ("prediction_distribution", "nearest_donors",
                             "mode_tie_count")
        for k in (0, 1, 2, 4):
            for method in ce.METHODS:
                base = find_vote(results["base"], "5KN", 2, Fraction(0), k,
                                 method)
                for name in ("current", "future"):
                    changed = find_vote(results[name], "5KN", 2, Fraction(0),
                                        k, method)
                    self.assertEqual(
                        {field: changed[field] for field in prediction_fields},
                        {field: base[field] for field in prediction_fields},
                        f"{name} k={k} {method}")
                current = find_vote(results["current"], "5KN", 2, Fraction(0),
                                    k, method)
                future = find_vote(results["future"], "5KN", 2, Fraction(0),
                                   k, method)
                self.assertEqual(current["target_selection"], "changed.wav")
                self.assertEqual(future["target_selection"], "cur.wav")
                for field in ("score_exact", "match_exact", "miss_exact",
                              "false_exact", "count_error_exact",
                              "multiset_error_exact",
                              "single_multiset_error_exact",
                              "ambiguity_subset"):
                    self.assertEqual(future[field], base[field],
                                     f"future {field} k={k} {method}")
        for name in ("base", "current", "future"):
            base_label = find_label_vote(results["base"], "5KN", 2, Fraction(0))
            label = find_label_vote(results[name], "5KN", 2, Fraction(0))
            self.assertEqual(label["prediction_distribution"],
                             base_label["prediction_distribution"])
            self.assertEqual(label["label_donors"], "7KN|14KN")
        self.assertEqual(
            find_label_vote(results["current"], "5KN", 2, Fraction(0))
            ["target_selection"], "changed.wav")
        # Confirm the future mutation really changes a later row.
        later = find_vote(results["future"], "5KN", 2, Fraction(1, 4), 0, "A")
        self.assertEqual(later["target_selection"],
                         "changed_future.wav | extra.wav")


class SnapshotAndCliTests(unittest.TestCase):
    def run_cli(self, *args):
        env = os.environ.copy()
        parts = [str(ROOT / "research"), str(TEMP_ROOT / "libs"),
                 env.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(part for part in parts if part)
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, env=env)

    def test_snapshot_check_matches_31_and_known_baselines(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("Matches Study 31 snapshot exactly: 240/240 scores",
                      result.stdout)
        self.assertIn("OK - choice errors: 260 rows", result.stdout)
        ce.check(DATA)
        rows = read_csv_rows(DATA / ce.SNAPSHOT)
        self.assertEqual(len(rows), 260)
        self.assertEqual(sum(1 for r in rows if r["method"] == "L"), 20)
        self.assertEqual(sum(1 for r in rows if r["method"] in ce.METHODS), 240)
        by_key = {(r["group_id"], r["scope"], r["chart"], r["window"],
                   r["k"], r["method"]): r for r in rows}
        baseline = read_csv_rows(DATA / ce.BASELINE_31)
        for row in baseline:
            key = (row["group_id"], row["scope"], row["chart"], row["window"],
                   row["k"], row["method"])
            self.assertEqual(by_key[key]["score_exact"], row["score_exact"])
        g6_k0 = by_key[("G6", "group", "ALL", "full", "0", "A")]
        self.assertEqual((g6_k0["score_exact"], g6_k0["match_exact"],
                          g6_k0["miss_exact"], g6_k0["false_exact"],
                          g6_k0["count_error_exact"],
                          g6_k0["multiset_error_exact"],
                          g6_k0["single_multiset_error_exact"]),
                         ("14392/5", "14392/5", "507/2", "360", "1821/5",
                          "859/10", "321/5"))
        g6_k16c = by_key[("G6", "group", "ALL", "full", "16", "C")]
        self.assertEqual((g6_k16c["cb_miss_reduction_exact"],
                          g6_k16c["cb_false_reduction_exact"],
                          g6_k16c["cb_count_reduction_exact"],
                          g6_k16c["cb_multiset_reduction_exact"],
                          g6_k16c["cb_single_reduction_exact"],
                          g6_k16c["cb_total_reduction_exact"],
                          g6_k16c["cb_improved_votes"],
                          g6_k16c["cb_worsened_votes"]),
                         ("-39/2", "15/2", "29/6", "149/6", "125/6",
                          "53/3", "74", "47"))
        self.assertEqual(by_key[("G6", "group", "ALL", "full", "none", "L")]
                         ["score_exact"], "2701")
        self.assertEqual(by_key[("G6", "group", "ALL", "tail", "none", "L")]
                         ["score_exact"], "224")
        for gid, window, score in (("G2", "full", "1004"),
                                   ("G2", "tail", "0")):
            for k in ("0", "1", "4", "16"):
                for method in ce.METHODS:
                    row = by_key[(gid, "group", "ALL", window, k, method)]
                    self.assertEqual(row["score_exact"], score)
            self.assertEqual(by_key[(gid, "group", "ALL", window, "none", "L")]
                             ["score_exact"], score)
        for k in ("0", "1", "4", "16"):
            for method in ce.METHODS:
                tail = by_key[("G6", "group", "ALL", "tail", k, method)]
                self.assertEqual((tail["score_exact"], tail["total_votes"],
                                  tail["ambiguity_votes"],
                                  tail["ambiguity_score_exact"]),
                                 ("256", "288", "0", ""))
        self.assertEqual(
            (by_key[("G6", "group", "ALL", "full", "16", "C")]
             ["ambiguity_votes"],
             by_key[("G6", "group", "ALL", "full", "16", "C")]
             ["ambiguity_score_exact"],
             by_key[("G6", "group", "ALL", "full", "none", "L")]
             ["ambiguity_score_exact"]),
            ("10", "9", "8"))

    def test_check_rejects_tampered_snapshot(self):
        with temp_audit_dir("test-tamper-") as tmp:
            tmp = Path(tmp)
            for name in (ce.SNAPSHOT, ce.BASELINE_31, "choice_modes.csv"):
                shutil.copyfile(DATA / name, tmp / name)
            rows = read_csv_rows(DATA / ce.SNAPSHOT)

            def tamper(key, field, value):
                mutated = [dict(row) for row in rows]
                for row in mutated:
                    if (row["group_id"], row["scope"], row["chart"],
                            row["window"], row["k"],
                            row["method"]) == key:
                        row[field] = value
                        break
                with (tmp / ce.SNAPSHOT).open("w", encoding="utf-8-sig",
                                               newline="") as handle:
                    writer = csv.DictWriter(
                        handle, fieldnames=list(ce.SUMMARY_FIELDS),
                        lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(mutated)
                with self.assertRaises(ValueError):
                    ce.check(tmp)

            tamper(("G6", "group", "ALL", "full", "16", "C"),
                   "cb_total_reduction_exact", "0")
            tamper(("G6", "group", "ALL", "full", "16", "C"),
                   "miss_exact", "0")
            tamper(("G2", "group", "ALL", "full", "0", "A"),
                   "ambiguity_score_exact", "0")
            tamper(("G6", "group", "ALL", "full", "none", "L"),
                   "score_exact", "0")

    @unittest.skipUnless(ARCHIVE.is_file(), "First Time archive required")
    def test_repeated_real_recompute_byte_identical_and_raw_details(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        with temp_audit_dir("test-recompute-") as tmp:
            tmp = Path(tmp)
            out1, out2 = tmp / "out1", tmp / "out2"
            raw1, raw2 = tmp / "raw1", tmp / "raw2"
            first = self.run_cli("--first-time", ARCHIVE, "--out", out1,
                                 "--raw-out", raw1)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            self.assertIn("Matches snapshot bytes: choice_errors.csv",
                          first.stdout)
            second = self.run_cli("--first-time", ARCHIVE, "--out", out2,
                                  "--raw-out", raw2)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            self.assertIn("Matches snapshot bytes: choice_errors.csv",
                          second.stdout)
            summary1 = (out1 / ce.SNAPSHOT).read_bytes()
            summary2 = (out2 / ce.SNAPSHOT).read_bytes()
            snapshot = (DATA / ce.SNAPSHOT).read_bytes()
            self.assertEqual(summary1, summary2)
            self.assertEqual(summary2, snapshot)
            for name in ce.RAW_FILES:
                self.assertEqual((raw1 / name).read_bytes(),
                                 (raw2 / name).read_bytes(), name)
            summary_rows = read_csv_rows(out1 / ce.SNAPSHOT)
            self.assertEqual(len(summary_rows), 260)
            votes = read_csv_rows(raw1 / "vote_errors.csv")
            label_votes = read_csv_rows(raw1 / "label_votes.csv")
            cb_votes = read_csv_rows(raw1 / "cb_vote_reductions.csv")
            improvements = read_csv_rows(raw1 / "cb_improvements.csv")
            losses = read_csv_rows(raw1 / "cb_losses.csv")
            ambiguity = read_csv_rows(raw1 / "ambiguity_votes.csv")
            self.assertEqual(len(votes), 72192)
            self.assertEqual(len(label_votes), 6016)
            self.assertEqual(len(cb_votes), 24064)
            self.assertEqual((len(improvements), len(losses)), (314, 119))
            self.assertEqual(len(ambiguity), 10)
            self.assertEqual(tuple(votes[0].keys()), ce.VOTE_FIELDS)
            self.assertEqual(tuple(label_votes[0].keys()),
                             ce.LABEL_VOTE_FIELDS)
            self.assertEqual(tuple(cb_votes[0].keys()), ce.CB_VOTE_FIELDS)
            self.assertEqual(tuple(improvements[0].keys()), ce.CB_VOTE_FIELDS)
            self.assertEqual(tuple(losses[0].keys()), ce.CB_VOTE_FIELDS)
            self.assertEqual(tuple(ambiguity[0].keys()), ce.AMBIGUITY_FIELDS)
            self.assertEqual(improvements,
                             [row for row in cb_votes
                              if int(row["is_improvement"]) == 1])
            self.assertEqual(losses,
                             [row for row in cb_votes
                              if int(row["is_loss"]) == 1])

            class_fields = ("match_exact", "miss_exact", "false_exact",
                            "count_error_exact", "multiset_error_exact")
            by_summary = {(row["group_id"], row["scope"], row["chart"],
                           row["window"], row["k"], row["method"]): row
                          for row in summary_rows}
            aggregated = defaultdict(lambda: {name: Fraction(0)
                                              for name in ce.CLASSES})
            for vote in votes:
                self.assertEqual(sum((Fraction(vote[name])
                                      for name in class_fields), Fraction(0)), 1)
                key = (vote["group_id"], vote["window"], vote["k"],
                       vote["method"])
                for name, field in zip(ce.CLASSES, class_fields):
                    aggregated[key][name] += Fraction(vote[field])
            for key, sums in aggregated.items():
                gid, window, k, method = key
                row = by_summary[(gid, "group", "ALL", window, k, method)]
                for name in ce.CLASSES:
                    self.assertEqual(Fraction(row[f"{name}_exact"]), sums[name])
            label_agg = defaultdict(lambda: {name: Fraction(0)
                                             for name in ce.CLASSES})
            for vote in label_votes:
                self.assertEqual(sum((Fraction(vote[name])
                                      for name in class_fields), Fraction(0)), 1)
                key = (vote["group_id"], vote["window"])
                for name, field in zip(ce.CLASSES, class_fields):
                    label_agg[key][name] += Fraction(vote[field])
            for (gid, window), sums in label_agg.items():
                row = by_summary[(gid, "group", "ALL", window, ce.LABEL_K,
                                  ce.LABEL_METHOD)]
                for name in ce.CLASSES:
                    self.assertEqual(Fraction(row[f"{name}_exact"]), sums[name])
            for record in cb_votes:
                reductions = sum((Fraction(record[
                    f"cb_{name}_reduction_exact"])
                    for name in ("miss", "false", "count", "multiset")),
                    Fraction(0))
                self.assertEqual(reductions,
                                 Fraction(record["cb_total_reduction_exact"]))
                self.assertEqual(reductions,
                                 Fraction(record["delta_score_C_minus_B_exact"]))
                self.assertEqual(Fraction(record["delta_score_C_minus_B_exact"]),
                                 Fraction(record["C_score_exact"])
                                 - Fraction(record["B_score_exact"]))
            # Ten fixed ambiguity votes appear in each of 12 A/B/C configs,
            # and once in the shortcut detail file.
            self.assertEqual(sum(1 for vote in votes
                                 if int(vote["ambiguity_subset"]) == 1), 120)
            self.assertEqual(sum(1 for vote in label_votes
                                 if int(vote["ambiguity_subset"]) == 1), 10)

    def test_cli_output_protection(self):
        snapshot = DATA / ce.SNAPSHOT
        before = snapshot.read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / ce.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli("--first-time", ARCHIVE, "--out", existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "vote_errors.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli("--first-time", ARCHIVE, "--out", fresh,
                                  "--raw-out", raw_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["vote_errors.csv"])
            result = self.run_cli("--first-time", ARCHIVE, "--out", DATA)
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(before, snapshot.read_bytes())


if __name__ == "__main__":
    unittest.main()
