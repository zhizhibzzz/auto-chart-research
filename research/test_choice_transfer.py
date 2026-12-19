"""Synthetic and integration tests for Study 31 choice_transfer."""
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
AUDIT = ROOT / "local" / "choice-transfer-31"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import choice_history as ch  # noqa: E402
import choice_transfer as ct  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
SCRIPT = ROOT / "research" / "choice_transfer.py"
DATA = ROOT / "research" / "data"


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def tok(*names):
    return tuple(sorted((str(name), int(count))
                        for name, count in Counter(names).items()))


def chart(rows):
    """Build events for [(measure, Fraction, [playable filenames])] with shared BGM times."""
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


def find_vote(result, chart_name, measure, fraction, k, method):
    matches = [vote for vote in result["votes"]
               if vote["target_chart"] == chart_name
               and vote["measure"] == measure
               and vote["fraction"] == str(fraction)
               and int(vote["k"]) == k and vote["method"] == method]
    if len(matches) != 1:
        raise AssertionError(f"Expected one vote, found {len(matches)}: "
                             f"{chart_name} {measure}+{fraction} k={k} {method}")
    return matches[0]


def find_summary(result, scope, chart_name, window, k, method, gid=None):
    matches = [row for row in result["rows"]
               if row["scope"] == scope and row["chart"] == chart_name
               and row["window"] == window and int(row["k"]) == k
               and row["method"] == method
               and (gid is None or row["group_id"] == gid)]
    if len(matches) != 1:
        raise AssertionError(f"Expected one summary row, found {len(matches)}")
    return matches[0]


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class DistanceAndPredictionSyntheticTests(unittest.TestCase):
    def test_distance_definitions_a_b_c_and_nearest_tie_retention(self):
        duplicate = (("a.wav", 2),)
        blank = ()
        single = tok("a.wav")
        self.assertEqual(ct.multiset_l1(duplicate, single), 1)
        self.assertEqual(ct.multiset_l1(single, blank), 1)
        self.assertEqual(ct.multiset_l1(tok("a.wav"), tok("b.wav")), 2)
        target_past = (duplicate, blank)
        donor1_past = (blank, duplicate)
        donor2_past = (single, single)
        # A ignores temporal arrangement (equal total counts); B/C see both
        # positions; C also sees sample identity beyond counts.
        self.assertEqual(ct.history_distance(target_past, donor1_past, "A"), 0)
        self.assertEqual(ct.history_distance(target_past, donor2_past, "A"), 0)
        self.assertEqual(ct.history_distance(target_past, donor1_past, "B"), 4)
        self.assertEqual(ct.history_distance(target_past, donor2_past, "B"), 2)
        self.assertEqual(ct.history_distance(target_past, donor1_past, "C"), 4)
        self.assertEqual(ct.history_distance(target_past, donor2_past, "C"), 2)
        for method in ct.METHODS:
            self.assertEqual(ct.history_distance((), (), method), 0)
        self.assertEqual(ct.history_distance((tok("a.wav"),), (tok("b.wav"),), "B"), 0)
        self.assertEqual(ct.history_distance((tok("a.wav"),), (tok("b.wav"),), "C"), 2)

        times = [(1, Fraction(0)), (1, Fraction(1, 4)),
                 (1, Fraction(1, 2)), (2, Fraction(0))]
        charts = build_charts(times, {
            "T": [[], ["a.wav", "a.wav"], [], ["target.wav"]],
            "D1": [[], [], ["a.wav", "a.wav"], ["d1.wav"]],
            "D2": [[], ["a.wav"], ["a.wav"], ["d2.wav"]],
        })
        result = ct.evaluate(charts, [make_group(charts)], ks=(2,),
                             methods=ct.METHODS, windows=(("probe", 2, 2),))
        row_a = find_summary(result, "chart", "T", "probe", 2, "A")
        self.assertEqual((row_a["total_votes"], row_a["score_exact"],
                          row_a["unique_nearest_votes"],
                          row_a["mode_tie_votes"],
                          row_a["no_correct_donor_votes"],
                          row_a["reachable_upper_votes"]),
                         (1, "0", 0, 1, 1, 0))
        vote_a = find_vote(result, "T", 2, 0, 2, "A")
        self.assertEqual((vote_a["nearest_count"], vote_a["nearest_donors"],
                          vote_a["donor_distances"], vote_a["mode_votes"],
                          vote_a["mode_tie_count"], vote_a["mode_tokens"],
                          vote_a["prediction_distribution"], vote_a["score_exact"],
                          vote_a["unique_nearest"], vote_a["mode_tie"],
                          vote_a["no_correct_donor"], vote_a["reachable_upper"]),
                         (2, "D1|D2", "D1:0 ; D2:0", 1, 2,
                          "d1.wav ; d2.wav", "d1.wav:1/2 ; d2.wav:1/2",
                          "0", 0, 1, 1, 0))
        for method, distance in (("B", "D1:4 ; D2:2"), ("C", "D1:4 ; D2:2")):
            row = find_summary(result, "chart", "T", "probe", 2, method)
            self.assertEqual((row["score_exact"], row["unique_nearest_votes"],
                              row["mode_tie_votes"], row["no_correct_donor_votes"],
                              row["reachable_upper_votes"]), ("0", 1, 0, 1, 0))
            vote = find_vote(result, "T", 2, 0, 2, method)
            self.assertEqual((vote["nearest_donors"], vote["donor_distances"],
                              vote["mode_tokens"], vote["prediction_distribution"],
                              vote["unique_nearest"], vote["mode_tie"]),
                             ("D2", distance, "d2.wav", "d2.wav:1", 1, 0))

        # C distinguishes sample names even when A/B see identical counts.
        times2 = [(1, Fraction(0)), (2, Fraction(0))]
        charts2 = build_charts(times2, {
            "T": [["a.wav"], ["target.wav"]],
            "D1": [["a.wav"], ["good.wav"]],
            "D2": [["b.wav"], ["other.wav"]],
        })
        result2 = ct.evaluate(charts2, [make_group(charts2)], ks=(1,),
                              methods=("A", "B", "C"), windows=(("probe", 2, 2),))
        self.assertEqual(find_vote(result2, "T", 2, 0, 1, "A")["nearest_donors"],
                         "D1|D2")
        self.assertEqual(find_vote(result2, "T", 2, 0, 1, "B")["nearest_donors"],
                         "D1|D2")
        self.assertEqual(find_vote(result2, "T", 2, 0, 1, "C")["nearest_donors"],
                         "D1")

    def test_k0_unconditional_voting_fractional_expectation_and_ties(self):
        times = [(1, Fraction(0))]
        charts = build_charts(times, {
            "T": [["a.wav"]], "D1": [["a.wav"]], "D2": [["a.wav"]],
            "D3": [["b.wav"]], "D4": [["b.wav"]],
        })
        result = ct.evaluate(charts, [make_group(charts, "G5")], ks=(0,),
                             methods=ct.METHODS, windows=(("probe", 1, 1),))
        group_rows = [find_summary(result, "group", "ALL", "probe", 0, method, "G5")
                      for method in ct.METHODS]
        for row in group_rows:
            self.assertEqual((row["total_votes"], row["score_exact"],
                              row["score_rate"], row["k0_score_exact"],
                              row["gain_vs_k0_exact"], row["loss_vs_k0_exact"],
                              row["net_vs_k0_exact"], row["unique_nearest_votes"],
                              row["mode_tie_votes"], row["no_correct_donor_votes"],
                              row["reachable_upper_votes"]),
                             (5, "3/2", 0.3, "3/2", "0", "0", "0", 0, 3, 0, 5))
        for other in group_rows[1:]:
            self.assertEqual({key: value for key, value in group_rows[0].items()
                              if key != "method"},
                             {key: value for key, value in other.items()
                              if key != "method"})
        target_row = find_summary(result, "chart", "T", "probe", 0, "A", "G5")
        self.assertEqual((target_row["score_exact"],
                          target_row["unique_nearest_votes"],
                          target_row["mode_tie_votes"],
                          target_row["no_correct_donor_votes"],
                          target_row["reachable_upper_votes"]),
                         ("1/2", 0, 1, 0, 1))
        minority_row = find_summary(result, "chart", "D3", "probe", 0, "A", "G5")
        self.assertEqual((minority_row["score_exact"],
                          minority_row["mode_tie_votes"],
                          minority_row["no_correct_donor_votes"],
                          minority_row["reachable_upper_votes"]),
                         ("0", 0, 0, 1))
        distributions = []
        for method in ct.METHODS:
            vote = find_vote(result, "T", 1, 0, 0, method)
            self.assertEqual((vote["nearest_count"], vote["nearest_donors"],
                              vote["donor_distances"], vote["mode_votes"],
                              vote["mode_tie_count"], vote["mode_tokens"],
                              vote["prediction_distribution"], vote["score_exact"],
                              vote["k0_score_exact"], vote["delta_score_exact"],
                              vote["unique_nearest"], vote["mode_tie"],
                              vote["no_correct_donor"], vote["reachable_upper"]),
                             (4, "D1|D2|D3|D4", "D1:0 ; D2:0 ; D3:0 ; D4:0", 2, 2,
                              "a.wav ; b.wav", "a.wav:1/2 ; b.wav:1/2",
                              "1/2", "1/2", "0", 0, 1, 0, 1))
            distributions.append(vote["prediction_distribution"])
        self.assertEqual(len(set(distributions)), 1)
        minority_vote = find_vote(result, "D3", 1, 0, 0, "B")
        self.assertEqual((minority_vote["target_selection"],
                          minority_vote["mode_tokens"],
                          minority_vote["prediction_distribution"],
                          minority_vote["score_exact"],
                          minority_vote["no_correct_donor"],
                          minority_vote["reachable_upper"]),
                         ("b.wav", "a.wav", "a.wav:1", "0", 0, 1))

    def test_duplicates_blank_tokens_and_full_match(self):
        times = [(1, Fraction(0)), (1, Fraction(1, 4))]
        charts = build_charts(times, {
            "M1": [["a.wav", "a.wav"], []],
            "M2": [["a.wav"], []],
        })
        result = ct.evaluate(charts, [make_group(charts, "G2x")], ks=(0,),
                             methods=("A",), windows=(("probe", 1, 1),))
        duplicate_vote = [vote for vote in result["votes"]
                          if vote["target_chart"] == "M1"
                          and vote["fraction"] == "0"][0]
        single_vote = [vote for vote in result["votes"]
                       if vote["target_chart"] == "M2"
                       and vote["fraction"] == "0"][0]
        self.assertEqual((duplicate_vote["target_selection"],
                          duplicate_vote["mode_tokens"],
                          duplicate_vote["prediction_distribution"],
                          duplicate_vote["score_exact"]),
                         ("a.wav*2", "a.wav", "a.wav:1", "0"))
        self.assertEqual((single_vote["target_selection"],
                          single_vote["mode_tokens"],
                          single_vote["prediction_distribution"],
                          single_vote["score_exact"]),
                         ("a.wav", "a.wav*2", "a.wav*2:1", "0"))
        blank_votes = [vote for vote in result["votes"]
                       if vote["fraction"] == "1/4"]
        self.assertEqual(len(blank_votes), 2)
        for vote in blank_votes:
            self.assertEqual((vote["target_selection"], vote["mode_tokens"],
                              vote["prediction_distribution"], vote["score_exact"],
                              vote["no_correct_donor"], vote["reachable_upper"]),
                             ("<blank>", "<blank>", "<blank>:1", "1", 0, 1))
        row = find_summary(result, "chart", "M1", "probe", 0, "A", "G2x")
        self.assertEqual((row["total_votes"], row["score_exact"],
                          row["score_rate"], row["unique_nearest_votes"],
                          row["mode_tie_votes"], row["no_correct_donor_votes"],
                          row["reachable_upper_votes"]),
                         (2, "1", 0.5, 2, 0, 1, 1))

    def test_blank_donor_minority_and_blank_mode(self):
        times = [(1, Fraction(0))]
        charts = build_charts(times, {
            "T": [[]], "D1": [["a.wav"]], "D2": [["a.wav"]],
            "D3": [[]], "D4": [["c.wav"]],
        })
        result = ct.evaluate(charts, [make_group(charts, "G5b")], ks=(0,),
                             methods=("A",), windows=(("probe", 1, 1),))
        row = find_summary(result, "chart", "T", "probe", 0, "A", "G5b")
        self.assertEqual((row["score_exact"], row["unique_nearest_votes"],
                          row["mode_tie_votes"], row["no_correct_donor_votes"],
                          row["reachable_upper_votes"]), ("0", 0, 0, 0, 1))
        vote = find_vote(result, "T", 1, 0, 0, "A")
        self.assertEqual((vote["target_selection"], vote["mode_votes"],
                          vote["mode_tie_count"], vote["mode_tokens"],
                          vote["prediction_distribution"], vote["score_exact"],
                          vote["no_correct_donor"], vote["reachable_upper"]),
                         ("<blank>", 2, 1, "a.wav", "a.wav:1", "0", 0, 1))
        self.assertIn("D3=<blank>", vote["nearest_donor_votes"])
        self.assertIn("D1=a.wav", vote["nearest_donor_votes"])

        matching_charts = build_charts(times, {
            "T": [[]], "D1": [[]], "D2": [[]], "D3": [["a.wav"]],
        })
        matching = ct.evaluate(matching_charts,
                               [make_group(matching_charts, "G4b")], ks=(0,),
                               methods=("A",), windows=(("probe", 1, 1),))
        match_vote = find_vote(matching, "T", 1, 0, 0, "A")
        self.assertEqual((match_vote["target_selection"], match_vote["mode_tokens"],
                          match_vote["prediction_distribution"],
                          match_vote["mode_votes"], match_vote["mode_tie_count"],
                          match_vote["score_exact"], match_vote["no_correct_donor"],
                          match_vote["reachable_upper"]),
                         ("<blank>", "<blank>", "<blank>:1", 2, 1,
                          "1", 0, 1))

        # Direct prediction check: blank participates in mode ties.
        tokens = {"T": {times[0]: tok()},
                  "D1": {times[0]: tok()}, "D2": {times[0]: tok()},
                  "D3": {times[0]: tok("a.wav")}, "D4": {times[0]: tok("a.wav")}}
        pred = ct.predict("T", times[0], tokens, times, {times[0]: 0},
                          0, "A", ["T", "D1", "D2", "D3", "D4"])
        self.assertEqual(pred["distribution"],
                         {(): Fraction(1, 2), tok("a.wav"): Fraction(1, 2)})
        self.assertEqual(pred["modes"], ((), tok("a.wav")))

    def test_target_current_and_future_changes_do_not_alter_prediction(self):
        times = [(1, Fraction(0)), (1, Fraction(1, 4)),
                 (2, Fraction(0)), (2, Fraction(1, 4))]
        base_mapping = {
            "T": [["p.wav"], ["q.wav"], ["cur.wav"], ["fut.wav"]],
            "D1": [["p.wav"], ["q.wav"], ["o1.wav"], ["d1f.wav"]],
            "D2": [[], [], ["o2.wav"], ["d2f.wav"]],
        }
        base_charts = build_charts(times, base_mapping)
        times_full, tokens = ch.prepare_group(base_charts, ["T", "D1", "D2"])
        index = {instant: pos for pos, instant in enumerate(times_full)}
        target_instant = (2, Fraction(0))
        future_instant = (2, Fraction(1, 4))
        base_pred = ct.predict("T", target_instant, tokens, times_full, index,
                               2, "C", ["T", "D1", "D2"])
        changed_tokens = {name: dict(mapping) for name, mapping in tokens.items()}
        changed_tokens["T"][target_instant] = tok("changed.wav")
        changed_tokens["T"][future_instant] = tok("changed_future.wav", "extra.wav")
        changed_tokens["D1"][future_instant] = tok("donor_future.wav")
        changed_pred = ct.predict("T", target_instant, changed_tokens, times_full,
                                  index, 2, "C", ["T", "D1", "D2"])
        self.assertEqual(base_pred, changed_pred)
        self.assertEqual(base_pred["distribution"], {tok("o1.wav"): Fraction(1)})

        variants = {
            "base": base_mapping,
            "current": {**base_mapping, "T": [["p.wav"], ["q.wav"],
                                               ["changed.wav"], ["fut.wav"]]},
            "future": {**base_mapping, "T": [["p.wav"], ["q.wav"],
                                              ["cur.wav"],
                                              ["changed_future.wav", "extra.wav"]]},
            "oracle_current": {**base_mapping, "T": [["p.wav"], ["q.wav"],
                                                      ["o1.wav"], ["future2.wav"]]},
        }
        results = {}
        for name, mapping in variants.items():
            charts = build_charts(times, mapping)
            results[name] = ct.evaluate(charts, [make_group(charts, "G3")],
                                        ks=(0, 1, 2, 4), methods=ct.METHODS,
                                        windows=(("probe", 2, 2),))
        prediction_fields = (
            "nearest_count", "nearest_donors", "nearest_donor_votes",
            "donor_distances", "mode_votes", "mode_tie_count", "mode_tokens",
            "prediction_distribution",
        )
        for k in (0, 1, 2, 4):
            for method in ct.METHODS:
                baseline = find_vote(results["base"], "T", 2, Fraction(0), k, method)
                for name in ("current", "future", "oracle_current"):
                    changed = find_vote(results[name], "T", 2, Fraction(0), k, method)
                    self.assertEqual(
                        {field: changed[field] for field in prediction_fields},
                        {field: baseline[field] for field in prediction_fields},
                        f"{name} k={k} {method}")
                current = find_vote(results["current"], "T", 2, Fraction(0), k, method)
                future = find_vote(results["future"], "T", 2, Fraction(0), k, method)
                oracle = find_vote(results["oracle_current"], "T", 2,
                                   Fraction(0), k, method)
                self.assertEqual(current["target_selection"], "changed.wav")
                self.assertEqual(future["target_selection"], "cur.wav")
                self.assertEqual(oracle["target_selection"], "o1.wav")
                self.assertEqual(current["score_exact"], baseline["score_exact"])
                self.assertEqual(future["score_exact"], baseline["score_exact"])
                expected_oracle = "1" if k > 0 else "1/2"
                self.assertEqual(oracle["score_exact"], expected_oracle)
        # Confirm the future-token mutation actually changed future rows.
        future_vote = find_vote(results["future"], "T", 2, Fraction(1, 4), 0, "A")
        self.assertEqual(future_vote["target_selection"],
                         "changed_future.wav | extra.wav")

    def test_tail_boundary_uses_full_history_without_reset(self):
        times = [(48, Fraction(0)), (49, Fraction(0)),
                 (56, Fraction(3, 4)), (57, Fraction(0))]
        charts = build_charts(times, {
            "T": [["a.wav"], ["tcur.wav"], ["end_t.wav"], ["out_t.wav"]],
            "D1": [["a.wav"], ["d1cur.wav"], ["end_d1.wav"], ["out_d1.wav"]],
            "D2": [[], ["d2cur.wav"], ["end_d2.wav"], ["out_d2.wav"]],
        })
        members = ["T", "D1", "D2"]
        full_times, tokens = ch.prepare_group(charts, members)
        self.assertEqual(full_times, [(48, Fraction(0)), (49, Fraction(0)),
                                      (56, Fraction(3, 4))])
        index = {instant: pos for pos, instant in enumerate(full_times)}
        pred49 = ct.predict("T", (49, Fraction(0)), tokens, full_times, index,
                            4, "C", members)
        self.assertEqual(pred49["target_past"], (tok("a.wav"),))
        pred56 = ct.predict("T", (56, Fraction(3, 4)), tokens, full_times, index,
                            4, "C", members)
        self.assertEqual(pred56["target_past"],
                         (tok("a.wav"), tok("tcur.wav")))
        self.assertEqual(pred56["nearest"], ("D1",))
        pred56_k1 = ct.predict("T", (56, Fraction(3, 4)), tokens, full_times,
                               index, 1, "C", members)
        self.assertEqual(pred56_k1["target_past"], (tok("tcur.wav"),))

        result = ct.evaluate(charts, [make_group(charts, "G3")],
                             ks=(0, 1, 4), methods=ct.METHODS,
                             windows=(("tail", 49, 56),))
        measures = {vote["measure"] for vote in result["votes"]}
        self.assertEqual(measures, {49, 56})
        for method in ct.METHODS:
            row = find_summary(result, "chart", "T", "tail", 1, method, "G3")
            self.assertEqual((row["instants"], row["total_votes"],
                              row["score_exact"], row["unique_nearest_votes"]),
                             (2, 2, "0", 1))
            vote49 = find_vote(result, "T", 49, Fraction(0), 1, method)
            self.assertEqual((vote49["nearest_donors"],
                              vote49["prediction_distribution"],
                              vote49["unique_nearest"]),
                             ("D1", "d1cur.wav:1", 1))
            vote49_k4 = find_vote(result, "T", 49, Fraction(0), 4, method)
            self.assertEqual((vote49_k4["nearest_donors"],
                              vote49_k4["prediction_distribution"],
                              vote49_k4["unique_nearest"]),
                             ("D1", "d1cur.wav:1", 1))
            vote49_k0 = find_vote(result, "T", 49, Fraction(0), 0, method)
            self.assertEqual((vote49_k0["nearest_donors"],
                              vote49_k0["prediction_distribution"],
                              vote49_k0["mode_tie_count"],
                              vote49_k0["unique_nearest"],
                              vote49_k0["mode_tie"]),
                             ("D1|D2", "d1cur.wav:1/2 ; d2cur.wav:1/2",
                              2, 0, 1))
            vote56_k1 = find_vote(result, "T", 56, Fraction(3, 4), 1, method)
            self.assertEqual(vote56_k1["nearest_donors"], "D1|D2")


class SnapshotAndCliTests(unittest.TestCase):
    def run_cli(self, *args):
        env = os.environ.copy()
        parts = [str(ROOT / "research"), str(TEMP_ROOT / "libs"),
                 env.get("PYTHONPATH", "")]
        env["PYTHONPATH"] = os.pathsep.join(part for part in parts if part)
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                              cwd=ROOT, capture_output=True, text=True, env=env)

    def test_snapshot_check_and_known_baselines(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("G2 control matches 1004/1594 full and 0/192 tail",
                      result.stdout)
        self.assertIn("OK - choice transfer: 240 rows", result.stdout)
        ct.check(DATA)
        rows = read_csv_rows(DATA / ct.SNAPSHOT)
        self.assertEqual(len(rows), 240)
        by_key = {(r["group_id"], r["scope"], r["chart"], r["window"],
                   int(r["k"]), r["method"]): r for r in rows}
        self.assertEqual(sum(1 for r in rows if r["group_id"] == "G6"
                             and r["scope"] == "chart"), 144)
        self.assertEqual(sum(1 for r in rows if r["group_id"] == "G2"
                             and r["scope"] == "chart"), 48)
        g6_full = by_key[("G6", "group", "ALL", "full", 0, "A")]
        self.assertEqual((g6_full["score_exact"], int(g6_full["total_votes"]),
                          int(g6_full["unique_nearest_votes"]),
                          int(g6_full["mode_tie_votes"]),
                          int(g6_full["no_correct_donor_votes"]),
                          int(g6_full["reachable_upper_votes"]),
                          Fraction(g6_full["gain_vs_k0_exact"])), 
                         ("14392/5", 3942, 0, 248, 395, 3547, 0))
        self.assertEqual(g6_full["score_rate"], "0.730187722")
        for k in ct.KS:
            for method in ct.METHODS:
                tail = by_key[("G6", "group", "ALL", "tail", k, method)]
                self.assertEqual((tail["score_exact"],
                                  int(tail["total_votes"]),
                                  Fraction(tail["gain_vs_k0_exact"]),
                                  Fraction(tail["loss_vs_k0_exact"]),
                                  int(tail["no_correct_donor_votes"]),
                                  int(tail["reachable_upper_votes"])),
                                 ("256", 288, 0, 0, 32, 256))
                g2_full = by_key[("G2", "group", "ALL", "full", k, method)]
                self.assertEqual((Fraction(g2_full["score_exact"]),
                                  int(g2_full["total_votes"])),
                                 (Fraction(1004), 1594))
                self.assertEqual(Fraction(g2_full["score_exact"])
                                 / int(g2_full["total_votes"]),
                                 Fraction(1004, 1594))
                self.assertEqual(g2_full["score_rate"], "0.629861982")
                g2_tail = by_key[("G2", "group", "ALL", "tail", k, method)]
                self.assertEqual((Fraction(g2_tail["score_exact"]),
                                  int(g2_tail["total_votes"])),
                                 (Fraction(0), 192))
        # k=0 A/B/C identical except method label; k=1 A/B also identical
        # because both reduce to absolute single-instant count difference.
        for gid in ("G6", "G2"):
            scopes = [("group", "ALL")] + [("chart", name)
                                           for name in ct.EXPECTED_GROUPS[gid]]
            for window, _, _ in ct.WINDOWS:
                for scope, chart in scopes:
                    for k in (0, 1):
                        base = by_key[(gid, scope, chart, window, k, "A")]
                        for method in ("B", "C"):
                            if k == 1 and method == "C":
                                continue
                            other = by_key[(gid, scope, chart, window, k, method)]
                            self.assertEqual(
                                {key: value for key, value in base.items()
                                 if key != "method"},
                                {key: value for key, value in other.items()
                                 if key != "method"},
                                f"{gid} {scope} {chart} {window} k={k} {method}")

    def test_check_rejects_tampered_snapshot(self):
        with temp_audit_dir("test-tamper-") as tmp:
            tmp = Path(tmp)
            shutil.copyfile(DATA / "choice_modes.csv", tmp / "choice_modes.csv")
            rows = read_csv_rows(DATA / ct.SNAPSHOT)
            for row in rows:
                if (row["group_id"], row["scope"], row["window"],
                        row["k"], row["method"]) == ("G6", "group", "full",
                                                     "0", "A"):
                    row["gain_vs_k0_exact"] = "1"
                    break
            with (tmp / ct.SNAPSHOT).open("w", encoding="utf-8-sig",
                                           newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(ct.SUMMARY_FIELDS),
                                        lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                ct.check(tmp)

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
            self.assertIn("Matches snapshot bytes: choice_transfer.csv",
                          first.stdout)
            second = self.run_cli("--first-time", ARCHIVE, "--out", out2,
                                  "--raw-out", raw2)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            self.assertIn("Matches snapshot bytes: choice_transfer.csv",
                          second.stdout)
            summary1 = (out1 / ct.SNAPSHOT).read_bytes()
            summary2 = (out2 / ct.SNAPSHOT).read_bytes()
            snapshot = (DATA / ct.SNAPSHOT).read_bytes()
            self.assertEqual(summary1, summary2)
            self.assertEqual(summary2, snapshot)
            for name in ct.RAW_FILES:
                self.assertEqual((raw1 / name).read_bytes(),
                                 (raw2 / name).read_bytes(), name)
            summary_rows = read_csv_rows(out1 / ct.SNAPSHOT)
            self.assertEqual(len(summary_rows), 240)
            votes = read_csv_rows(raw1 / "transfer_votes.csv")
            self.assertEqual(len(votes), 72192)
            self.assertEqual(tuple(votes[0].keys()), ct.VOTE_FIELDS)
            improvements = read_csv_rows(raw1 / "improvements.csv")
            failures = read_csv_rows(raw1 / "failures.csv")
            self.assertEqual((len(improvements), len(failures)), (3506, 1656))
            self.assertEqual(tuple(improvements[0].keys()), ct.VOTE_FIELDS)
            self.assertEqual(tuple(failures[0].keys()), ct.VOTE_FIELDS)
            self.assertEqual(improvements, [row for row in votes
                                            if Fraction(row["delta_score_exact"]) > 0])
            self.assertEqual(failures, [row for row in votes
                                        if Fraction(row["delta_score_exact"]) < 0])

            by_config = defaultdict(list)
            for vote in votes:
                key = (vote["group_id"], vote["window"], int(vote["k"]),
                       vote["method"])
                by_config[key].append(vote)
                score = Fraction(vote["score_exact"])
                k0_score = Fraction(vote["k0_score_exact"])
                delta = Fraction(vote["delta_score_exact"])
                self.assertEqual(delta, score - k0_score)
                self.assertLessEqual(score, int(vote["reachable_upper"]))
                self.assertEqual(int(vote["no_correct_donor"])
                                 + int(vote["reachable_upper"]), 1)
                self.assertIn(int(vote["mode_tie_count"]), (1, 2, 3, 4, 5))
                self.assertEqual(int(vote["unique_nearest"]),
                                 int(int(vote["nearest_count"]) == 1))
                self.assertEqual(int(vote["mode_tie"]),
                                 int(int(vote["mode_tie_count"]) > 1))
            for row in summary_rows:
                key = (row["group_id"], row["window"], int(row["k"]),
                       row["method"])
                selected = by_config[key]
                if row["scope"] == "chart":
                    selected = [vote for vote in selected
                                if vote["target_chart"] == row["chart"]]
                self.assertEqual(len(selected), int(row["total_votes"]))
                score = sum((Fraction(vote["score_exact"]) for vote in selected),
                            Fraction(0))
                k0_score = sum((Fraction(vote["k0_score_exact"]) for vote in selected),
                               Fraction(0))
                deltas = [Fraction(vote["delta_score_exact"]) for vote in selected]
                gain = sum((delta for delta in deltas if delta > 0), Fraction(0))
                loss = sum((delta for delta in deltas if delta < 0), Fraction(0))
                self.assertEqual(Fraction(row["score_exact"]), score)
                self.assertEqual(Fraction(row["k0_score_exact"]), k0_score)
                self.assertEqual(Fraction(row["gain_vs_k0_exact"]), gain)
                self.assertEqual(Fraction(row["loss_vs_k0_exact"]), loss)
                self.assertEqual(Fraction(row["net_vs_k0_exact"]),
                                 score - k0_score)
                for field, source in (
                        ("unique_nearest_votes", "unique_nearest"),
                        ("mode_tie_votes", "mode_tie"),
                        ("no_correct_donor_votes", "no_correct_donor"),
                        ("reachable_upper_votes", "reachable_upper")):
                    self.assertEqual(int(row[field]),
                                     sum(int(vote[source]) for vote in selected))

            # G6 tail final diagnosis: k>0 prediction distributions and scores
            # coincide vote-by-vote with k=0 despite changed nearest sets.
            tail_base = {}
            for vote in votes:
                if vote["group_id"] == "G6" and vote["window"] == "tail" \
                        and vote["k"] == "0" and vote["method"] == "A":
                    tail_base[(vote["target_chart"], vote["measure"],
                               vote["fraction"])] = (
                        vote["prediction_distribution"], vote["score_exact"])
            tail_changed = 0
            for vote in votes:
                if vote["group_id"] != "G6" or vote["window"] != "tail":
                    continue
                reference = tail_base[(vote["target_chart"], vote["measure"],
                                       vote["fraction"])]
                if (vote["prediction_distribution"], vote["score_exact"]) != reference:
                    tail_changed += 1
            self.assertEqual(tail_changed, 0)

    def test_cli_output_protection(self):
        snapshot = DATA / ct.SNAPSHOT
        before = snapshot.read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / ct.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli("--first-time", ARCHIVE, "--out", existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "transfer_votes.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli("--first-time", ARCHIVE, "--out", fresh,
                                  "--raw-out", raw_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["transfer_votes.csv"])
            result = self.run_cli("--first-time", ARCHIVE, "--out", DATA)
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(snapshot.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
