"""Synthetic and real-archive tests for Study 34 mix_choice_coverage."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "local" / "mix-choice-34"
TEMP_ROOT = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "auto-first-time-eval"
for _path in (ROOT / "research", TEMP_ROOT / "libs"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import mix_choice_coverage as mc  # noqa: E402

ARCHIVE = TEMP_ROOT / "source.zip"
MODEL = ROOT / "local" / "voices.npz"
SCRIPT = ROOT / "research" / "mix_choice_coverage.py"
DATA = ROOT / "research" / "data"


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def temp_audit_dir(prefix):
    AUDIT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(AUDIT))


class SyntheticVoteAndReferenceTests(unittest.TestCase):
    def _charts(self):
        # Same full-event filenames per chart; playable flags differ.
        specs = [
            (1, Fraction(0), ("b_kick_a.wav", "b_kick_b.wav", "b_oh_a.wav",
                              "b_hoo_x.wav"), {"CA": (1, 1, 0, 0), "CB": (1, 1, 0, 0)}),
            (1, Fraction(1, 4), ("b_kick_a.wav", "b_oh_a.wav"),
             {"CA": (1, 1), "CB": (1, 1)}),
            (1, Fraction(1, 2), ("b_kick_a.wav", "b_oh_a.wav"),
             {"CA": (1, 0), "CB": (0, 1)}),
            (1, Fraction(3, 4), ("b_kick_a.wav", "b_oh_a.wav"),
             {"CA": (0, 0), "CB": (0, 0)}),
            (2, Fraction(0), ("b_kick_a.wav",), {"CA": (1,), "CB": (1,)}),
        ]
        charts = {"CA": [], "CB": []}
        for measure, fraction, filenames, flags in specs:
            for index, filename in enumerate(filenames):
                for chart in charts:
                    charts[chart].append((measure, fraction, filename,
                                          flags[chart][index]))
        return charts

    def test_duplicate_family_merged_both_selected_and_opposite_votes(self):
        charts = self._charts()
        group = {"group_id": "GX", "size": 2, "charts": ["CA", "CB"]}
        records, unknown, unknown_rows, instants = mc.collect_group_pairs(charts, group)
        self.assertEqual(len(instants), 5)
        self.assertEqual(len(records), 4)
        self.assertEqual(Counter(r["vote_class"] for r in records),
                         Counter(consistent=1, no_vote=2, conflict=1))
        by_inst = {(r["measure"], r["fraction"]): r for r in records}
        # Duplicate kick samples merged into one family, one pair, one vote per chart.
        r0 = by_inst[(1, "0")]
        self.assertEqual((r0["family_a"], r0["family_b"]), ("kick", "oh"))
        self.assertEqual((r0["votes_a"], r0["votes_b"]), (2, 0))
        self.assertEqual(r0["selected_family"], "kick")
        self.assertEqual(r0["directions"], {"CA": "kick", "CB": "kick"})
        # Both families playable => no vote.
        self.assertEqual(by_inst[(1, "1/4")]["vote_class"], "no_vote")
        # Opposite chart directions => conflict.
        rc = by_inst[(1, "1/2")]
        self.assertEqual(rc["vote_class"], "conflict")
        self.assertEqual((rc["votes_a"], rc["votes_b"], rc["selected_family"]),
                         (1, 1, ""))
        self.assertEqual(rc["directions"], {"CA": "kick", "CB": "oh"})
        # Both pure background => no vote.
        self.assertEqual(by_inst[(1, "3/4")]["vote_class"], "no_vote")
        # Unknown family hoo excluded from pairs but counted.
        self.assertEqual(unknown["total_events"], 11)
        self.assertEqual(unknown["recognized_events"], 10)
        self.assertEqual(unknown["unknown_events"], 1)
        self.assertEqual(unknown["instants_with_unknown"], 1)
        self.assertEqual(unknown["instants_with_recognized_pair"], 4)
        self.assertEqual(unknown["kept_recognized_pairs"], 4)
        self.assertEqual(unknown["all_family_pair_candidates"], 6)
        self.assertEqual(unknown["excluded_pair_candidates"], 2)
        self.assertEqual(unknown_rows,
                         [dict(group_id="GX", family="hoo", events=1, instants=1,
                               event_rate_within_group=round(1 / 11, 9))])

    def test_summarize_votes_boundaries(self):
        self.assertEqual(mc.summarize_votes([None, None], "kick", "oh"),
                         ("no_vote", 0, 0, ""))
        self.assertEqual(mc.summarize_votes(["kick", None, "kick"], "kick", "oh"),
                         ("consistent", 2, 0, "kick"))
        self.assertEqual(mc.summarize_votes(["oh", "oh"], "kick", "oh"),
                         ("consistent", 0, 2, "oh"))
        self.assertEqual(mc.summarize_votes(["kick", "oh"], "kick", "oh"),
                         ("conflict", 1, 1, ""))
        with self.assertRaises(ValueError):
            mc.summarize_votes(["piano"], "kick", "oh")
        states = {"kick": {"playable": True, "background": True},
                  "oh": {"playable": False, "background": True}}
        self.assertEqual(mc.direction_vote(states, "kick", "oh"), "kick")
        states["oh"]["playable"] = True
        self.assertIsNone(mc.direction_vote(states, "kick", "oh"))
        states["kick"]["playable"] = False
        states["oh"]["playable"] = False
        self.assertIsNone(mc.direction_vote(states, "kick", "oh"))
        with self.assertRaises(ValueError):
            mc.direction_vote({"kick": states["kick"]}, "kick", "oh")

    def test_reference_onsets_include_background_and_merge_same_family_time(self):
        events = [
            (1, Fraction(0), "b_kick_a.wav", 1),
            (1, Fraction(0), "b_kick_b.wav", 1),
            (1, Fraction(1, 4), "b_kick_c.wav", 0),
            (1, Fraction(1, 2), "b_oh_x.wav", 0),
            (1, Fraction(1, 2), "b_hoo_x.wav", 1),
        ]
        refs = mc.reference_onsets(events)
        self.assertEqual(sorted(refs), ["kick", "oh"])
        self.assertEqual(refs["kick"],
                         [(mc.event_frame_offset(1, Fraction(0)), 1),
                          (mc.event_frame_offset(1, Fraction(1, 4)), 0)])
        self.assertEqual(refs["oh"],
                         [(mc.event_frame_offset(1, Fraction(1, 2)), 0)])


class MatchingTests(unittest.TestCase):
    def test_boundary_inclusive_25ms(self):
        ref = 2205  # exact 50 ms
        self.assertEqual(mc.match_onsets([ref], [75]), ([(0, 0)], 1, 25 * 441))
        self.assertEqual(mc.match_onsets([ref], [25]), ([(0, 0)], 1, 25 * 441))
        self.assertEqual(mc.match_onsets([ref], [76]), ([], 0, 0))
        self.assertEqual(mc.match_onsets([ref], [24]), ([], 0, 0))
        for bad in (-1, 1.5, "25"):
            with self.assertRaises(ValueError):
                mc.match_onsets([ref], [75], bad)

    def test_no_reuse_maximum_cardinality_and_minimum_deviation(self):
        # One prediction cannot match two references; exact match wins.
        pairs, count, cost = mc.match_onsets([0, 221], [0])
        self.assertEqual((pairs, count, cost), ([(0, 0)], 1, 0))
        # Single prediction chooses the closer of two references (5 ms vs 15 ms).
        pairs, count, cost = mc.match_onsets([0, 882], [15])
        self.assertEqual((pairs, count, cost), ([(1, 0)], 1, 5 * 441))
        # Cardinality dominates total deviation: 2 matches cost 15 ms beats 1 cost 0.
        pairs, count, cost = mc.match_onsets([0, 882], [15, 20])
        self.assertEqual((pairs, count, cost),
                         ([(0, 0), (1, 1)], 2, 15 * 441))
        # Same cardinality: assignment with smaller total deviation wins.
        pairs, count, cost = mc.match_onsets([0, 441], [5, 15])
        self.assertEqual((pairs, count, cost),
                         ([(0, 0), (1, 1)], 2, 10 * 441))

    def test_deterministic_ties_and_duplicate_reference_rejected(self):
        # Equal deviation: earlier reference wins.
        self.assertEqual(mc.match_onsets([0, 441], [5]),
                         ([(0, 0)], 1, 5 * 441))
        self.assertEqual(mc.match_onsets([441, 0], [5]),
                         ([(0, 0)], 1, 5 * 441))
        # Equal deviation for one reference: earlier prediction wins.
        self.assertEqual(mc.match_onsets([441], [15, 5]),
                         ([(0, 0)], 1, 5 * 441))
        # Repeated call identical.
        args = ([0, 882, 1323], [10, 20, 30])
        self.assertEqual(mc.match_onsets(*args), mc.match_onsets(*args))
        with self.assertRaises(ValueError):
            mc.match_onsets([0, 0], [5])

    def test_matches_brute_force_optimum_and_tie_rule(self):
        import random
        rng = random.Random(34)

        def brute(refs, preds, tol=25):
            n, m = len(refs), len(preds)
            best = None
            best_vec = None

            def visit(i, used, vector, count, cost):
                nonlocal best, best_vec
                if i == n:
                    key = (-count, cost,
                           tuple(m if x is None else x for x in vector))
                    if best is None or key < best:
                        best = key
                        best_vec = tuple(vector)
                    return
                visit(i + 1, used, vector + [None], count, cost)
                for j in range(m):
                    if j in used:
                        continue
                    diff = abs(preds[j] * 441 - refs[i] * 10)
                    if diff <= tol * 441:
                        visit(i + 1, used | {j}, vector + [j], count + 1,
                              cost + diff)

            visit(0, set(), [], 0, 0)
            return -best[0], best[1], best_vec

        for _ in range(30):
            n = rng.randint(0, 4)
            m = rng.randint(0, 4)
            refs = sorted(rng.sample(range(0, 1500), n))
            preds = sorted(rng.randint(0, 45) for _ in range(m))
            pairs, count, cost = mc.match_onsets(refs, preds)
            b_count, b_cost, b_vec = brute(refs, preds)
            self.assertEqual((count, cost), (b_count, b_cost),
                             (refs, preds, pairs))
            vec = [None] * n
            for i, j in pairs:
                vec[i] = j
            self.assertEqual(tuple(vec), b_vec, (refs, preds))

    def test_mono_downmix_and_original_unchanged(self):
        pcm = [[1.0, 3.0], [4.0, 0.0], [-2.0, 2.0]]
        before = [list(row) for row in pcm]
        mono = mc.mono_downmix(pcm)
        self.assertEqual(mono.shape, (3, 2))
        self.assertEqual(mono.tolist(), [[2.0, 2.0], [2.0, 2.0], [0.0, 0.0]])
        self.assertEqual(pcm, before)
        with self.assertRaises(ValueError):
            mc.mono_downmix([1.0, 2.0])
        with self.assertRaises(ValueError):
            mc.mono_downmix([[1.0], [2.0]])


class SnapshotAndCliTests(unittest.TestCase):
    def run_cli(self, *args):
        env = os.environ.copy()
        extra = os.pathsep.join([str(ROOT / "research"), str(TEMP_ROOT / "libs")])
        env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), *map(str, args)],
            cwd=ROOT, capture_output=True, text=True, env=env)

    def test_snapshot_check_and_baselines(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("OK - mix choice coverage", result.stdout)
        rows = read_csv_rows(DATA / mc.SNAPSHOT)
        self.assertEqual(len(rows), 40)
        self.assertEqual(tuple(rows[0]), mc.SUMMARY_FIELDS)
        indexed = {(r["scope_id"], r["input"], r["vote_class"]): r for r in rows}
        for row in rows:
            pairs = int(row["pairs"])
            self.assertEqual(int(row["both_detected"]) + int(row["only_one"])
                             + int(row["none_detected"]), pairs)
            if row["vote_class"] == "consistent":
                self.assertEqual(int(row["only_one_selected"])
                                 + int(row["only_one_background"]),
                                 int(row["only_one"]))
            else:
                self.assertEqual(row["only_one_selected"], "")
                self.assertEqual(row["only_one_background"], "")
        # Pinned independent baselines.
        self.assertEqual(int(indexed[("G6", "stereo", "all")]["pairs"]), 1114)
        self.assertEqual(int(indexed[("G2", "stereo", "all")]["pairs"]), 1372)
        self.assertEqual(int(indexed[("G1", "stereo", "all")]["pairs"]), 1369)
        self.assertEqual(int(indexed[("G6+G2", "stereo", "all")]["pairs"]), 2486)
        self.assertEqual(int(indexed[("ALL", "mono", "all")]["pairs"]), 3855)
        g6 = indexed[("G6", "stereo", "consistent")]
        self.assertEqual(
            [int(g6[k]) for k in ("pairs", "both_detected", "only_one",
                                  "only_one_selected", "only_one_background",
                                  "none_detected")],
            [819, 586, 204, 143, 61, 29])
        g6m = indexed[("G6", "mono", "consistent")]
        self.assertEqual(
            [int(g6m[k]) for k in ("pairs", "both_detected", "only_one",
                                   "only_one_selected", "only_one_background",
                                   "none_detected")],
            [819, 115, 458, 454, 4, 246])
        allst = indexed[("ALL", "stereo", "all")]
        self.assertEqual(
            [int(allst[k]) for k in ("both_detected", "only_one", "none_detected")],
            [2669, 1043, 143])

    def test_check_rejects_tampered_snapshot(self):
        base = read_csv_rows(DATA / mc.SNAPSHOT)
        with temp_audit_dir("test-tamper-") as tmp:
            root = Path(tmp)

            def attempt(mutator):
                rows = [dict(row) for row in base]
                mutator(rows)
                mc.write_csv(root / mc.SNAPSHOT, rows)
                with self.assertRaises(ValueError):
                    mc.check(root)

            def find(rows, scope, input_name, vote_class):
                return next(r for r in rows if r["scope_id"] == scope
                            and r["input"] == input_name
                            and r["vote_class"] == vote_class)

            attempt(lambda rows: rows.pop())
            attempt(lambda rows: find(rows, "G6", "stereo", "all").update(
                both_detected="818", only_one="259"))  # coverage closure
            attempt(lambda rows: find(rows, "G6", "stereo", "all").update(
                both_detected="818", none_detected="38"))  # pinned coverage
            attempt(lambda rows: find(rows, "G6", "stereo", "consistent").update(
                only_one_background="62"))  # consistent split closure
            attempt(lambda rows: find(rows, "G6", "stereo", "conflict").update(
                only_one_selected="0"))  # split outside consistent
            attempt(lambda rows: find(rows, "G6", "stereo", "all").update(
                both_rate="0.9"))  # rate
            attempt(lambda rows: find(rows, "G6", "stereo", "conflict").update(
                both_detected="52", only_one="1"))  # vote-class closure
            attempt(lambda rows: find(rows, "G6", "stereo", "all").update(
                pairs="1115"))  # pinned pair count / closure

    @unittest.skipUnless(ARCHIVE.is_file(), "First Time archive required")
    def test_repeated_real_recompute_byte_identical_and_raw_details(self):
        self.assertTrue(ARCHIVE.is_file(), ARCHIVE)
        self.assertTrue(MODEL.is_file(), MODEL)
        with temp_audit_dir("test-recompute-") as tmp:
            tmp = Path(tmp)
            out1, out2 = tmp / "out1", tmp / "out2"
            raw1, raw2 = tmp / "raw1", tmp / "raw2"
            first = self.run_cli("--first-time", ARCHIVE, "--out", out1,
                                 "--raw-out", raw1)
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            self.assertIn("Matches snapshot bytes: mix_choice_coverage.csv",
                          first.stdout)
            second = self.run_cli("--first-time", ARCHIVE, "--out", out2,
                                  "--raw-out", raw2)
            self.assertEqual(second.returncode, 0, second.stderr + second.stdout)
            self.assertIn("Matches snapshot bytes: mix_choice_coverage.csv",
                          second.stdout)
            snapshot = (DATA / mc.SNAPSHOT).read_bytes()
            self.assertEqual((out1 / mc.SNAPSHOT).read_bytes(), snapshot)
            self.assertEqual((out2 / mc.SNAPSHOT).read_bytes(), snapshot)
            for name in mc.RAW_FILES:
                data1 = (raw1 / name).read_bytes()
                data2 = (raw2 / name).read_bytes()
                self.assertEqual(data1, data2, name)

            pcm_rows = read_csv_rows(raw1 / "pcm_hashes.csv")
            self.assertEqual(len(pcm_rows), 3)
            self.assertEqual(tuple(pcm_rows[0]), mc.PCM_FIELDS)
            self.assertEqual(
                {r["group_id"]: r["pcm_sha256"] for r in pcm_rows},
                mc.EXPECTED_PCM_SHA256)
            self.assertTrue(all(r["matches_study29"] == "1" for r in pcm_rows))

            pairs = read_csv_rows(raw1 / "pairs.csv")
            votes = read_csv_rows(raw1 / "pair_votes.csv")
            predictions = read_csv_rows(raw1 / "predictions.csv")
            onsets = read_csv_rows(raw1 / "matched_onsets.csv")
            matching = read_csv_rows(raw1 / "family_matching.csv")
            transitions = read_csv_rows(raw1 / "paired_transitions.csv")
            consistent_transitions = read_csv_rows(
                raw1 / "paired_transitions_consistent_side.csv")
            unknown = read_csv_rows(raw1 / "unknown_summary.csv")
            unknown_families = read_csv_rows(raw1 / "unknown_families.csv")
            examples = read_csv_rows(raw1 / "examples.csv")
            example_predictions = read_csv_rows(
                raw1 / "example_013_predictions.csv")
            self.assertEqual(len(pairs), 3855)
            self.assertEqual(tuple(pairs[0]), mc.PAIR_FIELDS)
            self.assertEqual(len(votes), 10797)
            self.assertEqual(tuple(votes[0]), mc.PAIR_VOTE_FIELDS)
            self.assertEqual(len(predictions), 7132)
            self.assertEqual(tuple(predictions[0]), mc.PREDICTION_FIELDS)
            self.assertEqual(len(onsets), 8986)
            self.assertEqual(tuple(onsets[0]), mc.ONSET_FIELDS)
            self.assertEqual(len(matching), 42)
            self.assertEqual(tuple(matching[0]), mc.MATCH_FIELDS)
            self.assertEqual(len(transitions), 180)
            self.assertEqual(tuple(transitions[0]), mc.TRANSITION_FIELDS)
            self.assertEqual(len(consistent_transitions), 80)
            self.assertEqual(tuple(consistent_transitions[0]),
                             mc.TRANSITION_CONSISTENT_FIELDS)
            self.assertEqual(len(unknown), 3)
            self.assertEqual(tuple(unknown[0]), mc.UNKNOWN_SUMMARY_FIELDS)
            self.assertEqual(len(unknown_families), 15)
            self.assertEqual(tuple(unknown_families[0]), mc.UNKNOWN_FAMILY_FIELDS)
            self.assertEqual(len(examples), 7)
            self.assertEqual(tuple(examples[0]), mc.EXAMPLE_FIELDS)
            self.assertEqual(tuple(example_predictions[0]),
                             mc.EXAMPLE_PREDICTION_FIELDS)

            # Two inputs share the same reference sets per group/family.
            by_match_key = {(r["group_id"], r["input"], r["family"]): r
                            for r in matching}
            for group_id in mc.EXPECTED_GROUPS:
                for family in mc.NAMES:
                    stereo = by_match_key[(group_id, "stereo", family)]
                    mono = by_match_key[(group_id, "mono", family)]
                    for field in ("reference_onsets",
                                  "reference_playable_onsets",
                                  "reference_background_onsets"):
                        self.assertEqual(stereo[field], mono[field],
                                         (group_id, family, field))
            onset_refs = defaultdict(set)
            onset_key = {}
            for row in onsets:
                key = (row["group_id"], row["input"], row["family"],
                       int(row["frame_offset"]))
                onset_key[key] = row
                onset_refs[(row["group_id"], row["input"], row["family"])].add(
                    int(row["frame_offset"]))
            for group_id in mc.EXPECTED_GROUPS:
                for family in mc.NAMES:
                    self.assertEqual(
                        onset_refs[(group_id, "stereo", family)],
                        onset_refs[(group_id, "mono", family)])
            self.assertEqual(sum(1 for r in onsets if r["input"] == "stereo"), 4493)
            self.assertEqual(sum(1 for r in onsets if r["input"] == "mono"), 4493)
            self.assertTrue(any(r["playable"] == "0" and r["matched"] == "1"
                                for r in onsets if r["input"] == "stereo"))

            # Matching rows close; every pair coverage is read from matched onsets.
            for input_name in mc.INPUTS:
                rows = [r for r in matching if r["input"] == input_name]
                self.assertEqual(
                    sum(int(r["total_abs_deviation_units"]) for r in rows),
                    sum(int(r["abs_deviation_units"]) for r in onsets
                        if r["input"] == input_name and r["matched"] == "1"))
                for row in rows:
                    self.assertEqual(int(row["reference_onsets"]),
                                     int(row["reference_playable_onsets"])
                                     + int(row["reference_background_onsets"]))
                    self.assertEqual(int(row["matched"])
                                     + int(row["unmatched_reference"]),
                                     int(row["reference_onsets"]))
                    self.assertEqual(int(row["matched"])
                                     + int(row["unmatched_prediction"]),
                                     int(row["predictions"]))

            # Per-chart votes preserved and pair classification reproducible.
            vote_map = defaultdict(dict)
            for row in votes:
                vote_map[(row["group_id"], row["measure"], row["fraction"],
                          row["family_a"], row["family_b"])][row["chart"]] = (
                    row["direction"])
            for row in pairs:
                key = (row["group_id"], row["measure"], row["fraction"],
                       row["family_a"], row["family_b"])
                directions = vote_map[key]
                self.assertEqual(
                    row["chart_directions"],
                    ";".join(f"{chart}:{directions[chart]}"
                             for chart in mc.EXPECTED_GROUPS[row["group_id"]]))
                votes_a = sum(1 for d in directions.values()
                              if d == row["family_a"])
                votes_b = sum(1 for d in directions.values()
                              if d == row["family_b"])
                self.assertEqual((int(row["votes_a"]), int(row["votes_b"])),
                                 (votes_a, votes_b))
                expected_class = ("conflict" if votes_a and votes_b else
                                  "consistent" if votes_a or votes_b else "no_vote")
                self.assertEqual(row["vote_class"], expected_class)
                if expected_class == "consistent":
                    selected = (row["family_a"] if votes_a else row["family_b"])
                    self.assertEqual(row["selected_family"], selected)
                else:
                    self.assertEqual(row["selected_family"], "")
                for input_name in mc.INPUTS:
                    offset = int(row["frame_offset"])
                    da = onset_key[(row["group_id"], input_name,
                                    row["family_a"], offset)]["matched"] == "1"
                    db = onset_key[(row["group_id"], input_name,
                                    row["family_b"], offset)]["matched"] == "1"
                    self.assertEqual(int(row[f"{input_name}_detect_a"]), int(da))
                    self.assertEqual(int(row[f"{input_name}_detect_b"]), int(db))
                    coverage = ("both" if da and db else "only_one"
                                if da or db else "none")
                    self.assertEqual(row[f"{input_name}_coverage"], coverage)
                    if coverage == "only_one":
                        only_family = row["family_a"] if da else row["family_b"]
                        self.assertEqual(row[f"{input_name}_only_family"],
                                         only_family)
                        if expected_class == "consistent":
                            role = ("selected" if only_family == selected
                                    else "background")
                            self.assertEqual(row[f"{input_name}_only_role"], role)
                        else:
                            self.assertEqual(row[f"{input_name}_only_role"], "")
                    else:
                        self.assertEqual(row[f"{input_name}_only_family"], "")
                        self.assertEqual(row[f"{input_name}_only_role"], "")
                self.assertEqual(
                    row["paired_change_basic"],
                    f"{row['stereo_coverage']}->{row['mono_coverage']}")

            # Aggregate pairs back to the summary snapshot denominator rows.
            summary = read_csv_rows(DATA / mc.SNAPSHOT)
            indexed = {(r["scope_id"], r["input"], r["vote_class"]): r
                       for r in summary}
            for scope in mc.SCOPES:
                scope_rows = [r for r in pairs
                              if r["group_id"] in scope["groups"]]
                for input_name in mc.INPUTS:
                    for vote_class in ("all",) + mc.VOTE_CLASSES:
                        subset = scope_rows if vote_class == "all" else [
                            r for r in scope_rows
                            if r["vote_class"] == vote_class]
                        row = indexed[(scope["scope_id"], input_name, vote_class)]
                        self.assertEqual(int(row["pairs"]), len(subset))
                        counts = Counter(r[f"{input_name}_coverage"]
                                         for r in subset)
                        self.assertEqual(
                            [int(row[k]) for k in
                             ("both_detected", "only_one", "none_detected")],
                            [counts["both"], counts["only_one"], counts["none"]])
                        if vote_class == "consistent":
                            roles = Counter(
                                r[f"{input_name}_only_role"] for r in subset
                                if r[f"{input_name}_coverage"] == "only_one")
                            self.assertEqual(
                                [int(row["only_one_selected"]),
                                 int(row["only_one_background"])],
                                [roles["selected"], roles["background"]])

            # Paired transition tables close and example details are present.
            for row in transitions:
                scope = next(s for s in mc.SCOPES
                             if s["scope_id"] == row["scope_id"])
                vote_class = row["vote_class"]
                subset = [r for r in pairs if r["group_id"] in scope["groups"]
                          and (vote_class == "all"
                               or r["vote_class"] == vote_class)]
                self.assertEqual(int(row["pairs"]), sum(
                    1 for r in subset
                    if r["stereo_coverage"] == row["stereo_coverage"]
                    and r["mono_coverage"] == row["mono_coverage"]))
            target = next(r for r in examples
                          if r["example_kind"] == "specific_example")
            self.assertEqual((target["group_id"], target["measure"],
                              target["fraction"], target["family_a"],
                              target["family_b"]), ("G6", "13", "3/8", "lead", "oh"))
            self.assertEqual((target["vote_class"], target["votes_a"],
                              target["votes_b"]), ("conflict", "3", "2"))
            self.assertEqual(target["chart_directions"],
                             "5KN:oh;5KH:oh;7KN:lead;7KH:none;14KN:lead;14KH:lead")
            self.assertEqual((target["stereo_coverage"], target["mono_coverage"]),
                             ("both", "none"))
            stereo_near = [r for r in example_predictions
                           if r["input"] == "stereo" and r["target_pair_family"] == "1"]
            self.assertEqual([(r["time_ms"], r["family"], r["matched_reference_frame_offset"])
                              for r in stereo_near],
                             [("21210", "oh", "935550"),
                              ("21220", "lead", "935550")])
            self.assertEqual([r for r in example_predictions
                              if r["input"] == "mono" and r["target_pair_family"] == "1"],
                             [])
            unknown_by_group = {r["group_id"]: r for r in unknown}
            self.assertEqual(
                (unknown_by_group["G6"]["total_events"],
                 unknown_by_group["G6"]["unknown_events"],
                 unknown_by_group["G6"]["kept_recognized_pairs"],
                 unknown_by_group["G6"]["excluded_pair_candidates"]),
                ("1494", "166", "1114", "399"))
            self.assertEqual(
                (unknown_by_group["G2"]["kept_recognized_pairs"],
                 unknown_by_group["G1"]["kept_recognized_pairs"]),
                ("1372", "1369"))
            self.assertEqual(sum(int(r["matched"]) for r in matching
                                 if r["input"] == "stereo"), 3653)
            self.assertEqual(sum(int(r["matched"]) for r in matching
                                 if r["input"] == "mono"), 1274)

    def test_cli_output_protection(self):
        snapshot = DATA / mc.SNAPSHOT
        before = snapshot.read_bytes()
        with temp_audit_dir("test-protect-") as tmp:
            tmp = Path(tmp)
            existing = tmp / "existing"
            existing.mkdir()
            sentinel = existing / mc.SNAPSHOT
            sentinel.write_bytes(b"KEEP")
            result = self.run_cli("--first-time", ARCHIVE, "--out", existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_bytes(), b"KEEP")
            raw_existing = tmp / "raw-existing"
            raw_existing.mkdir()
            raw_sentinel = raw_existing / "pairs.csv"
            raw_sentinel.write_bytes(b"KEEP-RAW")
            fresh = tmp / "fresh"
            result = self.run_cli("--first-time", ARCHIVE, "--out", fresh,
                                  "--raw-out", raw_existing)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(fresh.exists())
            self.assertEqual(raw_sentinel.read_bytes(), b"KEEP-RAW")
            self.assertEqual([p.name for p in raw_existing.iterdir()],
                             ["pairs.csv"])
            result = self.run_cli("--first-time", ARCHIVE, "--out", DATA)
            self.assertNotEqual(result.returncode, 0)
            nested = DATA / "mix-choice-protect-test"
            result = self.run_cli("--first-time", ARCHIVE, "--out", nested)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(nested.exists())
        self.assertEqual(before, snapshot.read_bytes())


if __name__ == "__main__":
    unittest.main()
