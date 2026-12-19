"""Study 32: error-class decomposition of B-to-C gain and same-difficulty label shortcut.

Reuses Study 31's original archive loader, groups, exact timelines, tokens and
choice_transfer.predict.  For every vote and every token in the prediction
distribution, exact Fraction probability is assigned to five mutually exclusive
classes: exact match (including both blank), missed press (target nonempty,
predicted blank), false press (target blank, predicted nonempty), count error
(both nonempty, total multiplicity differs), and multiset error (both nonempty,
equal total multiplicity, different sample-name multiset).  The multiset-error
class also reports its both-single-note subset (one event on each side).
Per-vote C-vs-B error reductions are computed for each error class and summed
over group and chart scopes; their sum closes exactly to score_C - score_B.

A past-free same-difficulty-letter shortcut votes using only other charts in the
same group whose chart name has the same trailing difficulty letter (N/H/A),
excluding the target itself, with uniform mass on tied mode tokens.

A fixed diagnostic subset is also reported: target token nonempty, all other
charts in the group have the same total token count as the target, and donors
show at least two distinct tokens.  Its denominator and exact-match score are
reported; score fields are blank when the denominator is zero.

All results are descriptive same-song diagnostics with known chart answers, not
a train/test split, model validation, mixing prediction or listener claim.
"""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

import choice_history as ch
import choice_transfer as ct
from reproduce import read_csv

DATA = Path(__file__).resolve().parent / "data"
SNAPSHOT = "choice_errors.csv"
BASELINE_31 = "choice_transfer.csv"
KS = ct.KS
METHODS = ct.METHODS
LABEL_METHOD = "L"
LABEL_K = "none"
DIFFICULTY_LETTERS = "NHA"
WINDOWS = ct.WINDOWS
EXPECTED_GROUPS = ch.EXPECTED_GROUPS
ZERO = Fraction(0, 1)
CLASSES = ("match", "miss", "false", "count_error", "multiset_error")
ERROR_CLASSES = ("miss", "false", "count_error", "multiset_error")

SUMMARY_FIELDS = (
    "group_id", "scope", "chart", "group_size", "charts", "window",
    "start_bar", "end_bar", "k", "method", "instants", "total_votes",
    "score_exact", "score", "score_rate",
    "match_exact", "match", "match_rate",
    "miss_exact", "miss", "miss_rate",
    "false_exact", "false", "false_rate",
    "count_error_exact", "count_error", "count_error_rate",
    "multiset_error_exact", "multiset_error", "multiset_error_rate",
    "single_multiset_error_exact", "single_multiset_error",
    "single_multiset_error_rate",
    "error_total_exact", "error_total", "error_total_rate",
    "ambiguity_votes", "ambiguity_score_exact", "ambiguity_score",
    "ambiguity_score_rate",
    "cb_miss_reduction_exact", "cb_false_reduction_exact",
    "cb_count_reduction_exact", "cb_multiset_reduction_exact",
    "cb_single_reduction_exact", "cb_total_reduction_exact",
    "cb_miss_reduction", "cb_false_reduction", "cb_count_reduction",
    "cb_multiset_reduction", "cb_single_reduction", "cb_total_reduction",
    "cb_improved_votes", "cb_worsened_votes", "cb_unchanged_votes",
)
VOTE_FIELDS = (
    "group_id", "group_size", "charts", "window", "start_bar", "end_bar",
    "k", "method", "measure", "fraction", "target_chart", "target_selection",
    "nearest_donors", "mode_tie_count", "prediction_distribution",
    "match_exact", "miss_exact", "false_exact", "count_error_exact",
    "multiset_error_exact", "single_multiset_error_exact",
    "score_exact", "ambiguity_subset",
)
LABEL_VOTE_FIELDS = (
    "group_id", "group_size", "charts", "window", "start_bar", "end_bar",
    "k", "method", "measure", "fraction", "target_chart", "target_selection",
    "label_letter", "label_donors", "donor_votes", "mode_votes",
    "mode_tie_count", "prediction_distribution",
    "match_exact", "miss_exact", "false_exact", "count_error_exact",
    "multiset_error_exact", "single_multiset_error_exact",
    "score_exact", "ambiguity_subset",
)
CB_VOTE_FIELDS = (
    "group_id", "group_size", "charts", "window", "start_bar", "end_bar",
    "k", "measure", "fraction", "target_chart", "target_selection",
    "B_prediction_distribution", "C_prediction_distribution",
    "B_nearest_donors", "C_nearest_donors",
    "B_score_exact", "C_score_exact", "delta_score_C_minus_B_exact",
    "cb_miss_reduction_exact", "cb_false_reduction_exact",
    "cb_count_reduction_exact", "cb_multiset_reduction_exact",
    "cb_single_reduction_exact", "cb_total_reduction_exact",
    "is_improvement", "is_loss", "is_unchanged",
)
AMBIGUITY_FIELDS = (
    "group_id", "group_size", "charts", "window", "start_bar", "end_bar",
    "measure", "fraction", "target_chart", "target_selection",
    "other_chart_votes", "distinct_donor_tokens", "target_token_count",
)
RAW_FILES = (
    "vote_errors.csv", "label_votes.csv", "cb_vote_reductions.csv",
    "cb_improvements.csv", "cb_losses.csv", "ambiguity_votes.csv",
)


def classify_pair(target, predicted):
    """Classify one (target, predicted) token pair mutually exclusively."""
    if target == predicted:
        return "match"
    target_count = ct.token_count(target)
    predicted_count = ct.token_count(predicted)
    if target_count > 0 and predicted_count == 0:
        return "miss"
    if target_count == 0 and predicted_count > 0:
        return "false"
    if target_count > 0 and predicted_count > 0:
        if target_count != predicted_count:
            return "count_error"
        return "multiset_error"
    raise ValueError(f"Unclassifiable token pair: {target!r} vs {predicted!r}")


def error_breakdown(target, distribution):
    """Exact Fraction mass per mutually exclusive class, plus single-note subset."""
    result = {name: ZERO for name in CLASSES}
    result["single_multiset_error"] = ZERO
    probability_sum = ZERO
    if not distribution:
        raise ValueError("Empty prediction distribution")
    for token, probability in distribution.items():
        probability = Fraction(probability)
        if probability < 0:
            raise ValueError(f"Negative prediction probability: {probability}")
        probability_sum += probability
        category = classify_pair(target, token)
        result[category] += probability
        if (category == "multiset_error"
                and ct.token_count(target) == 1
                and ct.token_count(token) == 1):
            result["single_multiset_error"] += probability
    if probability_sum != 1:
        raise ValueError(f"Prediction distribution sums to {probability_sum}")
    result["error_total"] = sum((result[name] for name in ERROR_CLASSES), ZERO)
    result["score"] = result["match"]
    return result


def label_letter(chart):
    if not chart or chart[-1] not in DIFFICULTY_LETTERS:
        raise ValueError(f"Chart has no N/H/A difficulty letter: {chart}")
    return chart[-1]


def same_label_donors(target, members):
    """Other charts in the same group sharing target's trailing difficulty letter."""
    if target not in members:
        raise ValueError(f"Target not in group: {target}")
    letter = label_letter(target)
    donors = tuple(chart for chart in members
                   if chart != target and label_letter(chart) == letter)
    if not donors:
        raise ValueError(f"No same-label other chart for target: {target}")
    return donors


def label_predict(target, instant, tokens, members):
    """Past-free same-difficulty-letter other-chart vote with uniform mode ties.

    Deliberately takes no timeline/history and excludes the target chart, so the
    target's current, past or future token can never enter its donor pool.
    """
    donors = same_label_donors(target, members)
    counts = Counter(tokens[donor][instant] for donor in donors)
    mode_votes = max(counts.values())
    modes = tuple(sorted(token for token, count in counts.items()
                         if count == mode_votes))
    distribution = {token: Fraction(1, len(modes)) for token in modes}
    return dict(letter=label_letter(target), donors=donors,
                donor_tokens=counts, mode_votes=mode_votes, modes=modes,
                distribution=distribution)


def ambiguity_info(target, instant, tokens, members):
    """Fixed ambiguity subset: nonempty target, all others same count, >=2 tokens."""
    target_token = tokens[target][instant]
    target_count = ct.token_count(target_token)
    if target_count == 0:
        return None
    others = [(chart, tokens[chart][instant]) for chart in members
              if chart != target]
    if not others:
        return None
    if any(ct.token_count(token) != target_count for _, token in others):
        return None
    distinct = set(token for _, token in others)
    if len(distinct) < 2:
        return None
    return dict(target_token_count=target_count, others=tuple(others),
                distinct=tuple(sorted(distinct)))


def distribution_text(distribution):
    return " ; ".join(f"{ct.display_token(token)}:{ct.fraction_text(prob)}"
                      for token, prob in distribution.items())


def ambiguity_columns(denominator, score_sum):
    if denominator == 0:
        return dict(ambiguity_votes=0, ambiguity_score_exact="",
                    ambiguity_score="", ambiguity_score_rate="")
    return dict(
        ambiguity_votes=denominator,
        ambiguity_score_exact=ct.fraction_text(score_sum),
        ambiguity_score=round(float(score_sum), 9),
        ambiguity_score_rate=round(float(score_sum / denominator), 9),
    )


def blank_cb_columns():
    return {
        "cb_miss_reduction_exact": "", "cb_false_reduction_exact": "",
        "cb_count_reduction_exact": "", "cb_multiset_reduction_exact": "",
        "cb_single_reduction_exact": "", "cb_total_reduction_exact": "",
        "cb_miss_reduction": "", "cb_false_reduction": "",
        "cb_count_reduction": "", "cb_multiset_reduction": "",
        "cb_single_reduction": "", "cb_total_reduction": "",
        "cb_improved_votes": "", "cb_worsened_votes": "",
        "cb_unchanged_votes": "",
    }


def aggregate_summary(votes, identity, instants):
    total = len(votes)
    if total == 0:
        raise ValueError(f"No votes to aggregate: {identity}")
    class_sums = {name: sum((vote["classes"][name] for vote in votes), ZERO)
                  for name in CLASSES}
    score = sum((vote["score"] for vote in votes), ZERO)
    if score != class_sums["match"]:
        raise AssertionError(f"score != match class: {identity}")
    if sum(class_sums.values(), ZERO) != total:
        raise AssertionError(f"Five classes do not sum to total votes: {identity}")
    single = sum((vote["single"] for vote in votes), ZERO)
    if not (ZERO <= single <= class_sums["multiset_error"]):
        raise AssertionError(f"Single-note subset bounds failed: {identity}")
    error_total = sum((class_sums[name] for name in ERROR_CLASSES), ZERO)
    if error_total != total - score:
        raise AssertionError(f"Error total does not close: {identity}")
    ambiguity_votes = sum(1 for vote in votes if vote["ambiguity"])
    ambiguity_score = sum((vote["score"] for vote in votes
                           if vote["ambiguity"]), ZERO)

    row = dict(identity)
    row["instants"] = instants
    row["total_votes"] = total
    row["score_exact"] = ct.fraction_text(score)
    row["score"] = round(float(score), 9)
    row["score_rate"] = round(float(score / total), 9)
    for name in CLASSES:
        value = class_sums[name]
        row[f"{name}_exact"] = ct.fraction_text(value)
        row[name] = round(float(value), 9)
        row[f"{name}_rate"] = round(float(value / total), 9)
    row["single_multiset_error_exact"] = ct.fraction_text(single)
    row["single_multiset_error"] = round(float(single), 9)
    row["single_multiset_error_rate"] = round(float(single / total), 9)
    row["error_total_exact"] = ct.fraction_text(error_total)
    row["error_total"] = round(float(error_total), 9)
    row["error_total_rate"] = round(float(error_total / total), 9)
    row.update(ambiguity_columns(ambiguity_votes, ambiguity_score))

    if identity["method"] == "C" and all(vote.get("cb") is not None
                                         for vote in votes):
        reductions = {
            name: sum((vote["cb"]["reductions"][name] for vote in votes), ZERO)
            for name in ERROR_CLASSES
        }
        single_reduction = sum((vote["cb"]["single_reduction"] for vote in votes),
                               ZERO)
        total_reduction = sum(reductions.values(), ZERO)
        if total_reduction != sum((vote["cb"]["total_reduction"] for vote in votes),
                                  ZERO):
            raise AssertionError(f"C-vs-B reduction sum mismatch: {identity}")
        b_score = sum((vote["b_score"] for vote in votes), ZERO)
        if total_reduction != score - b_score:
            raise AssertionError(f"C-vs-B score delta does not close: {identity}")
        improved = sum(vote["cb"]["improved"] for vote in votes)
        worsened = sum(vote["cb"]["worsened"] for vote in votes)
        unchanged = sum(vote["cb"]["unchanged"] for vote in votes)
        if improved + worsened + unchanged != total:
            raise AssertionError(f"C-vs-B vote counts do not close: {identity}")
        cb_short = {"miss": "miss", "false": "false",
                    "count_error": "count", "multiset_error": "multiset"}
        for name in ERROR_CLASSES:
            value = reductions[name]
            short = cb_short[name]
            row[f"cb_{short}_reduction_exact"] = ct.fraction_text(value)
            row[f"cb_{short}_reduction"] = round(float(value), 9)
        row["cb_single_reduction_exact"] = ct.fraction_text(single_reduction)
        row["cb_single_reduction"] = round(float(single_reduction), 9)
        row["cb_total_reduction_exact"] = ct.fraction_text(total_reduction)
        row["cb_total_reduction"] = round(float(total_reduction), 9)
        row["cb_improved_votes"] = improved
        row["cb_worsened_votes"] = worsened
        row["cb_unchanged_votes"] = unchanged
    else:
        row.update(blank_cb_columns())
    return row


def evaluate_errors(charts, groups, ks=KS, methods=METHODS, windows=WINDOWS):
    rows, votes, label_votes, cb_votes = [], [], [], []
    improvements, losses, ambiguity_votes = [], [], []
    for group in groups:
        if group["size"] < 2:
            continue
        gid, size, members = group["group_id"], group["size"], group["charts"]
        times, tokens = ch.prepare_group(charts, members)
        index = {instant: position for position, instant in enumerate(times)}
        for window, lo, hi in windows:
            window_times = [instant for instant in times if lo <= instant[0] <= hi]
            if not window_times:
                raise ValueError(f"Empty window {window}: {gid} #{lo:03d}-{hi:03d}")
            instants = len(window_times)
            ambiguity_flags = {}
            for instant in window_times:
                for chart in members:
                    info = ambiguity_info(chart, instant, tokens, members)
                    ambiguity_flags[(chart, instant)] = info is not None
                    if info is not None:
                        ambiguity_votes.append(dict(
                            group_id=gid, group_size=size,
                            charts="|".join(members), window=window,
                            start_bar=lo, end_bar=hi,
                            measure=instant[0], fraction=str(instant[1]),
                            target_chart=chart,
                            target_selection=ct.display_token(tokens[chart][instant]),
                            other_chart_votes=" ; ".join(
                                f"{other}={ct.display_token(token)}"
                                for other, token in info["others"]),
                            distinct_donor_tokens=" ; ".join(
                                ct.display_token(token)
                                for token in info["distinct"]),
                            target_token_count=info["target_token_count"],
                        ))

            for k in ks:
                per_method = {}
                for method in methods:
                    detail = {}
                    summary_votes = []
                    for instant in window_times:
                        for chart in members:
                            pred = ct.predict(chart, instant, tokens, times,
                                              index, k, method, members)
                            target_token = tokens[chart][instant]
                            breakdown = error_breakdown(target_token,
                                                        pred["distribution"])
                            score = pred["distribution"].get(target_token, ZERO)
                            if score != breakdown["score"]:
                                raise AssertionError("Score differs from match mass")
                            ambiguity = int(ambiguity_flags[(chart, instant)])
                            raw = dict(
                                group_id=gid, group_size=size,
                                charts="|".join(members), window=window,
                                start_bar=lo, end_bar=hi, k=k, method=method,
                                measure=instant[0], fraction=str(instant[1]),
                                target_chart=chart,
                                target_selection=ct.display_token(target_token),
                                nearest_donors="|".join(pred["nearest"]),
                                mode_tie_count=len(pred["modes"]),
                                prediction_distribution=distribution_text(
                                    pred["distribution"]),
                                match_exact=ct.fraction_text(breakdown["match"]),
                                miss_exact=ct.fraction_text(breakdown["miss"]),
                                false_exact=ct.fraction_text(breakdown["false"]),
                                count_error_exact=ct.fraction_text(
                                    breakdown["count_error"]),
                                multiset_error_exact=ct.fraction_text(
                                    breakdown["multiset_error"]),
                                single_multiset_error_exact=ct.fraction_text(
                                    breakdown["single_multiset_error"]),
                                score_exact=ct.fraction_text(score),
                                ambiguity_subset=ambiguity,
                            )
                            votes.append(raw)
                            detail[(chart, instant)] = dict(
                                pred=pred, breakdown=breakdown, score=score,
                                target_token=target_token, ambiguity=ambiguity)
                            summary_votes.append(dict(
                                chart=chart, instant=instant,
                                classes={name: breakdown[name] for name in CLASSES},
                                single=breakdown["single_multiset_error"],
                                score=score, ambiguity=bool(ambiguity),
                            ))
                    per_method[method] = (detail, summary_votes)

                cb_map = {}
                if "B" in per_method and "C" in per_method:
                    for instant in window_times:
                        for chart in members:
                            b = per_method["B"][0][(chart, instant)]
                            c = per_method["C"][0][(chart, instant)]
                            target_token = b["target_token"]
                            if target_token != c["target_token"]:
                                raise AssertionError("Target token differs B/C")
                            reductions = {
                                name: b["breakdown"][name] - c["breakdown"][name]
                                for name in ERROR_CLASSES
                            }
                            single_reduction = (
                                b["breakdown"]["single_multiset_error"]
                                - c["breakdown"]["single_multiset_error"])
                            total_reduction = sum(reductions.values(), ZERO)
                            delta = c["score"] - b["score"]
                            if total_reduction != delta:
                                raise AssertionError(
                                    "Per-vote C-vs-B reductions do not close")
                            if delta != c["breakdown"]["match"] - b["breakdown"]["match"]:
                                raise AssertionError("Per-vote score delta mismatch")
                            improved = int(delta > 0)
                            worsened = int(delta < 0)
                            unchanged = int(delta == 0)
                            cb_record = dict(
                                group_id=gid, group_size=size,
                                charts="|".join(members), window=window,
                                start_bar=lo, end_bar=hi, k=k,
                                measure=instant[0], fraction=str(instant[1]),
                                target_chart=chart,
                                target_selection=ct.display_token(target_token),
                                B_prediction_distribution=distribution_text(
                                    b["pred"]["distribution"]),
                                C_prediction_distribution=distribution_text(
                                    c["pred"]["distribution"]),
                                B_nearest_donors="|".join(
                                    b["pred"]["nearest"]),
                                C_nearest_donors="|".join(
                                    c["pred"]["nearest"]),
                                B_score_exact=ct.fraction_text(b["score"]),
                                C_score_exact=ct.fraction_text(c["score"]),
                                delta_score_C_minus_B_exact=ct.fraction_text(delta),
                                cb_miss_reduction_exact=ct.fraction_text(
                                    reductions["miss"]),
                                cb_false_reduction_exact=ct.fraction_text(
                                    reductions["false"]),
                                cb_count_reduction_exact=ct.fraction_text(
                                    reductions["count_error"]),
                                cb_multiset_reduction_exact=ct.fraction_text(
                                    reductions["multiset_error"]),
                                cb_single_reduction_exact=ct.fraction_text(
                                    single_reduction),
                                cb_total_reduction_exact=ct.fraction_text(
                                    total_reduction),
                                is_improvement=improved,
                                is_loss=worsened,
                                is_unchanged=unchanged,
                            )
                            cb_votes.append(cb_record)
                            if improved:
                                improvements.append(cb_record)
                            elif worsened:
                                losses.append(cb_record)
                            cb_map[(chart, instant)] = dict(
                                reductions=reductions,
                                single_reduction=single_reduction,
                                total_reduction=total_reduction,
                                improved=improved, worsened=worsened,
                                unchanged=unchanged,
                            )

                for method in methods:
                    detail, summary_votes = per_method[method]
                    merged = []
                    for vote_item in summary_votes:
                        item = dict(vote_item)
                        if method == "C" and (vote_item["chart"],
                                              vote_item["instant"]) in cb_map:
                            item["cb"] = cb_map[(vote_item["chart"],
                                                 vote_item["instant"])]
                            item["b_score"] = per_method["B"][0][
                                (vote_item["chart"], vote_item["instant"])]["score"]
                        else:
                            item["cb"] = None
                        merged.append(item)
                    common = dict(
                        group_id=gid, group_size=size,
                        charts="|".join(members), window=window,
                        start_bar=lo, end_bar=hi, k=k, method=method,
                    )
                    rows.append(aggregate_summary(
                        merged, dict(common, scope="group", chart="ALL"), instants))
                    for chart in members:
                        chart_votes = [item for item in merged
                                       if item["chart"] == chart]
                        rows.append(aggregate_summary(
                            chart_votes,
                            dict(common, scope="chart", chart=chart), instants))

            label_summary_votes = []
            for instant in window_times:
                for chart in members:
                    pred = label_predict(chart, instant, tokens, members)
                    target_token = tokens[chart][instant]
                    breakdown = error_breakdown(target_token, pred["distribution"])
                    score = pred["distribution"].get(target_token, ZERO)
                    if score != breakdown["score"]:
                        raise AssertionError("Label score differs from match mass")
                    ambiguity = int(ambiguity_flags[(chart, instant)])
                    donor_votes = " ; ".join(
                        f"{donor}={ct.display_token(tokens[donor][instant])}"
                        for donor in pred["donors"])
                    label_votes.append(dict(
                        group_id=gid, group_size=size,
                        charts="|".join(members), window=window,
                        start_bar=lo, end_bar=hi, k=LABEL_K,
                        method=LABEL_METHOD,
                        measure=instant[0], fraction=str(instant[1]),
                        target_chart=chart,
                        target_selection=ct.display_token(target_token),
                        label_letter=pred["letter"],
                        label_donors="|".join(pred["donors"]),
                        donor_votes=donor_votes,
                        mode_votes=pred["mode_votes"],
                        mode_tie_count=len(pred["modes"]),
                        prediction_distribution=distribution_text(
                            pred["distribution"]),
                        match_exact=ct.fraction_text(breakdown["match"]),
                        miss_exact=ct.fraction_text(breakdown["miss"]),
                        false_exact=ct.fraction_text(breakdown["false"]),
                        count_error_exact=ct.fraction_text(
                            breakdown["count_error"]),
                        multiset_error_exact=ct.fraction_text(
                            breakdown["multiset_error"]),
                        single_multiset_error_exact=ct.fraction_text(
                            breakdown["single_multiset_error"]),
                        score_exact=ct.fraction_text(score),
                        ambiguity_subset=ambiguity,
                    ))
                    label_summary_votes.append(dict(
                        chart=chart, instant=instant,
                        classes={name: breakdown[name] for name in CLASSES},
                        single=breakdown["single_multiset_error"],
                        score=score, ambiguity=bool(ambiguity),
                    ))
            label_common = dict(
                group_id=gid, group_size=size, charts="|".join(members),
                window=window, start_bar=lo, end_bar=hi, k=LABEL_K,
                method=LABEL_METHOD,
            )
            rows.append(aggregate_summary(
                label_summary_votes,
                dict(label_common, scope="group", chart="ALL"), instants))
            for chart in members:
                chart_votes = [item for item in label_summary_votes
                               if item["chart"] == chart]
                rows.append(aggregate_summary(
                    chart_votes,
                    dict(label_common, scope="chart", chart=chart), instants))

    return dict(rows=rows, votes=votes, label_votes=label_votes,
                cb_votes=cb_votes, improvements=improvements,
                losses=losses, ambiguity_votes=ambiguity_votes)


def verify_study31(rows, root=DATA):
    baseline = read_csv(BASELINE_31, Path(root))
    expected = {}
    for row in baseline:
        key = (row["group_id"], row["scope"], row["chart"], row["window"],
               str(row["k"]), row["method"])
        if key in expected:
            raise ValueError(f"Duplicate Study 31 baseline key: {key}")
        expected[key] = row
    if len(expected) != 240:
        raise ValueError(f"Unexpected Study 31 baseline row count: {len(expected)}")
    got = {}
    for row in rows:
        if row["method"] in METHODS:
            key = (row["group_id"], row["scope"], row["chart"], row["window"],
                   str(row["k"]), row["method"])
            if key in got:
                raise ValueError(f"Duplicate Study 32 key: {key}")
            got[key] = row
    if set(got) != set(expected):
        raise ValueError("Study 32 keys differ from Study 31 baseline keys")
    for key, base in expected.items():
        row = got[key]
        if row["score_exact"] != base["score_exact"]:
            raise ValueError(f"Study 31 exact score mismatch at {key}")
        if Fraction(row["score_exact"]) != Fraction(base["score_exact"]):
            raise ValueError(f"Study 31 exact Fraction mismatch at {key}")
        if row["instants"] != int(base["instants"]):
            raise ValueError(f"Study 31 instants mismatch at {key}")
        if row["total_votes"] != int(base["total_votes"]):
            raise ValueError(f"Study 31 total_votes mismatch at {key}")
        if float(row["score"]) != round(float(Fraction(base["score_exact"])), 9):
            raise ValueError(f"Study 31 decimal score mismatch at {key}")
        if float(row["score_rate"]) != round(
                float(Fraction(base["score_exact"]) / int(base["total_votes"])), 9):
            raise ValueError(f"Study 31 score_rate mismatch at {key}")
    return len(expected)


def compute(archive):
    charts, groups = ch.load_archive_groups(Path(archive))
    result = evaluate_errors(charts, groups)
    verify_study31(result["rows"], DATA)
    return result


def write_outputs(out, raw_out, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ch.write_table(out / SNAPSHOT, SUMMARY_FIELDS, result["rows"])
    if raw_out is not None:
        raw_out = Path(raw_out)
        raw_out.mkdir(parents=True, exist_ok=True)
        ch.write_table(raw_out / "vote_errors.csv", VOTE_FIELDS, result["votes"])
        ch.write_table(raw_out / "label_votes.csv", LABEL_VOTE_FIELDS,
                       result["label_votes"])
        ch.write_table(raw_out / "cb_vote_reductions.csv", CB_VOTE_FIELDS,
                       result["cb_votes"])
        ch.write_table(raw_out / "cb_improvements.csv", CB_VOTE_FIELDS,
                       result["improvements"])
        ch.write_table(raw_out / "cb_losses.csv", CB_VOTE_FIELDS,
                       result["losses"])
        ch.write_table(raw_out / "ambiguity_votes.csv", AMBIGUITY_FIELDS,
                       result["ambiguity_votes"])


def compare_snapshot(out):
    snapshot = DATA / SNAPSHOT
    recomputed = Path(out) / SNAPSHOT
    if not snapshot.is_file():
        print("Snapshot missing:", SNAPSHOT)
        return
    if recomputed.read_bytes() != snapshot.read_bytes():
        raise ValueError(f"Recomputation differs byte-for-byte: {SNAPSHOT}")
    print("Matches snapshot bytes:", SNAPSHOT)


def print_report(result):
    for row in result["rows"]:
        if row["scope"] != "group":
            continue
        extra = ""
        if row["method"] == "C":
            extra = (f" cb_total={row['cb_total_reduction_exact']}"
                     f" imp={row['cb_improved_votes']}"
                     f" loss={row['cb_worsened_votes']}")
        amb = (f" amb=blank" if row["ambiguity_votes"] == 0
               else f" amb={row['ambiguity_votes']}:{row['ambiguity_score_exact']}")
        print(f"{row['group_id']} {row['window']} k={row['k']} "
              f"{row['method']}: total={row['total_votes']} "
              f"score={row['score_exact']} match={row['match_exact']} "
              f"miss={row['miss_exact']} false={row['false_exact']} "
              f"count={row['count_error_exact']} "
              f"multiset={row['multiset_error_exact']} "
              f"single={row['single_multiset_error_exact']}{extra}{amb}")
    print("Vote rows:", len(result["votes"]),
          "Label vote rows:", len(result["label_votes"]),
          "C-vs-B vote rows:", len(result["cb_votes"]),
          "C-vs-B improvements:", len(result["improvements"]),
          "C-vs-B losses:", len(result["losses"]),
          "Ambiguity votes:", len(result["ambiguity_votes"]))


def parse_fraction_text(text, label):
    if text == "":
        raise ValueError(f"Empty fraction: {label}")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid fraction {text!r}: {label}") from exc


def check(root=DATA):
    root = Path(root)

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    rows = read_csv(SNAPSHOT, root)
    require(tuple(rows[0].keys()) == SUMMARY_FIELDS, "choice_errors columns")
    require(len(rows) == 260, "choice_errors rows: 240 Study31 grid + 20 label rows")
    expected_keys = set()
    for gid in ("G6", "G2"):
        scopes = [("group", "ALL")] + [("chart", chart)
                                       for chart in EXPECTED_GROUPS[gid]]
        for window, _, _ in WINDOWS:
            for k in KS:
                for method in METHODS:
                    for scope, chart in scopes:
                        expected_keys.add((gid, scope, chart, window, str(k), method))
            for scope, chart in scopes:
                expected_keys.add((gid, scope, chart, window, LABEL_K,
                                   LABEL_METHOD))
    by_key = {}
    for row in rows:
        key = (row["group_id"], row["scope"], row["chart"], row["window"],
               row["k"], row["method"])
        require(key not in by_key, f"duplicate row {key}")
        require(key in expected_keys, f"unexpected row {key}")
        by_key[key] = row
    require(set(by_key) == expected_keys, "missing combination")

    baseline_rows = read_csv(BASELINE_31, root)
    baseline = {}
    for row in baseline_rows:
        key = (row["group_id"], row["scope"], row["chart"], row["window"],
               row["k"], row["method"])
        require(key not in baseline, f"duplicate 31 baseline {key}")
        baseline[key] = row
    require(len(baseline) == 240, "Study 31 baseline rows")
    for gid, scope, chart, window, k_text, method in baseline:
        key = (gid, scope, chart, window, k_text, method)
        require(key in by_key, f"missing 31 key in 32 snapshot: {key}")

    modes = {(row["group_id"], row["window"]): row
             for row in read_csv("choice_modes.csv", root)
             if row["included"] == "1"}
    require(set(modes) == {("G6", "full"), ("G6", "tail"),
                           ("G2", "full"), ("G2", "tail")}, "29 included groups")

    exact_fields = ("score_exact", "match_exact", "miss_exact", "false_exact",
                    "count_error_exact", "multiset_error_exact",
                    "single_multiset_error_exact", "error_total_exact")
    decimal_of = {"score_exact": "score", "match_exact": "match",
                  "miss_exact": "miss", "false_exact": "false",
                  "count_error_exact": "count_error",
                  "multiset_error_exact": "multiset_error",
                  "single_multiset_error_exact": "single_multiset_error",
                  "error_total_exact": "error_total"}
    rate_of = {"score_exact": "score_rate", "match_exact": "match_rate",
               "miss_exact": "miss_rate", "false_exact": "false_rate",
               "count_error_exact": "count_error_rate",
               "multiset_error_exact": "multiset_error_rate",
               "single_multiset_error_exact": "single_multiset_error_rate",
               "error_total_exact": "error_total_rate"}
    cb_exact_fields = (
        "cb_miss_reduction_exact", "cb_false_reduction_exact",
        "cb_count_reduction_exact", "cb_multiset_reduction_exact",
        "cb_single_reduction_exact", "cb_total_reduction_exact",
    )
    cb_blank_fields = tuple(
        name for name in SUMMARY_FIELDS if name.startswith("cb_")
        and name not in cb_exact_fields
        and name not in ("cb_improved_votes", "cb_worsened_votes",
                         "cb_unchanged_votes"))
    for key in sorted(expected_keys, key=str):
        gid, scope, chart, window, k_text, method = key
        row = by_key[key]
        reference = modes[(gid, window)]
        size = len(EXPECTED_GROUPS[gid])
        require(int(row["group_size"]) == size, f"group size {key}")
        require(row["charts"] == "|".join(EXPECTED_GROUPS[gid]), f"charts {key}")
        require(int(row["start_bar"]) == int(reference["start_bar"])
                and int(row["end_bar"]) == int(reference["end_bar"]),
                f"window bounds {key}")
        instants = int(row["instants"])
        total = int(row["total_votes"])
        require(instants == int(reference["instants"]), f"instants vs 29 {key}")
        if scope == "group":
            require(total == int(reference["total_votes"]) == instants * size,
                    f"group total votes {key}")
        else:
            require(total == instants, f"chart total votes {key}")

        values = {}
        for field in exact_fields:
            values[field] = parse_fraction_text(row[field], f"{field} {key}")
            require(values[field] >= 0, f"negative class {field} {key}")
            require(float(row[decimal_of[field]])
                    == round(float(values[field]), 9),
                    f"decimal {decimal_of[field]} {key}")
            require(float(row[rate_of[field]])
                    == round(float(values[field] / total), 9),
                    f"rate {rate_of[field]} {key}")
        require(values["score_exact"] == values["match_exact"],
                f"score != match exact {key}")
        require(float(row["score"]) == round(float(values["score_exact"]), 9),
                f"score decimal {key}")
        require(float(row["score_rate"])
                == round(float(values["score_exact"] / total), 9),
                f"score rate {key}")
        class_total = sum((values[name] for name in
                           ("match_exact", "miss_exact", "false_exact",
                            "count_error_exact", "multiset_error_exact")), ZERO)
        require(class_total == total,
                f"five classes do not sum to total votes {key}: {class_total}")
        require(values["single_multiset_error_exact"]
                <= values["multiset_error_exact"],
                f"single subset exceeds multiset {key}")
        require(values["error_total_exact"] == total - values["score_exact"],
                f"error total {key}")
        require(values["error_total_exact"] == sum(
            (values[name] for name in ("miss_exact", "false_exact",
                                       "count_error_exact", "multiset_error_exact")),
            ZERO), f"error class sum {key}")

        ambiguity_votes = int(row["ambiguity_votes"])
        require(0 <= ambiguity_votes <= total, f"ambiguity denominator {key}")
        if ambiguity_votes == 0:
            require(row["ambiguity_score_exact"] == ""
                    and row["ambiguity_score"] == ""
                    and row["ambiguity_score_rate"] == "",
                    f"zero denominator not blank {key}")
        else:
            amb_score = parse_fraction_text(row["ambiguity_score_exact"],
                                            f"ambiguity score {key}")
            require(ZERO <= amb_score <= ambiguity_votes,
                    f"ambiguity score bounds {key}")
            require(float(row["ambiguity_score"])
                    == round(float(amb_score), 9),
                    f"ambiguity score decimal {key}")
            require(float(row["ambiguity_score_rate"])
                    == round(float(amb_score / ambiguity_votes), 9),
                    f"ambiguity score rate {key}")

        if method == "C":
            cb_values = {}
            for field in cb_exact_fields:
                cb_values[field] = parse_fraction_text(row[field],
                                                       f"{field} {key}")
                require(float(row[field.replace("_exact", "")])
                        == round(float(cb_values[field]), 9),
                        f"cb decimal {field} {key}")
            require(cb_values["cb_total_reduction_exact"] == sum(
                (cb_values[name] for name in (
                    "cb_miss_reduction_exact", "cb_false_reduction_exact",
                    "cb_count_reduction_exact",
                    "cb_multiset_reduction_exact")), ZERO),
                f"C-vs-B decomposition does not close {key}")
            b_row = by_key[(gid, scope, chart, window, k_text, "B")]
            require(cb_values["cb_total_reduction_exact"]
                    == values["score_exact"] - Fraction(b_row["score_exact"]),
                    f"C-vs-B total != score_C - score_B {key}")
            for cls_name, short in (("miss", "miss"), ("false", "false"),
                                    ("count_error", "count"),
                                    ("multiset_error", "multiset")):
                require(cb_values[f"cb_{short}_reduction_exact"]
                        == Fraction(b_row[f"{cls_name}_exact"])
                        - values[f"{cls_name}_exact"],
                        f"C-vs-B class reduction {cls_name} {key}")
            require(cb_values["cb_single_reduction_exact"]
                    == Fraction(b_row["single_multiset_error_exact"])
                    - values["single_multiset_error_exact"],
                    f"C-vs-B single subset reduction {key}")
            improved = int(row["cb_improved_votes"])
            worsened = int(row["cb_worsened_votes"])
            unchanged = int(row["cb_unchanged_votes"])
            require(improved >= 0 and worsened >= 0 and unchanged >= 0
                    and improved + worsened + unchanged == total,
                    f"C-vs-B vote counts {key}")
        else:
            for field in ("cb_miss_reduction_exact", "cb_false_reduction_exact",
                          "cb_count_reduction_exact", "cb_multiset_reduction_exact",
                          "cb_single_reduction_exact", "cb_total_reduction_exact",
                          "cb_improved_votes", "cb_worsened_votes",
                          "cb_unchanged_votes", *cb_blank_fields):
                require(row[field] == "", f"non-C cb field not blank {field} {key}")

        if method in METHODS:
            base = baseline[key]
            require(row["score_exact"] == base["score_exact"],
                    f"Study 31 exact score mismatch {key}")
            require(row["instants"] == base["instants"]
                    and row["total_votes"] == base["total_votes"],
                    f"Study 31 count mismatch {key}")
        else:
            require(k_text == LABEL_K and method == LABEL_METHOD,
                    f"unexpected extra method {key}")

    # Group rows equal sums of their chart rows for additive/count fields and
    # exact class/reduction/ambiguity fields.
    exact_additive = (
        "score_exact", "match_exact", "miss_exact", "false_exact",
        "count_error_exact", "multiset_error_exact",
        "single_multiset_error_exact", "error_total_exact",
    )
    count_additive = (
        "total_votes", "ambiguity_votes", "cb_improved_votes",
        "cb_worsened_votes", "cb_unchanged_votes",
    )
    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            for k_text, method in [(str(k), m) for k in KS for m in METHODS] + [
                    (LABEL_K, LABEL_METHOD)]:
                group = by_key[(gid, "group", "ALL", window, k_text, method)]
                charts = [by_key[(gid, "chart", chart, window, k_text, method)]
                          for chart in EXPECTED_GROUPS[gid]]
                require(all(int(c["instants"]) == int(group["instants"])
                            for c in charts), f"chart instants {gid} {window}")
                require(sum(int(c["total_votes"]) for c in charts)
                        == int(group["total_votes"]),
                        f"group total sum {gid} {window} {k_text} {method}")
                for field in count_additive:
                    if field.startswith("cb_") and method != "C":
                        continue
                    require(sum(int(c[field]) for c in charts)
                            == int(group[field]),
                            f"group sum {field} {gid} {window} {k_text} {method}")
                for field in exact_additive:
                    require(sum((Fraction(c[field]) for c in charts), ZERO)
                            == Fraction(group[field]),
                            f"group exact sum {field} {gid} {window} {k_text} {method}")
                amb_count = int(group["ambiguity_votes"])
                if amb_count == 0:
                    require(group["ambiguity_score_exact"] == "",
                            f"group ambiguity blank {gid} {window} {k_text} {method}")
                else:
                    require(sum((Fraction(c["ambiguity_score_exact"])
                                 for c in charts), ZERO)
                            == Fraction(group["ambiguity_score_exact"]),
                            f"group ambiguity sum {gid} {window} {k_text} {method}")
                if method == "C":
                    for field in cb_exact_fields:
                        require(sum((Fraction(c[field]) for c in charts), ZERO)
                                == Fraction(group[field]),
                                f"group cb sum {field} {gid} {window} {k_text}")

    # k=0 A/B/C identical (apart from method label and C-only cb columns).
    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            for scope, chart in [("group", "ALL")] + [
                    ("chart", name) for name in EXPECTED_GROUPS[gid]]:
                reference = by_key[(gid, scope, chart, window, "0", "A")]
                for method in METHODS[1:]:
                    other = by_key[(gid, scope, chart, window, "0", method)]
                    for field in SUMMARY_FIELDS:
                        if field == "method" or field.startswith("cb_"):
                            continue
                        require(reference[field] == other[field],
                                f"k=0 methods differ {field} {gid} {scope} {chart}")
                c_row = by_key[(gid, scope, chart, window, "0", "C")]
                for field in cb_exact_fields:
                    require(Fraction(c_row[field]) == 0,
                            f"k=0 nonzero cb {field} {gid} {scope} {chart}")
                require(int(c_row["cb_improved_votes"]) == 0
                        and int(c_row["cb_worsened_votes"]) == 0
                        and int(c_row["cb_unchanged_votes"])
                        == int(c_row["total_votes"]),
                        f"k=0 cb vote counts {gid} {scope} {chart}")

    # G2 degenerate negative control: two charts have only one same-letter donor.
    for window, expected_score, expected_total in (
            ("full", Fraction(1004), 1594), ("tail", ZERO, 192)):
        for k in KS:
            for method in METHODS:
                row = by_key[("G2", "group", "ALL", window, str(k), method)]
                require(int(row["total_votes"]) == expected_total,
                        f"G2 total {window} {k} {method}")
                require(Fraction(row["score_exact"]) == expected_score,
                        f"G2 score {window} {k} {method}")
                for chart in EXPECTED_GROUPS["G2"]:
                    chart_row = by_key[("G2", "chart", chart, window, str(k),
                                        method)]
                    require(Fraction(chart_row["score_exact"])
                            == expected_score / 2,
                            f"G2 chart score {chart} {window} {k} {method}")
        label = by_key[("G2", "group", "ALL", window, LABEL_K, LABEL_METHOD)]
        require(Fraction(label["score_exact"]) == expected_score
                and int(label["total_votes"]) == expected_total,
                f"G2 label shortcut {window}")
        # G2 all methods/k/label identical apart from their labels.
        for scope, chart in [("group", "ALL")] + [
                ("chart", name) for name in EXPECTED_GROUPS["G2"]]:
            reference = by_key[("G2", scope, chart, window, "0", "A")]
            for k in KS:
                for method in METHODS:
                    other = by_key[("G2", scope, chart, window, str(k), method)]
                    for field in SUMMARY_FIELDS:
                        if field in ("k", "method") or field.startswith("cb_"):
                            continue
                        require(reference[field] == other[field],
                                f"G2 degenerate differs {field} {window} {k} "
                                f"{method} {scope} {chart}")
        ref_label = by_key[("G2", "group", "ALL", window, LABEL_K, LABEL_METHOD)]
        ref_a = by_key[("G2", "group", "ALL", window, "0", "A")]
        for field in SUMMARY_FIELDS:
            if field in ("k", "method") or field.startswith("cb_"):
                continue
            require(ref_label[field] == ref_a[field],
                    f"G2 label differs from leave-one-out {field} {window}")
        for k in KS:
            c_row = by_key[("G2", "group", "ALL", window, str(k), "C")]
            for field in cb_exact_fields:
                require(Fraction(c_row[field]) == 0,
                        f"G2 nonzero cb {field} {window} {k}")
            require(int(c_row["cb_improved_votes"]) == 0
                    and int(c_row["cb_worsened_votes"]) == 0,
                    f"G2 cb vote moves {window} {k}")

    # G6 tail: all k/methods same score/classes as k0, C-vs-B reductions zero,
    # ambiguity denominator zero and blank score fields.
    for k in KS:
        for method in METHODS:
            row = by_key[("G6", "group", "ALL", "tail", str(k), method)]
            require(Fraction(row["score_exact"]) == 256
                    and int(row["total_votes"]) == 288,
                    f"G6 tail score {k} {method}")
            require(int(row["ambiguity_votes"]) == 0
                    and row["ambiguity_score_exact"] == ""
                    and row["ambiguity_score_rate"] == "",
                    f"G6 tail ambiguity blank {k} {method}")
            reference = by_key[("G6", "group", "ALL", "tail", "0", "A")]
            for field in ("score_exact", "match_exact", "miss_exact", "false_exact",
                          "count_error_exact", "multiset_error_exact",
                          "single_multiset_error_exact"):
                require(row[field] == reference[field],
                        f"G6 tail class differs {field} {k} {method}")
        c_row = by_key[("G6", "group", "ALL", "tail", str(k), "C")]
        for field in cb_exact_fields:
            require(Fraction(c_row[field]) == 0,
                    f"G6 tail nonzero cb {field} {k}")
        require(int(c_row["cb_improved_votes"]) == 0
                and int(c_row["cb_worsened_votes"]) == 0
                and int(c_row["cb_unchanged_votes"]) == 288,
                f"G6 tail cb vote counts {k}")

    # Shortcut baselines and fixed ambiguity subset values.
    expected_label = {
        ("G6", "full"): (Fraction(2701), 3942),
        ("G6", "tail"): (Fraction(224), 288),
        ("G2", "full"): (Fraction(1004), 1594),
        ("G2", "tail"): (ZERO, 192),
    }
    for (gid, window), (score, total) in expected_label.items():
        row = by_key[(gid, "group", "ALL", window, LABEL_K, LABEL_METHOD)]
        require(Fraction(row["score_exact"]) == score
                and int(row["total_votes"]) == total,
                f"label baseline {gid} {window}")
    amb_group = by_key[("G6", "group", "ALL", "full", "0", "A")]
    require(int(amb_group["ambiguity_votes"]) == 10,
            "G6 full ambiguity denominator")
    expected_amb_charts = {"5KN": 1, "5KH": 1, "7KN": 2, "7KH": 2,
                           "14KN": 2, "14KH": 2}
    for chart, count in expected_amb_charts.items():
        require(int(by_key[("G6", "chart", chart, "full", "0", "A")]
                    ["ambiguity_votes"]) == count,
                f"ambiguity chart denominator {chart}")
    for (k_text, method), expected in (
            (("0", "A"), Fraction(10)), (("0", "B"), Fraction(10)),
            (("0", "C"), Fraction(10)), (("1", "A"), Fraction(9)),
            (("1", "B"), Fraction(9)), (("1", "C"), Fraction(10)),
            (("4", "A"), Fraction(10)), (("4", "B"), Fraction(10)),
            (("4", "C"), Fraction(10)), (("16", "A"), Fraction(8)),
            (("16", "B"), Fraction(9)), (("16", "C"), Fraction(9)),
            ((LABEL_K, LABEL_METHOD), Fraction(8))):
        row = by_key[("G6", "group", "ALL", "full", k_text, method)]
        require(Fraction(row["ambiguity_score_exact"]) == expected,
                f"ambiguity score {k_text} {method}")
    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            for k_text, method in [(str(k), m) for k in KS for m in METHODS] + [
                    (LABEL_K, LABEL_METHOD)]:
                row = by_key[(gid, "group", "ALL", window, k_text, method)]
                if (gid, window) != ("G6", "full"):
                    require(int(row["ambiguity_votes"]) == 0
                            and row["ambiguity_score_exact"] == ""
                            and row["ambiguity_score"] == ""
                            and row["ambiguity_score_rate"] == "",
                            f"zero denominator not blank {gid} {window} "
                            f"{k_text} {method}")

    # Fixed closure / gain summaries for G6 full C-vs-B.
    expected_cb = {
        "1": (Fraction(125, 6), Fraction(7), Fraction(11, 2),
              Fraction(23, 6), Fraction(9, 2)),
        "4": (Fraction(1253, 12), Fraction(367, 12), Fraction(35),
              Fraction(313, 12), Fraction(51, 4)),
        "16": (Fraction(53, 3), Fraction(-39, 2), Fraction(15, 2),
               Fraction(29, 6), Fraction(149, 6)),
    }
    for k_text, (total, miss, false, count, multiset) in expected_cb.items():
        row = by_key[("G6", "group", "ALL", "full", k_text, "C")]
        require(Fraction(row["cb_total_reduction_exact"]) == total
                and Fraction(row["cb_miss_reduction_exact"]) == miss
                and Fraction(row["cb_false_reduction_exact"]) == false
                and Fraction(row["cb_count_reduction_exact"]) == count
                and Fraction(row["cb_multiset_reduction_exact"]) == multiset,
                f"G6 full C-vs-B decomposition k={k_text}")
    row0 = by_key[("G6", "group", "ALL", "full", "0", "C")]
    require(Fraction(row0["cb_total_reduction_exact"]) == 0,
            "G6 full k=0 C-vs-B zero")

    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            scores = "/".join(
                by_key[(gid, "group", "ALL", window, str(k), m)]["score_exact"]
                for k in KS for m in METHODS)
            print(f"{gid} {window} group score_exact by k,A/B/C:", scores)
            print(f"{gid} {window} group label shortcut:", by_key[
                (gid, "group", "ALL", window, LABEL_K, LABEL_METHOD)]["score_exact"])
    print("Matches Study 31 snapshot exactly: 240/240 scores")
    print("G2 degenerate: 1004/1594 full, 0/192 tail for all k/methods/label")
    print("OK - choice errors: 260 rows, five classes sum to votes, "
          "C-vs-B closes, G6 tail flat, zero-denominator ambiguity blank")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path,
                     help="New or empty output directory for summary CSV")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty local directory for per-vote audit CSVs")
    args = cli.parse_args(argv)
    if args.first_time or args.out or args.raw_out:
        if not args.first_time or not args.out:
            cli.error("--first-time and --out are required together")
        try:
            ct.ensure_fresh(args.out, "--out")
            if args.raw_out:
                ct.ensure_fresh(args.raw_out, "--raw-out")
                if args.out.resolve() == args.raw_out.resolve():
                    raise ValueError("--out and --raw-out must be different directories")
            result = compute(args.first_time)
            write_outputs(args.out, args.raw_out, result)
            print_report(result)
            compare_snapshot(args.out)
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"Error: {exc}")
    else:
        try:
            check(DATA)
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"Error: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
