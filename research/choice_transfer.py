"""Study 31: same-mix leave-one-chart-out history retrieval diagnostics.

Reuses Study 30 groups, shared exact full-event timelines and immutable playable
selection multisets.  For each target vote the target chart is removed from the
donor pool.  Distances between strictly past target/donor histories (A/B/C)
select the nearest donor(s); all tied nearest donors are retained.  The nearest
donors' current votes are pooled, their mode tokens share uniform random mass
(Fraction expected full-match score), and the target's current vote is scored
against that prediction distribution.  G2 is a degenerate two-chart negative
control with one donor.  All numbers are descriptive same-song diagnostics
using known chart answers, not a train/test split, model score, or mixing
prediction.
"""
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

import choice_conflicts as cc
import choice_history as ch
from reproduce import read_csv

DATA = Path(__file__).resolve().parent / "data"
SNAPSHOT = "choice_transfer.csv"
KS = (0, 1, 4, 16)
METHODS = ("A", "B", "C")
WINDOWS = cc.WINDOWS
ZERO = Fraction(0, 1)
EXPECTED_GROUPS = ch.EXPECTED_GROUPS

SUMMARY_FIELDS = (
    "group_id", "scope", "chart", "group_size", "charts", "window",
    "start_bar", "end_bar", "k", "method", "instants", "total_votes",
    "score_exact", "score", "score_rate", "k0_score_exact", "k0_score",
    "gain_vs_k0_exact", "loss_vs_k0_exact", "net_vs_k0_exact",
    "gain_vs_k0", "loss_vs_k0", "net_vs_k0",
    "unique_nearest_votes", "mode_tie_votes", "no_correct_donor_votes",
    "reachable_upper_votes", "reachable_upper_rate",
)
VOTE_FIELDS = (
    "group_id", "group_size", "charts", "window", "start_bar", "end_bar",
    "k", "method", "measure", "fraction", "target_chart", "target_selection",
    "nearest_count", "nearest_donors", "nearest_donor_votes", "donor_distances",
    "mode_votes", "mode_tie_count", "mode_tokens", "prediction_distribution",
    "score_exact", "score", "k0_score_exact", "delta_score_exact",
    "delta_score", "unique_nearest", "mode_tie", "no_correct_donor",
    "reachable_upper",
)
RAW_FILES = ("transfer_votes.csv", "improvements.csv", "failures.csv")


def fraction_text(value):
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def display_token(token):
    return ch.format_token(token) or "<blank>"


def token_count(token):
    return sum(int(count) for _, count in token)


def multiset_l1(left, right):
    """L1 distance between exact sample-name multiplicity maps."""
    left_map, right_map = dict(left), dict(right)
    return sum(abs(left_map.get(name, 0) - right_map.get(name, 0))
               for name in set(left_map) | set(right_map))


def history_distance(target_past, donor_past, method):
    """Distance between aligned strictly-past token sequences."""
    if len(target_past) != len(donor_past):
        raise ValueError("Past histories must use the same aligned instants")
    if method == "A":
        return abs(sum(token_count(token) for token in target_past)
                   - sum(token_count(token) for token in donor_past))
    if method == "B":
        return sum(abs(token_count(left) - token_count(right))
                   for left, right in zip(target_past, donor_past))
    if method == "C":
        return sum(multiset_l1(left, right)
                   for left, right in zip(target_past, donor_past))
    raise ValueError(f"Unknown method: {method}")


def predict(target, instant, tokens, times, index, k, method, members):
    """Prediction distribution using target past, donor past, donor current only.

    The target's current and future tokens are never read here; scoring uses the
    target's current token separately in evaluate.
    """
    k = int(k)
    if k < 0:
        raise ValueError(f"k must be non-negative: {k}")
    donors = [chart for chart in members if chart != target]
    if not donors:
        raise ValueError(f"No donors for target chart: {target}")
    position = index[instant]
    past = times[max(0, position - k):position]
    target_past = tuple(tokens[target][item] for item in past)
    distances = {}
    for donor in donors:
        donor_past = tuple(tokens[donor][item] for item in past)
        distances[donor] = history_distance(target_past, donor_past, method)
    nearest_distance = min(distances.values())
    nearest = tuple(donor for donor in donors
                    if distances[donor] == nearest_distance)
    donor_tokens = Counter(tokens[donor][instant] for donor in nearest)
    mode_votes = max(donor_tokens.values())
    modes = tuple(sorted(token for token, count in donor_tokens.items()
                         if count == mode_votes))
    distribution = {token: Fraction(1, len(modes)) for token in modes}
    return dict(target_past=target_past, distances=distances,
                nearest_distance=nearest_distance, nearest=nearest,
                donor_tokens=donor_tokens,
                nearest_tokens=tuple((donor, tokens[donor][instant])
                                     for donor in nearest),
                mode_votes=mode_votes, modes=modes,
                distribution=distribution)


def aggregate_votes(votes, identity):
    total = len(votes)
    if total == 0:
        raise ValueError(f"No votes to aggregate: {identity}")
    score = sum((Fraction(row["score_exact"]) for row in votes), ZERO)
    k0_score = sum((Fraction(row["k0_score_exact"]) for row in votes), ZERO)
    deltas = [Fraction(row["delta_score_exact"]) for row in votes]
    gain = sum((delta for delta in deltas if delta > 0), ZERO)
    loss = sum((delta for delta in deltas if delta < 0), ZERO)
    net = sum(deltas, ZERO)
    if gain + loss != net or net != score - k0_score:
        raise AssertionError(f"Gain/loss closure failed: {identity}")
    unique = sum(int(row["unique_nearest"]) for row in votes)
    mode_tie = sum(int(row["mode_tie"]) for row in votes)
    no_correct = sum(int(row["no_correct_donor"]) for row in votes)
    reachable = sum(int(row["reachable_upper"]) for row in votes)
    if no_correct + reachable != total:
        raise AssertionError(f"Reachable upper does not close: {identity}")
    if not (ZERO <= score <= reachable <= total) or gain < 0 or loss > 0:
        raise AssertionError(f"Score bounds failed: {identity}")
    row = dict(identity)
    row.update(
        total_votes=total,
        score_exact=fraction_text(score),
        score=round(float(score), 9),
        score_rate=round(float(score / total), 9),
        k0_score_exact=fraction_text(k0_score),
        k0_score=round(float(k0_score), 9),
        gain_vs_k0_exact=fraction_text(gain),
        loss_vs_k0_exact=fraction_text(loss),
        net_vs_k0_exact=fraction_text(net),
        gain_vs_k0=round(float(gain), 9),
        loss_vs_k0=round(float(loss), 9),
        net_vs_k0=round(float(net), 9),
        unique_nearest_votes=unique,
        mode_tie_votes=mode_tie,
        no_correct_donor_votes=no_correct,
        reachable_upper_votes=reachable,
        reachable_upper_rate=round(float(Fraction(reachable, total)), 9),
    )
    return row


def evaluate(charts, groups, ks=KS, methods=METHODS, windows=WINDOWS):
    rows, votes = [], []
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
            baseline = {}
            for instant in window_times:
                for chart in members:
                    pred0 = predict(chart, instant, tokens, times, index, 0,
                                    methods[0], members)
                    baseline[(chart, instant)] = pred0["distribution"].get(
                        tokens[chart][instant], ZERO)
            for k in ks:
                for method in methods:
                    config_votes = []
                    for instant in window_times:
                        for chart in members:
                            pred = predict(chart, instant, tokens, times, index,
                                           k, method, members)
                            target_token = tokens[chart][instant]
                            score = pred["distribution"].get(target_token, ZERO)
                            k0_score = baseline[(chart, instant)]
                            if k == 0 and score != k0_score:
                                raise AssertionError(
                                    f"k=0 methods disagree: {gid} {window} {chart} {instant}")
                            delta = score - k0_score
                            nearest = list(pred["nearest"])
                            no_correct = int(target_token not in pred["donor_tokens"])
                            vote = dict(
                                group_id=gid, group_size=size,
                                charts="|".join(members), window=window,
                                start_bar=lo, end_bar=hi, k=k, method=method,
                                measure=instant[0], fraction=str(instant[1]),
                                target_chart=chart,
                                target_selection=display_token(target_token),
                                nearest_count=len(nearest),
                                nearest_donors="|".join(nearest),
                                nearest_donor_votes=" ; ".join(
                                    f"{donor}={display_token(tokens[donor][instant])}"
                                    for donor in nearest),
                                donor_distances=" ; ".join(
                                    f"{donor}:{pred['distances'][donor]}"
                                    for donor in members if donor != chart),
                                mode_votes=pred["mode_votes"],
                                mode_tie_count=len(pred["modes"]),
                                mode_tokens=" ; ".join(
                                    display_token(token) for token in pred["modes"]),
                                prediction_distribution=" ; ".join(
                                    f"{display_token(token)}:{fraction_text(prob)}"
                                    for token, prob in pred["distribution"].items()),
                                score_exact=fraction_text(score),
                                score=round(float(score), 9),
                                k0_score_exact=fraction_text(k0_score),
                                delta_score_exact=fraction_text(delta),
                                delta_score=round(float(delta), 9),
                                unique_nearest=int(len(nearest) == 1),
                                mode_tie=int(len(pred["modes"]) > 1),
                                no_correct_donor=no_correct,
                                reachable_upper=1 - no_correct,
                            )
                            config_votes.append(vote)
                    common = dict(
                        group_id=gid, group_size=size, charts="|".join(members),
                        window=window, start_bar=lo, end_bar=hi, k=k,
                        method=method, instants=len(window_times),
                    )
                    rows.append(aggregate_votes(
                        config_votes, dict(common, scope="group", chart="ALL")))
                    for chart in members:
                        chart_votes = [vote for vote in config_votes
                                       if vote["target_chart"] == chart]
                        rows.append(aggregate_votes(
                            chart_votes, dict(common, scope="chart", chart=chart)))
                    votes.extend(config_votes)
    return dict(rows=rows, votes=votes)


def compute(archive):
    charts, groups = ch.load_archive_groups(Path(archive))
    return evaluate(charts, groups)


def ensure_fresh(path, label):
    path = Path(path)
    resolved = path.resolve()
    data_root = (Path(__file__).resolve().parent / "data").resolve()
    if resolved == data_root or data_root in resolved.parents:
        raise ValueError(f"Refusing to target research/data with {label}")
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"{label} path is not a directory: {path}")
        if any(resolved.iterdir()):
            raise ValueError(f"{label} directory is not empty; refusing to overwrite: {path}")
    return path


def write_outputs(out, raw_out, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ch.write_table(out / SNAPSHOT, SUMMARY_FIELDS, result["rows"])
    if raw_out is not None:
        raw_out = Path(raw_out)
        raw_out.mkdir(parents=True, exist_ok=True)
        ch.write_table(raw_out / "transfer_votes.csv", VOTE_FIELDS, result["votes"])
        improvements = [row for row in result["votes"]
                        if Fraction(row["delta_score_exact"]) > 0]
        failures = [row for row in result["votes"]
                    if Fraction(row["delta_score_exact"]) < 0]
        ch.write_table(raw_out / "improvements.csv", VOTE_FIELDS, improvements)
        ch.write_table(raw_out / "failures.csv", VOTE_FIELDS, failures)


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
        print(f"{row['group_id']} {row['window']} k={row['k']} {row['method']}: "
              f"total={row['total_votes']} score={row['score_exact']} "
              f"rate={row['score_rate']} k0={row['k0_score_exact']} "
              f"gain={row['gain_vs_k0_exact']} loss={row['loss_vs_k0_exact']} "
              f"unique={row['unique_nearest_votes']} tie={row['mode_tie_votes']} "
              f"no_correct={row['no_correct_donor_votes']} "
              f"upper={row['reachable_upper_votes']}")
    print("Vote rows:", len(result["votes"]))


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
    expected_keys = set()
    for gid in ("G6", "G2"):
        scopes = [("group", "ALL")] + [("chart", chart)
                                       for chart in EXPECTED_GROUPS[gid]]
        for window, _, _ in WINDOWS:
            for k in KS:
                for method in METHODS:
                    for scope, chart in scopes:
                        expected_keys.add((gid, scope, chart, window, k, method))
    require(len(rows) == len(expected_keys) == 240,
            "choice_transfer rows: (2 groups) 10 scopes x 2 windows x 4 k x 3 methods")
    require(tuple(rows[0].keys()) == SUMMARY_FIELDS, "choice_transfer columns")
    by_key = {}
    for row in rows:
        key = (row["group_id"], row["scope"], row["chart"], row["window"],
               int(row["k"]), row["method"])
        require(key not in by_key, f"duplicate row {key}")
        require(key in expected_keys, f"unexpected row {key}")
        by_key[key] = row
    require(set(by_key) == expected_keys, "missing combination")

    modes = {(row["group_id"], row["window"]): row
             for row in read_csv("choice_modes.csv", root)
             if row["included"] == "1"}
    require(set(modes) == {("G6", "full"), ("G6", "tail"),
                           ("G2", "full"), ("G2", "tail")}, "29 included groups")

    for gid, scope, chart, window, k, method in sorted(expected_keys, key=str):
        row = by_key[(gid, scope, chart, window, k, method)]
        reference = modes[(gid, window)]
        size = len(EXPECTED_GROUPS[gid])
        require(int(row["group_size"]) == size, f"group size {gid}")
        require(row["charts"] == "|".join(EXPECTED_GROUPS[gid]), f"charts {gid}")
        require(int(row["start_bar"]) == int(reference["start_bar"])
                and int(row["end_bar"]) == int(reference["end_bar"]),
                f"window bounds {gid} {window}")
        instants = int(row["instants"])
        total = int(row["total_votes"])
        require(instants == int(reference["instants"]),
                f"instants vs 29 {gid} {window}")
        if scope == "group":
            require(total == int(reference["total_votes"]) == instants * size,
                    f"group total votes {gid} {window}")
        else:
            require(total == instants, f"chart total votes {gid} {chart} {window}")
        score = parse_fraction_text(row["score_exact"], f"score {gid} {scope} {chart}")
        k0_score = parse_fraction_text(row["k0_score_exact"], f"k0 {gid} {scope}")
        gain = parse_fraction_text(row["gain_vs_k0_exact"], f"gain {gid} {scope}")
        loss = parse_fraction_text(row["loss_vs_k0_exact"], f"loss {gid} {scope}")
        net = parse_fraction_text(row["net_vs_k0_exact"], f"net {gid} {scope}")
        require(gain >= 0 and loss <= 0, f"gain/loss sign {gid} {scope} {chart}")
        require(gain + loss == net, f"gain+loss != net {gid} {scope} {chart} {k} {method}")
        require(net == score - k0_score, f"net != score-k0 {gid} {scope} {chart} {k} {method}")
        unique = int(row["unique_nearest_votes"])
        tie = int(row["mode_tie_votes"])
        no_correct = int(row["no_correct_donor_votes"])
        upper = int(row["reachable_upper_votes"])
        require(0 <= unique <= total and 0 <= tie <= total,
                f"diagnostic vote bounds {gid} {scope} {chart}")
        require(0 <= no_correct <= total, f"no_correct bounds {gid} {scope} {chart}")
        require(no_correct + upper == total, f"no_correct+upper {gid} {scope} {chart}")
        require(ZERO <= score <= upper <= total, f"score <= upper <= total {gid} {scope}")
        require(ZERO <= k0_score <= total, f"k0 score bounds {gid} {scope}")
        require(float(row["score"]) == round(float(score), 9), f"score decimal {gid} {scope}")
        require(float(row["score_rate"]) == round(float(score / total), 9),
                f"score rate {gid} {scope} {chart} {window} {k} {method}")
        require(float(row["k0_score"]) == round(float(k0_score), 9),
                f"k0 decimal {gid} {scope}")
        for name, exact in (("gain_vs_k0", gain), ("loss_vs_k0", loss),
                            ("net_vs_k0", net)):
            require(float(row[name]) == round(float(exact), 9),
                    f"{name} decimal {gid} {scope} {chart} {k} {method}")
        require(float(row["reachable_upper_rate"])
                == round(float(Fraction(upper, total)), 9),
                f"upper rate {gid} {scope}")

    # Group rows equal sums over their chart rows; instants agree across charts.
    additive = ("total_votes", "unique_nearest_votes", "mode_tie_votes",
                "no_correct_donor_votes", "reachable_upper_votes")
    exact_names = ("score_exact", "k0_score_exact", "gain_vs_k0_exact",
                   "loss_vs_k0_exact", "net_vs_k0_exact")
    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            for k in KS:
                for method in METHODS:
                    group = by_key[(gid, "group", "ALL", window, k, method)]
                    charts = [by_key[(gid, "chart", chart, window, k, method)]
                              for chart in EXPECTED_GROUPS[gid]]
                    require(all(int(c["instants"]) == int(group["instants"])
                                for c in charts), f"chart instants {gid} {window}")
                    for field in additive:
                        require(sum(int(c[field]) for c in charts)
                                == int(group[field]),
                                f"group sum {field} {gid} {window} {k} {method}")
                    for field in exact_names:
                        require(sum((Fraction(c[field]) for c in charts), ZERO)
                                == Fraction(group[field]),
                                f"group sum {field} {gid} {window} {k} {method}")

    # k=0: A/B/C identical, equals leave-one-out unconditional donor voting.
    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            for scope, chart in [("group", "ALL")] + [
                    ("chart", name) for name in EXPECTED_GROUPS[gid]]:
                reference = by_key[(gid, scope, chart, window, 0, METHODS[0])]
                for method in METHODS[1:]:
                    other = by_key[(gid, scope, chart, window, 0, method)]
                    require({key: value for key, value in reference.items()
                             if key != "method"}
                            == {key: value for key, value in other.items()
                                if key != "method"},
                            f"k=0 methods differ {gid} {scope} {chart} {window}")
                require(Fraction(reference["score_exact"])
                        == Fraction(reference["k0_score_exact"]),
                        f"k=0 score != k0 score {gid} {scope} {chart} {window}")
                for field in ("gain_vs_k0_exact", "loss_vs_k0_exact", "net_vs_k0_exact"):
                    require(Fraction(reference[field]) == 0,
                            f"k=0 nonzero {field} {gid} {scope} {chart} {window}")
                total = int(reference["total_votes"])
                unique = int(reference["unique_nearest_votes"])
                if gid == "G6":
                    require(unique == 0, f"k=0 G6 unique nearest {scope} {chart} {window}")
                else:
                    require(unique == total and int(reference["mode_tie_votes"]) == 0,
                            f"k=0 G2 single donor {scope} {chart} {window}")

    # G2 degenerate negative control: one donor always, all k/methods identical
    # to unconditional other-chart vote.
    for window, expected_score, expected_total, no_correct_expected in (
            ("full", Fraction(1004), 1594, 590),
            ("tail", ZERO, 192, 192)):
        for k in KS:
            for method in METHODS:
                row = by_key[("G2", "group", "ALL", window, k, method)]
                require(int(row["total_votes"]) == expected_total,
                        f"G2 total {window}")
                require(Fraction(row["score_exact"]) == expected_score,
                        f"G2 score {window} {k} {method}")
                require(Fraction(row["score_exact"]) / int(row["total_votes"])
                        == expected_score / expected_total,
                        f"G2 score rate exact {window} {k} {method}")
                require(int(row["unique_nearest_votes"]) == expected_total
                        and int(row["mode_tie_votes"]) == 0,
                        f"G2 single donor diagnostics {window} {k} {method}")
                require(int(row["no_correct_donor_votes"]) == no_correct_expected
                        and int(row["reachable_upper_votes"])
                        == expected_total - no_correct_expected,
                        f"G2 donor diagnostics {window} {k} {method}")
                require(Fraction(row["gain_vs_k0_exact"]) == 0
                        and Fraction(row["loss_vs_k0_exact"]) == 0,
                        f"G2 gain/loss {window} {k} {method}")
                for chart in EXPECTED_GROUPS["G2"]:
                    chart_row = by_key[("G2", "chart", chart, window, k, method)]
                    chart_total = expected_total // 2
                    require(int(chart_row["total_votes"]) == chart_total,
                            f"G2 chart total {chart} {window}")
                    require(Fraction(chart_row["score_exact"])
                            == expected_score / 2,
                            f"G2 chart score {chart} {window} {k} {method}")

    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            scores = "/".join(by_key[(gid, "group", "ALL", window, k, m)]["score_exact"]
                              for k in KS for m in METHODS)
            print(f"{gid} {window} group score_exact by k,A/B/C:", scores)
    print("G2 control matches 1004/1594 full and 0/192 tail for all k/methods")
    print("OK - choice transfer: 240 rows (10 scopes x 2 windows x 4 k x 3 methods), "
          "k=0 A/B/C equal, gain/loss closed, score <= reachable upper")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path, help="New or empty output directory for summary CSV")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty local directory for per-vote audit CSVs")
    args = cli.parse_args(argv)
    if args.first_time or args.out or args.raw_out:
        if not args.first_time or not args.out:
            cli.error("--first-time and --out are required together")
        try:
            ensure_fresh(args.out, "--out")
            if args.raw_out:
                ensure_fresh(args.raw_out, "--raw-out")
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
