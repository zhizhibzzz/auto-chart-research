"""Study 30: exploratory history-context upper bounds on known choices.

Reuses Study 29 groups and exact playable-selection multisets.  At every full
event instant each chart casts one vote (including blank).  Votes are bucketed
by the current instant plus the chart's strictly past k full-event selections
(sequence), or a control using only the total playable sample count over the
same past window.  The sum of bucket modes is an explicitly post-hoc upper
bound, not a model score or a predictive claim.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import choice_conflicts as cc
from reproduce import read_csv

DATA = Path(__file__).resolve().parent / "data"
SNAPSHOT = "choice_history.csv"
KS = (0, 1, 4, 16)
METHODS = ("sequence", "count")
WINDOWS = cc.WINDOWS
FULL_START, FULL_END = 1, 56
EXPECTED_GROUPS = {
    "G6": ["5KN", "5KH", "7KN", "7KH", "14KN", "14KH"],
    "G2": ["5KA", "7KA"],
    "G1": ["14KA"],
}

FIELDS = (
    "group_id", "group_size", "charts", "window", "start_bar", "end_bar",
    "k", "method", "instants", "total_votes", "mode_votes", "errors",
    "error_rate", "buckets", "single_chart_buckets",
    "single_chart_bucket_votes", "multi_chart_buckets", "multi_chart_votes",
    "multi_chart_errors", "multi_chart_error_rate", "conflict_buckets",
    "conflict_bucket_votes",
)
COUNT_FIELDS = (
    "group_size", "start_bar", "end_bar", "k", "instants", "total_votes",
    "mode_votes", "errors", "buckets", "single_chart_buckets",
    "single_chart_bucket_votes", "multi_chart_buckets", "multi_chart_votes",
    "multi_chart_errors", "conflict_buckets", "conflict_bucket_votes",
)
POINT_FIELDS = (
    "group_id", "group_size", "window", "start_bar", "end_bar", "k", "method",
    "measure", "fraction", "chart", "selection", "history", "bucket_size",
    "bucket_distinct_charts", "single_chart_bucket", "bucket_mode_selection",
    "bucket_mode_votes", "bucket_conflict", "is_error",
)
RESIDUAL_BUCKET_FIELDS = (
    "group_id", "group_size", "window", "measure", "fraction", "k", "method",
    "history", "bucket_size", "mode_votes", "errors", "distinct_charts",
    "single_chart_bucket", "mode_selection", "votes",
)
RAW_FILES = ("history_points.csv", "residual_buckets.csv", "residual_failures.csv")


def ratio(numerator, denominator):
    return "" if denominator == 0 else round(numerator / denominator, 9)


def selection_token(selection):
    """Immutable multiset token preserving exact sample multiplicities."""
    return tuple(sorted((str(name), int(count)) for name, count in selection.items()
                        if count))


def token_selection(token):
    return Counter(dict(token))


def format_token(token):
    return cc.format_selection(token_selection(token))


def history_text(method, history):
    if method == "count":
        return str(history)
    return " ; ".join(format_token(token) or "<blank>" for token in history)


def write_table(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare_group(charts, members):
    """Return shared sorted full-event instants and per-chart vote tokens."""
    time_sets = []
    selections = {}
    for chart in members:
        events = charts[chart]
        time_sets.append(cc.event_times(events, FULL_START, FULL_END))
        selections[chart] = cc.selection_timeline(events, FULL_START, FULL_END)
    if not time_sets or any(times != time_sets[0] for times in time_sets[1:]):
        raise ValueError(f"Charts in group do not share full-event instants: {members}")
    times = sorted(time_sets[0])
    if not times:
        raise ValueError(f"Group has no full-event instants: {members}")
    tokens = {
        chart: {instant: selection_token(selections[chart].get(instant, Counter()))
                for instant in times}
        for chart in members
    }
    return times, tokens


def history_for(tokens_by_time, times, index, instant, k, method):
    """Strictly past k instants in the full timeline; beginning is truncated."""
    position = index[instant]
    past = times[max(0, position - k):position]
    if method == "sequence":
        return tuple(tokens_by_time[item] for item in past)
    if method == "count":
        return sum(count for item in past for _, count in tokens_by_time[item])
    raise ValueError(f"Unknown method: {method}")


def evaluate(charts, groups, ks=KS, methods=METHODS, windows=WINDOWS):
    rows, points, residual_buckets = [], [], []
    for group in groups:
        if group["size"] < 2:
            continue
        gid, size, members = group["group_id"], group["size"], group["charts"]
        times, tokens = prepare_group(charts, members)
        index = {instant: position for position, instant in enumerate(times)}
        for window, lo, hi in windows:
            window_times = [instant for instant in times if lo <= instant[0] <= hi]
            if not window_times:
                raise ValueError(f"Empty window {window}: {gid} #{lo:03d}-{hi:03d}")
            for k in ks:
                for method in methods:
                    buckets = defaultdict(list)
                    for instant in window_times:
                        for chart in members:
                            history = history_for(tokens[chart], times, index, instant, k, method)
                            buckets[(instant, history)].append((chart, tokens[chart][instant]))
                    infos = {}
                    buckets_count = single_chart_buckets = conflict_buckets = 0
                    mode_votes = total_votes = errors = 0
                    single_chart_votes = multi_chart_votes = multi_chart_errors = 0
                    conflict_bucket_votes = 0
                    for key in sorted(buckets):
                        votes = buckets[key]
                        token_counts = Counter(token for _, token in votes)
                        top = max(token_counts.values())
                        mode_token = min(token for token, count in token_counts.items()
                                         if count == top)
                        bucket_errors = len(votes) - top
                        distinct_charts = len({chart for chart, _ in votes})
                        single_chart = distinct_charts == 1
                        conflict = len(token_counts) > 1
                        infos[key] = dict(mode_token=mode_token, mode_votes=top,
                                          errors=bucket_errors,
                                          distinct_charts=distinct_charts,
                                          single_chart=single_chart,
                                          conflict=conflict)
                        buckets_count += 1
                        total_votes += len(votes)
                        mode_votes += top
                        errors += bucket_errors
                        if single_chart:
                            single_chart_buckets += 1
                            single_chart_votes += len(votes)
                        else:
                            multi_chart_votes += len(votes)
                            multi_chart_errors += bucket_errors
                        if conflict:
                            conflict_buckets += 1
                            conflict_bucket_votes += len(votes)
                            if k == 16 and method == "sequence":
                                residual_buckets.append(dict(
                                    group_id=gid, group_size=size, window=window,
                                    measure=key[0][0], fraction=str(key[0][1]), k=k,
                                    method=method, history=history_text(method, key[1]),
                                    bucket_size=len(votes), mode_votes=top,
                                    errors=bucket_errors, distinct_charts=distinct_charts,
                                    single_chart_bucket=int(single_chart),
                                    mode_selection=format_token(mode_token),
                                    votes=" ; ".join(
                                        f"{chart}={format_token(token) or '<blank>'}"
                                        for chart, token in votes)))
                    multi_chart_buckets = buckets_count - single_chart_buckets
                    row = dict(
                        group_id=gid, group_size=size, charts="|".join(members),
                        window=window, start_bar=lo, end_bar=hi, k=k, method=method,
                        instants=len(window_times), total_votes=total_votes,
                        mode_votes=mode_votes, errors=errors,
                        error_rate=ratio(errors, total_votes), buckets=buckets_count,
                        single_chart_buckets=single_chart_buckets,
                        single_chart_bucket_votes=single_chart_votes,
                        multi_chart_buckets=multi_chart_buckets,
                        multi_chart_votes=multi_chart_votes,
                        multi_chart_errors=multi_chart_errors,
                        multi_chart_error_rate=ratio(multi_chart_errors, multi_chart_votes),
                        conflict_buckets=conflict_buckets,
                        conflict_bucket_votes=conflict_bucket_votes)
                    rows.append(row)

                    row_points = []
                    for instant in window_times:
                        for chart in members:
                            history = history_for(tokens[chart], times, index, instant,
                                                  k, method)
                            key = (instant, history)
                            info = infos[key]
                            token = tokens[chart][instant]
                            point = dict(
                                group_id=gid, group_size=size, window=window,
                                start_bar=lo, end_bar=hi, k=k, method=method,
                                measure=instant[0], fraction=str(instant[1]),
                                chart=chart, selection=format_token(token),
                                history=history_text(method, history),
                                bucket_size=len(buckets[key]),
                                bucket_distinct_charts=info["distinct_charts"],
                                single_chart_bucket=int(info["single_chart"]),
                                bucket_mode_selection=format_token(info["mode_token"]),
                                bucket_mode_votes=info["mode_votes"],
                                bucket_conflict=int(info["conflict"]),
                                is_error=int(token != info["mode_token"]))
                            row_points.append(point)
                    if sum(point["is_error"] for point in row_points) != errors:
                        raise AssertionError("Point errors do not sum to bucket errors")
                    points.extend(row_points)
    return rows, points, residual_buckets


def load_archive_groups(archive):
    charts = cc.load_charts(Path(archive))
    groups = cc.group_charts(charts, cc.CHART_ORDER)
    if sorted(group["size"] for group in groups) != [1, 2, 6]:
        raise ValueError("Unexpected group sizes")
    if {group["group_id"]: group["charts"] for group in groups} != EXPECTED_GROUPS:
        raise ValueError("Unexpected chart grouping")
    return charts, groups


def compute(archive):
    charts, groups = load_archive_groups(archive)
    rows, points, residual_buckets = evaluate(charts, groups)
    return dict(rows=rows, points=points, residual_buckets=residual_buckets)


def ensure_fresh(path, label):
    path = Path(path)
    resolved = path.resolve()
    data_root = DATA.resolve()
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
    write_table(out / SNAPSHOT, FIELDS, result["rows"])
    if raw_out is not None:
        raw_out = Path(raw_out)
        raw_out.mkdir(parents=True, exist_ok=True)
        write_table(raw_out / "history_points.csv", POINT_FIELDS, result["points"])
        write_table(raw_out / "residual_buckets.csv", RESIDUAL_BUCKET_FIELDS,
                    result["residual_buckets"])
        residual_failures = [
            point for point in result["points"]
            if point["k"] == 16 and point["method"] == "sequence"
            and point["bucket_conflict"] == 1
        ]
        write_table(raw_out / "residual_failures.csv", POINT_FIELDS, residual_failures)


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
        print(f"{row['group_id']} {row['window']} k={row['k']} {row['method']}: "
              f"instants={row['instants']} total={row['total_votes']} "
              f"mode={row['mode_votes']} errors={row['errors']} "
              f"rate={row['error_rate']} single_chart_votes="
              f"{row['single_chart_bucket_votes']} conflict_buckets="
              f"{row['conflict_buckets']}")
    print("Residual k=16 sequence conflict buckets:", len(result["residual_buckets"]))


def rate_matches(cell, numerator, denominator):
    if denominator == 0:
        return cell == ""
    return cell != "" and float(cell) == round(numerator / denominator, 9)


def check(root=DATA):
    root = Path(root)

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    rows = read_csv(SNAPSHOT, root)
    require(len(rows) == 32, "choice_history rows: 2 groups x 2 windows x 4 k x 2 methods")
    require(tuple(rows[0].keys()) == FIELDS, "choice_history columns")
    expected_keys = {
        (gid, window, k, method)
        for gid in ("G6", "G2")
        for window, _, _ in WINDOWS
        for k in KS
        for method in METHODS
    }
    by_key = {}
    for row in rows:
        key = (row["group_id"], row["window"], int(row["k"]), row["method"])
        require(key not in by_key, f"duplicate row {key}")
        require(key in expected_keys, f"unexpected row {key}")
        by_key[key] = row
    require(set(by_key) == expected_keys, "missing combination")

    modes = { (row["group_id"], row["window"]): row
              for row in read_csv("choice_modes.csv", root)
              if row["included"] == "1" }
    require(set(modes) == {("G6", "full"), ("G6", "tail"),
                           ("G2", "full"), ("G2", "tail")}, "29 included groups")

    for (gid, window), reference in sorted(modes.items()):
        window_lo = next(lo for name, lo, _ in WINDOWS if name == window)
        window_hi = next(hi for name, _, hi in WINDOWS if name == window)
        size = len(EXPECTED_GROUPS[gid])
        base_total = int(reference["total_votes"])
        base_mode = int(reference["full_mode_votes"])
        base_errors = base_total - base_mode
        base_instants = int(reference["instants"])
        for k in KS:
            for method in METHODS:
                row = by_key[(gid, window, k, method)]
                require(int(row["group_size"]) == size, f"group size {gid}")
                require(row["charts"] == "|".join(EXPECTED_GROUPS[gid]), f"charts {gid}")
                require(int(row["start_bar"]) == window_lo
                        and int(row["end_bar"]) == window_hi, f"window bounds {gid} {window}")
                values = {field: int(row[field]) for field in COUNT_FIELDS}
                total = values["total_votes"]
                require(values["instants"] == base_instants, f"instants {gid} {window}")
                require(total == values["instants"] * size, f"total votes {gid} {window}")
                require(values["mode_votes"] + values["errors"] == total,
                        f"mode+errors {gid} {window} {k} {method}")
                require(0 <= values["mode_votes"] <= total and values["errors"] >= 0,
                        f"vote bounds {gid} {window} {k} {method}")
                require(rate_matches(row["error_rate"], values["errors"], total),
                        f"error rate {gid} {window} {k} {method}")
                buckets = values["buckets"]
                require(1 <= buckets <= total, f"bucket count {gid} {window}")
                require(buckets <= values["mode_votes"], f"mode >= buckets {gid} {window}")
                require(values["single_chart_buckets"] <= buckets
                        and values["single_chart_bucket_votes"] <= total
                        and values["single_chart_bucket_votes"] >= values["single_chart_buckets"],
                        f"single-chart metrics {gid} {window} {k} {method}")
                require(values["multi_chart_buckets"] == buckets - values["single_chart_buckets"],
                        f"multi buckets {gid} {window}")
                require(values["multi_chart_votes"] == total - values["single_chart_bucket_votes"],
                        f"multi votes {gid} {window}")
                require(0 <= values["multi_chart_errors"] <= values["errors"],
                        f"multi errors {gid} {window}")
                require(rate_matches(row["multi_chart_error_rate"],
                                     values["multi_chart_errors"],
                                     values["multi_chart_votes"]),
                        f"multi error rate {gid} {window}")
                require(values["conflict_buckets"] <= buckets
                        and values["conflict_bucket_votes"] <= total,
                        f"conflict bounds {gid} {window}")
                require(values["conflict_bucket_votes"] >= 2 * values["conflict_buckets"],
                        f"conflict votes {gid} {window}")
                if k == 0:
                    require((values["instants"], total, values["mode_votes"],
                             values["errors"])
                            == (base_instants, base_total, base_mode, base_errors),
                            f"29 baseline {gid} {window} {method}")
                    require(rate_matches(row["error_rate"], base_errors, base_total),
                            f"29 baseline rate {gid} {window} {method}")

    for gid in ("G6", "G2"):
        for window, _, _ in WINDOWS:
            base_seq = by_key[(gid, window, 0, "sequence")]
            base_count = by_key[(gid, window, 0, "count")]
            require({key: value for key, value in base_seq.items() if key != "method"}
                    == {key: value for key, value in base_count.items() if key != "method"},
                    f"k=0 sequence/count differ {gid} {window}")
            previous_errors = None
            for k in KS:
                seq = by_key[(gid, window, k, "sequence")]
                count = by_key[(gid, window, k, "count")]
                seq_errors, count_errors = int(seq["errors"]), int(count["errors"])
                if previous_errors is not None:
                    require(seq_errors <= previous_errors,
                            f"sequence errors increase {gid} {window} {k}")
                previous_errors = seq_errors
                require(seq_errors <= count_errors,
                        f"sequence exceeds count errors {gid} {window} {k}")
                require(int(seq["mode_votes"]) >= int(count["mode_votes"]),
                        f"sequence mode below count {gid} {window} {k}")
                require(int(seq["buckets"]) >= int(count["buckets"]),
                        f"sequence bucket does not refine count {gid} {window} {k}")
                require(count_errors <= int(base_count["errors"]),
                        f"count exceeds k0 errors {gid} {window} {k}")
                require(int(seq["errors"]) <= int(base_seq["errors"]),
                        f"sequence exceeds k0 errors {gid} {window} {k}")
            print(f"{gid} {window} sequence errors by k:",
                  "/".join(by_key[(gid, window, k, "sequence")]["errors"] for k in KS),
                  "| count:",
                  "/".join(by_key[(gid, window, k, "count")]["errors"] for k in KS))
    print("Matches 29 choice_modes.csv: k=0 total_votes, mode_votes, errors (G6/G2 full/tail)")
    print("OK - choice history: 32 rows, 2 groups, k=0/1/4/16, sequence refines count and k=0")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path, help="New or empty output directory for summary CSV")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty local directory for point audit CSVs")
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
