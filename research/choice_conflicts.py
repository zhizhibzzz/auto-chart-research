"""Study 29: First Time same-mix note-selection disagreements and single-answer limits.

Descriptive upper bounds at known exact sample instants and known chart answers only.
This is not a training objective, not a generalization result, and not a listener-attention claim.
Reuses reproduce.parse exact Fractions and listening.render / load_archive (absolute frames,
96 seconds from #001, including sample tails truncated at the window end).
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from listening import BAR, RATE, load_archive, render
from reproduce import ARCHIVE_SHA256, parse, read_csv, write_csv

DATA = Path(__file__).resolve().parent / "data"
CHART_ORDER = tuple(f"{k}K{v.upper()}" for k in (5, 7, 14) for v in "nha")
WINDOWS = (("full", 1, 56), ("tail", 49, 56))
FRAME_START = 1 * BAR       # #001 starts at absolute frame 75,600
FRAME_END = 57 * BAR        # end of #056: 96 s = 4,233,600 frames
WINDOW_FRAMES = FRAME_END - FRAME_START

CATEGORIES = ("both_empty", "left_only", "right_only", "same_nonempty",
              "strict_contains", "partial_overlap", "disjoint_nonempty")
MERGED_FIELDS = ("merged_both_empty", "merged_single_side", "merged_same_nonempty",
                 "merged_overlap_not_same", "merged_disjoint_nonempty")
MERGED = {
    "both_empty": "merged_both_empty",
    "left_only": "merged_single_side",
    "right_only": "merged_single_side",
    "same_nonempty": "merged_same_nonempty",
    "strict_contains": "merged_overlap_not_same",
    "partial_overlap": "merged_overlap_not_same",
    "disjoint_nonempty": "merged_disjoint_nonempty",
}
PAIR_FIELDS = ("group_id", "group_size", "left", "right", "window",
               "start_bar", "end_bar", "pair_instants", *CATEGORIES, *MERGED_FIELDS)
PAIR_POINT_FIELDS = ("group_id", "group_size", "left", "right", "window",
                     "start_bar", "end_bar", "measure", "fraction",
                     "left_selection", "right_selection", "category", "merged_category")
MODE_FIELDS = ("group_id", "group_size", "charts", "included", "window",
               "start_bar", "end_bar", "instants", "total_votes", "key_votes",
               "press_best_votes", "full_mode_votes", "nonempty_mode_votes",
               "full_tie_instants", "nonempty_tie_instants", "press_agreement",
               "full_choice_agreement", "nonempty_given_press_agreement")
MODE_POINT_FIELDS = ("group_id", "group_size", "window", "start_bar", "end_bar",
                     "measure", "fraction", "total_votes", "key_votes",
                     "press_best_votes", "full_mode_votes", "nonempty_mode_votes",
                     "tie_count", "nonempty_tie_count")
RAW_SELECTION_FIELDS = ("group_id", "group_size", "window", "start_bar", "end_bar",
                        "measure", "fraction", "chart", "selection")
GROUP_PCM_FIELDS = ("group_id", "group_size", "included", "chart", "events",
                    "frame_start", "frame_end", "float64_pcm_sha256")
SUMMARY_FILES = ("choice_pairs.csv", "choice_modes.csv")
RAW_FILES = ("groups_pcm.csv", "raw_selections.csv", "pair_points.csv", "mode_points.csv")
MODE_METRIC_FIELDS = MODE_FIELDS[7:]


def chart_path(keys, variant):
    return f"first_time/_first_time_{keys}k_{variant}.bms"


def load_charts(archive):
    """Parse all nine charts with exact Fractions; verify pinned archive and flags."""
    archive = Path(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected archive version")
    charts = {}
    with ZipFile(archive) as z:
        for name in CHART_ORDER:
            keys, variant = name.split("K")
            chart = parse(z.read(chart_path(keys, variant.lower())))
            if chart["flags"]:
                raise ValueError((name, chart["flags"]))
            events = [(m, Fraction(i, n), f, int(p)) for m, i, n, f, p in chart["ev"]]
            if any(not (1 <= m <= 56) for m, t, f, p in events):
                raise ValueError(f"Unexpected measure outside #001-056: {name}")
            charts[name] = events
    return charts


def group_charts(charts, order=None):
    """Group charts by full-event multiset including BGM, ignoring playable status."""
    order = list(order or charts.keys())
    buckets = {}
    for name in order:
        signature = tuple(sorted((m, t, f) for m, t, f, p in charts[name]))
        buckets.setdefault(signature, []).append(name)
    groups = [sorted(members, key=order.index) for members in buckets.values()]
    groups.sort(key=lambda members: (-len(members), order.index(members[0])))
    used = Counter()
    result = []
    for members in groups:
        base = f"G{len(members)}"
        used[base] += 1
        gid = base if used[base] == 1 else f"{base}_{used[base]}"
        result.append({"group_id": gid, "size": len(members), "charts": members})
    return result


def pcm_hashes(archive, groups):
    """Render absolute-frame float64 PCM and verify one hash per multi-chart group."""
    frame_charts, sounds = load_archive(Path(archive))
    if WINDOW_FRAMES != 96 * RATE or WINDOW_FRAMES != 56 * BAR:
        raise ValueError("Unexpected study window")
    by_chart = {}
    for group in groups:
        hashes = set()
        for name in group["charts"]:
            events = frame_charts[name]
            if (not events or min(t for t, _, _ in events) < FRAME_START
                    or max(t for t, _, _ in events) >= FRAME_END):
                raise ValueError(f"Event outside absolute frame window: {name}")
            mix = render(events, sounds, FRAME_END)
            window = np.ascontiguousarray(mix[FRAME_START:FRAME_END], dtype="<f8")
            if window.shape != (96 * RATE, 2):
                raise ValueError("Unexpected float64 PCM shape")
            digest = hashlib.sha256(window.tobytes()).hexdigest()
            by_chart[name] = digest
            hashes.add(digest)
        if len(hashes) != 1:
            raise ValueError(f"float64 PCM differs within group {group['group_id']}")
        group["pcm_sha256"] = hashes.pop()
    return by_chart


def event_times(events, start_bar, end_bar):
    return {(m, t) for m, t, f, p in events if start_bar <= m <= end_bar}


def selection_timeline(events, start_bar, end_bar):
    """Playable selection Counter per exact (measure, Fraction) instant."""
    result = defaultdict(Counter)
    for m, t, f, p in events:
        if start_bar <= m <= end_bar and p:
            result[(m, t)][f] += 1
    return result


def prepare_windows(charts):
    prepared = {}
    for name, events in charts.items():
        for window, lo, hi in WINDOWS:
            prepared[(name, window)] = (
                event_times(events, lo, hi),
                selection_timeline(events, lo, hi),
            )
    return prepared


def contains_multiset(left, right):
    return all(left.get(key, 0) >= count for key, count in right.items())


def classify(left, right):
    """Classify two playable-selection Counters at one full-sample instant."""
    if not left and not right:
        return "both_empty"
    if left and not right:
        return "left_only"
    if right and not left:
        return "right_only"
    if left == right:
        return "same_nonempty"
    if contains_multiset(left, right) or contains_multiset(right, left):
        return "strict_contains"
    if left & right:
        return "partial_overlap"
    return "disjoint_nonempty"


def format_selection(counter):
    """Canonical raw selection text: sorted filenames; duplicates carry *count."""
    return " | ".join(f"{name}*{counter[name]}" if counter[name] != 1 else name
                      for name in sorted(counter))


def mode_stats(choices):
    """Equal-weight vote statistics at one instant; choices are Counters."""
    tokens = [tuple(sorted(choice.items())) for choice in choices]
    counts = Counter(tokens)
    total = len(tokens)
    key_votes = sum(1 for token in tokens if token)
    full_mode_votes = max(counts.values()) if counts else 0
    tie_count = sum(1 for votes in counts.values() if votes == full_mode_votes)
    nonempty_counts = {token: votes for token, votes in counts.items() if token}
    if nonempty_counts:
        nonempty_mode_votes = max(nonempty_counts.values())
        nonempty_tie_count = sum(1 for votes in nonempty_counts.values()
                                 if votes == nonempty_mode_votes)
    else:
        nonempty_mode_votes = 0
        nonempty_tie_count = 0
    return {
        "total_votes": total,
        "key_votes": key_votes,
        "press_best_votes": max(key_votes, total - key_votes),
        "full_mode_votes": full_mode_votes,
        "nonempty_mode_votes": nonempty_mode_votes,
        "tie_count": tie_count,
        "nonempty_tie_count": nonempty_tie_count,
    }


def ratio(numerator, denominator):
    return "" if denominator == 0 else round(numerator / denominator, 9)


def build_pair_data(groups, prepared):
    rows, points = [], []
    for group in groups:
        if group["size"] < 2:
            continue
        gid, size, members = group["group_id"], group["size"], group["charts"]
        for left, right in combinations(members, 2):
            for window, lo, hi in WINDOWS:
                times = sorted(prepared[(left, window)][0] | prepared[(right, window)][0])
                left_sel = prepared[(left, window)][1]
                right_sel = prepared[(right, window)][1]
                counts = Counter()
                merged = Counter()
                for m, frac in times:
                    a = left_sel.get((m, frac), Counter())
                    b = right_sel.get((m, frac), Counter())
                    category = classify(a, b)
                    counts[category] += 1
                    merged[MERGED[category]] += 1
                    points.append(dict(zip(PAIR_POINT_FIELDS, (
                        gid, size, left, right, window, lo, hi, m, str(frac),
                        format_selection(a), format_selection(b),
                        category, MERGED[category]))))
                row = dict(zip(PAIR_FIELDS, (
                    gid, size, left, right, window, lo, hi, len(times),
                    *(counts[c] for c in CATEGORIES), *(merged[f] for f in MERGED_FIELDS))))
                rows.append(row)
    return rows, points


def build_mode_data(groups, prepared):
    rows, points = [], []
    sums_keys = ("total_votes", "key_votes", "press_best_votes",
                 "full_mode_votes", "nonempty_mode_votes")
    for group in groups:
        gid, size, members = group["group_id"], group["size"], group["charts"]
        included = size > 1
        for window, lo, hi in WINDOWS:
            if not included:
                row = {field: "" for field in MODE_FIELDS}
                row.update(group_id=gid, group_size=size, charts="|".join(members),
                           included=0, window=window, start_bar=lo, end_bar=hi)
                rows.append(row)
                continue
            times = sorted(set().union(*(prepared[(name, window)][0] for name in members)))
            sums = {key: 0 for key in sums_keys}
            full_ties = nonempty_ties = 0
            for m, frac in times:
                choices = [prepared[(name, window)][1].get((m, frac), Counter())
                           for name in members]
                stats = mode_stats(choices)
                for key in sums_keys:
                    sums[key] += stats[key]
                if stats["tie_count"] > 1:
                    full_ties += 1
                if stats["nonempty_tie_count"] > 1:
                    nonempty_ties += 1
                points.append(dict(zip(MODE_POINT_FIELDS, (
                    gid, size, window, lo, hi, m, str(frac),
                    stats["total_votes"], stats["key_votes"],
                    stats["press_best_votes"], stats["full_mode_votes"],
                    stats["nonempty_mode_votes"], stats["tie_count"],
                    stats["nonempty_tie_count"]))))
            values = dict(
                group_id=gid, group_size=size, charts="|".join(members), included=1,
                window=window, start_bar=lo, end_bar=hi, instants=len(times),
                **sums, full_tie_instants=full_ties, nonempty_tie_instants=nonempty_ties,
                press_agreement=ratio(sums["press_best_votes"], sums["total_votes"]),
                full_choice_agreement=ratio(sums["full_mode_votes"], sums["total_votes"]),
                nonempty_given_press_agreement=ratio(
                    sums["nonempty_mode_votes"], sums["key_votes"]))
            rows.append({field: values[field] for field in MODE_FIELDS})
    return rows, points


def build_raw_selections(groups, prepared):
    rows = []
    for group in groups:
        if group["size"] < 2:
            continue
        gid, size, members = group["group_id"], group["size"], group["charts"]
        for window, lo, hi in WINDOWS:
            times = sorted(set().union(*(prepared[(name, window)][0] for name in members)))
            for m, frac in times:
                for chart in members:
                    selection = prepared[(chart, window)][1].get((m, frac), Counter())
                    rows.append(dict(zip(RAW_SELECTION_FIELDS, (
                        gid, size, window, lo, hi, m, str(frac), chart,
                        format_selection(selection)))))
    return rows


def build_group_rows(groups, charts, hashes):
    rows = []
    for group in groups:
        for chart in group["charts"]:
            rows.append(dict(zip(GROUP_PCM_FIELDS, (
                group["group_id"], group["size"], int(group["size"] > 1), chart,
                len(charts[chart]), FRAME_START, FRAME_END, hashes[chart]))))
    return rows


def compute(archive):
    charts = load_charts(archive)
    groups = group_charts(charts, CHART_ORDER)
    expected = {
        "G6": ["5KN", "5KH", "7KN", "7KH", "14KN", "14KH"],
        "G2": ["5KA", "7KA"],
        "G1": ["14KA"],
    }
    if sorted(group["size"] for group in groups) != [1, 2, 6]:
        raise ValueError("Unexpected group sizes")
    if {group["group_id"]: group["charts"] for group in groups} != expected:
        raise ValueError("Unexpected chart grouping")
    hashes = pcm_hashes(archive, groups)
    prepared = prepare_windows(charts)
    pair_rows, pair_points = build_pair_data(groups, prepared)
    mode_rows, mode_points = build_mode_data(groups, prepared)
    raw_selections = build_raw_selections(groups, prepared)
    group_rows = build_group_rows(groups, charts, hashes)
    return dict(groups=groups, hashes=hashes, pair_rows=pair_rows,
                pair_points=pair_points, mode_rows=mode_rows, mode_points=mode_points,
                raw_selections=raw_selections, group_rows=group_rows)


def ensure_fresh(path, label):
    path = Path(path)
    if path.resolve() == DATA.resolve():
        raise ValueError(f"Refusing to target the snapshot directory with {label}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{label} path is not a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(f"{label} directory is not empty; refusing to overwrite: {path}")
    return path


def write_outputs(out, raw_out, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "choice_pairs.csv", result["pair_rows"])
    write_csv(out / "choice_modes.csv", result["mode_rows"])
    if raw_out is not None:
        raw_out = Path(raw_out)
        raw_out.mkdir(parents=True, exist_ok=True)
        write_csv(raw_out / "groups_pcm.csv", result["group_rows"])
        write_csv(raw_out / "raw_selections.csv", result["raw_selections"])
        write_csv(raw_out / "pair_points.csv", result["pair_points"])
        write_csv(raw_out / "mode_points.csv", result["mode_points"])


def compare_snapshot(out):
    for name in SUMMARY_FILES:
        snapshot = DATA / name
        recomputed = Path(out) / name
        if not snapshot.is_file():
            print("Snapshot missing:", name)
            continue
        if recomputed.read_bytes() != snapshot.read_bytes():
            raise ValueError(f"Recomputation differs byte-for-byte: {name}")
        print("Matches snapshot bytes:", name)


def print_report(result):
    groups = result["groups"]
    print("Groups:", len(groups), "sizes",
          "/".join(str(size) for size in sorted(g["size"] for g in groups)))
    for group in groups:
        state = "included" if group["size"] > 1 else "excluded_singleton"
        print(f"  {group['group_id']} ({group['size']}, {state}): "
              f"{','.join(group['charts'])} | float64 PCM sha256 {group['pcm_sha256']}")
    for window, lo, hi in WINDOWS:
        rows = [row for row in result["pair_rows"] if row["window"] == window]
        merged = [sum(row[field] for row in rows) for field in MERGED_FIELDS]
        print(f"Pairs {window} #{lo:03d}-{hi:03d}: pairs={len(rows)} "
              f"pair_instants={sum(row['pair_instants'] for row in rows)} "
              f"merged={'/'.join(map(str, merged))}")
    for row in result["mode_rows"]:
        if row["included"] == 1:
            print(f"Modes {row['group_id']} {row['window']}: instants={row['instants']} "
                  f"total={row['total_votes']} key={row['key_votes']} "
                  f"press_best={row['press_best_votes']} full_mode={row['full_mode_votes']} "
                  f"nonempty_mode={row['nonempty_mode_votes']} "
                  f"rates={row['press_agreement']}/{row['full_choice_agreement']}/"
                  f"{row['nonempty_given_press_agreement']}")


def rate_matches(cell, numerator, denominator):
    if denominator == 0:
        return cell == ""
    return cell != "" and float(cell) == round(numerator / denominator, 9)


def check(root=DATA):
    root = Path(root)

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    pair_rows = read_csv("choice_pairs.csv", root)
    mode_rows = read_csv("choice_modes.csv", root)
    require(len(pair_rows) == 32, "choice_pairs rows: 16 pairs x 2 windows")
    require(tuple(pair_rows[0].keys()) == PAIR_FIELDS, "choice_pairs columns")
    full = [row for row in pair_rows if row["window"] == "full"]
    tail = [row for row in pair_rows if row["window"] == "tail"]
    require(len(full) == 16 and len(tail) == 16, "16 pairs per window")
    require(len({(row["left"], row["right"]) for row in full}) == 16, "unique full pairs")
    require({(row["left"], row["right"]) for row in full}
            == {(row["left"], row["right"]) for row in tail}, "same pairs in tail")
    require(Counter((row["group_id"], row["group_size"]) for row in full)
            == Counter({("G6", "6"): 15, ("G2", "2"): 1}), "pair group sizes")
    for row in pair_rows:
        total = int(row["pair_instants"])
        counts = {category: int(row[category]) for category in CATEGORIES}
        merged = {field: int(row[field]) for field in MERGED_FIELDS}
        require(all(int(row[field]) >= 0 for field in (*CATEGORIES, *MERGED_FIELDS)),
                "negative count")
        require(sum(counts.values()) == total, "category sum")
        require(sum(merged.values()) == total, "merged sum")
        require(merged["merged_both_empty"] == counts["both_empty"], "merge empty")
        require(merged["merged_single_side"] == counts["left_only"] + counts["right_only"],
                "merge single side")
        require(merged["merged_same_nonempty"] == counts["same_nonempty"], "merge same")
        require(merged["merged_overlap_not_same"]
                == counts["strict_contains"] + counts["partial_overlap"], "merge overlap")
        require(merged["merged_disjoint_nonempty"] == counts["disjoint_nonempty"],
                "merge disjoint")
    require(sum(int(row["pair_instants"]) for row in full) == 10652, "full pair instants")
    require([sum(int(row[field]) for row in full) for field in MERGED_FIELDS]
            == [2823, 2250, 4195, 1203, 181], "full merged five classes")
    require(sum(int(row["pair_instants"]) for row in tail) == 816, "tail pair instants")

    pairs02 = {row["keys"]: row for row in read_csv("first_time_pairs.csv")}
    swaps02 = read_csv("first_time_swaps.csv")
    for keys in ("5", "7", "14"):
        row = next(row for row in full if row["left"] == f"{keys}KN"
                   and row["right"] == f"{keys}KH")
        counts = {category: int(row[category]) for category in CATEGORIES}
        both = sum(counts[category] for category in
                   ("same_nonempty", "strict_contains", "partial_overlap", "disjoint_nonempty"))
        derived = dict(
            normal_times=counts["left_only"] + both,
            hyper_times=counts["right_only"] + both,
            common_times=both,
            disjoint_samples=counts["disjoint_nonempty"],
            identical_samples=counts["same_nonempty"],
            partial_overlap=counts["strict_contains"] + counts["partial_overlap"])
        reference = pairs02[keys]
        require(all(derived[field] == int(reference[field]) for field in derived),
                f"02 N/H comparison keys={keys}")
        require(derived["disjoint_samples"]
                == sum(1 for swap in swaps02 if swap["keys"] == keys),
                f"02 swap count keys={keys}")
    tail_a = next(row for row in tail if row["left"] == "5KA" and row["right"] == "7KA")
    require(tail_a["group_id"] == "G2" and tail_a["group_size"] == "2", "A pair group")
    require(int(tail_a["pair_instants"]) == 96, "A tail instants")
    require([int(tail_a[category]) for category in CATEGORIES] == [0, 94, 0, 0, 2, 0, 0],
            "5KA/7KA tail 94 single-side + 2 strict containment")
    require(int(tail_a["merged_single_side"]) == 94
            and int(tail_a["merged_overlap_not_same"]) == 2, "A tail merged")

    require(len(mode_rows) == 6, "choice_modes rows: 3 groups x 2 windows")
    require(tuple(mode_rows[0].keys()) == MODE_FIELDS, "choice_modes columns")
    require({row["group_id"]: int(row["group_size"]) for row in mode_rows}
            == {"G6": 6, "G2": 2, "G1": 1}, "three groups 1/6/2")
    require({row["charts"] for row in mode_rows if row["group_id"] == "G6"} ==
            {"5KN|5KH|7KN|7KH|14KN|14KH"}, "G6 charts")
    require({row["charts"] for row in mode_rows if row["group_id"] == "G2"} == {"5KA|7KA"},
            "G2 charts")
    excluded = [row for row in mode_rows if row["included"] == "0"]
    require(len(excluded) == 2 and all(row["group_id"] == "G1" for row in excluded),
            "singleton exclusion rows")
    require(all(all(row[field] == "" for field in MODE_METRIC_FIELDS) for row in excluded),
            "excluded singleton metrics must be blank")
    included = [row for row in mode_rows if row["included"] == "1"]
    require(len(included) == 4 and {row["group_id"] for row in included} == {"G6", "G2"},
            "included mode rows")
    expected_modes = {
        ("G6", "full"): dict(instants=657, total_votes=3942, key_votes=2397,
                             press_best_votes=3441, full_mode_votes=3103,
                             nonempty_mode_votes=2055, full_tie_instants=48,
                             nonempty_tie_instants=26),
        ("G2", "full"): dict(instants=797, total_votes=1594, key_votes=1423,
                             press_best_votes=1483, full_mode_votes=1299,
                             nonempty_mode_votes=1239, full_tie_instants=295,
                             nonempty_tie_instants=184),
        ("G6", "tail"): dict(instants=48, total_votes=288, key_votes=256,
                             press_best_votes=256, full_mode_votes=256,
                             nonempty_mode_votes=256, full_tie_instants=0,
                             nonempty_tie_instants=0),
        ("G2", "tail"): dict(instants=96, total_votes=192, key_votes=98,
                             press_best_votes=98, full_mode_votes=96,
                             nonempty_mode_votes=96, full_tie_instants=96,
                             nonempty_tie_instants=2),
    }
    for row in included:
        key = (row["group_id"], row["window"])
        require(key in expected_modes, f"unexpected mode row {key}")
        expected = expected_modes[key]
        require(all(int(row[field]) == value for field, value in expected.items()),
                f"mode baseline {key}")
        total_votes, key_votes = int(row["total_votes"]), int(row["key_votes"])
        require(int(row["instants"]) * int(row["group_size"]) == total_votes,
                f"total votes = instants * group size {key}")
        require(rate_matches(row["press_agreement"], int(row["press_best_votes"]), total_votes),
                f"press agreement {key}")
        require(rate_matches(row["full_choice_agreement"], int(row["full_mode_votes"]), total_votes),
                f"full agreement {key}")
        require(rate_matches(row["nonempty_given_press_agreement"],
                             int(row["nonempty_mode_votes"]), key_votes),
                f"nonempty agreement {key}")
        print(f"Modes {key[0]} {key[1]}: press={row['press_agreement']} "
              f"full={row['full_choice_agreement']} "
              f"nonempty|press={row['nonempty_given_press_agreement']}")
    print("Groups: 3 (sizes 1/6/2; G1 singleton excluded)")
    print("Matches 02 N/H pairs and swaps counts for keys 5, 7, 14")
    print("Matches 5KA/7KA tail: 94 single-side, 2 strict containment")
    print("OK - choice conflicts: 3 groups (1/6/2), 16 pairs, 10652 full pair-instants")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path, help="New or empty output directory for summary CSVs")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty local directory for point-by-point evidence")
    args = cli.parse_args(argv)
    if args.first_time or args.out or args.raw_out:
        if not args.first_time or not args.out:
            cli.error("--first-time and --out are required together")
        try:
            ensure_fresh(args.out, "--out")
            if args.raw_out:
                ensure_fresh(args.raw_out, "--raw-out")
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
