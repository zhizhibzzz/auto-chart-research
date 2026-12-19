"""Study 34: fixed seven-family detector coverage of selected/background family pairs.

Renders the three Study 29 groups (G6/G2/G1) once for 96 s, verifies the pinned
Study 29 float64 PCM hashes, and runs the fixed voice_audio.predict detector on
the original stereo window and on a left/right mean duplicated to two channels.
No training, no threshold tuning, no score comparison across families.

At every unique group full-event instant, recognised simultaneous onsets
(voice_study.family in voice_audio.NAMES, duplicate samples of a family merged)
form unordered pairs of distinct families.  Each chart casts a direction vote
only when one family has a playable sample and the other is pure background.
Direction votes are classified as consistent / conflict / no_vote per unique
(group, instant, unordered family pair).

Per family and input, all real onsets on the full 96 s timeline (playable and
background, same-family same-time duplicates merged) are matched one-to-one to
all predicted detections of that family within +/-25 ms: maximise match count
first, then minimise total absolute deviation, with a deterministic tie-break
(lexicographically earliest reference assignment).  Pair coverage (both / only
one / neither detected) is read from that global per-family matching; matching
is never filtered by vote direction.  For consistent pairs, only-one is split
into only-selected and only-background.
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

import choice_conflicts as cc
import listening
import voice_audio
import voice_study
from reproduce import ARCHIVE_SHA256, read_csv, write_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROJECT = ROOT.parent
DEFAULT_MODEL = PROJECT / "local" / "voices.npz"
SNAPSHOT = "mix_choice_coverage.csv"

ARCHIVE_BYTES = 1431706
MODEL_SHA256 = "4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace"
TOLERANCE_MS = 25
MS_UNITS = 441  # exact: 1 ms = 441 units of 1/441 ms; 1 frame = 10/441 ms

NAMES = tuple(voice_audio.NAMES)
EXPECTED_GROUPS = {
    "G6": ["5KN", "5KH", "7KN", "7KH", "14KN", "14KH"],
    "G2": ["5KA", "7KA"],
    "G1": ["14KA"],
}
EXPECTED_PCM_SHA256 = {
    "G6": "3b323b33bd96af03675d9da735c3b3ab6b4efe20e00174d37aef20d3646a9d99",
    "G2": "f4327f81095c32beaabb6d22e58ab85315473ac3a4b0677eb02dbc68674422d1",
    "G1": "3bbbf5d0cd7d6e014866d456e072f51928f649b179cc75a10c156e88b3b6e027",
}
INPUTS = ("stereo", "mono")
VOTE_CLASSES = ("consistent", "conflict", "no_vote")
COVERAGES = ("both", "only_one", "none")
SCOPES = (
    dict(scope_id="G6", scope_kind="group", groups=("G6",)),
    dict(scope_id="G2", scope_kind="group", groups=("G2",)),
    dict(scope_id="G1", scope_kind="group", groups=("G1",)),
    dict(scope_id="G6+G2", scope_kind="summary", groups=("G6", "G2")),
    dict(scope_id="ALL", scope_kind="summary", groups=("G6", "G2", "G1")),
)

SUMMARY_FIELDS = (
    "scope_id", "scope_kind", "groups_included", "chart_count", "charts",
    "input", "vote_class", "pairs", "both_detected", "only_one",
    "only_one_selected", "only_one_background", "none_detected",
    "both_rate", "only_one_rate", "only_one_selected_rate",
    "only_one_background_rate", "none_detected_rate",
)
PAIR_FIELDS = (
    "group_id", "group_size", "measure", "fraction", "frame_offset", "time_ms",
    "family_a", "family_b", "vote_class", "votes_a", "votes_b",
    "selected_family", "chart_directions",
    "stereo_detect_a", "stereo_detect_b", "stereo_coverage",
    "stereo_only_family", "stereo_only_role", "stereo_state",
    "mono_detect_a", "mono_detect_b", "mono_coverage",
    "mono_only_family", "mono_only_role", "mono_state",
    "paired_change", "paired_change_basic",
)
PAIR_VOTE_FIELDS = (
    "group_id", "group_size", "measure", "fraction", "family_a", "family_b",
    "chart", "direction",
)
PCM_FIELDS = (
    "group_id", "group_size", "representative_chart", "charts",
    "frame_start", "frame_end", "frames", "duration_seconds", "pcm_dtype",
    "pcm_sha256", "study29_sha256", "matches_study29",
)
MATCH_FIELDS = (
    "group_id", "input", "family", "reference_onsets",
    "reference_playable_onsets", "reference_background_onsets",
    "predictions", "matched", "unmatched_reference", "unmatched_prediction",
    "total_abs_deviation_units", "total_abs_deviation_ms",
)
ONSET_FIELDS = (
    "group_id", "input", "family", "frame_offset", "time_ms", "playable",
    "matched", "pred_time_ms", "abs_deviation_units", "abs_deviation_ms",
)
PREDICTION_FIELDS = (
    "group_id", "input", "time_ms", "family", "score", "matched",
    "reference_frame_offset", "abs_deviation_units", "abs_deviation_ms",
)
TRANSITION_FIELDS = (
    "scope_id", "vote_class", "stereo_coverage", "mono_coverage", "pairs",
    "share_of_scope_vote_class",
)
TRANSITION_CONSISTENT_FIELDS = (
    "scope_id", "stereo_state", "mono_state", "pairs", "share_of_scope",
)
UNKNOWN_SUMMARY_FIELDS = (
    "group_id", "group_size", "charts", "instants", "total_events",
    "recognized_events", "unknown_events", "unknown_event_rate",
    "instants_with_unknown", "instants_with_unknown_rate",
    "instants_with_recognized_pair", "kept_recognized_pairs",
    "excluded_pair_candidates", "all_family_pair_candidates",
    "unknown_families",
)
UNKNOWN_FAMILY_FIELDS = (
    "group_id", "family", "events", "instants", "event_rate_within_group",
)
EXAMPLE_FIELDS = (
    "example_kind", "note", "group_id", "group_size", "measure", "fraction",
    "frame_offset", "time_ms", "family_a", "family_b", "vote_class",
    "votes_a", "votes_b", "selected_family", "chart_directions",
    "stereo_detect_a", "stereo_detect_b", "stereo_coverage",
    "stereo_only_family", "stereo_only_role", "stereo_state",
    "mono_detect_a", "mono_detect_b", "mono_coverage", "mono_only_family",
    "mono_only_role", "mono_state", "paired_change",
)
EXAMPLE_PREDICTION_FIELDS = (
    "input", "time_ms", "family", "score", "deviation_from_target_ms",
    "abs_deviation_from_target_ms", "target_pair_family",
    "matched_reference_frame_offset",
)
RAW_FILES = (
    "pcm_hashes.csv",
    "family_matching.csv",
    "matched_onsets.csv",
    "predictions.csv",
    "pairs.csv",
    "pair_votes.csv",
    "paired_transitions.csv",
    "paired_transitions_consistent_side.csv",
    "unknown_summary.csv",
    "unknown_families.csv",
    "examples.csv",
    "example_013_predictions.csv",
)
PAIR_FIELDS_FOR_EXAMPLE = tuple(f for f in EXAMPLE_FIELDS
                                if f not in ("example_kind", "note"))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def mono_downmix(pcm):
    """Left/right mean duplicated into two identical channels, float64."""
    pcm = np.asarray(pcm)
    if pcm.ndim != 2 or pcm.shape[1] != 2 or not len(pcm):
        raise ValueError("Expected nonempty stereo PCM")
    return np.repeat(pcm.mean(axis=1, keepdims=True), 2, axis=1)


def event_frame_offset(measure, fraction):
    """Frame offset from #001 start using listening.events' exact rounding."""
    frame = round((measure + fraction) * cc.BAR)
    return int(frame) - cc.FRAME_START


def offset_ms(frame_offset):
    return frame_offset * 1000 / listening.RATE


def load_model(path=DEFAULT_MODEL):
    path = Path(path)
    digest = sha256_bytes(path.read_bytes())
    if digest != MODEL_SHA256:
        raise ValueError(f"Unexpected model SHA-256: {digest}")
    with np.load(path, allow_pickle=False) as archive:
        model = {key: np.array(archive[key]) for key in archive.files}
    if tuple(str(name) for name in model.get("names", ())) != NAMES:
        raise ValueError("Unexpected model classes")
    return model


def verify_archive(archive):
    archive = Path(archive)
    raw = archive.read_bytes()
    if len(raw) != ARCHIVE_BYTES:
        raise ValueError(f"Unexpected archive size: {len(raw)}")
    if sha256_bytes(raw) != ARCHIVE_SHA256:
        raise ValueError("Unexpected archive version")
    return archive


def family_states(events):
    """Merge all samples at one instant into family playable/background flags."""
    states = {}
    for filename, playable in events:
        family = voice_study.family(filename)
        if family not in NAMES:
            continue
        state = states.setdefault(family, {"playable": False, "background": False})
        if playable:
            state["playable"] = True
        else:
            state["background"] = True
    return states


def direction_vote(states, family_a, family_b):
    """Vote only if one family has playable sample and other is pure background."""
    if family_a not in states or family_b not in states:
        raise ValueError("Pair family absent at instant")
    play_a = states[family_a]["playable"]
    play_b = states[family_b]["playable"]
    if play_a and not play_b:
        return family_a
    if play_b and not play_a:
        return family_b
    return None


def summarize_votes(directions, family_a, family_b):
    """Classify chart direction votes for one unordered family pair."""
    if any(d not in (None, family_a, family_b) for d in directions):
        raise ValueError("Direction not one of the pair families")
    votes_a = sum(1 for d in directions if d == family_a)
    votes_b = sum(1 for d in directions if d == family_b)
    if votes_a and votes_b:
        vote_class = "conflict"
    elif votes_a or votes_b:
        vote_class = "consistent"
    else:
        vote_class = "no_vote"
    selected = family_a if votes_a and not votes_b else (
        family_b if votes_b and not votes_a else "")
    return vote_class, votes_a, votes_b, selected


def collect_group_pairs(charts, group):
    """Collect unique group-instant unordered family pairs and per-chart votes."""
    members = group["charts"]
    representative = members[0]
    signature = tuple(sorted((m, t, f) for m, t, f, p in charts[representative]))
    for name in members[1:]:
        other = tuple(sorted((m, t, f) for m, t, f, p in charts[name]))
        if other != signature:
            raise ValueError(f"Group {group['group_id']} events differ: {name}")
    events = charts[representative]
    instants = sorted({(m, t) for m, t, f, p in events})
    by_chart = {name: defaultdict(list) for name in members}
    for name in members:
        for m, t, f, p in charts[name]:
            by_chart[name][(m, t)].append((f, int(p)))
    records = []
    unknown = defaultdict(lambda: {"events": 0, "instants": set()})
    total_events = recognized_events = unknown_events = 0
    instants_with_unknown = instants_with_recognized_pair = 0
    kept_pair_candidates = 0
    all_pair_candidates = 0
    for instant in instants:
        entries = by_chart[representative].get(instant, [])
        total_events += len(entries)
        all_families = set()
        recognized = set()
        for filename, _ in entries:
            family = voice_study.family(filename)
            all_families.add(family)
            if family in NAMES:
                recognized.add(family)
                recognized_events += 1
            else:
                unknown_events += 1
                unknown[family]["events"] += 1
                unknown[family]["instants"].add(instant)
        if any(f not in NAMES for f in all_families):
            instants_with_unknown += 1
        if len(recognized) >= 2:
            instants_with_recognized_pair += 1
        kept_pair_candidates += len(list(combinations(recognized, 2)))
        all_pair_candidates += len(list(combinations(all_families, 2)))
        ordered = sorted(recognized, key=NAMES.index)
        for family_a, family_b in combinations(ordered, 2):
            directions = []
            chart_states = {}
            for name in members:
                states = family_states(by_chart[name].get(instant, []))
                if family_a not in states or family_b not in states:
                    raise ValueError("Family pair missing from chart instant")
                direction = direction_vote(states, family_a, family_b)
                directions.append(direction)
                chart_states[name] = direction if direction is not None else "none"
            vote_class, votes_a, votes_b, selected = summarize_votes(
                directions, family_a, family_b)
            offset = event_frame_offset(*instant)
            if not 0 <= offset < cc.WINDOW_FRAMES:
                raise ValueError(f"Instant outside window: {instant}")
            records.append(dict(
                group_id=group["group_id"], group_size=group["size"],
                measure=instant[0], fraction=str(instant[1]),
                frame_offset=offset, time_ms=round(offset_ms(offset), 6),
                family_a=family_a, family_b=family_b,
                vote_class=vote_class, votes_a=votes_a, votes_b=votes_b,
                selected_family=selected,
                chart_directions=";".join(
                    f"{name}:{chart_states[name]}" for name in members),
                directions=chart_states,
            ))
    if kept_pair_candidates != len(records):
        raise ValueError("Kept pair candidates differ from collected pairs")
    unknown_stats = dict(
        group_id=group["group_id"], group_size=group["size"],
        charts="|".join(members), instants=len(instants),
        total_events=total_events, recognized_events=recognized_events,
        unknown_events=unknown_events,
        unknown_event_rate=ratio(unknown_events, total_events),
        instants_with_unknown=instants_with_unknown,
        instants_with_unknown_rate=ratio(instants_with_unknown, len(instants)),
        instants_with_recognized_pair=instants_with_recognized_pair,
        kept_recognized_pairs=kept_pair_candidates,
        excluded_pair_candidates=all_pair_candidates - kept_pair_candidates,
        all_family_pair_candidates=all_pair_candidates,
        unknown_families="|".join(
            f"{name}:{unknown[name]['events']}" for name in sorted(unknown)),
    )
    unknown_rows = [
        dict(group_id=group["group_id"], family=name,
             events=unknown[name]["events"],
             instants=len(unknown[name]["instants"]),
             event_rate_within_group=ratio(unknown[name]["events"], total_events))
        for name in sorted(unknown)
    ]
    return records, unknown_stats, unknown_rows, instants


def match_onsets(reference_frames, prediction_ms, tolerance_ms=TOLERANCE_MS):
    """One-to-one max-cardinality then min-total-abs-deviation interval matching.

    reference_frames: unique sorted/unsorted integer frame offsets from window start.
    prediction_ms: integer prediction times in ms.
    Returns (pairs, count, total_deviation_units): pairs are (ref_index, pred_index)
    into the sorted unique reference list and sorted prediction list.  Cost and
    tolerance are exact integers in units of 1/441 ms (frame*10 vs pred_ms*441).
    Tie-break: among equal count and cost, match the earliest possible reference
    onset first, and for it the earliest possible prediction time (unmatched is
    ordered after all matched prediction indices).  This yields a deterministic
    lexicographically smallest assignment vector and is noncrossing.
    """
    if not isinstance(tolerance_ms, int) or tolerance_ms < 0:
        raise ValueError("tolerance_ms must be a nonnegative integer")
    refs = sorted(int(x) for x in reference_frames)
    if len(set(refs)) != len(refs):
        raise ValueError("Duplicate reference onset")
    preds = sorted(int(x) for x in prediction_ms)
    n, m = len(refs), len(preds)
    ref_units = [frame * 10 for frame in refs]
    pred_units = [ms * MS_UNITS for ms in preds]
    tolerance_units = tolerance_ms * MS_UNITS
    counts = [[0] * (m + 1) for _ in range(n + 1)]
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ref_unit = ref_units[i]
        count_i, cost_i = counts[i], costs[i]
        count_next, cost_next = counts[i + 1], costs[i + 1]
        for j in range(m - 1, -1, -1):
            best_count = count_next[j]
            best_cost = cost_next[j]
            skip_count = count_i[j + 1]
            skip_cost = cost_i[j + 1]
            if skip_count > best_count or (
                    skip_count == best_count and skip_cost < best_cost):
                best_count, best_cost = skip_count, skip_cost
            diff = pred_units[j] - ref_unit
            if diff < 0:
                diff = -diff
            if diff <= tolerance_units:
                take_count = count_next[j + 1] + 1
                take_cost = cost_next[j + 1] + diff
                if take_count > best_count or (
                        take_count == best_count and take_cost < best_cost):
                    best_count, best_cost = take_count, take_cost
            count_i[j] = best_count
            cost_i[j] = best_cost
    target_count, target_cost = counts[0][0], costs[0][0]
    pairs = []
    i = j = 0
    while i < n:
        current_count, current_cost = counts[i][j], costs[i][j]
        matched = False
        for p in range(j, m):
            diff = pred_units[p] - ref_units[i]
            if diff > tolerance_units:
                break
            abs_diff = -diff if diff < 0 else diff
            if abs_diff > tolerance_units:
                continue
            if (1 + counts[i + 1][p + 1] == current_count
                    and abs_diff + costs[i + 1][p + 1] == current_cost):
                pairs.append((i, p))
                j = p + 1
                i += 1
                matched = True
                break
        if not matched:
            if (counts[i + 1][j] != current_count
                    or costs[i + 1][j] != current_cost):
                raise AssertionError("Matching reconstruction failed")
            i += 1
    if len(pairs) != target_count:
        raise AssertionError("Matched count mismatch")
    if sum(abs(pred_units[j] - ref_units[i]) for i, j in pairs) != target_cost:
        raise AssertionError("Matched cost mismatch")
    return pairs, target_count, target_cost


def reference_onsets(events):
    """Per-family unique real onsets (frame offset -> playable flag), all events."""
    result = defaultdict(dict)
    for measure, fraction, filename, playable in events:
        family = voice_study.family(filename)
        if family not in NAMES:
            continue
        offset = event_frame_offset(measure, fraction)
        if not 0 <= offset < cc.WINDOW_FRAMES:
            raise ValueError("Reference onset outside window")
        flags = result[family].setdefault(offset, {"playable": False,
                                                   "background": False})
        flags["playable" if playable else "background"] = True
    return {
        family: [(offset, int(flags["playable"]))
                 for offset, flags in sorted(by_offset.items())]
        for family, by_offset in result.items()
    }


def match_predictions(predictions, references, group_id):
    """Run global per-family matching for both inputs; return raw/detail rows."""
    outputs = {}
    for input_name in INPUTS:
        by_family = defaultdict(list)
        for time_ms, family, _score in predictions[input_name]:
            if family not in NAMES:
                raise ValueError(f"Unknown predicted family: {family}")
            by_family[family].append(int(time_ms))
        matched_by_family = {}
        family_rows = []
        onset_rows = []
        prediction_lookup = {}
        for family in NAMES:
            infos = references.get(family, [])
            ref_frames = [offset for offset, _ in infos]
            pred_times = sorted(by_family.get(family, []))
            if len(set(pred_times)) != len(pred_times):
                raise ValueError("Duplicate same-family prediction time")
            pairs, count, cost = match_onsets(ref_frames, pred_times,
                                              TOLERANCE_MS)
            matched = {}
            lookup = {}
            for ref_index, pred_index in pairs:
                offset = ref_frames[ref_index]
                time_ms = pred_times[pred_index]
                units = abs(time_ms * MS_UNITS - offset * 10)
                matched[offset] = (time_ms, units)
                lookup[time_ms] = (offset, units)
            matched_by_family[family] = matched
            prediction_lookup[family] = lookup
            if count != len(matched) or cost != sum(v[1] for v in matched.values()):
                raise AssertionError("Matching totals inconsistent")
            playable_count = sum(1 for _, playable in infos if playable)
            family_rows.append(dict(
                group_id=group_id, input=input_name, family=family,
                reference_onsets=len(infos),
                reference_playable_onsets=playable_count,
                reference_background_onsets=len(infos) - playable_count,
                predictions=len(pred_times), matched=count,
                unmatched_reference=len(infos) - count,
                unmatched_prediction=len(pred_times) - count,
                total_abs_deviation_units=cost,
                total_abs_deviation_ms=f"{cost / MS_UNITS:.9f}",
            ))
            for offset, playable in infos:
                hit = matched.get(offset)
                onset_rows.append(dict(
                    group_id=group_id, input=input_name, family=family,
                    frame_offset=offset,
                    time_ms=round(offset_ms(offset), 6), playable=playable,
                    matched=int(hit is not None),
                    pred_time_ms="" if hit is None else hit[0],
                    abs_deviation_units="" if hit is None else hit[1],
                    abs_deviation_ms="" if hit is None else round(hit[1] / MS_UNITS, 6),
                ))
        outputs[input_name] = dict(
            matched_by_family=matched_by_family,
            family_rows=family_rows,
            onset_rows=onset_rows,
            prediction_lookup=prediction_lookup,
        )
    return outputs


def build_pair_rows(records, matched, group):
    """Attach stereo/mono detection flags, coverage, roles and paired change."""
    members = group["charts"]
    rows = []
    votes_rows = []
    for record in records:
        row = dict(record)
        for input_name in INPUTS:
            offset = row["frame_offset"]
            matched_map = matched[input_name]["matched_by_family"]
            detected_a = offset in matched_map.get(row["family_a"], {})
            detected_b = offset in matched_map.get(row["family_b"], {})
            if detected_a and detected_b:
                coverage = "both"
            elif detected_a or detected_b:
                coverage = "only_one"
            else:
                coverage = "none"
            only_family = ""
            only_role = ""
            if coverage == "only_one":
                only_family = row["family_a"] if detected_a else row["family_b"]
                if row["vote_class"] == "consistent":
                    only_role = ("selected" if only_family == row["selected_family"]
                                 else "background")
            if row["vote_class"] == "consistent" and coverage == "only_one":
                state = f"only_{only_role}"
            else:
                state = coverage
            row[f"{input_name}_detect_a"] = int(detected_a)
            row[f"{input_name}_detect_b"] = int(detected_b)
            row[f"{input_name}_coverage"] = coverage
            row[f"{input_name}_only_family"] = only_family
            row[f"{input_name}_only_role"] = only_role
            row[f"{input_name}_state"] = state
        row["paired_change"] = f"{row['stereo_state']}->{row['mono_state']}"
        row["paired_change_basic"] = (
            f"{row['stereo_coverage']}->{row['mono_coverage']}")
        rows.append({field: row.get(field, "") for field in PAIR_FIELDS})
        for chart in members:
            votes_rows.append(dict(
                group_id=row["group_id"], group_size=row["group_size"],
                measure=row["measure"], fraction=row["fraction"],
                family_a=row["family_a"], family_b=row["family_b"],
                chart=chart, direction=row["directions"][chart],
            ))
    return rows, votes_rows


def build_summary(pair_rows):
    rows = []
    for scope in SCOPES:
        groups = scope["groups"]
        scope_rows = [row for row in pair_rows if row["group_id"] in groups]
        charts = []
        for group_id in groups:
            charts.extend(EXPECTED_GROUPS[group_id])
        for input_name in INPUTS:
            for vote_class in ("all",) + VOTE_CLASSES:
                subset = scope_rows if vote_class == "all" else [
                    row for row in scope_rows if row["vote_class"] == vote_class]
                pairs = len(subset)
                counts = Counter(row[f"{input_name}_coverage"] for row in subset)
                both = counts["both"]
                only_one = counts["only_one"]
                none = counts["none"]
                if vote_class == "consistent":
                    roles = Counter(
                        row[f"{input_name}_only_role"] for row in subset
                        if row[f"{input_name}_coverage"] == "only_one")
                    selected = roles["selected"]
                    background = roles["background"]
                    if selected + background != only_one:
                        raise AssertionError("Consistent only-one role closure")
                    selected_cell, background_cell = selected, background
                    selected_rate = ratio(selected, pairs)
                    background_rate = ratio(background, pairs)
                else:
                    selected_cell = background_cell = ""
                    selected_rate = background_rate = ""
                rows.append(dict(
                    scope_id=scope["scope_id"], scope_kind=scope["scope_kind"],
                    groups_included="+".join(groups), chart_count=len(charts),
                    charts="|".join(charts), input=input_name,
                    vote_class=vote_class, pairs=pairs, both_detected=both,
                    only_one=only_one, only_one_selected=selected_cell,
                    only_one_background=background_cell, none_detected=none,
                    both_rate=ratio(both, pairs),
                    only_one_rate=ratio(only_one, pairs),
                    only_one_selected_rate=selected_rate,
                    only_one_background_rate=background_rate,
                    none_detected_rate=ratio(none, pairs),
                ))
    return rows


def build_transitions(pair_rows):
    rows = []
    consistent_rows = []
    for scope in SCOPES:
        groups = scope["groups"]
        scope_rows = [row for row in pair_rows if row["group_id"] in groups]
        for vote_class in ("all",) + VOTE_CLASSES:
            subset = scope_rows if vote_class == "all" else [
                row for row in scope_rows if row["vote_class"] == vote_class]
            total = len(subset)
            counts = Counter(
                (row["stereo_coverage"], row["mono_coverage"]) for row in subset)
            for stereo_cov in COVERAGES:
                for mono_cov in COVERAGES:
                    count = counts[(stereo_cov, mono_cov)]
                    rows.append(dict(
                        scope_id=scope["scope_id"], vote_class=vote_class,
                        stereo_coverage=stereo_cov, mono_coverage=mono_cov,
                        pairs=count, share_of_scope_vote_class=ratio(count, total),
                    ))
        consistent = [row for row in scope_rows
                      if row["vote_class"] == "consistent"]
        states = ("both", "only_selected", "only_background", "none")
        counts = Counter((row["stereo_state"], row["mono_state"])
                         for row in consistent)
        for stereo_state in states:
            for mono_state in states:
                count = counts[(stereo_state, mono_state)]
                consistent_rows.append(dict(
                    scope_id=scope["scope_id"], stereo_state=stereo_state,
                    mono_state=mono_state, pairs=count,
                    share_of_scope=ratio(count, len(consistent)),
                ))
    return rows, consistent_rows


def build_examples(pair_rows, predictions, matched):
    by_key = {(row["group_id"], row["measure"], row["fraction"],
               row["family_a"], row["family_b"]): row for row in pair_rows}
    examples = []

    def add(kind, note, row):
        if row is None:
            raise ValueError(f"Missing example: {kind}")
        examples.append(dict(example_kind=kind, note=note,
                             **{field: row[field] for field in PAIR_FIELDS_FOR_EXAMPLE}))

    target = by_key.get(("G6", 13, "3/8", "lead", "oh"))
    if target is None:
        raise ValueError("Missing G6 #013+3/8 lead/oh example")
    add("specific_example",
        "G6 #013+3/8 lead/oh: charts split 3 lead vs 2 oh (7KH both playable); "
        "stereo detects both, mono detects neither", target)

    rules = (
        ("fail_stereo_only_background",
         "consistent pair with stereo detecting background only (selected missed)",
         lambda r: r["vote_class"] == "consistent"
         and r["stereo_state"] == "only_background"),
        ("fail_stereo_none",
         "consistent pair with stereo detecting neither family",
         lambda r: r["vote_class"] == "consistent"
         and r["stereo_coverage"] == "none"),
        ("fail_stereo_both_to_mono_none",
         "consistent pair where stereo detects both and mono detects neither",
         lambda r: r["vote_class"] == "consistent"
         and r["stereo_coverage"] == "both" and r["mono_coverage"] == "none"),
        ("fail_mono_only_selected_background_loss",
         "consistent pair where mono detects selected only (background missed)",
         lambda r: r["vote_class"] == "consistent"
         and r["stereo_state"] == "both" and r["mono_state"] == "only_selected"),
        ("fail_stereo_both_to_mono_only_background",
         "consistent pair where stereo detects both but mono detects background only",
         lambda r: r["vote_class"] == "consistent"
         and r["stereo_state"] == "both"
         and r["mono_state"] == "only_background"),
        ("fail_background_to_selected_shift",
         "consistent pair shifting from stereo background-only to mono selected-only",
         lambda r: r["vote_class"] == "consistent"
         and r["stereo_state"] == "only_background"
         and r["mono_state"] == "only_selected"),
    )
    for kind, note, predicate in rules:
        for row in pair_rows:
            if row["group_id"] == "G1":
                continue
            if predicate(row):
                add(kind, note, row)
                break
        else:
            raise ValueError(f"No example found for {kind}")

    # Detailed predictions within +/-100 ms of G6 #013+3/8 for both inputs.
    target_offset = target["frame_offset"]
    example_predictions = []
    for input_name in INPUTS:
        for time_ms, family, score in predictions["G6"][input_name]:
            delta_units = time_ms * MS_UNITS - target_offset * 10
            if abs(delta_units) <= 100 * MS_UNITS:
                hit = matched["G6"][input_name]["prediction_lookup"].get(
                    family, {}).get(time_ms)
                example_predictions.append(dict(
                    input=input_name, time_ms=time_ms, family=family,
                    score=f"{score:.6f}",
                    deviation_from_target_ms=round(delta_units / MS_UNITS, 6),
                    abs_deviation_from_target_ms=round(
                        abs(delta_units) / MS_UNITS, 6),
                    target_pair_family=int(family in ("lead", "oh")),
                    matched_reference_frame_offset=(
                        "" if hit is None else hit[0]),
                ))
    example_predictions.sort(key=lambda r: (
        INPUTS.index(r["input"]), r["time_ms"], NAMES.index(r["family"])))
    return examples, example_predictions


def compute(archive):
    archive = verify_archive(archive)
    if cc.WINDOW_FRAMES != 96 * listening.RATE or cc.WINDOW_FRAMES != 56 * cc.BAR:
        raise ValueError("Unexpected study window")
    charts = cc.load_charts(archive)
    groups = cc.group_charts(charts, cc.CHART_ORDER)
    if {group["group_id"]: group["charts"] for group in groups} != EXPECTED_GROUPS:
        raise ValueError("Unexpected Study 29 groups")
    if sorted(group["size"] for group in groups) != [1, 2, 6]:
        raise ValueError("Unexpected group sizes")
    model = load_model(DEFAULT_MODEL)
    frame_charts, sounds = listening.load_archive(archive)
    pair_records_by_group = {}
    unknown_summary_rows = []
    unknown_family_rows = []
    pcm_rows = []
    family_matching_rows = []
    onset_rows = []
    prediction_rows = []
    predictions_by_group = {}
    matched_by_group = {}
    instants_by_group = {}
    for group in groups:
        group_id = group["group_id"]
        representative = group["charts"][0]
        records, unknown_stats, unknown_rows, instants = collect_group_pairs(
            charts, group)
        pair_records_by_group[group_id] = records
        instants_by_group[group_id] = instants
        unknown_summary_rows.append({field: unknown_stats[field]
                                     for field in UNKNOWN_SUMMARY_FIELDS})
        unknown_family_rows.extend(
            {field: row[field] for field in UNKNOWN_FAMILY_FIELDS}
            for row in unknown_rows)
        frame_events = frame_charts[representative]
        if (not frame_events
                or min(t for t, _, _ in frame_events) < cc.FRAME_START
                or max(t for t, _, _ in frame_events) >= cc.FRAME_END):
            raise ValueError(f"Events outside 96 s window: {representative}")
        mix = listening.render(frame_events, sounds, cc.FRAME_END)
        window = np.ascontiguousarray(mix[cc.FRAME_START:cc.FRAME_END], dtype="<f8")
        if window.shape != (cc.WINDOW_FRAMES, 2):
            raise ValueError("Unexpected PCM shape")
        digest = sha256_bytes(window.tobytes())
        expected_hash = EXPECTED_PCM_SHA256[group_id]
        if digest != expected_hash:
            raise ValueError(f"PCM differs from Study 29: {group_id}")
        pcm_rows.append(dict(
            group_id=group_id, group_size=group["size"],
            representative_chart=representative,
            charts="|".join(group["charts"]),
            frame_start=cc.FRAME_START, frame_end=cc.FRAME_END,
            frames=cc.WINDOW_FRAMES, duration_seconds=96,
            pcm_dtype="little-endian float64", pcm_sha256=digest,
            study29_sha256=expected_hash, matches_study29=1,
        ))
        predictions = {}
        mono = np.ascontiguousarray(mono_downmix(window), dtype="<f8")
        for input_name, pcm in (("stereo", window), ("mono", mono)):
            detections = voice_audio.predict(pcm, listening.RATE, model)
            predictions[input_name] = [
                (int(time_ms), family, float(score))
                for time_ms, family, score in detections
            ]
        predictions_by_group[group_id] = predictions
        references = reference_onsets(charts[representative])
        matched = match_predictions(predictions, references, group_id)
        matched_by_group[group_id] = matched
        for input_name in INPUTS:
            family_matching_rows.extend(matched[input_name]["family_rows"])
            onset_rows.extend(matched[input_name]["onset_rows"])
            lookup = matched[input_name]["prediction_lookup"]
            for time_ms, family, score in predictions[input_name]:
                hit = lookup.get(family, {}).get(time_ms)
                prediction_rows.append(dict(
                    group_id=group_id, input=input_name, time_ms=time_ms,
                    family=family, score=f"{score:.6f}",
                    matched=int(hit is not None),
                    reference_frame_offset="" if hit is None else hit[0],
                    abs_deviation_units="" if hit is None else hit[1],
                    abs_deviation_ms="" if hit is None else round(hit[1] / MS_UNITS, 6),
                ))
    pair_rows = []
    pair_vote_rows = []
    for group in groups:
        group_id = group["group_id"]
        rows, vote_rows = build_pair_rows(
            pair_records_by_group[group_id], matched_by_group[group_id], group)
        pair_rows.extend(rows)
        pair_vote_rows.extend(vote_rows)
    summary_rows = build_summary(pair_rows)
    transition_rows, consistent_transition_rows = build_transitions(pair_rows)
    examples, example_predictions = build_examples(
        pair_rows, predictions_by_group, matched_by_group)
    raw = {
        "pcm_hashes.csv": pcm_rows,
        "family_matching.csv": family_matching_rows,
        "matched_onsets.csv": onset_rows,
        "predictions.csv": prediction_rows,
        "pairs.csv": pair_rows,
        "pair_votes.csv": pair_vote_rows,
        "paired_transitions.csv": transition_rows,
        "paired_transitions_consistent_side.csv": consistent_transition_rows,
        "unknown_summary.csv": unknown_summary_rows,
        "unknown_families.csv": unknown_family_rows,
        "examples.csv": examples,
        "example_013_predictions.csv": example_predictions,
    }
    return dict(summary_rows=summary_rows, raw=raw,
                groups=[group["group_id"] for group in groups])


def ensure_fresh(path, label):
    path = Path(path)
    resolved = path.resolve()
    data_resolved = DATA.resolve()
    if resolved == data_resolved or data_resolved in resolved.parents:
        raise ValueError(f"Refusing to target snapshot directory with {label}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{label} path is not a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(f"{label} directory is not empty; refusing to overwrite: {path}")
    return path


def write_outputs(out, raw_out, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / SNAPSHOT, result["summary_rows"])
    if raw_out is not None:
        raw_out = Path(raw_out)
        raw_out.mkdir(parents=True, exist_ok=True)
        for name in RAW_FILES:
            write_csv(raw_out / name, result["raw"][name])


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
    summary = result["summary_rows"]
    raw = result["raw"]
    print("Groups rendered once each (96 s):", ", ".join(result["groups"]))
    for row in raw["pcm_hashes.csv"]:
        print(f"  {row['group_id']} ({row['group_size']} charts): "
              f"float64 PCM sha256 {row['pcm_sha256']} "
              f"matches Study 29={row['matches_study29']}")
    print("Summary (all unique group-instant family pairs):")
    for row in summary:
        if row["vote_class"] in ("all", "consistent"):
            print(f"  {row['scope_id']} {row['input']} {row['vote_class']}: "
                  f"pairs={row['pairs']} both={row['both_detected']} "
                  f"only_one={row['only_one']} "
                  f"only_selected={row['only_one_selected']} "
                  f"only_background={row['only_one_background']} "
                  f"none={row['none_detected']}")
    print("Matching totals:")
    for input_name in INPUTS:
        rows = [row for row in raw["family_matching.csv"]
                if row["input"] == input_name]
        print(f"  {input_name}: refs={sum(r['reference_onsets'] for r in rows)} "
              f"preds={sum(r['predictions'] for r in rows)} "
              f"matched={sum(r['matched'] for r in rows)} "
              f"total_abs_deviation_units="
              f"{sum(r['total_abs_deviation_units'] for r in rows)}")
    print("Unknown family exclusions:")
    for row in raw["unknown_summary.csv"]:
        print(f"  {row['group_id']}: unknown_events={row['unknown_events']} "
              f"kept_pairs={row['kept_recognized_pairs']} "
              f"excluded_pair_candidates={row['excluded_pair_candidates']}")


# Pinned snapshot baselines (verified against Study 29 PCM hashes and recomputations).
EXPECTED_PAIR_TOTALS = {"G6": 1114, "G2": 1372, "G1": 1369}
EXPECTED_VOTE_TOTALS = {
    "G6": {"consistent": 819, "conflict": 53, "no_vote": 242},
    "G2": {"consistent": 1074, "conflict": 0, "no_vote": 298},
    "G1": {"consistent": 925, "conflict": 0, "no_vote": 444},
}
EXPECTED_COVERAGE_TOTALS = {
    ("G6", "stereo"): (819, 258, 37),
    ("G6", "mono"): (143, 564, 407),
    ("G2", "stereo"): (925, 394, 53),
    ("G2", "mono"): (153, 651, 568),
    ("G1", "stereo"): (925, 391, 53),
    ("G1", "mono"): (153, 651, 565),
}
EXPECTED_CONSISTENT_TOTALS = {
    # both, only_one, only_selected, only_background, none
    ("G6", "stereo"): (586, 204, 143, 61, 29),
    ("G6", "mono"): (115, 458, 454, 4, 246),
    ("G2", "stereo"): (675, 350, 307, 43, 49),
    ("G2", "mono"): (93, 521, 499, 22, 460),
    ("G1", "stereo"): (547, 331, 297, 34, 47),
    ("G1", "mono"): (45, 468, 464, 4, 412),
}


def check(root=DATA):
    root = Path(root)

    def require(condition, context):
        if not condition:
            raise ValueError(context)

    def rate_ok(cell, numerator, denominator):
        if denominator == 0:
            return cell == ""
        return cell != "" and float(cell) == round(numerator / denominator, 9)

    rows = read_csv(SNAPSHOT, root)
    require(len(rows) == 40, "summary rows: 5 scopes x 2 inputs x 4 vote classes")
    require(tuple(rows[0].keys()) == SUMMARY_FIELDS, "summary columns")
    scopes = [scope["scope_id"] for scope in SCOPES]
    expected_keys = [(scope_id, input_name, vote_class)
                     for scope_id in scopes
                     for input_name in INPUTS
                     for vote_class in ("all",) + VOTE_CLASSES]
    observed_keys = [(row["scope_id"], row["input"], row["vote_class"])
                     for row in rows]
    require(observed_keys == expected_keys, "summary row order/keys")
    indexed = {(row["scope_id"], row["input"], row["vote_class"]): row
               for row in rows}
    count_fields = ("pairs", "both_detected", "only_one", "none_detected")
    for row in rows:
        require(row["scope_kind"] in ("group", "summary"), "scope kind")
        pairs = int(row["pairs"])
        both, only_one, none = (int(row[field]) for field in count_fields[1:])
        require(min(pairs, both, only_one, none) >= 0, "negative count")
        require(both + only_one + none == pairs, "coverage denominator closure")
        require(rate_ok(row["both_rate"], both, pairs), "both rate")
        require(rate_ok(row["only_one_rate"], only_one, pairs), "only_one rate")
        require(rate_ok(row["none_detected_rate"], none, pairs),
                "none rate")
        if row["vote_class"] == "consistent":
            require(row["only_one_selected"] != ""
                    and row["only_one_background"] != "", "consistent split present")
            selected = int(row["only_one_selected"])
            background = int(row["only_one_background"])
            require(selected >= 0 and background >= 0, "consistent split negative")
            require(selected + background == only_one,
                    "consistent only-one split closure")
            require(rate_ok(row["only_one_selected_rate"], selected, pairs),
                    "only_selected rate")
            require(rate_ok(row["only_one_background_rate"], background, pairs),
                    "only_background rate")
        else:
            require(row["only_one_selected"] == ""
                    and row["only_one_background"] == ""
                    and row["only_one_selected_rate"] == ""
                    and row["only_one_background_rate"] == "",
                    "split fields must be blank outside consistent")
    for scope_id in scopes:
        for input_name in INPUTS:
            all_row = indexed[(scope_id, input_name, "all")]
            class_rows = [indexed[(scope_id, input_name, vote_class)]
                          for vote_class in VOTE_CLASSES]
            for field in count_fields:
                require(int(all_row[field]) == sum(int(r[field]) for r in class_rows),
                        f"vote-class closure {scope_id} {input_name} {field}")
            require(all_row["only_one_selected"] == ""
                    and all_row["only_one_background"] == "",
                    "all-row split blank")
    for input_name in INPUTS:
        for vote_class in ("all",) + VOTE_CLASSES:
            combined = indexed[("G6+G2", input_name, vote_class)]
            g6 = indexed[("G6", input_name, vote_class)]
            g2 = indexed[("G2", input_name, vote_class)]
            every = indexed[("ALL", input_name, vote_class)]
            g1 = indexed[("G1", input_name, vote_class)]
            for field in count_fields:
                require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                        f"G6+G2 scope closure {input_name} {vote_class} {field}")
                require(int(every[field]) == int(combined[field]) + int(g1[field]),
                        f"ALL scope closure {input_name} {vote_class} {field}")
    for scope_id in ("G6", "G2", "G1"):
        for input_name in INPUTS:
            for vote_class in ("all",) + VOTE_CLASSES:
                row = indexed[(scope_id, input_name, vote_class)]
                group_id = row["scope_id"]
                expected_pairs = (EXPECTED_PAIR_TOTALS[group_id]
                                  if vote_class == "all"
                                  else EXPECTED_VOTE_TOTALS[group_id][vote_class])
                require(int(row["pairs"]) == expected_pairs,
                        f"pinned pair count {scope_id} {input_name} {vote_class}")
            all_row = indexed[(scope_id, input_name, "all")]
            both, only_one, none = EXPECTED_COVERAGE_TOTALS[(scope_id, input_name)]
            require((int(all_row["both_detected"]), int(all_row["only_one"]),
                     int(all_row["none_detected"])) == (both, only_one, none),
                    f"pinned coverage {scope_id} {input_name}")
            cons = indexed[(scope_id, input_name, "consistent")]
            expected_cons = EXPECTED_CONSISTENT_TOTALS[(scope_id, input_name)]
            actual_cons = (int(cons["both_detected"]), int(cons["only_one"]),
                           int(cons["only_one_selected"]),
                           int(cons["only_one_background"]),
                           int(cons["none_detected"]))
            require(actual_cons == expected_cons,
                    f"pinned consistent coverage {scope_id} {input_name}")
    print("Coverage closure both+only_one+none=pairs: OK")
    print("Vote-class closure all=consistent+conflict+no_vote: OK")
    print("Consistent only_one=only_selected+only_background: OK")
    print("Scope closure G6+G2 and ALL: OK")
    print("Pinned group baselines and closure checks: OK")
    print("OK - mix choice coverage: 3 groups (1/6/2), 3855 unique pairs, "
          "2 inputs, PCM hashes match Study 29")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path,
                     help="New or empty output directory for summary CSV")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty directory for detail CSV files")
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
