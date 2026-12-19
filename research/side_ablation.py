"""Study 35: 2x3 feature-side ablation of the fixed seven-family detector.

Reuses Study 34's three rendered 96 s PCM windows, references, global matching
and unique family pairs.  Features come from voice_audio.features on the
original stereo window and on the mean-duplicated dual-channel downmix.  Each
of the six 112-column context blocks is split into its first 56 Mid columns and
last 56 Side columns; the 2x3 factorial replaces Mid (original/downmix) and
Side (original stereo/model-center columns/all zero) independently.

The fixed model weights, bias, thresholds, peaks parameters and nonempty-row
gate are unchanged.  Original/original and downmix/zero are exactly the two
Study 34 inputs and are verified row-by-row against voice_audio.predict and
Study 34's raw predictions, matching and pair coverage.  Four of the six
conditions are constructed feature-space combinations, not real audio; no
perceptual or cross-song claim is drawn from them.
"""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import choice_conflicts as cc
import listening
import mix_choice_coverage as mc
import voice_audio
from reproduce import read_csv, write_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROJECT = ROOT.parent
DEFAULT_MODEL = PROJECT / "local" / "voices.npz"
STUDY34_ROOT = PROJECT / "local" / "mix-choice-34"
STUDY34_RAW = STUDY34_ROOT / "raw"
SNAPSHOT = "side_ablation.csv"
AUDIT_ROOT = PROJECT / "local" / "side-ablation-35"

NAMES = tuple(voice_audio.NAMES)
GROUP_ORDER = ("G6", "G2", "G1")
EXPECTED_GROUPS = mc.EXPECTED_GROUPS
INPUT34 = {"orig_orig": "stereo", "down_zero": "mono"}

FEATURE_BLOCKS = 6
CHANNEL_BANDS = 56
BLOCK_DIM = 2 * CHANNEL_BANDS
FEATURE_DIM = FEATURE_BLOCKS * BLOCK_DIM
CONTEXT_CODES = (-5, -2, 0, 2, 5, 8)
TOLERANCE_MS = mc.TOLERANCE_MS
MS_UNITS = mc.MS_UNITS
IDENTITY_TOLERANCE = 1e-12
GATE_TOLERANCE = 1e-12

CONDITIONS = (
    dict(condition_id="orig_orig", condition_order=1, label_zh="原原",
         label_en="original Mid + original Side", mid_source="orig",
         side_source="orig", features_origin="real_stereo_features",
         chain_position=1, endpoint=1),
    dict(condition_id="orig_center", condition_order=2, label_zh="原中心",
         label_en="original Mid + model-center Side", mid_source="orig",
         side_source="center", features_origin="synthetic_features",
         chain_position=2, endpoint=0),
    dict(condition_id="orig_zero", condition_order=3, label_zh="原零",
         label_en="original Mid + zero Side", mid_source="orig",
         side_source="zero", features_origin="synthetic_features",
         chain_position=3, endpoint=0),
    dict(condition_id="down_orig", condition_order=4, label_zh="下混原",
         label_en="downmix Mid + original Side", mid_source="down",
         side_source="orig", features_origin="synthetic_features",
         chain_position="", endpoint=0),
    dict(condition_id="down_center", condition_order=5, label_zh="下混中心",
         label_en="downmix Mid + model-center Side", mid_source="down",
         side_source="center", features_origin="synthetic_features",
         chain_position="", endpoint=0),
    dict(condition_id="down_zero", condition_order=6, label_zh="下混零",
         label_en="downmix Mid + zero Side", mid_source="down",
         side_source="zero", features_origin="real_downmix_features",
         chain_position=4, endpoint=1),
)
CONDITION_BY_ID = {c["condition_id"]: c for c in CONDITIONS}
CONDITION_IDS = tuple(c["condition_id"] for c in CONDITIONS)

COMPARISONS = (
    dict(comparison_id="adjacent_1", from_condition="orig_orig",
         to_condition="orig_center", label_zh="原原→原中心", kind="adjacent"),
    dict(comparison_id="adjacent_2", from_condition="orig_center",
         to_condition="orig_zero", label_zh="原中心→原零", kind="adjacent"),
    dict(comparison_id="adjacent_3", from_condition="orig_zero",
         to_condition="down_zero", label_zh="原零→下混零", kind="adjacent"),
    dict(comparison_id="endpoint", from_condition="orig_orig",
         to_condition="down_zero", label_zh="原原→下混零", kind="endpoint"),
)
COMPARISON_BY_ID = {c["comparison_id"]: c for c in COMPARISONS}

SCOPES = (
    dict(scope_id="G6", scope_kind="group", groups=("G6",)),
    dict(scope_id="G2", scope_kind="group", groups=("G2",)),
    dict(scope_id="G1", scope_kind="group", groups=("G1",)),
    dict(scope_id="G6+G2", scope_kind="summary", groups=("G6", "G2")),
)
VOTE_CLASSES = ("consistent", "conflict", "no_vote")
VOTE_FILTERS = ("all",) + VOTE_CLASSES
COVERAGES = mc.COVERAGES
STATES = ("both", "only_selected", "only_background", "none")

STUDY34_FILES = (
    (STUDY34_RAW / "pairs.csv",
     "0c6f9b6aa790c02738f3aa2ce1d10ae16f9ba5bda5e72e9bb981a96e8fa684d8", 3855),
    (STUDY34_RAW / "pcm_hashes.csv",
     "4ff50ecb1f7e107fe6dc17f90fcf222c1780a9521cb27ce7fbb9684ef6a9a2aa", 3),
    (STUDY34_RAW / "predictions.csv",
     "880ad2ce29795917f67a868df599152077bbcb71d6ffd458902f66c8fd50929b", 7132),
    (STUDY34_RAW / "matched_onsets.csv",
     "2d47d5ef22276fe62fd4ac6b453f3efcb37571b060f0b446bfaddf04d0f1c77c", 8986),
    (STUDY34_RAW / "family_matching.csv",
     "520cd832b2813c731ebd3c09cdb8295f7d72c6d987fa0f58d6ec35edd33ba2d1", 42),
    (STUDY34_RAW / "examples.csv",
     "1bd3d88212202a4b97a20343bf6b6d58729f150c6a0765d1bdcf31ed0d2957ee", 7),
    (DATA / "mix_choice_coverage.csv",
     "696807f73649b8fea9e1ce77ba8ed0bb13a92e17cd4b32ff8294c6770ca25003", 40),
)

CONDITION_FIELDS = (
    "condition_id", "condition_order", "label_zh", "label_en", "mid_source",
    "side_source", "features_origin", "chain_position", "endpoint",
)
LAYOUT_FIELDS = (
    "block_index", "context_code", "block_col_start", "block_col_end",
    "mid_col_start", "mid_col_end", "side_col_start", "side_col_end",
    "mid_bands", "side_bands", "center_mid_nonzero", "center_side_nonzero",
    "center_mid_min", "center_mid_max", "center_side_min", "center_side_max",
)
PCM_FIELDS = (
    "group_id", "group_size", "representative_chart", "charts",
    "frame_start", "frame_end", "frames", "duration_seconds", "pcm_dtype",
    "pcm_sha256", "study29_sha256", "study34_sha256", "matches_study29",
    "matches_study34",
)
SHIFT_FIELDS = (
    "family", "threshold", "center_side_weighted_sum",
    "center_to_zero_constant_shift", "zero_to_center_constant_shift",
    "shift_over_threshold", "checked_mid_sources", "checked_groups",
    "checked_frames_per_mid_source", "max_abs_identity_error_orig_mid",
    "max_abs_identity_error_down_mid", "max_abs_identity_error",
    "identity_holds",
)
GATE_FIELDS = (
    "condition", "group_id", "frames", "empty_feature_frames",
    "nonempty_feature_frames", "threshold_peak_candidates", "hat_removed",
    "nonempty_gate_removed", "predictions", "hat_gate_available",
    "closure_ok",
)
FAMILY_MATCH_FIELDS = (
    "condition", "group_id", "family", "reference_onsets",
    "reference_playable_onsets", "reference_background_onsets", "predictions",
    "matched", "unmatched_reference", "unmatched_prediction",
    "total_abs_deviation_units", "total_abs_deviation_ms",
)
ONSET_FIELDS = (
    "condition", "group_id", "family", "frame_offset", "time_ms", "playable",
    "matched", "pred_time_ms", "abs_deviation_units", "abs_deviation_ms",
)
PREDICTION_FIELDS = (
    "condition", "group_id", "time_ms", "family", "score", "matched",
    "reference_frame_offset", "abs_deviation_units", "abs_deviation_ms",
)
PAIR_BASE_FIELDS = (
    "group_id", "group_size", "measure", "fraction", "frame_offset", "time_ms",
    "family_a", "family_b", "vote_class", "votes_a", "votes_b",
    "selected_family", "chart_directions",
)
PAIR_LONG_FIELDS = (
    "condition", *PAIR_BASE_FIELDS,
    "detect_a", "detect_b", "coverage", "only_family", "only_role", "state",
)
STATE_SUFFIXES = (
    "detect_a", "detect_b", "coverage", "only_family", "only_role", "state",
)
PAIR_WIDE_FIELDS = (
    *mc.PAIR_FIELDS,
    *tuple(f"{cid}_{suffix}" for cid in CONDITION_IDS for suffix in STATE_SUFFIXES),
    *tuple(f"{c['comparison_id']}_{kind}"
           for c in COMPARISONS
           for kind in ("state_change", "coverage_change")),
)
TRANSITION_FIELDS = (
    "comparison_id", "from_condition", "to_condition", "scope_id",
    "vote_class", "from_coverage", "to_coverage", "pairs",
    "share_of_subset",
)
TRANSITION_CONSISTENT_FIELDS = (
    "comparison_id", "from_condition", "to_condition", "scope_id",
    "from_state", "to_state", "pairs", "share_of_scope_consistent",
)
FAMILY_SUMMARY_FIELDS = (
    "condition", "condition_order", "label_zh", "mid_source", "side_source",
    "scope_id", "scope_kind", "groups_included", "chart_count", "charts",
    "family", "reference_onsets", "reference_playable_onsets",
    "reference_background_onsets", "predictions", "tp", "fp", "fn",
    "precision", "recall", "f1",
)
COVERAGE_SUMMARY_FIELDS = (
    "condition", "condition_order", "label_zh", "mid_source", "side_source",
    "scope_id", "scope_kind", "groups_included", "chart_count", "charts",
    "vote_class", "pairs", "both_detected", "only_one", "only_one_selected",
    "only_one_background", "none_detected", "both_rate", "only_one_rate",
    "only_one_selected_rate", "only_one_background_rate", "none_detected_rate",
)
MAIN_FIELDS = (
    "row_type", *FAMILY_SUMMARY_FIELDS, "vote_class", "pairs",
    "both_detected", "only_one", "only_one_selected", "only_one_background",
    "none_detected", "both_rate", "only_one_rate", "only_one_selected_rate",
    "only_one_background_rate", "none_detected_rate",
)
# The overlap between FAMILY_SUMMARY_FIELDS and coverage fields is intentional:
# both row types share scope/condition columns and the non-applicable cells are
# blank in the unified snapshot.
MAIN_FIELDS = tuple(dict.fromkeys(MAIN_FIELDS))
CONTRAST_FAMILY_FIELDS = (
    "comparison_id", "from_condition", "to_condition", "scope_id", "scope_kind",
    "family", "from_predictions", "to_predictions", "delta_predictions",
    "from_tp", "to_tp", "delta_tp", "from_fp", "to_fp", "delta_fp",
    "from_fn", "to_fn", "delta_fn", "from_precision", "to_precision",
    "from_recall", "to_recall", "from_f1", "to_f1", "delta_f1",
)
CONTRAST_COVERAGE_FIELDS = (
    "comparison_id", "from_condition", "to_condition", "scope_id", "vote_class",
    "pairs", "from_both", "to_both", "delta_both", "from_only_one",
    "to_only_one", "delta_only_one", "from_only_one_selected",
    "to_only_one_selected", "delta_only_one_selected",
    "from_only_one_background", "to_only_one_background",
    "delta_only_one_background", "from_none", "to_none", "delta_none",
    "state_changed_pairs",
)
EXAMPLE_FIELDS = (
    "example_kind", "note", "group_id", "group_size", "measure", "fraction",
    "frame_offset", "time_ms", "family_a", "family_b", "vote_class", "votes_a",
    "votes_b", "selected_family", "chart_directions",
    *tuple(f"{cid}_{suffix}" for cid in CONDITION_IDS for suffix in STATE_SUFFIXES),
    *tuple(f"{c['comparison_id']}_state_change" for c in COMPARISONS),
)
EXAMPLE_PREDICTION_FIELDS = (
    "condition", "time_ms", "family", "score", "deviation_from_target_ms",
    "abs_deviation_from_target_ms", "target_pair_family",
    "matched_reference_frame_offset",
)
RAW_FILES = (
    "conditions.csv", "feature_layout.csv", "pcm_hashes.csv",
    "score_shift.csv", "gate_summary.csv", "family_matching.csv",
    "matched_onsets.csv", "predictions.csv", "pairs.csv", "pairs_wide.csv",
    "paired_transitions.csv", "paired_transitions_consistent_side.csv",
    "examples.csv", "example_013_predictions.csv", "family_metrics.csv",
    "coverage_summary.csv", "contrasts_family.csv", "contrasts_coverage.csv",
)


def blank_row(fields, **values):
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"Unknown row fields: {sorted(unknown)}")
    return {field: values.get(field, "") for field in fields}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def load_model(path=DEFAULT_MODEL):
    model = mc.load_model(path)
    validate_model(model)
    return model


def validate_model(model):
    if tuple(str(name) for name in model.get("names", ())) != NAMES:
        raise ValueError("Unexpected model classes")
    center = np.asarray(model.get("center"))
    weights = np.asarray(model.get("weights"))
    bias = np.asarray(model.get("bias"))
    thresholds = np.asarray(model.get("thresholds"))
    if center.shape != (FEATURE_DIM,) or weights.shape != (FEATURE_DIM, len(NAMES)):
        raise ValueError("Unexpected model feature layout")
    if bias.shape != (len(NAMES),) or thresholds.shape != (len(NAMES),):
        raise ValueError("Unexpected model class vectors")
    for array in (center, weights, bias, thresholds):
        if not np.isfinite(array).all():
            raise ValueError("Non-finite model parameter")
    return model


def context_slice(block_index, half):
    if not isinstance(block_index, (int, np.integer)) or not 0 <= block_index < FEATURE_BLOCKS:
        raise ValueError(f"Bad block index: {block_index}")
    start = int(block_index) * BLOCK_DIM
    if half == "mid":
        return slice(start, start + CHANNEL_BANDS)
    if half == "side":
        return slice(start + CHANNEL_BANDS, start + BLOCK_DIM)
    raise ValueError(f"Bad half: {half}")


def side_column_mask():
    mask = np.zeros(FEATURE_DIM, dtype=bool)
    for k in range(FEATURE_BLOCKS):
        mask[context_slice(k, "side")] = True
    return mask


def split_feature_blocks(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
        raise ValueError("Expected features with shape (frames, 672)")
    return tuple((x[:, context_slice(k, "mid")], x[:, context_slice(k, "side")])
                 for k in range(FEATURE_BLOCKS))


def feature_layout_rows(center):
    center = np.asarray(center)
    if center.shape != (FEATURE_DIM,):
        raise ValueError("Bad center shape")
    rows = []
    for k in range(FEATURE_BLOCKS):
        mid_slice = context_slice(k, "mid")
        side_slice = context_slice(k, "side")
        mid = center[mid_slice]
        side = center[side_slice]
        rows.append(blank_row(
            LAYOUT_FIELDS, block_index=k, context_code=CONTEXT_CODES[k],
            block_col_start=k * BLOCK_DIM, block_col_end=(k + 1) * BLOCK_DIM,
            mid_col_start=mid_slice.start, mid_col_end=mid_slice.stop,
            side_col_start=side_slice.start, side_col_end=side_slice.stop,
            mid_bands=CHANNEL_BANDS, side_bands=CHANNEL_BANDS,
            center_mid_nonzero=int(np.count_nonzero(mid)),
            center_side_nonzero=int(np.count_nonzero(side)),
            center_mid_min=f"{float(mid.min()):.12f}",
            center_mid_max=f"{float(mid.max()):.12f}",
            center_side_min=f"{float(side.min()):.12f}",
            center_side_max=f"{float(side.max()):.12f}",
        ))
    return rows


def build_condition_features(x_orig, x_down, center, mid_source, side_source):
    """Assemble one 2x3 feature condition from real stereo/downmix features.

    Mid_Source chooses each block's first 56 columns from x_orig or x_down.
    Side_Source chooses each block's last 56 columns from x_orig's Side, the
    corresponding center Side columns, or zeros.  Side='orig' always means the
    original stereo Side, including for Mid='down'.
    """
    x_orig = np.asarray(x_orig)
    x_down = np.asarray(x_down)
    center = np.asarray(center)
    if (x_orig.ndim != 2 or x_down.ndim != 2
            or x_orig.shape[1] != FEATURE_DIM or x_down.shape[1] != FEATURE_DIM
            or x_orig.shape[0] != x_down.shape[0]):
        raise ValueError("Expected matching feature matrices with 672 columns")
    if center.shape != (FEATURE_DIM,):
        raise ValueError("Expected center with 672 entries")
    if mid_source not in ("orig", "down"):
        raise ValueError(f"Unknown Mid source: {mid_source}")
    if side_source not in ("orig", "center", "zero"):
        raise ValueError(f"Unknown Side source: {side_source}")
    mid_features = x_orig if mid_source == "orig" else x_down
    result = np.empty((x_orig.shape[0], FEATURE_DIM), dtype=np.result_type(
        x_orig.dtype, x_down.dtype, center.dtype))
    for k in range(FEATURE_BLOCKS):
        mid_slice = context_slice(k, "mid")
        side_slice = context_slice(k, "side")
        result[:, mid_slice] = mid_features[:, mid_slice]
        if side_source == "orig":
            result[:, side_slice] = x_orig[:, side_slice]
        elif side_source == "center":
            result[:, side_slice] = center[side_slice]
        else:
            result[:, side_slice] = 0.0
    return result


def score_features(x, model):
    x = np.asarray(x)
    center = np.asarray(model["center"])
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
        raise ValueError("Expected features with shape (frames, 672)")
    return (x - center) @ np.asarray(model["weights"]) + np.asarray(model["bias"])


def center_side_weighted_sum(center, weights):
    center = np.asarray(center)
    weights = np.asarray(weights)
    if center.shape != (FEATURE_DIM,) or weights.shape != (FEATURE_DIM, len(NAMES)):
        raise ValueError("Unexpected center/weights shapes")
    total = np.zeros(len(NAMES), dtype=np.float64)
    for k in range(FEATURE_BLOCKS):
        side_slice = context_slice(k, "side")
        total += center[side_slice] @ weights[side_slice]
    return total


def center_to_zero_shift(center, weights):
    """Constant score added when Side=center is replaced by Side=all-zero."""
    return -center_side_weighted_sum(center, weights)


def predict_with_diagnostics(x, model):
    """Equivalent of voice_audio.predict on an arbitrary 672-column feature matrix."""
    x = np.asarray(x)
    scores = score_features(x, model)
    thresholds = np.asarray(model["thresholds"])
    rows = []
    threshold_candidates = 0
    hat_removed = 0
    gate_removed = 0
    hat_available = int("hat_bank" in model)
    for i, name in enumerate(NAMES):
        indices = voice_audio.peaks(scores[:, i], thresholds[i])
        threshold_candidates += len(indices)
        if name == "oh" and "hat_bank" in model:
            kept = voice_audio.hat_vote(x, indices, model) >= model["hat_min"]
            hat_removed += int(len(indices) - np.count_nonzero(kept))
            indices = indices[kept]
        for t in indices:
            if np.any(x[t]):
                rows.append((int(t) * 10, name, round(float(scores[t, i]), 6)))
            else:
                gate_removed += 1
    rows.sort()
    return dict(
        rows=rows, threshold_candidates=threshold_candidates,
        hat_removed=hat_removed, nonempty_gate_removed=gate_removed,
        predictions=len(rows), hat_gate_available=hat_available,
        empty_feature_frames=int(np.sum(~np.any(x, axis=1))),
    )


def predict_features(x, model):
    return predict_with_diagnostics(x, model)["rows"]


def load_study34_baseline():
    """Verify pinned Study 34 files and return their parsed rows."""
    loaded = {}
    for path, digest, nrows in STUDY34_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        actual = sha256_bytes(raw)
        if actual != digest:
            raise ValueError(f"Study 34 baseline hash mismatch: {path.name}")
        loaded[path.name] = read_csv(path.name, path.parent)
        if len(loaded[path.name]) != nrows:
            raise ValueError(f"Study 34 baseline row count mismatch: {path.name}")
    return loaded


def collect_pairs_and_check_baseline(charts, groups, pairs34):
    """Recompute Study 34 family pairs and verify byte-level baseline rows."""
    fields = (
        "group_id", "group_size", "measure", "fraction", "frame_offset",
        "time_ms", "family_a", "family_b", "vote_class", "votes_a", "votes_b",
        "selected_family", "chart_directions",
    )
    by_group = {group_id: [] for group_id in GROUP_ORDER}
    for row in pairs34:
        by_group[row["group_id"]].append(row)
    for group in groups:
        gid = group["group_id"]
        fresh, _unknown, _rows, _instants = mc.collect_group_pairs(charts, group)
        baseline = by_group[gid]
        if len(fresh) != len(baseline):
            raise ValueError(f"Study 34 pair count mismatch: {gid}")
        for ours, base in zip(fresh, baseline):
            for field in fields:
                value = ours[field]
                if field == "time_ms":
                    if abs(float(value) - float(base[field])) > 1e-9:
                        raise ValueError(f"Study 34 pair time mismatch: {gid}")
                elif str(value) != base[field]:
                    raise ValueError(f"Study 34 pair field mismatch: {gid} {field}")
    if sum(len(v) for v in by_group.values()) != len(pairs34):
        raise ValueError("Study 34 pair group coverage mismatch")
    return pairs34


def reference_dict_from_study34(onsets34, group_id):
    refs = defaultdict(list)
    for row in onsets34:
        if row["group_id"] == group_id and row["input"] == "stereo":
            refs[row["family"]].append((int(row["frame_offset"]), int(row["playable"])))
    return {family: values for family, values in refs.items()}


def analyze_predictions(condition_id, group_id, detections, references):
    """Global per-family matching, same rules as Study 34."""
    by_family = defaultdict(list)
    for time_ms, family, _score in detections:
        if family not in NAMES:
            raise ValueError(f"Unknown predicted family: {family}")
        by_family[family].append(int(time_ms))
    matched_by_family = {}
    prediction_lookup = {}
    family_rows = []
    onset_rows = []
    prediction_rows = []
    for family in NAMES:
        infos = references.get(family, [])
        ref_frames = [offset for offset, _ in infos]
        pred_times = sorted(by_family.get(family, []))
        if len(set(pred_times)) != len(pred_times):
            raise ValueError("Duplicate same-family prediction time")
        pairs, count, cost = mc.match_onsets(ref_frames, pred_times, TOLERANCE_MS)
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
        family_rows.append(blank_row(
            FAMILY_MATCH_FIELDS, condition=condition_id, group_id=group_id,
            family=family, reference_onsets=len(infos),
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
            onset_rows.append(blank_row(
                ONSET_FIELDS, condition=condition_id, group_id=group_id,
                family=family, frame_offset=offset,
                time_ms=round(offset * 1000 / listening.RATE, 6),
                playable=playable, matched=int(hit is not None),
                pred_time_ms="" if hit is None else hit[0],
                abs_deviation_units="" if hit is None else hit[1],
                abs_deviation_ms="" if hit is None else round(hit[1] / MS_UNITS, 6),
            ))
    for time_ms, family, score in detections:
        hit = prediction_lookup.get(family, {}).get(time_ms)
        prediction_rows.append(blank_row(
            PREDICTION_FIELDS, condition=condition_id, group_id=group_id,
            time_ms=time_ms, family=family, score=f"{score:.6f}",
            matched=int(hit is not None),
            reference_frame_offset="" if hit is None else hit[0],
            abs_deviation_units="" if hit is None else hit[1],
            abs_deviation_ms="" if hit is None else round(hit[1] / MS_UNITS, 6),
        ))
    return dict(
        matched_by_family=matched_by_family,
        prediction_lookup=prediction_lookup,
        family_rows=family_rows,
        onset_rows=onset_rows,
        prediction_rows=prediction_rows,
    )


def compare_endpoint_predictions(stats, baseline):
    pred34 = baseline["predictions.csv"]
    matched_rows = 0
    for condition_id, input_name in INPUT34.items():
        for group_id in GROUP_ORDER:
            ours = stats[condition_id][group_id]["prediction_rows"]
            base = [r for r in pred34
                    if r["group_id"] == group_id and r["input"] == input_name]
            if len(ours) != len(base):
                raise ValueError(
                    f"Study 34 endpoint prediction count mismatch: {condition_id}/{group_id}")
            fields = (
                ("time_ms", "time_ms"), ("family", "family"), ("score", "score"),
                ("matched", "matched"),
                ("reference_frame_offset", "reference_frame_offset"),
                ("abs_deviation_units", "abs_deviation_units"),
                ("abs_deviation_ms", "abs_deviation_ms"),
            )
            for our, expected in zip(ours, base):
                for our_field, base_field in fields:
                    if str(our[our_field]) != expected[base_field]:
                        raise ValueError(
                            f"Study 34 endpoint prediction mismatch: "
                            f"{condition_id}/{group_id}/{group_id} {our_field}")
            matched_rows += len(ours)
    return matched_rows


def compare_endpoint_family_matching(stats, baseline):
    match34 = baseline["family_matching.csv"]
    base = {(r["group_id"], r["input"], r["family"]): r for r in match34}
    fields = (
        "reference_onsets", "reference_playable_onsets",
        "reference_background_onsets", "predictions", "matched",
        "unmatched_reference", "unmatched_prediction",
        "total_abs_deviation_units", "total_abs_deviation_ms",
    )
    checked = 0
    for condition_id, input_name in INPUT34.items():
        for group_id in GROUP_ORDER:
            rows = stats[condition_id][group_id]["family_rows"]
            if len(rows) != len(NAMES):
                raise ValueError("Family matching row count mismatch")
            for row in rows:
                expected = base[(group_id, input_name, row["family"])]
                for field in fields:
                    if str(row[field]) != expected[field]:
                        raise ValueError(
                            f"Study 34 endpoint matching mismatch: "
                            f"{condition_id}/{group_id}/{row['family']} {field}")
                checked += 1
    return checked


def compare_endpoint_onsets(stats, baseline):
    onsets34 = baseline["matched_onsets.csv"]
    fields = (
        "family", "frame_offset", "time_ms", "playable", "matched",
        "pred_time_ms", "abs_deviation_units", "abs_deviation_ms",
    )
    checked = 0
    for condition_id, input_name in INPUT34.items():
        for group_id in GROUP_ORDER:
            ours = stats[condition_id][group_id]["onset_rows"]
            base = [r for r in onsets34
                    if r["group_id"] == group_id and r["input"] == input_name]
            if len(ours) != len(base):
                raise ValueError(f"Study 34 endpoint onset count mismatch: {condition_id}/{group_id}")
            for our, expected in zip(ours, base):
                for field in fields:
                    if str(our[field]) != expected[field]:
                        raise ValueError(
                            f"Study 34 endpoint onset mismatch: {condition_id}/{group_id} {field}")
            checked += len(ours)
    return checked


def condition_pair_state(condition_id, base_row, stats):
    group_id = base_row["group_id"]
    matched_map = stats[condition_id][group_id]["matched_by_family"]
    offset = int(base_row["frame_offset"])
    detected_a = offset in matched_map.get(base_row["family_a"], {})
    detected_b = offset in matched_map.get(base_row["family_b"], {})
    if detected_a and detected_b:
        coverage = "both"
    elif detected_a or detected_b:
        coverage = "only_one"
    else:
        coverage = "none"
    only_family = ""
    only_role = ""
    if coverage == "only_one":
        only_family = base_row["family_a"] if detected_a else base_row["family_b"]
        if base_row["vote_class"] == "consistent":
            only_role = ("selected" if only_family == base_row["selected_family"]
                         else "background")
    if base_row["vote_class"] == "consistent" and coverage == "only_one":
        state = f"only_{only_role}"
    else:
        state = coverage
    return dict(
        detect_a=int(detected_a), detect_b=int(detected_b), coverage=coverage,
        only_family=only_family, only_role=only_role, state=state,
    )


def build_pair_tables(pairs34, stats):
    pair_long = []
    for condition_id in CONDITION_IDS:
        for base in pairs34:
            state = condition_pair_state(condition_id, base, stats)
            values = dict(condition=condition_id, **{f: base[f] for f in PAIR_BASE_FIELDS}, **state)
            pair_long.append(blank_row(PAIR_LONG_FIELDS, **values))
    by_key = {}
    for row in pair_long:
        key = (row["condition"], row["group_id"], str(row["measure"]),
               row["fraction"], row["family_a"], row["family_b"])
        if key in by_key:
            raise ValueError(f"Duplicate long pair key: {key}")
        by_key[key] = row
    pair_wide = []
    for base in pairs34:
        row = dict(base)
        for condition_id in CONDITION_IDS:
            key = (condition_id, base["group_id"], str(base["measure"]),
                   base["fraction"], base["family_a"], base["family_b"])
            state = by_key.get(key)
            if state is None:
                raise ValueError(f"Missing long pair row: {key}")
            for suffix in STATE_SUFFIXES:
                row[f"{condition_id}_{suffix}"] = str(state[suffix])
        for comparison in COMPARISONS:
            left = comparison["from_condition"]
            right = comparison["to_condition"]
            cid = comparison["comparison_id"]
            row[f"{cid}_state_change"] = (
                f"{row[f'{left}_state']}->{row[f'{right}_state']}")
            row[f"{cid}_coverage_change"] = (
                f"{row[f'{left}_coverage']}->{row[f'{right}_coverage']}")
        pair_wide.append(blank_row(PAIR_WIDE_FIELDS, **row))

    # Verify endpoint coverage against Study 34 pairs and snapshot baseline.
    checked = 0
    for condition_id, input_name in INPUT34.items():
        for base, wide in zip(pairs34, pair_wide):
            for field in ("detect_a", "detect_b", "coverage", "only_family",
                          "only_role", "state"):
                our_value = wide[f"{condition_id}_{field}"]
                expected = base[f"{input_name}_{field}"]
                if our_value != expected:
                    raise ValueError(
                        f"Study 34 pair coverage mismatch: {condition_id} "
                        f"{base['group_id']} {base['measure']} {base['fraction']} {field}")
            checked += 1
    for wide, base in zip(pair_wide, pairs34):
        if wide["endpoint_state_change"] != base["paired_change"]:
            raise ValueError("Study 34 endpoint paired_change mismatch")
        if wide["endpoint_coverage_change"] != base["paired_change_basic"]:
            raise ValueError("Study 34 endpoint paired_change_basic mismatch")
    return pair_long, pair_wide, checked


def build_family_summary(family_matching_rows):
    rows = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            groups = scope["groups"]
            subset = [r for r in family_matching_rows
                      if r["condition"] == cid and r["group_id"] in groups]
            charts = []
            for group_id in groups:
                charts.extend(EXPECTED_GROUPS[group_id])
            for family in NAMES:
                fam = [r for r in subset if r["family"] == family]
                refs = sum(int(r["reference_onsets"]) for r in fam)
                ref_play = sum(int(r["reference_playable_onsets"]) for r in fam)
                ref_bg = sum(int(r["reference_background_onsets"]) for r in fam)
                preds = sum(int(r["predictions"]) for r in fam)
                tp = sum(int(r["matched"]) for r in fam)
                fp = sum(int(r["unmatched_prediction"]) for r in fam)
                fn = sum(int(r["unmatched_reference"]) for r in fam)
                if refs != ref_play + ref_bg or refs != tp + fn or preds != tp + fp:
                    raise AssertionError("Family metric closure failed")
                rows.append(blank_row(
                    FAMILY_SUMMARY_FIELDS, condition=cid,
                    condition_order=condition["condition_order"],
                    label_zh=condition["label_zh"],
                    mid_source=condition["mid_source"],
                    side_source=condition["side_source"],
                    scope_id=scope["scope_id"], scope_kind=scope["scope_kind"],
                    groups_included="+".join(groups), chart_count=len(charts),
                    charts="|".join(charts), family=family,
                    reference_onsets=refs, reference_playable_onsets=ref_play,
                    reference_background_onsets=ref_bg, predictions=preds,
                    tp=tp, fp=fp, fn=fn, precision=ratio(tp, preds),
                    recall=ratio(tp, refs),
                    f1=ratio(2 * tp, 2 * tp + fp + fn),
                ))
    return rows


def build_coverage_summary(pair_long):
    rows = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            groups = scope["groups"]
            subset = [r for r in pair_long
                      if r["condition"] == cid and r["group_id"] in groups]
            charts = []
            for group_id in groups:
                charts.extend(EXPECTED_GROUPS[group_id])
            for vote_filter in VOTE_FILTERS:
                rows_subset = subset if vote_filter == "all" else [
                    r for r in subset if r["vote_class"] == vote_filter]
                pairs = len(rows_subset)
                counts = Counter(r["coverage"] for r in rows_subset)
                both, only_one, none = (counts["both"], counts["only_one"],
                                        counts["none"])
                if both + only_one + none != pairs:
                    raise AssertionError("Coverage closure failed")
                if vote_filter == "consistent":
                    roles = Counter(r["only_role"] for r in rows_subset
                                    if r["coverage"] == "only_one")
                    selected, background = roles["selected"], roles["background"]
                    if selected + background != only_one:
                        raise AssertionError("Consistent only-one closure failed")
                    selected_cell, background_cell = selected, background
                    selected_rate = ratio(selected, pairs)
                    background_rate = ratio(background, pairs)
                else:
                    selected_cell = background_cell = ""
                    selected_rate = background_rate = ""
                rows.append(blank_row(
                    COVERAGE_SUMMARY_FIELDS, condition=cid,
                    condition_order=condition["condition_order"],
                    label_zh=condition["label_zh"],
                    mid_source=condition["mid_source"],
                    side_source=condition["side_source"],
                    scope_id=scope["scope_id"], scope_kind=scope["scope_kind"],
                    groups_included="+".join(groups), chart_count=len(charts),
                    charts="|".join(charts), vote_class=vote_filter,
                    pairs=pairs, both_detected=both, only_one=only_one,
                    only_one_selected=selected_cell,
                    only_one_background=background_cell, none_detected=none,
                    both_rate=ratio(both, pairs),
                    only_one_rate=ratio(only_one, pairs),
                    only_one_selected_rate=selected_rate,
                    only_one_background_rate=background_rate,
                    none_detected_rate=ratio(none, pairs),
                ))
    return rows


def build_main_rows(family_summary, coverage_summary):
    rows = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for row in family_summary:
            if row["condition"] == cid:
                values = dict(row)
                values["row_type"] = "family"
                rows.append(blank_row(MAIN_FIELDS, **values))
        for row in coverage_summary:
            if row["condition"] == cid:
                values = dict(row)
                values["row_type"] = "coverage"
                rows.append(blank_row(MAIN_FIELDS, **values))
    return rows


def build_transitions(pair_wide):
    rows = []
    consistent_rows = []
    for comparison in COMPARISONS:
        cid = comparison["comparison_id"]
        left = comparison["from_condition"]
        right = comparison["to_condition"]
        for scope in SCOPES:
            groups = scope["groups"]
            scope_rows = [r for r in pair_wide if r["group_id"] in groups]
            for vote_filter in VOTE_FILTERS:
                subset = scope_rows if vote_filter == "all" else [
                    r for r in scope_rows if r["vote_class"] == vote_filter]
                total = len(subset)
                counts = Counter(
                    (r[f"{left}_coverage"], r[f"{right}_coverage"])
                    for r in subset)
                for from_cov in COVERAGES:
                    for to_cov in COVERAGES:
                        count = counts[(from_cov, to_cov)]
                        rows.append(blank_row(
                            TRANSITION_FIELDS, comparison_id=cid,
                            from_condition=left, to_condition=right,
                            scope_id=scope["scope_id"], vote_class=vote_filter,
                            from_coverage=from_cov, to_coverage=to_cov,
                            pairs=count, share_of_subset=ratio(count, total),
                        ))
            consistent = [r for r in scope_rows if r["vote_class"] == "consistent"]
            counts = Counter(
                (r[f"{left}_state"], r[f"{right}_state"]) for r in consistent)
            for from_state in STATES:
                for to_state in STATES:
                    count = counts[(from_state, to_state)]
                    consistent_rows.append(blank_row(
                        TRANSITION_CONSISTENT_FIELDS, comparison_id=cid,
                        from_condition=left, to_condition=right,
                        scope_id=scope["scope_id"], from_state=from_state,
                        to_state=to_state, pairs=count,
                        share_of_scope_consistent=ratio(count, len(consistent)),
                    ))
    return rows, consistent_rows


def build_contrasts(family_summary, coverage_summary, pair_wide):
    family_index = {(r["condition"], r["scope_id"], r["family"]): r
                    for r in family_summary}
    coverage_index = {(r["condition"], r["scope_id"], r["vote_class"]): r
                      for r in coverage_summary}
    family_rows = []
    coverage_rows = []
    for comparison in COMPARISONS:
        cid = comparison["comparison_id"]
        left = comparison["from_condition"]
        right = comparison["to_condition"]
        for scope in SCOPES:
            scope_id = scope["scope_id"]
            groups = scope["groups"]
            for family in NAMES:
                a = family_index[(left, scope_id, family)]
                b = family_index[(right, scope_id, family)]
                family_rows.append(blank_row(
                    CONTRAST_FAMILY_FIELDS, comparison_id=cid,
                    from_condition=left, to_condition=right,
                    scope_id=scope_id, scope_kind=scope["scope_kind"],
                    family=family,
                    from_predictions=a["predictions"], to_predictions=b["predictions"],
                    delta_predictions=int(b["predictions"]) - int(a["predictions"]),
                    from_tp=a["tp"], to_tp=b["tp"],
                    delta_tp=int(b["tp"]) - int(a["tp"]),
                    from_fp=a["fp"], to_fp=b["fp"],
                    delta_fp=int(b["fp"]) - int(a["fp"]),
                    from_fn=a["fn"], to_fn=b["fn"],
                    delta_fn=int(b["fn"]) - int(a["fn"]),
                    from_precision=a["precision"], to_precision=b["precision"],
                    from_recall=a["recall"], to_recall=b["recall"],
                    from_f1=a["f1"], to_f1=b["f1"],
                    delta_f1=round(float(b["f1"]) - float(a["f1"]), 9),
                ))
            for vote_filter in VOTE_FILTERS:
                a = coverage_index[(left, scope_id, vote_filter)]
                b = coverage_index[(right, scope_id, vote_filter)]
                subset = [r for r in pair_wide if r["group_id"] in groups
                          and (vote_filter == "all"
                               or r["vote_class"] == vote_filter)]
                changed = sum(
                    1 for r in subset
                    if r[f"{left}_state"] != r[f"{right}_state"])
                def delta(field):
                    av, bv = a[field], b[field]
                    if av == "" or bv == "":
                        return ""
                    return int(bv) - int(av)
                coverage_rows.append(blank_row(
                    CONTRAST_COVERAGE_FIELDS, comparison_id=cid,
                    from_condition=left, to_condition=right,
                    scope_id=scope_id, vote_class=vote_filter,
                    pairs=a["pairs"],
                    from_both=a["both_detected"], to_both=b["both_detected"],
                    delta_both=delta("both_detected"),
                    from_only_one=a["only_one"], to_only_one=b["only_one"],
                    delta_only_one=delta("only_one"),
                    from_only_one_selected=a["only_one_selected"],
                    to_only_one_selected=b["only_one_selected"],
                    delta_only_one_selected=delta("only_one_selected"),
                    from_only_one_background=a["only_one_background"],
                    to_only_one_background=b["only_one_background"],
                    delta_only_one_background=delta("only_one_background"),
                    from_none=a["none_detected"], to_none=b["none_detected"],
                    delta_none=delta("none_detected"),
                    state_changed_pairs=changed,
                ))
    return family_rows, coverage_rows


def build_examples(pair_wide, stats, baseline):
    by_key = {(r["group_id"], str(r["measure"]), r["fraction"],
               r["family_a"], r["family_b"]): r for r in pair_wide}

    def example_row(kind, note, row):
        values = dict(
            example_kind=kind, note=note,
            **{f: row[f] for f in (
                "group_id", "group_size", "measure", "fraction", "frame_offset",
                "time_ms", "family_a", "family_b", "vote_class", "votes_a",
                "votes_b", "selected_family", "chart_directions")},
        )
        for cid in CONDITION_IDS:
            for suffix in STATE_SUFFIXES:
                values[f"{cid}_{suffix}"] = row[f"{cid}_{suffix}"]
        for comparison in COMPARISONS:
            cid = comparison["comparison_id"]
            values[f"{cid}_state_change"] = row[f"{cid}_state_change"]
        return blank_row(EXAMPLE_FIELDS, **values)

    examples = []
    target = by_key.get(("G6", "13", "3/8", "lead", "oh"))
    if target is None:
        raise ValueError("Missing G6 #013+3/8 lead/oh example")
    examples.append(example_row(
        "specific_example",
        "G6 #013+3/8 lead/oh: charts split 3 lead vs 2 oh (7KH both playable); "
        "shown across all six feature conditions", target))

    rules = (
        ("fail_stereo_only_background",
         "consistent pair with orig_orig (Study 34 stereo) detecting background only",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_orig_state"] == "only_background"),
        ("fail_stereo_none",
         "consistent pair with orig_orig (Study 34 stereo) detecting neither family",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_orig_coverage"] == "none"),
        ("fail_stereo_both_to_mono_none",
         "consistent pair with orig_orig both and down_zero (Study 34 mono) none",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_orig_coverage"] == "both"
         and r["down_zero_coverage"] == "none"),
        ("fail_mono_only_selected_background_loss",
         "consistent pair with down_zero only selected (background lost)",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_orig_state"] == "both"
         and r["down_zero_state"] == "only_selected"),
        ("fail_stereo_both_to_mono_only_background",
         "consistent pair with orig_orig both and down_zero only background",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_orig_state"] == "both"
         and r["down_zero_state"] == "only_background"),
        ("fail_background_to_selected_shift",
         "consistent pair shifting from orig_orig background-only to down_zero selected-only",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_orig_state"] == "only_background"
         and r["down_zero_state"] == "only_selected"),
    )
    selected = []
    for kind, note, predicate in rules:
        for row in pair_wide:
            if row["group_id"] == "G1":
                continue
            if predicate(row):
                examples.append(example_row(kind, note, row))
                selected.append((kind, row["group_id"], row["measure"],
                                 row["fraction"], row["family_a"], row["family_b"]))
                break
        else:
            raise ValueError(f"No example found for {kind}")

    # Confirm the six endpoint failure examples match Study 34's deterministic
    # selection (rows 2..7); the new conditions are additional columns only.
    base_examples = baseline["examples.csv"]
    base_failures = [r for r in base_examples if r["example_kind"] != "specific_example"]
    base_keys = [(r["example_kind"], r["group_id"], r["measure"], r["fraction"],
                  r["family_a"], r["family_b"]) for r in base_failures]
    if selected != base_keys:
        raise ValueError("Failure example selection differs from Study 34")

    for comparison in COMPARISONS:
        cid = comparison["comparison_id"]
        if comparison["kind"] != "adjacent":
            continue
        for row in pair_wide:
            if row[f"{cid}_state_change"].split("->")[0] != row[f"{cid}_state_change"].split("->")[1]:
                examples.append(example_row(
                    f"{cid}_first_change",
                    f"first per-pair state change for {comparison['label_zh']} in "
                    "deterministic pair order", row))
                break
        else:
            raise ValueError(f"No per-pair change found for {cid}")

    # Detailed predictions within +/-100 ms of G6 #013+3/8 across all conditions.
    target_offset = int(target["frame_offset"])
    example_predictions = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for time_ms, family, score in stats[cid]["G6"]["detections"]:
            delta_units = time_ms * MS_UNITS - target_offset * 10
            if abs(delta_units) <= 100 * MS_UNITS:
                hit = stats[cid]["G6"]["prediction_lookup"].get(family, {}).get(time_ms)
                example_predictions.append(blank_row(
                    EXAMPLE_PREDICTION_FIELDS, condition=cid, time_ms=time_ms,
                    family=family, score=f"{score:.6f}",
                    deviation_from_target_ms=round(delta_units / MS_UNITS, 6),
                    abs_deviation_from_target_ms=round(abs(delta_units) / MS_UNITS, 6),
                    target_pair_family=int(family in ("lead", "oh")),
                    matched_reference_frame_offset="" if hit is None else hit[0],
                ))
    order = {cid: i for i, cid in enumerate(CONDITION_IDS)}
    example_predictions.sort(key=lambda r: (
        order[r["condition"]], r["time_ms"], NAMES.index(r["family"])))
    return examples, example_predictions


def compute(archive):
    archive = mc.verify_archive(archive)
    if cc.WINDOW_FRAMES != 96 * listening.RATE or cc.WINDOW_FRAMES != 56 * cc.BAR:
        raise ValueError("Unexpected study window")
    baseline = load_study34_baseline()
    model = load_model(DEFAULT_MODEL)
    charts = cc.load_charts(archive)
    groups = cc.group_charts(charts, cc.CHART_ORDER)
    if {g["group_id"]: g["charts"] for g in groups} != EXPECTED_GROUPS:
        raise ValueError("Unexpected Study 29 groups")
    if tuple(g["group_id"] for g in groups) != GROUP_ORDER:
        raise ValueError("Unexpected group order")
    pairs34 = collect_pairs_and_check_baseline(
        charts, groups, baseline["pairs.csv"])
    pcm34 = {r["group_id"]: r for r in baseline["pcm_hashes.csv"]}
    frame_charts, sounds = listening.load_archive(archive)
    center = np.asarray(model["center"])
    weights = np.asarray(model["weights"])
    shifts = center_to_zero_shift(center, weights)
    identity_error = {"orig": np.zeros(len(NAMES)), "down": np.zeros(len(NAMES))}

    stats = {cid: {} for cid in CONDITION_IDS}
    pcm_rows = []
    gate_by = {}
    for group in groups:
        gid = group["group_id"]
        rep = group["charts"][0]
        fresh_refs = mc.reference_onsets(charts[rep])
        base_refs = reference_dict_from_study34(baseline["matched_onsets.csv"], gid)
        if fresh_refs != base_refs:
            raise ValueError(f"Study 34 references mismatch: {gid}")
        frame_events = frame_charts[rep]
        if (not frame_events or min(t for t, _, _ in frame_events) < cc.FRAME_START
                or max(t for t, _, _ in frame_events) >= cc.FRAME_END):
            raise ValueError(f"Events outside 96 s window: {rep}")
        mix = listening.render(frame_events, sounds, cc.FRAME_END)
        window = np.ascontiguousarray(
            mix[cc.FRAME_START:cc.FRAME_END], dtype="<f8")
        if window.shape != (cc.WINDOW_FRAMES, 2):
            raise ValueError("Unexpected PCM shape")
        digest = sha256_bytes(window.tobytes())
        expected_hash = mc.EXPECTED_PCM_SHA256[gid]
        if digest != expected_hash or digest != pcm34[gid]["pcm_sha256"]:
            raise ValueError(f"PCM differs from Study 29/34: {gid}")
        pcm_rows.append(blank_row(
            PCM_FIELDS, group_id=gid, group_size=group["size"],
            representative_chart=rep, charts="|".join(group["charts"]),
            frame_start=cc.FRAME_START, frame_end=cc.FRAME_END,
            frames=cc.WINDOW_FRAMES, duration_seconds=96,
            pcm_dtype="little-endian float64", pcm_sha256=digest,
            study29_sha256=expected_hash,
            study34_sha256=pcm34[gid]["pcm_sha256"],
            matches_study29=1, matches_study34=1,
        ))

        mono = np.ascontiguousarray(mc.mono_downmix(window), dtype="<f8")
        x_orig = voice_audio.features(window, listening.RATE)
        x_down = voice_audio.features(mono, listening.RATE)
        expected_shape = (9600, FEATURE_DIM)
        if x_orig.shape != expected_shape or x_down.shape != expected_shape:
            raise ValueError("Unexpected feature shape")
        if not (np.isfinite(x_orig).all() and np.isfinite(x_down).all()):
            raise ValueError("Non-finite features")
        mask = side_column_mask()
        if np.any(x_down[:, mask] != 0.0):
            raise ValueError("Downmix features have nonzero Side")
        if not np.any(x_orig[:, mask] != 0.0):
            raise ValueError("Stereo features have zero Side")
        if not np.array_equal(
                build_condition_features(x_orig, x_down, center, "orig", "orig"),
                x_orig):
            raise ValueError("orig/orig assembly differs from stereo features")
        if not np.array_equal(
                build_condition_features(x_orig, x_down, center, "down", "zero"),
                x_down):
            raise ValueError("down/zero assembly differs from downmix features")

        for condition in CONDITIONS:
            cid = condition["condition_id"]
            x = build_condition_features(
                x_orig, x_down, center, condition["mid_source"],
                condition["side_source"])
            diagnostics = predict_with_diagnostics(x, model)
            rows = diagnostics["rows"]
            if cid == "orig_orig":
                direct = voice_audio.predict(window, listening.RATE, model)
                if rows != direct:
                    raise ValueError("orig/orig differs from voice_audio.predict(stereo)")
            if cid == "down_zero":
                direct = voice_audio.predict(mono, listening.RATE, model)
                if rows != direct:
                    raise ValueError("down/zero differs from voice_audio.predict(mono)")
            analysis = analyze_predictions(cid, gid, rows, fresh_refs)
            analysis["detections"] = rows
            stats[cid][gid] = analysis
            closure_ok = (
                diagnostics["threshold_candidates"] - diagnostics["hat_removed"]
                - diagnostics["nonempty_gate_removed"] == diagnostics["predictions"])
            if not closure_ok:
                raise AssertionError("Gate accounting closure failed")
            gate_by[(cid, gid)] = blank_row(
                GATE_FIELDS, condition=cid, group_id=gid,
                frames=len(x),
                empty_feature_frames=diagnostics["empty_feature_frames"],
                nonempty_feature_frames=len(x) - diagnostics["empty_feature_frames"],
                threshold_peak_candidates=diagnostics["threshold_candidates"],
                hat_removed=diagnostics["hat_removed"],
                nonempty_gate_removed=diagnostics["nonempty_gate_removed"],
                predictions=diagnostics["predictions"],
                hat_gate_available=diagnostics["hat_gate_available"],
                closure_ok=int(closure_ok),
            )
            del x

        for mid_name, mid_x in (("orig", x_orig), ("down", x_down)):
            x_center = build_condition_features(x_orig, x_down, center, mid_name, "center")
            x_zero = build_condition_features(x_orig, x_down, center, mid_name, "zero")
            diff = score_features(x_zero, model) - score_features(x_center, model)
            errors = np.max(np.abs(diff - shifts), axis=0)
            identity_error[mid_name] = np.maximum(identity_error[mid_name], errors)
            del x_center, x_zero, diff
        del window, mono, x_orig, x_down

    endpoint_predictions = compare_endpoint_predictions(stats, baseline)
    endpoint_family_rows = compare_endpoint_family_matching(stats, baseline)
    endpoint_onsets = compare_endpoint_onsets(stats, baseline)

    family_matching_rows = []
    onset_rows = []
    prediction_rows = []
    for cid in CONDITION_IDS:
        for gid in GROUP_ORDER:
            family_matching_rows.extend(stats[cid][gid]["family_rows"])
            onset_rows.extend(stats[cid][gid]["onset_rows"])
            prediction_rows.extend(stats[cid][gid]["prediction_rows"])

    pair_long, pair_wide, endpoint_pairs = build_pair_tables(pairs34, stats)
    family_summary = build_family_summary(family_matching_rows)
    coverage_summary = build_coverage_summary(pair_long)

    # Compare endpoint coverage summary rows with Study 34's 40-row snapshot.
    summary34 = baseline["mix_choice_coverage.csv"]
    index34 = {(r["scope_id"], r["input"], r["vote_class"]): r
               for r in summary34}
    snapshot_cells = 0
    for row in coverage_summary:
        cid = row["condition"]
        if cid not in INPUT34:
            continue
        base = index34[(row["scope_id"], INPUT34[cid], row["vote_class"])]
        fields = (
            "pairs", "both_detected", "only_one", "only_one_selected",
            "only_one_background", "none_detected", "both_rate", "only_one_rate",
            "only_one_selected_rate", "only_one_background_rate",
            "none_detected_rate",
        )
        for field in fields:
            if str(row[field]) != base[field]:
                raise ValueError(
                    f"Study 34 endpoint summary mismatch: {cid} {row['scope_id']} "
                    f"{row['vote_class']} {field}")
        snapshot_cells += 1

    transitions, consistent_transitions = build_transitions(pair_wide)
    contrast_family, contrast_coverage = build_contrasts(
        family_summary, coverage_summary, pair_wide)
    examples, example_predictions = build_examples(pair_wide, stats, baseline)
    main_rows = build_main_rows(family_summary, coverage_summary)

    max_error = np.maximum(identity_error["orig"], identity_error["down"])
    shift_rows = []
    for i, family in enumerate(NAMES):
        threshold = float(model["thresholds"][i])
        weighted = float(center_side_weighted_sum(center, weights)[i])
        shift = float(shifts[i])
        holds = int(max_error[i] <= IDENTITY_TOLERANCE)
        shift_rows.append(blank_row(
            SHIFT_FIELDS, family=family, threshold=f"{threshold:.12f}",
            center_side_weighted_sum=f"{weighted:.12f}",
            center_to_zero_constant_shift=f"{shift:.12f}",
            zero_to_center_constant_shift=f"{-shift:.12f}",
            shift_over_threshold=f"{shift / threshold:.9f}",
            checked_mid_sources=2, checked_groups=len(GROUP_ORDER),
            checked_frames_per_mid_source=len(GROUP_ORDER) * 9600,
            max_abs_identity_error_orig_mid=f"{float(identity_error['orig'][i]):.3e}",
            max_abs_identity_error_down_mid=f"{float(identity_error['down'][i]):.3e}",
            max_abs_identity_error=f"{float(max_error[i]):.3e}",
            identity_holds=holds,
        ))

    gate_rows = [gate_by[(cid, gid)] for cid in CONDITION_IDS for gid in GROUP_ORDER]
    condition_rows = [blank_row(CONDITION_FIELDS, **c) for c in CONDITIONS]
    layout_rows = feature_layout_rows(center)
    raw = {
        "conditions.csv": condition_rows,
        "feature_layout.csv": layout_rows,
        "pcm_hashes.csv": pcm_rows,
        "score_shift.csv": shift_rows,
        "gate_summary.csv": gate_rows,
        "family_matching.csv": family_matching_rows,
        "matched_onsets.csv": onset_rows,
        "predictions.csv": prediction_rows,
        "pairs.csv": pair_long,
        "pairs_wide.csv": pair_wide,
        "paired_transitions.csv": transitions,
        "paired_transitions_consistent_side.csv": consistent_transitions,
        "examples.csv": examples,
        "example_013_predictions.csv": example_predictions,
        "family_metrics.csv": family_summary,
        "coverage_summary.csv": coverage_summary,
        "contrasts_family.csv": contrast_family,
        "contrasts_coverage.csv": contrast_coverage,
    }
    if tuple(raw) != RAW_FILES:
        raise AssertionError("RAW_FILES order does not match built raw outputs")
    diagnostics = dict(
        endpoint_predictions=endpoint_predictions,
        endpoint_family_rows=endpoint_family_rows,
        endpoint_onsets=endpoint_onsets,
        endpoint_pairs=endpoint_pairs,
        endpoint_snapshot_cells=snapshot_cells,
        max_identity_error=float(max_error.max()),
        total_empty_feature_frames=sum(int(r["empty_feature_frames"]) for r in gate_rows),
        total_nonempty_gate_removed=sum(int(r["nonempty_gate_removed"]) for r in gate_rows),
    )
    return dict(summary_rows=main_rows, raw=raw, groups=list(GROUP_ORDER),
                diagnostics=diagnostics)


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
    raw = result["raw"]
    diag = result["diagnostics"]
    print("Groups rendered once each (96 s):", ", ".join(result["groups"]))
    for row in raw["pcm_hashes.csv"]:
        print(f"  {row['group_id']} ({row['group_size']} charts): "
              f"float64 PCM sha256 {row['pcm_sha256']} "
              f"matches Study29={row['matches_study29']} "
              f"matches Study34={row['matches_study34']}")
    print("Side center->zero constant score shifts:")
    for row in raw["score_shift.csv"]:
        print(f"  {row['family']}: shift={row['center_to_zero_constant_shift']} "
              f"threshold={row['threshold']} max_identity_error={row['max_abs_identity_error']}")
    print(f"Score identity max abs error across 6 groups/mid sources: "
          f"{diag['max_identity_error']:.3e}")
    print(f"Gate summary: empty_feature_frames={diag['total_empty_feature_frames']} "
          f"nonempty_gate_removed={diag['total_nonempty_gate_removed']} "
          f"(rows={len(raw['gate_summary.csv'])})")
    print(f"Study 34 endpoint alignment: predictions={diag['endpoint_predictions']} rows, "
          f"family_matching={diag['endpoint_family_rows']} rows, "
          f"matched_onsets={diag['endpoint_onsets']} rows, "
          f"pairs={diag['endpoint_pairs']} rows, "
          f"summary_cells={diag['endpoint_snapshot_cells']} rows")
    family_rows = raw["family_metrics.csv"]
    coverage_rows = raw["coverage_summary.csv"]
    print("G6+G2 micro family metrics and all/consistent pair coverage by condition:")
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        fam = [r for r in family_rows
               if r["condition"] == cid and r["scope_id"] == "G6+G2"]
        preds = sum(int(r["predictions"]) for r in fam)
        tp = sum(int(r["tp"]) for r in fam)
        fp = sum(int(r["fp"]) for r in fam)
        fn = sum(int(r["fn"]) for r in fam)
        micro_p = ratio(tp, preds)
        micro_r = ratio(tp, tp + fn)
        micro_f1 = ratio(2 * tp, 2 * tp + fp + fn)
        cov_all = next(r for r in coverage_rows
                       if r["condition"] == cid and r["scope_id"] == "G6+G2"
                       and r["vote_class"] == "all")
        cov_cons = next(r for r in coverage_rows
                        if r["condition"] == cid and r["scope_id"] == "G6+G2"
                        and r["vote_class"] == "consistent")
        print(f"  {cid}: preds={preds} tp={tp} fp={fp} fn={fn} "
              f"P={micro_p} R={micro_r} F1={micro_f1} | all pairs={cov_all['pairs']} "
              f"both={cov_all['both_detected']} only_one={cov_all['only_one']} "
              f"none={cov_all['none_detected']} | consistent both={cov_cons['both_detected']} "
              f"only_selected={cov_cons['only_one_selected']} "
              f"only_background={cov_cons['only_one_background']} "
              f"none={cov_cons['none_detected']}")


# Pinned baselines filled from the verified Study 35 build; check() stays
# independent of the raw archive and rejects tampered summary snapshots.
EXPECTED_FAMILY_G6G2 = {
    "orig_orig": {
        "bass": (166, 145, 21, 30),
        "piano": (533, 317, 216, 88),
        "lead": (586, 566, 20, 10),
        "kick": (305, 286, 19, 1),
        "snare": (215, 129, 86, 0),
        "oh": (383, 313, 70, 6),
        "ch": (794, 626, 168, 394),
    },
    "orig_center": {
        "bass": (66, 64, 2, 111),
        "piano": (675, 275, 400, 130),
        "lead": (9, 9, 0, 567),
        "kick": (305, 287, 18, 0),
        "snare": (298, 129, 169, 0),
        "oh": (68, 68, 0, 251),
        "ch": (11, 11, 0, 1009),
    },
    "orig_zero": {
        "bass": (50, 50, 0, 125),
        "piano": (801, 314, 487, 91),
        "lead": (5, 5, 0, 571),
        "kick": (504, 287, 217, 0),
        "snare": (360, 129, 231, 0),
        "oh": (48, 48, 0, 271),
        "ch": (0, 0, 0, 1020),
    },
    "down_orig": {
        "bass": (168, 146, 22, 29),
        "piano": (536, 317, 219, 88),
        "lead": (587, 566, 21, 10),
        "kick": (306, 286, 20, 1),
        "snare": (220, 129, 91, 0),
        "oh": (383, 313, 70, 6),
        "ch": (788, 621, 167, 399),
    },
    "down_center": {
        "bass": (68, 66, 2, 109),
        "piano": (682, 277, 405, 128),
        "lead": (9, 9, 0, 567),
        "kick": (306, 287, 19, 0),
        "snare": (302, 129, 173, 0),
        "oh": (69, 69, 0, 250),
        "ch": (11, 11, 0, 1009),
    },
    "down_zero": {
        "bass": (51, 51, 0, 124),
        "piano": (804, 315, 489, 90),
        "lead": (6, 6, 0, 570),
        "kick": (508, 287, 221, 0),
        "snare": (368, 129, 239, 0),
        "oh": (50, 50, 0, 269),
        "ch": (0, 0, 0, 1020),
    },
}
EXPECTED_CONSISTENT_COVERAGE = {
    "orig_orig": {
        "G6": (586, 204, 143, 61, 29),
        "G2": (675, 350, 307, 43, 49),
        "G1": (547, 331, 297, 34, 47),
        "G6+G2": (1261, 554, 450, 104, 78),
    },
    "orig_center": {
        "G6": (123, 435, 422, 13, 261),
        "G2": (108, 488, 460, 28, 478),
        "G1": (55, 437, 429, 8, 433),
        "G6+G2": (231, 923, 882, 41, 739),
    },
    "orig_zero": {
        "G6": (112, 461, 457, 4, 246),
        "G2": (91, 521, 499, 22, 462),
        "G1": (42, 471, 467, 4, 412),
        "G6+G2": (203, 982, 956, 26, 708),
    },
    "down_orig": {
        "G6": (581, 209, 148, 61, 29),
        "G2": (674, 352, 308, 44, 48),
        "G1": (546, 333, 298, 35, 46),
        "G6+G2": (1255, 561, 456, 105, 77),
    },
    "down_center": {
        "G6": (127, 432, 420, 12, 260),
        "G2": (109, 488, 461, 27, 477),
        "G1": (55, 438, 430, 8, 432),
        "G6+G2": (236, 920, 881, 39, 737),
    },
    "down_zero": {
        "G6": (115, 458, 454, 4, 246),
        "G2": (93, 521, 499, 22, 460),
        "G1": (45, 468, 464, 4, 412),
        "G6+G2": (208, 979, 953, 26, 706),
    },
}
EXPECTED_COVERAGE_ALL = {
    "orig_orig": {
        "G6": (819, 258, 37),
        "G2": (925, 394, 53),
        "G1": (925, 391, 53),
        "G6+G2": (1744, 652, 90),
    },
    "orig_center": {
        "G6": (155, 551, 408),
        "G2": (161, 625, 586),
        "G1": (161, 625, 583),
        "G6+G2": (316, 1176, 994),
    },
    "orig_zero": {
        "G6": (140, 564, 410),
        "G2": (150, 652, 570),
        "G1": (150, 652, 567),
        "G6+G2": (290, 1216, 980),
    },
    "down_orig": {
        "G6": (814, 263, 37),
        "G2": (925, 395, 52),
        "G1": (925, 392, 52),
        "G6+G2": (1739, 658, 89),
    },
    "down_center": {
        "G6": (159, 554, 401),
        "G2": (162, 625, 585),
        "G1": (162, 625, 582),
        "G6+G2": (321, 1179, 986),
    },
    "down_zero": {
        "G6": (143, 564, 407),
        "G2": (153, 651, 568),
        "G1": (153, 651, 565),
        "G6+G2": (296, 1215, 975),
    },
}


def expected_main_keys():
    keys = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            for family in NAMES:
                keys.append(("family", cid, scope["scope_id"], family, ""))
        for scope in SCOPES:
            for vote_filter in VOTE_FILTERS:
                keys.append(("coverage", cid, scope["scope_id"], "", vote_filter))
    return keys


def check(root=DATA):
    root = Path(root)

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def rate_ok(cell, numerator, denominator):
        if denominator == 0:
            return cell == ""
        return cell != "" and float(cell) == round(numerator / denominator, 9)

    rows = read_csv(SNAPSHOT, root)
    require(len(rows) == 264, "main rows: 6 conditions x (4 scopes x 7 families + 4 scopes x 4 vote classes)")
    require(tuple(rows[0].keys()) == MAIN_FIELDS, "main columns")
    observed_keys = [
        (r["row_type"], r["condition"], r["scope_id"], r["family"], r["vote_class"])
        for r in rows
    ]
    require(observed_keys == expected_main_keys(), "main row order/keys")
    indexed = {(r["row_type"], r["condition"], r["scope_id"], r["family"],
                r["vote_class"]): r for r in rows}
    chart_strings = {}
    for scope in SCOPES:
        charts = []
        for gid in scope["groups"]:
            charts.extend(EXPECTED_GROUPS[gid])
        chart_strings[scope["scope_id"]] = (
            "+".join(scope["groups"]), len(charts), "|".join(charts))
    for row in rows:
        cid = row["condition"]
        meta = CONDITION_BY_ID[cid]
        require(row["condition_order"] == str(meta["condition_order"]), "condition order")
        require(row["label_zh"] == meta["label_zh"], "condition label")
        require(row["mid_source"] == meta["mid_source"], "mid source")
        require(row["side_source"] == meta["side_source"], "side source")
        groups_included, chart_count, charts = chart_strings[row["scope_id"]]
        require(row["scope_kind"] == ("summary" if row["scope_id"] == "G6+G2" else "group"),
                "scope kind")
        require(row["groups_included"] == groups_included, "groups included")
        require(row["chart_count"] == str(chart_count), "chart count")
        require(row["charts"] == charts, "charts")
        if row["row_type"] == "family":
            require(row["vote_class"] == "" and row["pairs"] == ""
                    and row["both_detected"] == "" and row["only_one"] == ""
                    and row["only_one_selected"] == "" and row["only_one_background"] == ""
                    and row["none_detected"] == "" and row["both_rate"] == ""
                    and row["only_one_rate"] == "" and row["only_one_selected_rate"] == ""
                    and row["only_one_background_rate"] == ""
                    and row["none_detected_rate"] == "", "family row coverage cells blank")
            refs = int(row["reference_onsets"])
            ref_play = int(row["reference_playable_onsets"])
            ref_bg = int(row["reference_background_onsets"])
            preds = int(row["predictions"])
            tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
            require(min(refs, ref_play, ref_bg, preds, tp, fp, fn) >= 0, "negative family count")
            require(refs == ref_play + ref_bg, "reference split closure")
            require(refs == tp + fn, "FN closure: references = TP + FN")
            require(preds == tp + fp, "FP closure: predictions = TP + FP")
            require(rate_ok(row["precision"], tp, preds), "precision")
            require(rate_ok(row["recall"], tp, refs), "recall")
            require(rate_ok(row["f1"], 2 * tp, 2 * tp + fp + fn), "f1")
        elif row["row_type"] == "coverage":
            require(row["family"] == "" and row["reference_onsets"] == ""
                    and row["reference_playable_onsets"] == ""
                    and row["reference_background_onsets"] == ""
                    and row["predictions"] == "" and row["tp"] == ""
                    and row["fp"] == "" and row["fn"] == ""
                    and row["precision"] == "" and row["recall"] == ""
                    and row["f1"] == "", "coverage row family cells blank")
            pairs = int(row["pairs"])
            both = int(row["both_detected"])
            only_one = int(row["only_one"])
            none = int(row["none_detected"])
            require(min(pairs, both, only_one, none) >= 0, "negative coverage count")
            require(both + only_one + none == pairs, "coverage denominator closure")
            require(rate_ok(row["both_rate"], both, pairs), "both rate")
            require(rate_ok(row["only_one_rate"], only_one, pairs), "only_one rate")
            require(rate_ok(row["none_detected_rate"], none, pairs), "none rate")
            if row["vote_class"] == "consistent":
                require(row["only_one_selected"] != ""
                        and row["only_one_background"] != "",
                        "consistent split present")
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
        else:
            raise ValueError(f"Unknown row_type: {row['row_type']}")

    # Per condition and scope: all = consistent + conflict + no_vote, and
    # G6+G2 = G6 + G2 for counts; family metrics close across scopes too.
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            scope_id = scope["scope_id"]
            all_row = indexed[("coverage", cid, scope_id, "", "all")]
            class_rows = [indexed[("coverage", cid, scope_id, "", vc)]
                          for vc in VOTE_CLASSES]
            for field in ("pairs", "both_detected", "only_one", "none_detected"):
                require(int(all_row[field]) == sum(int(r[field]) for r in class_rows),
                        f"vote-class closure {cid} {scope_id} {field}")
            require(all_row["only_one_selected"] == ""
                    and all_row["only_one_background"] == "", "all row split blank")
            consistent = indexed[("coverage", cid, scope_id, "", "consistent")]
            require(int(consistent["only_one_selected"])
                    + int(consistent["only_one_background"])
                    == int(consistent["only_one"]),
                    "consistent split closure across rows")
        for vote_filter in VOTE_FILTERS:
            combined = indexed[("coverage", cid, "G6+G2", "", vote_filter)]
            g6 = indexed[("coverage", cid, "G6", "", vote_filter)]
            g2 = indexed[("coverage", cid, "G2", "", vote_filter)]
            for field in ("pairs", "both_detected", "only_one", "none_detected"):
                require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                        f"G6+G2 coverage closure {cid} {vote_filter} {field}")
        for family in NAMES:
            combined = indexed[("family", cid, "G6+G2", family, "")]
            g6 = indexed[("family", cid, "G6", family, "")]
            g2 = indexed[("family", cid, "G2", family, "")]
            for field in ("reference_onsets", "reference_playable_onsets",
                          "reference_background_onsets", "predictions", "tp", "fp", "fn"):
                require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                        f"G6+G2 family closure {cid} {family} {field}")

    # Pinned group/vote denominators (same family-pair counts as Study 34).
    expected_pairs = {"G6": 1114, "G2": 1372, "G1": 1369, "G6+G2": 2486}
    expected_votes = {
        "G6": {"consistent": 819, "conflict": 53, "no_vote": 242},
        "G2": {"consistent": 1074, "conflict": 0, "no_vote": 298},
        "G1": {"consistent": 925, "conflict": 0, "no_vote": 444},
        "G6+G2": {"consistent": 1893, "conflict": 53, "no_vote": 540},
    }
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            scope_id = scope["scope_id"]
            for vote_filter in VOTE_FILTERS:
                expected = (expected_pairs[scope_id] if vote_filter == "all"
                            else expected_votes[scope_id][vote_filter])
                row = indexed[("coverage", cid, scope_id, "", vote_filter)]
                require(int(row["pairs"]) == expected,
                        f"pinned pair count {cid} {scope_id} {vote_filter}")

    if not EXPECTED_FAMILY_G6G2 or not EXPECTED_CONSISTENT_COVERAGE or not EXPECTED_COVERAGE_ALL:
        raise ValueError("Pinned Study 35 baselines not initialized")
    for cid in CONDITION_IDS:
        for family in NAMES:
            row = indexed[("family", cid, "G6+G2", family, "")]
            expected = EXPECTED_FAMILY_G6G2[cid][family]
            actual = (int(row["predictions"]), int(row["tp"]), int(row["fp"]), int(row["fn"]))
            require(actual == expected,
                    f"pinned G6+G2 family metrics {cid} {family}")
        for scope in SCOPES:
            row = indexed[("coverage", cid, scope["scope_id"], "", "consistent")]
            expected = EXPECTED_CONSISTENT_COVERAGE[cid][scope["scope_id"]]
            actual = (int(row["both_detected"]), int(row["only_one"]),
                      int(row["only_one_selected"]), int(row["only_one_background"]),
                      int(row["none_detected"]))
            require(actual == expected,
                    f"pinned consistent coverage {cid} {scope['scope_id']}")
            all_row = indexed[("coverage", cid, scope["scope_id"], "", "all")]
            expected_all = EXPECTED_COVERAGE_ALL[cid][scope["scope_id"]]
            actual_all = (int(all_row["both_detected"]), int(all_row["only_one"]),
                          int(all_row["none_detected"]))
            require(actual_all == expected_all,
                    f"pinned all coverage {cid} {scope['scope_id']}")

    print("Family FP closure predictions=TP+FP and FN closure references=TP+FN: OK")
    print("Coverage closure both+only_one+none=pairs: OK")
    print("Vote-class closure all=consistent+conflict+no_vote: OK")
    print("Consistent only_one=only_selected+only_background: OK")
    print("Scope closure G6+G2=G6+G2: OK")
    print("Pinned Study 35 baselines and closure checks: OK")
    print("OK - side ablation: 6 conditions, 4 scopes, 3855 unique pairs, "
          "PCM hashes match Study 29/34")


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
