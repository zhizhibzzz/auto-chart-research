"""Study 37: fixed-width near-mono sweep and exact-equality routing boundary.

Reuses the Study 34/35/36 96 s windows, references, matching and unique pairs.
The frozen orig model (local/voices.npz) and Study 36 mono/joint models are
evaluated unchanged (no training, no threshold selection) on float64 inputs
M +/- w*S with M=(L+R)/2, S=(L-R)/2 for fixed widths
w = 0, 1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 1.  w=0 is Study 34's left/right
mean downmix; w=1 uses the original PCM directly; other widths are neither
clipped nor normalised.  A single-sample control adds 1e-12 to the first
right-channel sample of the 34 downmix.  Study 36's exact-equality routing
rule (mono only when channels are sample-by-sample identical, else orig)
reuses the selected model's predictions.  Prediction keys (time_ms, family)
are compared with each model's own downmix (w=0) keys; failure examples are
retained.  Synthetic widths are not a natural-audio distribution.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import choice_conflicts as cc
import listening
import mix_choice_coverage as mc
import paired_voice_fit as pf
import side_ablation as sa
import voice_audio
from reproduce import read_csv, write_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROJECT = ROOT.parent
DEFAULT_MODEL = PROJECT / "local" / "voices.npz"
AUDIT_ROOT = PROJECT / "local" / "voice-width-37"
STUDY34_ROOT = PROJECT / "local" / "mix-choice-34"
STUDY35_ROOT = PROJECT / "local" / "side-ablation-35"
STUDY36_ROOT = PROJECT / "local" / "paired-voice-36"
STUDY36_MODELS = STUDY36_ROOT / "models"
STUDY36_RAW = STUDY36_ROOT / "build" / "raw"
SNAPSHOT = "voice_width.csv"

STUDY35_SHA256 = "497c420b4f668536270c48f76ba742a40e44d007c667b6742b3a15f3b8e71d7c"
STUDY36_SHA256 = "b4ba74d523b788b55dd345468ffbf6514d2eec402f6c7f820b098b4d59d23e35"
MODEL_PATHS = {
    "orig": DEFAULT_MODEL,
    "mono": STUDY36_MODELS / "mono.npz",
    "joint": STUDY36_MODELS / "joint.npz",
}
MODEL_SHA256 = {
    "orig": mc.MODEL_SHA256,
    "mono": "6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5",
    "joint": "b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26",
}
MODEL_LABELS = {"orig": "原模型", "mono": "单声道专用", "joint": "配对联合"}
MODEL_IDS = ("orig", "mono", "joint")
COMPARISON_MODELS = ("orig", "mono", "joint", "routed")
NAMES = tuple(voice_audio.NAMES)
GROUP_ORDER = ("G6", "G2", "G1")
EXPECTED_GROUPS = mc.EXPECTED_GROUPS
SCOPES = sa.SCOPES
VOTE_CLASSES = ("consistent", "conflict", "no_vote")
VOTE_FILTERS = ("all",) + VOTE_CLASSES
COVERAGES = ("both", "only_one", "none")
STATES = ("both", "only_selected", "only_background", "none")
STATE_SUFFIXES = sa.STATE_SUFFIXES
FEATURE_DIM = sa.FEATURE_DIM

WIDTH_VALUES = (0.0, 1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 1.0)
WIDTH_TEXT = ("0", "1e-6", "0.01", "0.1", "0.25", "0.5", "0.75", "1")
PERTURB_DELTA = 1e-12
EPSILON_TOLERANCE = 1e-12
INPUT_LABELS = {
    "w0": "w=0（34 下混）",
    "w1": "w=1（原立体声 PCM）",
    "perturb": "单样本扰动 +1e-12",
}


def _build_input_specs():
    specs = []
    for width, text in zip(WIDTH_VALUES, WIDTH_TEXT):
        input_id = "w" + text
        label = INPUT_LABELS.get(input_id, "w=" + text)
        specs.append(dict(
            input_id=input_id, input_order=len(specs) + 1, width=width,
            width_text=text, input_kind="width", label_zh=label,
        ))
    specs.append(dict(
        input_id="perturb", input_order=len(specs) + 1, width=0.0,
        width_text="0", input_kind="perturb",
        label_zh=INPUT_LABELS["perturb"],
    ))
    return tuple(specs)


INPUT_SPECS = _build_input_specs()
INPUT_BY_ID = {spec["input_id"]: spec for spec in INPUT_SPECS}
INPUT_IDS = tuple(spec["input_id"] for spec in INPUT_SPECS)
EXPECTED_ROUTE = {iid: ("mono" if iid == "w0" else "orig") for iid in INPUT_IDS}


def _condition_defs(selected_by_input):
    conditions = []
    order = 0
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        for model_id in MODEL_IDS:
            order += 1
            conditions.append(dict(
                condition_id=f"{model_id}_{input_id}",
                condition_order=order,
                label_zh=f"{MODEL_LABELS[model_id]}·{spec['label_zh']}",
                condition_kind="direct",
                model_id=model_id,
                input_id=input_id,
                width=spec["width_text"],
                input_kind=spec["input_kind"],
                route_mode="direct",
                source_condition="",
            ))
        order += 1
        selected = selected_by_input[input_id]
        conditions.append(dict(
            condition_id=f"routed_{input_id}",
            condition_order=order,
            label_zh=f"精确路由·{spec['label_zh']}",
            condition_kind="routed",
            model_id=selected,
            input_id=input_id,
            width=spec["width_text"],
            input_kind=spec["input_kind"],
            route_mode="exact_equal_mono_else_orig",
            source_condition=f"{selected}_{input_id}",
        ))
    return tuple(conditions)


CONDITION_DEFS = _condition_defs(EXPECTED_ROUTE)
CONDITION_BY_ID = {row["condition_id"]: row for row in CONDITION_DEFS}
DIRECT_CONDITIONS = tuple(
    row for row in CONDITION_DEFS if row["condition_kind"] == "direct")
ROUTED_CONDITIONS = tuple(
    row for row in CONDITION_DEFS if row["condition_kind"] == "routed")
DIRECT_CONDITION_IDS = tuple(row["condition_id"] for row in DIRECT_CONDITIONS)
ROUTED_SOURCE = {
    row["condition_id"]: row["source_condition"] for row in ROUTED_CONDITIONS}

# Study 36 endpoints mapped to this study's width-0 / width-1 condition ids.
ENDPOINT36_MAP = {
    "orig_w1": "orig_stereo",
    "mono_w1": "mono_stereo",
    "joint_w1": "joint_stereo",
    "orig_w0": "orig_mono",
    "mono_w0": "mono_mono",
    "joint_w0": "joint_mono",
    "routed_w1": "routed_stereo",
    "routed_w0": "routed_mono",
}
ENDPOINT36_DIRECT = {
    key: value for key, value in ENDPOINT36_MAP.items()
    if not key.startswith("routed_")}

CONDITION_META_FIELDS = (
    "condition_id", "condition_order", "label_zh", "model_id", "input_id",
    "width", "input_kind", "route_mode", "source_condition",
)
SCOPE_FIELDS = (
    "scope_id", "scope_kind", "groups_included", "chart_count", "charts",
)
METRIC_FIELDS = (
    "reference_onsets", "reference_playable_onsets", "reference_background_onsets",
    "predictions", "tp", "fp", "fn", "precision", "recall", "f1",
)
COVERAGE_FIELDS = (
    "pairs", "both_detected", "only_one", "only_one_selected",
    "only_one_background", "none_detected", "both_rate", "only_one_rate",
    "only_one_selected_rate", "only_one_background_rate", "none_detected_rate",
)
PRED_DIFF_FIELDS = (
    "comparison_model", "base_condition", "input_condition", "base_keys",
    "input_keys", "common_keys", "added_keys", "removed_keys",
    "identical_key_set", "max_abs_score_diff",
)
ROUTING_FIELDS = (
    "selected_model", "routed_condition", "groups_agree", "identical_channels",
    "mismatched_samples", "max_abs_channel_diff",
)
MAIN_FIELDS = (
    "row_type", *CONDITION_META_FIELDS, *SCOPE_FIELDS, "family", "vote_class",
    *METRIC_FIELDS, *COVERAGE_FIELDS, *PRED_DIFF_FIELDS, *ROUTING_FIELDS,
)

CONDITION_FIELDS = (
    "condition_id", "condition_order", "label_zh", "condition_kind", "model_id",
    "input_id", "input_order", "width", "input_kind", "route_mode",
    "source_condition",
)
MODEL_FIELDS = (
    "model_id", "label_zh", "model_path", "model_file_bytes", "model_file_sha256",
    "weights_sha256", "center_sha256", "bias_sha256", "thresholds_sha256",
    "thresholds", "frozen_note",
)
PCM_FIELDS = sa.PCM_FIELDS
INPUT_FIELDS = (
    "group_id", "input_id", "input_order", "width", "input_kind", "frames",
    "pcm_sha256", "side_mid_rms_ratio", "nominal_side_mid_ratio",
    "max_abs_mid_error", "max_abs_side_error", "max_abs_channel_diff",
    "peak_abs_input", "perturb_changed_samples", "max_abs_sample_change",
    "first_right_sample_delta", "changed_sample_location",
    "identical_channels", "mismatched_samples", "selected_model",
    "routed_condition", "source_condition", "route_rule",
)
GATE_FIELDS = sa.GATE_FIELDS
FAMILY_MATCH_FIELDS = sa.FAMILY_MATCH_FIELDS
ONSET_FIELDS = sa.ONSET_FIELDS
PREDICTION_FIELDS = sa.PREDICTION_FIELDS
PAIR_LONG_FIELDS = sa.PAIR_LONG_FIELDS
FAMILY_SUMMARY_FIELDS = (
    *CONDITION_META_FIELDS, *SCOPE_FIELDS, "family", *METRIC_FIELDS,
)
MICRO_FIELDS = (*CONDITION_META_FIELDS, *SCOPE_FIELDS, *METRIC_FIELDS)
COVERAGE_SUMMARY_FIELDS = (
    *CONDITION_META_FIELDS, *SCOPE_FIELDS, "vote_class", *COVERAGE_FIELDS,
)
PRED_DIFF_RAW_FIELDS = (
    "comparison_model", "input_id", "input_order", "width", "input_kind",
    "group_id", "base_condition", "input_condition", "base_keys", "input_keys",
    "common_keys", "added_keys", "removed_keys", "identical_key_set",
    "max_abs_score_diff",
)
STABILITY_FIELDS = (
    "model_id", "group_id", "base_condition", "input_condition", "base_keys",
    "input_keys", "common_keys", "added_keys", "removed_keys",
    "identical_key_set", "max_abs_prediction_score_diff",
    "max_abs_raw_score_diff",
)
SWITCH_FIELDS = (
    "comparison_id", "from_condition", "to_condition", "scope_id", "scope_kind",
    "groups_included", "chart_count", "charts",
    "from_predictions", "to_predictions", "delta_predictions",
    "from_tp", "to_tp", "delta_tp", "from_fp", "to_fp", "delta_fp",
    "from_fn", "to_fn", "delta_fn",
    "from_precision", "to_precision", "delta_precision",
    "from_recall", "to_recall", "delta_recall",
    "from_f1", "to_f1", "delta_f1",
    "all_from_both", "all_to_both", "all_delta_both",
    "all_from_only_one", "all_to_only_one", "all_delta_only_one",
    "all_from_none", "all_to_none", "all_delta_none",
    "conflict_from_both", "conflict_to_both", "conflict_delta_both",
    "conflict_from_only_one", "conflict_to_only_one",
    "conflict_delta_only_one",
    "conflict_from_none", "conflict_to_none", "conflict_delta_none",
    "added_keys", "removed_keys",
)
EXAMPLE_FIELDS = (
    "example_kind", "note", "group_id", "group_size", "measure", "fraction",
    "frame_offset", "time_ms", "family_a", "family_b", "vote_class", "votes_a",
    "votes_b", "selected_family", "chart_directions", "condition_id",
    "model_id", "input_id", "width", "input_kind", "route_mode",
    "source_condition", "detect_a", "detect_b", "coverage", "only_family",
    "only_role", "state",
)
ALIGNMENT_FIELDS = (
    "check_id", "source", "items_compared", "mismatches", "result",
    "description",
)
RAW_FILES = (
    "conditions.csv", "models.csv", "pcm_hashes.csv", "inputs.csv",
    "gate_summary.csv", "family_matching.csv", "matched_onsets.csv",
    "predictions.csv", "pairs.csv", "family_metrics.csv", "micro_metrics.csv",
    "coverage_summary.csv", "prediction_diff.csv", "stability.csv",
    "switch_cost.csv", "examples.csv", "baseline_alignment.csv",
)
EXAMPLE_DISPLAY_CONDITIONS = (
    "orig_w1", "orig_w0", "mono_w0", "joint_w0", "orig_w1e-6", "mono_w1e-6",
    "routed_w0", "routed_w1e-6", "routed_perturb",
)


def blank_row(fields, **values):
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"Unknown row fields: {sorted(unknown)}")
    return {field: values.get(field, "") for field in fields}


def fmt(value, digits=12):
    return f"{float(value):.{digits}g}"


def scope_values(scope):
    charts = []
    for group_id in scope["groups"]:
        charts.extend(EXPECTED_GROUPS[group_id])
    return dict(
        scope_id=scope["scope_id"], scope_kind=scope["scope_kind"],
        groups_included="+".join(scope["groups"]), chart_count=len(charts),
        charts="|".join(charts),
    )


def condition_meta(condition):
    return {field: condition[field] for field in CONDITION_META_FIELDS}


def load_frozen_models():
    models = {}
    files = {}
    for model_id in MODEL_IDS:
        path = MODEL_PATHS[model_id]
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        if pf.sha256_bytes(raw) != MODEL_SHA256[model_id]:
            raise ValueError(f"Unexpected frozen model SHA-256: {model_id}")
        with np.load(path, allow_pickle=False) as archive:
            model = {key: np.array(archive[key]) for key in archive.files}
        sa.validate_model(model)
        models[model_id] = model
        files[model_id] = raw
    return models, files


def verify_frozen_models_files():
    for model_id in MODEL_IDS:
        raw = MODEL_PATHS[model_id].read_bytes()
        if pf.sha256_bytes(raw) != MODEL_SHA256[model_id]:
            raise ValueError(f"Frozen model changed during computation: {model_id}")


def build_model_rows(files):
    rows = []
    models, _ = load_frozen_models()
    for model_id in MODEL_IDS:
        model = models[model_id]
        raw = files[model_id]
        thresholds = "|".join(
            f"{float(value):.12f}" for value in model["thresholds"])
        rows.append(blank_row(
            MODEL_FIELDS, model_id=model_id, label_zh=MODEL_LABELS[model_id],
            model_path=MODEL_PATHS[model_id].relative_to(PROJECT).as_posix(),
            model_file_bytes=len(raw),
            model_file_sha256=pf.sha256_bytes(raw),
            weights_sha256=pf.array_sha256(model["weights"]),
            center_sha256=pf.array_sha256(model["center"]),
            bias_sha256=pf.array_sha256(model["bias"]),
            thresholds_sha256=pf.array_sha256(model["thresholds"]),
            thresholds=thresholds,
            frozen_note="frozen; no training/threshold selection in Study 37",
        ))
    return rows


def construct_input(window, spec):
    """Return float64 little-endian stereo PCM for a width or perturb spec."""
    window = np.asarray(window)
    if (window.ndim != 2 or window.shape[1] != 2 or not len(window)
            or window.dtype.kind != "f" or window.dtype.itemsize != 8):
        raise ValueError("Expected nonempty float64 stereo PCM")
    if spec["input_kind"] == "perturb":
        baseline = np.ascontiguousarray(mc.mono_downmix(window), dtype="<f8")
        pcm = baseline.copy()
        before = float(pcm[0, 1])
        pcm[0, 1] = before + PERTURB_DELTA
        delta = float(pcm[0, 1] - before)
        changed = pcm != baseline
        return pcm, dict(
            perturb_changed_samples=int(np.count_nonzero(changed)),
            max_abs_sample_change=float(np.max(np.abs(pcm - baseline))),
            first_right_sample_delta=delta,
            changed_sample_location="frame0,right",
        )
    width = float(spec["width"])
    if width == 0.0:
        pcm = np.ascontiguousarray(mc.mono_downmix(window), dtype="<f8")
    elif width == 1.0:
        pcm = np.ascontiguousarray(window, dtype="<f8")
    else:
        mid = (window[:, 0] + window[:, 1]) / 2.0
        side = (window[:, 0] - window[:, 1]) / 2.0
        pcm = np.ascontiguousarray(
            np.column_stack((mid + width * side, mid - width * side)),
            dtype="<f8")
    if pcm.shape != window.shape:
        raise AssertionError("Constructed PCM shape mismatch")
    return pcm, dict(
        perturb_changed_samples="", max_abs_sample_change="",
        first_right_sample_delta="", changed_sample_location="",
    )


def measure_input(window, pcm, spec):
    window = np.asarray(window, dtype=np.float64)
    mid = (window[:, 0] + window[:, 1]) / 2.0
    side = (window[:, 0] - window[:, 1]) / 2.0
    actual_mid = (pcm[:, 0] + pcm[:, 1]) / 2.0
    actual_side = (pcm[:, 0] - pcm[:, 1]) / 2.0
    width = float(spec["width"]) if spec["input_kind"] == "width" else 0.0
    base_ratio = float(np.sqrt(np.mean(side ** 2))
                       / np.sqrt(np.mean(mid ** 2)))
    actual_ratio = float(np.sqrt(np.mean(actual_side ** 2))
                         / np.sqrt(np.mean(actual_mid ** 2)))
    return dict(
        actual_ratio=actual_ratio,
        nominal_ratio=width * base_ratio,
        max_abs_mid_error=float(np.max(np.abs(actual_mid - mid))),
        max_abs_side_error=float(np.max(np.abs(actual_side - width * side))),
        max_abs_channel_diff=float(np.max(np.abs(pcm[:, 0] - pcm[:, 1]))),
        peak_abs_input=float(np.max(np.abs(pcm))),
    )


def prediction_key_map(detections):
    result = {}
    for time_ms, family, score in detections:
        key = (int(time_ms), family)
        if key in result:
            raise ValueError(f"Duplicate prediction key: {key}")
        result[key] = float(score)
    return result


def diff_prediction_maps(base_map, input_map):
    base_keys = set(base_map)
    input_keys = set(input_map)
    common = base_keys & input_keys
    added = input_keys - base_keys
    removed = base_keys - input_keys
    common_count = len(common)
    if len(base_map) != common_count + len(removed):
        raise AssertionError("Prediction diff base closure failed")
    if len(input_map) != common_count + len(added):
        raise AssertionError("Prediction diff input closure failed")
    if common_count:
        max_score_diff = max(
            abs(input_map[key] - base_map[key]) for key in common)
        score_text = f"{max_score_diff:.6f}"
    else:
        score_text = ""
    return dict(
        base_keys=len(base_map), input_keys=len(input_map),
        common_keys=common_count, added_keys=len(added),
        removed_keys=len(removed),
        identical_key_set=int(not added and not removed),
        max_abs_score_diff=score_text,
    )


def aggregate_prediction_diff(rows):
    base_keys = sum(int(row["base_keys"]) for row in rows)
    input_keys = sum(int(row["input_keys"]) for row in rows)
    common = sum(int(row["common_keys"]) for row in rows)
    added = sum(int(row["added_keys"]) for row in rows)
    removed = sum(int(row["removed_keys"]) for row in rows)
    if base_keys != common + removed or input_keys != common + added:
        raise AssertionError("Aggregate prediction diff closure failed")
    scores = [float(row["max_abs_score_diff"]) for row in rows
              if row["max_abs_score_diff"] != ""]
    return dict(
        base_keys=base_keys, input_keys=input_keys, common_keys=common,
        added_keys=added, removed_keys=removed,
        identical_key_set=int(all(int(row["identical_key_set"]) == 1
                                  for row in rows)),
        max_abs_score_diff="" if not scores else f"{max(scores):.6f}",
    )


def build_family_metrics(family_matching_rows, conditions):
    rows = []
    for condition in conditions:
        cid = condition["condition_id"]
        meta = condition_meta(condition)
        for scope in SCOPES:
            scope_meta = scope_values(scope)
            for family in NAMES:
                subset = [
                    row for row in family_matching_rows
                    if row["condition"] == cid
                    and row["group_id"] in scope["groups"]
                    and row["family"] == family
                ]
                refs = sum(int(row["reference_onsets"]) for row in subset)
                playable = sum(
                    int(row["reference_playable_onsets"]) for row in subset)
                background = sum(
                    int(row["reference_background_onsets"]) for row in subset)
                predictions = sum(int(row["predictions"]) for row in subset)
                tp = sum(int(row["matched"]) for row in subset)
                fp = sum(int(row["unmatched_prediction"]) for row in subset)
                fn = sum(int(row["unmatched_reference"]) for row in subset)
                if refs != playable + background or refs != tp + fn:
                    raise AssertionError("Family reference/matching closure failed")
                if predictions != tp + fp:
                    raise AssertionError("Family prediction closure failed")
                rows.append(blank_row(
                    FAMILY_SUMMARY_FIELDS, **meta, **scope_meta, family=family,
                    reference_onsets=refs,
                    reference_playable_onsets=playable,
                    reference_background_onsets=background,
                    predictions=predictions, tp=tp, fp=fp, fn=fn,
                    precision=pf.ratio(tp, predictions),
                    recall=pf.ratio(tp, refs),
                    f1=pf.ratio(2 * tp, 2 * tp + fp + fn),
                ))
    return rows


def build_micro_metrics(family_metrics, conditions):
    index = defaultdict(list)
    for row in family_metrics:
        index[(row["condition_id"], row["scope_id"])].append(row)
    rows = []
    for condition in conditions:
        cid = condition["condition_id"]
        meta = condition_meta(condition)
        for scope in SCOPES:
            subset = index[(cid, scope["scope_id"])]
            if len(subset) != len(NAMES):
                raise AssertionError("Micro metric family count mismatch")
            values = {}
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions", "tp", "fp", "fn"):
                values[field] = sum(int(row[field]) for row in subset)
            if (values["reference_onsets"]
                    != values["reference_playable_onsets"]
                    + values["reference_background_onsets"]):
                raise AssertionError("Micro reference split closure failed")
            if values["reference_onsets"] != values["tp"] + values["fn"]:
                raise AssertionError("Micro FN closure failed")
            if values["predictions"] != values["tp"] + values["fp"]:
                raise AssertionError("Micro FP closure failed")
            rows.append(blank_row(
                MICRO_FIELDS, **meta, **scope_values(scope), **values,
                precision=pf.ratio(values["tp"], values["predictions"]),
                recall=pf.ratio(values["tp"], values["reference_onsets"]),
                f1=pf.ratio(
                    2 * values["tp"],
                    2 * values["tp"] + values["fp"] + values["fn"]),
            ))
    return rows


def build_pair_long(pairs34, stats):
    rows = []
    by_condition = {}
    for condition in DIRECT_CONDITIONS:
        cid = condition["condition_id"]
        part = []
        for base in pairs34:
            state = sa.condition_pair_state(cid, base, stats)
            row = blank_row(
                PAIR_LONG_FIELDS, condition=cid,
                **{field: base[field] for field in sa.PAIR_BASE_FIELDS},
                **state)
            rows.append(row)
            part.append(row)
        by_condition[cid] = part
    return rows, by_condition


def build_coverage_summary(pair_by_condition, conditions):
    rows = []
    for condition in conditions:
        cid = condition["condition_id"]
        meta = condition_meta(condition)
        cond_pairs = pair_by_condition[cid]
        for scope in SCOPES:
            scope_meta = scope_values(scope)
            subset = [row for row in cond_pairs
                      if row["group_id"] in scope["groups"]]
            for vote_filter in VOTE_FILTERS:
                part = subset if vote_filter == "all" else [
                    row for row in subset if row["vote_class"] == vote_filter]
                pairs = len(part)
                counts = Counter(row["coverage"] for row in part)
                both = counts["both"]
                only_one = counts["only_one"]
                none = counts["none"]
                if both + only_one + none != pairs:
                    raise AssertionError("Coverage closure failed")
                if vote_filter == "consistent":
                    roles = Counter(row["only_role"] for row in part
                                    if row["coverage"] == "only_one")
                    selected, background = roles["selected"], roles["background"]
                    if selected + background != only_one:
                        raise AssertionError("Consistent only_one closure failed")
                    selected_cell = selected
                    background_cell = background
                    selected_rate = pf.ratio(selected, pairs)
                    background_rate = pf.ratio(background, pairs)
                else:
                    selected_cell = background_cell = ""
                    selected_rate = background_rate = ""
                rows.append(blank_row(
                    COVERAGE_SUMMARY_FIELDS, **meta, **scope_meta,
                    vote_class=vote_filter, pairs=pairs,
                    both_detected=both, only_one=only_one,
                    only_one_selected=selected_cell,
                    only_one_background=background_cell,
                    none_detected=none,
                    both_rate=pf.ratio(both, pairs),
                    only_one_rate=pf.ratio(only_one, pairs),
                    only_one_selected_rate=selected_rate,
                    only_one_background_rate=background_rate,
                    none_detected_rate=pf.ratio(none, pairs),
                ))
    return rows


def make_snapshot_row(row_type, condition, scope, row, **extra):
    values = dict(
        row_type=row_type, **condition_meta(condition), **scope_values(scope),
    )
    if row_type == "family":
        values["family"] = row["family"]
        for field in METRIC_FIELDS:
            values[field] = row[field]
    elif row_type == "micro":
        for field in METRIC_FIELDS:
            values[field] = row[field]
    elif row_type == "coverage":
        values["vote_class"] = row["vote_class"]
        for field in COVERAGE_FIELDS:
            values[field] = row[field]
    else:
        raise ValueError(row_type)
    values.update(extra)
    return blank_row(MAIN_FIELDS, **values)


def build_snapshot_metric_rows(family_metrics, micro_metrics, coverage_summary):
    family_index = {(r["condition_id"], r["scope_id"], r["family"]): r
                    for r in family_metrics}
    micro_index = {(r["condition_id"], r["scope_id"]): r
                   for r in micro_metrics}
    coverage_index = {(r["condition_id"], r["scope_id"], r["vote_class"]): r
                      for r in coverage_summary}
    base_rows = {}
    direct_conditions = {row["condition_id"]: row for row in DIRECT_CONDITIONS}
    for cid, condition in direct_conditions.items():
        rows = []
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                rows.append(make_snapshot_row(
                    "family", condition, scope,
                    family_index[(cid, sid, family)]))
            rows.append(make_snapshot_row(
                "micro", condition, scope, micro_index[(cid, sid)]))
            for vote_filter in VOTE_FILTERS:
                rows.append(make_snapshot_row(
                    "coverage", condition, scope,
                    coverage_index[(cid, sid, vote_filter)]))
        base_rows[cid] = rows
    snapshot = []
    for condition in CONDITION_DEFS:
        cid = condition["condition_id"]
        if condition["condition_kind"] == "direct":
            snapshot.extend(base_rows[cid])
            continue
        source = ROUTED_SOURCE[cid]
        if source not in base_rows:
            raise ValueError(f"Routed condition source missing: {cid}")
        for source_row in base_rows[source]:
            copy = dict(source_row)
            for field in CONDITION_META_FIELDS:
                copy[field] = str(condition[field])
            snapshot.append(blank_row(MAIN_FIELDS, **copy))
    return snapshot


def build_prediction_diff(prediction_maps):
    raw_rows = []
    group_index = {}
    scope_rows = []
    scope_index = {}
    for comparison_model in COMPARISON_MODELS:
        base_cid = ("routed_w0" if comparison_model == "routed"
                    else f"{comparison_model}_w0")
        base_maps = {
            group_id: prediction_maps[base_cid][group_id]
            for group_id in GROUP_ORDER}
        for spec in INPUT_SPECS:
            input_id = spec["input_id"]
            if comparison_model == "routed":
                input_cid = f"routed_{input_id}"
            else:
                input_cid = f"{comparison_model}_{input_id}"
            per_group = {}
            for group_id in GROUP_ORDER:
                input_map = prediction_maps[input_cid][group_id]
                result = diff_prediction_maps(base_maps[group_id], input_map)
                row = blank_row(
                    PRED_DIFF_RAW_FIELDS, comparison_model=comparison_model,
                    input_id=input_id, input_order=spec["input_order"],
                    width=spec["width_text"], input_kind=spec["input_kind"],
                    group_id=group_id, base_condition=base_cid,
                    input_condition=input_cid, **result)
                raw_rows.append(row)
                per_group[group_id] = result
                group_index[(comparison_model, input_id, group_id)] = result
            for scope in SCOPES:
                part = [per_group[group_id] for group_id in scope["groups"]]
                agg = aggregate_prediction_diff(part)
                scope_meta = scope_values(scope)
                row = blank_row(
                    MAIN_FIELDS, row_type="prediction_diff",
                    comparison_model=comparison_model, input_id=input_id,
                    width=spec["width_text"], input_kind=spec["input_kind"],
                    **scope_meta, base_condition=base_cid,
                    input_condition=input_cid, **agg)
                scope_rows.append(row)
                scope_index[(comparison_model, input_id,
                             scope["scope_id"])] = row
    return raw_rows, scope_rows, group_index, scope_index


def build_routing_snapshot_rows(input_rows):
    by_input_group = {}
    for row in input_rows:
        by_input_group[(row["input_id"], row["group_id"])] = row
    rows = []
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        for scope in SCOPES:
            part = [by_input_group[(input_id, group_id)]
                    for group_id in scope["groups"]]
            selected = {row["selected_model"] for row in part}
            sources = {row["source_condition"] for row in part}
            routes = {row["route_rule"] for row in part}
            if len(routes) != 1:
                raise ValueError(f"Mixed route rules for {input_id}")
            selected_model = next(iter(selected)) if len(selected) == 1 else "mixed"
            source = next(iter(sources)) if len(sources) == 1 else "mixed"
            groups_agree = int(len(selected) == 1 and len(sources) == 1)
            identical = int(all(int(row["identical_channels"]) == 1
                                for row in part))
            mismatched = sum(int(row["mismatched_samples"]) for row in part)
            max_diff = max(float(row["max_abs_channel_diff"]) for row in part)
            rows.append(blank_row(
                MAIN_FIELDS, row_type="routing", input_id=input_id,
                width=spec["width_text"], input_kind=spec["input_kind"],
                **scope_values(scope), route_mode=next(iter(routes)),
                source_condition=source, selected_model=selected_model,
                routed_condition=f"routed_{input_id}",
                groups_agree=groups_agree, identical_channels=identical,
                mismatched_samples=mismatched,
                max_abs_channel_diff=fmt(max_diff),
            ))
    return rows


def build_switch_cost(metric_index, prediction_diff_scope):
    rows = []
    for comparison_id, input_id in (
            ("route_switch_w1e-6", "w1e-6"),
            ("route_switch_perturb", "perturb")):
        from_cid = "routed_w0"
        to_cid = f"routed_{input_id}"
        for scope in SCOPES:
            sid = scope["scope_id"]
            scope_meta = scope_values(scope)
            from_micro = metric_index[("micro", from_cid, sid, "", "")]
            to_micro = metric_index[("micro", to_cid, sid, "", "")]
            from_all = metric_index[("coverage", from_cid, sid, "", "all")]
            to_all = metric_index[("coverage", to_cid, sid, "", "all")]
            from_conf = metric_index[
                ("coverage", from_cid, sid, "", "conflict")]
            to_conf = metric_index[("coverage", to_cid, sid, "", "conflict")]
            diff = prediction_diff_scope[("routed", input_id, sid)]

            def int_delta(to_row, from_row, field):
                return (int(to_row[field]) - int(from_row[field]))

            def ratio_delta(to_row, from_row, numerator, denominator):
                n1 = int(to_row[numerator])
                d1 = int(to_row[denominator])
                n0 = int(from_row[numerator])
                d0 = int(from_row[denominator])
                if d1 == 0 or d0 == 0:
                    return ""
                return round(n1 / d1 - n0 / d0, 9)

            def f1_delta(to_row, from_row):
                n1 = 2 * int(to_row["tp"])
                d1 = n1 + int(to_row["fp"]) + int(to_row["fn"])
                n0 = 2 * int(from_row["tp"])
                d0 = n0 + int(from_row["fp"]) + int(from_row["fn"])
                return "" if d1 == 0 or d0 == 0 else round(n1 / d1 - n0 / d0, 9)

            values = dict(
                comparison_id=comparison_id, from_condition=from_cid,
                to_condition=to_cid, **scope_meta,
                from_predictions=from_micro["predictions"],
                to_predictions=to_micro["predictions"],
                delta_predictions=int_delta(
                    to_micro, from_micro, "predictions"),
                from_tp=from_micro["tp"], to_tp=to_micro["tp"],
                delta_tp=int_delta(to_micro, from_micro, "tp"),
                from_fp=from_micro["fp"], to_fp=to_micro["fp"],
                delta_fp=int_delta(to_micro, from_micro, "fp"),
                from_fn=from_micro["fn"], to_fn=to_micro["fn"],
                delta_fn=int_delta(to_micro, from_micro, "fn"),
                from_precision=from_micro["precision"],
                to_precision=to_micro["precision"],
                delta_precision=ratio_delta(
                    to_micro, from_micro, "tp", "predictions"),
                from_recall=from_micro["recall"],
                to_recall=to_micro["recall"],
                delta_recall=ratio_delta(
                    to_micro, from_micro, "tp", "reference_onsets"),
                from_f1=from_micro["f1"], to_f1=to_micro["f1"],
                delta_f1=f1_delta(to_micro, from_micro),
                added_keys=diff["added_keys"],
                removed_keys=diff["removed_keys"],
            )
            for vote_label, from_row, to_row in (
                    ("all", from_all, to_all),
                    ("conflict", from_conf, to_conf)):
                for field in ("both_detected", "only_one", "none_detected"):
                    short = {"both_detected": "both", "only_one": "only_one",
                             "none_detected": "none"}[field]
                    values[f"{vote_label}_from_{short}"] = from_row[field]
                    values[f"{vote_label}_to_{short}"] = to_row[field]
                    values[f"{vote_label}_delta_{short}"] = int_delta(
                        to_row, from_row, field)
            rows.append(blank_row(SWITCH_FIELDS, **values))
    return rows


def build_stability_rows(prediction_diff_group, raw_score_diff):
    rows = []
    for model_id in MODEL_IDS:
        for group_id in GROUP_ORDER:
            diff = prediction_diff_group[(model_id, "perturb", group_id)]
            rows.append(blank_row(
                STABILITY_FIELDS, model_id=model_id, group_id=group_id,
                base_condition=f"{model_id}_w0",
                input_condition=f"{model_id}_perturb",
                base_keys=diff["base_keys"], input_keys=diff["input_keys"],
                common_keys=diff["common_keys"], added_keys=diff["added_keys"],
                removed_keys=diff["removed_keys"],
                identical_key_set=diff["identical_key_set"],
                max_abs_prediction_score_diff=diff["max_abs_score_diff"],
                max_abs_raw_score_diff=fmt(
                    raw_score_diff[(group_id, model_id)]),
            ))
    return rows


def build_examples(pairs34, stats_all, study36_examples):
    wide_by_key = {}
    for base in pairs34:
        key = (base["group_id"], str(base["measure"]), base["fraction"],
               base["family_a"], base["family_b"])
        wide_by_key[key] = base
    examples = []

    def state(condition_id, base):
        return sa.condition_pair_state(condition_id, base, stats_all)

    def add_example(kind, note, base):
        for condition_id in EXAMPLE_DISPLAY_CONDITIONS:
            condition = CONDITION_BY_ID[condition_id]
            pair_state = state(condition_id, base)
            values = dict(
                example_kind=kind, note=note,
                **{field: base[field] for field in (
                    "group_id", "group_size", "measure", "fraction",
                    "frame_offset", "time_ms", "family_a", "family_b",
                    "vote_class", "votes_a", "votes_b", "selected_family",
                    "chart_directions")},
                condition_id=condition_id,
                model_id=condition["model_id"],
                input_id=condition["input_id"],
                width=condition["width"],
                input_kind=condition["input_kind"],
                route_mode=condition["route_mode"],
                source_condition=condition["source_condition"],
                **pair_state,
            )
            examples.append(blank_row(EXAMPLE_FIELDS, **values))

    specific_key = ("G6", "13", "3/8", "lead", "oh")
    specific = wide_by_key.get(specific_key)
    if specific is None:
        raise ValueError("Missing G6 #013+3/8 lead/oh example")
    add_example(
        "specific_example",
        "G6 #013+3/8 lead/oh: 3 lead vs 2 oh; endpoints and near-mono route shown",
        specific)

    baseline_rules = (
        ("fail_stereo_only_background",
         "consistent pair, orig_w1 (stereo) only background (Study 34/36 rule)",
         lambda r: r["vote_class"] == "consistent"
         and state("orig_w1", r)["state"] == "only_background"),
        ("fail_stereo_none",
         "consistent pair, orig_w1 (stereo) none (Study 34/36 rule)",
         lambda r: r["vote_class"] == "consistent"
         and state("orig_w1", r)["state"] == "none"),
        ("fail_stereo_both_to_mono_none",
         "consistent pair, orig_w1 both and orig_w0 none (Study 36 rule)",
         lambda r: r["vote_class"] == "consistent"
         and state("orig_w1", r)["state"] == "both"
         and state("orig_w0", r)["state"] == "none"),
        ("fail_mono_only_selected_background_loss",
         "consistent pair, orig_w1 both and orig_w0 only_selected (Study 36 rule)",
         lambda r: r["vote_class"] == "consistent"
         and state("orig_w1", r)["state"] == "both"
         and state("orig_w0", r)["state"] == "only_selected"),
        ("fail_stereo_both_to_mono_only_background",
         "consistent pair, orig_w1 both and orig_w0 only_background (Study 36 rule)",
         lambda r: r["vote_class"] == "consistent"
         and state("orig_w1", r)["state"] == "both"
         and state("orig_w0", r)["state"] == "only_background"),
        ("fail_background_to_selected_shift",
         "consistent pair, orig_w1 only_background and orig_w0 only_selected "
         "(Study 36 rule)",
         lambda r: r["vote_class"] == "consistent"
         and state("orig_w1", r)["state"] == "only_background"
         and state("orig_w0", r)["state"] == "only_selected"),
    )
    for kind, note, predicate in baseline_rules:
        base = next((row for row in pairs34 if predicate(row)), None)
        if base is None:
            raise ValueError(f"No example found for {kind}")
        add_example(kind, note, base)

    # Verify retained Study 36 baseline examples keep identical event keys.
    baseline36 = {row["example_kind"]: row for row in study36_examples
                  if row["example_kind"] == "specific_example"
                  or row["example_kind"].startswith("fail_")}
    if len(baseline36) != 7:
        raise ValueError("Unexpected Study 36 baseline example count")
    for kind, base36 in baseline36.items():
        ours = next(row for row in examples if row["example_kind"] == kind)
        if (ours["group_id"], str(ours["measure"]), ours["fraction"],
                ours["family_a"], ours["family_b"]) != (
                base36["group_id"], str(base36["measure"]),
                base36["fraction"], base36["family_a"], base36["family_b"]):
            raise ValueError(f"Retained example key differs from Study 36: {kind}")

    def first_predicate(predicate):
        base = next((row for row in pairs34 if predicate(row)), None)
        if base is None:
            raise ValueError("No routing failure example found")
        return base

    def conflict_failure(base, input_id):
        before = state("routed_w0", base)
        after = state(f"routed_{input_id}", base)
        return (before["state"], after["state"])

    before_state, after_state = conflict_failure(specific, "perturb")
    add_example(
        "routing_fail_perturb_conflict",
        f"G6 #013+3/8 lead/oh conflict: routed_w0={before_state} -> "
        f"routed_perturb={after_state} after +1e-12 single-sample perturbation",
        specific)
    before_state, after_state = conflict_failure(specific, "w1e-6")
    add_example(
        "routing_fail_width_1e-6_conflict",
        f"G6 #013+3/8 lead/oh conflict: routed_w0={before_state} -> "
        f"routed_w1e-6={after_state} at w=1e-6 (exact equality broken)",
        specific)
    consistent_perturb = first_predicate(
        lambda r: r["vote_class"] == "consistent"
        and state("routed_w0", r)["coverage"] == "both"
        and state("routed_perturb", r)["coverage"] != "both")
    before_state, after_state = conflict_failure(consistent_perturb, "perturb")
    add_example(
        "routing_fail_perturb_consistent",
        "first consistent pair with routed_w0 both -> routed_perturb not both "
        f"({before_state} -> {after_state})",
        consistent_perturb)
    consistent_width = first_predicate(
        lambda r: r["vote_class"] == "consistent"
        and state("routed_w0", r)["coverage"] == "both"
        and state("routed_w1e-6", r)["coverage"] != "both")
    before_state, after_state = conflict_failure(consistent_width, "w1e-6")
    add_example(
        "routing_fail_width_1e-6_consistent",
        "first consistent pair with routed_w0 both -> routed_w1e-6 not both "
        f"({before_state} -> {after_state})",
        consistent_width)
    return examples


def compare_36_snapshot(metric_index):
    rows36 = read_csv("paired_voice_fit.csv", DATA)
    if len(rows36) != 384:
        raise ValueError("Unexpected Study 36 snapshot row count")
    inverse = {value: key for key, value in ENDPOINT36_MAP.items()}
    checked = 0
    for base in rows36:
        row_type = base["row_type"]
        if row_type == "family":
            fields = METRIC_FIELDS
            family = base["family"]
            vote_class = ""
        elif row_type == "micro":
            fields = METRIC_FIELDS
            family = ""
            vote_class = ""
        elif row_type == "coverage":
            fields = COVERAGE_FIELDS
            family = ""
            vote_class = base["vote_class"]
        else:
            raise ValueError(f"Unknown Study 36 row type: {row_type}")
        ours_id = inverse[base["condition_id"]]
        target = metric_index.get(
            (row_type, ours_id, base["scope_id"], family, vote_class))
        if target is None:
            raise ValueError(
                f"Missing mapped Study 36 endpoint row: "
                f"{base['condition_id']}/{row_type}/{base['scope_id']}")
        for field in fields:
            if str(target[field]) != str(base[field]):
                raise ValueError(
                    f"Study 36 endpoint mismatch: {base['condition_id']} "
                    f"{row_type}/{base['scope_id']}/{family}/{vote_class}/{field}")
        checked += 1
    if checked != 384:
        raise AssertionError("Study 36 snapshot comparison count mismatch")
    return checked


def compare_36_raw(raw, study36_raw):
    counts = {}
    # PCM hashes.
    base_pcm = {row["group_id"]: row for row in study36_raw["pcm_hashes.csv"]}
    checked = 0
    for row in raw["pcm_hashes.csv"]:
        expected = base_pcm[row["group_id"]]
        for field in ("pcm_sha256", "frame_start", "frame_end", "frames"):
            if str(row[field]) != str(expected[field]):
                raise ValueError(f"Study 36 PCM mismatch: {row['group_id']} {field}")
        checked += 1
    counts["pcm_hashes"] = checked

    # Raw predictions.
    base_pred = defaultdict(list)
    for row in study36_raw["predictions.csv"]:
        base_pred[row["condition"]].append(row)
    checked = 0
    pred_fields = (
        "time_ms", "family", "score", "matched", "reference_frame_offset",
        "abs_deviation_units", "abs_deviation_ms",
    )
    for ours_cond, base_cond in ENDPOINT36_DIRECT.items():
        ours = [row for row in raw["predictions.csv"]
                if row["condition"] == ours_cond]
        base = base_pred[base_cond]
        if len(ours) != len(base):
            raise ValueError(f"Study 36 prediction count mismatch: {ours_cond}")
        for row, expected in zip(ours, base):
            for field in pred_fields:
                if str(row[field]) != str(expected[field]):
                    raise ValueError(
                        f"Study 36 prediction mismatch: {ours_cond} {field}")
            checked += 1
    if checked != 24782:
        raise AssertionError("Study 36 prediction comparison count mismatch")
    counts["predictions"] = checked

    # Raw family matching.
    base_match = {(row["condition"], row["group_id"], row["family"]): row
                  for row in study36_raw["family_matching.csv"]}
    match_fields = (
        "reference_onsets", "reference_playable_onsets",
        "reference_background_onsets", "predictions", "matched",
        "unmatched_reference", "unmatched_prediction",
        "total_abs_deviation_units", "total_abs_deviation_ms",
    )
    checked = 0
    for ours_cond, base_cond in ENDPOINT36_DIRECT.items():
        for row in raw["family_matching.csv"]:
            if row["condition"] != ours_cond:
                continue
            expected = base_match[(base_cond, row["group_id"], row["family"])]
            for field in match_fields:
                if str(row[field]) != str(expected[field]):
                    raise ValueError(
                        f"Study 36 family matching mismatch: "
                        f"{ours_cond}/{row['group_id']}/{row['family']}/{field}")
            checked += 1
    if checked != 126:
        raise AssertionError("Study 36 family matching comparison count mismatch")
    counts["family_matching"] = checked

    # Raw matched onsets.
    base_onsets = defaultdict(list)
    for row in study36_raw["matched_onsets.csv"]:
        base_onsets[row["condition"]].append(row)
    onset_fields = (
        "family", "frame_offset", "time_ms", "playable", "matched",
        "pred_time_ms", "abs_deviation_units", "abs_deviation_ms",
    )
    checked = 0
    for ours_cond, base_cond in ENDPOINT36_DIRECT.items():
        ours = [row for row in raw["matched_onsets.csv"]
                if row["condition"] == ours_cond]
        base = base_onsets[base_cond]
        if len(ours) != len(base):
            raise ValueError(f"Study 36 matched onset count mismatch: {ours_cond}")
        for row, expected in zip(ours, base):
            for field in onset_fields:
                if str(row[field]) != str(expected[field]):
                    raise ValueError(
                        f"Study 36 matched onset mismatch: {ours_cond} {field}")
            checked += 1
    if checked != 26958:
        raise AssertionError("Study 36 matched onset comparison count mismatch")
    counts["matched_onsets"] = checked

    # Raw pair states.
    base_pairs = defaultdict(list)
    for row in study36_raw["pairs.csv"]:
        base_pairs[row["condition"]].append(row)
    pair_fields = (
        "detect_a", "detect_b", "coverage", "only_family", "only_role", "state",
    )
    checked = 0
    for ours_cond, base_cond in ENDPOINT36_DIRECT.items():
        ours = [row for row in raw["pairs.csv"]
                if row["condition"] == ours_cond]
        base = base_pairs[base_cond]
        if len(ours) != len(base):
            raise ValueError(f"Study 36 pair count mismatch: {ours_cond}")
        for row, expected in zip(ours, base):
            for field in pair_fields:
                if str(row[field]) != str(expected[field]):
                    raise ValueError(
                        f"Study 36 pair state mismatch: {ours_cond} {field}")
            checked += 1
    if checked != 23130:
        raise AssertionError("Study 36 pair state comparison count mismatch")
    counts["pair_states"] = checked

    # Raw coverage summary.
    base_cov = {(row["condition_id"], row["scope_id"], row["vote_class"]): row
                for row in study36_raw["coverage_summary.csv"]}
    checked = 0
    for ours_cond, base_cond in ENDPOINT36_DIRECT.items():
        for row in raw["coverage_summary.csv"]:
            if row["condition_id"] != ours_cond:
                continue
            expected = base_cov[(
                base_cond, row["scope_id"], row["vote_class"])]
            for field in COVERAGE_FIELDS:
                if str(row[field]) != str(expected[field]):
                    raise ValueError(
                        f"Study 36 coverage mismatch: "
                        f"{ours_cond}/{row['scope_id']}/{row['vote_class']}/{field}")
            checked += 1
    if checked != 96:
        raise AssertionError("Study 36 coverage comparison count mismatch")
    counts["coverage_summary"] = checked

    # Retained Study 36 examples: keys and endpoint states.
    base_examples = {row["example_kind"]: row for row in study36_raw["examples.csv"]
                     if row["example_kind"] == "specific_example"
                     or row["example_kind"].startswith("fail_")}
    ours_examples = defaultdict(dict)
    for row in raw["examples.csv"]:
        ours_examples[row["example_kind"]][row["condition_id"]] = row
    checked = 0
    for kind, base in base_examples.items():
        for ours_cond, base_prefix in (("orig_w1", "orig_stereo"),
                                       ("orig_w0", "orig_mono")):
            ours = ours_examples[kind][ours_cond]
            for field in (
                    "group_id", "measure", "fraction", "family_a", "family_b"):
                if str(ours[field]) != str(base[field]):
                    raise ValueError(
                        f"Study 36 example key mismatch: {kind}/{field}")
            for suffix in STATE_SUFFIXES:
                if str(ours[suffix]) != str(base[f"{base_prefix}_{suffix}"]):
                    raise ValueError(
                        f"Study 36 example state mismatch: "
                        f"{kind}/{ours_cond}/{suffix}")
        checked += 1
    if checked != 7:
        raise AssertionError("Study 36 example comparison count mismatch")
    counts["examples"] = checked
    return counts


def build_alignment_rows(raw, metric_index, study36_raw, pcm_rows, pairs34):
    rows = []

    def add(check_id, source, items, description):
        rows.append(blank_row(
            ALIGNMENT_FIELDS, check_id=check_id, source=source,
            items_compared=items, mismatches=0, result="match",
            description=description,
        ))

    raw_counts = compare_36_raw(raw, study36_raw)
    n_snap = compare_36_snapshot(metric_index)
    add("study34_pinned_files",
        "local/mix-choice-34/raw + research/data/mix_choice_coverage.csv", 7,
        "pinned SHA-256 and row counts of seven Study 34 baseline files")
    add("study35_snapshot_hash", "research/data/side_ablation.csv", 1,
        "pinned SHA-256 of Study 35 264-row snapshot")
    add("study36_snapshot_hash", "research/data/paired_voice_fit.csv", 1,
        "pinned SHA-256 of Study 36 384-row snapshot")
    add("source_archive_hash", "TEMP/auto-first-time-eval/source.zip", 1,
        "archive size/SHA-256 verified before rendering")
    add("frozen_model_hashes", "local/voices.npz + local/paired-voice-36/models",
        3, "three frozen model file SHA-256 values verified before/after")
    add("pcm_hashes", "Study 29/34/36 PCM SHA-256", len(pcm_rows),
        "three rerendered 96 s windows match Study 29/34/36 hashes")
    add("pair_collection", "Study 34 pairs.csv", len(pairs34),
        "recomputed unique group/instant/family pairs equal Study 34 base fields")
    add("endpoint36_snapshot_rows",
        "Study 36 paired_voice_fit.csv (w=0/w=1 x 3 models + routed)", n_snap,
        "all 384 Study 36 snapshot rows restored at both width endpoints")
    add("endpoint36_predictions", "Study 36 build/raw/predictions.csv",
        raw_counts["predictions"],
        "six direct endpoint conditions match Study 36 predictions")
    add("endpoint36_family_matching", "Study 36 build/raw/family_matching.csv",
        raw_counts["family_matching"],
        "six direct endpoint conditions match Study 36 family matching")
    add("endpoint36_matched_onsets", "Study 36 build/raw/matched_onsets.csv",
        raw_counts["matched_onsets"],
        "six direct endpoint conditions match Study 36 matched onsets")
    add("endpoint36_pair_states", "Study 36 build/raw/pairs.csv",
        raw_counts["pair_states"],
        "six direct endpoint conditions match Study 36 pair coverage/state")
    add("endpoint36_coverage_summary",
        "Study 36 build/raw/coverage_summary.csv",
        raw_counts["coverage_summary"],
        "six direct endpoint conditions match Study 36 raw coverage summary")
    add("study36_failure_examples", "Study 36 build/raw/examples.csv",
        raw_counts["examples"],
        "specific example and six retained failure examples keep Study 36 keys/states")
    return rows


def compute(archive):
    archive = mc.verify_archive(archive)
    if cc.WINDOW_FRAMES != 96 * listening.RATE or cc.WINDOW_FRAMES != 56 * cc.BAR:
        raise ValueError("Unexpected study window")
    baseline34 = sa.load_study34_baseline()
    snapshot35_path = DATA / sa.SNAPSHOT
    if not snapshot35_path.is_file():
        raise FileNotFoundError(snapshot35_path)
    if pf.sha256_bytes(snapshot35_path.read_bytes()) != STUDY35_SHA256:
        raise ValueError("Unexpected Study 35 snapshot SHA-256")
    if len(read_csv(sa.SNAPSHOT, DATA)) != 264:
        raise ValueError("Unexpected Study 35 snapshot row count")
    snapshot36_path = DATA / pf.SNAPSHOT
    if not snapshot36_path.is_file():
        raise FileNotFoundError(snapshot36_path)
    if pf.sha256_bytes(snapshot36_path.read_bytes()) != STUDY36_SHA256:
        raise ValueError("Unexpected Study 36 snapshot SHA-256")
    if len(read_csv(pf.SNAPSHOT, DATA)) != 384:
        raise ValueError("Unexpected Study 36 snapshot row count")
    study36_raw = {}
    for name, expected_rows in (
            ("pcm_hashes.csv", 3), ("routing.csv", 6),
            ("predictions.csv", 24782), ("family_matching.csv", 126),
            ("matched_onsets.csv", 26958), ("pairs.csv", 23130),
            ("coverage_summary.csv", 96), ("examples.csv", 13)):
        rows = read_csv(name, STUDY36_RAW)
        if len(rows) != expected_rows:
            raise ValueError(f"Unexpected Study 36 raw row count: {name}")
        study36_raw[name] = rows

    models, model_files = load_frozen_models()
    model_rows = build_model_rows(model_files)
    charts = cc.load_charts(archive)
    groups = cc.group_charts(charts, cc.CHART_ORDER)
    if {g["group_id"]: g["charts"] for g in groups} != EXPECTED_GROUPS:
        raise ValueError("Unexpected Study 29 groups")
    if tuple(g["group_id"] for g in groups) != GROUP_ORDER:
        raise ValueError("Unexpected group order")
    pairs34 = sa.collect_pairs_and_check_baseline(
        charts, groups, baseline34["pairs.csv"])
    if len(pairs34) != 3855:
        raise ValueError("Unexpected Study 34 pair count")
    frame_charts, sounds = listening.load_archive(archive)

    stats = {cid: {} for cid in DIRECT_CONDITION_IDS}
    pcm_rows = []
    input_rows = []
    gate_rows = []
    raw_score_diff = {}
    pcm34 = {row["group_id"]: row for row in baseline34["pcm_hashes.csv"]}

    for group in groups:
        group_id = group["group_id"]
        representative = group["charts"][0]
        fresh_refs = mc.reference_onsets(charts[representative])
        base_refs = sa.reference_dict_from_study34(
            baseline34["matched_onsets.csv"], group_id)
        if fresh_refs != base_refs:
            raise ValueError(f"Study 34 references mismatch: {group_id}")
        frame_events = frame_charts[representative]
        if (not frame_events
                or min(t for t, _, _ in frame_events) < cc.FRAME_START
                or max(t for t, _, _ in frame_events) >= cc.FRAME_END):
            raise ValueError(f"Events outside 96 s window: {representative}")
        mix = listening.render(frame_events, sounds, cc.FRAME_END)
        window = np.ascontiguousarray(
            mix[cc.FRAME_START:cc.FRAME_END], dtype="<f8")
        if window.shape != (cc.WINDOW_FRAMES, 2):
            raise ValueError("Unexpected PCM shape")
        digest = pf.sha256_bytes(window.tobytes())
        expected_hash = mc.EXPECTED_PCM_SHA256[group_id]
        if digest != expected_hash or digest != pcm34[group_id]["pcm_sha256"]:
            raise ValueError(f"PCM differs from Study 29/34: {group_id}")
        pcm_rows.append(blank_row(
            PCM_FIELDS, group_id=group_id, group_size=group["size"],
            representative_chart=representative,
            charts="|".join(group["charts"]),
            frame_start=cc.FRAME_START, frame_end=cc.FRAME_END,
            frames=cc.WINDOW_FRAMES, duration_seconds=96,
            pcm_dtype="little-endian float64", pcm_sha256=digest,
            study29_sha256=expected_hash,
            study34_sha256=pcm34[group_id]["pcm_sha256"],
            matches_study29=1, matches_study34=1,
        ))
        side_mask = sa.side_column_mask()
        group_score_matrices = {}
        for spec in INPUT_SPECS:
            input_id = spec["input_id"]
            pcm, perturb_info = construct_input(window, spec)
            diagnostics = measure_input(window, pcm, spec)
            route = pf.route_model(pcm, models["orig"], models["mono"])
            selected = route["model_id"]
            expected_selected = EXPECTED_ROUTE[input_id]
            if selected != expected_selected:
                raise ValueError(
                    f"Unexpected route selection: {group_id}/{input_id} "
                    f"{selected} != {expected_selected}")
            input_rows.append(blank_row(
                INPUT_FIELDS, group_id=group_id, input_id=input_id,
                input_order=spec["input_order"], width=spec["width_text"],
                input_kind=spec["input_kind"], frames=len(pcm),
                pcm_sha256=pf.sha256_bytes(
                    np.ascontiguousarray(pcm, dtype="<f8").tobytes()),
                side_mid_rms_ratio=fmt(diagnostics["actual_ratio"]),
                nominal_side_mid_ratio=fmt(diagnostics["nominal_ratio"]),
                max_abs_mid_error=fmt(diagnostics["max_abs_mid_error"]),
                max_abs_side_error=fmt(diagnostics["max_abs_side_error"]),
                max_abs_channel_diff=fmt(diagnostics["max_abs_channel_diff"]),
                peak_abs_input=fmt(diagnostics["peak_abs_input"]),
                **{key: ("" if value == "" else fmt(value, 12)
                         if isinstance(value, float) else value)
                   for key, value in perturb_info.items()},
                identical_channels=route["identical_channels"],
                mismatched_samples=route["mismatched_samples"],
                selected_model=selected,
                routed_condition=f"routed_{input_id}",
                source_condition=f"{selected}_{input_id}",
                route_rule="exact_equal_mono_else_orig",
            ))
            x = voice_audio.features(pcm, listening.RATE)
            if x.shape != (9600, FEATURE_DIM):
                raise ValueError("Unexpected evaluation feature shape")
            if not np.isfinite(x).all():
                raise ValueError("Non-finite evaluation features")
            if spec["input_kind"] == "width" and spec["width"] == 0.0:
                if np.any(x[:, side_mask] != 0.0):
                    raise ValueError("w=0 downmix features have nonzero Side")
            if spec["input_kind"] == "width" and spec["width"] == 1.0:
                if not np.any(x[:, side_mask] != 0.0):
                    raise ValueError("w=1 stereo features have zero Side")
            for model_id in MODEL_IDS:
                cid = f"{model_id}_{input_id}"
                diagnostics_pred = sa.predict_with_diagnostics(
                    x, models[model_id])
                rows = diagnostics_pred["rows"]
                closure_ok = (
                    diagnostics_pred["threshold_candidates"]
                    - diagnostics_pred["hat_removed"]
                    - diagnostics_pred["nonempty_gate_removed"]
                    == diagnostics_pred["predictions"])
                if not closure_ok:
                    raise AssertionError("Gate accounting closure failed")
                gate_rows.append(blank_row(
                    GATE_FIELDS, condition=cid, group_id=group_id,
                    frames=len(x),
                    empty_feature_frames=diagnostics_pred["empty_feature_frames"],
                    nonempty_feature_frames=(
                        len(x) - diagnostics_pred["empty_feature_frames"]),
                    threshold_peak_candidates=(
                        diagnostics_pred["threshold_candidates"]),
                    hat_removed=diagnostics_pred["hat_removed"],
                    nonempty_gate_removed=(
                        diagnostics_pred["nonempty_gate_removed"]),
                    predictions=diagnostics_pred["predictions"],
                    hat_gate_available=diagnostics_pred["hat_gate_available"],
                    closure_ok=int(closure_ok),
                ))
                analysis = sa.analyze_predictions(
                    cid, group_id, rows, fresh_refs)
                analysis["detections"] = rows
                stats[cid][group_id] = analysis
                if input_id in ("w0", "perturb"):
                    group_score_matrices[(input_id, model_id)] = (
                        sa.score_features(x, models[model_id]))
            del x, pcm
        for model_id in MODEL_IDS:
            diff = np.max(np.abs(
                group_score_matrices[("perturb", model_id)]
                - group_score_matrices[("w0", model_id)]))
            raw_score_diff[(group_id, model_id)] = float(diff)
        del window, group_score_matrices
    verify_frozen_models_files()
    input_rows.sort(key=lambda row: (
        int(row["input_order"]), GROUP_ORDER.index(row["group_id"])))
    if len(input_rows) != 27:
        raise AssertionError("Unexpected input row count")
    if len(gate_rows) != 27 * len(GROUP_ORDER):
        raise AssertionError("Unexpected gate row count")

    # Effective stats for routed conditions reuse their selected model predictions.
    stats_all = dict(stats)
    for condition in ROUTED_CONDITIONS:
        cid = condition["condition_id"]
        source = ROUTED_SOURCE[cid]
        stats_all[cid] = {group_id: stats[source][group_id]
                          for group_id in GROUP_ORDER}

    family_matching_rows = []
    onset_rows = []
    prediction_rows = []
    for cid in DIRECT_CONDITION_IDS:
        for group_id in GROUP_ORDER:
            analysis = stats[cid][group_id]
            family_matching_rows.extend(analysis["family_rows"])
            onset_rows.extend(analysis["onset_rows"])
            prediction_rows.extend(analysis["prediction_rows"])

    family_metrics = build_family_metrics(
        family_matching_rows, DIRECT_CONDITIONS)
    micro_metrics = build_micro_metrics(family_metrics, DIRECT_CONDITIONS)
    pair_long, pair_by_condition = build_pair_long(pairs34, stats)
    coverage_summary = build_coverage_summary(
        pair_by_condition, DIRECT_CONDITIONS)

    prediction_maps = defaultdict(dict)
    for cid in (row["condition_id"] for row in CONDITION_DEFS):
        for group_id in GROUP_ORDER:
            prediction_maps[cid][group_id] = prediction_key_map(
                stats_all[cid][group_id]["detections"])
    pred_diff_raw, pred_diff_snapshot, pred_diff_group, pred_diff_scope = (
        build_prediction_diff(prediction_maps))

    snapshot_metric_rows = build_snapshot_metric_rows(
        family_metrics, micro_metrics, coverage_summary)
    routing_snapshot_rows = build_routing_snapshot_rows(input_rows)
    snapshot_rows = (
        snapshot_metric_rows + pred_diff_snapshot + routing_snapshot_rows)

    # Per-condition metric index for switch cost and endpoint checks.
    metric_index = {}
    for row in snapshot_metric_rows:
        key = (row["row_type"], row["condition_id"], row["scope_id"],
               row["family"], row["vote_class"])
        if key in metric_index:
            raise AssertionError(f"Duplicate metric key: {key}")
        metric_index[key] = row
    if len({_row_key(row) for row in snapshot_rows}) != len(snapshot_rows):
        raise AssertionError("Duplicate snapshot row key")

    switch_rows = build_switch_cost(metric_index, pred_diff_scope)
    stability_rows = build_stability_rows(pred_diff_group, raw_score_diff)
    examples = build_examples(pairs34, stats_all, study36_raw["examples.csv"])

    raw = {
        "conditions.csv": [blank_row(
            CONDITION_FIELDS,
            **{field: condition[field] for field in (
                "condition_id", "condition_order", "label_zh",
                "condition_kind", "model_id", "input_id", "width",
                "input_kind", "route_mode", "source_condition")},
            input_order=INPUT_BY_ID[condition["input_id"]]["input_order"],
        ) for condition in CONDITION_DEFS],
        "models.csv": model_rows,
        "pcm_hashes.csv": pcm_rows,
        "inputs.csv": input_rows,
        "gate_summary.csv": gate_rows,
        "family_matching.csv": family_matching_rows,
        "matched_onsets.csv": onset_rows,
        "predictions.csv": prediction_rows,
        "pairs.csv": pair_long,
        "family_metrics.csv": family_metrics,
        "micro_metrics.csv": micro_metrics,
        "coverage_summary.csv": coverage_summary,
        "prediction_diff.csv": pred_diff_raw,
        "stability.csv": stability_rows,
        "switch_cost.csv": switch_rows,
        "examples.csv": examples,
    }
    alignment_rows = build_alignment_rows(
        raw, metric_index, study36_raw, pcm_rows, pairs34)
    raw["baseline_alignment.csv"] = alignment_rows
    if tuple(raw) != RAW_FILES:
        raise AssertionError("RAW_FILES order does not match built raw outputs")

    diagnostics = dict(
        alignment={row["check_id"]: int(row["items_compared"])
                   for row in alignment_rows},
        model_file_sha256={
            model_id: pf.sha256_bytes(model_files[model_id])
            for model_id in MODEL_IDS},
        route_selection=dict(EXPECTED_ROUTE),
        examples=[row["example_kind"] for row in examples],
        gate_total_empty=sum(
            int(row["empty_feature_frames"]) for row in gate_rows),
        gate_total_removed=sum(
            int(row["nonempty_gate_removed"]) for row in gate_rows),
    )
    return dict(
        summary_rows=snapshot_rows, raw=raw, diagnostics=diagnostics,
        groups=list(GROUP_ORDER),
    )


def ensure_fresh(path, label):
    path = Path(path)
    resolved = path.resolve()
    protected = (DATA.resolve(), STUDY34_ROOT.resolve(),
                 STUDY35_ROOT.resolve(), STUDY36_ROOT.resolve())
    for root in protected:
        if resolved == root or root in resolved.parents:
            raise ValueError(f"Refusing to target protected directory with {label}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{label} path is not a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(
                f"{label} directory is not empty; refusing to overwrite: {path}")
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


def _row_key(row):
    return (row["row_type"], row["condition_id"], row["comparison_model"],
            row["input_id"], row["scope_id"], row["family"], row["vote_class"])


def expected_main_keys():
    keys = []
    for condition in CONDITION_DEFS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                keys.append(("family", cid, "", condition["input_id"], sid,
                             family, ""))
            keys.append(("micro", cid, "", condition["input_id"], sid, "", ""))
            for vote_filter in VOTE_FILTERS:
                keys.append(("coverage", cid, "", condition["input_id"], sid,
                             "", vote_filter))
    for comparison_model in COMPARISON_MODELS:
        for spec in INPUT_SPECS:
            input_id = spec["input_id"]
            for scope in SCOPES:
                keys.append(("prediction_diff", "", comparison_model, input_id,
                             scope["scope_id"], "", ""))
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        for scope in SCOPES:
            keys.append(("routing", "", "", input_id, scope["scope_id"],
                         "", ""))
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

    snapshot_path = root / SNAPSHOT
    if not snapshot_path.is_file():
        raise FileNotFoundError(snapshot_path)
    rows = read_csv(SNAPSHOT, root)
    keys = expected_main_keys()
    require(len(rows) == len(keys), "main row count")
    require(tuple(rows[0].keys()) == MAIN_FIELDS, "main columns")
    observed = [_row_key(row) for row in rows]
    require(observed == keys, "main row order/keys")
    indexed = {_row_key(row): row for row in rows}
    metric_index = {}
    for row in rows:
        if row["row_type"] in ("family", "micro", "coverage"):
            metric_index[(
                row["row_type"], row["condition_id"], row["scope_id"],
                row["family"], row["vote_class"])] = row
    scope_meta = {scope["scope_id"]: scope_values(scope) for scope in SCOPES}
    scope_groups = {scope["scope_id"]: scope["groups"] for scope in SCOPES}
    chart_strings = {
        scope["scope_id"]: (
            "+".join(scope["groups"]), len([
                chart for group_id in scope["groups"]
                for chart in EXPECTED_GROUPS[group_id]]),
            "|".join([
                chart for group_id in scope["groups"]
                for chart in EXPECTED_GROUPS[group_id]]))
        for scope in SCOPES
    }

    # Metric / coverage rows.
    for condition in CONDITION_DEFS:
        cid = condition["condition_id"]
        meta = condition_meta(condition)
        for scope in SCOPES:
            sid = scope["scope_id"]
            groups_included, chart_count, charts = chart_strings[sid]
            for family in NAMES:
                row = metric_index[("family", cid, sid, family, "")]
                for field in CONDITION_META_FIELDS:
                    require(str(row[field]) == str(meta[field]),
                            f"condition meta {cid} {field}")
                require(row["scope_kind"] == ("summary" if sid == "G6+G2"
                                              else "group"), "scope kind")
                require(row["scope_id"] == sid, "scope id")
                require(row["groups_included"] == groups_included,
                        "groups included")
                require(row["chart_count"] == str(chart_count), "chart count")
                require(row["charts"] == charts, "charts")
                require(row["family"] in NAMES, "family name")
                require(row["vote_class"] == "", "family vote_class blank")
                require(all(row[field] == "" for field in COVERAGE_FIELDS),
                        "family coverage cells blank")
                require(all(row[field] == "" for field in (
                    *PRED_DIFF_FIELDS, *ROUTING_FIELDS)),
                    "family diff/routing cells blank")
                refs = int(row["reference_onsets"])
                playable = int(row["reference_playable_onsets"])
                background = int(row["reference_background_onsets"])
                predictions = int(row["predictions"])
                tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
                require(min(refs, playable, background, predictions,
                            tp, fp, fn) >= 0, "negative family metric")
                require(refs == playable + background, "family ref split")
                require(refs == tp + fn, "family FN closure")
                require(predictions == tp + fp, "family FP closure")
                require(rate_ok(row["precision"], tp, predictions),
                        "family precision")
                require(rate_ok(row["recall"], tp, refs), "family recall")
                require(rate_ok(row["f1"], 2 * tp, 2 * tp + fp + fn),
                        "family f1")
            micro = metric_index[("micro", cid, sid, "", "")]
            for field in CONDITION_META_FIELDS:
                require(str(micro[field]) == str(meta[field]),
                        f"micro meta {cid} {field}")
            require(micro["scope_id"] == sid, "micro scope")
            require(micro["groups_included"] == groups_included,
                    "micro groups")
            require(micro["charts"] == charts, "micro charts")
            require(micro["family"] == "" and micro["vote_class"] == "",
                    "micro blanks")
            require(all(micro[field] == "" for field in COVERAGE_FIELDS),
                    "micro coverage cells blank")
            require(all(micro[field] == "" for field in (
                *PRED_DIFF_FIELDS, *ROUTING_FIELDS)),
                "micro diff/routing cells blank")
            refs = int(micro["reference_onsets"])
            playable = int(micro["reference_playable_onsets"])
            background = int(micro["reference_background_onsets"])
            predictions = int(micro["predictions"])
            tp, fp, fn = int(micro["tp"]), int(micro["fp"]), int(micro["fn"])
            require(refs == playable + background, "micro ref split closure")
            require(refs == tp + fn, "micro FN closure")
            require(predictions == tp + fp, "micro FP closure")
            require(rate_ok(micro["precision"], tp, predictions),
                    "micro precision")
            require(rate_ok(micro["recall"], tp, refs), "micro recall")
            require(rate_ok(micro["f1"], 2 * tp, 2 * tp + fp + fn),
                    "micro f1")
            for vote_filter in VOTE_FILTERS:
                row = metric_index[("coverage", cid, sid, "", vote_filter)]
                for field in CONDITION_META_FIELDS:
                    require(str(row[field]) == str(meta[field]),
                            f"coverage meta {cid} {field}")
                require(row["scope_id"] == sid, "coverage scope")
                require(row["groups_included"] == groups_included,
                        "coverage groups")
                require(row["family"] == "", "coverage family blank")
                require(all(row[field] == "" for field in METRIC_FIELDS),
                        "coverage metric cells blank")
                require(all(row[field] == "" for field in (
                    *PRED_DIFF_FIELDS, *ROUTING_FIELDS)),
                    "coverage diff/routing cells blank")
                pairs = int(row["pairs"])
                both = int(row["both_detected"])
                only_one = int(row["only_one"])
                none = int(row["none_detected"])
                require(min(pairs, both, only_one, none) >= 0,
                        "negative coverage")
                require(both + only_one + none == pairs,
                        "coverage denominator closure")
                require(rate_ok(row["both_rate"], both, pairs),
                        "coverage both rate")
                require(rate_ok(row["only_one_rate"], only_one, pairs),
                        "coverage only_one rate")
                require(rate_ok(row["none_detected_rate"], none, pairs),
                        "coverage none rate")
                if vote_filter == "consistent":
                    require(row["only_one_selected"] != ""
                            and row["only_one_background"] != "",
                            "consistent split present")
                    selected = int(row["only_one_selected"])
                    background_only = int(row["only_one_background"])
                    require(selected + background_only == only_one,
                            "consistent only_one split closure")
                    require(selected >= 0 and background_only >= 0,
                            "consistent split negative")
                    require(rate_ok(row["only_one_selected_rate"],
                                    selected, pairs),
                            "only_selected rate")
                    require(rate_ok(row["only_one_background_rate"],
                                    background_only, pairs),
                            "only_background rate")
                else:
                    require(all(row[field] == "" for field in (
                        "only_one_selected", "only_one_background",
                        "only_one_selected_rate", "only_one_background_rate")),
                        "split fields blank outside consistent")

    # Micro sums and scope closures.
    for condition in CONDITION_DEFS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            fam_rows = [metric_index[("family", cid, sid, family, "")]
                        for family in NAMES]
            micro = metric_index[("micro", cid, sid, "", "")]
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions",
                    "tp", "fp", "fn"):
                require(int(micro[field]) == sum(int(row[field])
                                                 for row in fam_rows),
                        f"micro family sum {cid} {sid} {field}")
            all_row = metric_index[("coverage", cid, sid, "", "all")]
            class_rows = [metric_index[("coverage", cid, sid, "", vote_class)]
                          for vote_class in VOTE_CLASSES]
            for field in ("pairs", "both_detected", "only_one",
                          "none_detected"):
                require(int(all_row[field]) == sum(int(row[field])
                                                   for row in class_rows),
                        f"vote-class closure {cid} {sid} {field}")
        for scope_id in ("G6+G2",):
            g6 = metric_index[("micro", cid, "G6", "", "")]
            g2 = metric_index[("micro", cid, "G2", "", "")]
            combined = metric_index[("micro", cid, scope_id, "", "")]
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions",
                    "tp", "fp", "fn"):
                require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                        f"G6+G2 micro closure {cid} {field}")
            for family in NAMES:
                g6_row = metric_index[("family", cid, "G6", family, "")]
                g2_row = metric_index[("family", cid, "G2", family, "")]
                combined_fam = metric_index[
                    ("family", cid, scope_id, family, "")]
                for field in (
                        "reference_onsets", "reference_playable_onsets",
                        "reference_background_onsets", "predictions",
                        "tp", "fp", "fn"):
                    require(int(combined_fam[field]) ==
                            int(g6_row[field]) + int(g2_row[field]),
                            f"G6+G2 family closure {cid} {family} {field}")
            for vote_filter in VOTE_FILTERS:
                combined_cov = metric_index[
                    ("coverage", cid, scope_id, "", vote_filter)]
                g6_cov = metric_index[("coverage", cid, "G6", "", vote_filter)]
                g2_cov = metric_index[("coverage", cid, "G2", "", vote_filter)]
                for field in ("pairs", "both_detected", "only_one",
                              "only_one_selected", "only_one_background",
                              "none_detected"):
                    if g6_cov[field] == "" and g2_cov[field] == "":
                        require(combined_cov[field] == "",
                                "G6+G2 coverage blank closure")
                    else:
                        require(combined_cov[field] == str(
                            int(g6_cov[field]) + int(g2_cov[field])),
                            f"G6+G2 coverage closure {cid} {vote_filter} {field}")

    # Routed rows equal their source direct rows.
    for routed in ROUTED_CONDITIONS:
        cid = routed["condition_id"]
        source = ROUTED_SOURCE[cid]
        require(CONDITION_BY_ID[source]["model_id"] == routed["model_id"],
                "routed source model")
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                a = metric_index[("family", cid, sid, family, "")]
                b = metric_index[("family", source, sid, family, "")]
                for field in METRIC_FIELDS:
                    require(a[field] == b[field],
                            f"routed family equality {cid} {sid} {family} {field}")
            a = metric_index[("micro", cid, sid, "", "")]
            b = metric_index[("micro", source, sid, "", "")]
            for field in METRIC_FIELDS:
                require(a[field] == b[field],
                        f"routed micro equality {cid} {sid} {field}")
            for vote_filter in VOTE_FILTERS:
                a = metric_index[("coverage", cid, sid, "", vote_filter)]
                b = metric_index[("coverage", source, sid, "", vote_filter)]
                for field in COVERAGE_FIELDS:
                    require(a[field] == b[field],
                            f"routed coverage equality {cid} {sid} "
                            f"{vote_filter} {field}")

    # Prediction-diff rows.
    for row in rows:
        if row["row_type"] != "prediction_diff":
            continue
        comparison_model = row["comparison_model"]
        require(comparison_model in COMPARISON_MODELS, "diff comparison model")
        input_id = row["input_id"]
        require(input_id in INPUT_BY_ID, "diff input id")
        spec = INPUT_BY_ID[input_id]
        require(row["width"] == spec["width_text"], "diff width")
        require(row["input_kind"] == spec["input_kind"], "diff input kind")
        sid = row["scope_id"]
        require(sid in scope_meta, "diff scope id")
        require(row["condition_id"] == "", "diff condition blank")
        require(all(row[field] == "" for field in (
            "condition_id", "condition_order", "label_zh", "model_id",
            "route_mode", "source_condition")), "diff condition meta blank")
        for field, expected in scope_meta[sid].items():
            require(str(row[field]) == str(expected),
                    f"diff scope meta {field}")
        require(row["family"] == "" and row["vote_class"] == "",
                "diff family/vote blank")
        require(all(row[field] == "" for field in (
            *METRIC_FIELDS, *COVERAGE_FIELDS, *ROUTING_FIELDS)),
            "diff non-applicable blanks")
        expected_base = ("routed_w0" if comparison_model == "routed"
                         else f"{comparison_model}_w0")
        expected_input = (f"routed_{input_id}" if comparison_model == "routed"
                          else f"{comparison_model}_{input_id}")
        require(row["base_condition"] == expected_base, "diff base condition")
        require(row["input_condition"] == expected_input,
                "diff input condition")
        base_keys = int(row["base_keys"])
        input_keys = int(row["input_keys"])
        common = int(row["common_keys"])
        added = int(row["added_keys"])
        removed = int(row["removed_keys"])
        identical = int(row["identical_key_set"])
        require(min(base_keys, input_keys, common, added, removed) >= 0,
                "diff negative count")
        require(base_keys == common + removed, "diff base closure")
        require(input_keys == common + added, "diff input closure")
        require(identical == int(added == 0 and removed == 0),
                "diff identical flag")
        if common > 0:
            require(row["max_abs_score_diff"] != "", "diff score present")
            require(float(row["max_abs_score_diff"]) >= 0,
                    "diff score nonnegative")
        else:
            require(row["max_abs_score_diff"] == "", "diff score blank")
        if input_id == "w0":
            require(base_keys == input_keys == common, "diff w0 counts")
            require(added == 0 and removed == 0 and identical == 1,
                    "diff w0 identity")
            require(float(row["max_abs_score_diff"]) == 0.0,
                    "diff w0 score zero")
    for comparison_model in COMPARISON_MODELS:
        for spec in INPUT_SPECS:
            input_id = spec["input_id"]
            for scope_id in ("G6+G2",):
                combined = indexed[
                    ("prediction_diff", "", comparison_model, input_id,
                     scope_id, "", "")]
                g6 = indexed[
                    ("prediction_diff", "", comparison_model, input_id,
                     "G6", "", "")]
                g2 = indexed[
                    ("prediction_diff", "", comparison_model, input_id,
                     "G2", "", "")]
                for field in ("base_keys", "input_keys", "common_keys",
                              "added_keys", "removed_keys"):
                    require(int(combined[field]) ==
                            int(g6[field]) + int(g2[field]),
                            f"G6+G2 diff closure {comparison_model} "
                            f"{input_id} {field}")
                require(int(combined["identical_key_set"]) == int(
                    int(g6["identical_key_set"]) == 1
                    and int(g2["identical_key_set"]) == 1),
                    "G6+G2 diff identical closure")
                scores = [float(r["max_abs_score_diff"]) for r in (g6, g2)
                          if r["max_abs_score_diff"] != ""]
                expected_score = "" if not scores else f"{max(scores):.6f}"
                require(combined["max_abs_score_diff"] == expected_score,
                        "G6+G2 diff max score closure")

    # Routing rows.
    for row in rows:
        if row["row_type"] != "routing":
            continue
        input_id = row["input_id"]
        require(input_id in INPUT_BY_ID, "routing input id")
        spec = INPUT_BY_ID[input_id]
        sid = row["scope_id"]
        require(sid in scope_meta, "routing scope id")
        require(row["width"] == spec["width_text"], "routing width")
        require(row["input_kind"] == spec["input_kind"], "routing input kind")
        require(all(row[field] == "" for field in (
            "condition_id", "condition_order", "label_zh", "model_id")),
            "routing condition meta blank")
        for field, expected in scope_meta[sid].items():
            require(str(row[field]) == str(expected),
                    f"routing scope meta {field}")
        require(row["family"] == "" and row["vote_class"] == "",
                "routing family blank")
        require(all(row[field] == "" for field in (
            *METRIC_FIELDS, *COVERAGE_FIELDS, *PRED_DIFF_FIELDS)),
            "routing non-applicable blanks")
        require(row["scope_kind"] == ("summary" if sid == "G6+G2"
                                      else "group"), "routing scope kind")
        require(row["route_mode"] == "exact_equal_mono_else_orig",
                "routing route mode")
        require(row["routed_condition"] == f"routed_{input_id}",
                "routing routed condition")
        selected = EXPECTED_ROUTE[input_id]
        require(row["selected_model"] == selected, "routing selected model")
        require(row["source_condition"] == f"{selected}_{input_id}",
                "routing source condition")
        require(row["groups_agree"] == "1", "routing groups agree")
        identical = int(row["identical_channels"])
        mismatched = int(row["mismatched_samples"])
        max_diff = float(row["max_abs_channel_diff"])
        groups_in_scope = scope_groups[sid]
        if input_id == "w0":
            require(identical == 1 and mismatched == 0 and max_diff == 0.0,
                    "routing w0 exact equal")
        elif input_id == "perturb":
            require(identical == 0, "routing perturb not identical")
            require(mismatched == len(groups_in_scope),
                    "routing perturb single mismatched sample per group")
            require(0.0 < max_diff <= 2e-12,
                    "routing perturb max channel diff")
        else:
            require(identical == 0 and mismatched > 0 and max_diff > 0.0,
                    "routing width mismatch")
            if input_id == "w1":
                require(mismatched == len(groups_in_scope) * 4233040,
                        "routing w1 mismatched count")

    # Restore all Study 36 endpoint metrics (384 rows) from pinned snapshot.
    snapshot36 = DATA / pf.SNAPSHOT
    require(snapshot36.is_file(), "Study 36 snapshot missing")
    require(pf.sha256_bytes(snapshot36.read_bytes()) == STUDY36_SHA256,
            "Study 36 snapshot hash")
    rows36 = read_csv(pf.SNAPSHOT, DATA)
    require(len(rows36) == 384, "Study 36 row count")
    inverse = {value: key for key, value in ENDPOINT36_MAP.items()}
    checked = 0
    for base in rows36:
        row_type = base["row_type"]
        if row_type in ("family", "micro"):
            fields = METRIC_FIELDS
            family = base["family"] if row_type == "family" else ""
            vote_class = ""
        elif row_type == "coverage":
            fields = COVERAGE_FIELDS
            family = ""
            vote_class = base["vote_class"]
        else:
            raise ValueError("Unknown Study 36 row type")
        target = metric_index[(
            row_type, inverse[base["condition_id"]], base["scope_id"],
            family, vote_class)]
        for field in fields:
            require(str(target[field]) == str(base[field]),
                    "Study 36 endpoint metric closure")
        checked += 1
    require(checked == 384, "Study 36 endpoint count")

    print("Family/micro FP-FN closure: OK")
    print("Coverage closure and vote-class split: OK")
    print("Scope closure G6+G2: OK")
    print("Routed equality closure: OK")
    print("Prediction-diff closure: OK")
    print("Fixed-width routing boundary and perturb single-sample check: OK")
    print("Pinned Study 34/35/36 endpoint closure: OK")
    print("OK - voice width: 36 conditions x 4 scopes, 3855 unique pairs, "
          "9 inputs")


def print_report(result):
    raw = result["raw"]
    alignment = raw["baseline_alignment.csv"]
    print("Frozen models; no threshold selection; synthetic widths only")
    print("Alignment:")
    for row in alignment:
        print(f"  {row['check_id']}: {row['items_compared']} items, "
              f"mismatches={row['mismatches']} ({row['result']})")
    print("Input routing (G6/G2/G1 all agree; perturb adds 1e-12 to one sample):")
    for spec in INPUT_SPECS:
        rows = [row for row in raw["inputs.csv"]
                if row["input_id"] == spec["input_id"]]
        selected = sorted({row["selected_model"] for row in rows})
        mismatched = sorted({row["mismatched_samples"] for row in rows})
        print(f"  {spec['input_id']}: selected={','.join(selected)} "
              f"identical={rows[0]['identical_channels']} "
              f"mismatched={','.join(str(value) for value in mismatched)} "
              f"ratio={rows[0]['side_mid_rms_ratio']} "
              f"nominal={rows[0]['nominal_side_mid_ratio']}")
    print("G6+G2 micro and coverage by condition:")
    index = {}
    for row in result["summary_rows"]:
        if row["row_type"] in ("micro", "coverage"):
            index[(row["row_type"], row["condition_id"], row["scope_id"],
                   row["vote_class"])] = row
    for condition in CONDITION_DEFS:
        cid = condition["condition_id"]
        micro = index[("micro", cid, "G6+G2", "")]
        all_cov = index[("coverage", cid, "G6+G2", "all")]
        conf = index[("coverage", cid, "G6+G2", "conflict")]
        print(f"  {cid}: P={micro['precision']} R={micro['recall']} "
              f"F1={micro['f1']} TP={micro['tp']} FP={micro['fp']} "
              f"FN={micro['fn']} | all both/only/none="
              f"{all_cov['both_detected']}/{all_cov['only_one']}/"
              f"{all_cov['none_detected']} | conflict both/only/none="
              f"{conf['both_detected']}/{conf['only_one']}/"
              f"{conf['none_detected']}")
    print("Perturbation stability (same model, w0 -> perturb):")
    for row in raw["stability.csv"]:
        print(f"  {row['model_id']}/{row['group_id']}: added="
              f"{row['added_keys']} removed={row['removed_keys']} "
              f"identical={row['identical_key_set']} "
              f"max_score_diff={row['max_abs_prediction_score_diff']} "
              f"max_raw_score_diff={row['max_abs_raw_score_diff']}")
    print("Route switch cost:")
    for row in raw["switch_cost.csv"]:
        print(f"  {row['comparison_id']}/{row['scope_id']}: "
              f"F1 {row['from_f1']}->{row['to_f1']} "
              f"delta={row['delta_f1']} added={row['added_keys']} "
              f"removed={row['removed_keys']}")
    kinds = []
    for row in raw["examples.csv"]:
        if row["example_kind"] not in kinds:
            kinds.append(row["example_kind"])
    print("Examples:", ", ".join(kinds))
    diag = result["diagnostics"]
    print("Gate empty frames/removed:", diag["gate_total_empty"],
          diag["gate_total_removed"])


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
