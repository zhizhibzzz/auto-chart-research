"""Study 38: single equal-weight multi-width synthetic fit, no routing.

Reuses Study 36's synthetic generator, centered ridge solve and per-input
threshold calibration.  For each synthetic training seed 11-14 the same PCM is
transformed by Study 37's fixed-width formula at five equally weighted widths
0, 0.25, 0.5, 0.75, 1; all five 4000-frame features blocks are stacked into
one centered ridge fit with penalty 50 (5 x 10 per-event regularization).  The
shared per-family thresholds are selected on synthetic calibration seed 15 by
matching each of the five widths separately against the same references and
summing TP, predictions and 5x references.  No real chart audio or labels are
used for training or calibration.  The frozen weights are evaluated read-only
on all nine Study 37 inputs (eight widths plus a single-sample +1e-12
perturbation) on the three original First Time 96 s windows, with no routing.
Study 34/35/36/37 pinned baselines and archived Study 37 controls are verified
by keys and SHA-256 and reused for comparisons.
"""
import argparse
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import choice_conflicts as cc
import listening
import mix_choice_coverage as mc
import paired_voice_fit as pf
import side_ablation as sa
import voice_audio
import voice_width as vw
from reproduce import read_csv, write_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROJECT = ROOT.parent
DEFAULT_MODEL = PROJECT / "local" / "voices.npz"
STUDY34_ROOT = PROJECT / "local" / "mix-choice-34"
STUDY35_ROOT = PROJECT / "local" / "side-ablation-35"
STUDY36_ROOT = PROJECT / "local" / "paired-voice-36"
STUDY37_ROOT = PROJECT / "local" / "voice-width-37"
STUDY37_RAW = STUDY37_ROOT / "build" / "raw"
AUDIT_ROOT = PROJECT / "local" / "width-voice-38"
SNAPSHOT = "width_voice_fit.csv"

STUDY37_SNAPSHOT_SHA256 = (
    "ea63ad6bcb3b8838c9dddb2b88e9fb0258eacdfd0570eaa12cfbf833f463e771")
STUDY37_SNAPSHOT_BYTES = 387198
STUDY37_SNAPSHOT_ROWS = 1908
STUDY37_RAW_SPECS = {
    "models.csv": (
        "87b5161241e7b2bf8c61cddb478b3e76e3bade28d5476a22eedac5d4ccc11620",
        3, vw.MODEL_FIELDS),
    "pcm_hashes.csv": (
        "05263cbd067d198d6d71a1fe3d3148cf35e4bb9132d8680357c6aa4f6b7ed518",
        3, vw.PCM_FIELDS),
    "inputs.csv": (
        "ad427de6293b9b87c0d715ba3b81d4594b957832d31bbd7c953cd7eaca1287e3",
        27, vw.INPUT_FIELDS),
    "pairs.csv": (
        "1b9a7fc943809431b66d863192dea4076f0fdb734e170df8a84953785e4b020d",
        104085, vw.PAIR_LONG_FIELDS),
    "prediction_diff.csv": (
        "85e9969f0d1ce452f5bb35abf6e85ee469b0560b98133e1aef1ed98a8d50971d",
        108, vw.PRED_DIFF_RAW_FIELDS),
}

MODEL_ID = "multi"
MODEL_LABEL = "多宽度单模型"
MODEL_FILE_NAME = "multi.npz"
NAMES = tuple(voice_audio.NAMES)
GROUP_ORDER = ("G6", "G2", "G1")
EXPECTED_GROUPS = mc.EXPECTED_GROUPS
SCOPES = sa.SCOPES
VOTE_CLASSES = ("consistent", "conflict", "no_vote")
VOTE_FILTERS = ("all",) + VOTE_CLASSES
COVERAGES = ("both", "only_one", "none")
STATES = ("both", "only_selected", "only_background", "none")
FEATURE_DIM = sa.FEATURE_DIM
PAIR_BASE_FIELDS = sa.PAIR_BASE_FIELDS
STATE_SUFFIXES = sa.STATE_SUFFIXES

TRAIN_SEEDS = pf.TRAIN_SEEDS
CALIB_SEED = pf.CALIB_SEED
TRAIN_WIDTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRAIN_WIDTH_TEXT = ("0", "0.25", "0.5", "0.75", "1")
WIDTH_PENALTY = 50.0
CALIB_TOLERANCE_FRAMES = pf.CALIB_TOLERANCE_FRAMES
TRAIN_BLOCK_ROWS = 4000
TRAIN_ROWS = len(TRAIN_SEEDS) * len(TRAIN_WIDTHS) * TRAIN_BLOCK_ROWS

INPUT_SPECS = vw.INPUT_SPECS
INPUT_BY_ID = vw.INPUT_BY_ID
INPUT_IDS = vw.INPUT_IDS
WIDTH_INPUT_IDS = tuple(
    spec["input_id"] for spec in INPUT_SPECS
    if spec["input_kind"] == "width")
WIDTH_INPUT_BY_ID = {input_id: INPUT_BY_ID[input_id]
                     for input_id in WIDTH_INPUT_IDS}
PERTURB_INPUT_ID = "perturb"

TRAIN_WIDTH_SPECS = tuple(
    dict(input_id=f"w{text}", input_order=index + 1, width=width,
         width_text=text, input_kind="width", label_zh=f"训练宽度 w={text}")
    for index, (width, text) in enumerate(zip(TRAIN_WIDTHS, TRAIN_WIDTH_TEXT)))
TRAIN_SPEC_BY_WIDTH = {spec["width"]: spec for spec in TRAIN_WIDTH_SPECS}


def _build_conditions():
    rows = []
    for index, spec in enumerate(INPUT_SPECS):
        rows.append(dict(
            condition_id=f"{MODEL_ID}_{spec['input_id']}",
            condition_order=index + 1,
            label_zh=f"{MODEL_LABEL}·{spec['label_zh']}",
            model_id=MODEL_ID,
            input_id=spec["input_id"],
            input_order=spec["input_order"],
            width=spec["width_text"],
            input_kind=spec["input_kind"],
            route_mode="none",
            source_condition="",
        ))
    return tuple(rows)


CONDITIONS = _build_conditions()
CONDITION_BY_ID = {row["condition_id"]: row for row in CONDITIONS}
CONDITION_IDS = tuple(row["condition_id"] for row in CONDITIONS)
REFERENCE_MODELS = ("joint", "orig", "mono", "routed")
SUMMARY_MODELS = (MODEL_ID,) + REFERENCE_MODELS
EXAMPLE_DISPLAY_CONDITIONS = (
    "multi_w0", "multi_w1e-6", "multi_w0.25", "multi_w0.5", "multi_w0.75",
    "multi_w1", "multi_perturb",
    "joint_w0", "joint_w1", "orig_w1", "mono_w0",
    "routed_w0", "routed_w1e-6", "routed_perturb",
)

TRAINING_WIDTH_FIELDS = (
    "seed", "role", "width", "frames", "feature_dim",
    "total_positive_labels", "label_counts", "pcm_sha256", "labels_sha256",
    "features_sha256", "side_columns_nonzero", "side_max_abs",
)
MODEL_FIELDS = (
    "model_id", "label_zh", "model_file", "model_file_bytes",
    "model_file_sha256", "weights_sha256", "center_sha256", "bias_sha256",
    "thresholds_sha256", "weights_frobenius_norm", "max_abs_weight",
    "thresholds", "train_seeds", "calibration_seed", "train_widths",
    "train_rows", "ridge_lambda", "frozen_before_eval", "note",
)
THRESHOLD_FIELDS = (
    "model_id", "family", "threshold", "grid_min", "grid_max", "grid_steps",
    "tie_rule", "calibration_inputs", "calibration_widths",
    "calibration_hits", "calibration_predictions",
    "calibration_references", "calibration_f1",
)
CONDITION_FIELDS = (
    "condition_id", "condition_order", "label_zh", "model_id", "input_id",
    "input_order", "width", "input_kind", "route_mode", "source_condition",
)
PCM_FIELDS = sa.PCM_FIELDS
INPUT_FIELDS = (
    "group_id", "input_id", "input_order", "width", "input_kind", "frames",
    "pcm_sha256", "side_mid_rms_ratio", "nominal_side_mid_ratio",
    "max_abs_mid_error", "max_abs_side_error", "max_abs_channel_diff",
    "peak_abs_input", "perturb_changed_samples", "max_abs_sample_change",
    "first_right_sample_delta", "changed_sample_location",
    "identical_channels", "mismatched_samples",
)
INPUT_REFERENCE_COMPARE_FIELDS = (
    "group_id", "input_id", "input_order", "width", "input_kind", "frames",
    "pcm_sha256", "side_mid_rms_ratio", "nominal_side_mid_ratio",
    "max_abs_mid_error", "max_abs_side_error", "max_abs_channel_diff",
    "peak_abs_input", "perturb_changed_samples", "max_abs_sample_change",
    "first_right_sample_delta", "changed_sample_location",
    "identical_channels", "mismatched_samples",
)
GATE_FIELDS = sa.GATE_FIELDS
FAMILY_MATCH_FIELDS = sa.FAMILY_MATCH_FIELDS
ONSET_FIELDS = sa.ONSET_FIELDS
PREDICTION_FIELDS = sa.PREDICTION_FIELDS
PAIR_LONG_FIELDS = vw.PAIR_LONG_FIELDS
FAMILY_SUMMARY_FIELDS = vw.FAMILY_SUMMARY_FIELDS
MICRO_FIELDS = vw.MICRO_FIELDS
COVERAGE_SUMMARY_FIELDS = vw.COVERAGE_SUMMARY_FIELDS
PRED_DIFF_RAW_FIELDS = vw.PRED_DIFF_RAW_FIELDS
STABILITY_FIELDS = vw.STABILITY_FIELDS
METRIC_FIELDS = vw.METRIC_FIELDS
COVERAGE_FIELDS = vw.COVERAGE_FIELDS
SCOPE_FIELDS = vw.SCOPE_FIELDS
ALIGNMENT_FIELDS = vw.ALIGNMENT_FIELDS
EXAMPLE_FIELDS = (
    "example_kind", "note", "group_id", "group_size", "measure", "fraction",
    "frame_offset", "time_ms", "family_a", "family_b", "vote_class", "votes_a",
    "votes_b", "selected_family", "chart_directions", "condition_id",
    "model_id", "input_id", "width", "input_kind", "route_mode",
    "source_condition", "detect_a", "detect_b", "coverage", "only_family",
    "only_role", "state",
)
SNAPSHOT_FIELDS = (
    "row_type", "model_id", "reference_model", "condition_id",
    "reference_condition_id", "condition_order", "label_zh", "input_id",
    "input_order", "width", "input_kind", "route_mode", *SCOPE_FIELDS,
    "family", "vote_class", *METRIC_FIELDS, *COVERAGE_FIELDS,
    *PRED_DIFF_RAW_FIELDS[0:1], *PRED_DIFF_RAW_FIELDS[6:],
    "reference_precision", "reference_recall", "reference_f1",
    "delta_precision", "delta_recall", "delta_f1",
    "delta_predictions", "delta_tp", "delta_fp", "delta_fn",
    "reference_pairs", "reference_both", "reference_only_one",
    "reference_none", "delta_both", "delta_only_one", "delta_none",
    "reference_only_one_selected", "reference_only_one_background",
    "delta_only_one_selected", "delta_only_one_background",
    "reference_both_rate", "reference_only_one_rate", "reference_none_rate",
    "delta_both_rate", "delta_only_one_rate", "delta_none_rate",
    "width_count", "widths_included", "mean_precision", "mean_recall",
    "mean_f1", "worst_f1", "worst_input_id", "worst_width",
)
RAW_FILES = (
    "training_widths.csv", "models.csv", "thresholds.csv", "conditions.csv",
    "pcm_hashes.csv", "inputs.csv", "gate_summary.csv", "family_matching.csv",
    "matched_onsets.csv", "predictions.csv", "pairs.csv",
    "family_metrics.csv", "micro_metrics.csv", "coverage_summary.csv",
    "prediction_diff.csv", "stability.csv", "examples.csv",
    "baseline_alignment.csv",
)


def blank_row(fields, **values):
    return vw.blank_row(fields, **values)


def fmt(value, digits=12):
    return vw.fmt(value, digits)


def scope_values(scope):
    return vw.scope_values(scope)


def sha256_bytes(data):
    return pf.sha256_bytes(data)


def array_sha256(array):
    return pf.array_sha256(array)


def training_width_pcm(pcm, width):
    """Apply Study 37's fixed-width formula to a synthetic stereo PCM."""
    width = float(width)
    if width not in TRAIN_SPEC_BY_WIDTH:
        raise ValueError(f"Width not in fixed training grid: {width}")
    pcm = np.asarray(pcm)
    if (pcm.ndim != 2 or pcm.shape[1] != 2 or not len(pcm)
            or pcm.dtype.kind != "f" or pcm.dtype.itemsize != 8):
        raise ValueError("Expected nonempty float64 stereo PCM")
    transformed, _info = vw.construct_input(pcm, TRAIN_SPEC_BY_WIDTH[width])
    return transformed


def width_feature_blocks(pcm, x_stereo, x_mono):
    """Return the five fixed-width feature blocks for one synthetic PCM."""
    pcm = np.asarray(pcm)
    if pcm.ndim != 2 or pcm.shape[1] != 2 or not len(pcm):
        raise ValueError("Expected nonempty stereo PCM")
    blocks = {}
    for spec in TRAIN_WIDTH_SPECS:
        width = float(spec["width"])
        if width == 0.0:
            features = np.asarray(x_mono)
        elif width == 1.0:
            features = np.asarray(x_stereo)
        else:
            features = voice_audio.features(
                training_width_pcm(pcm, width), listening.RATE)
        features = np.asarray(features)
        if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
            raise ValueError(f"Unexpected width feature shape: {width}")
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite synthetic features: width={width}")
        blocks[width] = features
    return blocks


def build_training_data(sounds):
    """Synthetic seeds 11-15; transforms each seed's same PCM to 5 widths."""
    rows = []
    data = {}
    side_mask = sa.side_column_mask()
    expected_frames = TRAIN_BLOCK_ROWS
    for seed in TRAIN_SEEDS + (CALIB_SEED,):
        pcm, y, x_stereo, x_mono = pf.synthetic_pair(sounds, seed)
        pcm = np.ascontiguousarray(pcm, dtype="<f8")
        if pcm.shape != (listening.RATE * 40, 2):
            raise ValueError(f"Unexpected synthetic PCM shape: {seed}")
        if y.shape != (expected_frames, len(NAMES)):
            raise ValueError(f"Unexpected synthetic label shape: {seed}")
        if (x_stereo.shape != (expected_frames, FEATURE_DIM)
                or x_mono.shape != (expected_frames, FEATURE_DIM)):
            raise ValueError(f"Unexpected synthetic feature shape: {seed}")
        if not (np.isfinite(x_stereo).all() and np.isfinite(x_mono).all()):
            raise ValueError(f"Non-finite synthetic features: {seed}")
        features = width_feature_blocks(pcm, x_stereo, x_mono)
        if np.any(features[0.0][:, side_mask] != 0.0):
            raise ValueError("w=0 synthetic features have nonzero Side")
        for width in TRAIN_WIDTHS:
            if width > 0.0 and not np.any(
                    features[width][:, side_mask] != 0.0):
                raise ValueError(f"w={width} synthetic features have zero Side")
        pcm_digest = array_sha256(pcm)
        labels_digest = array_sha256(y)
        label_counts = "|".join(
            f"{name}:{int(y[:, i].sum())}" for i, name in enumerate(NAMES))
        role = "train" if seed in TRAIN_SEEDS else "calibration"
        for spec in TRAIN_WIDTH_SPECS:
            width = float(spec["width"])
            block = features[width]
            side_values = block[:, side_mask]
            rows.append(blank_row(
                TRAINING_WIDTH_FIELDS, seed=seed, role=role,
                width=spec["width_text"], frames=len(y),
                feature_dim=FEATURE_DIM,
                total_positive_labels=int(y.sum()),
                label_counts=label_counts, pcm_sha256=pcm_digest,
                labels_sha256=labels_digest,
                features_sha256=array_sha256(block),
                side_columns_nonzero=int(
                    np.count_nonzero(np.any(side_values != 0.0, axis=0))),
                side_max_abs=fmt(float(np.max(np.abs(side_values)))),
            ))
        data[seed] = dict(pcm=pcm, y=y, x_by_width=features)
    return rows, data


def fit_width_model(training_data):
    """Equal-weight five-width centered ridge (lambda 50) + seed-15 calibration."""
    x_blocks, y_blocks = [], []
    for seed in TRAIN_SEEDS:
        block = training_data[seed]
        for width in TRAIN_WIDTHS:
            if width not in block["x_by_width"]:
                raise ValueError(f"Missing training width {width} for seed {seed}")
            x_blocks.append(block["x_by_width"][width])
            y_blocks.append(block["y"])
    params = pf.fit_ridge_model(x_blocks, y_blocks, WIDTH_PENALTY)
    calibration = training_data[CALIB_SEED]
    scores = [
        pf.score_params(calibration["x_by_width"][width], params)
        for width in TRAIN_WIDTHS
    ]
    thresholds, records = pf.calibrate_thresholds(scores, calibration["y"])
    model = dict(names=np.array(NAMES), **params, thresholds=thresholds)
    return model, records


def build_model_rows(model, model_bytes):
    thresholds = "|".join(
        f"{float(value):.12f}" for value in model["thresholds"])
    return [blank_row(
        MODEL_FIELDS, model_id=MODEL_ID, label_zh=MODEL_LABEL,
        model_file=MODEL_FILE_NAME, model_file_bytes=len(model_bytes),
        model_file_sha256=sha256_bytes(model_bytes),
        weights_sha256=array_sha256(model["weights"]),
        center_sha256=array_sha256(model["center"]),
        bias_sha256=array_sha256(model["bias"]),
        thresholds_sha256=array_sha256(model["thresholds"]),
        weights_frobenius_norm=f"{float(np.linalg.norm(model['weights'])):.12f}",
        max_abs_weight=f"{float(np.max(np.abs(model['weights']))):.12f}",
        thresholds=thresholds,
        train_seeds="|".join(str(seed) for seed in TRAIN_SEEDS),
        calibration_seed=str(CALIB_SEED),
        train_widths="|".join(TRAIN_WIDTH_TEXT),
        train_rows=str(TRAIN_ROWS), ridge_lambda="50",
        frozen_before_eval=1,
        note="equal-weight 5-width stack; weights serialized/frozen before eval; "
             "shared thresholds calibrated per width then summed on seed 15",
    )]


def build_threshold_rows(records):
    grid = pf.threshold_grid()
    rows = []
    label = ("synthetic seed15 widths 0|0.25|0.5|0.75|1 "
             "(per-width match, summed)")
    for family, record in zip(NAMES, records):
        if record["family"] != family:
            raise AssertionError("Threshold record family order mismatch")
        rows.append(blank_row(
            THRESHOLD_FIELDS, model_id=MODEL_ID, family=family,
            threshold=f"{float(record['threshold']):.12f}",
            grid_min=f"{float(grid[0]):.2f}",
            grid_max=f"{float(grid[-1]):.2f}",
            grid_steps=len(grid),
            tie_rule="first maximum on ascending grid",
            calibration_inputs=label,
            calibration_widths="|".join(TRAIN_WIDTH_TEXT),
            calibration_hits=record["hits"],
            calibration_predictions=record["predictions"],
            calibration_references=record["references"],
            calibration_f1=pf.ratio(
                2 * record["hits"],
                record["predictions"] + record["references"]),
        ))
    return rows


def load_reference_snapshot():
    """Load pinned Study 37 snapshot and verify bytes, header, keys and index."""
    path = DATA / vw.SNAPSHOT
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    if len(raw) != STUDY37_SNAPSHOT_BYTES:
        raise ValueError("Unexpected Study 37 snapshot byte size")
    if sha256_bytes(raw) != STUDY37_SNAPSHOT_SHA256:
        raise ValueError("Unexpected Study 37 snapshot SHA-256")
    rows = read_csv(vw.SNAPSHOT, DATA)
    if len(rows) != STUDY37_SNAPSHOT_ROWS:
        raise ValueError("Unexpected Study 37 snapshot row count")
    if tuple(rows[0].keys()) != vw.MAIN_FIELDS:
        raise ValueError("Unexpected Study 37 snapshot columns")
    if [vw._row_key(row) for row in rows] != vw.expected_main_keys():
        raise ValueError("Study 37 snapshot key/order mismatch")
    build_path = STUDY37_ROOT / "build" / vw.SNAPSHOT
    if not build_path.is_file():
        raise FileNotFoundError(build_path)
    if build_path.read_bytes() != raw:
        raise ValueError("Study 37 build snapshot differs from pinned snapshot")
    metric_index = {}
    pred_diff_index = {}
    routing_count = 0
    for row in rows:
        row_type = row["row_type"]
        if row_type in ("family", "micro", "coverage"):
            key = (row_type, row["condition_id"], row["scope_id"],
                   row["family"], row["vote_class"])
            if key in metric_index:
                raise ValueError(f"Duplicate Study 37 metric key: {key}")
            metric_index[key] = row
        elif row_type == "prediction_diff":
            key = (row["comparison_model"], row["input_id"], row["scope_id"])
            if key in pred_diff_index:
                raise ValueError(f"Duplicate Study 37 prediction diff key: {key}")
            pred_diff_index[key] = row
        elif row_type == "routing":
            routing_count += 1
        else:
            raise ValueError(f"Unexpected Study 37 row type: {row_type}")
    if len(metric_index) != 36 * 4 * 12:
        raise ValueError("Unexpected Study 37 metric row count")
    if len(pred_diff_index) != 4 * 9 * 4:
        raise ValueError("Unexpected Study 37 prediction diff row count")
    if routing_count != 9 * 4:
        raise ValueError("Unexpected Study 37 routing row count")
    return rows, metric_index, pred_diff_index


def load_reference_raw():
    """Load pinned Study 37 raw details and verify hashes, keys and closures."""
    loaded = {}
    for name, (digest, nrows, fields) in STUDY37_RAW_SPECS.items():
        path = STUDY37_RAW / name
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = path.read_bytes()
        if sha256_bytes(raw) != digest:
            raise ValueError(f"Study 37 raw SHA-256 mismatch: {name}")
        rows = read_csv(name, STUDY37_RAW)
        if len(rows) != nrows:
            raise ValueError(f"Study 37 raw row count mismatch: {name}")
        if tuple(rows[0].keys()) != tuple(fields):
            raise ValueError(f"Study 37 raw columns mismatch: {name}")
        loaded[name] = rows

    models = {row["model_id"]: row for row in loaded["models.csv"]}
    if set(models) != set(vw.MODEL_IDS):
        raise ValueError("Unexpected Study 37 model rows")
    for model_id in vw.MODEL_IDS:
        if models[model_id]["model_file_sha256"] != vw.MODEL_SHA256[model_id]:
            raise ValueError(f"Study 37 model hash mismatch: {model_id}")

    pcm_rows = {row["group_id"]: row for row in loaded["pcm_hashes.csv"]}
    if set(pcm_rows) != set(GROUP_ORDER):
        raise ValueError("Unexpected Study 37 PCM rows")
    for group_id in GROUP_ORDER:
        if pcm_rows[group_id]["pcm_sha256"] != mc.EXPECTED_PCM_SHA256[group_id]:
            raise ValueError(f"Study 37 PCM hash mismatch: {group_id}")

    inputs = {(row["group_id"], row["input_id"]): row
              for row in loaded["inputs.csv"]}
    expected_input_keys = {(group_id, input_id)
                           for group_id in GROUP_ORDER
                           for input_id in INPUT_IDS}
    if len(inputs) != 27 or set(inputs) != expected_input_keys:
        raise ValueError("Unexpected Study 37 input keys")

    pair_keys = set()
    pair_conditions = set()
    for row in loaded["pairs.csv"]:
        pair_conditions.add(row["condition"])
        key = (row["condition"], row["group_id"], str(row["measure"]),
               row["fraction"], row["family_a"], row["family_b"])
        if key in pair_keys:
            raise ValueError(f"Duplicate Study 37 raw pair key: {key}")
        pair_keys.add(key)
    if pair_conditions != set(vw.DIRECT_CONDITION_IDS):
        raise ValueError("Unexpected Study 37 raw pair conditions")
    if len(pair_keys) != len(vw.DIRECT_CONDITION_IDS) * 3855:
        raise ValueError("Unexpected Study 37 raw pair row count")

    for row in loaded["prediction_diff.csv"]:
        base_keys = int(row["base_keys"])
        input_keys = int(row["input_keys"])
        common = int(row["common_keys"])
        added = int(row["added_keys"])
        removed = int(row["removed_keys"])
        if min(base_keys, input_keys, common, added, removed) < 0:
            raise ValueError("Negative Study 37 prediction diff count")
        if base_keys != common + removed or input_keys != common + added:
            raise ValueError("Study 37 prediction diff closure failed")
        if int(row["identical_key_set"]) != int(added == 0 and removed == 0):
            raise ValueError("Study 37 prediction diff identical flag mismatch")
    return loaded


def validate_reference_raw(ref_raw, ref_rows, ref_metric_index,
                           ref_pred_index, pairs34, our_input_rows):
    """Cross-check archived Study 37 raw details against pinned snapshot/keys."""
    counts = {}

    # Inputs: all shared construction/diagnostic fields match Study 37.
    ref_inputs = {(row["group_id"], row["input_id"]): row
                  for row in ref_raw["inputs.csv"]}
    checked = 0
    for row in our_input_rows:
        base = ref_inputs[(row["group_id"], row["input_id"])]
        for field in INPUT_REFERENCE_COMPARE_FIELDS:
            if str(row[field]) != str(base[field]):
                raise ValueError(
                    f"Study 37 input mismatch: {row['group_id']}/"
                    f"{row['input_id']}/{field}")
        checked += 1
    if checked != 27:
        raise AssertionError("Unexpected Study 37 input comparison count")
    counts["inputs"] = checked

    # Pairs: every archived control pair base row equals the pinned 34 pairs.
    base_by_key = {
        (row["group_id"], str(row["measure"]), row["fraction"],
         row["family_a"], row["family_b"]): row
        for row in pairs34}
    if len(base_by_key) != 3855:
        raise ValueError("Unexpected Study 34 pair key count")
    checked = 0
    seen = defaultdict(set)
    for row in ref_raw["pairs.csv"]:
        key = (row["group_id"], str(row["measure"]), row["fraction"],
               row["family_a"], row["family_b"])
        base = base_by_key.get(key)
        if base is None:
            raise ValueError(f"Study 37 pair key not in Study 34: {key}")
        for field in PAIR_BASE_FIELDS:
            if str(row[field]) != str(base[field]):
                raise ValueError(
                    f"Study 37 pair base mismatch: {key}/{field}")
        seen[row["condition"]].add(key)
        checked += 1
    if checked != len(ref_raw["pairs.csv"]):
        raise AssertionError("Study 37 raw pair count mismatch")
    for condition_id in vw.DIRECT_CONDITION_IDS:
        if seen[condition_id] != set(base_by_key):
            raise ValueError(
                f"Study 37 raw pair coverage mismatch: {condition_id}")
    counts["raw_pairs"] = checked

    # Raw prediction differences close and reconcile to the snapshot G6+G2 rows.
    checked = 0
    for row in ref_raw["prediction_diff.csv"]:
        checked += 1
    counts["prediction_diff_raw"] = checked
    checked = 0
    by_key = defaultdict(dict)
    for row in ref_raw["prediction_diff.csv"]:
        by_key[(row["comparison_model"], row["input_id"])][row["group_id"]] = row
    for comparison_model in vw.COMPARISON_MODELS:
        for spec in INPUT_SPECS:
            input_id = spec["input_id"]
            part = by_key[(comparison_model, input_id)]
            if set(part) != set(GROUP_ORDER):
                raise ValueError("Study 37 raw prediction diff group mismatch")
            agg = vw.aggregate_prediction_diff(
                [part[group_id] for group_id in GROUP_ORDER
                 if group_id in ("G6", "G2")])
            snapshot_row = ref_pred_index[
                (comparison_model, input_id, "G6+G2")]
            first = part["G6"]
            if snapshot_row["base_condition"] != first["base_condition"]:
                raise ValueError("Study 37 prediction diff base mismatch")
            if snapshot_row["input_condition"] != first["input_condition"]:
                raise ValueError("Study 37 prediction diff input mismatch")
            for field in (
                    "base_keys", "input_keys", "common_keys", "added_keys",
                    "removed_keys", "identical_key_set", "max_abs_score_diff"):
                if str(snapshot_row[field]) != str(agg[field]):
                    raise ValueError(
                        f"Study 37 prediction diff reconcile mismatch: "
                        f"{comparison_model}/{input_id}/{field}")
            checked += 1
    if checked != 4 * 9:
        raise AssertionError("Study 37 prediction diff reconcile count")
    counts["prediction_diff_snapshot"] = checked

    # Routed rows copy their exact-equality-selected direct source rows.
    checked = 0
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        routed_cid = f"routed_{input_id}"
        source_cid = f"mono_{input_id}" if input_id == "w0" else f"orig_{input_id}"
        for scope in SCOPES:
            scope_id = scope["scope_id"]
            for family in NAMES:
                left = ref_metric_index[
                    ("family", routed_cid, scope_id, family, "")]
                right = ref_metric_index[
                    ("family", source_cid, scope_id, family, "")]
                for field in METRIC_FIELDS:
                    if str(left[field]) != str(right[field]):
                        raise ValueError(
                            f"Study 37 routed family mismatch: "
                            f"{routed_cid}/{scope_id}/{family}/{field}")
                checked += 1
            left = ref_metric_index[("micro", routed_cid, scope_id, "", "")]
            right = ref_metric_index[("micro", source_cid, scope_id, "", "")]
            for field in METRIC_FIELDS:
                if str(left[field]) != str(right[field]):
                    raise ValueError(
                        f"Study 37 routed micro mismatch: "
                        f"{routed_cid}/{scope_id}/{field}")
            checked += 1
            for vote_filter in VOTE_FILTERS:
                left = ref_metric_index[
                    ("coverage", routed_cid, scope_id, "", vote_filter)]
                right = ref_metric_index[
                    ("coverage", source_cid, scope_id, "", vote_filter)]
                for field in COVERAGE_FIELDS:
                    if str(left[field]) != str(right[field]):
                        raise ValueError(
                            f"Study 37 routed coverage mismatch: "
                            f"{routed_cid}/{scope_id}/{vote_filter}/{field}")
                checked += 1
    if checked != 9 * 4 * 12:
        raise AssertionError("Unexpected Study 37 routed comparison count")
    counts["routed_equality"] = checked
    return counts


def build_prediction_diff(prediction_maps):
    """Diff Study 38 multi-model predictions against its own w=0 predictions."""
    raw_rows = []
    group_index = {}
    scope_rows = []
    base_cid = f"{MODEL_ID}_w0"
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        input_cid = f"{MODEL_ID}_{input_id}"
        per_group = {}
        for group_id in GROUP_ORDER:
            result = vw.diff_prediction_maps(
                prediction_maps[base_cid][group_id],
                prediction_maps[input_cid][group_id])
            raw_rows.append(blank_row(
                PRED_DIFF_RAW_FIELDS, comparison_model=MODEL_ID,
                input_id=input_id, input_order=spec["input_order"],
                width=spec["width_text"], input_kind=spec["input_kind"],
                group_id=group_id, base_condition=base_cid,
                input_condition=input_cid, **result))
            per_group[group_id] = result
            group_index[(input_id, group_id)] = result
        for scope in SCOPES:
            agg = vw.aggregate_prediction_diff(
                [per_group[group_id] for group_id in scope["groups"]])
            scope_rows.append(blank_row(
                SNAPSHOT_FIELDS, row_type="prediction_diff",
                model_id=MODEL_ID, reference_model="", condition_id="",
                reference_condition_id="", condition_order="", label_zh="",
                input_id=input_id, input_order=spec["input_order"],
                width=spec["width_text"], input_kind=spec["input_kind"],
                route_mode="", **scope_values(scope), family="",
                vote_class="", comparison_model=MODEL_ID,
                base_condition=base_cid, input_condition=input_cid, **agg))
    return raw_rows, group_index, scope_rows


def build_stability_rows(prediction_diff_group, raw_score_diff):
    rows = []
    for group_id in GROUP_ORDER:
        diff = prediction_diff_group[(PERTURB_INPUT_ID, group_id)]
        rows.append(blank_row(
            STABILITY_FIELDS, model_id=MODEL_ID, group_id=group_id,
            base_condition=f"{MODEL_ID}_w0",
            input_condition=f"{MODEL_ID}_{PERTURB_INPUT_ID}",
            base_keys=diff["base_keys"], input_keys=diff["input_keys"],
            common_keys=diff["common_keys"], added_keys=diff["added_keys"],
            removed_keys=diff["removed_keys"],
            identical_key_set=diff["identical_key_set"],
            max_abs_prediction_score_diff=diff["max_abs_score_diff"],
            max_abs_raw_score_diff=fmt(raw_score_diff[group_id]),
        ))
    return rows


def build_pair_long(pairs34, stats):
    rows = []
    by_condition = {}
    for condition in CONDITIONS:
        condition_id = condition["condition_id"]
        part = []
        for base in pairs34:
            state = sa.condition_pair_state(condition_id, base, stats)
            row = blank_row(
                PAIR_LONG_FIELDS, condition=condition_id,
                **{field: base[field] for field in PAIR_BASE_FIELDS}, **state)
            rows.append(row)
            part.append(row)
        by_condition[condition_id] = part
    return rows, by_condition


def build_metric_snapshot_rows(family_metrics, micro_metrics, coverage_summary):
    family_index = {
        (row["condition_id"], row["scope_id"], row["family"]): row
        for row in family_metrics}
    micro_index = {
        (row["condition_id"], row["scope_id"]): row for row in micro_metrics}
    coverage_index = {
        (row["condition_id"], row["scope_id"], row["vote_class"]): row
        for row in coverage_summary}
    rows = []
    index = {}
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        meta = dict(
            model_id=condition["model_id"], condition_id=cid,
            condition_order=condition["condition_order"],
            label_zh=condition["label_zh"], input_id=condition["input_id"],
            input_order=condition["input_order"], width=condition["width"],
            input_kind=condition["input_kind"],
            route_mode=condition["route_mode"])
        for scope in SCOPES:
            scope_id = scope["scope_id"]
            scope_meta = scope_values(scope)
            for family in NAMES:
                raw = family_index[(cid, scope_id, family)]
                row = blank_row(
                    SNAPSHOT_FIELDS, row_type="family", **meta, **scope_meta,
                    family=family, vote_class="",
                    **{field: raw[field] for field in METRIC_FIELDS})
                rows.append(row)
                index[("family", cid, scope_id, family, "")] = row
            raw = micro_index[(cid, scope_id)]
            row = blank_row(
                SNAPSHOT_FIELDS, row_type="micro", **meta, **scope_meta,
                family="", vote_class="",
                **{field: raw[field] for field in METRIC_FIELDS})
            rows.append(row)
            index[("micro", cid, scope_id, "", "")] = row
            for vote_filter in VOTE_FILTERS:
                raw = coverage_index[(cid, scope_id, vote_filter)]
                row = blank_row(
                    SNAPSHOT_FIELDS, row_type="coverage", **meta, **scope_meta,
                    family="", vote_class=vote_filter,
                    **{field: raw[field] for field in COVERAGE_FIELDS})
                rows.append(row)
                index[("coverage", cid, scope_id, "", vote_filter)] = row
    return rows, index


def delta_ratio(current, reference):
    if current == "" or reference == "":
        return ""
    value = round(float(current) - float(reference), 9)
    return 0.0 if value == 0 else value


def delta_int(current, reference):
    return int(current) - int(reference)


def build_comparison_rows(our_metric_index, ref_metric_index):
    rows = []
    for reference_model in REFERENCE_MODELS:
        for condition in CONDITIONS:
            cid = condition["condition_id"]
            input_id = condition["input_id"]
            ref_cid = f"{reference_model}_{input_id}"
            meta = dict(
                model_id=MODEL_ID, reference_model=reference_model,
                condition_id=cid, reference_condition_id=ref_cid,
                condition_order=condition["condition_order"],
                label_zh=condition["label_zh"], input_id=input_id,
                input_order=condition["input_order"],
                width=condition["width"], input_kind=condition["input_kind"],
                route_mode=condition["route_mode"])
            for scope in SCOPES:
                scope_id = scope["scope_id"]
                scope_meta = scope_values(scope)
                for family in NAMES:
                    ours = our_metric_index[
                        ("family", cid, scope_id, family, "")]
                    ref = ref_metric_index[
                        ("family", ref_cid, scope_id, family, "")]
                    rows.append(blank_row(
                        SNAPSHOT_FIELDS, row_type="comparison_family",
                        **meta, **scope_meta, family=family, vote_class="",
                        reference_precision=ref["precision"],
                        reference_recall=ref["recall"],
                        reference_f1=ref["f1"],
                        delta_precision=delta_ratio(
                            ours["precision"], ref["precision"]),
                        delta_recall=delta_ratio(
                            ours["recall"], ref["recall"]),
                        delta_f1=delta_ratio(ours["f1"], ref["f1"]),
                        delta_predictions=delta_int(
                            ours["predictions"], ref["predictions"]),
                        delta_tp=delta_int(ours["tp"], ref["tp"]),
                        delta_fp=delta_int(ours["fp"], ref["fp"]),
                        delta_fn=delta_int(ours["fn"], ref["fn"]),
                    ))
                ours = our_metric_index[("micro", cid, scope_id, "", "")]
                ref = ref_metric_index[("micro", ref_cid, scope_id, "", "")]
                rows.append(blank_row(
                    SNAPSHOT_FIELDS, row_type="comparison_micro", **meta,
                    **scope_meta, family="", vote_class="",
                    reference_precision=ref["precision"],
                    reference_recall=ref["recall"],
                    reference_f1=ref["f1"],
                    delta_precision=delta_ratio(
                        ours["precision"], ref["precision"]),
                    delta_recall=delta_ratio(
                        ours["recall"], ref["recall"]),
                    delta_f1=delta_ratio(ours["f1"], ref["f1"]),
                    delta_predictions=delta_int(
                        ours["predictions"], ref["predictions"]),
                    delta_tp=delta_int(ours["tp"], ref["tp"]),
                    delta_fp=delta_int(ours["fp"], ref["fp"]),
                    delta_fn=delta_int(ours["fn"], ref["fn"]),
                ))
                for vote_filter in VOTE_FILTERS:
                    ours = our_metric_index[
                        ("coverage", cid, scope_id, "", vote_filter)]
                    ref = ref_metric_index[
                        ("coverage", ref_cid, scope_id, "", vote_filter)]
                    values = dict(
                        reference_pairs=ref["pairs"],
                        reference_both=ref["both_detected"],
                        reference_only_one=ref["only_one"],
                        reference_none=ref["none_detected"],
                        delta_both=delta_int(
                            ours["both_detected"], ref["both_detected"]),
                        delta_only_one=delta_int(
                            ours["only_one"], ref["only_one"]),
                        delta_none=delta_int(
                            ours["none_detected"], ref["none_detected"]),
                        reference_both_rate=ref["both_rate"],
                        reference_only_one_rate=ref["only_one_rate"],
                        reference_none_rate=ref["none_detected_rate"],
                        delta_both_rate=delta_ratio(
                            ours["both_rate"], ref["both_rate"]),
                        delta_only_one_rate=delta_ratio(
                            ours["only_one_rate"], ref["only_one_rate"]),
                        delta_none_rate=delta_ratio(
                            ours["none_detected_rate"],
                            ref["none_detected_rate"]),
                    )
                    if vote_filter == "consistent":
                        values.update(
                            reference_only_one_selected=ref[
                                "only_one_selected"],
                            reference_only_one_background=ref[
                                "only_one_background"],
                            delta_only_one_selected=delta_int(
                                ours["only_one_selected"],
                                ref["only_one_selected"]),
                            delta_only_one_background=delta_int(
                                ours["only_one_background"],
                                ref["only_one_background"]),
                        )
                    rows.append(blank_row(
                        SNAPSHOT_FIELDS, row_type="comparison_coverage",
                        **meta, **scope_meta, family="",
                        vote_class=vote_filter, **values))
    return rows


def width_summary_values(rows_by_input):
    if set(rows_by_input) != set(WIDTH_INPUT_IDS):
        raise ValueError("Width summary expects exactly the eight widths")
    precision_cells = [rows_by_input[input_id]["precision"]
                       for input_id in WIDTH_INPUT_IDS]
    recall_cells = [rows_by_input[input_id]["recall"]
                    for input_id in WIDTH_INPUT_IDS]
    f1_cells = [rows_by_input[input_id]["f1"]
                for input_id in WIDTH_INPUT_IDS]
    if any(value == "" for value in f1_cells):
        raise ValueError("Width summary has blank F1 value")
    if any(value == "" for value in precision_cells):
        mean_precision = ""
    else:
        mean_precision = round(
            sum(float(value) for value in precision_cells)
            / len(precision_cells), 9)
    if any(value == "" for value in recall_cells):
        mean_recall = ""
    else:
        mean_recall = round(
            sum(float(value) for value in recall_cells)
            / len(recall_cells), 9)
    f1s = [float(value) for value in f1_cells]
    worst_value = min(f1s)
    worst_index = f1s.index(worst_value)
    worst_input_id = WIDTH_INPUT_IDS[worst_index]
    return dict(
        width_count=len(WIDTH_INPUT_IDS),
        widths_included="|".join(WIDTH_INPUT_IDS),
        mean_precision=mean_precision,
        mean_recall=mean_recall,
        mean_f1=round(sum(f1s) / len(f1s), 9),
        worst_f1=round(worst_value, 9),
        worst_input_id=worst_input_id,
        worst_width=WIDTH_INPUT_BY_ID[worst_input_id]["width_text"],
    )


def build_width_summary_rows(our_metric_index, ref_metric_index):
    rows = []
    for model_id in SUMMARY_MODELS:
        for scope in SCOPES:
            scope_id = scope["scope_id"]
            scope_meta = scope_values(scope)
            for family in NAMES:
                if model_id == MODEL_ID:
                    by_input = {
                        input_id: our_metric_index[
                            ("family", f"{MODEL_ID}_{input_id}", scope_id,
                             family, "")]
                        for input_id in WIDTH_INPUT_IDS}
                else:
                    by_input = {
                        input_id: ref_metric_index[
                            ("family", f"{model_id}_{input_id}", scope_id,
                             family, "")]
                        for input_id in WIDTH_INPUT_IDS}
                rows.append(blank_row(
                    SNAPSHOT_FIELDS, row_type="width_summary",
                    model_id=model_id, reference_model="", condition_id="",
                    reference_condition_id="", condition_order="",
                    label_zh="", input_id="", input_order="", width="",
                    input_kind="", route_mode="", **scope_meta,
                    family=family, vote_class="",
                    **width_summary_values(by_input)))
            if model_id == MODEL_ID:
                by_input = {
                    input_id: our_metric_index[
                        ("micro", f"{MODEL_ID}_{input_id}", scope_id, "", "")]
                    for input_id in WIDTH_INPUT_IDS}
            else:
                by_input = {
                    input_id: ref_metric_index[
                        ("micro", f"{model_id}_{input_id}", scope_id, "", "")]
                    for input_id in WIDTH_INPUT_IDS}
            rows.append(blank_row(
                SNAPSHOT_FIELDS, row_type="width_summary", model_id=model_id,
                reference_model="", condition_id="", reference_condition_id="",
                condition_order="", label_zh="", input_id="", input_order="",
                width="", input_kind="", route_mode="", **scope_meta,
                family="", vote_class="", **width_summary_values(by_input)))
    return rows


def pair_key(row):
    return (row["group_id"], str(row["measure"]), row["fraction"],
            row["family_a"], row["family_b"])


def build_examples(pairs34, our_pair_rows, ref_pair_rows):
    our_states = {}
    for row in our_pair_rows:
        our_states[(row["condition"], pair_key(row))] = row
    ref_states = {}
    for row in ref_pair_rows:
        ref_states[(row["condition"], pair_key(row))] = row
    display_meta = {}
    for condition_id in EXAMPLE_DISPLAY_CONDITIONS:
        condition = (CONDITION_BY_ID[condition_id]
                     if condition_id in CONDITION_BY_ID
                     else vw.CONDITION_BY_ID[condition_id])
        display_meta[condition_id] = dict(
            model_id=condition["model_id"], input_id=condition["input_id"],
            width=condition["width"], input_kind=condition["input_kind"],
            route_mode=condition["route_mode"],
            source_condition=condition["source_condition"])

    def state_fields(condition_id, base):
        key = pair_key(base)
        if condition_id.startswith(MODEL_ID + "_"):
            row = our_states.get((condition_id, key))
        elif condition_id.startswith("routed_"):
            input_id = condition_id.split("_", 1)[1]
            source = (f"mono_{input_id}" if input_id == "w0"
                      else f"orig_{input_id}")
            row = ref_states.get((source, key))
        else:
            row = ref_states.get((condition_id, key))
        if row is None:
            raise ValueError(
                f"Missing pair state for {condition_id}: {key}")
        return {field: str(row[field]) for field in STATE_SUFFIXES}

    examples = []

    def add_example(kind, note, base):
        for condition_id in EXAMPLE_DISPLAY_CONDITIONS:
            values = dict(
                example_kind=kind, note=note,
                **{field: base[field] for field in PAIR_BASE_FIELDS},
                condition_id=condition_id, **display_meta[condition_id],
                **state_fields(condition_id, base),
            )
            examples.append(blank_row(EXAMPLE_FIELDS, **values))

    def first_match(predicate):
        for base in pairs34:
            if predicate(base):
                return base
        return None

    specific_key = ("G6", "13", "3/8", "lead", "oh")
    specific = next(
        (base for base in pairs34 if pair_key(base) == specific_key), None)
    if specific is None:
        raise ValueError("Missing G6 #013+3/8 lead/oh example")
    add_example(
        "specific_example",
        "G6 #013+3/8 lead/oh conflict (3:2): all-width multi and archived "
        "controls including routed endpoints", specific)

    def state(condition_id, base, field="state"):
        return state_fields(condition_id, base)[field]

    def add_first(kind, note, predicate, required=False):
        base = first_match(predicate)
        if base is None:
            if required:
                raise ValueError(f"No example found for required rule: {kind}")
            return
        add_example(kind, note, base)

    add_first(
        "improve_hard_switch_recovered",
        "consistent pair: routed_w1e-6 not both -> multi_w1e-6 both",
        lambda r: r["vote_class"] == "consistent"
        and state("routed_w1e-6", r) != "both"
        and state("multi_w1e-6", r) == "both")
    add_first(
        "improve_downmix_joint",
        "consistent pair: joint_w0 not both -> multi_w0 both",
        lambda r: r["vote_class"] == "consistent"
        and state("joint_w0", r) != "both"
        and state("multi_w0", r) == "both")
    add_first(
        "improve_downmix_orig",
        "consistent pair: orig_w0 not both -> multi_w0 both",
        lambda r: r["vote_class"] == "consistent"
        and state("orig_w0", r) != "both"
        and state("multi_w0", r) == "both")
    add_first(
        "improve_stereo_joint",
        "consistent pair: joint_w1 not both -> multi_w1 both",
        lambda r: r["vote_class"] == "consistent"
        and state("joint_w1", r) != "both"
        and state("multi_w1", r) == "both")
    add_first(
        "fail_stereo_orig",
        "failure: consistent pair orig_w1 both -> multi_w1 not both",
        lambda r: r["vote_class"] == "consistent"
        and state("orig_w1", r) == "both"
        and state("multi_w1", r) != "both")
    add_first(
        "fail_stereo_joint",
        "failure: consistent pair joint_w1 both -> multi_w1 not both",
        lambda r: r["vote_class"] == "consistent"
        and state("joint_w1", r) == "both"
        and state("multi_w1", r) != "both")
    add_first(
        "fail_downmix_mono",
        "failure: consistent pair mono_w0 both -> multi_w0 not both",
        lambda r: r["vote_class"] == "consistent"
        and state("mono_w0", r) == "both"
        and state("multi_w0", r) != "both")
    add_first(
        "fail_downmix_joint",
        "failure: consistent pair joint_w0 both -> multi_w0 not both",
        lambda r: r["vote_class"] == "consistent"
        and state("joint_w0", r) == "both"
        and state("multi_w0", r) != "both")
    add_first(
        "fail_width_1e-6_state_change",
        "failure: first pair with multi_w0 state != multi_w1e-6 state",
        lambda r: state("multi_w0", r) != state("multi_w1e-6", r))
    add_first(
        "fail_perturb_state_change",
        "failure: first pair with multi_w0 state != multi_perturb state",
        lambda r: state("multi_w0", r) != state("multi_perturb", r))
    return examples


def build_alignment_rows(ref_validation, pcm_rows, pairs34, model_bytes):
    rows = []

    def add(check_id, source, items, description):
        rows.append(blank_row(
            ALIGNMENT_FIELDS, check_id=check_id, source=source,
            items_compared=items, mismatches=0, result="match",
            description=description))

    add("study34_pinned_files",
        "local/mix-choice-34/raw + research/data/mix_choice_coverage.csv", 7,
        "pinned SHA-256 and row counts of seven Study 34 baseline files")
    add("study37_snapshot_hash", "research/data/voice_width.csv", 1,
        "pinned Study 37 1908-row snapshot size/SHA-256")
    add("study37_snapshot_keys", "Study 37 voice_width.csv key order", 1908,
        "all snapshot row keys/order equal voice_width.expected_main_keys")
    add("study37_raw_hashes", "local/voice-width-37/build/raw", 5,
        "five loaded Study 37 raw detail files match pinned SHA-256/headers")
    add("study37_inputs", "Study 37 raw inputs.csv", ref_validation["inputs"],
        "all 19 input construction/diagnostic fields match Study 37 raw inputs")
    add("study37_raw_pairs", "Study 37 raw pairs.csv",
        ref_validation["raw_pairs"],
        "27 control conditions x 3855 pairs; base rows equal pinned 34 pairs")
    add("study37_prediction_diff_raw", "Study 37 raw prediction_diff.csv",
        ref_validation["prediction_diff_raw"],
        "108 raw per-group prediction key diffs close")
    add("study37_prediction_diff_snapshot",
        "Study 37 snapshot prediction_diff rows (G6+G2)",
        ref_validation["prediction_diff_snapshot"],
        "raw G6+G2 aggregates reconcile to Study 37 snapshot")
    add("study37_routed_equality", "Study 37 routed rows vs selected source",
        ref_validation["routed_equality"],
        "432 routed metric rows equal exact-equality selected direct rows")
    add("source_archive_hash", "TEMP/auto-first-time-eval/source.zip", 1,
        "pinned archive size/SHA-256 verified before rendering")
    add("frozen_model_hashes", "local/voices.npz + paired-voice-36 models", 3,
        "three frozen reference model SHA-256 values verified before/after")
    add("pcm_hashes", "Study 29/34/37 PCM SHA-256", len(pcm_rows),
        "three rerendered 96 s windows match pinned Study 29/34/37 hashes")
    add("pair_collection", "Study 34 pairs.csv", len(pairs34),
        "recomputed unique group/instant/family pairs equal Study 34 base fields")
    add("new_model_serialized", "multi.npz", len(model_bytes),
        "single frozen model serialized before read-only evaluation")
    return rows


def compute(archive):
    archive = mc.verify_archive(archive)
    if (cc.WINDOW_FRAMES != 96 * listening.RATE
            or cc.WINDOW_FRAMES != 56 * cc.BAR):
        raise ValueError("Unexpected study window")
    ref_rows, ref_metric_index, ref_pred_index = load_reference_snapshot()
    ref_raw = load_reference_raw()
    vw.verify_frozen_models_files()
    baseline34 = sa.load_study34_baseline()

    frame_charts, sounds = listening.load_archive(archive)

    # Synthetic-only training/calibration; weights serialize/freeze before eval.
    training_rows, training_data = build_training_data(sounds)
    model, calib_records = fit_width_model(training_data)
    sa.validate_model(model)
    if len(training_rows) != len(TRAIN_SEEDS + (CALIB_SEED,)) * len(TRAIN_WIDTHS):
        raise AssertionError("Training width row count mismatch")
    calib_row = next(row for row in training_rows
                     if row["seed"] == CALIB_SEED
                     and row["width"] == TRAIN_WIDTH_TEXT[0])
    for i, family in enumerate(NAMES):
        base_refs = int(dict(
            part.split(":") for part in calib_row["label_counts"].split("|"))[family])
        if calib_records[i]["references"] != 5 * base_refs:
            raise AssertionError("Calibration references not summed over 5 widths")
    del training_data
    model_bytes = pf.serialize_model(model)
    model_hash = sha256_bytes(model_bytes)
    with np.load(io.BytesIO(model_bytes), allow_pickle=False) as frozen:
        frozen_model = {key: np.array(frozen[key]) for key in frozen.files}
    sa.validate_model(frozen_model)
    for key in ("names", "center", "bias", "weights", "thresholds"):
        if not np.array_equal(frozen_model[key], model[key]):
            raise AssertionError(f"Frozen model mismatch: {key}")
    frozen_digests = {
        key: array_sha256(frozen_model[key])
        for key in ("names", "center", "bias", "weights", "thresholds")}
    model_rows = build_model_rows(frozen_model, model_bytes)
    threshold_rows = build_threshold_rows(calib_records)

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

    stats = {cid: {} for cid in CONDITION_IDS}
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
        digest = sha256_bytes(window.tobytes())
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
            matches_study29=1, matches_study34=1))

        group_scores = {}
        side_mask = sa.side_column_mask()
        for spec in INPUT_SPECS:
            input_id = spec["input_id"]
            cid = f"{MODEL_ID}_{input_id}"
            pcm, perturb_info = vw.construct_input(window, spec)
            diagnostics = vw.measure_input(window, pcm, spec)
            identical = bool(np.array_equal(pcm[:, 0], pcm[:, 1]))
            mismatched = int(np.count_nonzero(pcm[:, 0] != pcm[:, 1]))
            if spec["input_kind"] == "width" and spec["width"] == 0.0:
                if not identical:
                    raise ValueError(f"Expected identical w=0 channels: {group_id}")
            elif identical:
                raise ValueError(
                    f"Expected distinct channels for {input_id}: {group_id}")
            input_rows.append(blank_row(
                INPUT_FIELDS, group_id=group_id, input_id=input_id,
                input_order=spec["input_order"], width=spec["width_text"],
                input_kind=spec["input_kind"], frames=len(pcm),
                pcm_sha256=sha256_bytes(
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
                identical_channels=int(identical),
                mismatched_samples=mismatched))
            x = voice_audio.features(pcm, listening.RATE)
            if x.shape != (9600, FEATURE_DIM):
                raise ValueError("Unexpected evaluation feature shape")
            if not np.isfinite(x).all():
                raise ValueError("Non-finite evaluation features")
            if spec["input_kind"] == "width" and spec["width"] == 0.0:
                if np.any(x[:, side_mask] != 0.0):
                    raise ValueError("w=0 features have nonzero Side")
            if spec["input_kind"] == "width" and spec["width"] == 1.0:
                if not np.any(x[:, side_mask] != 0.0):
                    raise ValueError("w=1 features have zero Side")
            diagnostics_pred = sa.predict_with_diagnostics(x, frozen_model)
            rows = diagnostics_pred["rows"]
            closure_ok = (
                diagnostics_pred["threshold_candidates"]
                - diagnostics_pred["hat_removed"]
                - diagnostics_pred["nonempty_gate_removed"]
                == diagnostics_pred["predictions"])
            if not closure_ok:
                raise AssertionError("Gate accounting closure failed")
            gate_rows.append(blank_row(
                GATE_FIELDS, condition=cid, group_id=group_id, frames=len(x),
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
                closure_ok=int(closure_ok)))
            analysis = sa.analyze_predictions(cid, group_id, rows, fresh_refs)
            analysis["detections"] = rows
            stats[cid][group_id] = analysis
            if input_id in ("w0", PERTURB_INPUT_ID):
                group_scores[input_id] = sa.score_features(x, frozen_model)
            del x, pcm
        raw_score_diff[group_id] = float(np.max(np.abs(
            group_scores[PERTURB_INPUT_ID] - group_scores["w0"])))
        del window, group_scores

    vw.verify_frozen_models_files()
    for key, digest in frozen_digests.items():
        if array_sha256(frozen_model[key]) != digest:
            raise ValueError(f"Frozen model changed during evaluation: {key}")
    if sha256_bytes(pf.serialize_model(frozen_model)) != model_hash:
        raise ValueError("Serialized model changed during evaluation")

    input_rows.sort(key=lambda row: (
        int(row["input_order"]), GROUP_ORDER.index(row["group_id"])))
    gate_rows.sort(key=lambda row: (
        CONDITION_IDS.index(row["condition"]),
        GROUP_ORDER.index(row["group_id"])))
    if (len(input_rows) != 27
            or len(gate_rows) != len(CONDITION_IDS) * len(GROUP_ORDER)):
        raise AssertionError("Unexpected input/gate row count")
    ref_validation = validate_reference_raw(
        ref_raw, ref_rows, ref_metric_index, ref_pred_index, pairs34,
        input_rows)

    family_matching_rows = []
    onset_rows = []
    prediction_rows = []
    for cid in CONDITION_IDS:
        for group_id in GROUP_ORDER:
            analysis = stats[cid][group_id]
            family_matching_rows.extend(analysis["family_rows"])
            onset_rows.extend(analysis["onset_rows"])
            prediction_rows.extend(analysis["prediction_rows"])

    family_metrics = vw.build_family_metrics(
        family_matching_rows, CONDITIONS)
    micro_metrics = vw.build_micro_metrics(family_metrics, CONDITIONS)
    pair_long, pair_by_condition = build_pair_long(pairs34, stats)
    coverage_summary = vw.build_coverage_summary(
        pair_by_condition, CONDITIONS)

    prediction_maps = defaultdict(dict)
    for cid in CONDITION_IDS:
        for group_id in GROUP_ORDER:
            prediction_maps[cid][group_id] = vw.prediction_key_map(
                stats[cid][group_id]["detections"])
    pred_diff_raw, pred_diff_group, pred_diff_snapshot = (
        build_prediction_diff(prediction_maps))
    stability_rows = build_stability_rows(pred_diff_group, raw_score_diff)

    metric_snapshot_rows, our_metric_index = build_metric_snapshot_rows(
        family_metrics, micro_metrics, coverage_summary)
    comparison_rows = build_comparison_rows(
        our_metric_index, ref_metric_index)
    summary_rows = build_width_summary_rows(
        our_metric_index, ref_metric_index)
    snapshot_rows = (
        metric_snapshot_rows + pred_diff_snapshot + comparison_rows
        + summary_rows)
    examples = build_examples(
        pairs34, pair_long, ref_raw["pairs.csv"])

    condition_rows = [blank_row(
        CONDITION_FIELDS,
        **{field: condition[field] for field in CONDITION_FIELDS})
        for condition in CONDITIONS]
    raw = {
        "training_widths.csv": training_rows,
        "models.csv": model_rows,
        "thresholds.csv": threshold_rows,
        "conditions.csv": condition_rows,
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
        "examples.csv": examples,
    }
    alignment_rows = build_alignment_rows(
        ref_validation, pcm_rows, pairs34, model_bytes)
    raw["baseline_alignment.csv"] = alignment_rows
    if tuple(raw) != RAW_FILES:
        raise AssertionError("RAW_FILES order does not match built raw outputs")

    if len({_row_key(row) for row in snapshot_rows}) != len(snapshot_rows):
        raise AssertionError("Duplicate snapshot row key")
    diagnostics = dict(
        alignment={row["check_id"]: int(row["items_compared"])
                   for row in alignment_rows},
        model_hash=model_hash,
        model_bytes=len(model_bytes),
        training_rows=len(training_rows),
        threshold_rows=len(threshold_rows),
        gate_total_empty=sum(
            int(row["empty_feature_frames"]) for row in gate_rows),
        gate_total_removed=sum(
            int(row["nonempty_gate_removed"]) for row in gate_rows),
        example_kinds=list(dict.fromkeys(
            row["example_kind"] for row in examples)),
    )
    return dict(
        summary_rows=snapshot_rows, raw=raw,
        model_files={MODEL_FILE_NAME: model_bytes},
        diagnostics=diagnostics, groups=list(GROUP_ORDER),
    )


def ensure_fresh(path, label):
    path = Path(path)
    resolved = path.resolve()
    protected = (
        DATA.resolve(), STUDY34_ROOT.resolve(), STUDY35_ROOT.resolve(),
        STUDY36_ROOT.resolve(), STUDY37_ROOT.resolve())
    for root in protected:
        if resolved == root or root in resolved.parents:
            raise ValueError(
                f"Refusing to target protected directory with {label}")
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"{label} path is not a directory: {path}")
        if any(path.iterdir()):
            raise ValueError(
                f"{label} directory is not empty; refusing to overwrite: {path}")
    return path


def write_outputs(out, raw_out, model_dir, result):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / SNAPSHOT, result["summary_rows"])
    if raw_out is not None:
        raw_out = Path(raw_out)
        raw_out.mkdir(parents=True, exist_ok=True)
        for name in RAW_FILES:
            write_csv(raw_out / name, result["raw"][name])
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, data in result["model_files"].items():
        (model_dir / name).write_bytes(data)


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
    return tuple(str(row[field]) for field in (
        "row_type", "model_id", "reference_model", "condition_id",
        "reference_condition_id", "input_id", "scope_id", "family",
        "vote_class"))


def expected_main_keys():
    keys = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        input_id = condition["input_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                keys.append(("family", MODEL_ID, "", cid, "", input_id, sid,
                             family, ""))
            keys.append(("micro", MODEL_ID, "", cid, "", input_id, sid, "", ""))
            for vote_filter in VOTE_FILTERS:
                keys.append(("coverage", MODEL_ID, "", cid, "", input_id, sid,
                             "", vote_filter))
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        for scope in SCOPES:
            keys.append(("prediction_diff", MODEL_ID, "", "", "", input_id,
                         scope["scope_id"], "", ""))
    for reference_model in REFERENCE_MODELS:
        for condition in CONDITIONS:
            cid = condition["condition_id"]
            input_id = condition["input_id"]
            ref_cid = f"{reference_model}_{input_id}"
            for scope in SCOPES:
                sid = scope["scope_id"]
                for family in NAMES:
                    keys.append(("comparison_family", MODEL_ID, reference_model,
                                 cid, ref_cid, input_id, sid, family, ""))
                keys.append(("comparison_micro", MODEL_ID, reference_model,
                             cid, ref_cid, input_id, sid, "", ""))
                for vote_filter in VOTE_FILTERS:
                    keys.append(("comparison_coverage", MODEL_ID,
                                 reference_model, cid, ref_cid, input_id, sid,
                                 "", vote_filter))
    for model_id in SUMMARY_MODELS:
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                keys.append(("width_summary", model_id, "", "", "", "", sid,
                             family, ""))
            keys.append(("width_summary", model_id, "", "", "", "", sid, "",
                         ""))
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

    def ratio_equal(cell, expected):
        if expected == "":
            return cell == ""
        return cell != "" and round(float(cell), 9) == expected

    def int_equal(cell, expected):
        return cell != "" and int(cell) == expected

    ref_rows, ref_metric_index, ref_pred_index = load_reference_snapshot()
    snapshot_path = root / SNAPSHOT
    if not snapshot_path.is_file():
        raise FileNotFoundError(snapshot_path)
    rows = read_csv(SNAPSHOT, root)
    keys = expected_main_keys()
    require(len(rows) == len(keys), "snapshot row count")
    require(tuple(rows[0].keys()) == SNAPSHOT_FIELDS, "snapshot columns")
    require([_row_key(row) for row in rows] == keys,
            "snapshot row keys/order")
    index = {_row_key(row): row for row in rows}
    require(len(index) == len(rows), "duplicate snapshot key")

    def metric_key(row_type, cid, scope_id, family="", vote_class=""):
        input_id = CONDITION_BY_ID[cid]["input_id"]
        return (row_type, MODEL_ID, "", cid, "", input_id, scope_id,
                family, vote_class)

    def metric(row_type, cid, scope_id, family="", vote_class=""):
        return index[metric_key(row_type, cid, scope_id, family, vote_class)]

    scope_meta = {
        scope["scope_id"]: {key: str(value)
                            for key, value in scope_values(scope).items()}
        for scope in SCOPES}
    scope_groups = {scope["scope_id"]: scope["groups"] for scope in SCOPES}

    def require_meta(row, condition, scope_id):
        require(str(row["model_id"]) == MODEL_ID, "row model id")
        for field in ("condition_id", "condition_order", "label_zh",
                      "input_id", "input_order", "width", "input_kind",
                      "route_mode"):
            require(str(row[field]) == str(condition[field]),
                    f"row condition meta {condition['condition_id']}/{field}")
        for field, expected in scope_meta[scope_id].items():
            require(str(row[field]) == expected, f"row scope meta {field}")

    def require_metric_meta(row, condition, scope_id):
        require_meta(row, condition, scope_id)
        require(row["reference_model"] == ""
                and row["reference_condition_id"] == "",
                "metric reference meta blank")

    def require_blank(row, fields, context):
        for field in fields:
            require(str(row[field]) == "", f"{context} blank {field}")

    comparison_summary_fields = (
        "reference_precision", "reference_recall", "reference_f1",
        "delta_precision", "delta_recall", "delta_f1", "delta_predictions",
        "delta_tp", "delta_fp", "delta_fn", "reference_pairs",
        "reference_both", "reference_only_one", "reference_none",
        "delta_both", "delta_only_one", "delta_none",
        "reference_only_one_selected", "reference_only_one_background",
        "delta_only_one_selected", "delta_only_one_background",
        "reference_both_rate", "reference_only_one_rate",
        "reference_none_rate", "delta_both_rate", "delta_only_one_rate",
        "delta_none_rate", "width_count", "widths_included",
        "mean_precision", "mean_recall", "mean_f1", "worst_f1",
        "worst_input_id", "worst_width",
    )
    pred_diff_fields = (
        *PRED_DIFF_RAW_FIELDS[0:1], *PRED_DIFF_RAW_FIELDS[6:])
    non_metric_fields = (*pred_diff_fields, *comparison_summary_fields)

    # Metric rows and per-row closures.
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                row = metric("family", cid, sid, family)
                require_metric_meta(row, condition, sid)
                require(row["family"] == family and row["vote_class"] == "",
                        "family labels")
                require_blank(row, (*COVERAGE_FIELDS, *non_metric_fields),
                              "family row")
                refs = int(row["reference_onsets"])
                playable = int(row["reference_playable_onsets"])
                background = int(row["reference_background_onsets"])
                predictions = int(row["predictions"])
                tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
                require(min(refs, playable, background, predictions,
                            tp, fp, fn) >= 0, "family negative count")
                require(refs == playable + background, "family ref split")
                require(refs == tp + fn, "family FN closure")
                require(predictions == tp + fp, "family FP closure")
                require(rate_ok(row["precision"], tp, predictions),
                        "family precision")
                require(rate_ok(row["recall"], tp, refs), "family recall")
                require(rate_ok(row["f1"], 2 * tp, 2 * tp + fp + fn),
                        "family f1")
            micro = metric("micro", cid, sid)
            require_metric_meta(micro, condition, sid)
            require(micro["family"] == "" and micro["vote_class"] == "",
                    "micro labels")
            require_blank(micro, (*COVERAGE_FIELDS, *non_metric_fields),
                          "micro row")
            refs = int(micro["reference_onsets"])
            playable = int(micro["reference_playable_onsets"])
            background = int(micro["reference_background_onsets"])
            predictions = int(micro["predictions"])
            tp, fp, fn = int(micro["tp"]), int(micro["fp"]), int(micro["fn"])
            require(refs == playable + background, "micro ref split")
            require(refs == tp + fn, "micro FN closure")
            require(predictions == tp + fp, "micro FP closure")
            require(rate_ok(micro["precision"], tp, predictions),
                    "micro precision")
            require(rate_ok(micro["recall"], tp, refs), "micro recall")
            require(rate_ok(micro["f1"], 2 * tp, 2 * tp + fp + fn),
                    "micro f1")
            for vote_filter in VOTE_FILTERS:
                row = metric("coverage", cid, sid, "", vote_filter)
                require_metric_meta(row, condition, sid)
                require(row["family"] == "" and row["vote_class"] == vote_filter,
                        "coverage labels")
                require_blank(row, (*METRIC_FIELDS, *non_metric_fields),
                              "coverage row")
                pairs = int(row["pairs"])
                both = int(row["both_detected"])
                only_one = int(row["only_one"])
                none = int(row["none_detected"])
                require(min(pairs, both, only_one, none) >= 0,
                        "coverage negative")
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
                            "consistent split closure")
                    require(selected >= 0 and background_only >= 0,
                            "consistent split negative")
                    require(rate_ok(row["only_one_selected_rate"],
                                    selected, pairs),
                            "only_selected rate")
                    require(rate_ok(row["only_one_background_rate"],
                                    background_only, pairs),
                            "only_background rate")
                else:
                    require_blank(
                        row, ("only_one_selected", "only_one_background",
                              "only_one_selected_rate",
                              "only_one_background_rate"),
                        "non-consistent split")

    # Micro sums, vote-class closure and G6+G2 scope closure.
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            fam_rows = [metric("family", cid, sid, family) for family in NAMES]
            micro = metric("micro", cid, sid)
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions",
                    "tp", "fp", "fn"):
                require(int(micro[field]) == sum(int(row[field])
                                                 for row in fam_rows),
                        f"micro family sum {cid}/{sid}/{field}")
            all_row = metric("coverage", cid, sid, "", "all")
            class_rows = [metric("coverage", cid, sid, "", vote_class)
                          for vote_class in VOTE_CLASSES]
            for field in ("pairs", "both_detected", "only_one",
                          "none_detected"):
                require(int(all_row[field]) == sum(int(row[field])
                                                   for row in class_rows),
                        f"vote-class closure {cid}/{sid}/{field}")
        scope_id = "G6+G2"
        for field in (
                "reference_onsets", "reference_playable_onsets",
                "reference_background_onsets", "predictions",
                "tp", "fp", "fn"):
            require(int(metric("micro", cid, scope_id)[field])
                    == int(metric("micro", cid, "G6")[field])
                    + int(metric("micro", cid, "G2")[field]),
                    f"G6+G2 micro closure {cid}/{field}")
        for family in NAMES:
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions",
                    "tp", "fp", "fn"):
                require(int(metric("family", cid, scope_id, family)[field])
                        == int(metric("family", cid, "G6", family)[field])
                        + int(metric("family", cid, "G2", family)[field]),
                        f"G6+G2 family closure {cid}/{family}/{field}")
        for vote_filter in VOTE_FILTERS:
            combined = metric("coverage", cid, scope_id, "", vote_filter)
            g6 = metric("coverage", cid, "G6", "", vote_filter)
            g2 = metric("coverage", cid, "G2", "", vote_filter)
            for field in ("pairs", "both_detected", "only_one",
                          "only_one_selected", "only_one_background",
                          "none_detected"):
                if g6[field] == "" and g2[field] == "":
                    require(combined[field] == "",
                            f"G6+G2 coverage blank {cid}/{vote_filter}/{field}")
                else:
                    require(combined[field] == str(
                        int(g6[field]) + int(g2[field])),
                        f"G6+G2 coverage closure "
                        f"{cid}/{vote_filter}/{field}")

    # Prediction-diff rows and G6+G2 aggregation closure.
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            row = index[("prediction_diff", MODEL_ID, "", "", "", input_id,
                         sid, "", "")]
            require(row["model_id"] == MODEL_ID
                    and row["comparison_model"] == MODEL_ID,
                    "pred diff model")
            require(row["reference_model"] == ""
                    and row["reference_condition_id"] == "",
                    "pred diff reference blank")
            require_blank(row, (
                "condition_id", "condition_order", "label_zh", "route_mode",
                "family", "vote_class", *METRIC_FIELDS, *COVERAGE_FIELDS,
                *comparison_summary_fields), "pred diff row")
            for field in ("condition_id", "condition_order", "label_zh",
                          "route_mode"):
                require(row[field] == "", f"pred diff blank {field}")
            require(row["width"] == spec["width_text"]
                    and row["input_kind"] == spec["input_kind"],
                    "pred diff input meta")
            require(int(row["input_order"]) == spec["input_order"],
                    "pred diff input order")
            for field, expected in scope_meta[sid].items():
                require(str(row[field]) == expected,
                        f"pred diff scope meta {field}")
            expected_base = f"{MODEL_ID}_w0"
            expected_input = f"{MODEL_ID}_{input_id}"
            require(row["base_condition"] == expected_base
                    and row["input_condition"] == expected_input,
                    "pred diff condition mapping")
            base_keys = int(row["base_keys"])
            input_keys = int(row["input_keys"])
            common = int(row["common_keys"])
            added = int(row["added_keys"])
            removed = int(row["removed_keys"])
            require(min(base_keys, input_keys, common, added, removed) >= 0,
                    "pred diff negative")
            require(base_keys == common + removed, "pred diff base closure")
            require(input_keys == common + added, "pred diff input closure")
            require(int(row["identical_key_set"])
                    == int(added == 0 and removed == 0),
                    "pred diff identical flag")
            if common:
                require(row["max_abs_score_diff"] != "",
                        "pred diff score present")
                require(float(row["max_abs_score_diff"]) >= 0,
                        "pred diff score nonnegative")
            else:
                require(row["max_abs_score_diff"] == "",
                        "pred diff empty score blank")
            if input_id == "w0":
                require(base_keys == input_keys == common
                        and added == 0 and removed == 0
                        and row["identical_key_set"] == "1",
                        "pred diff w0 identity")
                require(float(row["max_abs_score_diff"]) == 0.0,
                        "pred diff w0 score")
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        combined = index[("prediction_diff", MODEL_ID, "", "", "", input_id,
                          "G6+G2", "", "")]
        g6 = index[("prediction_diff", MODEL_ID, "", "", "", input_id,
                    "G6", "", "")]
        g2 = index[("prediction_diff", MODEL_ID, "", "", "", input_id,
                    "G2", "", "")]
        for field in ("base_keys", "input_keys", "common_keys", "added_keys",
                      "removed_keys"):
            require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                    f"G6+G2 pred diff closure {input_id}/{field}")
        require(int(combined["identical_key_set"])
                == int(int(g6["identical_key_set"]) == 1
                       and int(g2["identical_key_set"]) == 1),
                "G6+G2 pred diff identical closure")
        scores = [float(row["max_abs_score_diff"]) for row in (g6, g2)
                  if row["max_abs_score_diff"] != ""]
        expected = "" if not scores else f"{max(scores):.6f}"
        require(combined["max_abs_score_diff"] == expected,
                "G6+G2 pred diff score closure")

    # Comparison rows equal archived Study 37 references and verify deltas.
    def ref_metric(row_type, cid, scope_id, family="", vote_class=""):
        return ref_metric_index[(row_type, cid, scope_id, family, vote_class)]

    for reference_model in REFERENCE_MODELS:
        for condition in CONDITIONS:
            cid = condition["condition_id"]
            input_id = condition["input_id"]
            ref_cid = f"{reference_model}_{input_id}"
            for scope in SCOPES:
                sid = scope["scope_id"]
                for family in NAMES:
                    row = index[("comparison_family", MODEL_ID, reference_model,
                                 cid, ref_cid, input_id, sid, family, "")]
                    ours = metric("family", cid, sid, family)
                    ref = ref_metric("family", ref_cid, sid, family)
                    require(row["reference_model"] == reference_model
                            and row["reference_condition_id"] == ref_cid,
                            "comparison family reference")
                    require_blank(row, (
                        *METRIC_FIELDS, *COVERAGE_FIELDS,
                        *PRED_DIFF_RAW_FIELDS[0:1], *PRED_DIFF_RAW_FIELDS[6:],
                        "reference_pairs", "reference_both",
                        "reference_only_one", "reference_none",
                        "delta_both", "delta_only_one", "delta_none",
                        "reference_only_one_selected",
                        "reference_only_one_background",
                        "delta_only_one_selected",
                        "delta_only_one_background",
                        "reference_both_rate", "reference_only_one_rate",
                        "reference_none_rate", "delta_both_rate",
                        "delta_only_one_rate", "delta_none_rate",
                        "width_count", "widths_included", "mean_precision",
                        "mean_recall", "mean_f1", "worst_f1",
                        "worst_input_id", "worst_width"),
                        "comparison family blanks")
                    require_meta(row, condition, sid)
                    require(row["family"] == family
                            and row["vote_class"] == "",
                            "comparison family labels")
                    require(row["reference_precision"] == ref["precision"]
                            and row["reference_recall"] == ref["recall"]
                            and row["reference_f1"] == ref["f1"],
                            "comparison family reference values")
                    require(ratio_equal(row["delta_precision"], delta_ratio(
                        ours["precision"], ref["precision"])),
                        "comparison family delta precision")
                    require(ratio_equal(row["delta_recall"], delta_ratio(
                        ours["recall"], ref["recall"])),
                        "comparison family delta recall")
                    require(ratio_equal(row["delta_f1"], delta_ratio(
                        ours["f1"], ref["f1"])),
                        "comparison family delta f1")
                    for delta_field, field in (
                            ("delta_predictions", "predictions"),
                            ("delta_tp", "tp"), ("delta_fp", "fp"),
                            ("delta_fn", "fn")):
                        require(int_equal(row[delta_field], delta_int(
                            ours[field], ref[field])),
                            f"comparison family {delta_field}")
                row = index[("comparison_micro", MODEL_ID, reference_model,
                             cid, ref_cid, input_id, sid, "", "")]
                ours = metric("micro", cid, sid)
                ref = ref_metric("micro", ref_cid, sid)
                require_meta(row, condition, sid)
                require(row["reference_model"] == reference_model
                        and row["reference_condition_id"] == ref_cid,
                        "comparison micro reference")
                require_blank(row, (
                    *METRIC_FIELDS, *COVERAGE_FIELDS,
                    *PRED_DIFF_RAW_FIELDS[0:1], *PRED_DIFF_RAW_FIELDS[6:],
                    "reference_pairs", "reference_both",
                    "reference_only_one", "reference_none",
                    "delta_both", "delta_only_one", "delta_none",
                    "reference_only_one_selected",
                    "reference_only_one_background",
                    "delta_only_one_selected",
                    "delta_only_one_background",
                    "reference_both_rate", "reference_only_one_rate",
                    "reference_none_rate", "delta_both_rate",
                    "delta_only_one_rate", "delta_none_rate",
                    "width_count", "widths_included", "mean_precision",
                    "mean_recall", "mean_f1", "worst_f1",
                    "worst_input_id", "worst_width"),
                    "comparison micro blanks")
                require(row["family"] == "" and row["vote_class"] == "",
                        "comparison micro labels")
                require(row["reference_precision"] == ref["precision"]
                        and row["reference_recall"] == ref["recall"]
                        and row["reference_f1"] == ref["f1"],
                        "comparison micro reference values")
                require(ratio_equal(row["delta_precision"], delta_ratio(
                    ours["precision"], ref["precision"])),
                    "comparison micro delta precision")
                require(ratio_equal(row["delta_recall"], delta_ratio(
                    ours["recall"], ref["recall"])),
                    "comparison micro delta recall")
                require(ratio_equal(row["delta_f1"], delta_ratio(
                    ours["f1"], ref["f1"])),
                    "comparison micro delta f1")
                for delta_field, field in (
                        ("delta_predictions", "predictions"),
                        ("delta_tp", "tp"), ("delta_fp", "fp"),
                        ("delta_fn", "fn")):
                    require(int_equal(row[delta_field], delta_int(
                        ours[field], ref[field])),
                        f"comparison micro {delta_field}")
                for vote_filter in VOTE_FILTERS:
                    row = index[("comparison_coverage", MODEL_ID,
                                 reference_model, cid, ref_cid, input_id,
                                 sid, "", vote_filter)]
                    ours = metric("coverage", cid, sid, "", vote_filter)
                    ref = ref_metric("coverage", ref_cid, sid, "", vote_filter)
                    require_meta(row, condition, sid)
                    require(row["reference_model"] == reference_model
                            and row["reference_condition_id"] == ref_cid,
                            "comparison coverage reference")
                    require_blank(row, (
                        *METRIC_FIELDS,
                        *PRED_DIFF_RAW_FIELDS[0:1],
                        *PRED_DIFF_RAW_FIELDS[6:],
                        "reference_precision", "reference_recall",
                        "reference_f1", "delta_precision", "delta_recall",
                        "delta_f1", "delta_predictions", "delta_tp",
                        "delta_fp", "delta_fn", "width_count",
                        "widths_included", "mean_precision", "mean_recall",
                        "mean_f1", "worst_f1", "worst_input_id",
                        "worst_width"), "comparison coverage blanks")
                    require(row["family"] == "" and row["vote_class"]
                            == vote_filter, "comparison coverage labels")
                    require(int_equal(row["reference_pairs"], int(ref["pairs"])),
                            "comparison reference pairs")
                    require(int_equal(row["reference_both"],
                                      int(ref["both_detected"])),
                            "comparison reference both")
                    require(int_equal(row["reference_only_one"],
                                      int(ref["only_one"])),
                            "comparison reference only_one")
                    require(int_equal(row["reference_none"],
                                      int(ref["none_detected"])),
                            "comparison reference none")
                    require(int_equal(row["delta_both"], delta_int(
                        ours["both_detected"], ref["both_detected"])),
                        "comparison delta both")
                    require(int_equal(row["delta_only_one"], delta_int(
                        ours["only_one"], ref["only_one"])),
                        "comparison delta only_one")
                    require(int_equal(row["delta_none"], delta_int(
                        ours["none_detected"], ref["none_detected"])),
                        "comparison delta none")
                    require(ratio_equal(row["delta_both_rate"], delta_ratio(
                        ours["both_rate"], ref["both_rate"])),
                        "comparison delta both rate")
                    require(ratio_equal(row["delta_only_one_rate"], delta_ratio(
                        ours["only_one_rate"], ref["only_one_rate"])),
                        "comparison delta only_one rate")
                    require(ratio_equal(row["delta_none_rate"], delta_ratio(
                        ours["none_detected_rate"], ref["none_detected_rate"])),
                        "comparison delta none rate")
                    require(row["reference_both_rate"] == ref["both_rate"]
                            and row["reference_only_one_rate"]
                            == ref["only_one_rate"]
                            and row["reference_none_rate"]
                            == ref["none_detected_rate"],
                            "comparison coverage reference rates")
                    if vote_filter == "consistent":
                        require(int_equal(row["reference_only_one_selected"],
                                          int(ref["only_one_selected"])),
                                "comparison reference selected")
                        require(int_equal(row["reference_only_one_background"],
                                          int(ref["only_one_background"])),
                                "comparison reference background")
                        require(int_equal(row["delta_only_one_selected"],
                                          delta_int(ours["only_one_selected"],
                                                    ref["only_one_selected"])),
                                "comparison delta selected")
                        require(int_equal(row["delta_only_one_background"],
                                          delta_int(ours["only_one_background"],
                                                    ref["only_one_background"])),
                                "comparison delta background")
                    else:
                        require_blank(row, (
                            "reference_only_one_selected",
                            "reference_only_one_background",
                            "delta_only_one_selected",
                            "delta_only_one_background"),
                            "comparison non-consistent split")

    # Width summary rows: 8-width equal-weight mean and worst F1.
    for model_id in SUMMARY_MODELS:
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                row = index[("width_summary", model_id, "", "", "", "", sid,
                             family, "")]
                if model_id == MODEL_ID:
                    by_input = {
                        input_id: metric("family", f"{MODEL_ID}_{input_id}",
                                         sid, family)
                        for input_id in WIDTH_INPUT_IDS}
                else:
                    by_input = {
                        input_id: ref_metric(
                            "family", f"{model_id}_{input_id}", sid, family)
                        for input_id in WIDTH_INPUT_IDS}
                summary = width_summary_values(by_input)
                require(row["family"] == family and row["vote_class"] == "",
                        "summary family labels")
                require_blank(row, (
                    "condition_id", "reference_condition_id", "condition_order",
                    "label_zh", "input_id", "input_order", "width",
                    "input_kind", "route_mode", *METRIC_FIELDS,
                    *COVERAGE_FIELDS, *PRED_DIFF_RAW_FIELDS[0:1],
                    *PRED_DIFF_RAW_FIELDS[6:], "reference_precision",
                    "reference_recall", "reference_f1", "delta_precision",
                    "delta_recall", "delta_f1", "delta_predictions", "delta_tp",
                    "delta_fp", "delta_fn", "reference_pairs",
                    "reference_both", "reference_only_one", "reference_none",
                    "delta_both", "delta_only_one", "delta_none",
                    "reference_only_one_selected",
                    "reference_only_one_background",
                    "delta_only_one_selected", "delta_only_one_background",
                    "reference_both_rate", "reference_only_one_rate",
                    "reference_none_rate", "delta_both_rate",
                    "delta_only_one_rate", "delta_none_rate"),
                    "summary family blanks")
                require(row["model_id"] == model_id
                        and row["reference_model"] == "",
                        "summary family model/reference")
                for field, expected_meta in scope_meta[sid].items():
                    require(str(row[field]) == expected_meta,
                            f"summary scope meta {field}")
                require(int(row["width_count"]) == summary["width_count"]
                        and row["widths_included"] == summary["widths_included"],
                        "summary widths")
                for field in ("mean_precision", "mean_recall", "mean_f1",
                              "worst_f1"):
                    require(ratio_equal(row[field], summary[field]),
                            f"summary {field}")
                require(row["worst_input_id"] == summary["worst_input_id"]
                        and row["worst_width"] == summary["worst_width"],
                        "summary worst location")
            row = index[("width_summary", model_id, "", "", "", "", sid, "", "")]
            if model_id == MODEL_ID:
                by_input = {
                    input_id: metric("micro", f"{MODEL_ID}_{input_id}", sid)
                    for input_id in WIDTH_INPUT_IDS}
            else:
                by_input = {
                    input_id: ref_metric("micro", f"{model_id}_{input_id}", sid)
                    for input_id in WIDTH_INPUT_IDS}
            expected = width_summary_values(by_input)
            require(row["model_id"] == model_id
                    and row["reference_model"] == "",
                    "summary micro model/reference")
            require(row["family"] == "" and row["vote_class"] == "",
                    "summary micro labels")
            require_blank(row, (
                "condition_id", "reference_condition_id", "condition_order",
                "label_zh", "input_id", "input_order", "width",
                "input_kind", "route_mode", *METRIC_FIELDS,
                *COVERAGE_FIELDS, *PRED_DIFF_RAW_FIELDS[0:1],
                *PRED_DIFF_RAW_FIELDS[6:], "reference_precision",
                "reference_recall", "reference_f1", "delta_precision",
                "delta_recall", "delta_f1", "delta_predictions", "delta_tp",
                "delta_fp", "delta_fn", "reference_pairs",
                "reference_both", "reference_only_one", "reference_none",
                "delta_both", "delta_only_one", "delta_none",
                "reference_only_one_selected",
                "reference_only_one_background",
                "delta_only_one_selected", "delta_only_one_background",
                "reference_both_rate", "reference_only_one_rate",
                "reference_none_rate", "delta_both_rate",
                "delta_only_one_rate", "delta_none_rate"),
                "summary micro blanks")
            for field, expected_meta in scope_meta[sid].items():
                require(str(row[field]) == expected_meta,
                        f"summary micro scope meta {field}")
            require(int(row["width_count"]) == expected["width_count"]
                    and row["widths_included"] == expected["widths_included"],
                    "summary micro widths")
            for field in ("mean_precision", "mean_recall", "mean_f1",
                          "worst_f1"):
                require(ratio_equal(row[field], expected[field]),
                        f"summary micro {field}")
            require(row["worst_input_id"] == expected["worst_input_id"]
                    and row["worst_width"] == expected["worst_width"],
                    "summary micro worst location")

    print("Family/micro FP-FN closure: OK")
    print("Coverage closure and vote-class split: OK")
    print("Scope closure G6+G2: OK")
    print("Prediction-diff closure: OK")
    print("Comparison and width-summary closure: OK")
    print("Pinned Study 37 reference snapshot and keys: OK")
    print("OK - width voice fit: single model, 9 conditions, 4 scopes, "
          "3855 unique pairs, no routing")


def print_report(result):
    raw = result["raw"]
    print("Single equal-weight multi-width model; no routing; "
          "synthetic-only training/calibration")
    print("Alignment:")
    for row in raw["baseline_alignment.csv"]:
        print(f"  {row['check_id']}: {row['items_compared']} items, "
              f"mismatches={row['mismatches']} ({row['result']})")
    print("Model:")
    for row in raw["models.csv"]:
        print(f"  {row['model_id']}: widths={row['train_widths']} "
              f"rows={row['train_rows']} lambda={row['ridge_lambda']} "
              f"weights_sha256={row['weights_sha256']} "
              f"model_sha256={row['model_file_sha256']}")
    print("Calibrated thresholds:")
    for row in raw["thresholds.csv"]:
        print(f"  {row['family']}: {row['threshold']} "
              f"(hits={row['calibration_hits']} "
              f"preds={row['calibration_predictions']} "
              f"refs={row['calibration_references']} "
              f"f1={row['calibration_f1']})")
    index = {}
    for row in result["summary_rows"]:
        if row["row_type"] in ("micro", "coverage"):
            index[(row["row_type"], row["condition_id"], row["scope_id"],
                   row["vote_class"])] = row
    print("G6+G2 micro and coverage (multi model, no routing):")
    for condition in CONDITIONS:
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
    print("Prediction key diffs vs multi_w0 (G6+G2):")
    for spec in INPUT_SPECS:
        input_id = spec["input_id"]
        row = next(
            r for r in result["summary_rows"]
            if r["row_type"] == "prediction_diff"
            and r["input_id"] == input_id and r["scope_id"] == "G6+G2")
        print(f"  {input_id}: keys {row['base_keys']}->{row['input_keys']} "
              f"added={row['added_keys']} removed={row['removed_keys']} "
              f"identical={row['identical_key_set']} "
              f"max_score_diff={row['max_abs_score_diff']}")
    print("Perturbation stability:")
    for row in raw["stability.csv"]:
        print(f"  {row['group_id']}: added={row['added_keys']} "
              f"removed={row['removed_keys']} "
              f"identical={row['identical_key_set']} "
              f"max_prediction_diff={row['max_abs_prediction_score_diff']} "
              f"max_raw_score_diff={row['max_abs_raw_score_diff']}")
    print("Width summary (8 widths equal-weight mean / worst F1):")
    for model_id in SUMMARY_MODELS:
        row = next(
            r for r in result["summary_rows"]
            if r["row_type"] == "width_summary"
            and r["model_id"] == model_id and r["scope_id"] == "G6+G2"
            and r["family"] == "")
        print(f"  {model_id}: Pmean={row['mean_precision']} "
              f"Rmean={row['mean_recall']} F1mean={row['mean_f1']} "
              f"worst={row['worst_f1']}@{row['worst_input_id']}")
    print("Examples:", ", ".join(result["diagnostics"]["example_kinds"]))
    print("Gate empty frames/removed:", result["diagnostics"]["gate_total_empty"],
          result["diagnostics"]["gate_total_removed"])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path,
                     help="New or empty output directory for summary CSV")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty directory for detail CSV files")
    cli.add_argument("--model-dir", type=Path,
                     help="New or empty directory for multi.npz")
    args = cli.parse_args(argv)
    if args.first_time or args.out or args.raw_out or args.model_dir:
        if not args.first_time or not args.out:
            cli.error("--first-time and --out are required together")
        model_dir = args.model_dir if args.model_dir else args.out / "models"
        try:
            ensure_fresh(args.out, "--out")
            if args.raw_out:
                ensure_fresh(args.raw_out, "--raw-out")
            ensure_fresh(model_dir, "--model-dir")
            result = compute(args.first_time)
            write_outputs(args.out, args.raw_out, model_dir, result)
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
