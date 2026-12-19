"""Study 36: paired synthetic training of the fixed seven-family detector.

An independent generator mirrors voice_study.synthetic's exact RNG call order
for seeds 11-14 (training) and 15 (synthetic calibration), returning the PCM,
labels and both the original stereo features and the features of the
left/right-mean duplicated dual-channel downmix extracted from the same event
stream.  The frozen local/voices.npz model is the baseline; two new models are
trained with centered ridge regression on the same 672-dim feature layout:
a mono-only model (penalty 10, thresholds calibrated on seed-15 mono only) and
a paired joint model (equal-weight stack of stereo and mono rows, penalty 20,
shared thresholds calibrated by matching each calibration input separately to
the same references and summing TP/predictions/references).  No real chart
audio or labels are used for training or threshold calibration.

All three models are evaluated on both inputs on the three pinned 96 s Study
34/35 windows, reusing Study 34's PCM hashes, per-family global matching and
unique family pairs.  The per-family and micro precision/recall/F1, TP/FP/FN
and pair coverage are reported for G6, G2, G1 and G6+G2.  A routed endpoint
uses the mono-only model only when the two channels are sample-by-sample
identical and the original model otherwise; this is an exact-equality rule,
not a near-mono detector.
"""
import argparse
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import choice_conflicts as cc
import listening
import mix_choice_coverage as mc
import onsets
import side_ablation as sa
import voice_audio
import voice_study
from reproduce import read_csv, write_csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROJECT = ROOT.parent
DEFAULT_MODEL = PROJECT / "local" / "voices.npz"
AUDIT_ROOT = PROJECT / "local" / "paired-voice-36"
STUDY34_ROOT = PROJECT / "local" / "mix-choice-34"
STUDY34_RAW = STUDY34_ROOT / "raw"
STUDY35_ROOT = PROJECT / "local" / "side-ablation-35"
SNAPSHOT = "paired_voice_fit.csv"
STUDY35_SHA256 = "497c420b4f668536270c48f76ba742a40e44d007c667b6742b3a15f3b8e71d7c"

NAMES = tuple(voice_audio.NAMES)
GROUP_ORDER = ("G6", "G2", "G1")
EXPECTED_GROUPS = mc.EXPECTED_GROUPS
SCOPES = sa.SCOPES
VOTE_CLASSES = ("consistent", "conflict", "no_vote")
VOTE_FILTERS = ("all",) + VOTE_CLASSES
COVERAGES = ("both", "only_one", "none")
STATES = ("both", "only_selected", "only_background", "none")
STATE_SUFFIXES = ("detect_a", "detect_b", "coverage", "only_family", "only_role", "state")
FEATURE_DIM = sa.FEATURE_DIM

TRAIN_SEEDS = (11, 12, 13, 14)
CALIB_SEED = 15
MONO_PENALTY = 10.0
JOINT_PENALTY = 20.0
CALIB_TOLERANCE_FRAMES = 2

MODEL_IDS = ("orig", "mono", "joint")
INPUTS = ("stereo", "mono")
EVAL_CONDITIONS = (
    dict(condition_id="orig_stereo", condition_order=1, label_zh="原模型·立体声",
         model_id="orig", input="stereo", route="direct"),
    dict(condition_id="orig_mono", condition_order=2, label_zh="原模型·下混",
         model_id="orig", input="mono", route="direct"),
    dict(condition_id="mono_stereo", condition_order=3, label_zh="单声道专用·立体声",
         model_id="mono", input="stereo", route="direct"),
    dict(condition_id="mono_mono", condition_order=4, label_zh="单声道专用·下混",
         model_id="mono", input="mono", route="direct"),
    dict(condition_id="joint_stereo", condition_order=5, label_zh="配对联合·立体声",
         model_id="joint", input="stereo", route="direct"),
    dict(condition_id="joint_mono", condition_order=6, label_zh="配对联合·下混",
         model_id="joint", input="mono", route="direct"),
)
ROUTED_CONDITIONS = (
    dict(condition_id="routed_stereo", condition_order=7, label_zh="路由端点·立体声",
         model_id="orig", input="stereo", route="exact_equal_mono_else_orig",
         mapped_condition="orig_stereo"),
    dict(condition_id="routed_mono", condition_order=8, label_zh="路由端点·下混",
         model_id="mono", input="mono", route="exact_equal_mono_else_orig",
         mapped_condition="mono_mono"),
)
CONDITIONS = EVAL_CONDITIONS + ROUTED_CONDITIONS
EVAL_CONDITION_IDS = tuple(c["condition_id"] for c in EVAL_CONDITIONS)
CONDITION_IDS = tuple(c["condition_id"] for c in CONDITIONS)
CONDITION_BY_ID = {c["condition_id"]: c for c in CONDITIONS}
MODEL_META = {
    "orig": dict(label_zh="原模型（冻结基线）", condition_order=1,
                 training_inputs="frozen local/voices.npz", train_seeds="",
                 calibration_seed="", train_rows="", ridge_lambda="",
                 note="frozen baseline; not retrained"),
    "mono": dict(label_zh="单声道专用", condition_order=2,
                 training_inputs="synthetic mono (mean-duplicated)",
                 train_seeds="|".join(str(s) for s in TRAIN_SEEDS),
                 calibration_seed=str(CALIB_SEED), train_rows=str(4 * 4000),
                 ridge_lambda="10", note="centered ridge penalty 10"),
    "joint": dict(label_zh="配对联合", condition_order=3,
                 training_inputs="synthetic stereo + mono paired stack",
                 train_seeds="|".join(str(s) for s in TRAIN_SEEDS),
                 calibration_seed=str(CALIB_SEED), train_rows=str(8 * 4000),
                 ridge_lambda="20", note="equal-weight stack of both inputs; penalty 20 keeps per-event weight"),
}

COMPARISONS = (
    dict(comparison_id="stereo_cost_joint", from_condition="orig_stereo",
         to_condition="joint_stereo", label_zh="立体声代价：原模型→配对联合"),
    dict(comparison_id="stereo_cost_mono_model", from_condition="orig_stereo",
         to_condition="mono_stereo", label_zh="立体声代价：原模型→单声道专用"),
    dict(comparison_id="mono_gain_mono_model", from_condition="orig_mono",
         to_condition="mono_mono", label_zh="下混缓解：原模型→单声道专用"),
    dict(comparison_id="mono_gain_joint", from_condition="orig_mono",
         to_condition="joint_mono", label_zh="下混缓解：原模型→配对联合"),
    dict(comparison_id="routed_endpoint", from_condition="orig_stereo",
         to_condition="mono_mono", label_zh="路由端点：原模型立体声→单声道专用下混"),
)

TRAINING_SEED_FIELDS = (
    "seed", "role", "input", "frames", "feature_dim", "total_positive_labels",
    "label_counts", "pcm_sha256", "labels_sha256", "features_sha256",
)
MODEL_FIELDS = (
    "model_id", "condition_order", "label_zh", "training_inputs", "train_seeds",
    "calibration_seed", "train_rows", "ridge_lambda", "note",
    "center_sha256", "weights_sha256", "bias_sha256", "thresholds_sha256",
    "weights_frobenius_norm", "max_abs_weight", "model_file",
    "model_file_bytes", "model_file_sha256", "frozen_baseline",
)
THRESHOLD_FIELDS = (
    "model_id", "family", "threshold", "grid_min", "grid_max", "grid_steps",
    "tie_rule", "calibration_inputs", "calibration_hits",
    "calibration_predictions", "calibration_references", "calibration_f1",
)
PCM_FIELDS = sa.PCM_FIELDS
ROUTING_FIELDS = (
    "group_id", "input", "frames", "identical_channels", "mismatched_samples",
    "max_abs_channel_diff", "selected_model", "routed_condition",
    "endpoint_expected_condition", "route_rule",
)
GATE_FIELDS = sa.GATE_FIELDS
FAMILY_MATCH_FIELDS = sa.FAMILY_MATCH_FIELDS
ONSET_FIELDS = sa.ONSET_FIELDS
PREDICTION_FIELDS = sa.PREDICTION_FIELDS

MAIN_META_FIELDS = ("condition_id", "condition_order", "label_zh", "model_id", "input")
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
FAMILY_SUMMARY_FIELDS = (
    *MAIN_META_FIELDS, *SCOPE_FIELDS, "family", *METRIC_FIELDS,
)
MICRO_FIELDS = (*MAIN_META_FIELDS, *SCOPE_FIELDS, *METRIC_FIELDS)
COVERAGE_SUMMARY_FIELDS = (
    *MAIN_META_FIELDS, *SCOPE_FIELDS, "vote_class", *COVERAGE_FIELDS,
)
MAIN_FIELDS = (
    "row_type", *MAIN_META_FIELDS, *SCOPE_FIELDS, "family", "vote_class",
    *METRIC_FIELDS, *COVERAGE_FIELDS,
)
PAIR_BASE_FIELDS = sa.PAIR_BASE_FIELDS
PAIR_LONG_FIELDS = (
    "condition", *PAIR_BASE_FIELDS,
    "detect_a", "detect_b", "coverage", "only_family", "only_role", "state",
)
PAIR_WIDE_FIELDS = (
    *mc.PAIR_FIELDS,
    *tuple(f"{cid}_{suffix}" for cid in EVAL_CONDITION_IDS for suffix in STATE_SUFFIXES),
    *tuple(f"{c['comparison_id']}_{kind}" for c in COMPARISONS
           for kind in ("state_change", "coverage_change")),
)
TRANSITION_FIELDS = sa.TRANSITION_FIELDS
TRANSITION_CONSISTENT_FIELDS = sa.TRANSITION_CONSISTENT_FIELDS
ALIGNMENT_FIELDS = (
    "check_id", "source", "items_compared", "mismatches", "result",
    "description",
)
EXAMPLE_FIELDS = (
    "example_kind", "note", "group_id", "group_size", "measure", "fraction",
    "frame_offset", "time_ms", "family_a", "family_b", "vote_class", "votes_a",
    "votes_b", "selected_family", "chart_directions",
    *tuple(f"{cid}_{suffix}" for cid in EVAL_CONDITION_IDS for suffix in STATE_SUFFIXES),
)
RAW_FILES = (
    "training_seeds.csv", "models.csv", "thresholds.csv", "pcm_hashes.csv",
    "routing.csv", "gate_summary.csv", "family_matching.csv",
    "matched_onsets.csv", "predictions.csv", "pairs.csv", "pairs_wide.csv",
    "family_metrics.csv", "micro_metrics.csv", "coverage_summary.csv",
    "paired_transitions.csv", "paired_transitions_consistent_side.csv",
    "examples.csv", "baseline_alignment.csv",
)

# Pinned Study 35 G6+G2 endpoint numbers (orig_orig=orig_stereo, down_zero=orig_mono).
EXPECTED_FAMILY_G6G2 = {
    "orig_stereo": {
        "bass": (175, 37, 138, 166, 145, 21, 30),
        "piano": (405, 271, 134, 533, 317, 216, 88),
        "lead": (576, 414, 162, 586, 566, 20, 10),
        "kick": (287, 134, 153, 305, 286, 19, 1),
        "snare": (129, 83, 46, 215, 129, 86, 0),
        "oh": (319, 87, 232, 383, 313, 70, 6),
        "ch": (1020, 0, 1020, 794, 626, 168, 394),
    },
    "orig_mono": {
        "bass": (175, 37, 138, 51, 51, 0, 124),
        "piano": (405, 271, 134, 804, 315, 489, 90),
        "lead": (576, 414, 162, 6, 6, 0, 570),
        "kick": (287, 134, 153, 508, 287, 221, 0),
        "snare": (129, 83, 46, 368, 129, 239, 0),
        "oh": (319, 87, 232, 50, 50, 0, 269),
        "ch": (1020, 0, 1020, 0, 0, 0, 1020),
    },
}
EXPECTED_MICRO_G6G2 = {
    "orig_stereo": (2911, 1026, 1885, 2982, 2382, 600, 529),
    "orig_mono": (2911, 1026, 1885, 1787, 838, 949, 2073),
}
EXPECTED_COVERAGE_G6G2 = {
    "orig_stereo": {
        "all": (2486, 1744, 652, "", "", 90),
        "consistent": (1893, 1261, 554, 450, 104, 78),
        "conflict": (53, 51, 2, "", "", 0),
        "no_vote": (540, 432, 96, "", "", 12),
    },
    "orig_mono": {
        "all": (2486, 296, 1215, "", "", 975),
        "consistent": (1893, 208, 979, 953, 26, 706),
        "conflict": (53, 17, 22, "", "", 14),
        "no_vote": (540, 71, 214, "", "", 255),
    },
}
EXPECTED_GROUP_34_COVERAGE = {
    "orig_stereo": {
        "G6": {"all": (1114, 819, 258, "", "", 37),
               "consistent": (819, 586, 204, 143, 61, 29)},
        "G2": {"all": (1372, 925, 394, "", "", 53),
               "consistent": (1074, 675, 350, 307, 43, 49)},
        "G1": {"all": (1369, 925, 391, "", "", 53),
               "consistent": (925, 547, 331, 297, 34, 47)},
    },
    "orig_mono": {
        "G6": {"all": (1114, 143, 564, "", "", 407),
               "consistent": (819, 115, 458, 454, 4, 246)},
        "G2": {"all": (1372, 153, 651, "", "", 568),
               "consistent": (1074, 93, 521, 499, 22, 460)},
        "G1": {"all": (1369, 153, 651, "", "", 565),
               "consistent": (925, 45, 468, 464, 4, 412)},
    },
}


def blank_row(fields, **values):
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"Unknown row fields: {sorted(unknown)}")
    return {field: values.get(field, "") for field in fields}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def array_sha256(array):
    return sha256_bytes(np.ascontiguousarray(array).tobytes())


def ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def threshold_grid():
    return np.arange(.01, .51, .01)


def scope_charts(scope):
    charts = []
    for group_id in scope["groups"]:
        charts.extend(EXPECTED_GROUPS[group_id])
    return charts


def scope_values(scope):
    charts = scope_charts(scope)
    return dict(
        scope_id=scope["scope_id"], scope_kind=scope["scope_kind"],
        groups_included="+".join(scope["groups"]), chart_count=len(charts),
        charts="|".join(charts),
    )


def synthetic_pair(sounds, seed):
    """Independent Study 05 generator copy returning PCM, labels and paired features.

    The RNG calls and their order mirror voice_study.synthetic(..., shifted=None)
    exactly.  The stereo and mono features are extracted from the same PCM;
    mono is the Study 34 left/right mean duplicated into two equal channels.
    """
    pitch_rng = np.random.default_rng(seed + 1000)
    rng = np.random.default_rng(seed)
    banks = [[f for f in sorted(sounds) if voice_study.family(f) == name]
             for name in NAMES]
    other = [f for f in sorted(sounds) if voice_study.family(f) not in NAMES]
    audio = np.zeros((listening.RATE * 40, 2))
    y = np.zeros((4000, len(NAMES)))
    t = 10
    while t < len(y) - 10:
        selected = rng.choice(len(NAMES), size=rng.integers(1, 4), replace=False)
        files = [rng.choice(banks[j]) for j in selected]
        y[t, selected] = 1
        if rng.random() < .4:
            files.append(rng.choice(other))
        start = t * 441 + rng.integers(-220, 221)
        for f in files:
            source = sounds[f]
            wave = source[:len(audio) - start]
            audio[start:start + len(wave)] += wave * rng.uniform(.55, 1.35)
        t += rng.integers(7, 22)
    x_stereo = voice_audio.features(audio, listening.RATE)
    x_mono = voice_audio.features(mc.mono_downmix(audio), listening.RATE)
    return audio, y, x_stereo, x_mono


def build_training_data(sounds):
    rows = []
    data = {}
    for seed in TRAIN_SEEDS + (CALIB_SEED,):
        pcm, y, x_stereo, x_mono = synthetic_pair(sounds, seed)
        if pcm.shape != (listening.RATE * 40, 2):
            raise ValueError(f"Unexpected synthetic PCM shape: {seed}")
        if y.shape != (4000, len(NAMES)):
            raise ValueError(f"Unexpected synthetic label shape: {seed}")
        if x_stereo.shape != (4000, FEATURE_DIM) or x_mono.shape != (4000, FEATURE_DIM):
            raise ValueError(f"Unexpected synthetic feature shape: {seed}")
        if not (np.isfinite(x_stereo).all() and np.isfinite(x_mono).all()):
            raise ValueError(f"Non-finite synthetic features: {seed}")
        role = "train" if seed in TRAIN_SEEDS else "calibration"
        label_counts = "|".join(
            f"{name}:{int(y[:, i].sum())}" for i, name in enumerate(NAMES))
        pcm_digest = array_sha256(pcm)
        labels_digest = array_sha256(y)
        for input_name, features in (("stereo", x_stereo), ("mono", x_mono)):
            rows.append(blank_row(
                TRAINING_SEED_FIELDS, seed=seed, role=role, input=input_name,
                frames=len(y), feature_dim=x_stereo.shape[1],
                total_positive_labels=int(y.sum()), label_counts=label_counts,
                pcm_sha256=pcm_digest, labels_sha256=labels_digest,
                features_sha256=array_sha256(features),
            ))
        data[seed] = dict(
            pcm=pcm, y=y, x_stereo=x_stereo, x_mono=x_mono,
        )
    return rows, data


def center_ridge(x, y, penalty):
    """Centered multi-output ridge regression with the Study 05 solve."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or not len(x):
        raise ValueError("Expected nonempty matching 2-D feature and label arrays")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite training data")
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Penalty must be positive and finite")
    center = x.mean(axis=0)
    bias = y.mean(axis=0)
    xc = x - center
    yc = y - bias
    gram = xc.T @ xc + penalty * np.eye(x.shape[1], dtype=np.float64)
    weights = np.linalg.solve(gram, xc.T @ yc)
    return dict(center=center, bias=bias, weights=weights)


def fit_ridge_model(x_blocks, y_blocks, penalty):
    if not x_blocks or len(x_blocks) != len(y_blocks):
        raise ValueError("Expected matching nonempty block lists")
    return center_ridge(np.vstack(x_blocks), np.vstack(y_blocks), penalty)


def score_params(x, params):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
        raise ValueError("Expected features with shape (frames, 672)")
    return (x - params["center"]) @ params["weights"] + params["bias"]


def calibration_counts(scores_inputs, y, family_index, threshold):
    """Per-input matching against the same references, then summed counts."""
    if not scores_inputs:
        raise ValueError("Expected at least one calibration input")
    y = np.asarray(y)
    ref = np.flatnonzero(y[:, family_index])
    hits = predictions = 0
    for scores in scores_inputs:
        pred = voice_audio.peaks(scores[:, family_index], threshold)
        hits += int(onsets.matches(pred, ref, CALIB_TOLERANCE_FRAMES))
        predictions += len(pred)
    return dict(
        hits=hits, predictions=predictions,
        references=len(ref) * len(scores_inputs),
    )


def select_threshold(scores_inputs, y, family_index):
    """Study 05 per-family grid; first (smallest) threshold wins exact ties."""
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] != len(NAMES):
        raise ValueError("Unexpected calibration labels")
    for scores in scores_inputs:
        if np.asarray(scores).shape != y.shape:
            raise ValueError("Calibration score/label shape mismatch")
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite calibration scores")
    grid = threshold_grid()
    best_threshold = None
    best_quality = None
    best_counts = None
    evaluated = 0
    for threshold in grid:
        counts = calibration_counts(scores_inputs, y, family_index, threshold)
        denominator = counts["predictions"] + counts["references"]
        quality = (2 * counts["hits"] / denominator) if denominator else 0.0
        evaluated += 1
        if best_quality is None or quality > best_quality:
            best_quality = quality
            best_threshold = threshold
            best_counts = counts
    return dict(
        threshold=best_threshold, quality=best_quality, counts=best_counts,
        grid_evaluated=evaluated,
    )


def calibrate_thresholds(scores_inputs, y):
    thresholds = []
    records = []
    for i, family in enumerate(NAMES):
        result = select_threshold(scores_inputs, y, i)
        thresholds.append(result["threshold"])
        records.append(dict(
            family=family, threshold=result["threshold"],
            quality=result["quality"], grid_evaluated=result["grid_evaluated"],
            **result["counts"],
        ))
    return np.asarray(thresholds, dtype=np.float64), records


def fit_mono_model(training_data):
    params = fit_ridge_model(
        [training_data[s]["x_mono"] for s in TRAIN_SEEDS],
        [training_data[s]["y"] for s in TRAIN_SEEDS], MONO_PENALTY)
    calibration = training_data[CALIB_SEED]
    scores = [score_params(calibration["x_mono"], params)]
    thresholds, records = calibrate_thresholds(scores, calibration["y"])
    model = dict(names=np.array(NAMES), **params, thresholds=thresholds)
    return model, records


def fit_joint_model(training_data):
    x_blocks, y_blocks = [], []
    for seed in TRAIN_SEEDS:
        x_blocks.extend([training_data[seed]["x_stereo"],
                         training_data[seed]["x_mono"]])
        y_blocks.extend([training_data[seed]["y"], training_data[seed]["y"]])
    params = fit_ridge_model(x_blocks, y_blocks, JOINT_PENALTY)
    calibration = training_data[CALIB_SEED]
    scores = [
        score_params(calibration["x_stereo"], params),
        score_params(calibration["x_mono"], params),
    ]
    thresholds, records = calibrate_thresholds(scores, calibration["y"])
    model = dict(names=np.array(NAMES), **params, thresholds=thresholds)
    return model, records


def serialize_model(model):
    buffer = io.BytesIO()
    np.savez(
        buffer, names=np.array(NAMES),
        center=np.asarray(model["center"], dtype=np.float64),
        bias=np.asarray(model["bias"], dtype=np.float64),
        weights=np.asarray(model["weights"], dtype=np.float64),
        thresholds=np.asarray(model["thresholds"], dtype=np.float64),
    )
    return buffer.getvalue()


def route_model(pcm, orig_model, mono_model):
    """Exact sample-by-sample equality only; otherwise the original model."""
    pcm = np.asarray(pcm)
    if pcm.ndim != 2 or pcm.shape[1] != 2 or not len(pcm):
        raise ValueError("Expected nonempty stereo PCM")
    identical = bool(np.array_equal(pcm[:, 0], pcm[:, 1]))
    difference = pcm[:, 0] - pcm[:, 1]
    mismatched = int(np.count_nonzero(difference != 0))
    max_abs = float(np.max(np.abs(difference)))
    if identical:
        return dict(model_id="mono", model=mono_model, identical_channels=1,
                    mismatched_samples=0, max_abs_channel_diff=max_abs)
    return dict(model_id="orig", model=orig_model, identical_channels=0,
                mismatched_samples=mismatched,
                max_abs_channel_diff=max_abs)


def load_baseline_model():
    raw = DEFAULT_MODEL.read_bytes()
    if sha256_bytes(raw) != mc.MODEL_SHA256:
        raise ValueError("Unexpected baseline model SHA-256")
    model = mc.load_model(DEFAULT_MODEL)
    sa.validate_model(model)
    return model, raw


def build_model_rows(orig_model, mono_model, joint_model, model_files, orig_bytes):
    rows = []
    specs = (
        ("orig", orig_model, orig_bytes, "voices.npz", True),
        ("mono", mono_model, model_files["mono.npz"], "mono.npz", False),
        ("joint", joint_model, model_files["joint.npz"], "joint.npz", False),
    )
    for model_id, model, file_bytes, file_name, frozen in specs:
        meta = MODEL_META[model_id]
        rows.append(blank_row(
            MODEL_FIELDS, model_id=model_id,
            condition_order=meta["condition_order"], label_zh=meta["label_zh"],
            training_inputs=meta["training_inputs"],
            train_seeds=meta["train_seeds"],
            calibration_seed=meta["calibration_seed"],
            train_rows=meta["train_rows"], ridge_lambda=meta["ridge_lambda"],
            note=meta["note"],
            center_sha256=array_sha256(model["center"]),
            weights_sha256=array_sha256(model["weights"]),
            bias_sha256=array_sha256(model["bias"]),
            thresholds_sha256=array_sha256(model["thresholds"]),
            weights_frobenius_norm=f"{float(np.linalg.norm(model['weights'])):.12f}",
            max_abs_weight=f"{float(np.max(np.abs(model['weights']))):.12f}",
            model_file=file_name, model_file_bytes=len(file_bytes),
            model_file_sha256=sha256_bytes(file_bytes),
            frozen_baseline=int(frozen),
        ))
    return rows


def build_threshold_rows(orig_model, mono_records, joint_records):
    grid = threshold_grid()
    rows = []
    for i, family in enumerate(NAMES):
        rows.append(blank_row(
            THRESHOLD_FIELDS, model_id="orig", family=family,
            threshold=f"{float(orig_model['thresholds'][i]):.12f}",
            grid_min=f"{float(grid[0]):.2f}", grid_max=f"{float(grid[-1]):.2f}",
            grid_steps=len(grid), tie_rule="frozen baseline; not recalibrated",
            calibration_inputs="local/voices.npz (frozen)",
            calibration_hits="", calibration_predictions="",
            calibration_references="", calibration_f1="",
        ))
        for model_id, records, label in (
                ("mono", mono_records, "synthetic mono seed15"),
                ("joint", joint_records,
                 "synthetic stereo+mono seed15 (per-input match, summed)")):
            record = records[i]
            rows.append(blank_row(
                THRESHOLD_FIELDS, model_id=model_id, family=family,
                threshold=f"{float(record['threshold']):.12f}",
                grid_min=f"{float(grid[0]):.2f}",
                grid_max=f"{float(grid[-1]):.2f}",
                grid_steps=len(grid),
                tie_rule="first maximum on ascending grid",
                calibration_inputs=label,
                calibration_hits=record["hits"],
                calibration_predictions=record["predictions"],
                calibration_references=record["references"],
                calibration_f1=ratio(2 * record["hits"],
                                     record["predictions"] + record["references"]),
            ))
    return rows


def build_family_metrics(family_matching_rows):
    rows = []
    for condition in EVAL_CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            groups = scope["groups"]
            scope_meta = scope_values(scope)
            for family in NAMES:
                subset = [
                    r for r in family_matching_rows
                    if r["condition"] == cid and r["group_id"] in groups
                    and r["family"] == family
                ]
                refs = sum(int(r["reference_onsets"]) for r in subset)
                play = sum(int(r["reference_playable_onsets"]) for r in subset)
                bg = sum(int(r["reference_background_onsets"]) for r in subset)
                preds = sum(int(r["predictions"]) for r in subset)
                tp = sum(int(r["matched"]) for r in subset)
                fp = sum(int(r["unmatched_prediction"]) for r in subset)
                fn = sum(int(r["unmatched_reference"]) for r in subset)
                if refs != play + bg or refs != tp + fn or preds != tp + fp:
                    raise AssertionError("Family metric closure failed")
                rows.append(blank_row(
                    FAMILY_SUMMARY_FIELDS, condition_id=cid,
                    condition_order=condition["condition_order"],
                    label_zh=condition["label_zh"],
                    model_id=condition["model_id"], input=condition["input"],
                    **scope_meta, family=family, reference_onsets=refs,
                    reference_playable_onsets=play,
                    reference_background_onsets=bg, predictions=preds,
                    tp=tp, fp=fp, fn=fn, precision=ratio(tp, preds),
                    recall=ratio(tp, refs), f1=ratio(2 * tp, 2 * tp + fp + fn),
                ))
    return rows


def build_micro_metrics(family_metrics):
    rows = []
    for condition in EVAL_CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            subset = [r for r in family_metrics
                      if r["condition_id"] == cid and r["scope_id"] == sid]
            if len(subset) != len(NAMES):
                raise AssertionError("Micro metric family count mismatch")
            refs = sum(int(r["reference_onsets"]) for r in subset)
            play = sum(int(r["reference_playable_onsets"]) for r in subset)
            bg = sum(int(r["reference_background_onsets"]) for r in subset)
            preds = sum(int(r["predictions"]) for r in subset)
            tp = sum(int(r["tp"]) for r in subset)
            fp = sum(int(r["fp"]) for r in subset)
            fn = sum(int(r["fn"]) for r in subset)
            if refs != play + bg or refs != tp + fn or preds != tp + fp:
                raise AssertionError("Micro metric closure failed")
            rows.append(blank_row(
                MICRO_FIELDS, condition_id=cid,
                condition_order=condition["condition_order"],
                label_zh=condition["label_zh"],
                model_id=condition["model_id"], input=condition["input"],
                **scope_values(scope), reference_onsets=refs,
                reference_playable_onsets=play,
                reference_background_onsets=bg, predictions=preds,
                tp=tp, fp=fp, fn=fn, precision=ratio(tp, preds),
                recall=ratio(tp, refs), f1=ratio(2 * tp, 2 * tp + fp + fn),
            ))
    return rows


def build_coverage_summary(pair_long):
    rows = []
    for condition in EVAL_CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            groups = scope["groups"]
            scope_meta = scope_values(scope)
            subset = [r for r in pair_long
                      if r["condition"] == cid and r["group_id"] in groups]
            for vote_filter in VOTE_FILTERS:
                part = subset if vote_filter == "all" else [
                    r for r in subset if r["vote_class"] == vote_filter]
                pairs = len(part)
                counts = Counter(r["coverage"] for r in part)
                both = counts["both"]
                only_one = counts["only_one"]
                none = counts["none"]
                if both + only_one + none != pairs:
                    raise AssertionError("Coverage closure failed")
                if vote_filter == "consistent":
                    roles = Counter(r["only_role"] for r in part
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
                    COVERAGE_SUMMARY_FIELDS, condition_id=cid,
                    condition_order=condition["condition_order"],
                    label_zh=condition["label_zh"],
                    model_id=condition["model_id"], input=condition["input"],
                    **scope_meta, vote_class=vote_filter, pairs=pairs,
                    both_detected=both, only_one=only_one,
                    only_one_selected=selected_cell,
                    only_one_background=background_cell, none_detected=none,
                    both_rate=ratio(both, pairs),
                    only_one_rate=ratio(only_one, pairs),
                    only_one_selected_rate=selected_rate,
                    only_one_background_rate=background_rate,
                    none_detected_rate=ratio(none, pairs),
                ))
    return rows


def build_pair_tables(pairs34, stats):
    pair_long = []
    index = {}
    for cid in EVAL_CONDITION_IDS:
        for base in pairs34:
            state = sa.condition_pair_state(cid, base, stats)
            values = dict(condition=cid,
                          **{field: base[field] for field in PAIR_BASE_FIELDS},
                          **state)
            row = blank_row(PAIR_LONG_FIELDS, **values)
            pair_long.append(row)
            key = (cid, base["group_id"], str(base["measure"]),
                   base["fraction"], base["family_a"], base["family_b"])
            if key in index:
                raise ValueError(f"Duplicate long pair key: {key}")
            index[key] = row
    pair_wide = []
    for base in pairs34:
        row = {field: base[field] for field in mc.PAIR_FIELDS}
        for cid in EVAL_CONDITION_IDS:
            key = (cid, base["group_id"], str(base["measure"]),
                   base["fraction"], base["family_a"], base["family_b"])
            state = index[key]
            for suffix in STATE_SUFFIXES:
                row[f"{cid}_{suffix}"] = str(state[suffix])
        for comparison in COMPARISONS:
            left = comparison["from_condition"]
            right = comparison["to_condition"]
            cid = comparison["comparison_id"]
            row[f"{cid}_state_change"] = (
                f"{row[f'{left}_state']}->{row[f'{right}_state']}")
            row[f"{cid}_coverage_change"] = (
                f"{row[f'{left}_coverage']}->{row[f'{right}_coverage']}")
        pair_wide.append(blank_row(PAIR_WIDE_FIELDS, **row))
    return pair_long, pair_wide


def build_transitions(pair_wide):
    rows = []
    consistent_rows = []
    for comparison in COMPARISONS:
        cid = comparison["comparison_id"]
        left, right = comparison["from_condition"], comparison["to_condition"]
        for scope in SCOPES:
            scope_rows = [r for r in pair_wide
                          if r["group_id"] in scope["groups"]]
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
            consistent = [r for r in scope_rows
                          if r["vote_class"] == "consistent"]
            counts = Counter(
                (r[f"{left}_state"], r[f"{right}_state"])
                for r in consistent)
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


def build_snapshot_rows(family_metrics, micro_metrics, coverage_summary,
                        route_map):
    family_index = {(r["condition_id"], r["scope_id"], r["family"]): r
                    for r in family_metrics}
    micro_index = {(r["condition_id"], r["scope_id"]): r
                   for r in micro_metrics}
    coverage_index = {(r["condition_id"], r["scope_id"], r["vote_class"]): r
                      for r in coverage_summary}
    base_rows = {}

    def to_main(row_type, row, family="", vote_class=""):
        values = dict(
            row_type=row_type,
            condition_id=row["condition_id"],
            condition_order=row["condition_order"],
            label_zh=row["label_zh"], model_id=row["model_id"],
            input=row["input"], scope_id=row["scope_id"],
            scope_kind=row["scope_kind"],
            groups_included=row["groups_included"],
            chart_count=row["chart_count"], charts=row["charts"],
            family=family, vote_class=vote_class,
        )
        for field in METRIC_FIELDS:
            values[field] = row.get(field, "")
        for field in COVERAGE_FIELDS:
            values[field] = row.get(field, "")
        return blank_row(MAIN_FIELDS, **values)

    for condition in EVAL_CONDITIONS:
        cid = condition["condition_id"]
        rows = []
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                rows.append(to_main("family", family_index[(cid, sid, family)],
                                    family=family))
            rows.append(to_main("micro", micro_index[(cid, sid)]))
            for vote_filter in VOTE_FILTERS:
                rows.append(to_main(
                    "coverage", coverage_index[(cid, sid, vote_filter)],
                    vote_class=vote_filter))
        base_rows[cid] = rows

    snapshot = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        if condition["route"] == "direct":
            snapshot.extend(base_rows[cid])
            continue
        source = route_map[cid]
        if source not in base_rows:
            raise ValueError(f"Routed condition maps to non-evaluated condition: {source}")
        for row in base_rows[source]:
            copy = dict(row)
            copy["condition_id"] = cid
            copy["condition_order"] = condition["condition_order"]
            copy["label_zh"] = condition["label_zh"]
            copy["model_id"] = condition["model_id"]
            copy["input"] = condition["input"]
            if _row_key(copy) in {_row_key(r) for r in snapshot}:
                raise AssertionError(f"Duplicate snapshot key: {cid}")
            snapshot.append(blank_row(MAIN_FIELDS, **copy))
    return snapshot


def build_examples(pair_wide, pairs34, baseline_examples34):
    by_key = {}
    for row in pair_wide:
        key = (row["group_id"], str(row["measure"]), row["fraction"],
               row["family_a"], row["family_b"])
        by_key[key] = row
    examples = []

    def example_row(kind, note, row):
        values = dict(
            example_kind=kind, note=note,
            **{f: row[f] for f in (
                "group_id", "group_size", "measure", "fraction",
                "frame_offset", "time_ms", "family_a", "family_b",
                "vote_class", "votes_a", "votes_b", "selected_family",
                "chart_directions")},
        )
        for cid in EVAL_CONDITION_IDS:
            for suffix in STATE_SUFFIXES:
                values[f"{cid}_{suffix}"] = row[f"{cid}_{suffix}"]
        return blank_row(EXAMPLE_FIELDS, **values)

    target = by_key.get(("G6", "13", "3/8", "lead", "oh"))
    if target is None:
        raise ValueError("Missing G6 #013+3/8 lead/oh example")
    examples.append(example_row(
        "specific_example",
        "G6 #013+3/8 lead/oh: 3 lead vs 2 oh; shown across all six model x input conditions",
        target))

    baseline_rules = (
        ("fail_stereo_only_background",
         "consistent pair, orig_stereo only background (same rule as Study 34/35)",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_state"] == "only_background"),
        ("fail_stereo_none",
         "consistent pair, orig_stereo none",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_coverage"] == "none"),
        ("fail_stereo_both_to_mono_none",
         "consistent pair, orig_stereo both and orig_mono none",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_coverage"] == "both"
         and r["orig_mono_coverage"] == "none"),
        ("fail_mono_only_selected_background_loss",
         "consistent pair, orig_stereo both and orig_mono only_selected",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_state"] == "both"
         and r["orig_mono_state"] == "only_selected"),
        ("fail_stereo_both_to_mono_only_background",
         "consistent pair, orig_stereo both and orig_mono only_background",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_state"] == "both"
         and r["orig_mono_state"] == "only_background"),
        ("fail_background_to_selected_shift",
         "consistent pair, orig_stereo only_background and orig_mono only_selected",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_state"] == "only_background"
         and r["orig_mono_state"] == "only_selected"),
    )
    for kind, note, predicate in baseline_rules:
        row = next((r for r in pair_wide if predicate(r)), None)
        if row is None:
            raise ValueError(f"No example found for {kind}")
        examples.append(example_row(kind, note, row))

    # Verify the six baseline failure examples keep Study 34's base rows.
    base_failures = [r for r in baseline_examples34 if r["example_kind"] != "specific_example"]
    if len(base_failures) != len(baseline_rules):
        raise ValueError("Unexpected Study 34 example count")
    for ours, base in zip(examples[1:], base_failures):
        key = (ours["group_id"], str(ours["measure"]), ours["fraction"],
               ours["family_a"], ours["family_b"])
        base_key = (base["group_id"], str(base["measure"]), base["fraction"],
                    base["family_a"], base["family_b"])
        if key != base_key:
            raise ValueError(f"Baseline failure example differs from Study 34: {key}")

    extra_rules = (
        ("improve_mono_specialist_both",
         "consistent pair, mono input: orig_mono not both -> mono_mono both",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_mono_state"] != "both"
         and r["mono_mono_state"] == "both"),
        ("improve_mono_specialist_conflict_both",
         "conflict pair, mono input: orig_mono not both -> mono_mono both",
         lambda r: r["vote_class"] == "conflict"
         and r["orig_mono_state"] != "both"
         and r["mono_mono_state"] == "both"),
        ("improve_joint_mono_both",
         "consistent pair, mono input: orig_mono not both -> joint_mono both",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_mono_state"] != "both"
         and r["joint_mono_state"] == "both"),
        ("degrade_stereo_cost_joint",
         "consistent pair, stereo input: orig_stereo both -> joint_stereo not both",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_state"] == "both"
         and r["joint_stereo_state"] != "both"),
        ("degrade_stereo_cost_mono_specialist",
         "consistent pair, stereo input: orig_stereo both -> mono_stereo not both",
         lambda r: r["vote_class"] == "consistent"
         and r["orig_stereo_state"] == "both"
         and r["mono_stereo_state"] != "both"),
        ("degrade_joint_mono_vs_specialist",
         "consistent pair, mono input: mono_mono both -> joint_mono not both",
         lambda r: r["vote_class"] == "consistent"
         and r["mono_mono_state"] == "both"
         and r["joint_mono_state"] != "both"),
    )
    for kind, note, predicate in extra_rules:
        row = next((r for r in pair_wide if predicate(r)), None)
        if row is not None:
            examples.append(example_row(kind, note, row))
    return examples


def compare_34_predictions(stats, baseline):
    base_rows = baseline["predictions.csv"]
    checked = 0
    for cid, input_name in (("orig_stereo", "stereo"), ("orig_mono", "mono")):
        for group_id in GROUP_ORDER:
            ours = stats[cid][group_id]["prediction_rows"]
            base = [r for r in base_rows
                    if r["group_id"] == group_id and r["input"] == input_name]
            if len(ours) != len(base):
                raise ValueError(f"Study 34 prediction count mismatch: {cid}/{group_id}")
            for our, expected in zip(ours, base):
                for field in ("time_ms", "family", "score", "matched",
                              "reference_frame_offset", "abs_deviation_units",
                              "abs_deviation_ms"):
                    if str(our[field]) != str(expected[field]):
                        raise ValueError(
                            f"Study 34 prediction mismatch: {cid}/{group_id} {field}")
                checked += 1
    return checked


def compare_34_family_matching(stats, baseline):
    base = {(r["group_id"], r["input"], r["family"]): r
            for r in baseline["family_matching.csv"]}
    checked = 0
    for cid, input_name in (("orig_stereo", "stereo"), ("orig_mono", "mono")):
        for group_id in GROUP_ORDER:
            for row in stats[cid][group_id]["family_rows"]:
                expected = base[(group_id, input_name, row["family"])]
                for field in (
                        "reference_onsets", "reference_playable_onsets",
                        "reference_background_onsets", "predictions",
                        "matched", "unmatched_reference",
                        "unmatched_prediction", "total_abs_deviation_units",
                        "total_abs_deviation_ms"):
                    if str(row[field]) != str(expected[field]):
                        raise ValueError(
                            f"Study 34 family matching mismatch: "
                            f"{cid}/{group_id}/{row['family']} {field}")
                checked += 1
    return checked


def compare_34_onsets(stats, baseline):
    base_rows = baseline["matched_onsets.csv"]
    checked = 0
    for cid, input_name in (("orig_stereo", "stereo"), ("orig_mono", "mono")):
        for group_id in GROUP_ORDER:
            ours = stats[cid][group_id]["onset_rows"]
            base = [r for r in base_rows
                    if r["group_id"] == group_id and r["input"] == input_name]
            if len(ours) != len(base):
                raise ValueError(f"Study 34 onset count mismatch: {cid}/{group_id}")
            for our, expected in zip(ours, base):
                for field in ("family", "frame_offset", "time_ms", "playable",
                              "matched", "pred_time_ms", "abs_deviation_units",
                              "abs_deviation_ms"):
                    if str(our[field]) != str(expected[field]):
                        raise ValueError(
                            f"Study 34 onset mismatch: {cid}/{group_id} {field}")
                checked += 1
    return checked


def compare_34_pair_states(pair_wide, pairs34):
    fields = ("detect_a", "detect_b", "coverage", "only_family", "only_role", "state")
    checked = 0
    if len(pair_wide) != len(pairs34):
        raise ValueError("Study 34 pair row count mismatch")
    for wide, base in zip(pair_wide, pairs34):
        for cid, input_name in (("orig_stereo", "stereo"), ("orig_mono", "mono")):
            for field in fields:
                if str(wide[f"{cid}_{field}"]) != str(base[f"{input_name}_{field}"]):
                    raise ValueError(
                        f"Study 34 pair state mismatch: {cid}/{base['group_id']} {field}")
            checked += 1
    return checked


def compare_34_coverage_snapshot(coverage_summary, baseline):
    base = {(r["scope_id"], r["input"], r["vote_class"]): r
            for r in baseline["mix_choice_coverage.csv"]}
    index = {(r["condition_id"], r["scope_id"], r["vote_class"]): r
             for r in coverage_summary}
    fields = (
        "pairs", "both_detected", "only_one", "only_one_selected",
        "only_one_background", "none_detected", "both_rate", "only_one_rate",
        "only_one_selected_rate", "only_one_background_rate",
        "none_detected_rate",
    )
    checked = 0
    for cid, input_name in (("orig_stereo", "stereo"), ("orig_mono", "mono")):
        for scope in SCOPES:
            for vote_filter in VOTE_FILTERS:
                ours = index[(cid, scope["scope_id"], vote_filter)]
                expected = base[(scope["scope_id"], input_name, vote_filter)]
                for field in fields:
                    if str(ours[field]) != str(expected[field]):
                        raise ValueError(
                            f"Study 34 coverage snapshot mismatch: "
                            f"{cid}/{scope['scope_id']}/{vote_filter}/{field}")
                checked += 1
    return checked


def compare_35_snapshot(family_metrics, coverage_summary, baseline):
    base = baseline["side_ablation.csv"]
    fam_base = {(r["condition"], r["scope_id"], r["family"]): r
                for r in base if r["row_type"] == "family"}
    cov_base = {(r["condition"], r["scope_id"], r["vote_class"]): r
                for r in base if r["row_type"] == "coverage"}
    fam_ours = {(r["condition_id"], r["scope_id"], r["family"]): r
                for r in family_metrics}
    cov_ours = {(r["condition_id"], r["scope_id"], r["vote_class"]): r
                for r in coverage_summary}
    fam_fields = (
        "reference_onsets", "reference_playable_onsets",
        "reference_background_onsets", "predictions", "tp", "fp", "fn",
        "precision", "recall", "f1",
    )
    cov_fields = COVERAGE_FIELDS
    checked = 0
    for cid36, cid35 in (("orig_stereo", "orig_orig"), ("orig_mono", "down_zero")):
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                ours = fam_ours[(cid36, sid, family)]
                expected = fam_base[(cid35, sid, family)]
                for field in fam_fields:
                    if str(ours[field]) != str(expected[field]):
                        raise ValueError(
                            f"Study 35 snapshot mismatch: "
                            f"{cid36}/{sid}/{family}/{field}")
                checked += 1
            for vote_filter in VOTE_FILTERS:
                ours = cov_ours[(cid36, sid, vote_filter)]
                expected = cov_base[(cid35, sid, vote_filter)]
                for field in cov_fields:
                    if str(ours[field]) != str(expected[field]):
                        raise ValueError(
                            f"Study 35 coverage mismatch: "
                            f"{cid36}/{sid}/{vote_filter}/{field}")
                checked += 1
    return checked


def build_alignment_rows(stats, baseline, pairs34, pair_wide, coverage_summary,
                         pcm_rows, family_metrics, route_map):
    rows = []
    model_hash = sha256_bytes(DEFAULT_MODEL.read_bytes())
    if model_hash != mc.MODEL_SHA256:
        raise ValueError("Baseline model changed during computation")

    n_pred = compare_34_predictions(stats, baseline)
    n_fam = compare_34_family_matching(stats, baseline)
    n_onset = compare_34_onsets(stats, baseline)
    n_pairs = compare_34_pair_states(pair_wide, pairs34)
    n_cov34 = compare_34_coverage_snapshot(coverage_summary, baseline)
    n_snap35 = compare_35_snapshot(family_metrics, coverage_summary, baseline)

    def add(check_id, source, items, description):
        rows.append(blank_row(
            ALIGNMENT_FIELDS, check_id=check_id, source=source,
            items_compared=items, mismatches=0, result="match",
            description=description,
        ))

    add("study34_pinned_files",
        "local/mix-choice-34/raw + research/data/mix_choice_coverage.csv", 7,
        "pinned SHA-256 and row counts of seven Study 34 baseline files")
    add("study35_snapshot_hash", "research/data/side_ablation.csv", 1,
        "pinned SHA-256 of Study 35 264-row snapshot")
    add("pair_collection", "Study 34 pairs.csv", len(pairs34),
        "recomputed unique group/instant/family pairs equal Study 34 base fields")
    add("pcm_hashes", "Study 29/34 PCM SHA-256", len(pcm_rows),
        "three rerendered 96 s float64 windows match pinned hashes")
    add("predictions", "Study 34 predictions.csv (stereo+mono)", n_pred,
        "orig_stereo/orig_mono prediction rows match Study 34 endpoint rows")
    add("family_matching", "Study 34 family_matching.csv", n_fam,
        "orig endpoint per-family reference/prediction/matching rows match Study 34")
    add("matched_onsets", "Study 34 matched_onsets.csv", n_onset,
        "orig endpoint onset matching rows match Study 34")
    add("pair_states", "Study 34 pairs.csv stereo/mono states", n_pairs,
        "orig_stereo/orig_mono pair detect/coverage/role/state match Study 34")
    add("coverage_snapshot", "Study 34 mix_choice_coverage.csv (4 scopes x 2 inputs x 4 vote classes)",
        n_cov34, "orig endpoint coverage summary rows match Study 34 snapshot fields")
    add("snapshot35_endpoints", "Study 35 side_ablation.csv (orig_orig/down_zero, 4 scopes)",
        n_snap35, "orig endpoint family/coverage snapshot rows match Study 35")
    add("voice_audio_direct", "voice_audio.predict(stereo/mono) direct calls", 6,
        "three groups x two endpoint inputs equal direct voice_audio.predict output")
    add("baseline_model_hash", "local/voices.npz", 1,
        "frozen original model SHA-256 unchanged before/after computation")
    return rows


def compute(archive):
    archive = mc.verify_archive(archive)
    if cc.WINDOW_FRAMES != 96 * listening.RATE or cc.WINDOW_FRAMES != 56 * cc.BAR:
        raise ValueError("Unexpected study window")
    baseline = sa.load_study34_baseline()
    snapshot35_path = DATA / "side_ablation.csv"
    if not snapshot35_path.is_file():
        raise FileNotFoundError(snapshot35_path)
    raw35 = snapshot35_path.read_bytes()
    if sha256_bytes(raw35) != STUDY35_SHA256:
        raise ValueError("Unexpected Study 35 snapshot SHA-256")
    baseline["side_ablation.csv"] = read_csv("side_ablation.csv", DATA)

    orig_model, orig_bytes = load_baseline_model()
    charts = cc.load_charts(archive)
    groups = cc.group_charts(charts, cc.CHART_ORDER)
    if {g["group_id"]: g["charts"] for g in groups} != EXPECTED_GROUPS:
        raise ValueError("Unexpected Study 29 groups")
    if tuple(g["group_id"] for g in groups) != GROUP_ORDER:
        raise ValueError("Unexpected group order")
    pairs34 = sa.collect_pairs_and_check_baseline(
        charts, groups, baseline["pairs.csv"])

    frame_charts, sounds = listening.load_archive(archive)
    training_rows, training_data = build_training_data(sounds)
    mono_model, mono_records = fit_mono_model(training_data)
    joint_model, joint_records = fit_joint_model(training_data)
    sa.validate_model(mono_model)
    sa.validate_model(joint_model)
    del training_data

    model_files = {
        "mono.npz": serialize_model(mono_model),
        "joint.npz": serialize_model(joint_model),
    }
    models = {"orig": orig_model, "mono": mono_model, "joint": joint_model}
    model_rows = build_model_rows(
        orig_model, mono_model, joint_model, model_files, orig_bytes)
    threshold_rows = build_threshold_rows(orig_model, mono_records, joint_records)

    pcm34 = {r["group_id"]: r for r in baseline["pcm_hashes.csv"]}
    stats = {cid: {} for cid in EVAL_CONDITION_IDS}
    pcm_rows = []
    routing_rows = []
    gate_rows = []
    direct_checks = 0

    for group in groups:
        group_id = group["group_id"]
        representative = group["charts"][0]
        fresh_refs = mc.reference_onsets(charts[representative])
        base_refs = sa.reference_dict_from_study34(
            baseline["matched_onsets.csv"], group_id)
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
            matches_study29=1, matches_study34=1,
        ))
        mono = np.ascontiguousarray(mc.mono_downmix(window), dtype="<f8")
        x_stereo = voice_audio.features(window, listening.RATE)
        x_mono = voice_audio.features(mono, listening.RATE)
        if x_stereo.shape != (9600, FEATURE_DIM) or x_mono.shape != (9600, FEATURE_DIM):
            raise ValueError("Unexpected evaluation feature shape")
        if not (np.isfinite(x_stereo).all() and np.isfinite(x_mono).all()):
            raise ValueError("Non-finite evaluation features")
        mask = sa.side_column_mask()
        if np.any(x_mono[:, mask] != 0.0):
            raise ValueError("Downmix features have nonzero Side")
        if not np.any(x_stereo[:, mask] != 0.0):
            raise ValueError("Stereo features have zero Side")

        pcm_map = {"stereo": window, "mono": mono}
        feature_map = {"stereo": x_stereo, "mono": x_mono}
        for input_name in INPUTS:
            pcm = pcm_map[input_name]
            route = route_model(pcm, orig_model, mono_model)
            routed_condition = f"{route['model_id']}_{input_name}"
            expected_condition = "orig_stereo" if input_name == "stereo" else "mono_mono"
            if route["identical_channels"]:
                expected_condition = f"mono_{input_name}"
            if routed_condition != expected_condition:
                raise ValueError(
                    f"Routing condition mismatch: {group_id}/{input_name} "
                    f"{routed_condition} != {expected_condition}")
            routing_rows.append(blank_row(
                ROUTING_FIELDS, group_id=group_id, input=input_name,
                frames=len(pcm),
                identical_channels=route["identical_channels"],
                mismatched_samples=route["mismatched_samples"],
                max_abs_channel_diff=f"{route['max_abs_channel_diff']:.12g}",
                selected_model=route["model_id"],
                routed_condition=routed_condition,
                endpoint_expected_condition=expected_condition,
                route_rule="exact_equal_mono_else_orig",
            ))

        for model_id in MODEL_IDS:
            model = models[model_id]
            for input_name in INPUTS:
                cid = f"{model_id}_{input_name}"
                x = feature_map[input_name]
                diagnostics = sa.predict_with_diagnostics(x, model)
                rows = diagnostics["rows"]
                if model_id == "orig":
                    direct = voice_audio.predict(
                        pcm_map[input_name], listening.RATE, orig_model)
                    if rows != direct:
                        raise ValueError(
                            f"Direct predict mismatch: {cid}/{group_id}")
                    direct_checks += 1
                analysis = sa.analyze_predictions(cid, group_id, rows, fresh_refs)
                analysis["detections"] = rows
                analysis["diagnostics"] = diagnostics
                stats[cid][group_id] = analysis
                closure_ok = (
                    diagnostics["threshold_candidates"]
                    - diagnostics["hat_removed"]
                    - diagnostics["nonempty_gate_removed"]
                    == diagnostics["predictions"])
                if not closure_ok:
                    raise AssertionError("Gate accounting closure failed")
                gate_rows.append(blank_row(
                    GATE_FIELDS, condition=cid, group_id=group_id,
                    frames=len(x),
                    empty_feature_frames=diagnostics["empty_feature_frames"],
                    nonempty_feature_frames=len(x) - diagnostics["empty_feature_frames"],
                    threshold_peak_candidates=diagnostics["threshold_candidates"],
                    hat_removed=diagnostics["hat_removed"],
                    nonempty_gate_removed=diagnostics["nonempty_gate_removed"],
                    predictions=diagnostics["predictions"],
                    hat_gate_available=diagnostics["hat_gate_available"],
                    closure_ok=int(closure_ok),
                ))
        del window, mono, x_stereo, x_mono
    if direct_checks != 6:
        raise AssertionError("Expected six direct voice_audio.predict checks")

    route_by_input = {}
    for input_name in INPUTS:
        values = {r["routed_condition"] for r in routing_rows
                  if r["input"] == input_name}
        if len(values) != 1:
            raise ValueError(f"Nonuniform routing: {input_name}")
        route_by_input[f"routed_{input_name}"] = values.pop()
    route_map = dict(route_by_input)
    if route_map != {"routed_stereo": "orig_stereo",
                     "routed_mono": "mono_mono"}:
        raise ValueError(f"Unexpected routed endpoint map: {route_map}")

    pair_long, pair_wide = build_pair_tables(pairs34, stats)
    family_matching_rows = []
    onset_rows = []
    prediction_rows = []
    for cid in EVAL_CONDITION_IDS:
        for group_id in GROUP_ORDER:
            family_matching_rows.extend(stats[cid][group_id]["family_rows"])
            onset_rows.extend(stats[cid][group_id]["onset_rows"])
            prediction_rows.extend(stats[cid][group_id]["prediction_rows"])

    family_metrics = build_family_metrics(family_matching_rows)
    micro_metrics = build_micro_metrics(family_metrics)
    coverage_summary = build_coverage_summary(pair_long)
    alignment_rows = build_alignment_rows(
        stats, baseline, pairs34, pair_wide, coverage_summary, pcm_rows,
        family_metrics, route_map)
    snapshot_rows = build_snapshot_rows(
        family_metrics, micro_metrics, coverage_summary, route_map)
    transition_rows, consistent_transition_rows = build_transitions(pair_wide)
    baseline_examples34 = baseline["examples.csv"]
    example_rows = build_examples(pair_wide, pairs34, baseline_examples34)

    raw = {
        "training_seeds.csv": training_rows,
        "models.csv": model_rows,
        "thresholds.csv": threshold_rows,
        "pcm_hashes.csv": pcm_rows,
        "routing.csv": routing_rows,
        "gate_summary.csv": gate_rows,
        "family_matching.csv": family_matching_rows,
        "matched_onsets.csv": onset_rows,
        "predictions.csv": prediction_rows,
        "pairs.csv": pair_long,
        "pairs_wide.csv": pair_wide,
        "family_metrics.csv": family_metrics,
        "micro_metrics.csv": micro_metrics,
        "coverage_summary.csv": coverage_summary,
        "paired_transitions.csv": transition_rows,
        "paired_transitions_consistent_side.csv": consistent_transition_rows,
        "examples.csv": example_rows,
        "baseline_alignment.csv": alignment_rows,
    }
    if tuple(raw) != RAW_FILES:
        raise AssertionError("RAW_FILES order does not match built raw outputs")
    diagnostics = dict(
        route_map=route_map,
        direct_predict_checks=direct_checks,
        alignment={r["check_id"]: int(r["items_compared"])
                   for r in alignment_rows},
        model_file_sha256={name: sha256_bytes(data)
                           for name, data in model_files.items()},
        model_weights_sha256={model_id: array_sha256(models[model_id]["weights"])
                              for model_id in MODEL_IDS},
        gate_total_empty=sum(int(r["empty_feature_frames"]) for r in gate_rows),
        gate_total_removed=sum(int(r["nonempty_gate_removed"]) for r in gate_rows),
        examples=len(example_rows),
    )
    return dict(
        summary_rows=snapshot_rows, raw=raw,
        model_files=model_files, diagnostics=diagnostics,
        groups=list(GROUP_ORDER),
    )


def ensure_fresh(path, label):
    path = Path(path)
    resolved = path.resolve()
    protected = [DATA.resolve(), STUDY34_ROOT.resolve(), STUDY35_ROOT.resolve()]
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


def print_report(result):
    raw = result["raw"]
    diag = result["diagnostics"]
    print("Training seeds 11-14; calibration seed 15 (synthetic only; no real chart tuning)")
    print("Ridge penalties: mono=10, joint=20 (equal-weight stereo+mono stack)")
    for row in raw["routing.csv"]:
        print(f"Routing {row['group_id']} {row['input']}: identical_channels="
              f"{row['identical_channels']} mismatched={row['mismatched_samples']} "
              f"selected={row['selected_model']} condition={row['routed_condition']}")
    print("Baseline alignment:")
    for row in raw["baseline_alignment.csv"]:
        print(f"  {row['check_id']}: {row['items_compared']} items, "
              f"mismatches={row['mismatches']} ({row['result']})")
    print("Models:")
    for row in raw["models.csv"]:
        print(f"  {row['model_id']}: lambda={row['ridge_lambda']} "
              f"weights_sha256={row['weights_sha256']} "
              f"model_file_sha256={row['model_file_sha256']}")
    print("New-model thresholds:")
    for row in raw["thresholds.csv"]:
        if row["model_id"] != "orig":
            print(f"  {row['model_id']} {row['family']}: {row['threshold']} "
                  f"(cal F1 {row['calibration_f1']})")
    snapshot = {(r["condition_id"], r["row_type"], r["scope_id"],
                 r["family"], r["vote_class"]): r
                for r in result["summary_rows"]}
    print("G6+G2 micro and pair coverage:")
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        m = snapshot[(cid, "micro", "G6+G2", "", "")]
        all_cov = snapshot[(cid, "coverage", "G6+G2", "", "all")]
        con_cov = snapshot[(cid, "coverage", "G6+G2", "", "consistent")]
        conf = snapshot[(cid, "coverage", "G6+G2", "", "conflict")]
        print(f"  {cid}: P={m['precision']} R={m['recall']} F1={m['f1']} "
              f"TP={m['tp']} FP={m['fp']} FN={m['fn']} "
              f"| all both/only/none={all_cov['both_detected']}/"
              f"{all_cov['only_one']}/{all_cov['none_detected']} "
              f"| consistent both/sel/bg/none={con_cov['both_detected']}/"
              f"{con_cov['only_one_selected']}/{con_cov['only_one_background']}/"
              f"{con_cov['none_detected']} "
              f"| conflict both/only/none={conf['both_detected']}/"
              f"{conf['only_one']}/{conf['none_detected']}")
    kinds = [r["example_kind"] for r in raw["examples.csv"]]
    print("Examples:", ", ".join(kinds))
    print("Gate empty frames/removed:", diag["gate_total_empty"],
          diag["gate_total_removed"])


def _row_key(row):
    return (row["row_type"], row["condition_id"], row["scope_id"],
            row["family"], row["vote_class"])


def expected_main_keys():
    keys = []
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                keys.append(("family", cid, sid, family, ""))
            keys.append(("micro", cid, sid, "", ""))
            for vote_filter in VOTE_FILTERS:
                keys.append(("coverage", cid, sid, "", vote_filter))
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
    require(len(rows) == 384, (
        "main rows: 8 conditions x 4 scopes x (7 families + 1 micro + 4 coverage)"))
    require(tuple(rows[0].keys()) == MAIN_FIELDS, "main columns")
    observed_keys = [_row_key(r) for r in rows]
    require(observed_keys == expected_main_keys(), "main row order/keys")
    indexed = {_row_key(r): r for r in rows}

    scope_meta = {scope["scope_id"]: scope_values(scope) for scope in SCOPES}
    chart_strings = {
        scope["scope_id"]: (
            "+".join(scope["groups"]), len(scope_charts(scope)),
            "|".join(scope_charts(scope)))
        for scope in SCOPES
    }
    for row in rows:
        cid = row["condition_id"]
        meta = CONDITION_BY_ID[cid]
        require(row["condition_order"] == str(meta["condition_order"]),
                "condition order")
        require(row["label_zh"] == meta["label_zh"], "condition label")
        require(row["model_id"] == meta["model_id"], "condition model")
        require(row["input"] == meta["input"], "condition input")
        groups_included, chart_count, charts = chart_strings[row["scope_id"]]
        require(row["scope_kind"] == ("summary" if row["scope_id"] == "G6+G2"
                                      else "group"), "scope kind")
        require(row["groups_included"] == groups_included, "groups included")
        require(row["chart_count"] == str(chart_count), "chart count")
        require(row["charts"] == charts, "charts")
        if row["row_type"] in ("family", "micro"):
            require(row["vote_class"] == "", "metric row vote_class blank")
            require(all(row[field] == "" for field in COVERAGE_FIELDS),
                    "metric row coverage cells blank")
            if row["row_type"] == "family":
                require(row["family"] in NAMES, "family name")
            else:
                require(row["family"] == "", "micro family blank")
            refs = int(row["reference_onsets"])
            play = int(row["reference_playable_onsets"])
            bg = int(row["reference_background_onsets"])
            preds = int(row["predictions"])
            tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
            require(min(refs, play, bg, preds, tp, fp, fn) >= 0, "negative metric")
            require(refs == play + bg, "reference split closure")
            require(refs == tp + fn, "FN closure: references = TP + FN")
            require(preds == tp + fp, "FP closure: predictions = TP + FP")
            require(rate_ok(row["precision"], tp, preds), "precision")
            require(rate_ok(row["recall"], tp, refs), "recall")
            require(rate_ok(row["f1"], 2 * tp, 2 * tp + fp + fn), "f1")
        elif row["row_type"] == "coverage":
            require(row["family"] == "", "coverage family blank")
            require(all(row[field] == "" for field in METRIC_FIELDS),
                    "coverage metric cells blank")
            pairs = int(row["pairs"])
            both = int(row["both_detected"])
            only_one = int(row["only_one"])
            none = int(row["none_detected"])
            require(min(pairs, both, only_one, none) >= 0, "negative coverage")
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
                require(selected + background == only_one,
                        "consistent only_one split closure")
                require(selected >= 0 and background >= 0,
                        "consistent split negative")
                require(rate_ok(row["only_one_selected_rate"], selected, pairs),
                        "only_selected rate")
                require(rate_ok(row["only_one_background_rate"], background, pairs),
                        "only_background rate")
            else:
                require(all(row[field] == "" for field in (
                    "only_one_selected", "only_one_background",
                    "only_one_selected_rate", "only_one_background_rate")),
                    "split fields must be blank outside consistent")
        else:
            raise ValueError(f"Unknown row_type: {row['row_type']}")

    # Micro rows aggregate the seven family rows.
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            fam_rows = [indexed[("family", cid, sid, family, "")]
                        for family in NAMES]
            micro = indexed[("micro", cid, sid, "", "")]
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions", "tp", "fp", "fn"):
                require(int(micro[field]) == sum(int(r[field]) for r in fam_rows),
                        f"micro family sum {cid} {sid} {field}")

    # Vote-class and scope closures.
    for condition in CONDITIONS:
        cid = condition["condition_id"]
        for scope in SCOPES:
            sid = scope["scope_id"]
            all_row = indexed[("coverage", cid, sid, "", "all")]
            class_rows = [indexed[("coverage", cid, sid, "", vc)]
                          for vc in VOTE_CLASSES]
            for field in ("pairs", "both_detected", "only_one", "none_detected"):
                require(int(all_row[field]) == sum(int(r[field]) for r in class_rows),
                        f"vote-class closure {cid} {sid} {field}")
            consistent = indexed[("coverage", cid, sid, "", "consistent")]
            require(int(consistent["only_one_selected"])
                    + int(consistent["only_one_background"])
                    == int(consistent["only_one"]),
                    "consistent split closure")
        for vote_filter in VOTE_FILTERS:
            combined = indexed[("coverage", cid, "G6+G2", "", vote_filter)]
            g6 = indexed[("coverage", cid, "G6", "", vote_filter)]
            g2 = indexed[("coverage", cid, "G2", "", vote_filter)]
            for field in ("pairs", "both_detected", "only_one",
                          "only_one_selected", "only_one_background",
                          "none_detected"):
                if g6[field] == "" and g2[field] == "":
                    require(combined[field] == "",
                            f"G6+G2 coverage blank closure {cid} {vote_filter} {field}")
                else:
                    require(combined[field] == str(
                        int(g6[field]) + int(g2[field])),
                        f"G6+G2 coverage closure {cid} {vote_filter} {field}")
        for row_type, family in (("family", f) for f in NAMES):
            combined = indexed[(row_type, cid, "G6+G2", family, "")]
            g6 = indexed[(row_type, cid, "G6", family, "")]
            g2 = indexed[(row_type, cid, "G2", family, "")]
            for field in (
                    "reference_onsets", "reference_playable_onsets",
                    "reference_background_onsets", "predictions", "tp", "fp", "fn"):
                require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                        f"G6+G2 family closure {cid} {family} {field}")
        combined = indexed[("micro", cid, "G6+G2", "", "")]
        g6 = indexed[("micro", cid, "G6", "", "")]
        g2 = indexed[("micro", cid, "G2", "", "")]
        for field in (
                "reference_onsets", "reference_playable_onsets",
                "reference_background_onsets", "predictions", "tp", "fp", "fn"):
            require(int(combined[field]) == int(g6[field]) + int(g2[field]),
                    f"G6+G2 micro closure {cid} {field}")

    # Routed endpoint rows duplicate the exact endpoint model/input rows.
    for routed in ROUTED_CONDITIONS:
        cid = routed["condition_id"]
        mapped = routed["mapped_condition"]
        require(routed["model_id"] in MODEL_IDS, "routed model id")
        for scope in SCOPES:
            sid = scope["scope_id"]
            for family in NAMES:
                a = indexed[("family", cid, sid, family, "")]
                b = indexed[("family", mapped, sid, family, "")]
                for field in (
                        *METRIC_FIELDS,):
                    require(a[field] == b[field],
                            f"routed closure {cid} {sid} {family} {field}")
            a = indexed[("micro", cid, sid, "", "")]
            b = indexed[("micro", mapped, sid, "", "")]
            for field in METRIC_FIELDS:
                require(a[field] == b[field],
                        f"routed micro closure {cid} {sid} {field}")
            for vote_filter in VOTE_FILTERS:
                a = indexed[("coverage", cid, sid, "", vote_filter)]
                b = indexed[("coverage", mapped, sid, "", vote_filter)]
                for field in COVERAGE_FIELDS:
                    require(a[field] == b[field],
                            f"routed coverage closure {cid} {sid} {vote_filter} {field}")

    # Pinned Study 34/35 original endpoint baselines (G6+G2 and group coverage).
    for cid, expected_family in EXPECTED_FAMILY_G6G2.items():
        for family in NAMES:
            row = indexed[("family", cid, "G6+G2", family, "")]
            actual = tuple(int(row[field]) for field in (
                "reference_onsets", "reference_playable_onsets",
                "reference_background_onsets", "predictions", "tp", "fp", "fn"))
            require(actual == expected_family[family],
                    f"pinned G6+G2 family {cid} {family}")
        micro = indexed[("micro", cid, "G6+G2", "", "")]
        actual_micro = tuple(int(micro[field]) for field in (
            "reference_onsets", "reference_playable_onsets",
            "reference_background_onsets", "predictions", "tp", "fp", "fn"))
        require(actual_micro == EXPECTED_MICRO_G6G2[cid],
                f"pinned G6+G2 micro {cid}")
        for vote_filter, expected in EXPECTED_COVERAGE_G6G2[cid].items():
            row = indexed[("coverage", cid, "G6+G2", "", vote_filter)]
            actual = (
                int(row["pairs"]), int(row["both_detected"]),
                int(row["only_one"]),
                row["only_one_selected"] if row["only_one_selected"] == "" else int(row["only_one_selected"]),
                row["only_one_background"] if row["only_one_background"] == "" else int(row["only_one_background"]),
                int(row["none_detected"]),
            )
            require(actual == expected,
                    f"pinned G6+G2 coverage {cid} {vote_filter}")
        for scope_id, classes in EXPECTED_GROUP_34_COVERAGE[cid].items():
            for vote_filter, expected in classes.items():
                row = indexed[("coverage", cid, scope_id, "", vote_filter)]
                actual = (
                    int(row["pairs"]), int(row["both_detected"]),
                    int(row["only_one"]),
                    row["only_one_selected"] if row["only_one_selected"] == "" else int(row["only_one_selected"]),
                    row["only_one_background"] if row["only_one_background"] == "" else int(row["only_one_background"]),
                    int(row["none_detected"]),
                )
                require(actual == expected,
                        f"pinned group34 coverage {cid} {scope_id} {vote_filter}")

    print("Family/micro FP-FN closure: OK")
    print("Coverage closure and vote-class split: OK")
    print("Scope closure G6+G2: OK")
    print("Routed endpoint equality closure: OK")
    print("Pinned Study 34/35 baseline endpoints: OK")
    print("OK - paired voice fit: 3 models x 2 inputs + 2 routed endpoints, "
          "4 scopes, 3855 unique pairs")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--first-time", type=Path, help="Original First Time ZIP")
    cli.add_argument("--out", type=Path,
                     help="New or empty output directory for summary CSV")
    cli.add_argument("--raw-out", type=Path,
                     help="New or empty directory for detail CSV files")
    cli.add_argument("--model-dir", type=Path,
                     help="New or empty directory for mono.npz and joint.npz")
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
