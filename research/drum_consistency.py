"""Study 45: paired score-consistency penalty for the four drum columns.

Study 06 trained ``mixed`` with synthetics (seeds 11-14), six real Groove
train recordings D, and six random-melody overlays X (train_pair seeds 101+i
by original records index), followed by centered ridge regression (lambda 10)
and fixed original thresholds.  This script reproduces that frozen model
exactly, then adds one fixed penalty on the four drum columns:

    min ||Y - (X-center)W - bias||^2 + 10 ||W||^2 + ||Delta W_drums||^2

``Delta`` stacks, for each train recording, the direct feature difference
X - D on the common prefix of the paired frames (no separate centering).
The mismatch control replaces D by np.roll(D, +100, axis=0) inside each
segment's own common prefix only.  The three melody columns (bass, piano,
lead) are left exactly equal to the reproduced mixed06 model.  Coefficients
are fixed (1 for the penalty, 0 for baseline) and no thresholds, timing or
test labels are used in fitting or calibration.  Three models are frozen and
then evaluated on the same six Groove test segments D / D+T / T from Study 41
and regressed on FirstTime 7KA stereo as in Study 06.  This is an exploratory
retest on seen segments and the same sample library, not independent
generalization.
"""
import argparse
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import drum_level_control as dlc
import drum_retention as dr
import groove_data
import groove_eval
import listening
from listening import BAR, RATE
from onsets import matches
from reproduce import write_csv
import voice_audio
from voice_audio import NAMES
from voice_study import family as sample_family

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"

STUDY06_SNAPSHOT = DATA / "groove_eval.csv"
STUDY06_SNAPSHOT_SHA256 = (
    "9cb5fee9447ecbe1f3843aee73e71ccc81b859f3b50d2a416d1d0d470462c91f")
STUDY41_SNAPSHOT = DATA / "drum_retention.csv"
STUDY41_SNAPSHOT_SHA256 = (
    "501ad309ca44b1eb25331b115028445f982884062d287b1f271d3562853538aa")
ORIGINAL_MODEL_FILE = "local/voices.npz"
ORIGINAL_MODEL_SHA256 = (
    "4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace")
MIXED06_MODEL_FILE = "local/voices-joint-mixed.npz"
MIXED06_MODEL_SHA256 = (
    "22eccf1a979fe102d9f735c9c9e0ce883160cb694831977c36ed11873adb25e7")

SYNTHETIC_SEEDS = (11, 12, 13, 14)
OVERLAY_SEED_BASE = 101
ROLL_FRAMES = 100
PENALTY_COEFFICIENT = 1.0
RIDGE_LAMBDA = 10.0
TOLERANCE_MS = 25
FEATURE_DIM = 672
N_FAMILIES = len(NAMES)
DRUM_FAMILIES = tuple(dr.DRUM_FAMILIES)
TONAL_FAMILIES = tuple(dr.TONAL_FAMILIES)
FAMILY_SCOPES = DRUM_FAMILIES + ("drums4",)
SEGMENT_IDS = tuple(dr.SEGMENT_IDS)
SEGMENT_LABELS = SEGMENT_IDS + ("TOTAL",)
TOTAL = "TOTAL"

MODEL_SPECS = (
    {
        "model_id": "mixed06",
        "order": 1,
        "role": "06 mixed baseline retrained (penalty 0)",
        "training_group": "baseline06_retrain_lambda0",
        "penalty_coefficient": 0.0,
        "delta_mode": "none",
        "roll_frames": 0,
    },
    {
        "model_id": "aligned",
        "order": 2,
        "role": "matched consistency penalty lambda=1, Delta=X-D",
        "training_group": "consistency_penalty1_aligned",
        "penalty_coefficient": PENALTY_COEFFICIENT,
        "delta_mode": "aligned",
        "roll_frames": 0,
    },
    {
        "model_id": "mismatch",
        "order": 3,
        "role": "mismatch control lambda=1, Delta=X-roll(D,+100)",
        "training_group": "consistency_penalty1_mismatch100",
        "penalty_coefficient": PENALTY_COEFFICIENT,
        "delta_mode": "mismatch",
        "roll_frames": ROLL_FRAMES,
    },
)
MODEL_IDS = tuple(spec["model_id"] for spec in MODEL_SPECS)
MODEL_BY_ID = {spec["model_id"]: spec for spec in MODEL_SPECS}
TRAINING_GROUP = {spec["model_id"]: spec["training_group"] for spec in MODEL_SPECS}

_PROTECTED_OUTPUT_ROOTS = (
    DATA,
    PROJECT / "local" / "paired-voice-36",
    PROJECT / "local" / "width-voice-38",
    PROJECT / "local" / "voice-width-37",
    PROJECT / "local" / "mix-choice-34",
    PROJECT / "local" / "side-ablation-35",
    PROJECT / "local" / "groove-transfer-39",
    PROJECT / "local" / "pick-transfer-40",
    PROJECT / "local" / "drum-retention-41",
    PROJECT / "local" / "anchor-context-42",
    PROJECT / "local" / "drum-level-43",
)

TRAINING_PAIR_FIELDS = (
    "pair_type", "order_index", "seed", "records_index", "segment_id",
    "rows", "columns",
)
PAIRED_DELTA_FIELDS = (
    "pair_index", "segment_id", "d_frames", "x_frames", "common_frames",
    "tail_diff", "tail_diff_flag", "drum_labels_equal_common",
    "drum_labels_equal_full", "melody_labels_equal_full", "roll_frames",
    "aligned_delta_rows", "aligned_delta_sumsq", "aligned_delta_sha256",
    "mismatch_delta_rows", "mismatch_delta_sumsq", "mismatch_delta_sha256",
    "mismatch_first_row_uses_segment_tail",
    "mismatch_frame_roll_uses_segment_wrap", "mismatch_within_segment",
)
TRAINING_FIELDS = (
    "model_id", "training_group", "penalty_coefficient", "delta_mode",
    "roll_frames", "train_rows", "synthetic_pairs", "d_pairs", "x_pairs",
    "delta_rows", "delta_sumsq", "synthetic_seeds", "train_record_ids",
    "train_record_indices", "train_overlay_seeds", "center_source",
    "thresholds_source", "fixed_thresholds", "thresholds_equal_original",
    "center_equals_mixed06", "bias_equals_mixed06",
    "weights_melody_equal_mixed06", "weights_drum_max_abs_diff_vs_mixed06",
    "weights_drum_l2_diff_vs_mixed06", "training_sse", "ridge_term_10_w2",
    "consistency_penalty", "total_objective", "aligned_penalty_at_weight",
    "mismatch_penalty_at_weight", "normal_equation_max_abs_residual",
    "augmented_least_squares_equivalent", "zero_penalty_equals_mixed06",
    "matches_local_mixed06_arrays", "tail_diff_policy",
)
MODEL_ARRAY_FIELDS = (
    "model_id", "array", "shape", "dtype", "sha256",
    "equal_to_local_mixed06", "max_abs_diff_to_local_mixed06",
    "equal_to_recomputed_mixed06", "max_abs_diff_to_recomputed_mixed06",
)
MODEL_FILE_FIELDS = (
    "model_id", "role", "training_group", "penalty_coefficient",
    "delta_mode", "roll_frames", "file", "bytes", "sha256_before",
    "sha256_after", "unchanged", "keys", "weights_sha256",
    "center_sha256", "bias_sha256", "thresholds_sha256",
    "equals_local_mixed06_arrays", "melody_weights_equal_mixed06",
    "thresholds_equal_original",
)
INPUT_FIELDS = (
    "segment_id", "drummer", "bar", "frames", "rate", "seconds",
    "d_pcm_sha256", "t_pcm_sha256", "dt_pcm_sha256", "matches_41_input",
    "dt_overlay_exact", "reference_drums", "reference_melody",
    "near_melody_refs", "other_melody_refs", "d_feature_frames",
    "dt_feature_frames", "t_feature_frames", "feature_tail_diff",
    "feature_common_frames", "feature_d_sha256", "feature_dt_sha256",
    "feature_t_sha256",
)
GATE_FIELDS = (
    "model_id", "training_group", "segment_id", "input", "frames",
    "empty_feature_frames", "nonempty_feature_frames",
    "threshold_peak_candidates", "hat_removed", "nonempty_gate_removed",
    "predictions", "hat_gate_available", "closure_ok",
)
PREDICTION_FIELDS = (
    "model_id", "training_group", "segment_id", "input", "family",
    "pred_index", "time_ms", "score",
)
MATCHED_FIELDS = (
    "model_id", "training_group", "segment_id", "input", "family",
    "pred_index", "pred_time_ms", "pred_score", "ref_index", "ref_time_ms",
    "abs_diff_ms", "note",
)
REFERENCE_EVENT_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "ref_index",
    "ref_time_ms", "nearest_melody_ms", "near_melody_le25", "status",
    "d_hit", "d_pred_index", "d_pred_time_ms", "d_abs_diff_ms", "d_score",
    "dt_hit", "dt_pred_index", "dt_pred_time_ms", "dt_abs_diff_ms",
    "dt_score", "t_hit", "t_pred_index", "t_pred_time_ms",
    "t_abs_diff_ms", "dt_t_hit_overlap",
    "baseline_mixed06_d_hit", "baseline_mixed06_dt_hit",
    "in_common_denominator", "common_dt_hit", "common_rescued",
    "common_lost", "all_rescued", "all_lost",
)
MIX_INDEX_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "ref_index",
    "ref_time_ms", "baseline06_d_hit", "baseline06_dt_hit",
    "current_d_hit", "current_dt_hit", "in_common_denominator",
    "common_dt_hit", "common_rescued", "common_lost",
    "all_rescued_vs_baseline06", "all_lost_vs_baseline06",
    "current_dt_pred_index", "current_dt_pred_time_ms",
    "current_dt_abs_diff_ms", "current_dt_score",
)
SNAPSHOT_FIELDS = (
    "model_id", "training_group", "penalty_coefficient", "delta_mode",
    "segment_id", "family", "tolerance_ms", "reference",
    "d_predicted", "d_tp", "d_fp", "d_fn", "d_precision", "d_recall",
    "d_f1", "dt_predicted", "dt_tp", "dt_fp", "dt_fn", "dt_precision",
    "dt_recall", "dt_f1", "both_hit", "lost", "added", "neither",
    "retention_denominator", "retention_rate", "retention_empty",
    "t_drum_false_positive", "t_coincidental_hits", "dt_t_hit_overlap",
    "baseline06_d_tp", "baseline06_dt_tp", "common_denominator",
    "common_dt_hit", "common_baseline_dt_hit", "common_rescued",
    "common_lost", "common_retention_rate", "common_retention_empty",
    "all_rescued_vs_baseline06", "all_lost_vs_baseline06",
)
SCORE_DIFF_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "family_count",
    "frames_d", "frames_dt", "common_frames", "feature_tail_diff",
    "observations", "squared_error_sum", "mse_all_frames",
    "ref_count", "ref_squared_error_sum", "mse_ref_nearest", "ref_empty",
    "score_mean_d", "score_mean_dt", "score_std_d", "score_std_dt",
    "score_std_ratio_dt_over_d",
)
FIRST_TIME_FIELDS = (
    "model_id", "training_group", "track", "family", "tolerance_ms",
    "seconds", "reference", "predicted", "hits", "false_positive", "f1",
    "baseline06_method", "baseline06_match",
)
ENDPOINT41_FIELDS = (
    "model_id", "segment_id", "input", "predictions_actual",
    "predictions_41", "predictions_exact", "score_max_abs_diff",
    "matched_actual", "matched_41", "matched_exact", "reference_events",
    "reference_fields_compared", "reference_fields_exact", "reference_exact",
    "note",
)
BASELINE41_SNAPSHOT_FIELDS = (
    "segment_id", "family", "reference", "d_predicted", "d_tp", "d_fp",
    "d_fn", "d_precision", "d_recall", "d_f1", "dt_predicted", "dt_tp",
    "dt_fp", "dt_fn", "dt_precision", "dt_recall", "dt_f1", "both_hit",
    "lost", "added", "neither", "retention_denominator", "retention_rate",
    "retention_empty", "t_drum_false_positive", "t_coincidental_hits",
    "dt_t_hit_overlap", "fields_compared", "fields_match", "match",
)
FAILURE_FIELDS = (
    "rule", "model_id", "training_group", "segment_id", "family",
    "ref_index", "ref_time_ms", "nearest_melody_ms", "near_melody_le25",
    "baseline_d_hit", "baseline_dt_hit", "current_d_hit", "current_dt_hit",
    "current_d_pred_index", "current_d_pred_time_ms", "current_d_abs_diff_ms",
    "current_dt_pred_index", "current_dt_pred_time_ms",
    "current_dt_abs_diff_ms", "segment_family_reference",
    "segment_family_baseline_d_tp", "segment_family_baseline_dt_tp",
    "segment_family_current_d_tp", "segment_family_current_dt_tp",
    "segment_family_common_lost", "segment_family_common_rescued", "note",
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def _ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def ensure_new_path(path, label, protected=()):
    return dr.ensure_new_path(path, label, protected=protected)


def load_csv(path):
    raw = Path(path).read_bytes()
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def array_sha256(array):
    array = np.asarray(array)
    if array.dtype.kind in "SU":
        payload = "\x00".join(str(x) for x in array.reshape(-1)).encode("utf-8")
    else:
        payload = np.ascontiguousarray(array).tobytes()
    return sha256_bytes(payload)


def load_model_file(path, expected_id=None):
    path = Path(path)
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if set(archive.files) != {
                "names", "center", "bias", "weights", "thresholds"}:
            raise ValueError(f"Unexpected model keys: {archive.files}")
        model = {key: np.array(archive[key]) for key in archive.files}
    if tuple(str(x) for x in model["names"]) != tuple(NAMES):
        raise ValueError("Incompatible model classes")
    shapes = {"center": (FEATURE_DIM,), "bias": (N_FAMILIES,),
              "weights": (FEATURE_DIM, N_FAMILIES), "thresholds": (N_FAMILIES,)}
    for key, shape in shapes.items():
        if model[key].shape != shape or not np.all(np.isfinite(model[key])):
            raise ValueError(f"Bad {key} array in {path}")
    return {"model": model, "sha256": digest, "bytes": len(raw),
            "model_id": expected_id, "path": path}


def load_frozen_sources(project=PROJECT):
    project = Path(project)
    loaded = {}
    for key, relative, expected in (
        ("original", ORIGINAL_MODEL_FILE, ORIGINAL_MODEL_SHA256),
        ("mixed06", MIXED06_MODEL_FILE, MIXED06_MODEL_SHA256),
    ):
        path = project / relative
        if not path.is_file():
            raise ValueError(f"Missing frozen model: {path}")
        meta = load_model_file(path, key)
        if meta["sha256"] != expected:
            raise ValueError(f"Model SHA-256 differs: {path}: {meta['sha256']}")
        loaded[key] = meta["model"]
        loaded[key + "_meta"] = {
            "file": relative, "sha256": meta["sha256"],
            "bytes": meta["bytes"], "path": path,
        }
    return loaded["original"], loaded["mixed06"], loaded


def load_study06_baseline(project=PROJECT):
    path = Path(project) / "research" / "data" / "groove_eval.csv"
    raw = path.read_bytes()
    if sha256_bytes(raw) != STUDY06_SNAPSHOT_SHA256:
        raise ValueError("Study 06 snapshot SHA-256 differs")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def nearest_frame_index(time_ms, frames):
    if frames <= 0:
        raise ValueError("No frames for nearest frame")
    index = int(math.floor(float(time_ms) / 10.0 + 0.5))
    return min(max(index, 0), int(frames) - 1)


# ---------------------------------------------------------------------------
# Training data, deltas and centered ridge / consistency penalty.


def training_specs(records):
    train = [(index, row) for index, row in enumerate(records)
             if row["split"] == "train"]
    test = [row for row in records if row["split"] == "test"]
    if tuple(row["id"] for _, row in train) != tuple(groove_data.TRAIN):
        raise ValueError("Train records/order differ from Groove selection")
    if tuple(row["id"] for row in test) != tuple(groove_data.TEST):
        raise ValueError("Test records/order differ from Groove selection")
    if set(groove_data.TRAIN) & set(groove_data.TEST):
        raise ValueError("Train/test overlap")
    if len(train) != 6 or len(test) != 6:
        raise ValueError("Unexpected train/test counts")
    return train


def _check_pair(x, y, label):
    if (not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray)
            or x.ndim != 2 or y.ndim != 2
            or x.shape[1] != FEATURE_DIM or y.shape[1] != N_FAMILIES
            or len(x) != len(y) or not len(x)
            or not np.all(np.isfinite(x))):
        raise ValueError(f"Bad pair shape/finiteness: {label} {getattr(x, 'shape', None)}")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError(f"Non-binary labels: {label}")


def build_training_pairs(root, records, charts, sounds):
    specs = training_specs(records)
    synth = [groove_eval.synthetic(sounds, seed) for seed in SYNTHETIC_SEEDS]
    for seed, (x, y) in zip(SYNTHETIC_SEEDS, synth):
        _check_pair(x, y, f"synthetic/{seed}")
    dpairs, xpairs = [], []
    pair_rows = []
    for order, seed in enumerate(SYNTHETIC_SEEDS):
        x, y = synth[order]
        pair_rows.append({
            "pair_type": "synthetic", "order_index": order, "seed": seed,
            "records_index": "", "segment_id": "", "rows": int(len(x)),
            "columns": int(x.shape[1]),
        })
    for order, (index, row) in enumerate(specs):
        d_pair = groove_eval.train_pair(root, row)
        x_pair = groove_eval.train_pair(
            root, row, sounds, OVERLAY_SEED_BASE + index)
        _check_pair(*d_pair, f"train_D/{row['id']}")
        _check_pair(*x_pair, f"train_X/{row['id']}")
        dpairs.append(d_pair)
        xpairs.append(x_pair)
        pair_rows.append({
            "pair_type": "train_D", "order_index": order, "seed": "",
            "records_index": index, "segment_id": row["id"],
            "rows": int(len(d_pair[0])), "columns": int(d_pair[0].shape[1]),
        })
        pair_rows.append({
            "pair_type": "train_X", "order_index": order,
            "seed": OVERLAY_SEED_BASE + index, "records_index": index,
            "segment_id": row["id"], "rows": int(len(x_pair[0])),
            "columns": int(x_pair[0].shape[1]),
        })
    paired_meta = []
    for (index, row), (xd, yd), (xx, yx) in zip(specs, dpairs, xpairs):
        tail = abs(len(xd) - len(xx))
        if tail > 1:
            raise ValueError(
                f"Pair length differs by more than one frame: {row['id']} {tail}")
        common = min(len(xd), len(xx))
        drum_equal_common = int(np.array_equal(
            yd[:common, 3:], yx[:common, 3:]))
        if not drum_equal_common:
            raise ValueError(f"Four-drum labels misaligned: {row['id']}")
        drum_equal_full = (int(np.array_equal(yd[:, 3:], yx[:, 3:]))
                           if tail == 0 else "")
        melody_equal_full = (int(np.array_equal(yd[:, :3], yx[:, :3]))
                             if tail == 0 else "")
        paired_meta.append({
            "pair_index": index,
            "segment_id": row["id"],
            "d_frames": int(len(xd)),
            "x_frames": int(len(xx)),
            "common_frames": int(common),
            "tail_diff": int(tail),
            "tail_diff_flag": int(tail == 1),
            "drum_labels_equal_common": drum_equal_common,
            "drum_labels_equal_full": drum_equal_full,
            "melody_labels_equal_full": melody_equal_full,
        })
    return {
        "records": records, "specs": specs, "synth": synth,
        "dpairs": dpairs, "xpairs": xpairs, "pair_rows": pair_rows,
        "paired_meta": paired_meta,
    }


def build_delta(dpairs, xpairs, specs, mode, roll_frames=0):
    if mode not in ("aligned", "mismatch"):
        raise ValueError("delta mode must be aligned or mismatch")
    chunks, meta = [], []
    for (index, row), (xd, _), (xx, _) in zip(specs, dpairs, xpairs):
        common = min(len(xd), len(xx))
        source = xd[:common]
        if mode == "mismatch":
            shifted = np.roll(source, int(roll_frames), axis=0)
        else:
            shifted = source
        delta = np.asarray(xx[:common] - shifted, dtype=np.float64)
        if delta.shape != (common, FEATURE_DIM):
            raise ValueError("Delta shape differs")
        item = {
            "pair_index": index,
            "segment_id": row["id"],
            "rows": int(common),
            "sumsq": float(np.sum(delta * delta)),
            "sha256": dr.pcm_sha256(delta),
        }
        if mode == "mismatch":
            if common <= roll_frames:
                raise ValueError("Segment shorter than circular shift")
            item["first_row_uses_segment_tail"] = int(np.array_equal(
                delta[0], xx[0] - xd[common - roll_frames]))
            item["frame_roll_uses_segment_wrap"] = int(np.array_equal(
                delta[roll_frames], xx[roll_frames] - xd[0]))
            item["within_segment"] = int(
                item["first_row_uses_segment_tail"]
                and item["frame_roll_uses_segment_wrap"])
            if not item["within_segment"]:
                raise ValueError("Mismatch roll crossed segment boundary")
        chunks.append(delta)
        meta.append(item)
    return np.vstack(chunks), meta


def solve_model_weights(A, rhs, baseline_weights, penalty_gram=None,
                        coefficient=0.0):
    """Solve centered ridge; add coefficient * (Delta^T Delta) to drums."""
    if penalty_gram is None or coefficient == 0:
        weights = np.linalg.solve(A, rhs)
        if baseline_weights is not None and not np.array_equal(
                weights, baseline_weights):
            raise AssertionError("Zero penalty did not reproduce baseline weights")
        return weights
    weights = np.asarray(baseline_weights).copy()
    weights[:, 3:] = np.linalg.solve(
        A + float(coefficient) * penalty_gram, rhs[:, 3:])
    return weights


def make_model(weights, center, bias, thresholds, names):
    return {
        "names": np.array(names, copy=True),
        "center": np.array(center, copy=True),
        "bias": np.array(bias, copy=True),
        "weights": np.array(weights, copy=True),
        "thresholds": np.array(thresholds, copy=True),
    }


def train_models(root, records, charts, sounds, original, mixed_local):
    baseline_fit = groove_eval.fit_joint(
        root, records, sounds, original, mixed=True)
    for key in ("names", "center", "bias", "weights", "thresholds"):
        if not np.array_equal(baseline_fit[key], mixed_local[key]):
            raise ValueError(f"fit_joint(mixed=True) differs from local mixed06: {key}")
        if not np.array_equal(baseline_fit["thresholds"], original["thresholds"]):
            raise ValueError("fit_joint thresholds differ from original thresholds")
    built = build_training_pairs(root, records, charts, sounds)
    blocks_x = ([a[0] for a in built["synth"]]
                + [a[0] for a in built["dpairs"]]
                + [a[0] for a in built["xpairs"]])
    blocks_y = ([a[1] for a in built["synth"]]
                + [a[1] for a in built["dpairs"]]
                + [a[1] for a in built["xpairs"]])
    X = np.vstack(blocks_x)
    Y = np.vstack(blocks_y)
    center = X.mean(axis=0)
    bias = Y.mean(axis=0)
    if not (np.array_equal(center, mixed_local["center"])
            and np.array_equal(bias, mixed_local["bias"])):
        raise ValueError("Rebuilt center/bias differ from mixed06")
    X -= center
    A = X.T @ X + RIDGE_LAMBDA * np.eye(FEATURE_DIM)
    Yc = Y - bias
    rhs = X.T @ Yc
    W0 = np.linalg.solve(A, rhs)
    if not np.array_equal(W0, mixed_local["weights"]):
        raise ValueError("Zero-penalty solve differs from local mixed06 weights")
    if not np.array_equal(W0, baseline_fit["weights"]):
        raise ValueError("Zero-penalty solve differs from fit_joint weights")
    delta_aligned, meta_aligned = build_delta(
        built["dpairs"], built["xpairs"], built["specs"], "aligned")
    delta_mismatch, meta_mismatch = build_delta(
        built["dpairs"], built["xpairs"], built["specs"], "mismatch",
        ROLL_FRAMES)
    P_aligned = delta_aligned.T @ delta_aligned
    P_mismatch = delta_mismatch.T @ delta_mismatch
    grams = {"aligned": P_aligned, "mismatch": P_mismatch}
    deltas = {"aligned": delta_aligned, "mismatch": delta_mismatch}
    weights_by = {}
    for spec in MODEL_SPECS:
        mode = spec["delta_mode"]
        coeff = float(spec["penalty_coefficient"])
        if mode == "none":
            weights = np.linalg.solve(A, rhs)
        else:
            weights = solve_model_weights(
                A, rhs, W0, grams[mode], coeff)
        weights_by[spec["model_id"]] = weights
        # Zero-penalty path for every delta mode must restore mixed06 exactly.
        zero_check = solve_model_weights(
            A, rhs, W0, grams.get(mode), 0.0)
        if not np.array_equal(zero_check, W0):
            raise AssertionError("Zero penalty check failed")
    models = {}
    for spec in MODEL_SPECS:
        mid = spec["model_id"]
        weights = weights_by[mid]
        if not np.array_equal(weights[:, :3], W0[:, :3]):
            raise ValueError(f"Melody columns changed for {mid}")
        models[mid] = make_model(
            weights, center, bias, original["thresholds"], mixed_local["names"])
    test_ids = {row["id"] for row in records if row["split"] == "test"}
    train_ids = [row["id"] for _, row in built["specs"]]
    if test_ids & set(train_ids):
        raise AssertionError("Test recording entered training")
    training_rows = []
    aligned_at_w0 = float(np.sum((delta_aligned @ W0[:, 3:]) ** 2))
    mismatch_at_w0 = float(np.sum((delta_mismatch @ W0[:, 3:]) ** 2))
    for spec in MODEL_SPECS:
        mid = spec["model_id"]
        mode = spec["delta_mode"]
        coeff = float(spec["penalty_coefficient"])
        W = weights_by[mid]
        residual = X @ W - Yc
        sse = float(np.sum(residual * residual))
        ridge = float(RIDGE_LAMBDA * np.sum(W * W))
        if mode == "none":
            consistency = 0.0
            delta_rows = 0
            delta_sumsq = 0.0
            penalty_residual = A @ W - rhs
            penalty_at_weight = 0.0
        else:
            delta = deltas[mode]
            gram = grams[mode]
            penalty_vec = delta @ W[:, 3:]
            consistency = float(coeff * np.sum(penalty_vec * penalty_vec))
            delta_rows = int(len(delta))
            delta_sumsq = float(np.sum(delta * delta))
            penalty_residual = np.hstack((
                A @ W[:, :3] - rhs[:, :3],
                A @ W[:, 3:] + coeff * (gram @ W[:, 3:]) - rhs[:, 3:]))
            penalty_at_weight = float(np.sum(penalty_vec * penalty_vec))
        aligned_pen = float(np.sum((delta_aligned @ W[:, 3:]) ** 2))
        mismatch_pen = float(np.sum((delta_mismatch @ W[:, 3:]) ** 2))
        own_penalty = consistency if mode != "none" else 0.0
        total_objective = sse + ridge + own_penalty
        gradient_max = float(np.max(np.abs(penalty_residual)))
        if not np.all(np.isfinite(W)) or gradient_max > 1e-6:
            raise ValueError(f"Unstable fit for {mid}: gradient={gradient_max}")
        weights_diff = W[:, 3:] - W0[:, 3:]
        zero_check = solve_model_weights(
            A, rhs, W0, grams.get(mode), 0.0)
        training_rows.append({
            "model_id": mid,
            "training_group": TRAINING_GROUP[mid],
            "penalty_coefficient": coeff,
            "delta_mode": mode,
            "roll_frames": spec["roll_frames"],
            "train_rows": int(len(X)),
            "synthetic_pairs": len(SYNTHETIC_SEEDS),
            "d_pairs": len(built["dpairs"]),
            "x_pairs": len(built["xpairs"]),
            "delta_rows": delta_rows,
            "delta_sumsq": delta_sumsq,
            "synthetic_seeds": ";".join(str(s) for s in SYNTHETIC_SEEDS),
            "train_record_ids": ";".join(train_ids),
            "train_record_indices": ";".join(
                str(index) for index, _ in built["specs"]),
            "train_overlay_seeds": ";".join(
                str(OVERLAY_SEED_BASE + index) for index, _ in built["specs"]),
            "center_source": "all_training_pairs_mean",
            "thresholds_source": f"fixed original {ORIGINAL_MODEL_FILE}",
            "fixed_thresholds": ";".join(
                str(float(x)) for x in original["thresholds"]),
            "thresholds_equal_original": int(np.array_equal(
                models[mid]["thresholds"], original["thresholds"])),
            "center_equals_mixed06": int(np.array_equal(
                models[mid]["center"], mixed_local["center"])),
            "bias_equals_mixed06": int(np.array_equal(
                models[mid]["bias"], mixed_local["bias"])),
            "weights_melody_equal_mixed06": int(np.array_equal(
                W[:, :3], W0[:, :3])),
            "weights_drum_max_abs_diff_vs_mixed06": float(
                np.max(np.abs(weights_diff))),
            "weights_drum_l2_diff_vs_mixed06": float(
                np.linalg.norm(weights_diff)),
            "training_sse": sse,
            "ridge_term_10_w2": ridge,
            "consistency_penalty": own_penalty,
            "total_objective": total_objective,
            "aligned_penalty_at_weight": aligned_pen,
            "mismatch_penalty_at_weight": mismatch_pen,
            "normal_equation_max_abs_residual": gradient_max,
            "augmented_least_squares_equivalent": int(gradient_max < 1e-6),
            "zero_penalty_equals_mixed06": int(
                np.array_equal(zero_check, W0)),
            "matches_local_mixed06_arrays": int(
                mid == "mixed06" and all(np.array_equal(
                    models[mid][key], mixed_local[key])
                    for key in ("names", "center", "bias", "weights",
                                "thresholds"))),
            "tail_diff_policy": (
                "penalty_uses_common_prefix_only;fit_uses_all_rows"),
        })
    paired_rows = []
    aligned_by = {item["pair_index"]: item for item in meta_aligned}
    mismatch_by = {item["pair_index"]: item for item in meta_mismatch}
    for meta in built["paired_meta"]:
        idx = meta["pair_index"]
        a = aligned_by[idx]
        m = mismatch_by[idx]
        paired_rows.append({
            **meta,
            "roll_frames": ROLL_FRAMES,
            "aligned_delta_rows": a["rows"],
            "aligned_delta_sumsq": a["sumsq"],
            "aligned_delta_sha256": a["sha256"],
            "mismatch_delta_rows": m["rows"],
            "mismatch_delta_sumsq": m["sumsq"],
            "mismatch_delta_sha256": m["sha256"],
            "mismatch_first_row_uses_segment_tail": m[
                "first_row_uses_segment_tail"],
            "mismatch_frame_roll_uses_segment_wrap": m[
                "frame_roll_uses_segment_wrap"],
            "mismatch_within_segment": m["within_segment"],
        })
    return {
        "models": models,
        "training_rows": training_rows,
        "pair_rows": built["pair_rows"],
        "paired_rows": paired_rows,
        "baseline_fit": baseline_fit,
        "train_rows_total": int(len(X)),
    }


def save_and_freeze_models(out, models, project=PROJECT):
    models_dir = Path(out) / "models"
    models_dir.mkdir(parents=True, exist_ok=False)
    frozen, metas = {}, []
    project = Path(project)
    for spec in MODEL_SPECS:
        mid = spec["model_id"]
        source = models[mid]
        path = models_dir / f"{mid}.npz"
        np.savez(
            path, names=source["names"], center=source["center"],
            bias=source["bias"], weights=source["weights"],
            thresholds=source["thresholds"])
        loaded = load_model_file(path, mid)
        frozen[mid] = loaded["model"]
        for key in ("names", "center", "bias", "weights", "thresholds"):
            if not np.array_equal(frozen[mid][key], source[key]):
                raise ValueError(f"Saved model differs after reload: {mid} {key}")
        display = f"models/{mid}.npz"
        metas.append({
            "model_id": mid,
            "role": spec["role"],
            "training_group": spec["training_group"],
            "penalty_coefficient": spec["penalty_coefficient"],
            "delta_mode": spec["delta_mode"],
            "roll_frames": spec["roll_frames"],
            "file": display,
            "bytes": loaded["bytes"],
            "sha256_before": loaded["sha256"],
            "sha256_after": "",
            "unchanged": "",
            "keys": ";".join(loaded["model"].keys()),
            "weights_sha256": array_sha256(loaded["model"]["weights"]),
            "center_sha256": array_sha256(loaded["model"]["center"]),
            "bias_sha256": array_sha256(loaded["model"]["bias"]),
            "thresholds_sha256": array_sha256(loaded["model"]["thresholds"]),
            "equals_local_mixed06_arrays": "",
            "melody_weights_equal_mixed06": "",
            "thresholds_equal_original": "",
            "_path": path,
        })
    return frozen, metas


def model_array_rows(frozen, mixed_local, recomputed, original):
    rows = []
    for mid in MODEL_IDS:
        model = frozen[mid]
        local_weights = np.asarray(mixed_local["weights"])
        recomputed_weights = np.asarray(recomputed["weights"])
        entries = [
            ("names", model["names"], mixed_local["names"],
             recomputed["names"]),
            ("center", model["center"], mixed_local["center"],
             recomputed["center"]),
            ("bias", model["bias"], mixed_local["bias"],
             recomputed["bias"]),
            ("weights", model["weights"], mixed_local["weights"],
             recomputed["weights"]),
            ("weights_melody", model["weights"][:, :3],
             local_weights[:, :3], recomputed_weights[:, :3]),
            ("weights_drums", model["weights"][:, 3:],
             local_weights[:, 3:], recomputed_weights[:, 3:]),
            ("thresholds", model["thresholds"], mixed_local["thresholds"],
             recomputed["thresholds"]),
        ]
        for name, actual, local_ref, rec_ref in entries:
            numeric = name not in ("names",)
            local_eq = int(np.array_equal(actual, local_ref))
            rec_eq = int(np.array_equal(actual, rec_ref))
            local_diff = (float(np.max(np.abs(actual.astype(float)
                                            - local_ref.astype(float))))
                          if numeric else "")
            rec_diff = (float(np.max(np.abs(actual.astype(float)
                                          - rec_ref.astype(float))))
                        if numeric else "")
            rows.append({
                "model_id": mid,
                "array": name,
                "shape": "x".join(str(x) for x in np.asarray(actual).shape),
                "dtype": str(np.asarray(actual).dtype),
                "sha256": array_sha256(actual),
                "equal_to_local_mixed06": local_eq,
                "max_abs_diff_to_local_mixed06": local_diff,
                "equal_to_recomputed_mixed06": rec_eq,
                "max_abs_diff_to_recomputed_mixed06": rec_diff,
            })
    return rows


# ---------------------------------------------------------------------------
# Evaluation on Study 41's six paired segments.


def build_input_rows(segments, input_rows_41, features_by_seg, evidence41):
    by_41 = {row["segment_id"]: row for row in input_rows_41}
    evidence_inputs = {row["segment_id"]: row for row in evidence41["inputs.csv"]}
    rows = []
    for segment in segments:
        sid = segment["segment_id"]
        base = by_41[sid]
        ev = evidence_inputs[sid]
        fd, fdt, ft = features_by_seg[sid]
        match41 = int(
            base["d_pcm_sha256"] == ev["d_pcm_sha256"]
            and base["t_pcm_sha256"] == ev["t_pcm_sha256"]
            and base["dt_pcm_sha256"] == ev["dt_pcm_sha256"])
        if not match41:
            raise ValueError(f"Input hashes differ from Study 41: {sid}")
        rows.append({
            "segment_id": sid,
            "drummer": segment["drummer"],
            "bar": segment["bar"],
            "frames": int(base["frames"]),
            "rate": int(base["rate"]),
            "seconds": round(float(base["seconds"]), 6),
            "d_pcm_sha256": base["d_pcm_sha256"],
            "t_pcm_sha256": base["t_pcm_sha256"],
            "dt_pcm_sha256": base["dt_pcm_sha256"],
            "matches_41_input": match41,
            "dt_overlay_exact": int(base["dt_overlay_exact"]),
            "reference_drums": int(base["drum_ref_count"]),
            "reference_melody": int(base["melody_ref_count"]),
            "near_melody_refs": int(base["near_melody_ref_count"]),
            "other_melody_refs": int(base["other_melody_ref_count"]),
            "d_feature_frames": int(len(fd)),
            "dt_feature_frames": int(len(fdt)),
            "t_feature_frames": int(len(ft)),
            "feature_tail_diff": int(abs(len(fd) - len(fdt))),
            "feature_common_frames": int(min(len(fd), len(fdt))),
            "feature_d_sha256": dr.pcm_sha256(fd),
            "feature_dt_sha256": dr.pcm_sha256(fdt),
            "feature_t_sha256": dr.pcm_sha256(ft),
        })
    return rows


def evaluate_segments(segments, models):
    features_by_seg = {}
    for segment in segments:
        sid = segment["segment_id"]
        fd = voice_audio.features(segment["D"], RATE)
        fdt = voice_audio.features(segment["DT"], RATE)
        ft = voice_audio.features(segment["T"], RATE)
        if abs(len(fd) - len(fdt)) > 1:
            raise ValueError(f"Test feature tail differs >1 frame: {sid}")
        features_by_seg[sid] = (fd, fdt, ft)
    prediction_rows, matched_rows, gate_rows = [], [], []
    predictions = {}
    matches_detail = {}
    for segment in segments:
        sid = segment["segment_id"]
        melody_times = segment["melody_refs"]
        refs_by_family = {
            name: [item for item in segment["drum_refs"]
                   if item["family"] == name]
            for name in DRUM_FAMILIES
        }
        for mid in MODEL_IDS:
            model = models[mid]
            group = TRAINING_GROUP[mid]
            for input_id, input_index in (("D", 0), ("DT", 1), ("T", 2)):
                x = features_by_seg[sid][input_index]
                diag = dlc.predict_with_diagnostics(x, model)
                removed = (diag["hat_removed"]
                           + diag["nonempty_gate_removed"])
                closure = int(
                    diag["threshold_candidates"] - removed
                    == diag["predictions"])
                if closure != 1:
                    raise AssertionError(
                        f"Gate closure failed: {mid} {sid} {input_id}")
                gate_rows.append({
                    "model_id": mid, "training_group": group,
                    "segment_id": sid, "input": input_id,
                    "frames": int(x.shape[0]),
                    "empty_feature_frames": diag["empty_feature_frames"],
                    "nonempty_feature_frames": diag["nonempty_feature_frames"],
                    "threshold_peak_candidates": diag["threshold_candidates"],
                    "hat_removed": diag["hat_removed"],
                    "nonempty_gate_removed": diag["nonempty_gate_removed"],
                    "predictions": diag["predictions"],
                    "hat_gate_available": diag["hat_gate_available"],
                    "closure_ok": closure,
                })
                by_family = dlc.group_predictions(diag["rows"])
                for fam in DRUM_FAMILIES:
                    items = by_family[fam]
                    predictions[(mid, sid, input_id, fam)] = list(items)
                    for pred_index, (time_ms, score) in enumerate(items):
                        prediction_rows.append({
                            "model_id": mid, "training_group": group,
                            "segment_id": sid, "input": input_id,
                            "family": fam, "pred_index": pred_index,
                            "time_ms": int(time_ms),
                            "score": round(float(score), 6),
                        })
                    ref_items = refs_by_family[fam]
                    ref_times = [item["ref_time_ms"] for item in ref_items]
                    pred_times = [time_ms for time_ms, _ in items]
                    pairs = dr.match_indices(
                        pred_times, ref_times, TOLERANCE_MS)
                    detail_by_ref = {}
                    for pred_index, ref_index in pairs:
                        pred_time = pred_times[pred_index]
                        pred_score = items[pred_index][1]
                        ref_time = ref_times[ref_index]
                        detail = {
                            "pred_index": pred_index,
                            "pred_time_ms": pred_time,
                            "pred_score": pred_score,
                            "ref_index": ref_index,
                            "ref_time_ms": ref_time,
                            "abs_diff_ms": round(abs(pred_time - ref_time), 6),
                        }
                        detail_by_ref[ref_index] = detail
                        matched_rows.append({
                            "model_id": mid, "training_group": group,
                            "segment_id": sid, "input": input_id,
                            "family": fam, "pred_index": pred_index,
                            "pred_time_ms": pred_time,
                            "pred_score": pred_score,
                            "ref_index": ref_index,
                            "ref_time_ms": ref_time,
                            "abs_diff_ms": detail["abs_diff_ms"],
                            "note": ("coincidental_control"
                                     if input_id == "T" else "drum_match"),
                        })
                    matches_detail[(mid, sid, input_id, fam)] = detail_by_ref
    baseline_d, baseline_dt = set(), set()
    for segment in segments:
        sid = segment["segment_id"]
        for fam in DRUM_FAMILIES:
            ref_count = sum(1 for item in segment["drum_refs"]
                            if item["family"] == fam)
            for ref_index in range(ref_count):
                key = (sid, fam, ref_index)
                if ref_index in matches_detail[("mixed06", sid, "D", fam)]:
                    baseline_d.add(key)
                if ref_index in matches_detail[("mixed06", sid, "DT", fam)]:
                    baseline_dt.add(key)
    if len(baseline_d) != 337 or len(baseline_dt) != 231:
        raise ValueError(
            f"Baseline mixed06 D/DT TP differs from 41: {len(baseline_d)}/{len(baseline_dt)}")
    if not baseline_dt <= baseline_d:
        raise ValueError("Baseline DT hits are not subset of baseline D hits")
    reference_rows, mix_index_rows = [], []
    for segment in segments:
        sid = segment["segment_id"]
        melody_times = segment["melody_refs"]
        refs_by_family = {
            name: [item for item in segment["drum_refs"]
                   if item["family"] == name]
            for name in DRUM_FAMILIES
        }
        for mid in MODEL_IDS:
            group = TRAINING_GROUP[mid]
            for fam in DRUM_FAMILIES:
                for ref_index, ref_item in enumerate(refs_by_family[fam]):
                    key = (sid, fam, ref_index)
                    d_match = matches_detail[(mid, sid, "D", fam)].get(ref_index)
                    dt_match = matches_detail[(mid, sid, "DT", fam)].get(ref_index)
                    t_match = matches_detail[(mid, sid, "T", fam)].get(ref_index)
                    d_hit = int(d_match is not None)
                    dt_hit = int(dt_match is not None)
                    t_hit = int(t_match is not None)
                    if d_hit and dt_hit:
                        status = "both"
                    elif d_hit and not dt_hit:
                        status = "lost"
                    elif not d_hit and dt_hit:
                        status = "added"
                    else:
                        status = "neither"
                    base_d_hit = int(key in baseline_d)
                    base_dt_hit = int(key in baseline_dt)
                    in_common = base_d_hit
                    common_dt_hit = int(bool(in_common and dt_hit))
                    common_rescued = int(
                        bool(in_common and dt_hit and not base_dt_hit))
                    common_lost = int(
                        bool(in_common and base_dt_hit and not dt_hit))
                    all_rescued = int(bool(dt_hit and not base_dt_hit))
                    all_lost = int(bool(base_dt_hit and not dt_hit))
                    def _detail_fields(prefix, match):
                        if match is None:
                            return {
                                prefix + "_pred_index": "",
                                prefix + "_pred_time_ms": "",
                                prefix + "_abs_diff_ms": "",
                                prefix + "_score": "",
                            }
                        return {
                            prefix + "_pred_index": match["pred_index"],
                            prefix + "_pred_time_ms": match["pred_time_ms"],
                            prefix + "_abs_diff_ms": match["abs_diff_ms"],
                            prefix + "_score": round(float(match["pred_score"]), 6),
                        }
                    row = {
                        "model_id": mid, "training_group": group,
                        "segment_id": sid, "family": fam,
                        "ref_index": ref_index,
                        "ref_time_ms": ref_item["ref_time_ms"],
                        "nearest_melody_ms": ref_item["nearest_melody_ms"],
                        "near_melody_le25": ref_item["near_melody_le25"],
                        "status": status, "d_hit": d_hit, "dt_hit": dt_hit,
                        "t_hit": t_hit,
                        "dt_t_hit_overlap": int(bool(dt_hit and t_hit)),
                        "baseline_mixed06_d_hit": base_d_hit,
                        "baseline_mixed06_dt_hit": base_dt_hit,
                        "in_common_denominator": in_common,
                        "common_dt_hit": common_dt_hit,
                        "common_rescued": common_rescued,
                        "common_lost": common_lost,
                        "all_rescued": all_rescued,
                        "all_lost": all_lost,
                    }
                    row.update(_detail_fields("d", d_match))
                    row.update(_detail_fields("dt", dt_match))
                    if t_match is not None:
                        row["t_pred_index"] = t_match["pred_index"]
                        row["t_pred_time_ms"] = t_match["pred_time_ms"]
                        row["t_abs_diff_ms"] = t_match["abs_diff_ms"]
                    else:
                        row["t_pred_index"] = ""
                        row["t_pred_time_ms"] = ""
                        row["t_abs_diff_ms"] = ""
                    row = {field: row[field] for field in REFERENCE_EVENT_FIELDS}
                    reference_rows.append(row)
                    mix_index_rows.append({
                        "model_id": mid, "training_group": group,
                        "segment_id": sid, "family": fam,
                        "ref_index": ref_index,
                        "ref_time_ms": ref_item["ref_time_ms"],
                        "baseline06_d_hit": base_d_hit,
                        "baseline06_dt_hit": base_dt_hit,
                        "current_d_hit": d_hit,
                        "current_dt_hit": dt_hit,
                        "in_common_denominator": in_common,
                        "common_dt_hit": common_dt_hit,
                        "common_rescued": common_rescued,
                        "common_lost": common_lost,
                        "all_rescued_vs_baseline06": all_rescued,
                        "all_lost_vs_baseline06": all_lost,
                        "current_dt_pred_index": row["dt_pred_index"],
                        "current_dt_pred_time_ms": row["dt_pred_time_ms"],
                        "current_dt_abs_diff_ms": row["dt_abs_diff_ms"],
                        "current_dt_score": row["dt_score"],
                    })
    return {
        "features_by_seg": features_by_seg,
        "prediction_rows": prediction_rows,
        "matched_rows": matched_rows,
        "reference_rows": reference_rows,
        "mix_index_rows": mix_index_rows,
        "gate_rows": gate_rows,
        "predictions": predictions,
        "matches_detail": matches_detail,
    }


def build_snapshot_rows(reference_rows, prediction_rows):
    t_pred = Counter()
    for row in prediction_rows:
        if row["input"] == "T":
            t_pred[(row["model_id"], row["segment_id"], row["family"])] += 1
    refs = defaultdict(list)
    for row in reference_rows:
        refs[(row["model_id"], row["segment_id"], row["family"])].append(row)
    rows = []
    for mid in MODEL_IDS:
        spec = MODEL_BY_ID[mid]
        for segment_label in SEGMENT_LABELS:
            segment_ids = (SEGMENT_IDS if segment_label == TOTAL
                           else (segment_label,))
            for family_label in FAMILY_SCOPES:
                families = (DRUM_FAMILIES if family_label == "drums4"
                            else (family_label,))
                selected = []
                for sid in segment_ids:
                    for fam in families:
                        selected.extend(refs[(mid, sid, fam)])
                reference = len(selected)
                d_predicted = sum(
                    1 for row in prediction_rows
                    if row["model_id"] == mid
                    and row["segment_id"] in segment_ids
                    and row["family"] in families and row["input"] == "D")
                dt_predicted = sum(
                    1 for row in prediction_rows
                    if row["model_id"] == mid
                    and row["segment_id"] in segment_ids
                    and row["family"] in families and row["input"] == "DT")
                t_false = sum(t_pred[(mid, sid, fam)]
                              for sid in segment_ids for fam in families)
                d_tp = sum(row["d_hit"] for row in selected)
                dt_tp = sum(row["dt_hit"] for row in selected)
                d_fp, d_fn = d_predicted - d_tp, reference - d_tp
                dt_fp, dt_fn = dt_predicted - dt_tp, reference - dt_tp
                both = sum(1 for row in selected
                           if row["d_hit"] and row["dt_hit"])
                lost = sum(1 for row in selected
                           if row["d_hit"] and not row["dt_hit"])
                added = sum(1 for row in selected
                            if not row["d_hit"] and row["dt_hit"])
                neither = sum(1 for row in selected
                              if not row["d_hit"] and not row["dt_hit"])
                base_d = sum(row["baseline_mixed06_d_hit"] for row in selected)
                base_dt = sum(row["baseline_mixed06_dt_hit"] for row in selected)
                base_both = sum(
                    1 for row in selected
                    if row["baseline_mixed06_d_hit"]
                    and row["baseline_mixed06_dt_hit"])
                common_hit = sum(row["common_dt_hit"] for row in selected)
                common_rescued = sum(row["common_rescued"] for row in selected)
                common_lost = sum(row["common_lost"] for row in selected)
                all_rescued = sum(row["all_rescued"] for row in selected)
                all_lost = sum(row["all_lost"] for row in selected)
                t_coinc = sum(row["t_hit"] for row in selected)
                overlap = sum(row["dt_t_hit_overlap"] for row in selected)
                row = {
                    "model_id": mid,
                    "training_group": TRAINING_GROUP[mid],
                    "penalty_coefficient": spec["penalty_coefficient"],
                    "delta_mode": spec["delta_mode"],
                    "segment_id": segment_label,
                    "family": family_label,
                    "tolerance_ms": TOLERANCE_MS,
                    "reference": reference,
                    "d_predicted": d_predicted, "d_tp": d_tp,
                    "d_fp": d_fp, "d_fn": d_fn,
                    "d_precision": _ratio(d_tp, d_predicted),
                    "d_recall": _ratio(d_tp, reference),
                    "d_f1": _ratio(2 * d_tp, reference + d_predicted),
                    "dt_predicted": dt_predicted, "dt_tp": dt_tp,
                    "dt_fp": dt_fp, "dt_fn": dt_fn,
                    "dt_precision": _ratio(dt_tp, dt_predicted),
                    "dt_recall": _ratio(dt_tp, reference),
                    "dt_f1": _ratio(2 * dt_tp, reference + dt_predicted),
                    "both_hit": both, "lost": lost, "added": added,
                    "neither": neither,
                    "retention_denominator": d_tp,
                    "retention_rate": _ratio(both, d_tp),
                    "retention_empty": int(d_tp == 0),
                    "t_drum_false_positive": t_false,
                    "t_coincidental_hits": t_coinc,
                    "dt_t_hit_overlap": overlap,
                    "baseline06_d_tp": base_d,
                    "baseline06_dt_tp": base_dt,
                    "common_denominator": base_d,
                    "common_dt_hit": common_hit,
                    "common_baseline_dt_hit": base_both,
                    "common_rescued": common_rescued,
                    "common_lost": common_lost,
                    "common_retention_rate": _ratio(common_hit, base_d),
                    "common_retention_empty": int(base_d == 0),
                    "all_rescued_vs_baseline06": all_rescued,
                    "all_lost_vs_baseline06": all_lost,
                }
                if both + lost != d_tp or both + added != dt_tp:
                    raise AssertionError("Four-cell closure failed")
                if common_hit != base_both + common_rescued - common_lost:
                    raise AssertionError("Common denominator closure failed")
                if dt_tp != base_dt + all_rescued - all_lost:
                    raise AssertionError("All mix transition closure failed")
                rows.append(row)
    validate_snapshot(rows)
    return rows


def build_score_difference_rows(segments, features_by_seg, models):
    rows = []
    for mid in MODEL_IDS:
        model = models[mid]
        group = TRAINING_GROUP[mid]
        totals = {}
        for segment in segments:
            sid = segment["segment_id"]
            fd, fdt, _ = features_by_seg[sid]
            sd = dlc.score_features(fd, model)
            sdt = dlc.score_features(fdt, model)
            common = min(len(sd), len(sdt), len(fd), len(fdt))
            tail = abs(len(fd) - len(fdt))
            if common <= 0:
                raise ValueError("No common feature frames")
            fam_stats = {}
            for fam in DRUM_FAMILIES:
                j = NAMES.index(fam)
                diff = sdt[:common, j] - sd[:common, j]
                sq = float(np.sum(diff * diff))
                refs = [item for item in segment["drum_refs"]
                        if item["family"] == fam]
                ref_sq = 0.0
                for item in refs:
                    idx = nearest_frame_index(item["ref_time_ms"], common)
                    value = float(sdt[idx, j] - sd[idx, j])
                    ref_sq += value * value
                stats = {
                    "family_count": 1, "frames": common,
                    "observations": common, "sq": sq,
                    "ref_count": len(refs), "ref_sq": ref_sq,
                    "sum_d": float(np.sum(sd[:common, j])),
                    "sumsq_d": float(np.sum(sd[:common, j] ** 2)),
                    "sum_dt": float(np.sum(sdt[:common, j])),
                    "sumsq_dt": float(np.sum(sdt[:common, j] ** 2)),
                }
                fam_stats[fam] = stats
            drums = {
                "family_count": len(DRUM_FAMILIES),
                "frames": common,
                "observations": common * len(DRUM_FAMILIES),
                "sq": sum(fam_stats[f]["sq"] for f in DRUM_FAMILIES),
                "ref_count": sum(fam_stats[f]["ref_count"]
                                 for f in DRUM_FAMILIES),
                "ref_sq": sum(fam_stats[f]["ref_sq"]
                              for f in DRUM_FAMILIES),
                "sum_d": sum(fam_stats[f]["sum_d"] for f in DRUM_FAMILIES),
                "sumsq_d": sum(fam_stats[f]["sumsq_d"] for f in DRUM_FAMILIES),
                "sum_dt": sum(fam_stats[f]["sum_dt"] for f in DRUM_FAMILIES),
                "sumsq_dt": sum(fam_stats[f]["sumsq_dt"]
                                for f in DRUM_FAMILIES),
            }
            fam_stats["drums4"] = drums
            for fam in FAMILY_SCOPES:
                stats = fam_stats[fam]
                rows.append(_score_row(
                    mid, group, sid, fam, tail, stats))
                key = (fam,)
                if key not in totals:
                    totals[key] = {
                        "family_count": len(DRUM_FAMILIES) if fam == "drums4" else 1,
                        **{k: 0 for k in (
                            "frames", "observations", "sq", "ref_count",
                            "ref_sq", "sum_d", "sumsq_d", "sum_dt",
                            "sumsq_dt")}}
                for k in totals[key]:
                    if k != "family_count":
                        totals[key][k] += stats[k]
        for fam in FAMILY_SCOPES:
            rows.append(_score_row(
                mid, group, TOTAL, fam, 0, totals[(fam,)], tail_total=True))
    validate_score_difference(rows)
    return rows


def _score_row(mid, group, segment_id, family, tail, stats, tail_total=False):
    n = stats["observations"]
    if n <= 0:
        raise ValueError("Zero score observations")
    mse = stats["sq"] / n
    mean_d = stats["sum_d"] / n
    mean_dt = stats["sum_dt"] / n
    var_d = max(stats["sumsq_d"] / n - mean_d * mean_d, 0.0)
    var_dt = max(stats["sumsq_dt"] / n - mean_dt * mean_dt, 0.0)
    std_d, std_dt = math.sqrt(var_d), math.sqrt(var_dt)
    ref_count = stats["ref_count"]
    ref_mse = "" if ref_count == 0 else stats["ref_sq"] / ref_count
    return {
        "model_id": mid, "training_group": group,
        "segment_id": segment_id, "family": family,
        "family_count": int(stats["family_count"]),
        "frames_d": int(stats["frames"]),
        "frames_dt": int(stats["frames"]),
        "common_frames": int(stats["frames"]),
        "feature_tail_diff": int(tail),
        "observations": int(n),
        "squared_error_sum": float(stats["sq"]),
        "mse_all_frames": mse,
        "ref_count": int(ref_count),
        "ref_squared_error_sum": float(stats["ref_sq"]),
        "mse_ref_nearest": ref_mse,
        "ref_empty": int(ref_count == 0),
        "score_mean_d": mean_d,
        "score_mean_dt": mean_dt,
        "score_std_d": std_d,
        "score_std_dt": std_dt,
        "score_std_ratio_dt_over_d": (
            "" if std_d == 0 else std_dt / std_d),
    }


# ---------------------------------------------------------------------------
# FirstTime 7KA and baseline restoration checks.


def evaluate_first_time(charts, sounds, models, baseline06_rows):
    chart = charts["7KA"]
    pcm = listening.render(chart, sounds, 57 * BAR)[BAR:]
    ref = {
        name: sorted({(t - BAR) * 1000 / RATE for t, f, _ in chart
                      if sample_family(f) == name})
        for name in NAMES
    }
    scored = list(groove_eval.score(
        "FirstTime7KA", pcm, RATE, ref, models))
    baseline = {}
    for row in baseline06_rows:
        if row["track"] == "FirstTime7KA" and row["method"] == "mixed":
            baseline[(row["family"], int(row["tolerance_ms"]))] = row
    rows = []
    for row in scored:
        mid = row["method"]
        item = {
            "model_id": mid,
            "training_group": TRAINING_GROUP[mid],
            "track": row["track"],
            "family": row["family"],
            "tolerance_ms": int(row["tolerance_ms"]),
            "seconds": round(float(row["seconds"]), 6),
            "reference": int(row["reference"]),
            "predicted": int(row["predicted"]),
            "hits": int(row["hits"]),
            "false_positive": int(row["false_positive"]),
            "f1": ("" if str(row["f1"]).strip() == ""
                   else round(float(row["f1"]), 6)),
            "baseline06_method": "",
            "baseline06_match": "",
        }
        if mid == "mixed06":
            key = (row["family"], int(row["tolerance_ms"]))
            if key not in baseline:
                raise ValueError(f"Missing 06 FirstTime baseline row: {key}")
            base = baseline[key]
            match = int(
                abs(float(item["seconds"]) - float(base["seconds"])) < 1e-9
                and int(item["reference"]) == int(base["reference"])
                and int(item["predicted"]) == int(base["predicted"])
                and int(item["hits"]) == int(base["hits"])
                and int(item["false_positive"]) == int(base["false_positive"])
                and ((item["f1"] == "" and str(base["f1"]).strip() == "")
                     or (item["f1"] != ""
                         and abs(float(item["f1"]) - float(base["f1"])) < 1e-9)))
            item["baseline06_method"] = "mixed"
            item["baseline06_match"] = match
            if not match:
                raise ValueError(f"FirstTime 7KA differs from 06: {key}")
        rows.append(item)
    validate_first_time(rows)
    return rows


def _norm_blank(value):
    text = str(value).strip()
    return "" if text == "" else text


def _norm_num(value, digits=6):
    text = _norm_blank(value)
    return "" if text == "" else round(float(text), digits)


def build_baseline41_restore(segments, evidence41, analysis):
    our_preds = defaultdict(list)
    for row in analysis["prediction_rows"]:
        if row["model_id"] == "mixed06":
            our_preds[(row["segment_id"], row["input"],
                       row["family"])].append(
                (int(row["pred_index"]), int(row["time_ms"]),
                 float(row["score"])))
    for key in our_preds:
        our_preds[key].sort()
    base_preds = defaultdict(list)
    for row in evidence41["predictions.csv"]:
        if row["model_id"] == "mixed06":
            base_preds[(row["segment_id"], row["input"],
                        row["family"])].append(
                (int(row["pred_index"]), int(row["time_ms"]),
                 float(row["score"])))
    for key in base_preds:
        base_preds[key].sort()
    our_matched = defaultdict(set)
    for row in analysis["matched_rows"]:
        if row["model_id"] == "mixed06":
            key = (row["segment_id"], row["input"], row["family"])
            our_matched[key].add((
                int(row["pred_index"]), int(row["pred_time_ms"]),
                int(row["ref_index"]), _norm_num(row["ref_time_ms"]),
                _norm_num(row["abs_diff_ms"])))
    base_matched = defaultdict(set)
    for row in evidence41["matched_events.csv"]:
        if row["model_id"] == "mixed06":
            key = (row["segment_id"], row["input"], row["family"])
            base_matched[key].add((
                int(row["pred_index"]), int(row["pred_time_ms"]),
                int(row["ref_index"]), _norm_num(row["ref_time_ms"]),
                _norm_num(row["abs_diff_ms"])))
    our_refs = {}
    for row in analysis["reference_rows"]:
        if row["model_id"] == "mixed06":
            our_refs[(row["segment_id"], row["family"],
                      int(row["ref_index"]))] = row
    base_refs = {}
    for row in evidence41["reference_events.csv"]:
        if row["model_id"] == "mixed06":
            base_refs[(row["segment_id"], row["family"],
                       int(row["ref_index"]))] = row
    ref_fields = (
        "status", "d_hit", "d_pred_index", "d_pred_time_ms",
        "d_abs_diff_ms", "dt_hit", "dt_pred_index", "dt_pred_time_ms",
        "dt_abs_diff_ms", "t_hit", "t_pred_index", "t_pred_time_ms",
        "t_abs_diff_ms", "dt_t_hit_overlap",
    )
    if set(our_refs) != set(base_refs):
        raise ValueError("Reference event keys differ from Study 41")
    rows = []
    for segment in segments:
        sid = segment["segment_id"]
        ref_keys = sorted(k for k in our_refs if k[0] == sid)
        ref_exact, ref_checked = 0, 0
        for key in ref_keys:
            a, b = our_refs[key], base_refs[key]
            for field in ref_fields:
                ref_checked += 1
                va, vb = a[field], b[field]
                if field == "status":
                    ok = str(va) == str(vb)
                elif field in ("d_pred_index", "d_pred_time_ms",
                               "dt_pred_index", "dt_pred_time_ms",
                               "t_pred_index", "t_pred_time_ms"):
                    ok = _norm_blank(va) == _norm_blank(vb)
                elif field in ("d_abs_diff_ms", "dt_abs_diff_ms",
                               "t_abs_diff_ms"):
                    ok = _norm_num(va) == _norm_num(vb)
                else:
                    ok = int(va) == int(vb)
                if not ok:
                    raise ValueError(
                        f"Reference event differs from 41: {key} {field} {va} {vb}")
                ref_exact += int(ok)
        for input_id in ("D", "DT", "T"):
            all_actual = []
            all_41 = []
            max_diff = 0.0
            pred_exact = 1
            for fam in DRUM_FAMILIES:
                key = (sid, input_id, fam)
                a = our_preds.get(key, [])
                b = base_preds.get(key, [])
                if len(a) != len(b):
                    pred_exact = 0
                for item in a:
                    all_actual.append((fam, *item))
                for item in b:
                    all_41.append((fam, *item))
                if len(a) == len(b):
                    for ia, ib in zip(a, b):
                        if (ia[0], ia[1]) != (ib[0], ib[1]):
                            pred_exact = 0
                        else:
                            max_diff = max(
                                max_diff, abs(ia[2] - ib[2]))
            ma_set, mb_set = set(), set()
            for fam in DRUM_FAMILIES:
                ma_set |= our_matched[(sid, input_id, fam)]
                mb_set |= base_matched[(sid, input_id, fam)]
            matched_exact = int(ma_set == mb_set)
            if not matched_exact:
                raise ValueError(
                    f"Matched events differ from 41: {sid} {input_id}")
            if not pred_exact:
                raise ValueError(
                    f"Predictions differ from 41: {sid} {input_id}")
            if not (ref_checked > 0 and ref_exact == ref_checked):
                raise ValueError(f"Reference fields differ from 41: {sid}")
            rows.append({
                "model_id": "mixed06",
                "segment_id": sid,
                "input": input_id,
                "predictions_actual": len(all_actual),
                "predictions_41": len(all_41),
                "predictions_exact": pred_exact,
                "score_max_abs_diff": max_diff,
                "matched_actual": len(ma_set),
                "matched_41": len(mb_set),
                "matched_exact": matched_exact,
                "reference_events": len(ref_keys),
                "reference_fields_compared": ref_checked,
                "reference_fields_exact": ref_exact,
                "reference_exact": int(ref_exact == ref_checked),
                "note": ("T coincidental matches included" if input_id == "T"
                         else "drum matches"),
            })
    return rows


def build_baseline41_snapshot(snapshot_rows, evidence41):
    ours = {}
    for row in snapshot_rows:
        if row["model_id"] == "mixed06":
            ours[(row["segment_id"], row["family"])] = row
    base = {}
    for row in evidence41["snapshot"]:
        if row["model_id"] == "mixed06" and row["stratum"] == "all":
            base[(row["segment_id"], row["family"])] = row
    fields = (
        "reference", "d_predicted", "d_tp", "d_fp", "d_fn",
        "d_precision", "d_recall", "d_f1", "dt_predicted", "dt_tp",
        "dt_fp", "dt_fn", "dt_precision", "dt_recall", "dt_f1",
        "both_hit", "lost", "added", "neither", "retention_denominator",
        "retention_rate", "retention_empty", "t_drum_false_positive",
        "t_coincidental_hits", "dt_t_hit_overlap",
    )
    rows = []
    for key in sorted(ours):
        if key not in base:
            raise ValueError(f"Missing 41 snapshot row: {key}")
        a, b = ours[key], base[key]
        matched = 0
        for field in fields:
            va, vb = a[field], b[field]
            if field.endswith(("precision", "recall", "f1", "rate")):
                ok = _norm_num(va, 9) == _norm_num(vb, 9)
            else:
                ok = int(va) == int(vb)
            if not ok:
                raise ValueError(
                    f"Snapshot metric differs from 41: {key} {field} {va} {vb}")
            matched += int(ok)
        rows.append({
            "segment_id": key[0], "family": key[1],
            **{field: a[field] for field in fields},
            "fields_compared": len(fields),
            "fields_match": matched,
            "match": int(matched == len(fields)),
        })
    if len(rows) != 35:
        raise ValueError(f"Unexpected baseline41 snapshot rows: {len(rows)}")
    return rows


# ---------------------------------------------------------------------------
# Failure examples and validation.


def build_failure_rows(snapshot_rows, reference_rows):
    snap = {(r["model_id"], r["segment_id"], r["family"]): r
            for r in snapshot_rows}
    refs = defaultdict(list)
    for row in reference_rows:
        refs[(row["model_id"], row["segment_id"], row["family"])].append(row)
    seg_order = {sid: i for i, sid in enumerate(SEGMENT_IDS)}
    fam_order = {fam: i for i, fam in enumerate(DRUM_FAMILIES)}
    out = []

    def add_rule(rule, mid, segment_id, family, predicate, note):
        events = refs[(mid, segment_id, family)]
        event = next((e for e in events if predicate(e)), None)
        if event is None:
            return
        detail_row = snap[(mid, segment_id, family)]
        out.append({
            "rule": rule, "model_id": mid,
            "training_group": TRAINING_GROUP[mid],
            "segment_id": segment_id, "family": family,
            "ref_index": event["ref_index"],
            "ref_time_ms": event["ref_time_ms"],
            "nearest_melody_ms": event["nearest_melody_ms"],
            "near_melody_le25": event["near_melody_le25"],
            "baseline_d_hit": event["baseline_mixed06_d_hit"],
            "baseline_dt_hit": event["baseline_mixed06_dt_hit"],
            "current_d_hit": event["d_hit"],
            "current_dt_hit": event["dt_hit"],
            "current_d_pred_index": event["d_pred_index"],
            "current_d_pred_time_ms": event["d_pred_time_ms"],
            "current_d_abs_diff_ms": event["d_abs_diff_ms"],
            "current_dt_pred_index": event["dt_pred_index"],
            "current_dt_pred_time_ms": event["dt_pred_time_ms"],
            "current_dt_abs_diff_ms": event["dt_abs_diff_ms"],
            "segment_family_reference": detail_row["reference"],
            "segment_family_baseline_d_tp": detail_row["baseline06_d_tp"],
            "segment_family_baseline_dt_tp": detail_row["baseline06_dt_tp"],
            "segment_family_current_d_tp": detail_row["d_tp"],
            "segment_family_current_dt_tp": detail_row["dt_tp"],
            "segment_family_common_lost": detail_row["common_lost"],
            "segment_family_common_rescued": detail_row["common_rescued"],
            "note": note,
        })

    def pick_cell(mid, field, predicate=None):
        candidates = []
        for sid in SEGMENT_IDS:
            for fam in DRUM_FAMILIES:
                events = refs[(mid, sid, fam)]
                if predicate is None:
                    count = int(snap[(mid, sid, fam)][field])
                else:
                    count = sum(1 for e in events if predicate(e))
                candidates.append((count, sid, fam))
        best = min(candidates, key=lambda item: (
            -item[0], seg_order[item[1]], fam_order[item[2]]))
        return best

    for mid in ("aligned", "mismatch"):
        count, sid, fam = pick_cell(
            mid, None,
            lambda e: bool(e["in_common_denominator"]
                           and e["baseline_mixed06_dt_hit"]
                           and not e["dt_hit"]))
        if count > 0:
            add_rule("common_lost_worst_segment_family", mid, sid, fam,
                     lambda e: bool(e["in_common_denominator"]
                                    and e["baseline_mixed06_dt_hit"]
                                    and not e["dt_hit"]),
                     f"lost {count} baseline-D-hit/mix-hit references in cell")
        count, sid, fam = pick_cell(
            mid, None,
            lambda e: bool(e["in_common_denominator"]
                           and not e["baseline_mixed06_dt_hit"]
                           and e["dt_hit"]))
        if count > 0:
            add_rule("common_rescued_worst_segment_family", mid, sid, fam,
                     lambda e: bool(e["in_common_denominator"]
                                    and not e["baseline_mixed06_dt_hit"]
                                    and e["dt_hit"]),
                     f"rescued {count} baseline-D-hit references in cell")
        count, sid, fam = pick_cell(
            mid, None,
            lambda e: bool(e["baseline_mixed06_d_hit"] and not e["d_hit"]))
        if count > 0:
            add_rule("baseline_d_hit_lost_in_current_d", mid, sid, fam,
                     lambda e: bool(e["baseline_mixed06_d_hit"]
                                    and not e["d_hit"]),
                     f"D denominator loss {count} references vs mixed06 D")
        count, sid, fam = pick_cell(mid, "lost")
        if count > 0:
            add_rule("own_lost_worst_segment_family", mid, sid, fam,
                     lambda e: bool(e["d_hit"] and not e["dt_hit"]),
                     f"own D->D+T lost {count} references in cell")
    # Mismatch versus aligned: references hit by aligned DT but lost by mismatch.
    aligned_refs = {}
    for row in reference_rows:
        if row["model_id"] == "aligned":
            aligned_refs[(row["segment_id"], row["family"],
                          row["ref_index"])] = row
    mismatch_by = defaultdict(list)
    for row in reference_rows:
        if row["model_id"] == "mismatch":
            mismatch_by[(row["segment_id"], row["family"])].append(row)
    candidates = []
    for sid in SEGMENT_IDS:
        for fam in DRUM_FAMILIES:
            count = 0
            for row in mismatch_by[(sid, fam)]:
                a = aligned_refs[(sid, fam, row["ref_index"])]
                if a["dt_hit"] and not row["dt_hit"]:
                    count += 1
            candidates.append((count, sid, fam))
    count, sid, fam = min(candidates, key=lambda item: (
        -item[0], seg_order[item[1]], fam_order[item[2]]))
    if count > 0:
        event = next(row for row in mismatch_by[(sid, fam)]
                     if aligned_refs[(sid, fam, row["ref_index"])]["dt_hit"]
                     and not row["dt_hit"])
        add_rule("mismatch_lost_vs_aligned_worst_segment_family",
                 "mismatch", sid, fam,
                 lambda e: bool(
                     aligned_refs[(e["segment_id"], e["family"],
                                   e["ref_index"])]["dt_hit"]
                     and not e["dt_hit"]),
                 f"mismatch lost {count} aligned-DT hits in cell")
    validate_failures(out, snapshot_rows, reference_rows)
    return out


def _as_int(value):
    if value in ("", None):
        return 0
    return int(float(value))


def _as_float_or_blank(value):
    if value in ("", None):
        return ""
    return float(value)


def validate_snapshot(rows):
    if not rows:
        raise ValueError("Empty snapshot")
    if tuple(rows[0]) != tuple(SNAPSHOT_FIELDS):
        raise ValueError("Snapshot field order differs")
    expected = {
        (mid, sid, fam)
        for mid in MODEL_IDS for sid in SEGMENT_LABELS
        for fam in FAMILY_SCOPES
    }
    by_key = {}
    for row in rows:
        key = (row["model_id"], row["segment_id"], row["family"])
        if key in by_key or key not in expected:
            raise ValueError(f"Bad/duplicate snapshot key: {key}")
        by_key[key] = row
        if int(row["tolerance_ms"]) != TOLERANCE_MS:
            raise ValueError("Unexpected tolerance")
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError("Training group differs")
        ref = int(row["reference"])
        d_pred, d_tp, d_fp, d_fn = (int(row[k]) for k in (
            "d_predicted", "d_tp", "d_fp", "d_fn"))
        dt_pred, dt_tp, dt_fp, dt_fn = (int(row[k]) for k in (
            "dt_predicted", "dt_tp", "dt_fp", "dt_fn"))
        both, lost, added, neither = (int(row[k]) for k in (
            "both_hit", "lost", "added", "neither"))
        t_fp, t_co, overlap = (int(row[k]) for k in (
            "t_drum_false_positive", "t_coincidental_hits",
            "dt_t_hit_overlap"))
        if any(v < 0 for v in (ref, d_pred, d_tp, d_fp, d_fn, dt_pred,
                               dt_tp, dt_fp, dt_fn, both, lost, added,
                               neither, t_fp, t_co, overlap)):
            raise ValueError(f"Negative count: {key}")
        if d_tp + d_fp != d_pred or d_tp + d_fn != ref:
            raise ValueError(f"D closure: {key}")
        if dt_tp + dt_fp != dt_pred or dt_tp + dt_fn != ref:
            raise ValueError(f"DT closure: {key}")
        if both + lost != d_tp or both + added != dt_tp:
            raise ValueError(f"Cell closure: {key}")
        if added + neither != d_fn or lost + neither != dt_fn:
            raise ValueError(f"FN closure: {key}")
        if both + lost + added + neither != ref:
            raise ValueError(f"Four-cell sum: {key}")
        if int(row["retention_denominator"]) != d_tp:
            raise ValueError(f"Retention denominator: {key}")
        if int(row["retention_empty"]) != int(d_tp == 0):
            raise ValueError(f"Retention empty: {key}")
        if d_tp == 0:
            if row["retention_rate"] != "":
                raise ValueError(f"Retention should be blank: {key}")
        else:
            expected_rate = round(both / d_tp, 9)
            if row["retention_rate"] == "" or abs(
                    float(row["retention_rate"]) - expected_rate) > 1e-12:
                raise ValueError(f"Retention value: {key}")
        base_d = int(row["baseline06_d_tp"])
        base_dt = int(row["baseline06_dt_tp"])
        common = int(row["common_denominator"])
        common_hit = int(row["common_dt_hit"])
        base_both = int(row["common_baseline_dt_hit"])
        rescued = int(row["common_rescued"])
        clost = int(row["common_lost"])
        all_rescued = int(row["all_rescued_vs_baseline06"])
        all_lost = int(row["all_lost_vs_baseline06"])
        if common != base_d or base_both + rescued - clost != common_hit:
            raise ValueError(f"Common denominator closure: {key}")
        if dt_tp != base_dt + all_rescued - all_lost:
            raise ValueError(f"All mix change closure: {key}")
        if int(row["common_retention_empty"]) != int(common == 0):
            raise ValueError(f"Common retention empty: {key}")
        if common == 0:
            if row["common_retention_rate"] != "":
                raise ValueError(f"Common retention should be blank: {key}")
        else:
            expected_common = round(common_hit / common, 9)
            if row["common_retention_rate"] == "" or abs(
                    float(row["common_retention_rate"]) - expected_common) > 1e-12:
                raise ValueError(f"Common retention value: {key}")
        if t_co > t_fp:
            raise ValueError(f"T coincidental closure: {key}")
        if overlap > min(dt_tp, t_co):
            raise ValueError(f"Overlap closure: {key}")
        for prefix, tp, pred in (("d", d_tp, d_pred), ("dt", dt_tp, dt_pred)):
            for metric, num, den in (
                    ("precision", tp, pred), ("recall", tp, ref),
                    ("f1", 2 * tp, ref + pred)):
                field = f"{prefix}_{metric}"
                exp = _ratio(num, den)
                if exp == "":
                    if row[field] != "":
                        raise ValueError(f"{field} should be blank: {key}")
                elif row[field] == "" or abs(float(row[field]) - exp) > 1e-12:
                    raise ValueError(f"{field} differs: {key}")
    if set(by_key) != expected or len(rows) != 105:
        raise ValueError(f"Incomplete snapshot grid: {len(rows)}")
    additive = (
        "reference", "d_predicted", "d_tp", "d_fp", "d_fn",
        "dt_predicted", "dt_tp", "dt_fp", "dt_fn", "both_hit", "lost",
        "added", "neither", "t_drum_false_positive", "t_coincidental_hits",
        "dt_t_hit_overlap", "baseline06_d_tp", "baseline06_dt_tp",
        "common_denominator", "common_dt_hit", "common_baseline_dt_hit",
        "common_rescued", "common_lost", "all_rescued_vs_baseline06",
        "all_lost_vs_baseline06",
    )
    for mid in MODEL_IDS:
        for fam in FAMILY_SCOPES:
            total = by_key[(mid, TOTAL, fam)]
            parts = [by_key[(mid, sid, fam)] for sid in SEGMENT_IDS]
            for field in additive:
                if int(total[field]) != sum(int(r[field]) for r in parts):
                    raise ValueError(f"Segment total differs: {mid} {fam} {field}")
        for sid in SEGMENT_LABELS:
            micro = by_key[(mid, sid, "drums4")]
            parts = [by_key[(mid, sid, fam)] for fam in DRUM_FAMILIES]
            for field in additive:
                if int(micro[field]) != sum(int(r[field]) for r in parts):
                    raise ValueError(f"Family micro differs: {mid} {sid} {field}")
        base_mid = by_key[("mixed06", TOTAL, "drums4")]
        if int(base_mid["d_tp"]) != 337 or int(base_mid["dt_tp"]) != 231:
            raise ValueError("Baseline mixed06 totals differ from 41")
        for sid in SEGMENT_LABELS:
            for fam in FAMILY_SCOPES:
                row = by_key[(mid, sid, fam)]
                base = by_key[("mixed06", sid, fam)]
                if int(row["baseline06_d_tp"]) != int(base["d_tp"]):
                    raise ValueError("Baseline D TP differs from mixed06 row")
                if int(row["baseline06_dt_tp"]) != int(base["dt_tp"]):
                    raise ValueError("Baseline DT TP differs from mixed06 row")
                if int(row["common_baseline_dt_hit"]) != int(base["both_hit"]):
                    raise ValueError("Baseline common DT hits differ from both")
    for model_id in ("aligned", "mismatch"):
        row = by_key[(model_id, TOTAL, "drums4")]
        if int(row["common_rescued"]) != 0 or int(row["all_rescued_vs_baseline06"]) != 0:
            raise ValueError("Unexpected rescue in this data snapshot")
    return True


def validate_score_difference(rows):
    by_key = {(r["model_id"], r["segment_id"], r["family"]): r
              for r in rows}
    if len(rows) != 105 or len(by_key) != 105:
        raise ValueError("Bad score difference grid")
    for row in rows:
        if int(row["observations"]) != (
                int(row["family_count"]) * int(row["common_frames"])):
            raise ValueError("Score observation closure")
        if abs(float(row["mse_all_frames"])
               - float(row["squared_error_sum"]) / int(row["observations"])) > 1e-12:
            raise ValueError("Score MSE closure")
        if int(row["ref_empty"]) != int(int(row["ref_count"]) == 0):
            raise ValueError("Ref empty flag")
        if int(row["ref_count"]) == 0:
            if row["mse_ref_nearest"] != "":
                raise ValueError("Ref MSE should be blank")
        else:
            exp = float(row["ref_squared_error_sum"]) / int(row["ref_count"])
            if abs(float(row["mse_ref_nearest"]) - exp) > 1e-12:
                raise ValueError("Ref MSE differs")
    for mid in MODEL_IDS:
        for fam in FAMILY_SCOPES:
            total = by_key[(mid, TOTAL, fam)]
            parts = [by_key[(mid, sid, fam)] for sid in SEGMENT_IDS]
            for field in ("observations", "squared_error_sum", "ref_count",
                          "ref_squared_error_sum", "common_frames"):
                want = sum(float(r[field]) for r in parts) if field in (
                    "squared_error_sum", "ref_squared_error_sum") else sum(
                    int(r[field]) for r in parts)
                got = float(total[field]) if isinstance(want, float) else int(total[field])
                if abs(got - want) > 1e-9:
                    raise ValueError(f"Score total differs: {mid} {fam} {field}")
        for sid in SEGMENT_LABELS:
            micro = by_key[(mid, sid, "drums4")]
            parts = [by_key[(mid, sid, fam)] for fam in DRUM_FAMILIES]
            for field in ("observations", "squared_error_sum", "ref_count",
                          "ref_squared_error_sum"):
                want = sum(float(r[field]) for r in parts) if field in (
                    "squared_error_sum", "ref_squared_error_sum") else sum(
                    int(r[field]) for r in parts)
                got = float(micro[field]) if isinstance(want, float) else int(micro[field])
                if abs(got - want) > 1e-9:
                    raise ValueError(f"Score micro differs: {mid} {sid} {field}")
    baseline = by_key[("mixed06", TOTAL, "drums4")]
    for mid in ("aligned", "mismatch"):
        row = by_key[(mid, TOTAL, "drums4")]
        if float(row["mse_all_frames"]) >= float(baseline["mse_all_frames"]):
            raise ValueError("Expected score shrinkage in total all-frame MSE")
        if float(row["mse_ref_nearest"]) >= float(baseline["mse_ref_nearest"]):
            raise ValueError("Expected score shrinkage in total ref-neighbour MSE")
    return True


def validate_first_time(rows):
    if len(rows) != 42:
        raise ValueError("Bad FirstTime7KA grid")
    keys = {(r["model_id"], r["family"], int(r["tolerance_ms"]))
            for r in rows}
    if len(keys) != 42:
        raise ValueError("Duplicate FirstTime7KA key")
    for row in rows:
        if row["model_id"] == "mixed06":
            if int(row["baseline06_match"]) != 1:
                raise ValueError("FirstTime 06 regression failed")
        for field in ("reference", "predicted", "hits", "false_positive"):
            if int(row[field]) < 0:
                raise ValueError("Negative FirstTime count")
        if int(row["hits"]) + int(row["false_positive"]) != int(row["predicted"]):
            raise ValueError("FirstTime predicted closure")
        if int(row["hits"]) > int(row["reference"]):
            raise ValueError("FirstTime hits closure")
    base = {(r["family"], int(r["tolerance_ms"])): r
            for r in rows if r["model_id"] == "mixed06"}
    for row in rows:
        if row["family"] in TONAL_FAMILIES:
            ref = base[(row["family"], int(row["tolerance_ms"]))]
            for field in ("reference", "predicted", "hits",
                          "false_positive", "f1"):
                if str(row[field]) != str(ref[field]):
                    raise ValueError("Melody FirstTime row changed across models")
    return True


def validate_failures(rows, snapshot_rows, reference_rows):
    if not rows:
        raise ValueError("No failure examples")
    snap = {(r["model_id"], r["segment_id"], r["family"]): r
            for r in snapshot_rows}
    refs = {(r["model_id"], r["segment_id"], r["family"],
             int(r["ref_index"])): r for r in reference_rows}
    for row in rows:
        key = (row["model_id"], row["segment_id"], row["family"],
               int(row["ref_index"]))
        if key not in refs:
            raise ValueError(f"Failure reference missing: {key}")
        event = refs[key]
        if int(row["baseline_d_hit"]) != int(event["baseline_mixed06_d_hit"]):
            raise ValueError("Failure baseline D mismatch")
        if int(row["current_dt_hit"]) != int(event["dt_hit"]):
            raise ValueError("Failure current DT mismatch")
        detail = snap[(row["model_id"], row["segment_id"], row["family"])]
        for field_row, field_snap in (
                ("segment_family_reference", "reference"),
                ("segment_family_current_d_tp", "d_tp"),
                ("segment_family_current_dt_tp", "dt_tp"),
                ("segment_family_common_lost", "common_lost"),
                ("segment_family_common_rescued", "common_rescued")):
            if int(row[field_row]) != int(detail[field_snap]):
                raise ValueError("Failure cell count mismatch")
    return True


def validate_inputs(rows):
    if len(rows) != 6:
        raise ValueError("Bad input rows")
    for row in rows:
        if int(row["matches_41_input"]) != 1 or int(row["dt_overlay_exact"]) != 1:
            raise ValueError("Input source differs from 41 overlay")
        if int(row["d_feature_frames"]) != int(row["dt_feature_frames"]):
            if int(row["feature_tail_diff"]) > 1:
                raise ValueError("Unexpected feature tail difference")
        if int(row["reference_drums"]) < 0 or int(row["d_feature_frames"]) <= 0:
            raise ValueError("Bad input counts")
    return True


def validate_training(training_rows, paired_rows, train_total):
    if len(training_rows) != 3 or len(paired_rows) != 6:
        raise ValueError("Bad training rows")
    for row in training_rows:
        if row["synthetic_seeds"] != "11;12;13;14":
            raise ValueError("Synthetic seeds differ")
        if row["train_record_indices"] != "0;1;2;3;4;5":
            raise ValueError("Train record indices differ")
        if row["train_overlay_seeds"] != "101;102;103;104;105;106":
            raise ValueError("Overlay seeds differ")
        if int(row["thresholds_equal_original"]) != 1:
            raise ValueError("Thresholds not fixed")
        if int(row["center_equals_mixed06"]) != 1 or int(row["bias_equals_mixed06"]) != 1:
            raise ValueError("Center/bias differ from mixed06")
        if int(row["weights_melody_equal_mixed06"]) != 1:
            raise ValueError("Melody weights changed")
        if int(row["zero_penalty_equals_mixed06"]) != 1:
            raise ValueError("Zero penalty restoration failed")
        if int(row["augmented_least_squares_equivalent"]) != 1:
            raise ValueError("Augmented least squares check failed")
        if row["model_id"] == "mixed06":
            if int(row["matches_local_mixed06_arrays"]) != 1:
                raise ValueError("mixed06 not restored from local model")
            if float(row["penalty_coefficient"]) != 0:
                raise ValueError("Baseline penalty should be zero")
        else:
            if int(row["delta_rows"]) != sum(int(p["common_frames"]) for p in paired_rows):
                raise ValueError("Delta rows differ from paired common prefix")
            if float(row["penalty_coefficient"]) != 1:
                raise ValueError("Penalty coefficient must be fixed at 1")
        if float(row["normal_equation_max_abs_residual"]) > 1e-6:
            raise ValueError("Normal equation residual too large")
        if int(row["train_rows"]) != int(train_total):
            raise ValueError("Training row total differs")
    for row in paired_rows:
        if int(row["drum_labels_equal_common"]) != 1:
            raise ValueError("Drum labels not aligned")
        if int(row["tail_diff"]) > 1:
            raise ValueError("Tail difference exceeds one frame")
        if int(row["mismatch_within_segment"]) != 1:
            raise ValueError("Mismatch roll crossed segment")
        if int(row["aligned_delta_rows"]) != int(row["common_frames"]):
            raise ValueError("Aligned delta rows differ")
        if row["mismatch_delta_sha256"] == row["aligned_delta_sha256"]:
            raise ValueError("Mismatch delta equals aligned delta")
    return True


def validate_endpoint41(rows, snapshot41_rows):
    if len(rows) != 18:
        raise ValueError("Bad endpoint41 grid")
    for row in rows:
        if int(row["predictions_exact"]) != 1 or int(row["matched_exact"]) != 1:
            raise ValueError("Baseline 41 predictions/matches differ")
        if int(row["reference_exact"]) != 1 or int(
                row["reference_fields_exact"]) != int(row["reference_fields_compared"]):
            raise ValueError("Baseline 41 reference fields differ")
        if float(row["score_max_abs_diff"]) != 0.0:
            raise ValueError("Baseline 41 score differs")
    if len(snapshot41_rows) != 35 or any(
            int(r["match"]) != 1 for r in snapshot41_rows):
        raise ValueError("Baseline 41 snapshot metrics differ")
    return True


def validate_gates(rows):
    if len(rows) != 54:
        raise ValueError("Bad gates grid")
    for row in rows:
        if int(row["closure_ok"]) != 1:
            raise ValueError("Gate closure failed")
        if int(row["threshold_peak_candidates"]) - int(row["hat_removed"]) \
                - int(row["nonempty_gate_removed"]) != int(row["predictions"]):
            raise ValueError("Gate count differs")
    return True


def validate_reference_and_mix(rows, mix_rows, snapshot_rows):
    if len(rows) != 3 * 544 or len(mix_rows) != 3 * 544:
        raise ValueError("Bad reference/mix index grid")
    snap = {(r["model_id"], r["segment_id"], r["family"]): r
            for r in snapshot_rows}
    for mid in MODEL_IDS:
        total = snap[(mid, TOTAL, "drums4")]
        model_refs = [r for r in rows if r["model_id"] == mid]
        model_mix = [r for r in mix_rows if r["model_id"] == mid]
        if len(model_refs) != 544 or len(model_mix) != 544:
            raise ValueError("Bad per-model reference count")
        for field, snap_field in (
                ("d_hit", "d_tp"), ("dt_hit", "dt_tp"),
                ("t_hit", "t_coincidental_hits"),
                ("dt_t_hit_overlap", "dt_t_hit_overlap")):
            if sum(int(r[field]) for r in model_refs) != int(total[
                    snap_field]):
                raise ValueError(f"Reference total differs: {mid} {field}")
        if sum(int(r["in_common_denominator"]) for r in model_refs) != 337:
            raise ValueError("Common denominator count differs")
        for field_snap, field_mix in (
                ("common_dt_hit", "common_dt_hit"),
                ("common_rescued", "common_rescued"),
                ("common_lost", "common_lost")):
            if sum(int(r[field_mix]) for r in model_mix) != int(total[field_snap]):
                raise ValueError(f"Mix index closure: {mid} {field_snap}")
        if sum(int(r["all_rescued_vs_baseline06"]) for r in model_mix) != int(
                total["all_rescued_vs_baseline06"]):
            raise ValueError("Mix rescue closure")
        if sum(int(r["all_lost_vs_baseline06"]) for r in model_mix) != int(
                total["all_lost_vs_baseline06"]):
            raise ValueError("Mix lost closure")
        for a, b in zip(model_refs, model_mix):
            if (a["segment_id"], a["family"], a["ref_index"]) != (
                    b["segment_id"], b["family"], b["ref_index"]):
                raise ValueError("Mix/reference key order differs")
            if int(a["common_dt_hit"]) != int(b["common_dt_hit"]) or int(
                    a["common_lost"]) != int(b["common_lost"]):
                raise ValueError("Mix/reference index mismatch")
    return True


def validate_models(model_metas, model_array_rows):
    if len(model_metas) != 3:
        raise ValueError("Bad model metas")
    for meta in model_metas:
        if meta["sha256_before"] != meta["sha256_after"]:
            raise ValueError("Model file changed during evaluation")
        if int(meta["unchanged"]) != 1:
            raise ValueError("Model unchanged flag")
    for row in model_array_rows:
        if row["model_id"] == "mixed06":
            if int(row["equal_to_local_mixed06"]) != 1:
                raise ValueError("Baseline model arrays differ from local mixed06")
        if row["array"] in ("names", "center", "bias", "thresholds",
                            "weights_melody"):
            if int(row["equal_to_local_mixed06"]) != 1:
                raise ValueError(f"Frozen array changed: {row}")
        if row["array"] in ("weights_melody",):
            if int(row["equal_to_recomputed_mixed06"]) != 1:
                raise ValueError("Melody weights differ from recomputed mixed06")
    return True


# ---------------------------------------------------------------------------
# Compare independent recomputations.


def compare_outputs(dirs, project=PROJECT):
    dirs = [Path(d) for d in dirs]
    if len(dirs) < 2:
        raise ValueError("Need at least two output directories")
    for path in dirs:
        if not (path / "drum_consistency.csv").is_file():
            raise ValueError(f"Missing output CSV: {path}")
    same = True
    lines = []
    files = ["drum_consistency.csv"] + sorted(
        p.relative_to(dirs[0]).as_posix()
        for p in (dirs[0] / "raw").glob("*.csv"))
    for relative in files:
        blobs = [(d / relative).read_bytes() for d in dirs]
        digest = sha256_bytes(blobs[0])
        ok = all(blob == blobs[0] for blob in blobs[1:])
        lines.append(
            f"file {relative} {len(blobs[0])} {digest} "
            f"IDENTICAL={int(ok)}")
        same &= ok
    for mid in MODEL_IDS:
        arrays = []
        bytes_list = []
        for d in dirs:
            path = d / "models" / f"{mid}.npz"
            if not path.is_file():
                raise ValueError(f"Missing model file: {path}")
            loaded = load_model_file(path, mid)
            arrays.append(loaded["model"])
            bytes_list.append(path.read_bytes())
        same_array = all(
            all(np.array_equal(arrays[0][k], arrays[i][k])
                for k in ("names", "center", "bias", "weights", "thresholds"))
            for i in range(1, len(arrays)))
        same_bytes = all(b == bytes_list[0] for b in bytes_list[1:])
        lines.append(
            f"model {mid} sha256={sha256_bytes(bytes_list[0])} "
            f"arrays_equal={int(same_array)} bytes_equal={int(same_bytes)}")
        same &= same_array and same_bytes
    lines.append(f"RESULT={'IDENTICAL' if same else 'DIFFERENT'}")
    return same, lines


# ---------------------------------------------------------------------------
# Top-level build.


def run(root, archive, out, snapshot=None, project=PROJECT):
    project = Path(project)
    out = Path(out)
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        snapshot = Path(snapshot)
        ensure_new_path(snapshot, "snapshot")
    original, mixed_local, sources = load_frozen_sources(project)
    baseline06_rows = load_study06_baseline(project)
    evidence41 = dlc.load_study41_evidence(project)
    records = groove_eval.verify(root)
    charts, sounds = listening.load_archive(Path(archive))
    trained = train_models(root, records, charts, sounds, original, mixed_local)
    validate_training(trained["training_rows"], trained["paired_rows"],
                      trained["train_rows_total"])
    # Freeze trained models and evaluate only the reloaded files.
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    out.mkdir(parents=True, exist_ok=False)
    frozen, model_metas = save_and_freeze_models(out, trained["models"], project)
    recomputed_mixed = trained["models"]["mixed06"]
    array_rows = model_array_rows(
        frozen, mixed_local, recomputed_mixed, original)
    for meta in model_metas:
        mid = meta["model_id"]
        model = frozen[mid]
        meta["equals_local_mixed06_arrays"] = int(all(
            np.array_equal(model[k], mixed_local[k])
            for k in ("names", "center", "bias", "weights", "thresholds")))
        meta["melody_weights_equal_mixed06"] = int(np.array_equal(
            model["weights"][:, :3], mixed_local["weights"][:, :3]))
        meta["thresholds_equal_original"] = int(np.array_equal(
            model["thresholds"], original["thresholds"]))
    segments, input_rows_41 = dr.collect_inputs(root, archive)
    analysis = evaluate_segments(segments, frozen)
    inputs = build_input_rows(
        segments, input_rows_41, analysis["features_by_seg"], evidence41)
    snapshot_rows = build_snapshot_rows(
        analysis["reference_rows"], analysis["prediction_rows"])
    score_rows = build_score_difference_rows(
        segments, analysis["features_by_seg"], frozen)
    first_time_rows = evaluate_first_time(
        charts, sounds, frozen, baseline06_rows)
    endpoint41 = build_baseline41_restore(segments, evidence41, analysis)
    baseline41_snapshot = build_baseline41_snapshot(snapshot_rows, evidence41)
    failures = build_failure_rows(snapshot_rows, analysis["reference_rows"])
    # Re-hash models after all inference.
    for meta in model_metas:
        after = file_sha256(meta["_path"])
        if after != meta["sha256_before"]:
            raise ValueError(f"Frozen model changed during inference: {meta['model_id']}")
        meta["sha256_after"] = after
        meta["unchanged"] = 1
    validate_models(model_metas, array_rows)
    validate_inputs(inputs)
    validate_gates(analysis["gate_rows"])
    validate_endpoint41(endpoint41, baseline41_snapshot)
    validate_reference_and_mix(
        analysis["reference_rows"], analysis["mix_index_rows"], snapshot_rows)
    validate_score_difference(score_rows)
    # Drop private path helper before CSV writing.
    model_file_rows = [
        {k: v for k, v in row.items() if k in MODEL_FILE_FIELDS}
        for row in model_metas
    ]
    artifacts = {
        "raw/training_pairs.csv": (TRAINING_PAIR_FIELDS,
                                   trained["pair_rows"]),
        "raw/paired_delta.csv": (PAIRED_DELTA_FIELDS,
                                 trained["paired_rows"]),
        "raw/training.csv": (TRAINING_FIELDS, trained["training_rows"]),
        "raw/model_arrays.csv": (MODEL_ARRAY_FIELDS, array_rows),
        "raw/models.csv": (MODEL_FILE_FIELDS, model_file_rows),
        "raw/inputs.csv": (INPUT_FIELDS, inputs),
        "raw/gates.csv": (GATE_FIELDS, analysis["gate_rows"]),
        "raw/predictions.csv": (PREDICTION_FIELDS,
                                analysis["prediction_rows"]),
        "raw/matched_events.csv": (MATCHED_FIELDS,
                                   analysis["matched_rows"]),
        "raw/reference_events.csv": (REFERENCE_EVENT_FIELDS,
                                     analysis["reference_rows"]),
        "raw/mix_index_changes.csv": (MIX_INDEX_FIELDS,
                                      analysis["mix_index_rows"]),
        "raw/endpoint_restore41.csv": (ENDPOINT41_FIELDS, endpoint41),
        "raw/baseline41_snapshot.csv": (BASELINE41_SNAPSHOT_FIELDS,
                                        baseline41_snapshot),
        "raw/first_time_7ka.csv": (FIRST_TIME_FIELDS, first_time_rows),
        "raw/score_difference.csv": (SCORE_DIFF_FIELDS, score_rows),
        "raw/failures.csv": (FAILURE_FIELDS, failures),
    }
    for relative, (fields, rows) in artifacts.items():
        if not rows:
            raise ValueError(f"Empty artifact: {relative}")
        if tuple(rows[0]) != tuple(fields):
            raise ValueError(f"Field order differs for {relative}")
    if snapshot is not None:
        ensure_new_path(snapshot, "snapshot")
    main_path = out / "drum_consistency.csv"
    write_csv(main_path, snapshot_rows)
    for relative, (fields, rows) in artifacts.items():
        write_csv(out / relative, [
            {key: row[key] for key in fields} for row in rows])
    if snapshot is not None:
        if snapshot.exists():
            raise ValueError(f"Refusing to overwrite snapshot: {snapshot}")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(main_path.read_bytes())
    return {
        "rows": snapshot_rows,
        "models": model_file_rows,
        "inputs": inputs,
        "training": trained["training_rows"],
        "paired": trained["paired_rows"],
        "endpoint41": endpoint41,
        "baseline41_snapshot": baseline41_snapshot,
        "first_time": first_time_rows,
        "score_difference": score_rows,
        "failures": failures,
        "out": out,
        "snapshot": snapshot,
        "raw_dir": out / "raw",
        "sources": sources,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path)
    args = parser.parse_args()
    if args.compare:
        same, lines = compare_outputs(args.compare)
        for line in lines:
            print(line)
        if not same:
            raise SystemExit("Recompute outputs differ")
        return
    if not (args.root and args.archive and args.out):
        parser.error("--root, --archive and --out are required")
    result = run(args.root, args.archive, args.out, args.snapshot)
    print(
        f"snapshot_rows={len(result['rows'])} models={len(result['models'])} "
        f"inputs={len(result['inputs'])} train_rows={result['training'][0]['train_rows']} "
        f"endpoint41={len(result['endpoint41'])} "
        f"endpoint41_exact={sum(int(r['predictions_exact']) and int(r['matched_exact']) and int(r['reference_exact']) for r in result['endpoint41'])}/"
        f"{len(result['endpoint41'])} "
        f"baseline41_snapshot={sum(int(r['match']) for r in result['baseline41_snapshot'])}/"
        f"{len(result['baseline41_snapshot'])} "
        f"first_time06={sum(int(r['baseline06_match']) for r in result['first_time'] if r['model_id']=='mixed06')}/14 "
        f"failures={len(result['failures'])}")
    for row in result["training"]:
        print(
            f"train model={row['model_id']} delta_mode={row['delta_mode']} "
            f"coef={row['penalty_coefficient']} sse={row['training_sse']:.6f} "
            f"penalty={row['consistency_penalty']:.6f} "
            f"objective={row['total_objective']:.6f} "
            f"zero_restore={row['zero_penalty_equals_mixed06']} "
            f"melody_same={row['weights_melody_equal_mixed06']}")
    for row in result["models"]:
        print(
            f"model={row['model_id']} sha256={row['sha256_before']} "
            f"unchanged={row['unchanged']}")
    print(f"out={result['out']} snapshot={result['snapshot']}")


if __name__ == "__main__":
    main()
