"""Study 49: drummer-held-out threshold calibration for Study 45 models.

Study 45 kept the original fixed thresholds while adding a paired
score-consistency penalty.  Study 48 reported that the fixed thresholds are
affected by score shrinkage.  This script calibrates the four drum thresholds
with a strict training-drummer held-out flow, then evaluates the calibrated
thresholds on the seen Study 41 six-segment test and FirstTime7KA.

Training data reuses Study 45 ``build_training_pairs`` exactly (synthetic
seeds 11-14, Groove train D, and random-overlay X with
``seed = 101 + records_index``).  The three training drummers (4, 6, 10) take
turns being held out.  For each fold, only the remaining two drummers'
D/X pairs plus all four synthetic pairs enter the centered ridge fit and the
aligned/mismatch consistency Gram matrices.  Held-out X segments are scored
by that fold's models, and the pooled six held-out segments select one
threshold per model and drum family on the fixed 0.01..1.00 grid by exact
integer micro-F1 counts, choosing the largest threshold on a tie.  Families
with no reference keep the original threshold.

The final weights, center and bias are fixed to the three frozen Study 45
full-training models; only the four drum thresholds are replaced.  The three
melody thresholds/weights are untouched.  A freeze manifest is written before
any Study 41 test recording is loaded.  The original-threshold variant must
reproduce Study 45 item by item.  Calibration-fold scores are not independent
validation; the six test segments and FirstTime7KA are already seen.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import drum_consistency as dc
import drum_level_control as dlc
import drum_retention as dr
import groove_data
import groove_eval
import listening
import voice_audio
from listening import BAR, RATE
from reproduce import write_csv
from voice_audio import NAMES
from voice_study import family as sample_family

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"

STUDY45_BUILD = PROJECT / "local" / "drum-consistency-45" / "build"
STUDY45_SNAPSHOT = DATA / "drum_consistency.csv"
STUDY45_SNAPSHOT_SHA256 = (
    "48603cdf37ff2d1b6288ece4e87a008624aea6e647dc77d23b37c364455c136f")
STUDY45_MODEL_SHA256 = {
    "mixed06": "22eccf1a979fe102d9f735c9c9e0ce883160cb694831977c36ed11873adb25e7",
    "aligned": "112378cc7d072f5748328560337860126fda8d08d2b4bba98322c9ccfdf246c7",
    "mismatch": "8bc5af5e24ff2e2a82e750883de380a0c3f596e2fb2e4c5636986e4bb14ad39e",
}
STUDY45_RAW_SHA256 = {
    "training_pairs.csv": "13f53551d72469d7c3a9930f2a862fda75ba9b8fb1305463fa01d673ef33bc94",
    "predictions.csv": "6f373e748fe90721ca6e7b3e426415a799d8d62f39473d39a66ca55136f9897e",
    "matched_events.csv": "15c57c953d734a05ab6f3d2c857df3e286fae005bae67e897a6f84dcef2731a4",
    "reference_events.csv": "e3af354b00ca8be2258f58886918fa1154432d05c745167babc2d0cb90ddbec4",
    "mix_index_changes.csv": "f04c549c4e3a49d81e59f6e9de6ffe9b5f1e7c65506e47aea808f37427d6e470",
    "gates.csv": "ac38d433525d0d97da23ed4c05ef5a225a207cffda7b83531e047a50374b5435",
    "inputs.csv": "274ffda6b6040d3db2e0ef756b9558ea49a670c821b360d67486e5e2cc2c19d1",
    "first_time_7ka.csv": "97c94804c1e45da9e1ad04498003cecaa48bac1a79e7326842176226a7c03bea",
}
STUDY45_SOURCE_DIRS = ("build", "recompute-1", "recompute-2")

FOLD_DRUMMERS = ("drummer4", "drummer6", "drummer10")
SYNTHETIC_SEEDS = dc.SYNTHETIC_SEEDS
OVERLAY_SEED_BASE = dc.OVERLAY_SEED_BASE
ROLL_FRAMES = dc.ROLL_FRAMES
PENALTY_COEFFICIENT = dc.PENALTY_COEFFICIENT
RIDGE_LAMBDA = dc.RIDGE_LAMBDA
TOLERANCE_MS = 25
MODEL_IDS = tuple(dc.MODEL_IDS)
DRUM_FAMILIES = tuple(dc.DRUM_FAMILIES)
DRUM_INDICES = tuple(NAMES.index(name) for name in DRUM_FAMILIES)
FAMILY_SCOPES = tuple(dc.FAMILY_SCOPES)
SEGMENT_IDS = tuple(dc.SEGMENT_IDS)
SEGMENT_LABELS = tuple(dc.SEGMENT_LABELS)
TOTAL = dc.TOTAL
VARIANT_ORIGINAL = "original45"
VARIANT_CALIBRATED = "calibrated49"
VARIANTS = (VARIANT_ORIGINAL, VARIANT_CALIBRATED)
GRID_INDICES = tuple(range(1, 101))
GRID_THRESHOLDS = tuple(float(f"{index / 100:.2f}") for index in GRID_INDICES)
TIE_POLICY = "exact_integer_micro_f1_tie_largest_threshold"
NO_REFERENCE_POLICY = "keep_original_threshold"
INPUT_KEYS = ("D", "DT", "T")

_PROTECTED_OUTPUT_ROOTS = (DATA,) + tuple(
    path for path in (PROJECT / "local").glob("*")
    if path.is_dir() and path.name != "drum-calibration-49")

TRAINING_PAIR_FIELDS = dc.TRAINING_PAIR_FIELDS
FOLD_DATA_FIELDS = (
    "fold_index", "held_out_drummer", "held_out_record_ids",
    "held_out_record_indices", "held_out_overlay_seeds", "train_record_ids",
    "train_record_indices", "train_overlay_seeds", "synthetic_seeds",
    "synthetic_rows", "full_rows", "heldout_d_rows", "heldout_x_rows",
    "heldout_rows_total", "train_rows", "remaining_d_rows",
    "remaining_x_rows", "d_pairs", "x_pairs",
    "full_delta_rows_aligned", "heldout_delta_rows_aligned",
    "remaining_delta_rows_aligned", "full_delta_sumsq_aligned",
    "heldout_delta_sumsq_aligned", "remaining_delta_sumsq_aligned",
    "full_delta_sha256_aligned", "heldout_delta_sha256_aligned",
    "remaining_delta_sha256_aligned", "full_delta_rows_mismatch",
    "heldout_delta_rows_mismatch", "remaining_delta_rows_mismatch",
    "full_delta_sumsq_mismatch", "heldout_delta_sumsq_mismatch",
    "remaining_delta_sumsq_mismatch", "full_delta_sha256_mismatch",
    "heldout_delta_sha256_mismatch", "remaining_delta_sha256_mismatch",
    "mismatch_within_segment", "penalty_gram_deduction_max_abs_diff_aligned",
    "penalty_gram_deduction_max_abs_diff_mismatch",
)
FOLD_MODEL_FIELDS = (
    "fold_index", "held_out_drummer", "model_id", "training_group",
    "penalty_coefficient", "delta_mode", "roll_frames", "train_rows",
    "synthetic_pairs", "d_pairs", "x_pairs", "synthetic_seeds",
    "train_record_ids", "train_record_indices", "train_overlay_seeds",
    "delta_rows", "delta_sumsq", "delta_sha256", "center_sha256",
    "bias_sha256", "weights_sha256", "weights_melody_sha256",
    "weights_drums_sha256", "center_differs_from_study45",
    "bias_differs_from_study45", "weights_drums_l2_diff_vs_study45",
    "training_sse", "ridge_term_10_w2", "consistency_penalty",
    "total_objective", "aligned_penalty_at_weight",
    "mismatch_penalty_at_weight", "normal_equation_max_abs_residual",
    "zero_penalty_equals_fold_mixed06", "melody_columns_equal_fold_mixed06",
    "penalty_gram_remaining_only", "heldout_segment_ids",
    "heldout_scores_sha256", "heldout_scores_drums4_sha256", "tail_diff_policy",
)
CALIBRATION_SCORE_FIELDS = (
    "fold_index", "held_out_drummer", "model_id", "training_group",
    "records_index", "segment_id", "overlay_seed", "seed_source", "frames",
    "feature_sha256", "scores_all7_sha256", "scores_drums4_sha256",
    "score_kick_sha256", "score_snare_sha256", "score_oh_sha256",
    "score_ch_sha256", "reference_kick", "reference_snare", "reference_oh",
    "reference_ch", "reference_total", "reference_source",
)
CALIBRATION_GRID_FIELDS = (
    "model_id", "training_group", "family", "threshold_index", "threshold",
    "reference", "predicted", "tp", "fp", "fn", "precision", "recall", "f1",
    "f1_exact_num", "f1_exact_den", "reference_empty", "denominator_empty",
    "eligible_for_selection", "best_exact_f1", "selected",
)
CALIBRATION_FOLD_GRID_FIELDS = (
    "fold_index", "held_out_drummer", "model_id", "training_group", "family",
    "threshold_index", "threshold", "reference", "predicted", "tp", "fp", "fn",
    "precision", "recall", "f1", "f1_exact_num", "f1_exact_den",
    "reference_empty", "denominator_empty",
)
CALIBRATION_SELECTED_FIELDS = (
    "model_id", "training_group", "family", "old_threshold",
    "old_threshold_index", "calibrated_threshold", "calibrated_threshold_index",
    "threshold_changed", "reference", "predicted", "tp", "fp", "fn",
    "precision", "recall", "f1", "f1_exact_num", "f1_exact_den",
    "reference_empty", "selection_status", "tie_count", "tied_thresholds",
    "best_exact_f1", "tie_policy", "no_reference_policy", "fold_count",
    "segment_count",
)
CALIBRATION_CONTRAST_FIELDS = (
    "model_id", "training_group", "family", "old_threshold",
    "calibrated_threshold", "old_reference", "new_reference", "old_predicted",
    "new_predicted", "old_tp", "new_tp", "old_fp", "new_fp", "old_fn",
    "new_fn", "old_precision", "new_precision", "old_recall", "new_recall",
    "old_f1", "new_f1", "delta_predicted", "delta_tp", "delta_f1",
)
MODEL_FIELDS = (
    "model_id", "role", "training_group", "penalty_coefficient", "delta_mode",
    "roll_frames", "file", "bytes", "sha256_before", "sha256_after", "unchanged",
    "keys", "weights_sha256", "center_sha256", "bias_sha256",
    "thresholds_sha256", "weights_equal_study45", "center_equal_study45",
    "bias_equal_study45", "melody_weights_equal_study45",
    "thresholds_melody_equal_original", "thresholds_drums_changed",
    "old_thresholds", "calibrated_thresholds", "source_study45_sha256",
)
MODEL_ARRAY_FIELDS = (
    "model_id", "array", "shape", "dtype", "sha256",
    "equal_to_study45_build", "max_abs_diff_to_study45_build",
    "equal_to_study45_recompute1", "max_abs_diff_to_study45_recompute1",
    "equal_to_study45_recompute2", "max_abs_diff_to_study45_recompute2",
)
SNAPSHOT_FIELDS = (
    "threshold_variant", *dc.SNAPSHOT_FIELDS, "used_threshold",
    "original45_threshold", "calibrated49_threshold",
    "calibrated_differs_from_original",
)
PREDICTION_FIELDS = ("threshold_variant", *dc.PREDICTION_FIELDS)
MATCHED_FIELDS = ("threshold_variant", *dc.MATCHED_FIELDS)
REFERENCE_EVENT_FIELDS = ("threshold_variant", *dc.REFERENCE_EVENT_FIELDS)
MIX_INDEX_FIELDS = ("threshold_variant", *dc.MIX_INDEX_FIELDS)
GATE_FIELDS = ("threshold_variant", *dc.GATE_FIELDS)
FIRST_TIME_FIELDS = ("threshold_variant", *dc.FIRST_TIME_FIELDS)
FAILURE_FIELDS = ("threshold_variant", *dc.FAILURE_FIELDS)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def load_csv(path):
    raw = Path(path).read_bytes()
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def load_study45_assets(project=PROJECT):
    project = Path(project)
    build = project / "local" / "drum-consistency-45" / "build"
    snapshot_path = project / "research" / "data" / "drum_consistency.csv"
    if file_sha256(snapshot_path) != STUDY45_SNAPSHOT_SHA256:
        raise ValueError("Study 45 snapshot SHA-256 differs")
    snapshot = load_csv(snapshot_path)
    if len(snapshot) != 105:
        raise ValueError("Study 45 snapshot row count differs")
    raw = {}
    for name, expected in STUDY45_RAW_SHA256.items():
        path = build / "raw" / name
        if file_sha256(path) != expected:
            raise ValueError(f"Study 45 raw SHA-256 differs: {name}")
        raw[name] = load_csv(path)
    models, model_bytes = {}, {}
    model_hashes = {}
    for mid in MODEL_IDS:
        digests = []
        for dirname in STUDY45_SOURCE_DIRS:
            path = project / "local" / "drum-consistency-45" / dirname / "models" / f"{mid}.npz"
            if not path.is_file():
                raise ValueError(f"Missing Study 45 model: {path}")
            digests.append(file_sha256(path))
        if any(digest != STUDY45_MODEL_SHA256[mid] for digest in digests):
            raise ValueError(f"Study 45 model SHA-256 differs: {mid}")
        loaded = dc.load_model_file(
            build / "models" / f"{mid}.npz", mid)
        if (loaded["sha256"] != STUDY45_MODEL_SHA256[mid]
                or loaded["bytes"] != 44506):
            raise ValueError(f"Unexpected Study 45 model metadata: {mid}")
        models[mid] = loaded["model"]
        model_bytes[mid] = loaded["bytes"]
        model_hashes[mid] = digests
    baseline_flags = {}
    for row in raw["reference_events.csv"]:
        if row["model_id"] != "mixed06":
            continue
        key = (row["segment_id"], row["family"], int(row["ref_index"]))
        if key in baseline_flags:
            raise ValueError("Duplicate Study 45 baseline key")
        d_hit = int(row["baseline_mixed06_d_hit"])
        dt_hit = int(row["baseline_mixed06_dt_hit"])
        if d_hit != int(row["d_hit"]) or dt_hit != int(row["dt_hit"]):
            raise ValueError("Study 45 mixed06 baseline flags differ from own hits")
        baseline_flags[key] = (d_hit, dt_hit)
    if len(baseline_flags) != 544:
        raise ValueError("Unexpected Study 45 baseline reference count")
    if sum(v[0] for v in baseline_flags.values()) != 337:
        raise ValueError("Study 45 baseline D hits differ from 337")
    if sum(v[1] for v in baseline_flags.values()) != 231:
        raise ValueError("Study 45 baseline DT hits differ from 231")
    return {
        "snapshot": snapshot, "raw": raw, "models": models,
        "model_bytes": model_bytes, "model_hashes": model_hashes,
        "baseline_flags": baseline_flags, "build": build,
    }


# ---------------------------------------------------------------------------
# Fold selection, fold fitting, calibration counts and selection.


def fold_selection(specs, dpairs, xpairs, held_out_drummer):
    if len(specs) != len(dpairs) or len(specs) != len(xpairs):
        raise ValueError("Fold inputs are not aligned")
    held, remaining = [], []
    for item, dpair, xpair in zip(specs, dpairs, xpairs):
        index, row = item
        drummer = str(row["id"]).split("/")[0]
        target = held if drummer == held_out_drummer else remaining
        target.append((item, dpair, xpair))
    held_ids = [row["id"] for (_, row), _, _ in held]
    if len(held) != 2 or any(str(row["id"]).split("/")[0] != held_out_drummer for (_, row), _, _ in held):
        raise ValueError(f"Expected two held-out segments for {held_out_drummer}: {held_ids}")
    if len(remaining) != 4 or any(str(row["id"]).split("/")[0] == held_out_drummer for (_, row), _, _ in remaining):
        raise ValueError(f"Unexpected remaining training segments for {held_out_drummer}")
    return {
        "held_out_drummer": held_out_drummer,
        "held_specs": [item for item, _, _ in held],
        "held_dpairs": [pair for _, pair, _ in held],
        "held_xpairs": [pair for _, _, pair in held],
        "remaining_specs": [item for item, _, _ in remaining],
        "remaining_dpairs": [pair for _, pair, _ in remaining],
        "remaining_xpairs": [pair for _, _, pair in remaining],
        "held_indices": [item[0] for item, _, _ in held],
        "remaining_indices": [item[0] for item, _, _ in remaining],
    }


def fit_fold_models(synth, dpairs, xpairs, specs, thresholds):
    """Fit mixed06/aligned/mismatch only on the supplied (remaining) pairs."""
    if not dpairs or not xpairs or not specs or len(dpairs) != len(xpairs) or len(specs) != len(dpairs):
        raise ValueError("Bad fold training blocks")
    blocks_x = ([pair[0] for pair in synth] + [pair[0] for pair in dpairs]
                + [pair[0] for pair in xpairs])
    blocks_y = ([pair[1] for pair in synth] + [pair[1] for pair in dpairs]
                + [pair[1] for pair in xpairs])
    X = np.asarray(np.vstack(blocks_x), dtype=np.float64)
    Y = np.asarray(np.vstack(blocks_y), dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != dc.FEATURE_DIM or Y.shape != (len(X), len(NAMES)):
        raise ValueError("Bad fold design shape")
    center = X.mean(axis=0)
    bias = Y.mean(axis=0)
    Xc = X - center
    A = Xc.T @ Xc + RIDGE_LAMBDA * np.eye(dc.FEATURE_DIM)
    rhs = Xc.T @ (Y - bias)
    W0 = np.linalg.solve(A, rhs)
    delta_aligned, meta_aligned = dc.build_delta(dpairs, xpairs, specs, "aligned")
    delta_mismatch, meta_mismatch = dc.build_delta(
        dpairs, xpairs, specs, "mismatch", ROLL_FRAMES)
    if any(int(item["within_segment"]) != 1 for item in meta_mismatch):
        raise ValueError("Fold mismatch roll crossed segment")
    grams = {
        "aligned": delta_aligned.T @ delta_aligned,
        "mismatch": delta_mismatch.T @ delta_mismatch,
    }
    deltas = {"aligned": delta_aligned, "mismatch": delta_mismatch}
    weights = {}
    stats = {}
    for mid in MODEL_IDS:
        spec = dc.MODEL_BY_ID[mid]
        mode = spec["delta_mode"]
        coefficient = float(spec["penalty_coefficient"])
        if mode == "none":
            W = dc.solve_model_weights(A, rhs, W0, None, 0.0)
            if not np.array_equal(W, W0):
                raise AssertionError("Fold zero-penalty solve differs from W0")
            penalty = np.zeros_like(W)
            delta = None
            delta_rows = 0
            delta_sumsq = 0.0
            delta_sha = ""
        else:
            W = dc.solve_model_weights(
                A, rhs, W0, grams[mode], coefficient)
            delta = deltas[mode]
            delta_rows = int(len(delta))
            delta_sumsq = float(np.sum(delta * delta))
            delta_sha = dr.pcm_sha256(delta)
            penalty_vec = delta @ W[:, 3:]
            penalty = coefficient * (delta.T @ penalty_vec)
        if not np.array_equal(W[:, :3], W0[:, :3]):
            raise ValueError(f"Fold melody columns changed by penalty: {mid}")
        residual = Xc @ W - (Y - bias)
        sse = float(np.sum(residual * residual))
        ridge = float(RIDGE_LAMBDA * np.sum(W * W))
        consistency = float(np.sum(penalty * W[:, 3:])) if mode != "none" else 0.0
        if mode == "none":
            gradient = A @ W - rhs
        else:
            gradient = np.hstack((
                A @ W[:, :3] - rhs[:, :3],
                A @ W[:, 3:] + grams[mode] @ W[:, 3:] - rhs[:, 3:]))
        gradient_max = float(np.max(np.abs(gradient)))
        if not np.all(np.isfinite(W)) or gradient_max > 1e-6:
            raise ValueError(f"Unstable fold fit for {mid}: {gradient_max}")
        aligned_pen = float(np.sum((delta_aligned @ W[:, 3:]) ** 2))
        mismatch_pen = float(np.sum((delta_mismatch @ W[:, 3:]) ** 2))
        weights[mid] = W
        stats[mid] = {
            "training_group": dc.TRAINING_GROUP[mid],
            "penalty_coefficient": coefficient,
            "delta_mode": mode,
            "roll_frames": int(spec["roll_frames"]),
            "delta_rows": delta_rows,
            "delta_sumsq": delta_sumsq,
            "delta_sha256": delta_sha,
            "training_sse": sse,
            "ridge_term_10_w2": ridge,
            "consistency_penalty": consistency,
            "total_objective": sse + ridge + consistency,
            "aligned_penalty_at_weight": aligned_pen,
            "mismatch_penalty_at_weight": mismatch_pen,
            "normal_equation_max_abs_residual": gradient_max,
            "zero_penalty_equals_fold_mixed06": int(
                np.array_equal(dc.solve_model_weights(A, rhs, W0, grams.get(mode), 0.0), W0)),
            "melody_columns_equal_fold_mixed06": int(np.array_equal(W[:, :3], W0[:, :3])),
        }
    models = {
        mid: dc.make_model(weights[mid], center, bias, thresholds, NAMES)
        for mid in MODEL_IDS
    }
    return {
        "models": models, "weights": weights, "center": center, "bias": bias,
        "W0": W0, "A": A, "rhs": rhs, "grams": grams, "deltas": deltas,
        "meta_aligned": meta_aligned, "meta_mismatch": meta_mismatch,
        "stats": stats,
        "rows": {
            "synthetic": int(sum(len(pair[0]) for pair in synth)),
            "d": int(sum(len(pair[0]) for pair in dpairs)),
            "x": int(sum(len(pair[0]) for pair in xpairs)),
            "total": int(len(X)),
            "delta_aligned": int(len(delta_aligned)),
            "delta_mismatch": int(len(delta_mismatch)),
            "delta_sumsq_aligned": float(np.sum(delta_aligned * delta_aligned)),
            "delta_sumsq_mismatch": float(np.sum(delta_mismatch * delta_mismatch)),
        },
    }


def metrics_from_counts(tp, predicted, reference):
    tp = int(tp)
    predicted = int(predicted)
    reference = int(reference)
    fp = predicted - tp
    fn = reference - tp
    if fp < 0 or fn < 0:
        raise ValueError("Negative count from TP/predicted/reference")
    num = 2 * tp
    den = reference + predicted
    return {
        "fp": fp, "fn": fn,
        "precision": dc._ratio(tp, predicted),
        "recall": dc._ratio(tp, reference),
        "f1": dc._ratio(num, den),
        "f1_exact_num": int(num), "f1_exact_den": int(den),
        "reference_empty": int(reference == 0),
        "denominator_empty": int(den == 0),
    }


def select_threshold(grid_records, old_threshold):
    """Select by exact integer micro-F1 ratio; ties pick largest threshold.

    ``grid_records`` contains the fixed thresholds in ascending index order.
    When the pooled reference count is zero, return the original threshold.
    """
    records = sorted(grid_records, key=lambda item: int(item["threshold_index"]))
    if len(records) != len(GRID_INDICES):
        raise ValueError("Threshold grid size differs")
    for record, index, threshold in zip(records, GRID_INDICES, GRID_THRESHOLDS):
        if (int(record["threshold_index"]) != index
                or abs(float(record["threshold"]) - threshold) > 1e-12):
            raise ValueError("Threshold grid coordinates differ")
    references = {int(record["reference"]) for record in records}
    if len(references) != 1 or next(iter(references)) < 0:
        raise ValueError("Reference count changed across threshold grid")
    ref_total = next(iter(references))
    old_index = None
    for index, threshold in zip(GRID_INDICES, GRID_THRESHOLDS):
        if abs(float(old_threshold) - threshold) <= 1e-12:
            old_index = index
            break
    if ref_total == 0:
        selected_threshold = float(old_threshold)
        selected_index = old_index
        tied = []
        best_num = best_den = None
        row = next((item for item in records
                    if int(item["threshold_index"]) == old_index), None)
    else:
        best_row = None
        best_num = best_den = None
        tied = []
        for record in records:
            tp = int(record["tp"])
            predicted = int(record["predicted"])
            ref = int(record["reference"])
            num = 2 * tp
            den = ref + predicted
            if den <= 0:
                continue
            if best_row is None:
                best_row, best_num, best_den = record, num, den
                tied = [int(record["threshold_index"])]
            else:
                lhs = num * best_den
                rhs = best_num * den
                if lhs > rhs:
                    best_row, best_num, best_den = record, num, den
                    tied = [int(record["threshold_index"])]
                elif lhs == rhs:
                    # ascending scan: later tie has the larger threshold
                    best_row, best_num, best_den = record, num, den
                    tied.append(int(record["threshold_index"]))
        if best_row is None:
            raise ValueError("No valid denominator in threshold grid")
        selected_index = int(best_row["threshold_index"])
        selected_threshold = float(best_row["threshold"])
        row = best_row
    if row is None:
        base = metrics_from_counts(0, 0, ref_total)
        selected_row = {
            "reference": ref_total, "predicted": 0, "tp": 0,
            **{key: base[key] for key in (
                "fp", "fn", "precision", "recall", "f1", "f1_exact_num",
                "f1_exact_den", "reference_empty")},
        }
    else:
        selected_row = {
            "reference": int(row["reference"]),
            "predicted": int(row["predicted"]),
            "tp": int(row["tp"]),
        }
        selected_row.update({
            key: value for key, value in metrics_from_counts(
                row["tp"], row["predicted"], row["reference"]).items()
            if key in ("fp", "fn", "precision", "recall", "f1",
                       "f1_exact_num", "f1_exact_den", "reference_empty")})
    return {
        "threshold": selected_threshold,
        "threshold_index": selected_index,
        "old_threshold_index": old_index,
        "selection_status": (
            "kept_old_no_reference" if ref_total == 0
            else "selected_exact_micro_f1"),
        "tie_count": len(tied),
        "tied_indices": tied,
        "tied_thresholds": ";".join(
            f"{GRID_THRESHOLDS[index - 1]:.2f}" for index in tied),
        "best_exact_num": best_num, "best_exact_den": best_den,
        **selected_row,
    }


def family_grid_counts(x, score_column, ref_times):
    """Count gated peaks/matches for every grid threshold on one segment."""
    x = np.asarray(x)
    score_column = np.asarray(score_column, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != dc.FEATURE_DIM or len(score_column) != len(x):
        raise ValueError("Bad calibration feature/score shape")
    references = [float(item) for item in ref_times]
    if references != sorted(references):
        raise ValueError("Reference times are not sorted")
    rows = []
    for index, threshold in zip(GRID_INDICES, GRID_THRESHOLDS):
        peaks = voice_audio.peaks(score_column, threshold)
        gated = [int(t) for t in peaks if np.any(x[t])]
        pred_times = [t * 10 for t in gated]
        pairs = dr.match_indices(pred_times, references, TOLERANCE_MS)
        rows.append({
            "threshold_index": index, "threshold": threshold,
            "reference": len(references), "predicted": len(pred_times),
            "tp": len(pairs),
        })
    return rows


def _grid_row(mid, family, counts, prefix=None):
    row = {
        "model_id": mid, "training_group": dc.TRAINING_GROUP[mid],
        "family": family, "threshold_index": int(counts["threshold_index"]),
        "threshold": float(counts["threshold"]),
        "reference": int(counts["reference"]),
        "predicted": int(counts["predicted"]), "tp": int(counts["tp"]),
    }
    row.update(metrics_from_counts(
        counts["tp"], counts["predicted"], counts["reference"]))
    if prefix:
        row.update(prefix)
    return row


# ---------------------------------------------------------------------------
# Study 41 test evaluation with fixed Study 45 mixed06 baseline.


def evaluate_variant(variant, models, segments, features_by_seg, baseline_flags):
    prediction_rows, matched_rows, gate_rows = [], [], []
    matches_detail = {}
    for segment in segments:
        sid = segment["segment_id"]
        refs_by_family = {
            name: [item for item in segment["drum_refs"]
                   if item["family"] == name]
            for name in DRUM_FAMILIES
        }
        for mid in MODEL_IDS:
            group = dc.TRAINING_GROUP[mid]
            model = models[mid]
            for input_id, input_index in (("D", 0), ("DT", 1), ("T", 2)):
                x = features_by_seg[sid][input_index]
                diag = dlc.predict_with_diagnostics(x, model)
                removed = diag["hat_removed"] + diag["nonempty_gate_removed"]
                closure = int(
                    diag["threshold_candidates"] - removed == diag["predictions"])
                if closure != 1:
                    raise AssertionError(f"Gate closure failed: {variant} {mid} {sid} {input_id}")
                gate_rows.append({
                    "threshold_variant": variant,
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
                    for pred_index, (time_ms, score) in enumerate(items):
                        prediction_rows.append({
                            "threshold_variant": variant,
                            "model_id": mid, "training_group": group,
                            "segment_id": sid, "input": input_id,
                            "family": fam, "pred_index": pred_index,
                            "time_ms": int(time_ms),
                            "score": round(float(score), 6),
                        })
                    ref_items = refs_by_family[fam]
                    ref_times = [item["ref_time_ms"] for item in ref_items]
                    pred_times = [time_ms for time_ms, _ in items]
                    pairs = dr.match_indices(pred_times, ref_times, TOLERANCE_MS)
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
                            "threshold_variant": variant,
                            "model_id": mid, "training_group": group,
                            "segment_id": sid, "input": input_id,
                            "family": fam, "pred_index": pred_index,
                            "pred_time_ms": pred_time,
                            "pred_score": round(float(pred_score), 6),
                            "ref_index": ref_index,
                            "ref_time_ms": ref_time,
                            "abs_diff_ms": detail["abs_diff_ms"],
                            "note": ("coincidental_control"
                                     if input_id == "T" else "drum_match"),
                        })
                    matches_detail[(sid, mid, input_id, fam)] = detail_by_ref
    reference_rows, mix_rows = [], []
    for segment in segments:
        sid = segment["segment_id"]
        refs_by_family = {
            name: [item for item in segment["drum_refs"]
                   if item["family"] == name]
            for name in DRUM_FAMILIES
        }
        for mid in MODEL_IDS:
            group = dc.TRAINING_GROUP[mid]
            for fam in DRUM_FAMILIES:
                for ref_index, ref_item in enumerate(refs_by_family[fam]):
                    key = (sid, fam, ref_index)
                    if key not in baseline_flags:
                        raise ValueError(f"Missing Study 45 baseline key: {key}")
                    base_d_hit, base_dt_hit = baseline_flags[key]
                    d_match = matches_detail[(sid, mid, "D", fam)].get(ref_index)
                    dt_match = matches_detail[(sid, mid, "DT", fam)].get(ref_index)
                    t_match = matches_detail[(sid, mid, "T", fam)].get(ref_index)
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
                    in_common = base_d_hit
                    common_dt_hit = int(bool(in_common and dt_hit))
                    common_rescued = int(bool(in_common and dt_hit and not base_dt_hit))
                    common_lost = int(bool(in_common and base_dt_hit and not dt_hit))
                    all_rescued = int(bool(dt_hit and not base_dt_hit))
                    all_lost = int(bool(base_dt_hit and not dt_hit))

                    def detail_fields(prefix, match):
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
                        "threshold_variant": variant,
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
                        "all_rescued": all_rescued, "all_lost": all_lost,
                    }
                    row.update(detail_fields("d", d_match))
                    row.update(detail_fields("dt", dt_match))
                    if t_match is not None:
                        row["t_pred_index"] = t_match["pred_index"]
                        row["t_pred_time_ms"] = t_match["pred_time_ms"]
                        row["t_abs_diff_ms"] = t_match["abs_diff_ms"]
                    else:
                        row["t_pred_index"] = ""
                        row["t_pred_time_ms"] = ""
                        row["t_abs_diff_ms"] = ""
                    reference_rows.append(row)
                    mix_rows.append({
                        "threshold_variant": variant,
                        "model_id": mid, "training_group": group,
                        "segment_id": sid, "family": fam,
                        "ref_index": ref_index,
                        "ref_time_ms": ref_item["ref_time_ms"],
                        "baseline06_d_hit": base_d_hit,
                        "baseline06_dt_hit": base_dt_hit,
                        "current_d_hit": d_hit, "current_dt_hit": dt_hit,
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
        "prediction_rows": prediction_rows,
        "matched_rows": matched_rows,
        "gate_rows": gate_rows,
        "reference_rows": reference_rows,
        "mix_rows": mix_rows,
    }


def build_snapshot_rows_49(variant, reference_rows, prediction_rows,
                           old_thresholds, calibrated_thresholds):
    t_pred = Counter()
    for row in prediction_rows:
        if row["input"] == "T":
            t_pred[(row["model_id"], row["segment_id"], row["family"])] += 1
    d_pred_count = Counter()
    dt_pred_count = Counter()
    for row in prediction_rows:
        key = (row["model_id"], row["segment_id"], row["family"])
        if row["input"] == "D":
            d_pred_count[key] += 1
        elif row["input"] == "DT":
            dt_pred_count[key] += 1
    refs = defaultdict(list)
    for row in reference_rows:
        refs[(row["model_id"], row["segment_id"], row["family"])].append(row)
    rows = []
    for mid in MODEL_IDS:
        spec = dc.MODEL_BY_ID[mid]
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
                d_predicted = sum(d_pred_count[(mid, sid, fam)]
                                  for sid in segment_ids for fam in families)
                dt_predicted = sum(dt_pred_count[(mid, sid, fam)]
                                   for sid in segment_ids for fam in families)
                t_false = sum(t_pred[(mid, sid, fam)]
                              for sid in segment_ids for fam in families)
                d_tp = sum(row["d_hit"] for row in selected)
                dt_tp = sum(row["dt_hit"] for row in selected)
                d_fp, d_fn = d_predicted - d_tp, reference - d_tp
                dt_fp, dt_fn = dt_predicted - dt_tp, reference - dt_tp
                both = sum(1 for row in selected if row["d_hit"] and row["dt_hit"])
                lost = sum(1 for row in selected if row["d_hit"] and not row["dt_hit"])
                added = sum(1 for row in selected if not row["d_hit"] and row["dt_hit"])
                neither = sum(1 for row in selected if not row["d_hit"] and not row["dt_hit"])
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
                if family_label == "drums4":
                    used = old_thr = cal_thr = differs = ""
                else:
                    j = NAMES.index(family_label)
                    old_thr = float(old_thresholds[j])
                    cal_thr = float(calibrated_thresholds[mid][j])
                    used = old_thr if variant == VARIANT_ORIGINAL else cal_thr
                    differs = int(old_thr != cal_thr)
                row = {
                    "threshold_variant": variant,
                    "model_id": mid,
                    "training_group": dc.TRAINING_GROUP[mid],
                    "penalty_coefficient": spec["penalty_coefficient"],
                    "delta_mode": spec["delta_mode"],
                    "segment_id": segment_label,
                    "family": family_label,
                    "tolerance_ms": TOLERANCE_MS,
                    "reference": reference,
                    "d_predicted": d_predicted, "d_tp": d_tp,
                    "d_fp": d_fp, "d_fn": d_fn,
                    "d_precision": dc._ratio(d_tp, d_predicted),
                    "d_recall": dc._ratio(d_tp, reference),
                    "d_f1": dc._ratio(2 * d_tp, reference + d_predicted),
                    "dt_predicted": dt_predicted, "dt_tp": dt_tp,
                    "dt_fp": dt_fp, "dt_fn": dt_fn,
                    "dt_precision": dc._ratio(dt_tp, dt_predicted),
                    "dt_recall": dc._ratio(dt_tp, reference),
                    "dt_f1": dc._ratio(2 * dt_tp, reference + dt_predicted),
                    "both_hit": both, "lost": lost, "added": added,
                    "neither": neither,
                    "retention_denominator": d_tp,
                    "retention_rate": dc._ratio(both, d_tp),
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
                    "common_retention_rate": dc._ratio(common_hit, base_d),
                    "common_retention_empty": int(base_d == 0),
                    "all_rescued_vs_baseline06": all_rescued,
                    "all_lost_vs_baseline06": all_lost,
                    "used_threshold": used,
                    "original45_threshold": old_thr,
                    "calibrated49_threshold": cal_thr,
                    "calibrated_differs_from_original": differs,
                }
                if both + lost != d_tp or both + added != dt_tp:
                    raise AssertionError("Four-cell closure failed")
                if common_hit != base_both + common_rescued - common_lost:
                    raise AssertionError("Common denominator closure failed")
                if dt_tp != base_dt + all_rescued - all_lost:
                    raise AssertionError("All mix transition closure failed")
                rows.append(row)
    return rows


def evaluate_first_time_49(variant, charts, sounds, models, baseline06_rows):
    chart = charts["7KA"]
    pcm = listening.render(chart, sounds, 57 * BAR)[BAR:]
    reference = {
        name: sorted({(t - BAR) * 1000 / RATE for t, f, _ in chart
                      if sample_family(f) == name})
        for name in NAMES
    }
    baseline = {}
    for row in baseline06_rows:
        if row["track"] == "FirstTime7KA" and row["method"] == "mixed":
            baseline[(row["family"], int(row["tolerance_ms"]))] = row
    ordered_models = {mid: models[mid] for mid in MODEL_IDS}
    scored = list(groove_eval.score(
        "FirstTime7KA", pcm, RATE, reference, ordered_models))
    rows = []
    for row in scored:
        mid = row["method"]
        item = {
            "threshold_variant": variant,
            "model_id": mid,
            "training_group": dc.TRAINING_GROUP[mid],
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
        rows.append(item)
    return rows


def validate_first_time_49(rows, baseline06_rows, original45_first_time):
    if len(rows) != len(VARIANTS) * 42:
        raise ValueError("Bad FirstTime 7KA grid size")
    keys = {(r["threshold_variant"], r["model_id"], r["family"],
             int(r["tolerance_ms"])) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate FirstTime 7KA key")
    for row in rows:
        for field in ("reference", "predicted", "hits", "false_positive"):
            if int(row[field]) < 0:
                raise ValueError("Negative FirstTime count")
        if int(row["hits"]) + int(row["false_positive"]) != int(row["predicted"]):
            raise ValueError("FirstTime predicted closure failed")
        if int(row["hits"]) > int(row["reference"]):
            raise ValueError("FirstTime hits closure failed")
        ref = int(row["reference"])
        pred = int(row["predicted"])
        expected = ("" if ref + pred == 0
                    else round(2 * int(row["hits"]) / (ref + pred), 6))
        if expected == "":
            if row["f1"] != "":
                raise ValueError("FirstTime blank F1 differs")
        elif row["f1"] == "" or abs(float(row["f1"]) - expected) > 1e-12:
            raise ValueError("FirstTime F1 differs")
    base06 = {}
    for row in baseline06_rows:
        if row["track"] == "FirstTime7KA" and row["method"] == "mixed":
            base06[(row["family"], int(row["tolerance_ms"]))] = row
    for variant in VARIANTS:
        selected = [r for r in rows if r["threshold_variant"] == variant]
        if len(selected) != 42:
            raise ValueError("Bad FirstTime variant row count")
        for mid in MODEL_IDS:
            rows_mid = [r for r in selected if r["model_id"] == mid]
            if len(rows_mid) != 14:
                raise ValueError("Bad FirstTime model row count")
        for fam in dc.TONAL_FAMILIES:
            for tol in (25, 50):
                vals = {(int(r["reference"]), int(r["predicted"]),
                         int(r["hits"]), int(r["false_positive"]), str(r["f1"]))
                        for r in selected
                        if r["family"] == fam and int(r["tolerance_ms"]) == tol}
                if len(vals) != 1:
                    raise ValueError("FirstTime melody row changed across models/variants")
                ref = base06[(fam, tol)]
                show = next(iter(vals))
                if show != (int(ref["reference"]), int(ref["predicted"]),
                            int(ref["hits"]), int(ref["false_positive"]),
                            str(ref["f1"])):
                    raise ValueError("FirstTime melody row differs from Study 06")
    orig_rows = [r for r in rows if r["threshold_variant"] == VARIANT_ORIGINAL]
    if len(orig_rows) != 42 or len(original45_first_time) != 42:
        raise ValueError("Bad Study 45 FirstTime rows")
    for ours, base in zip(orig_rows, original45_first_time, strict=True):
        for field in dc.FIRST_TIME_FIELDS:
            if str(ours[field]) != str(base[field]):
                raise ValueError(
                    f"Study 45 FirstTime restoration differs: "
                    f"{ours['model_id']} {ours['family']} {field} {ours[field]} {base[field]}")
    mixed = [r for r in orig_rows if r["model_id"] == "mixed06"]
    if len(mixed) != 14 or any(int(r["baseline06_match"]) != 1 for r in mixed):
        raise ValueError("Original mixed06 FirstTime regression failed")
    return True


def validate_snapshot_49(rows, old_thresholds, calibrated_thresholds,
                         baseline_snapshot_rows=None):
    if len(rows) != len(VARIANTS) * len(MODEL_IDS) * len(SEGMENT_LABELS) * len(FAMILY_SCOPES):
        raise ValueError("Bad Study 49 snapshot row count")
    if rows and tuple(rows[0]) != tuple(SNAPSHOT_FIELDS):
        # in-memory dicts may have insertion order; verify keys exist
        pass
    expected = {
        (variant, mid, sid, fam)
        for variant in VARIANTS for mid in MODEL_IDS
        for sid in SEGMENT_LABELS for fam in FAMILY_SCOPES
    }
    by_key = {}
    for row in rows:
        key = (row["threshold_variant"], row["model_id"],
               row["segment_id"], row["family"])
        if key in by_key or key not in expected:
            raise ValueError(f"Bad/duplicate snapshot key: {key}")
        by_key[key] = row
        if int(row["tolerance_ms"]) != TOLERANCE_MS:
            raise ValueError("Unexpected tolerance")
        if row["training_group"] != dc.TRAINING_GROUP[row["model_id"]]:
            raise ValueError("Training group differs")
        if abs(float(row["penalty_coefficient"])
               - float(dc.MODEL_BY_ID[row["model_id"]]["penalty_coefficient"])) > 1e-12:
            raise ValueError("Penalty coefficient differs")
        if row["delta_mode"] != dc.MODEL_BY_ID[row["model_id"]]["delta_mode"]:
            raise ValueError("Delta mode differs")
        ref = int(row["reference"])
        d_pred, d_tp, d_fp, d_fn = (int(row[k]) for k in (
            "d_predicted", "d_tp", "d_fp", "d_fn"))
        dt_pred, dt_tp, dt_fp, dt_fn = (int(row[k]) for k in (
            "dt_predicted", "dt_tp", "dt_fp", "dt_fn"))
        both, lost, added, neither = (int(row[k]) for k in (
            "both_hit", "lost", "added", "neither"))
        t_fp, t_co, overlap = (int(row[k]) for k in (
            "t_drum_false_positive", "t_coincidental_hits", "dt_t_hit_overlap"))
        if any(v < 0 for v in (ref, d_pred, d_tp, d_fp, d_fn, dt_pred, dt_tp,
                               dt_fp, dt_fn, both, lost, added, neither,
                               t_fp, t_co, overlap)):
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
        if common_hit > common or base_both > base_dt or base_dt > base_d:
            raise ValueError(f"Common/baseline containment: {key}")
        if dt_tp != base_dt + all_rescued - all_lost:
            raise ValueError(f"All mix change closure: {key}")
        if all_rescued > ref - base_dt or all_lost > base_dt:
            raise ValueError(f"All mix bounds: {key}")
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
        if base_dt > base_d:
            raise ValueError(f"Baseline DT hits exceed D hits: {key}")
        for prefix, tp, pred in (("d", d_tp, d_pred), ("dt", dt_tp, dt_pred)):
            for metric, num, den in (
                    ("precision", tp, pred), ("recall", tp, ref),
                    ("f1", 2 * tp, ref + pred)):
                field = f"{prefix}_{metric}"
                want = dc._ratio(num, den)
                if want == "":
                    if row[field] != "":
                        raise ValueError(f"{field} should be blank: {key}")
                elif row[field] == "" or abs(float(row[field]) - want) > 1e-12:
                    raise ValueError(f"{field} differs: {key}")
        mid = row["model_id"]
        fam = row["family"]
        if fam == "drums4":
            if any(row[field] != "" for field in (
                    "used_threshold", "original45_threshold",
                    "calibrated49_threshold", "calibrated_differs_from_original")):
                raise ValueError(f"drums4 threshold fields should be blank: {key}")
        else:
            j = NAMES.index(fam)
            old = float(old_thresholds[j])
            cal = float(calibrated_thresholds[mid][j])
            want_used = old if row["threshold_variant"] == VARIANT_ORIGINAL else cal
            if (abs(float(row["original45_threshold"]) - old) > 1e-12
                    or abs(float(row["calibrated49_threshold"]) - cal) > 1e-12
                    or abs(float(row["used_threshold"]) - want_used) > 1e-12
                    or int(row["calibrated_differs_from_original"]) != int(old != cal)):
                raise ValueError(f"Threshold metadata differs: {key}")
    if set(by_key) != expected:
        raise ValueError("Incomplete snapshot grid")
    additive = (
        "reference", "d_predicted", "d_tp", "d_fp", "d_fn",
        "dt_predicted", "dt_tp", "dt_fp", "dt_fn", "both_hit", "lost",
        "added", "neither", "t_drum_false_positive", "t_coincidental_hits",
        "dt_t_hit_overlap", "baseline06_d_tp", "baseline06_dt_tp",
        "common_denominator", "common_dt_hit", "common_baseline_dt_hit",
        "common_rescued", "common_lost", "all_rescued_vs_baseline06",
        "all_lost_vs_baseline06",
    )
    for variant in VARIANTS:
        for mid in MODEL_IDS:
            for fam in FAMILY_SCOPES:
                total = by_key[(variant, mid, TOTAL, fam)]
                parts = [by_key[(variant, mid, sid, fam)] for sid in SEGMENT_IDS]
                for field in additive:
                    if int(total[field]) != sum(int(r[field]) for r in parts):
                        raise ValueError(f"Segment total differs: {variant} {mid} {fam} {field}")
            for sid in SEGMENT_LABELS:
                micro = by_key[(variant, mid, sid, "drums4")]
                parts = [by_key[(variant, mid, sid, fam)] for fam in DRUM_FAMILIES]
                for field in additive:
                    if int(micro[field]) != sum(int(r[field]) for r in parts):
                        raise ValueError(f"Family micro differs: {variant} {mid} {sid} {field}")
    for variant in VARIANTS:
        base_mixed = by_key[(variant, "mixed06", TOTAL, "drums4")]
        if int(base_mixed["reference"]) != 544:
            raise ValueError("Test reference total differs from 544")
        if int(base_mixed["baseline06_d_tp"]) != 337 or int(base_mixed["baseline06_dt_tp"]) != 231:
            raise ValueError("Fixed Study 45 mixed06 baseline totals differ")
        if int(base_mixed["common_denominator"]) != 337:
            raise ValueError("Fixed common denominator differs from 337")
    for mid in MODEL_IDS:
        for sid in SEGMENT_LABELS:
            for fam in FAMILY_SCOPES:
                ref = by_key[(VARIANT_ORIGINAL, mid, sid, fam)]
                for variant in VARIANTS:
                    row = by_key[(variant, mid, sid, fam)]
                    for field in ("baseline06_d_tp", "baseline06_dt_tp",
                                  "common_denominator", "common_baseline_dt_hit"):
                        if int(row[field]) != int(ref[field]):
                            raise ValueError("Baseline fields vary across variants")
    # Baseline cells equal Study 45 mixed06 original D/DT hits.
    for sid in SEGMENT_LABELS:
        for fam in FAMILY_SCOPES:
            base45 = by_key[(VARIANT_ORIGINAL, "mixed06", sid, fam)]
            for variant in VARIANTS:
                for mid in MODEL_IDS:
                    row = by_key[(variant, mid, sid, fam)]
                    if (int(row["baseline06_d_tp"]) != int(base45["d_tp"])
                            or int(row["baseline06_dt_tp"]) != int(base45["dt_tp"])):
                        raise ValueError("Fixed baseline differs from Study 45 mixed06")
    if baseline_snapshot_rows is not None:
        base_map = {(r["model_id"], r["segment_id"], r["family"]): r
                    for r in baseline_snapshot_rows}
        for mid in MODEL_IDS:
            for sid in SEGMENT_LABELS:
                for fam in FAMILY_SCOPES:
                    ours = by_key[(VARIANT_ORIGINAL, mid, sid, fam)]
                    base = base_map[(mid, sid, fam)]
                    for field in dc.SNAPSHOT_FIELDS:
                        if str(ours[field]) != str(base[field]):
                            raise ValueError(
                                f"Study 45 snapshot restoration differs: "
                                f"{mid} {sid} {fam} {field} {ours[field]} {base[field]}")
        for sid in SEGMENT_LABELS:
            for fam in FAMILY_SCOPES:
                base45 = base_map[("mixed06", sid, fam)]
                for variant in VARIANTS:
                    for mid in MODEL_IDS:
                        row = by_key[(variant, mid, sid, fam)]
                        if (int(row["baseline06_d_tp"]) != int(base45["d_tp"])
                                or int(row["baseline06_dt_tp"]) != int(base45["dt_tp"])):
                            raise ValueError("Baseline differs from Study 45 snapshot")
    return True


def validate_restore_rows(rows_by_name, study45_raw):
    """Original-threshold raw rows must equal Study 45 rows field by field."""
    for name, fields, variant_key in (
            ("predictions.csv", dc.PREDICTION_FIELDS, "prediction_rows"),
            ("matched_events.csv", dc.MATCHED_FIELDS, "matched_rows"),
            ("reference_events.csv", dc.REFERENCE_EVENT_FIELDS, "reference_rows"),
            ("gates.csv", dc.GATE_FIELDS, "gate_rows"),
            ("mix_index_changes.csv", dc.MIX_INDEX_FIELDS, "mix_rows")):
        ours = [r for r in rows_by_name[variant_key]
                if r["threshold_variant"] == VARIANT_ORIGINAL]
        base = study45_raw[name]
        if len(ours) != len(base):
            raise ValueError(f"Study 45 {name} row count differs: {len(ours)} {len(base)}")
        for i, (a, b) in enumerate(zip(ours, base, strict=True)):
            for field in fields:
                if str(a[field]) != str(b[field]):
                    raise ValueError(
                        f"Study 45 {name} restoration differs at row {i} "
                        f"{field}: {a[field]} != {b[field]}")
    return True


# ---------------------------------------------------------------------------
# Calibration artifact validation, failures and model checks.


def validate_fold_artifacts(fold_data, fold_models, training_pairs):
    if len(training_pairs) != 16 or len(fold_data) != 3 or len(fold_models) != 9:
        raise ValueError("Bad fold artifact counts")
    for row in training_pairs:
        if row["pair_type"] == "synthetic":
            if int(row["seed"]) not in SYNTHETIC_SEEDS or int(row["rows"]) != 4000:
                raise ValueError("Training synthetic pair differs")
        else:
            if int(row["records_index"]) not in range(6) or int(row["rows"]) <= 0:
                raise ValueError("Training pair index/rows differ")
    if [(int(r["order_index"]), int(r["records_index"])) for r in training_pairs
            if r["pair_type"] == "train_X"] != [(i, i) for i in range(6)]:
        raise ValueError("Training X pair order/index differs")
    if [int(r["seed"]) for r in training_pairs if r["pair_type"] == "train_X"] != [101 + i for i in range(6)]:
        raise ValueError("Training X overlay seeds differ")
    total_full_rows = sum(int(r["rows"]) for r in training_pairs)
    if total_full_rows != 47596:
        raise ValueError("Full training rows differ from 47596")
    by_fold = {int(r["fold_index"]): r for r in fold_data}
    if set(by_fold) != {0, 1, 2}:
        raise ValueError("Fold indices differ")
    for fold_index, drummer in enumerate(FOLD_DRUMMERS):
        row = by_fold[fold_index]
        if row["held_out_drummer"] != drummer:
            raise ValueError("Held-out drummer order differs")
        for field in ("held_out_record_ids", "train_record_ids"):
            ids = str(row[field]).split(";")
            if any(not item or item.split("/")[0] not in FOLD_DRUMMERS for item in ids):
                raise ValueError(f"Bad record ids in {field}")
        held_ids = set(str(row["held_out_record_ids"]).split(";"))
        train_ids = set(str(row["train_record_ids"]).split(";"))
        if len(held_ids) != 2 or len(train_ids) != 4 or held_ids & train_ids:
            raise ValueError("Fold segment isolation differs")
        if any(item.split("/")[0] != drummer for item in held_ids):
            raise ValueError("Held-out drummer mismatch in ids")
        if any(item.split("/")[0] == drummer for item in train_ids):
            raise ValueError("Held-out drummer leaked into train ids")
        train_idx = [int(x) for x in str(row["train_record_indices"]).split(";")]
        held_idx = [int(x) for x in str(row["held_out_record_indices"]).split(";")]
        if sorted(train_idx + held_idx) != list(range(6)):
            raise ValueError("Original record indices not partitioned")
        train_seeds = [int(x) for x in str(row["train_overlay_seeds"]).split(";")]
        held_seeds = [int(x) for x in str(row["held_out_overlay_seeds"]).split(";")]
        if sorted(train_seeds + held_seeds) != list(range(101, 107)):
            raise ValueError("Original overlay seeds not partitioned")
        if int(row["synthetic_rows"]) != 16000 or row["synthetic_seeds"] != "11;12;13;14":
            raise ValueError("Synthetic pairs not retained")
        if int(row["full_rows"]) != 47596:
            raise ValueError("Full rows differ")
        if int(row["full_rows"]) != int(row["train_rows"]) + int(row["heldout_rows_total"]):
            raise ValueError("Fold row deduction does not close")
        if int(row["heldout_d_rows"]) != int(row["heldout_x_rows"]):
            raise ValueError("Held-out D/X rows differ")
        if int(row["train_rows"]) != 16000 + 2 * int(row["remaining_d_rows"]):
            raise ValueError("Fold train rows differ from remaining D/X + synth")
        if int(row["d_pairs"]) != 4 or int(row["x_pairs"]) != 4:
            raise ValueError("Fold pair count differs from remaining drummers")
        for mode in ("aligned", "mismatch"):
            full_rows = int(row[f"full_delta_rows_{mode}"])
            held_rows = int(row[f"heldout_delta_rows_{mode}"])
            rem_rows = int(row[f"remaining_delta_rows_{mode}"])
            if full_rows != 15798 or full_rows != held_rows + rem_rows:
                raise ValueError("Delta row deduction does not close")
            if rem_rows != int(row["remaining_d_rows"]) or held_rows != int(row["heldout_d_rows"]):
                raise ValueError("Delta rows differ from segment frames")
            if float(row[f"penalty_gram_deduction_max_abs_diff_{mode}"]) > 1e-6:
                raise ValueError("Penalty Gram deduction exceeds tolerance")
        if int(row["mismatch_within_segment"]) != 1:
            raise ValueError("Fold mismatch roll crossed segment")
    fold_keys = {(int(r["fold_index"]), r["model_id"]) for r in fold_models}
    if fold_keys != {(i, mid) for i in range(3) for mid in MODEL_IDS}:
        raise ValueError("Fold model keys differ")
    for row in fold_models:
        fi = int(row["fold_index"])
        fold = by_fold[fi]
        if row["held_out_drummer"] != fold["held_out_drummer"]:
            raise ValueError("Fold model drummer differs")
        if row["train_record_ids"] != fold["train_record_ids"]:
            raise ValueError("Fold model train ids differ")
        if int(row["train_rows"]) != int(fold["train_rows"]):
            raise ValueError("Fold model train rows differ")
        if int(row["synthetic_pairs"]) != 4 or int(row["d_pairs"]) != 4 or int(row["x_pairs"]) != 4:
            raise ValueError("Fold model pair counts differ")
        if row["synthetic_seeds"] != "11;12;13;14":
            raise ValueError("Fold model synthetic seeds differ")
        if float(row["normal_equation_max_abs_residual"]) > 1e-6:
            raise ValueError("Fold model residual too large")
        if int(row["zero_penalty_equals_fold_mixed06"]) != 1:
            raise ValueError("Fold zero penalty restoration failed")
        if int(row["melody_columns_equal_fold_mixed06"]) != 1:
            raise ValueError("Fold melody columns changed")
        if int(row["penalty_gram_remaining_only"]) != 1 or int(fold["mismatch_within_segment"]) != 1:
            raise ValueError("Fold penalty isolation flag failed")
        if int(row["center_differs_from_study45"]) != 1 or int(row["bias_differs_from_study45"]) != 1:
            raise ValueError("Fold center/bias unexpectedly equal full Study 45")
    # Melody hashes agree across three models within each fold (same W0 melody).
    for fi in range(3):
        rows = [r for r in fold_models if int(r["fold_index"]) == fi]
        if len({r["weights_melody_sha256"] for r in rows}) != 1:
            raise ValueError("Fold melody weights differ across penalty modes")
    return True


def validate_calibration_artifacts(score_rows, fold_grid, grid, selected, contrast):
    if len(score_rows) != 18 or len(fold_grid) != 3600 or len(grid) != 1200 or len(selected) != 12 or len(contrast) != 12:
        raise ValueError("Bad calibration artifact row counts")
    expected_scores = {
        (fi, mid, idx)
        for fi in range(3) for mid in MODEL_IDS
        for idx in (2 * fi, 2 * fi + 1)
    }
    if {(int(r["fold_index"]), r["model_id"], int(r["records_index"])) for r in score_rows} != expected_scores:
        raise ValueError("Calibration score keys differ")
    for row in score_rows:
        if row["seed_source"] != "train_pair_seed_101_plus_records_index":
            raise ValueError("Calibration seed source differs")
        if int(row["overlay_seed"]) != 101 + int(row["records_index"]):
            raise ValueError("Calibration overlay seed differs from 101+i")
        if row["reference_source"] != "original_midi_notes":
            raise ValueError("Calibration reference source differs")
        if int(row["reference_total"]) != sum(int(row[f"reference_{fam}"]) for fam in DRUM_FAMILIES):
            raise ValueError("Calibration reference total differs")
    keyed_fold_grid = {}
    for row in fold_grid:
        key = (int(row["fold_index"]), row["model_id"], row["family"],
               int(row["threshold_index"]))
        if key in keyed_fold_grid:
            raise ValueError("Duplicate fold grid key")
        keyed_fold_grid[key] = row
        threshold = float(f"{int(row['threshold_index']) / 100:.2f}")
        if abs(float(row["threshold"]) - threshold) > 1e-12:
            raise ValueError("Fold grid threshold coordinate differs")
        exp = metrics_from_counts(row["tp"], row["predicted"], row["reference"])
        for field in ("fp", "fn", "f1_exact_num", "f1_exact_den",
                      "reference_empty", "denominator_empty"):
            if str(row[field]) != str(exp[field]):
                raise ValueError(f"Fold grid metric differs: {field}")
        for field in ("precision", "recall", "f1"):
            if str(row[field]) != str(exp[field]):
                raise ValueError(f"Fold grid ratio differs: {field}")
        if int(row["tp"]) + int(row["fp"]) != int(row["predicted"]):
            raise ValueError("Fold grid closure failed")
        if int(row["tp"]) + int(row["fn"]) != int(row["reference"]):
            raise ValueError("Fold grid reference closure failed")
    if len(keyed_fold_grid) != 3600:
        raise ValueError("Incomplete fold grid")
    # Model/family reference counts from calibration scores sum by fold.
    ref_by_fold_model_family = defaultdict(int)
    for row in score_rows:
        for fam in DRUM_FAMILIES:
            ref_by_fold_model_family[(int(row["fold_index"]), row["model_id"], fam)] += int(row[f"reference_{fam}"])
    keyed_grid = {}
    for row in grid:
        key = (row["model_id"], row["family"], int(row["threshold_index"]))
        if key in keyed_grid:
            raise ValueError("Duplicate pooled grid key")
        keyed_grid[key] = row
        fi_ref = ref_by_fold_model_family
        if int(row["reference"]) != sum(
                ref_by_fold_model_family[(fi, row["model_id"], row["family"])]
                for fi in range(3)):
            raise ValueError("Pooled reference count differs from scores")
        parts = [keyed_fold_grid[(fi, row["model_id"], row["family"],
                                  int(row["threshold_index"]))] for fi in range(3)]
        for field in ("reference", "predicted", "tp", "fp", "fn"):
            if int(row[field]) != sum(int(p[field]) for p in parts):
                raise ValueError(f"Pooled grid does not sum folds: {field}")
        exp = metrics_from_counts(row["tp"], row["predicted"], row["reference"])
        for field in ("fp", "fn", "precision", "recall", "f1",
                      "f1_exact_num", "f1_exact_den", "reference_empty",
                      "denominator_empty"):
            if str(row[field]) != str(exp[field]):
                raise ValueError(f"Pooled grid metric differs: {field}")
        if int(row["eligible_for_selection"]) != int(int(row["reference"]) > 0):
            raise ValueError("Pooled grid eligibility flag differs")
    if len(keyed_grid) != 1200:
        raise ValueError("Incomplete pooled grid")
    selected_by = {}
    for row in selected:
        key = (row["model_id"], row["family"])
        if key in selected_by or row["family"] not in DRUM_FAMILIES:
            raise ValueError("Duplicate/bad selected key")
        selected_by[key] = row
        if row["tie_policy"] != TIE_POLICY or row["no_reference_policy"] != NO_REFERENCE_POLICY:
            raise ValueError("Selection policy differs")
        if int(row["fold_count"]) != 3 or int(row["segment_count"]) != 6:
            raise ValueError("Selection fold/segment count differs")
        chosen_index = int(row["calibrated_threshold_index"])
        grid_row = keyed_grid[(row["model_id"], row["family"], chosen_index)]
        for field in ("reference", "predicted", "tp", "fp", "fn",
                      "precision", "recall", "f1", "f1_exact_num",
                      "f1_exact_den", "reference_empty"):
            if str(row[field]) != str(grid_row[field]):
                raise ValueError(f"Selected metrics differ from grid: {field}")
        if int(row["reference"]) == 0:
            if row["selection_status"] != "kept_old_no_reference":
                raise ValueError("No-reference selection did not keep old threshold")
            if float(row["calibrated_threshold"]) != float(row["old_threshold"]):
                raise ValueError("No-reference calibrated threshold changed")
            if int(row["tie_count"]) != 0 or row["tied_thresholds"] != "":
                raise ValueError("No-reference tie fields should be empty")
        else:
            if row["selection_status"] != "selected_exact_micro_f1":
                raise ValueError("Unexpected selection status")
            best_num = int(row["f1_exact_num"])
            best_den = int(row["f1_exact_den"])
            candidate_indices = []
            for ti in GRID_INDICES:
                cand = keyed_grid[(row["model_id"], row["family"], ti)]
                if 2 * int(cand["tp"]) * best_den == best_num * (int(cand["reference"]) + int(cand["predicted"])):
                    candidate_indices.append(ti)
            if int(row["tie_count"]) != len(candidate_indices):
                raise ValueError("Tie count differs")
            if chosen_index != max(candidate_indices):
                raise ValueError("Tie policy did not choose largest threshold")
            if row["tied_thresholds"] != ";".join(
                    f"{GRID_THRESHOLDS[ti - 1]:.2f}" for ti in candidate_indices):
                raise ValueError("Tied thresholds string differs")
            if abs(float(row["calibrated_threshold"]) - GRID_THRESHOLDS[chosen_index - 1]) > 1e-12:
                raise ValueError("Calibrated threshold differs from grid")
        if int(row["threshold_changed"]) != int(float(row["old_threshold"]) != float(row["calibrated_threshold"])):
            raise ValueError("Threshold changed flag differs")
    if len(selected_by) != 12:
        raise ValueError("Incomplete selected thresholds")
    # Check the pooled grid selected/best flags match selected rows.
    for row in grid:
        sel = selected_by[(row["model_id"], row["family"])]
        if int(row["reference"]) == 0:
            want_sel = int(int(row["threshold_index"]) == int(sel["calibrated_threshold_index"]) if sel["calibrated_threshold_index"] != "" else 0)
            want_best = 0
        else:
            want_sel = int(int(row["threshold_index"]) == int(sel["calibrated_threshold_index"]))
            want_best = int(
                2 * int(row["tp"]) * int(sel["f1_exact_den"])
                == int(sel["f1_exact_num"]) * (int(row["reference"]) + int(row["predicted"])))
        if int(row["selected"]) != want_sel or int(row["best_exact_f1"]) != want_best:
            raise ValueError("Pooled grid selected/best flag differs")
    for row in contrast:
        key = (row["model_id"], row["family"])
        sel = selected_by[key]
        old_index = int(sel["old_threshold_index"]) if sel["old_threshold_index"] != "" else None
        if old_index is None:
            raise ValueError("Old threshold missing from grid")
        old_row = keyed_grid[(row["model_id"], row["family"], old_index)]
        for prefix, source in (("old", old_row), ("new", keyed_grid[
                (row["model_id"], row["family"], int(sel["calibrated_threshold_index"]))])):
            for field in ("reference", "predicted", "tp", "fp", "fn",
                          "precision", "recall", "f1"):
                if str(row[f"{prefix}_{field}"]) != str(source[field]):
                    raise ValueError(f"Calibration contrast {prefix}_{field} differs")
        if abs(float(row["delta_predicted"]) - (int(row["new_predicted"]) - int(row["old_predicted"]))) > 1e-12:
            raise ValueError("Contrast predicted delta differs")
        if abs(float(row["delta_tp"]) - (int(row["new_tp"]) - int(row["old_tp"]))) > 1e-12:
            raise ValueError("Contrast TP delta differs")
        if row["old_f1"] == "" or row["new_f1"] == "":
            if row["delta_f1"] != "":
                raise ValueError("Blank contrast F1 delta")
        elif abs(float(row["delta_f1"]) - (float(row["new_f1"]) - float(row["old_f1"]))) > 1e-12:
            raise ValueError("Contrast F1 delta differs")
    return True


def build_failure_rows_49(snapshot_rows, reference_rows):
    snap = {(r["threshold_variant"], r["model_id"], r["segment_id"], r["family"]): r
            for r in snapshot_rows}
    refs = defaultdict(list)
    for row in reference_rows:
        if row["threshold_variant"] == VARIANT_CALIBRATED:
            refs[(row["model_id"], row["segment_id"], row["family"])].append(row)
    seg_order = {sid: i for i, sid in enumerate(SEGMENT_IDS)}
    out = []

    def add_event(rule, mid, sid, fam, predicate, note):
        events = refs[(mid, sid, fam)]
        event = next((e for e in events if predicate(e)), None)
        if event is None:
            return False
        detail = snap[(VARIANT_CALIBRATED, mid, sid, fam)]
        out.append({
            "threshold_variant": VARIANT_CALIBRATED,
            "rule": rule, "model_id": mid,
            "training_group": dc.TRAINING_GROUP[mid],
            "segment_id": sid, "family": fam,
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
            "segment_family_reference": detail["reference"],
            "segment_family_baseline_d_tp": detail["baseline06_d_tp"],
            "segment_family_baseline_dt_tp": detail["baseline06_dt_tp"],
            "segment_family_current_d_tp": detail["d_tp"],
            "segment_family_current_dt_tp": detail["dt_tp"],
            "segment_family_common_lost": detail["common_lost"],
            "segment_family_common_rescued": detail["common_rescued"],
            "note": note,
        })
        return True

    def worst_cell(mid, fam, predicate):
        counts = []
        for sid in SEGMENT_IDS:
            count = sum(1 for e in refs[(mid, sid, fam)] if predicate(e))
            counts.append((count, sid))
        best = min(counts, key=lambda item: (-item[0], seg_order[item[1]]))
        return best

    for mid in MODEL_IDS:
        for fam in ("ch", "oh"):
            pred_common_lost = lambda e: bool(
                e["baseline_mixed06_d_hit"] and e["baseline_mixed06_dt_hit"]
                and not e["dt_hit"])
            count, sid = worst_cell(mid, fam, pred_common_lost)
            if count > 0:
                add_event(
                    "calibrated_common_lost_worst_hat_cell", mid, sid, fam,
                    pred_common_lost,
                    f"calibrated {mid} lost {count} fixed-baseline DT hits in {fam} cell")
            pred_own_lost = lambda e: bool(e["d_hit"] and not e["dt_hit"])
            count, sid = worst_cell(mid, fam, pred_own_lost)
            if count > 0:
                add_event(
                    "calibrated_own_lost_worst_hat_cell", mid, sid, fam,
                    pred_own_lost,
                    f"calibrated {mid} D->DT lost {count} {fam} references in cell")
            pred_dt_fn = lambda e: bool(not e["dt_hit"])
            count, sid = worst_cell(mid, fam, pred_dt_fn)
            if count > 0:
                add_event(
                    "calibrated_dt_fn_worst_hat_cell", mid, sid, fam,
                    pred_dt_fn,
                    f"calibrated {mid} missed {count} {fam} references in DT cell")
    if not any(row["family"] == "ch" for row in out):
        raise ValueError("No calibrated closed-hat failure example")
    if not any(row["family"] == "oh" for row in out):
        raise ValueError("No calibrated open-hat failure example")
    validate_failures_49(out, snapshot_rows, reference_rows)
    return out


def validate_failures_49(rows, snapshot_rows, reference_rows):
    if not rows:
        raise ValueError("No failure examples")
    snap = {(r["threshold_variant"], r["model_id"], r["segment_id"], r["family"]): r
            for r in snapshot_rows}
    refs = {(r["threshold_variant"], r["model_id"], r["segment_id"],
             r["family"], int(r["ref_index"])): r for r in reference_rows}
    rules = {
        "calibrated_common_lost_worst_hat_cell",
        "calibrated_own_lost_worst_hat_cell",
        "calibrated_dt_fn_worst_hat_cell",
    }
    for row in rows:
        if row["threshold_variant"] != VARIANT_CALIBRATED:
            raise ValueError("Failure row not calibrated")
        if row["rule"] not in rules or row["family"] not in ("ch", "oh"):
            raise ValueError("Unexpected hat failure rule/family")
        key = (row["threshold_variant"], row["model_id"], row["segment_id"],
               row["family"], int(row["ref_index"]))
        if key not in refs:
            raise ValueError("Failure reference missing")
        event = refs[key]
        if int(row["baseline_d_hit"]) != int(event["baseline_mixed06_d_hit"]):
            raise ValueError("Failure baseline D mismatch")
        if int(row["baseline_dt_hit"]) != int(event["baseline_mixed06_dt_hit"]):
            raise ValueError("Failure baseline DT mismatch")
        if int(row["current_d_hit"]) != int(event["d_hit"]):
            raise ValueError("Failure current D mismatch")
        if int(row["current_dt_hit"]) != int(event["dt_hit"]):
            raise ValueError("Failure current DT mismatch")
        if row["rule"] == "calibrated_common_lost_worst_hat_cell":
            if not (int(event["baseline_mixed06_d_hit"])
                    and int(event["baseline_mixed06_dt_hit"])
                    and not int(event["dt_hit"])):
                raise ValueError("Common-lost failure predicate differs")
        elif row["rule"] == "calibrated_own_lost_worst_hat_cell":
            if not (int(event["d_hit"]) and not int(event["dt_hit"])):
                raise ValueError("Own-lost failure predicate differs")
        else:
            if int(event["dt_hit"]):
                raise ValueError("Missed failure predicate differs")
        detail = snap[(row["threshold_variant"], row["model_id"],
                       row["segment_id"], row["family"])]
        for field_row, field_snap in (
                ("segment_family_reference", "reference"),
                ("segment_family_current_d_tp", "d_tp"),
                ("segment_family_current_dt_tp", "dt_tp"),
                ("segment_family_common_lost", "common_lost"),
                ("segment_family_common_rescued", "common_rescued")):
            if int(row[field_row]) != int(detail[field_snap]):
                raise ValueError("Failure cell count mismatch")
        for field_row, field_snap in (
                ("segment_family_baseline_d_tp", "baseline06_d_tp"),
                ("segment_family_baseline_dt_tp", "baseline06_dt_tp")):
            if int(row[field_row]) != int(detail[field_snap]):
                raise ValueError("Failure baseline cell count mismatch")
    if not any(row["family"] == "ch" for row in rows) or not any(row["family"] == "oh" for row in rows):
        raise ValueError("Hat failure family missing")
    return True


def _array_entries(model):
    return [
        ("names", model["names"]),
        ("center", model["center"]),
        ("bias", model["bias"]),
        ("weights", model["weights"]),
        ("weights_melody", model["weights"][:, :3]),
        ("weights_drums", model["weights"][:, 3:]),
        ("thresholds", model["thresholds"]),
        ("thresholds_melody", model["thresholds"][:3]),
        ("thresholds_drums", model["thresholds"][3:]),
    ]


def build_model_array_rows(calibrated, study45_by_dir):
    rows = []
    for mid in MODEL_IDS:
        actual = dict(_array_entries(calibrated[mid]))
        for name in ("names", "center", "bias", "weights", "weights_melody",
                     "weights_drums", "thresholds", "thresholds_melody",
                     "thresholds_drums"):
            arr = actual[name]
            row = {
                "model_id": mid, "array": name,
                "shape": "x".join(str(x) for x in arr.shape),
                "dtype": str(arr.dtype), "sha256": dc.array_sha256(arr),
            }
            for label, key in (
                    ("study45_build", "build"),
                    ("study45_recompute1", "recompute-1"),
                    ("study45_recompute2", "recompute-2")):
                ref = dict(_array_entries(study45_by_dir[key][mid]))[name]
                eq = int(np.array_equal(arr, ref))
                diff = (float(np.max(np.abs(arr.astype(float) - ref.astype(float))))
                        if name != "names" else "")
                row[f"equal_to_{label}"] = eq
                row[f"max_abs_diff_to_{label}"] = diff
            rows.append(row)
    return rows


def save_final_models(out, models):
    models_dir = Path(out) / "models"
    models_dir.mkdir(parents=True, exist_ok=False)
    loaded_models, metas = {}, []
    for mid in MODEL_IDS:
        source = models[mid]
        path = models_dir / f"{mid}.npz"
        np.savez(path, names=source["names"], center=source["center"],
                 bias=source["bias"], weights=source["weights"],
                 thresholds=source["thresholds"])
        loaded = dc.load_model_file(path, mid)
        if any(not np.array_equal(loaded["model"][key], source[key])
               for key in ("names", "center", "bias", "weights", "thresholds")):
            raise ValueError(f"Saved calibrated model differs after reload: {mid}")
        loaded_models[mid] = loaded["model"]
        metas.append({
            "model_id": mid, "path": path, "loaded": loaded,
        })
    return loaded_models, metas


def compare_outputs(dirs, project=PROJECT):
    dirs = [Path(d) for d in dirs]
    if len(dirs) < 2:
        raise ValueError("Need at least two output directories")
    for path in dirs:
        if not (path / "drum_calibration.csv").is_file():
            raise ValueError(f"Missing output CSV: {path}")
        if not (path / "raw" / "freeze_manifest.json").is_file():
            raise ValueError(f"Missing freeze manifest: {path}")
    same = True
    lines = []
    files = ["drum_calibration.csv"]
    raw_names = sorted({p.relative_to(d / "raw").as_posix()
                        for d in dirs for p in (d / "raw").glob("*.*")
                        if p.suffix in (".csv", ".json")})
    files.extend(f"raw/{name}" for name in raw_names)
    for relative in files:
        blobs = [(d / relative).read_bytes() for d in dirs]
        digest = sha256_bytes(blobs[0])
        ok = all(blob == blobs[0] for blob in blobs[1:])
        lines.append(
            f"file {relative} {len(blobs[0])} {digest} IDENTICAL={int(ok)}")
        same &= ok
    for mid in MODEL_IDS:
        arrays, blobs = [], []
        for d in dirs:
            path = d / "models" / f"{mid}.npz"
            if not path.is_file():
                raise ValueError(f"Missing model file: {path}")
            loaded = dc.load_model_file(path, mid)
            arrays.append(loaded["model"])
            blobs.append(path.read_bytes())
        same_array = all(
            all(np.array_equal(arrays[0][key], arrays[i][key])
                for key in ("names", "center", "bias", "weights", "thresholds"))
            for i in range(1, len(arrays)))
        same_bytes = all(blob == blobs[0] for blob in blobs[1:])
        lines.append(
            f"model {mid} sha256={sha256_bytes(blobs[0])} "
            f"arrays_equal={int(same_array)} bytes_equal={int(same_bytes)}")
        same &= same_array and same_bytes
    lines.append(f"RESULT={'IDENTICAL' if same else 'DIFFERENT'}")
    return same, lines


# ---------------------------------------------------------------------------
# Top-level build.


def _ordered(fields, rows):
    return [{key: row[key] for key in fields} for row in rows]


def _write_table(path, fields, rows):
    write_csv(path, _ordered(fields, rows))


def _file_entry(path):
    raw = Path(path).read_bytes()
    return {"bytes": len(raw), "sha256": sha256_bytes(raw)}


def _thresholds_text(values):
    return ";".join(str(float(item)) for item in values)


def run(root, archive, out, snapshot=None, project=PROJECT):
    project = Path(project)
    out = Path(out)
    dc.ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        snapshot = Path(snapshot)
        dc.ensure_new_path(snapshot, "snapshot", protected=())
    original, mixed_local, _sources = dc.load_frozen_sources(project)
    baseline06_rows = dc.load_study06_baseline(project)
    evidence41 = dlc.load_study41_evidence(project)
    study45 = load_study45_assets(project)
    original_thresholds = np.array(original["thresholds"], copy=True)
    for mid in MODEL_IDS:
        if not np.array_equal(study45["models"][mid]["thresholds"], original_thresholds):
            raise ValueError(f"Study 45 model thresholds differ from original: {mid}")
    if not np.array_equal(mixed_local["thresholds"], original_thresholds):
        raise ValueError("09 mixed local thresholds differ from original")
    records = groove_eval.verify(root)
    charts, sounds = listening.load_archive(Path(archive))
    built = dc.build_training_pairs(root, records, charts, sounds)
    # Verify reused training pairs exactly match Study 45's frozen table.
    training_pair_rows = [dict(row) for row in built["pair_rows"]]
    raw_pair_bytes = io.StringIO()
    writer = csv.DictWriter(
        raw_pair_bytes, fieldnames=list(TRAINING_PAIR_FIELDS),
        lineterminator="\n")
    writer.writeheader()
    writer.writerows(_ordered(TRAINING_PAIR_FIELDS, training_pair_rows))
    # Match reproduce.write_csv BOM formatting for the digest check.
    pair_payload = ("\ufeff" + raw_pair_bytes.getvalue().lstrip("\ufeff")).encode("utf-8")
    if sha256_bytes(pair_payload) != STUDY45_RAW_SHA256["training_pairs.csv"]:
        raise ValueError("Rebuilt training pairs differ from Study 45 raw table")
    specs = built["specs"]
    if [index for index, _ in specs] != [0, 1, 2, 3, 4, 5]:
        raise ValueError("Original training records indices differ")
    midi_refs = {}
    for index, row in specs:
        ref = groove_eval.references(Path(root) / row["midi_filename"])
        if tuple(sorted(ref)) != tuple(sorted(DRUM_FAMILIES)):
            raise ValueError("Unexpected original MIDI reference families")
        frames = len(built["xpairs"][index][0])
        for fam in DRUM_FAMILIES:
            for time_ms in ref[fam]:
                frame = round(float(time_ms) / 10)
                if not 0 <= frame < frames:
                    raise ValueError(f"MIDI reference outside training feature range: {row['id']} {fam}")
        midi_refs[index] = {fam: list(ref[fam]) for fam in DRUM_FAMILIES}
    full_delta = {}
    for mode in ("aligned", "mismatch"):
        delta, meta = dc.build_delta(
            built["dpairs"], built["xpairs"], specs, mode,
            ROLL_FRAMES if mode == "mismatch" else 0)
        full_delta[mode] = {
            "delta": delta, "meta": meta,
            "rows": int(len(delta)),
            "sumsq": float(np.sum(delta * delta)),
            "sha256": dr.pcm_sha256(delta),
        }
    # Precompute segment block lengths in full delta order for exact deduction checks.
    segment_lengths = [min(len(dp[0]), len(xp[0]))
                       for dp, xp in zip(built["dpairs"], built["xpairs"])]
    offsets = np.cumsum([0, *segment_lengths]).tolist()
    fold_data_rows, fold_model_partial, calibration_score_rows = [], [], []
    fold_counts = defaultdict(lambda: defaultdict(lambda: {
        "reference": 0, "predicted": 0, "tp": 0}))
    heldout_scores = {}
    for fold_index, drummer in enumerate(FOLD_DRUMMERS):
        selection = fold_selection(
            built["specs"], built["dpairs"], built["xpairs"], drummer)
        if any(row["id"].split("/")[0] == drummer
               for _, row in selection["remaining_specs"]):
            raise AssertionError("Held-out drummer entered remaining fit specs")
        fit = fit_fold_models(
            built["synth"], selection["remaining_dpairs"],
            selection["remaining_xpairs"], selection["remaining_specs"],
            original_thresholds)
        if fit["rows"]["total"] != int(
                sum(len(pair[0]) for pair in built["synth"])
                + sum(len(pair[0]) for pair in selection["remaining_dpairs"])
                + sum(len(pair[0]) for pair in selection["remaining_xpairs"])):
            raise AssertionError("Fold row count differs")
        # Verify fold deltas are exactly the remaining blocks of the full delta.
        held_slot_rows = {mode_: [] for mode_ in ("aligned", "mismatch")}
        held_delta_chunks = {mode_: [] for mode_ in ("aligned", "mismatch")}
        remaining_chunks = {mode_: [] for mode_ in ("aligned", "mismatch")}
        for mode in ("aligned", "mismatch"):
            delta_fold = fit["deltas"][mode]
            if len(delta_fold) != fit["rows"][f"delta_{mode}"]:
                raise AssertionError("Fold delta length differs")
            for i, (index, row) in enumerate(specs):
                block = full_delta[mode]["delta"][offsets[i]:offsets[i + 1]]
                if row["id"].split("/")[0] == drummer:
                    held_delta_chunks[mode].append(block)
                    held_slot_rows[mode].append(len(block))
                else:
                    remaining_chunks[mode].append(block)
            if not np.array_equal(delta_fold, np.vstack(remaining_chunks[mode])):
                raise AssertionError(f"Fold delta differs from remaining full blocks: {mode}")
            gram = fit["grams"][mode]
            held_delta = np.vstack(held_delta_chunks[mode])
            held_gram = held_delta.T @ held_delta
            gram_diff = float(np.max(np.abs(
                gram - (full_delta[mode]["delta"].T @ full_delta[mode]["delta"] - held_gram))))
            if gram_diff > 1e-6:
                raise AssertionError(f"Penalty Gram deduction differs: {mode} {gram_diff}")
            full_delta[mode].setdefault("fold_gram_diff", {})[fold_index] = gram_diff
        held_delta_meta = {
            "aligned": [item for item in fit["meta_aligned"]],
            "mismatch": [item for item in fit["meta_mismatch"]],
        }
        if any(str(item["segment_id"]).split("/")[0] == drummer
               for item in held_delta_meta["aligned"] + held_delta_meta["mismatch"]):
            raise AssertionError("Held-out drummer entered fold penalty")
        held_ids = [row["id"] for _, row in selection["held_specs"]]
        held_indices = selection["held_indices"]
        rem_ids = [row["id"] for _, row in selection["remaining_specs"]]
        rem_indices = selection["remaining_indices"]
        if sorted(held_indices) != sorted(selection["held_indices"]) or any(
                str(specs[i][1]["id"]) not in rem_ids for i in rem_indices):
            raise AssertionError("Fold selection index mismatch")
        for k, (h_index, h_row) in enumerate(selection["held_specs"]):
            xpair = built["xpairs"][h_index]
            x_features = xpair[0]
            for mid in MODEL_IDS:
                model = fit["models"][mid]
                scores = dlc.score_features(x_features, model)
                heldout_scores.setdefault((fold_index, mid), []).append(scores)
                counts_by_family = {}
                for fam in DRUM_FAMILIES:
                    j = NAMES.index(fam)
                    counts = family_grid_counts(
                        x_features, scores[:, j], midi_refs[h_index][fam])
                    counts_by_family[fam] = counts
                    for item in counts:
                        acc = fold_counts[(fold_index, mid, fam)][int(item["threshold_index"])]
                        acc["reference"] += int(item["reference"])
                        acc["predicted"] += int(item["predicted"])
                        acc["tp"] += int(item["tp"])
                calibration_score_rows.append({
                    "fold_index": fold_index,
                    "held_out_drummer": drummer,
                    "model_id": mid,
                    "training_group": dc.TRAINING_GROUP[mid],
                    "records_index": int(h_index),
                    "segment_id": h_row["id"],
                    "overlay_seed": 101 + int(h_index),
                    "seed_source": "train_pair_seed_101_plus_records_index",
                    "frames": int(len(x_features)),
                    "feature_sha256": dr.pcm_sha256(x_features),
                    "scores_all7_sha256": dr.pcm_sha256(scores),
                    "scores_drums4_sha256": dr.pcm_sha256(scores[:, 3:]),
                    "score_kick_sha256": dr.pcm_sha256(scores[:, NAMES.index("kick")]),
                    "score_snare_sha256": dr.pcm_sha256(scores[:, NAMES.index("snare")]),
                    "score_oh_sha256": dr.pcm_sha256(scores[:, NAMES.index("oh")]),
                    "score_ch_sha256": dr.pcm_sha256(scores[:, NAMES.index("ch")]),
                    "reference_kick": len(midi_refs[h_index]["kick"]),
                    "reference_snare": len(midi_refs[h_index]["snare"]),
                    "reference_oh": len(midi_refs[h_index]["oh"]),
                    "reference_ch": len(midi_refs[h_index]["ch"]),
                    "reference_total": sum(len(midi_refs[h_index][fam]) for fam in DRUM_FAMILIES),
                    "reference_source": "original_midi_notes",
                })
        # Fold data row: full vs remaining deduction, both penalty modes.
        full_synth = sum(len(pair[0]) for pair in built["synth"])
        held_d_rows = sum(len(pair[0]) for pair in selection["held_dpairs"])
        held_x_rows = sum(len(pair[0]) for pair in selection["held_xpairs"])
        rem_d_rows = sum(len(pair[0]) for pair in selection["remaining_dpairs"])
        rem_x_rows = sum(len(pair[0]) for pair in selection["remaining_xpairs"])
        row = {
            "fold_index": fold_index, "held_out_drummer": drummer,
            "held_out_record_ids": ";".join(held_ids),
            "held_out_record_indices": ";".join(str(i) for i in sorted(held_indices)),
            "held_out_overlay_seeds": ";".join(str(101 + i) for i in sorted(held_indices)),
            "train_record_ids": ";".join(rem_ids),
            "train_record_indices": ";".join(str(i) for i in rem_indices),
            "train_overlay_seeds": ";".join(str(101 + i) for i in rem_indices),
            "synthetic_seeds": ";".join(str(s) for s in SYNTHETIC_SEEDS),
            "synthetic_rows": full_synth,
            "full_rows": full_synth + held_d_rows + held_x_rows + rem_d_rows + rem_x_rows,
            "heldout_d_rows": held_d_rows, "heldout_x_rows": held_x_rows,
            "heldout_rows_total": held_d_rows + held_x_rows,
            "train_rows": fit["rows"]["total"],
            "remaining_d_rows": rem_d_rows, "remaining_x_rows": rem_x_rows,
            "d_pairs": len(selection["remaining_dpairs"]),
            "x_pairs": len(selection["remaining_xpairs"]),
        }
        for mode in ("aligned", "mismatch"):
            held_delta = np.vstack(held_delta_chunks[mode])
            remaining_delta = fit["deltas"][mode]
            row[f"full_delta_rows_{mode}"] = full_delta[mode]["rows"]
            row[f"heldout_delta_rows_{mode}"] = int(len(held_delta))
            row[f"remaining_delta_rows_{mode}"] = int(len(remaining_delta))
            row[f"full_delta_sumsq_{mode}"] = full_delta[mode]["sumsq"]
            row[f"heldout_delta_sumsq_{mode}"] = float(np.sum(held_delta * held_delta))
            row[f"remaining_delta_sumsq_{mode}"] = fit["rows"][f"delta_sumsq_{mode}"]
            row[f"full_delta_sha256_{mode}"] = full_delta[mode]["sha256"]
            row[f"heldout_delta_sha256_{mode}"] = dr.pcm_sha256(held_delta)
            row[f"remaining_delta_sha256_{mode}"] = dr.pcm_sha256(remaining_delta)
            row[f"penalty_gram_deduction_max_abs_diff_{mode}"] = full_delta[mode]["fold_gram_diff"][fold_index]
        row["mismatch_within_segment"] = int(all(
            int(item["within_segment"]) == 1 for item in fit["meta_mismatch"]))
        fold_data_rows.append(row)
        heldout_segment_ids = [row_["id"] for _, row_ in selection["held_specs"]]
        for mid in MODEL_IDS:
            W = fit["weights"][mid]
            stats = fit["stats"][mid]
            reference45 = study45["models"][mid]
            scores_concat = np.vstack(heldout_scores[(fold_index, mid)])
            fold_model_partial.append({
                "fold_index": fold_index, "held_out_drummer": drummer,
                "model_id": mid,
                "training_group": stats["training_group"],
                "penalty_coefficient": stats["penalty_coefficient"],
                "delta_mode": stats["delta_mode"],
                "roll_frames": stats["roll_frames"],
                "train_rows": fit["rows"]["total"],
                "synthetic_pairs": len(built["synth"]),
                "d_pairs": len(selection["remaining_dpairs"]),
                "x_pairs": len(selection["remaining_xpairs"]),
                "synthetic_seeds": ";".join(str(s) for s in SYNTHETIC_SEEDS),
                "train_record_ids": ";".join(rem_ids),
                "train_record_indices": ";".join(str(i) for i in rem_indices),
                "train_overlay_seeds": ";".join(str(101 + i) for i in rem_indices),
                "delta_rows": stats["delta_rows"],
                "delta_sumsq": stats["delta_sumsq"],
                "delta_sha256": stats["delta_sha256"],
                "center_sha256": dc.array_sha256(fit["center"]),
                "bias_sha256": dc.array_sha256(fit["bias"]),
                "weights_sha256": dc.array_sha256(W),
                "weights_melody_sha256": dc.array_sha256(W[:, :3]),
                "weights_drums_sha256": dc.array_sha256(W[:, 3:]),
                "center_differs_from_study45": int(
                    not np.array_equal(fit["center"], reference45["center"])),
                "bias_differs_from_study45": int(
                    not np.array_equal(fit["bias"], reference45["bias"])),
                "weights_drums_l2_diff_vs_study45": float(
                    np.linalg.norm(W[:, 3:] - reference45["weights"][:, 3:])),
                "training_sse": stats["training_sse"],
                "ridge_term_10_w2": stats["ridge_term_10_w2"],
                "consistency_penalty": stats["consistency_penalty"],
                "total_objective": stats["total_objective"],
                "aligned_penalty_at_weight": stats["aligned_penalty_at_weight"],
                "mismatch_penalty_at_weight": stats["mismatch_penalty_at_weight"],
                "normal_equation_max_abs_residual": stats["normal_equation_max_abs_residual"],
                "zero_penalty_equals_fold_mixed06": stats["zero_penalty_equals_fold_mixed06"],
                "melody_columns_equal_fold_mixed06": stats["melody_columns_equal_fold_mixed06"],
                "penalty_gram_remaining_only": 1,
                "heldout_segment_ids": ";".join(heldout_segment_ids),
                "heldout_scores_sha256": dr.pcm_sha256(scores_concat),
                "heldout_scores_drums4_sha256": dr.pcm_sha256(scores_concat[:, 3:]),
                "tail_diff_policy": "penalty_uses_common_prefix_only;fit_uses_all_rows",
            })
    fold_data_rows.sort(key=lambda r: int(r["fold_index"]))
    fold_model_rows = sorted(
        fold_model_partial,
        key=lambda r: (int(r["fold_index"]), MODEL_IDS.index(r["model_id"])))
    validate_fold_artifacts(fold_data_rows, fold_model_rows, training_pair_rows)
    # Fold grid rows and pooled selection.
    fold_grid_rows = []
    for fi in range(3):
        for mid in MODEL_IDS:
            for fam in DRUM_FAMILIES:
                for index in GRID_INDICES:
                    acc = fold_counts[(fi, mid, fam)][index]
                    counts = {
                        "threshold_index": index,
                        "threshold": GRID_THRESHOLDS[index - 1],
                        "reference": acc["reference"],
                        "predicted": acc["predicted"], "tp": acc["tp"],
                    }
                    row = _grid_row(mid, fam, counts, {
                        "fold_index": fi,
                        "held_out_drummer": FOLD_DRUMMERS[fi]})
                    fold_grid_rows.append(row)
    pooled_counts = {}
    for mid in MODEL_IDS:
        for fam in DRUM_FAMILIES:
            pooled = []
            for index in GRID_INDICES:
                parts = [fold_counts[(fi, mid, fam)][index] for fi in range(3)]
                pooled.append({
                    "threshold_index": index,
                    "threshold": GRID_THRESHOLDS[index - 1],
                    "reference": sum(p["reference"] for p in parts),
                    "predicted": sum(p["predicted"] for p in parts),
                    "tp": sum(p["tp"] for p in parts),
                })
            if len({p["reference"] for p in pooled}) != 1:
                raise ValueError("Pooled references differ across grid")
            pooled_counts[(mid, fam)] = pooled
    selected_rows = []
    selected_by = {}
    grid_rows = []
    for mid in MODEL_IDS:
        spec = dc.MODEL_BY_ID[mid]
        for fam in DRUM_FAMILIES:
            j = NAMES.index(fam)
            old_threshold = float(original_thresholds[j])
            selection = select_threshold(pooled_counts[(mid, fam)], old_threshold)
            selected_by[(mid, fam)] = selection
            selected_rows.append({
                "model_id": mid, "training_group": dc.TRAINING_GROUP[mid],
                "family": fam, "old_threshold": old_threshold,
                "old_threshold_index": ("" if selection["old_threshold_index"] is None
                                        else int(selection["old_threshold_index"])),
                "calibrated_threshold": float(selection["threshold"]),
                "calibrated_threshold_index": ("" if selection["threshold_index"] is None
                                               else int(selection["threshold_index"])),
                "threshold_changed": int(old_threshold != float(selection["threshold"])),
                "reference": selection["reference"],
                "predicted": selection["predicted"], "tp": selection["tp"],
                "fp": selection["fp"], "fn": selection["fn"],
                "precision": selection["precision"],
                "recall": selection["recall"], "f1": selection["f1"],
                "f1_exact_num": selection["f1_exact_num"],
                "f1_exact_den": selection["f1_exact_den"],
                "reference_empty": selection["reference_empty"],
                "selection_status": selection["selection_status"],
                "tie_count": selection["tie_count"],
                "tied_thresholds": selection["tied_thresholds"],
                "best_exact_f1": (
                    "" if selection["best_exact_num"] is None
                    else f"{selection['best_exact_num']}/{selection['best_exact_den']}"),
                "tie_policy": TIE_POLICY,
                "no_reference_policy": NO_REFERENCE_POLICY,
                "fold_count": 3, "segment_count": 6,
            })
            for item in pooled_counts[(mid, fam)]:
                row = _grid_row(mid, fam, item)
                eligible = int(item["reference"] > 0)
                row["eligible_for_selection"] = eligible
                chosen = selection["threshold_index"]
                row["selected"] = int(chosen is not None
                                      and int(item["threshold_index"]) == int(chosen))
                if eligible:
                    row["best_exact_f1"] = int(
                        2 * int(item["tp"]) * int(selection["f1_exact_den"])
                        == int(selection["f1_exact_num"])
                        * (int(item["reference"]) + int(item["predicted"])))
                else:
                    row["best_exact_f1"] = 0
                grid_rows.append(row)
    contrast_rows = []
    grid_index = {(r["model_id"], r["family"], int(r["threshold_index"])): r
                  for r in grid_rows}
    for sel in selected_rows:
        mid, fam = sel["model_id"], sel["family"]
        old_index = int(sel["old_threshold_index"])
        old_row = grid_index[(mid, fam, old_index)]
        new_index = int(sel["calibrated_threshold_index"])
        new_row = grid_index[(mid, fam, new_index)]
        row = {
            "model_id": mid, "training_group": dc.TRAINING_GROUP[mid],
            "family": fam, "old_threshold": sel["old_threshold"],
            "calibrated_threshold": sel["calibrated_threshold"],
        }
        for prefix, src in (("old", old_row), ("new", new_row)):
            for field in ("reference", "predicted", "tp", "fp", "fn",
                          "precision", "recall", "f1"):
                row[f"{prefix}_{field}"] = src[field]
        row["delta_predicted"] = int(row["new_predicted"]) - int(row["old_predicted"])
        row["delta_tp"] = int(row["new_tp"]) - int(row["old_tp"])
        row["delta_f1"] = (
            "" if row["old_f1"] == "" or row["new_f1"] == ""
            else float(row["new_f1"]) - float(row["old_f1"]))
        contrast_rows.append(row)
    validate_calibration_artifacts(
        calibration_score_rows, fold_grid_rows, grid_rows,
        selected_rows, contrast_rows)
    # Final models: fixed Study 45 full-training weights/center/bias; only
    # four drum thresholds replaced; melody thresholds untouched bitwise.
    calibrated_models = {}
    calibrated_thresholds = {}
    for mid in MODEL_IDS:
        src = study45["models"][mid]
        thresholds = np.array(src["thresholds"], copy=True)
        for j, fam in zip(DRUM_INDICES, DRUM_FAMILIES):
            thresholds[j] = float(selected_by[(mid, fam)]["threshold"])
        if not np.array_equal(thresholds[:3], src["thresholds"][:3]):
            raise AssertionError(f"Melody thresholds changed: {mid}")
        model = {
            "names": np.array(src["names"], copy=True),
            "center": np.array(src["center"], copy=True),
            "bias": np.array(src["bias"], copy=True),
            "weights": np.array(src["weights"], copy=True),
            "thresholds": thresholds,
        }
        for key in ("names", "center", "bias", "weights"):
            if not np.array_equal(model[key], src[key]):
                raise AssertionError(f"Study 45 weights/center/bias changed: {mid} {key}")
        calibrated_models[mid] = model
        calibrated_thresholds[mid] = thresholds
    # Create output only after all training/calibration computations succeeded.
    dc.ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    out.mkdir(parents=True, exist_ok=False)
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)
    frozen_calibrated, model_metas = save_final_models(out, calibrated_models)
    for meta in model_metas:
        loaded = meta["loaded"]
        meta["sha256_before"] = loaded["sha256"]
        meta["bytes"] = loaded["bytes"]
        meta["file"] = f"models/{meta['model_id']}.npz"
        if any(not np.array_equal(loaded["model"][key], calibrated_models[meta["model_id"]][key])
               for key in ("names", "center", "bias", "weights", "thresholds")):
            raise ValueError("Saved calibrated model differs from source")
    # Pre-test raw artifacts.
    _write_table(raw_dir / "training_pairs.csv", TRAINING_PAIR_FIELDS, training_pair_rows)
    _write_table(raw_dir / "fold_data.csv", FOLD_DATA_FIELDS, fold_data_rows)
    _write_table(raw_dir / "fold_models.csv", FOLD_MODEL_FIELDS, fold_model_rows)
    _write_table(raw_dir / "calibration_scores.csv", CALIBRATION_SCORE_FIELDS, calibration_score_rows)
    _write_table(raw_dir / "calibration_fold_grid.csv", CALIBRATION_FOLD_GRID_FIELDS, fold_grid_rows)
    _write_table(raw_dir / "calibration_grid.csv", CALIBRATION_GRID_FIELDS, grid_rows)
    _write_table(raw_dir / "calibration_selected.csv", CALIBRATION_SELECTED_FIELDS, selected_rows)
    _write_table(raw_dir / "calibration_contrast.csv", CALIBRATION_CONTRAST_FIELDS, contrast_rows)
    # Freeze manifest written before any Study 41 test recording is loaded.
    manifest = {
        "study": "49-drum-calibration",
        "frozen_before_test": True,
        "threshold_grid": {
            "start": 0.01, "stop": 1.0, "step": 0.01,
            "count": len(GRID_INDICES), "tie_policy": TIE_POLICY,
            "no_reference_policy": NO_REFERENCE_POLICY,
        },
        "fold_drummers": list(FOLD_DRUMMERS),
        "synthetic_seeds": list(SYNTHETIC_SEEDS),
        "overlay_seed_rule": "101+records_index",
        "roll_frames": ROLL_FRAMES,
        "penalty_coefficient": PENALTY_COEFFICIENT,
        "ridge_lambda": RIDGE_LAMBDA,
        "tolerance_ms": TOLERANCE_MS,
        "calibration_input_source": (
            "held_out_training_drummer_X_random_overlay_features;"
            "references_original_MIDI_notes"),
        "test_inputs_used_for_calibration": False,
        "folds": [
            {key: row[key] for key in (
                "fold_index", "held_out_drummer", "held_out_record_ids",
                "held_out_record_indices", "held_out_overlay_seeds",
                "train_record_ids", "train_record_indices",
                "train_overlay_seeds", "synthetic_seeds", "synthetic_rows",
                "full_rows", "heldout_rows_total", "train_rows",
                "remaining_delta_rows_aligned", "remaining_delta_rows_mismatch")}
            for row in fold_data_rows
        ],
        "fold_models": [
            {key: row[key] for key in (
                "fold_index", "held_out_drummer", "model_id", "training_group",
                "penalty_coefficient", "delta_mode", "delta_rows",
                "center_sha256", "bias_sha256", "weights_sha256",
                "heldout_scores_sha256")}
            for row in fold_model_rows
        ],
        "selected": [
            {key: row[key] for key in (
                "model_id", "family", "old_threshold",
                "calibrated_threshold", "calibrated_threshold_index",
                "selection_status", "reference", "predicted", "tp", "fp",
                "fn", "f1", "f1_exact_num", "f1_exact_den", "tie_count",
                "tied_thresholds")}
            for row in selected_rows
        ],
        "final_models": {
            mid: {
                "file": meta["file"], "bytes": meta["bytes"],
                "sha256": meta["sha256_before"],
                "weights_sha256": dc.array_sha256(frozen_calibrated[mid]["weights"]),
                "center_sha256": dc.array_sha256(frozen_calibrated[mid]["center"]),
                "bias_sha256": dc.array_sha256(frozen_calibrated[mid]["bias"]),
                "thresholds_sha256": dc.array_sha256(frozen_calibrated[mid]["thresholds"]),
                "melody_weights_sha256": dc.array_sha256(frozen_calibrated[mid]["weights"][:, :3]),
                "thresholds_melody_sha256": dc.array_sha256(frozen_calibrated[mid]["thresholds"][:3]),
                "thresholds": [float(x) for x in frozen_calibrated[mid]["thresholds"]],
                "weights_equal_study45": int(np.array_equal(
                    frozen_calibrated[mid]["weights"], study45["models"][mid]["weights"])),
                "center_equal_study45": int(np.array_equal(
                    frozen_calibrated[mid]["center"], study45["models"][mid]["center"])),
                "bias_equal_study45": int(np.array_equal(
                    frozen_calibrated[mid]["bias"], study45["models"][mid]["bias"])),
                "thresholds_melody_equal_original": int(np.array_equal(
                    frozen_calibrated[mid]["thresholds"][:3],
                    original_thresholds[:3])),
            }
            for mid, meta in zip(MODEL_IDS, model_metas)
        },
        "calibration_artifacts": {
            relative: _file_entry(raw_dir / relative)
            for relative in (
                "training_pairs.csv", "fold_data.csv", "fold_models.csv",
                "calibration_scores.csv", "calibration_fold_grid.csv",
                "calibration_grid.csv", "calibration_selected.csv",
                "calibration_contrast.csv")
        },
    }
    manifest_payload = (json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n").encode("utf-8")
    manifest_path = raw_dir / "freeze_manifest.json"
    manifest_path.write_bytes(manifest_payload)
    manifest_sha = sha256_bytes(manifest_payload)
    for fold_row in fold_data_rows:
        print(
            f"fold={fold_row['fold_index']} drummer={fold_row['held_out_drummer']} "
            f"train_rows={fold_row['train_rows']} heldout_rows={fold_row['heldout_rows_total']} "
            f"full_rows={fold_row['full_rows']} "
            f"delta_rem={fold_row['remaining_delta_rows_aligned']}/"
            f"{fold_row['remaining_delta_rows_mismatch']}")
    for row in selected_rows:
        print(
            f"calibrated model={row['model_id']} family={row['family']} "
            f"old={row['old_threshold']} new={row['calibrated_threshold']} "
            f"status={row['selection_status']} ref={row['reference']} "
            f"pred={row['predicted']} tp={row['tp']} f1={row['f1']} "
            f"ties={row['tie_count']}")
    print(f"freeze_manifest_sha256={manifest_sha}")
    print("freeze_status=FROZEN_BEFORE_TEST")
    print("test_evaluation_start=1")
    # Post-freeze: only now load the seen Study 41 test recordings.
    segments, input_rows_41 = dr.collect_inputs(root, archive)
    features_by_seg = {}
    for segment in segments:
        sid = segment["segment_id"]
        fd = voice_audio.features(segment["D"], RATE)
        fdt = voice_audio.features(segment["DT"], RATE)
        ft = voice_audio.features(segment["T"], RATE)
        if abs(len(fd) - len(fdt)) > 1:
            raise ValueError(f"Test feature tail differs >1 frame: {sid}")
        features_by_seg[sid] = (fd, fdt, ft)
    inputs = dc.build_input_rows(
        segments, input_rows_41, features_by_seg, evidence41)
    for ours, base in zip(inputs, study45["raw"]["inputs.csv"], strict=True):
        for field in dc.INPUT_FIELDS:
            if str(ours[field]) != str(base[field]):
                raise ValueError(f"Test inputs differ from Study 45: {field}")
    variant_models = {
        VARIANT_ORIGINAL: study45["models"],
        VARIANT_CALIBRATED: frozen_calibrated,
    }
    all_eval = {}
    snapshot_rows = []
    first_time_rows = []
    for variant in VARIANTS:
        models = variant_models[variant]
        evaluation = evaluate_variant(
            variant, models, segments, features_by_seg,
            study45["baseline_flags"])
        all_eval[variant] = evaluation
        snap = build_snapshot_rows_49(
            variant, evaluation["reference_rows"], evaluation["prediction_rows"],
            original_thresholds, calibrated_thresholds)
        snapshot_rows.extend(snap)
        first_time_rows.extend(evaluate_first_time_49(
            variant, charts, sounds, models, baseline06_rows))
    validate_snapshot_49(
        snapshot_rows, original_thresholds, calibrated_thresholds,
        baseline_snapshot_rows=study45["snapshot"])
    rows_by_name = {
        "prediction_rows": [r for v in VARIANTS for r in all_eval[v]["prediction_rows"]],
        "matched_rows": [r for v in VARIANTS for r in all_eval[v]["matched_rows"]],
        "gate_rows": [r for v in VARIANTS for r in all_eval[v]["gate_rows"]],
        "reference_rows": [r for v in VARIANTS for r in all_eval[v]["reference_rows"]],
        "mix_rows": [r for v in VARIANTS for r in all_eval[v]["mix_rows"]],
    }
    validate_restore_rows(rows_by_name, study45["raw"])
    validate_first_time_49(
        first_time_rows, baseline06_rows, study45["raw"]["first_time_7ka.csv"])
    failures = build_failure_rows_49(snapshot_rows, rows_by_name["reference_rows"])
    # Verify saved models and Study 45 source models unchanged after inference.
    model_rows = []
    calibrated_dir_models = {}
    for meta in model_metas:
        mid = meta["model_id"]
        after = file_sha256(meta["path"])
        if after != meta["sha256_before"]:
            raise ValueError(f"Calibrated model changed during inference: {mid}")
        calibrated_dir_models[mid] = meta["loaded"]["model"]
        src = study45["models"][mid]
        model = meta["loaded"]["model"]
        diff_drums = int(np.count_nonzero(
            model["thresholds"][3:] != src["thresholds"][3:]))
        model_rows.append({
            "model_id": mid, "role": dc.MODEL_BY_ID[mid]["role"],
            "training_group": dc.TRAINING_GROUP[mid],
            "penalty_coefficient": dc.MODEL_BY_ID[mid]["penalty_coefficient"],
            "delta_mode": dc.MODEL_BY_ID[mid]["delta_mode"],
            "roll_frames": dc.MODEL_BY_ID[mid]["roll_frames"],
            "file": meta["file"], "bytes": meta["bytes"],
            "sha256_before": meta["sha256_before"], "sha256_after": after,
            "unchanged": 1, "keys": ";".join(model.keys()),
            "weights_sha256": dc.array_sha256(model["weights"]),
            "center_sha256": dc.array_sha256(model["center"]),
            "bias_sha256": dc.array_sha256(model["bias"]),
            "thresholds_sha256": dc.array_sha256(model["thresholds"]),
            "weights_equal_study45": int(np.array_equal(model["weights"], src["weights"])),
            "center_equal_study45": int(np.array_equal(model["center"], src["center"])),
            "bias_equal_study45": int(np.array_equal(model["bias"], src["bias"])),
            "melody_weights_equal_study45": int(np.array_equal(
                model["weights"][:, :3], src["weights"][:, :3])),
            "thresholds_melody_equal_original": int(np.array_equal(
                model["thresholds"][:3], original_thresholds[:3])),
            "thresholds_drums_changed": diff_drums,
            "old_thresholds": _thresholds_text(src["thresholds"]),
            "calibrated_thresholds": _thresholds_text(model["thresholds"]),
            "source_study45_sha256": STUDY45_MODEL_SHA256[mid],
        })
    if any(int(r["weights_equal_study45"]) != 1 or int(r["center_equal_study45"]) != 1
           or int(r["bias_equal_study45"]) != 1 or int(r["melody_weights_equal_study45"]) != 1
           or int(r["thresholds_melody_equal_original"]) != 1 for r in model_rows):
        raise ValueError("Final calibrated model changed Study 45 weights/melody thresholds")
    for mid in MODEL_IDS:
        for dirname in STUDY45_SOURCE_DIRS:
            path = project / "local" / "drum-consistency-45" / dirname / "models" / f"{mid}.npz"
            if file_sha256(path) != STUDY45_MODEL_SHA256[mid]:
                raise ValueError(f"Study 45 model changed during use: {path}")
    study45_by_dir = {}
    for dirname in STUDY45_SOURCE_DIRS:
        key = dirname if dirname == "build" else dirname
        study45_by_dir[key] = {
            mid: dc.load_model_file(
                project / "local" / "drum-consistency-45" / dirname
                / "models" / f"{mid}.npz", mid)["model"]
            for mid in MODEL_IDS
        }
    array_rows = build_model_array_rows(calibrated_dir_models, study45_by_dir)
    for row in array_rows:
        if row["array"] in ("names", "center", "bias", "weights",
                            "weights_melody", "thresholds_melody"):
            for label in ("study45_build", "study45_recompute1", "study45_recompute2"):
                if int(row[f"equal_to_{label}"]) != 1:
                    raise ValueError(f"Frozen model array differs from Study 45: {row['model_id']} {row['array']} {label}")
    # Write post-test raw artifacts.
    _write_table(raw_dir / "inputs.csv", dc.INPUT_FIELDS, inputs)
    _write_table(raw_dir / "gates.csv", GATE_FIELDS, rows_by_name["gate_rows"])
    _write_table(raw_dir / "predictions.csv", PREDICTION_FIELDS, rows_by_name["prediction_rows"])
    _write_table(raw_dir / "matched_events.csv", MATCHED_FIELDS, rows_by_name["matched_rows"])
    _write_table(raw_dir / "reference_events.csv", REFERENCE_EVENT_FIELDS, rows_by_name["reference_rows"])
    _write_table(raw_dir / "mix_index_changes.csv", MIX_INDEX_FIELDS, rows_by_name["mix_rows"])
    _write_table(raw_dir / "first_time_7ka.csv", FIRST_TIME_FIELDS, first_time_rows)
    _write_table(raw_dir / "failures.csv", FAILURE_FIELDS, failures)
    _write_table(raw_dir / "models.csv", MODEL_FIELDS, model_rows)
    _write_table(raw_dir / "model_arrays.csv", MODEL_ARRAY_FIELDS, array_rows)
    if snapshot is not None:
        dc.ensure_new_path(snapshot, "snapshot", protected=())
    main_path = out / "drum_calibration.csv"
    _write_table(main_path, SNAPSHOT_FIELDS, snapshot_rows)
    if snapshot is not None:
        if snapshot.exists():
            raise ValueError(f"Refusing to overwrite snapshot: {snapshot}")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(main_path.read_bytes())
    print(
        f"snapshot_rows={len(snapshot_rows)} models={len(model_rows)} "
        f"folds={len(fold_data_rows)} calibration_scores={len(calibration_score_rows)} "
        f"grid={len(grid_rows)} selected={len(selected_rows)} "
        f"first_time={len(first_time_rows)} failures={len(failures)} "
        f"restore45_snapshot=105/105 restore45_first_time=42/42")
    print(f"manifest={manifest_path} sha256={manifest_sha}")
    print(f"out={out} snapshot={snapshot}")
    return {
        "rows": snapshot_rows, "models": model_rows, "fold_data": fold_data_rows,
        "fold_models": fold_model_rows, "selected": selected_rows,
        "grid": grid_rows, "first_time": first_time_rows, "failures": failures,
        "inputs": inputs, "raw_dir": raw_dir, "out": out, "snapshot": snapshot,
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
    run(args.root, args.archive, args.out, args.snapshot)


if __name__ == "__main__":
    main()
