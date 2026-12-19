"""Study 43: separate internal global-RMS normalization from added-melody content.

Study 41 compares D (eight-bar drum layer) with X = D+T (same D plus the scaled
7KA melody layer) on six fixed Groove test segments, six frozen models and 544
drum references.  ``voice_audio.features`` resamples each input to 16 kHz and
divides the whole resampled stereo array by that input's own global RMS before
the FFT bands.  Adding melody therefore changes both the content and the divisor.

This script holds the D/X content and the D/X RMS divisor in a 2x2 design:

    D/rD: content D, divisor max(RMS_16k(D), 1e-7)
    D/rX: content D, divisor max(RMS_16k(X), 1e-7)
    X/rD: content X, divisor max(RMS_16k(D), 1e-7)
    X/rX: content X, divisor max(RMS_16k(X), 1e-7)

Only the global RMS divisor after resampling to 16 kHz is varied.  The feature
implementation is replicated inside this new script and the self-normalized
endpoints D/rD and X/rX are asserted elementwise equal to
``voice_audio.features(D, RATE)`` and ``voice_audio.features(X, RATE)``.  Fixed
scores, thresholds, peak picking, optional hat gate and nonempty-row gate follow
Study 35 / voice_audio without training, threshold changes, time alignment or
downmixing.  No perceptual, causal or deployment claim is made: the
counterfactual requires separately available D and T stems.
"""
import argparse
import csv
import hashlib
import io
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import drum_retention as dr
import voice_audio
from listening import RATE
from reproduce import write_csv

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"

STUDY41_RAW = PROJECT / "local" / "drum-retention-41" / "build" / "raw"
STUDY41_SNAPSHOT = DATA / "drum_retention.csv"
STUDY41_SNAPSHOT_SHA256 = (
    "501ad309ca44b1eb25331b115028445f982884062d287b1f271d3562853538aa")
STUDY41_RAW_SHA256 = {
    "inputs.csv": "6b7dc0ea173bef86ab6355ecf0977801626c52e3ee4c2bea7a089046bc0d24cf",
    "predictions.csv": "a3421454ab4dfdf3b4848ae37d60589fa69051fb81d50d981f60564d424488bc",
    "matched_events.csv": "6eb29cda9be351daf9a3f18455bd1ed836a164b5c6a533bfaaedefbd2f7f9798",
    "reference_events.csv": "a4e4ac80f283516a090ae639a2c76b8b39e0b328d552dc5e18a9843fb2ad05a6",
}

RATE_16K = 16000
LEVEL_FLOOR = 1e-7
TOLERANCE_MS = 25
SEGMENT_IDS = tuple(dr.SEGMENT_IDS)
DRUM_FAMILIES = tuple(dr.DRUM_FAMILIES)
FAMILY_SCOPES = tuple(dr.FAMILY_SCOPES)
ALL_FAMILIES = tuple(dr.ALL_FAMILIES)
METHODS = tuple(dr.METHODS)
TRAINING_GROUP = dict(dr.TRAINING_GROUP)
TOTAL = "TOTAL"
SEGMENT_LABELS = SEGMENT_IDS + (TOTAL,)

CONDITION_SPECS = (
    {
        "condition_id": "D/rD", "condition_order": 1,
        "content": "D", "normalization_source": "D",
        "endpoint": 1, "label_zh": "鼓层自归一",
    },
    {
        "condition_id": "D/rX", "condition_order": 2,
        "content": "D", "normalization_source": "X",
        "endpoint": 0, "label_zh": "鼓层按叠加层整体RMS归一",
    },
    {
        "condition_id": "X/rD", "condition_order": 3,
        "content": "X", "normalization_source": "D",
        "endpoint": 0, "label_zh": "叠加层按鼓层整体RMS归一",
    },
    {
        "condition_id": "X/rX", "condition_order": 4,
        "content": "X", "normalization_source": "X",
        "endpoint": 1, "label_zh": "叠加层自归一",
    },
)
CONDITIONS = tuple(spec["condition_id"] for spec in CONDITION_SPECS)
CONDITION_BY_ID = {spec["condition_id"]: spec for spec in CONDITION_SPECS}
CONDITION_KEYS = {
    "D/rD": "D_rD", "D/rX": "D_rX", "X/rD": "X_rD", "X/rX": "X_rX",
}
PATTERNS = tuple(f"{value:04b}" for value in range(16))
LOST_CELLS = (
    ("both_intermediate", 1, "两个中间条件均中"),
    ("only_D_rX", 2, "仅D/rX中"),
    ("only_X_rD", 3, "仅X/rD中"),
    ("neither_intermediate", 4, "均不中"),
)
LOST_CELL_BY_ID = {cell: (order, label) for cell, order, label in LOST_CELLS}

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
)

CONDITION_FIELDS = (
    "condition_id", "condition_order", "content", "normalization_source",
    "content_input", "normalization_input", "endpoint", "label_zh",
)
INPUT_FIELDS = (
    "segment_id", "drummer", "bar", "frames", "rate", "seconds",
    "resample_rate", "resampled_frames", "d_pcm_sha256", "x_pcm_sha256",
    "x_equals_41_overlay", "level_floor", "d_rms_raw", "x_rms_raw",
    "rD", "rX", "rX_over_rD", "rD_floor_used", "rX_floor_used",
    "feature_D_rD_sha256", "feature_D_rX_sha256",
    "feature_X_rD_sha256", "feature_X_rX_sha256",
    "self_D_exact", "self_X_exact",
    "cross_D_changed", "cross_D_diff_elements", "cross_D_max_abs_diff",
    "cross_X_changed", "cross_X_diff_elements", "cross_X_max_abs_diff",
)
ENDPOINT_FIELDS = (
    "model_id", "training_group", "segment_id", "endpoint_condition",
    "input_41", "predictions_actual", "predictions_41", "predictions_exact",
    "matched_actual", "matched_41", "matched_indices_exact",
    "lost_actual", "lost_41", "lost_set_exact",
    "direct_voice_audio_predictions_exact",
)
GATE_FIELDS = (
    "model_id", "training_group", "segment_id", "condition", "frames",
    "empty_feature_frames", "nonempty_feature_frames",
    "threshold_peak_candidates", "hat_removed", "nonempty_gate_removed",
    "predictions", "hat_gate_available", "closure_ok",
)
PREDICTION_FIELDS = (
    "model_id", "training_group", "segment_id", "condition", "content",
    "normalization_source", "family", "pred_index", "time_ms", "score",
)
MATCHED_FIELDS = (
    "model_id", "training_group", "segment_id", "condition", "family",
    "pred_index", "pred_time_ms", "pred_score", "ref_index", "ref_time_ms",
    "abs_diff_ms",
)
REFERENCE_EVENT_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "ref_index",
    "ref_time_ms", "nearest_melody_ms", "near_melody_le25", "status_41",
    "pattern16", "lost_41", "lost_cell",
    *tuple(f"hit_{CONDITION_KEYS[c]}" for c in CONDITIONS),
    *tuple(
        field
        for c in CONDITIONS
        for field in (
            f"pred_index_{CONDITION_KEYS[c]}",
            f"pred_time_{CONDITION_KEYS[c]}",
            f"abs_diff_{CONDITION_KEYS[c]}",
            f"score_{CONDITION_KEYS[c]}",
        )
    ),
)
PATTERN_COUNT_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "pattern16",
    "pattern_order", "count", "reference", "share",
)
LOST_CELL_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "cell",
    "cell_order", "label_zh", "count", "lost41", "reference",
    "share_of_lost",
)
RECOVERY_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "reference",
    "lost41", "both_intermediate", "only_D_rX", "only_X_rD",
    "neither_intermediate", "recovered_by_D_rX", "recovered_by_X_rD",
    "recovered_by_either", "factorial_interaction_plus1",
    "factorial_interaction_zero", "factorial_interaction_minus1",
    "tp_D_rD", "fp_D_rD", "fn_D_rD",
    "tp_D_rX", "fp_D_rX", "fn_D_rX",
    "delta_fp_D_rX_vs_D_rD", "delta_fp_D_rX_vs_X_rX",
    "tp_X_rD", "fp_X_rD", "fn_X_rD",
    "delta_fp_X_rD_vs_X_rX", "delta_fp_X_rD_vs_D_rD",
    "tp_X_rX", "fp_X_rX", "fn_X_rX",
)
SNAPSHOT_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "condition",
    "condition_order", "content", "normalization_source", "endpoint",
    "tolerance_ms", "reference", "predicted", "tp", "fp", "fn",
    "precision", "recall", "f1", "lost41", "shared_with_D_rD",
    "retention_denominator", "retention_vs_D_rD", "retention_empty",
    "delta_fp_vs_D_rD", "delta_fp_vs_X_rX",
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def _ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def _inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def ensure_new_path(path, label, protected=()):
    """Refuse every existing target and protected output subtree."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError(f"Refusing to overwrite existing {label}: {path}")
    resolved = path.resolve()
    for root in protected:
        if _inside(resolved, Path(root)):
            raise ValueError(f"Refusing protected {label} path: {path}")
    return resolved


def load_csv(path):
    raw = Path(path).read_bytes()
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def load_study41_evidence(project=PROJECT):
    """Verify pinned Study 41 snapshot/raw files and return parsed rows."""
    project = Path(project)
    snapshot_path = project / "research" / "data" / "drum_retention.csv"
    if not snapshot_path.is_file():
        raise ValueError(f"Missing Study 41 snapshot: {snapshot_path}")
    digest = file_sha256(snapshot_path)
    if digest != STUDY41_SNAPSHOT_SHA256:
        raise ValueError(f"Study 41 snapshot SHA-256 differs: {digest}")
    raw_dir = project / "local" / "drum-retention-41" / "build" / "raw"
    loaded = {}
    for name, expected in STUDY41_RAW_SHA256.items():
        path = raw_dir / name
        if not path.is_file():
            raise ValueError(f"Missing Study 41 raw file: {path}")
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if digest != expected:
            raise ValueError(f"Study 41 raw SHA-256 differs: {path}")
        loaded[name] = list(csv.DictReader(
            io.StringIO(raw.decode("utf-8-sig"))))
    loaded["snapshot"] = load_csv(snapshot_path)
    if len(loaded["snapshot"]) != 630:
        raise ValueError("Unexpected Study 41 snapshot row count")
    return loaded


# ---------------------------------------------------------------------------
# Replicated voice_audio.features with the only variable being the RMS divisor.


def resample_16k(pcm, rate):
    """Study voice_audio.features validation and resample to 16 kHz."""
    array = np.asarray(pcm)
    if (array.ndim != 2 or array.shape[1] not in (1, 2)
            or not len(array) or rate <= 0):
        raise ValueError("Expected nonempty mono or stereo audio")
    return resample_poly(array, RATE_16K, int(rate), axis=0)


def audio_level(audio):
    """Global RMS level exactly as computed by voice_audio.features."""
    level = np.sqrt(np.mean(np.asarray(audio) ** 2))
    if not np.isfinite(level):
        raise ValueError("Non-finite audio")
    return level


def normalization_divisor(audio):
    """Global RMS divisor with the original 1e-7 lower bound."""
    return max(audio_level(audio), LEVEL_FLOOR)


def features_from_resampled(resampled, divisor):
    """Study 43 feature extractor fed by 16 kHz audio and an explicit divisor.

    Everything after ``audio /= max(level, 1e-7)`` is copied operation for
    operation from voice_audio.features.  The divisor must already respect the
    same 1e-7 floor; passing a smaller value is rejected.
    """
    audio = np.asarray(resampled)
    if (audio.ndim != 2 or audio.shape[1] not in (1, 2) or not len(audio)):
        raise ValueError("Expected nonempty mono or stereo resampled audio")
    if (not np.isfinite(divisor) or float(divisor) < LEVEL_FLOOR):
        raise ValueError("Divisor violates the 1e-7 floor")
    scaled = np.array(audio, copy=True)
    scaled /= divisor
    mid = scaled.mean(axis=1)
    side = (scaled[:, 0] - scaled[:, -1]) / 2
    edges = np.unique(np.rint(np.geomspace(1, 321, 81)).astype(int))[:-1]
    window = np.hanning(640)
    result = []
    for signal in (mid, side):
        frames = np.lib.stride_tricks.sliding_window_view(
            np.pad(signal, (320, 319)), 640)[::160]
        bands = []
        for start in range(0, len(frames), 1024):
            spec = np.abs(np.fft.rfft(frames[start:start + 1024] * window))
            bands.append(np.log1p(np.add.reduceat(spec, edges, axis=1)))
        result.append(np.vstack(bands))
    bands = np.hstack(result)
    pad = np.pad(bands, ((5, 8), (0, 0)))
    return np.hstack([pad[5 + d:5 + d + len(bands)] for d in (-5, -2, 0, 2, 5, 8)])


def build_segment_features(segment, input_row_41):
    """Build the four 2x2 segment features and verify feature identities."""
    pcm_d = segment["D"]
    pcm_x = segment["DT"]
    d16 = resample_16k(pcm_d, RATE)
    x16 = resample_16k(pcm_x, RATE)
    level_d = audio_level(d16)
    level_x = audio_level(x16)
    rD = max(level_d, LEVEL_FLOOR)
    rX = max(level_x, LEVEL_FLOOR)
    features = {
        "D/rD": features_from_resampled(d16, rD),
        "D/rX": features_from_resampled(d16, rX),
        "X/rD": features_from_resampled(x16, rD),
        "X/rX": features_from_resampled(x16, rX),
    }
    original_d = voice_audio.features(pcm_d, RATE)
    original_x = voice_audio.features(pcm_x, RATE)
    self_d_exact = int(np.array_equal(features["D/rD"], original_d))
    self_x_exact = int(np.array_equal(features["X/rX"], original_x))
    del original_d, original_x
    if not self_d_exact or not self_x_exact:
        raise ValueError(
            f"Self-normalized feature identity failed for {segment['segment_id']}")
    cross_d_diff = np.count_nonzero(features["D/rD"] != features["D/rX"])
    cross_x_diff = np.count_nonzero(features["X/rX"] != features["X/rD"])
    if cross_d_diff == 0 or cross_x_diff == 0:
        raise ValueError(
            f"Cross normalization did not change features for {segment['segment_id']}")
    cross_d_max = float(np.max(np.abs(features["D/rD"] - features["D/rX"])))
    cross_x_max = float(np.max(np.abs(features["X/rX"] - features["X/rD"])))
    d_sha = dr.pcm_sha256(pcm_d)
    x_sha = dr.pcm_sha256(pcm_x)
    if d_sha != input_row_41["d_pcm_sha256"]:
        raise ValueError(f"D PCM differs from Study 41: {segment['segment_id']}")
    if (x_sha != input_row_41["dt_pcm_sha256"]
            or x_sha != input_row_41["overlay_pcm_sha256"]):
        raise ValueError(f"X=D+T overlay differs from Study 41: {segment['segment_id']}")
    input_row = {
        "segment_id": segment["segment_id"],
        "drummer": segment["drummer"],
        "bar": segment["bar"],
        "frames": int(len(pcm_d)),
        "rate": int(RATE),
        "seconds": round(len(pcm_d) / RATE, 6),
        "resample_rate": int(RATE_16K),
        "resampled_frames": int(len(d16)),
        "d_pcm_sha256": d_sha,
        "x_pcm_sha256": x_sha,
        "x_equals_41_overlay": 1,
        "level_floor": LEVEL_FLOOR,
        "d_rms_raw": float(level_d),
        "x_rms_raw": float(level_x),
        "rD": float(rD),
        "rX": float(rX),
        "rX_over_rD": float(rX / rD),
        "rD_floor_used": int(level_d < LEVEL_FLOOR),
        "rX_floor_used": int(level_x < LEVEL_FLOOR),
        "feature_D_rD_sha256": dr.pcm_sha256(features["D/rD"]),
        "feature_D_rX_sha256": dr.pcm_sha256(features["D/rX"]),
        "feature_X_rD_sha256": dr.pcm_sha256(features["X/rD"]),
        "feature_X_rX_sha256": dr.pcm_sha256(features["X/rX"]),
        "self_D_exact": self_d_exact,
        "self_X_exact": self_x_exact,
        "cross_D_changed": int(cross_d_diff > 0),
        "cross_D_diff_elements": int(cross_d_diff),
        "cross_D_max_abs_diff": cross_d_max,
        "cross_X_changed": int(cross_x_diff > 0),
        "cross_X_diff_elements": int(cross_x_diff),
        "cross_X_max_abs_diff": cross_x_max,
    }
    return features, d16, x16, input_row


# ---------------------------------------------------------------------------
# Study 35 fixed scoring and gate, verbatim logic on arbitrary feature matrix.


def score_features(x, model):
    x = np.asarray(x)
    center = np.asarray(model["center"])
    if x.ndim != 2 or x.shape[1] != 672:
        raise ValueError("Expected features with shape (frames, 672)")
    return (x - center) @ np.asarray(model["weights"]) + np.asarray(model["bias"])


def predict_with_diagnostics(x, model):
    """Study 35 fixed-score/peaks/hat/nonempty gate with diagnostics."""
    x = np.asarray(x)
    scores = score_features(x, model)
    thresholds = np.asarray(model["thresholds"])
    rows = []
    threshold_candidates = 0
    hat_removed = 0
    gate_removed = 0
    hat_available = int("hat_bank" in model)
    for i, name in enumerate(voice_audio.NAMES):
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
    empty_frames = int(np.sum(~np.any(x, axis=1)))
    return {
        "rows": rows,
        "threshold_candidates": threshold_candidates,
        "hat_removed": hat_removed,
        "nonempty_gate_removed": gate_removed,
        "predictions": len(rows),
        "hat_gate_available": hat_available,
        "empty_feature_frames": empty_frames,
        "nonempty_feature_frames": int(len(x) - empty_frames),
    }


def group_predictions(rows):
    by_family = {}
    for name in voice_audio.NAMES:
        items = [(int(t), float(score)) for t, family, score in rows
                 if family == name]
        items.sort(key=lambda item: (item[0], item[1]))
        by_family[name] = items
    return by_family


# ---------------------------------------------------------------------------
# Study 41 evidence lookups and collection.


def build_41_lookups(evidence):
    predictions = {}
    for model_id in METHODS:
        for segment_id in SEGMENT_IDS:
            for input_id in ("D", "DT", "T"):
                for family in DRUM_FAMILIES:
                    predictions[(model_id, segment_id, input_id, family)] = []
    for row in evidence["predictions.csv"]:
        key = (row["model_id"], row["segment_id"], row["input"], row["family"])
        if key not in predictions:
            raise ValueError(f"Unexpected Study 41 prediction key: {key}")
        predictions[key].append(
            (int(row["pred_index"]), int(row["time_ms"]), float(row["score"])))
    for key, items in predictions.items():
        indexed = [item[0] for item in items]
        if indexed != list(range(len(items))):
            raise ValueError(f"Unexpected Study 41 prediction indices: {key}")
        predictions[key] = [(time_ms, score) for _, time_ms, score in items]
    matched = defaultdict(set)
    for row in evidence["matched_events.csv"]:
        if row["input"] not in ("D", "DT"):
            continue
        key = (row["model_id"], row["segment_id"], row["input"])
        matched[key].add((
            row["family"], int(row["pred_index"]), int(row["pred_time_ms"]),
            int(row["ref_index"]), float(row["ref_time_ms"]),
            float(row["abs_diff_ms"])))
    status41 = {}
    lost41 = defaultdict(set)
    for row in evidence["reference_events.csv"]:
        key = (row["model_id"], row["segment_id"], row["family"],
               int(row["ref_index"]))
        status41[key] = row["status"]
        if row["status"] == "lost":
            lost41[(row["model_id"], row["segment_id"])].add(
                (row["family"], int(row["ref_index"])))
    inputs41 = {row["segment_id"]: row for row in evidence["inputs.csv"]}
    return {
        "predictions": predictions,
        "matched": matched,
        "status": status41,
        "lost": lost41,
        "inputs": inputs41,
        "snapshot": {
            (row["model_id"], row["segment_id"], row["family"]): row
            for row in evidence["snapshot"] if row["stratum"] == "all"
        },
    }


def _endpoint_predictions_exact(by_family, lookup, model_id, segment_id,
                                input41):
    for name in DRUM_FAMILIES:
        key = (model_id, segment_id, input41, name)
        if by_family[name] != lookup[key]:
            return False
    return True


# ---------------------------------------------------------------------------
# Artifact builders.


def build_snapshot_rows(reference_rows, pred_counts):
    refs = defaultdict(list)
    for row in reference_rows:
        refs[(row["model_id"], row["segment_id"], row["family"])].append(row)
    rows = []

    def included(segment_label, family_label):
        segment_ids = SEGMENT_IDS if segment_label == TOTAL else (segment_label,)
        families = DRUM_FAMILIES if family_label == "drums4" else (family_label,)
        return segment_ids, families

    for model_id in METHODS:
        for segment_label in SEGMENT_LABELS:
            for family_label in FAMILY_SCOPES:
                segment_ids, families = included(segment_label, family_label)
                group_refs = []
                for segment_id in segment_ids:
                    for family in families:
                        group_refs.extend(refs[(model_id, segment_id, family)])
                reference = len(group_refs)
                lost41 = sum(int(row["lost_41"]) for row in group_refs)
                condition_data = {}
                for condition in CONDITIONS:
                    hit_key = f"hit_{CONDITION_KEYS[condition]}"
                    tp = sum(int(row[hit_key]) for row in group_refs)
                    predicted = sum(pred_counts.get(
                        (model_id, segment_id, condition, family), 0)
                        for segment_id in segment_ids
                        for family in families)
                    fp = predicted - tp
                    fn = reference - tp
                    if fp < 0 or fn < 0:
                        raise AssertionError(
                            f"Negative count closure: {model_id} {segment_label} "
                            f"{family_label} {condition}")
                    shared = sum(
                        1 for row in group_refs
                        if int(row["hit_D_rD"]) == 1 and int(row[hit_key]) == 1)
                    condition_data[condition] = {
                        "reference": reference, "predicted": predicted,
                        "tp": tp, "fp": fp, "fn": fn, "shared": shared,
                    }
                denom = condition_data["D/rD"]["tp"]
                fp_drd = condition_data["D/rD"]["fp"]
                fp_xrx = condition_data["X/rX"]["fp"]
                for spec in CONDITION_SPECS:
                    condition = spec["condition_id"]
                    c = condition_data[condition]
                    empty = int(denom == 0)
                    rows.append({
                        "model_id": model_id,
                        "training_group": TRAINING_GROUP[model_id],
                        "segment_id": segment_label,
                        "family": family_label,
                        "condition": condition,
                        "condition_order": spec["condition_order"],
                        "content": spec["content"],
                        "normalization_source": spec["normalization_source"],
                        "endpoint": spec["endpoint"],
                        "tolerance_ms": TOLERANCE_MS,
                        "reference": c["reference"],
                        "predicted": c["predicted"],
                        "tp": c["tp"],
                        "fp": c["fp"],
                        "fn": c["fn"],
                        "precision": _ratio(c["tp"], c["predicted"]),
                        "recall": _ratio(c["tp"], c["reference"]),
                        "f1": _ratio(2 * c["tp"], c["reference"] + c["predicted"]),
                        "lost41": lost41,
                        "shared_with_D_rD": c["shared"],
                        "retention_denominator": denom,
                        "retention_vs_D_rD": _ratio(c["shared"], denom),
                        "retention_empty": empty,
                        "delta_fp_vs_D_rD": c["fp"] - fp_drd,
                        "delta_fp_vs_X_rX": c["fp"] - fp_xrx,
                    })
    validate_snapshot(rows)
    return rows


def build_pattern_count_rows(reference_rows, snapshot_rows):
    segment_pattern = Counter()
    group_reference = Counter()
    for row in reference_rows:
        base = (row["model_id"], row["segment_id"], row["family"])
        segment_pattern[base + (row["pattern16"],)] += 1
        group_reference[base] += 1
    snapshot_ref = {
        (row["model_id"], row["segment_id"], row["family"]): int(row["reference"])
        for row in snapshot_rows
    }
    rows = []
    for model_id in METHODS:
        for segment_label in SEGMENT_LABELS:
            segment_ids = SEGMENT_IDS if segment_label == TOTAL else (segment_label,)
            for family_label in FAMILY_SCOPES:
                families = DRUM_FAMILIES if family_label == "drums4" else (family_label,)
                reference = sum(
                    group_reference[(model_id, segment_id, family)]
                    for segment_id in segment_ids for family in families)
                if reference != snapshot_ref[(model_id, segment_label, family_label)]:
                    raise AssertionError("Pattern reference differs from snapshot")
                for pattern in PATTERNS:
                    count = sum(
                        segment_pattern[(model_id, segment_id, family, pattern)]
                        for segment_id in segment_ids for family in families)
                    rows.append({
                        "model_id": model_id,
                        "training_group": TRAINING_GROUP[model_id],
                        "segment_id": segment_label,
                        "family": family_label,
                        "pattern16": pattern,
                        "pattern_order": int(pattern, 2),
                        "count": count,
                        "reference": reference,
                        "share": _ratio(count, reference),
                    })
    return rows


def build_lost_cell_rows(reference_rows, snapshot_rows):
    segment_cells = Counter()
    group_lost = Counter()
    group_reference = Counter()
    for row in reference_rows:
        base = (row["model_id"], row["segment_id"], row["family"])
        group_reference[base] += 1
        if int(row["lost_41"]):
            segment_cells[base + (row["lost_cell"],)] += 1
            group_lost[base] += 1
    snapshot_lost = {
        (row["model_id"], row["segment_id"], row["family"]): int(row["lost41"])
        for row in snapshot_rows
    }
    snapshot_ref = {
        (row["model_id"], row["segment_id"], row["family"]): int(row["reference"])
        for row in snapshot_rows
    }
    rows = []
    for model_id in METHODS:
        for segment_label in SEGMENT_LABELS:
            segment_ids = SEGMENT_IDS if segment_label == TOTAL else (segment_label,)
            for family_label in FAMILY_SCOPES:
                families = DRUM_FAMILIES if family_label == "drums4" else (family_label,)
                lost41 = sum(
                    group_lost[(model_id, segment_id, family)]
                    for segment_id in segment_ids for family in families)
                reference = sum(
                    group_reference[(model_id, segment_id, family)]
                    for segment_id in segment_ids for family in families)
                if lost41 != snapshot_lost[(model_id, segment_label, family_label)]:
                    raise AssertionError("Lost total differs from snapshot")
                if reference != snapshot_ref[(model_id, segment_label, family_label)]:
                    raise AssertionError("Cell reference differs from snapshot")
                for cell, order, label in LOST_CELLS:
                    count = sum(
                        segment_cells[(model_id, segment_id, family, cell)]
                        for segment_id in segment_ids for family in families)
                    rows.append({
                        "model_id": model_id,
                        "training_group": TRAINING_GROUP[model_id],
                        "segment_id": segment_label,
                        "family": family_label,
                        "cell": cell,
                        "cell_order": order,
                        "label_zh": label,
                        "count": count,
                        "lost41": lost41,
                        "reference": reference,
                        "share_of_lost": _ratio(count, lost41),
                    })
    return rows


def build_recovery_rows(snapshot_rows, lost_cell_rows):
    snapshot_by_key = {
        (row["model_id"], row["segment_id"], row["family"], row["condition"]): row
        for row in snapshot_rows
    }
    cells = {
        (row["model_id"], row["segment_id"], row["family"], row["cell"]): int(row["count"])
        for row in lost_cell_rows
    }
    rows = []
    for model_id in METHODS:
        for segment_label in SEGMENT_LABELS:
            for family_label in FAMILY_SCOPES:
                base = (model_id, segment_label, family_label)
                cell = {
                    name: cells[base + (name,)] for name, _, _ in LOST_CELLS
                }
                lost41 = sum(cell.values())
                if lost41 != int(snapshot_by_key[
                        base + ("D/rD",)]["lost41"]):
                    raise AssertionError("Recovery lost total differs")
                both = cell["both_intermediate"]
                only_d = cell["only_D_rX"]
                only_x = cell["only_X_rD"]
                neither = cell["neither_intermediate"]
                cond = {
                    condition: snapshot_by_key[base + (condition,)]
                    for condition in CONDITIONS
                }
                row = {
                    "model_id": model_id,
                    "training_group": TRAINING_GROUP[model_id],
                    "segment_id": segment_label,
                    "family": family_label,
                    "reference": int(cond["D/rD"]["reference"]),
                    "lost41": lost41,
                    "both_intermediate": both,
                    "only_D_rX": only_d,
                    "only_X_rD": only_x,
                    "neither_intermediate": neither,
                    "recovered_by_D_rX": both + only_d,
                    "recovered_by_X_rD": both + only_x,
                    "recovered_by_either": both + only_d + only_x,
                    # Hit indicator interaction:
                    # I = Y(X/rX) - Y(X/rD) - Y(D/rX) + Y(D/rD).
                    # On the 41 lost subset Y(D/rD)=1, Y(X/rX)=0, so
                    # I = 1 - hit(D/rX) - hit(X/rD): +1 neither, 0 single,
                    # -1 both.
                    "factorial_interaction_plus1": neither,
                    "factorial_interaction_zero": only_d + only_x,
                    "factorial_interaction_minus1": both,
                }
                for condition, prefix in (
                        ("D/rD", "D_rD"), ("D/rX", "D_rX"),
                        ("X/rD", "X_rD"), ("X/rX", "X_rX")):
                    row[f"tp_{prefix}"] = int(cond[condition]["tp"])
                    row[f"fp_{prefix}"] = int(cond[condition]["fp"])
                    row[f"fn_{prefix}"] = int(cond[condition]["fn"])
                row["delta_fp_D_rX_vs_D_rD"] = (
                    row["fp_D_rX"] - row["fp_D_rD"])
                row["delta_fp_D_rX_vs_X_rX"] = (
                    row["fp_D_rX"] - row["fp_X_rX"])
                row["delta_fp_X_rD_vs_X_rX"] = (
                    row["fp_X_rD"] - row["fp_X_rX"])
                row["delta_fp_X_rD_vs_D_rD"] = (
                    row["fp_X_rD"] - row["fp_D_rD"])
                rows.append({field: row[field] for field in RECOVERY_FIELDS})
    return rows


# ---------------------------------------------------------------------------
# Validators.


def _close_ratio(value, numerator, denominator):
    expected = _ratio(numerator, denominator)
    if expected == "":
        return value == ""
    if value == "":
        return False
    return abs(float(value) - expected) <= 1e-12


def validate_snapshot(rows):
    if not rows:
        raise ValueError("Empty snapshot")
    if tuple(rows[0]) != tuple(SNAPSHOT_FIELDS):
        raise ValueError("Snapshot field order differs")
    expected_keys = {
        (model_id, segment_id, family, condition)
        for model_id in METHODS
        for segment_id in SEGMENT_LABELS
        for family in FAMILY_SCOPES
        for condition in CONDITIONS
    }
    by_key = {}
    by_group = defaultdict(dict)
    count_fields = (
        "reference", "predicted", "tp", "fp", "fn", "lost41",
        "shared_with_D_rD", "retention_denominator",
    )
    for row in rows:
        key = (row["model_id"], row["segment_id"], row["family"], row["condition"])
        if key in by_key or key not in expected_keys:
            raise ValueError(f"Unexpected or duplicate snapshot key: {key}")
        by_key[key] = row
        by_group[key[:3]][key[3]] = row
        spec = CONDITION_BY_ID[row["condition"]]
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError(f"Training group differs: {key}")
        if (int(row["condition_order"]) != spec["condition_order"]
                or row["content"] != spec["content"]
                or row["normalization_source"] != spec["normalization_source"]
                or int(row["endpoint"]) != spec["endpoint"]
                or int(row["tolerance_ms"]) != TOLERANCE_MS):
            raise ValueError(f"Condition metadata differs: {key}")
        counts = {name: int(row[name]) for name in count_fields}
        if any(value < 0 for value in counts.values()):
            raise ValueError(f"Negative count: {key}")
        if counts["tp"] + counts["fp"] != counts["predicted"]:
            raise ValueError(f"Predicted closure: {key}")
        if counts["tp"] + counts["fn"] != counts["reference"]:
            raise ValueError(f"Reference closure: {key}")
        if counts["shared_with_D_rD"] > min(
                counts["tp"], counts["retention_denominator"]):
            raise ValueError(f"Shared hits exceed components: {key}")
        if not _close_ratio(row["precision"], counts["tp"], counts["predicted"]):
            raise ValueError(f"Precision differs: {key}")
        if not _close_ratio(row["recall"], counts["tp"], counts["reference"]):
            raise ValueError(f"Recall differs: {key}")
        if not _close_ratio(
                row["f1"], 2 * counts["tp"],
                counts["reference"] + counts["predicted"]):
            raise ValueError(f"F1 differs: {key}")
        empty = counts["retention_denominator"] == 0
        if int(row["retention_empty"]) != int(empty):
            raise ValueError(f"Retention empty differs: {key}")
        if not _close_ratio(
                row["retention_vs_D_rD"], counts["shared_with_D_rD"],
                counts["retention_denominator"]):
            raise ValueError(f"Retention differs: {key}")
        if row["condition"] == "D/rD":
            if counts["shared_with_D_rD"] != counts["tp"]:
                raise ValueError(f"D/rD shared differs: {key}")
            if counts["retention_denominator"] != counts["tp"]:
                raise ValueError(f"D/rD denominator differs: {key}")
    if set(by_key) != expected_keys or len(rows) != 840:
        raise ValueError(f"Incomplete snapshot grid: rows={len(rows)}")
    # Group-level D/rD denominator, shared and delta closure.
    for group, conditions in by_group.items():
        if len(conditions) != 4:
            raise ValueError(f"Incomplete condition group: {group}")
        denom = int(conditions["D/rD"]["tp"])
        fp_drd = int(conditions["D/rD"]["fp"])
        fp_xrx = int(conditions["X/rX"]["fp"])
        lost = int(conditions["D/rD"]["lost41"])
        if any(int(conditions[c]["lost41"]) != lost for c in CONDITIONS):
            raise ValueError(f"lost41 differs within group: {group}")
        for condition in CONDITIONS:
            row = conditions[condition]
            if int(row["retention_denominator"]) != denom:
                raise ValueError(f"Retention denominator differs: {group} {condition}")
            if int(row["delta_fp_vs_D_rD"]) != int(row["fp"]) - fp_drd:
                raise ValueError(f"FP delta vs D/rD differs: {group} {condition}")
            if int(row["delta_fp_vs_X_rX"]) != int(row["fp"]) - fp_xrx:
                raise ValueError(f"FP delta vs X/rX differs: {group} {condition}")
            if condition == "X/rX":
                shared = int(row["shared_with_D_rD"])
                if shared > int(row["tp"]):
                    raise ValueError(f"X/rX shared exceeds TP: {group}")
    additive_fields = (
        "reference", "predicted", "tp", "fp", "fn", "lost41",
        "shared_with_D_rD", "retention_denominator",
    )
    # TOTAL = sum of six segments.
    for model_id in METHODS:
        for family in FAMILY_SCOPES:
            for condition in CONDITIONS:
                total = by_key[(model_id, TOTAL, family, condition)]
                parts = [by_key[(model_id, segment, family, condition)]
                         for segment in SEGMENT_IDS]
                for name in additive_fields:
                    if int(total[name]) != sum(int(p[name]) for p in parts):
                        raise ValueError(
                            f"Segment total differs: {name} "
                            f"{(model_id, family, condition)}")
    # drums4 = sum of four families.
    for model_id in METHODS:
        for segment in SEGMENT_LABELS:
            for condition in CONDITIONS:
                micro = by_key[(model_id, segment, "drums4", condition)]
                parts = [by_key[(model_id, segment, family, condition)]
                         for family in DRUM_FAMILIES]
                for name in additive_fields:
                    if int(micro[name]) != sum(int(p[name]) for p in parts):
                        raise ValueError(
                            f"Family micro differs: {name} "
                            f"{(model_id, segment, condition)}")
    for model_id in METHODS:
        if int(by_key[(model_id, TOTAL, "drums4", "D/rD")]["reference"]) != 544:
            raise ValueError(f"Total reference differs: {model_id}")
    return True


def validate_pattern_counts(pattern_rows, snapshot_rows):
    if not pattern_rows or tuple(pattern_rows[0]) != tuple(PATTERN_COUNT_FIELDS):
        raise ValueError("Pattern count field order differs")
    snap_ref = {
        (r["model_id"], r["segment_id"], r["family"]): int(r["reference"])
        for r in snapshot_rows
    }
    expected_groups = {
        (model_id, segment_id, family)
        for model_id in METHODS for segment_id in SEGMENT_LABELS
        for family in FAMILY_SCOPES
    }
    expected_keys = {
        group + (pattern,)
        for group in expected_groups for pattern in PATTERNS
    }
    seen = set()
    totals = Counter()
    for row in pattern_rows:
        key = (row["model_id"], row["segment_id"], row["family"], row["pattern16"])
        if key in seen or key not in expected_keys:
            raise ValueError(f"Unexpected or duplicate pattern row: {key}")
        seen.add(key)
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError(f"Pattern training group differs: {key}")
        if row["pattern16"] not in PATTERNS or int(row["pattern_order"]) != int(
                row["pattern16"], 2):
            raise ValueError(f"Bad pattern identifier: {key}")
        count = int(row["count"])
        reference = int(row["reference"])
        if count < 0 or reference != snap_ref[key[:3]]:
            raise ValueError(f"Pattern count invalid: {key}")
        if not _close_ratio(row["share"], count, reference):
            raise ValueError(f"Pattern share differs: {key}")
        totals[key[:3]] += count
    if seen != expected_keys or len(pattern_rows) != 210 * 16:
        raise ValueError("Incomplete 16-pattern grid")
    for group in expected_groups:
        if totals[group] != snap_ref[group]:
            raise ValueError(f"16-pattern denominator closure failed: {group}")
    return True


def validate_lost_cells(lost_cell_rows, snapshot_rows):
    if not lost_cell_rows or tuple(lost_cell_rows[0]) != tuple(LOST_CELL_FIELDS):
        raise ValueError("Lost cell field order differs")
    snap = {
        (r["model_id"], r["segment_id"], r["family"]): r
        for r in snapshot_rows if r["condition"] == "D/rD"
    }
    expected_groups = {
        (model_id, segment_id, family)
        for model_id in METHODS for segment_id in SEGMENT_LABELS
        for family in FAMILY_SCOPES
    }
    expected_keys = {
        group + (cell,)
        for group in expected_groups for cell, _, _ in LOST_CELLS
    }
    seen = set()
    totals = Counter()
    for row in lost_cell_rows:
        key = (row["model_id"], row["segment_id"], row["family"], row["cell"])
        if key in seen or key not in expected_keys:
            raise ValueError(f"Unexpected or duplicate lost cell: {key}")
        seen.add(key)
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError(f"Lost cell training group differs: {key}")
        if row["cell"] not in LOST_CELL_BY_ID:
            raise ValueError(f"Unknown lost cell: {key}")
        order, label = LOST_CELL_BY_ID[row["cell"]]
        if int(row["cell_order"]) != order or row["label_zh"] != label:
            raise ValueError(f"Lost cell metadata differs: {key}")
        base = key[:3]
        if int(row["reference"]) != int(snap[base]["reference"]):
            raise ValueError(f"Lost cell reference differs: {key}")
        if int(row["lost41"]) != int(snap[base]["lost41"]):
            raise ValueError(f"Lost cell total differs: {key}")
        count = int(row["count"])
        if count < 0:
            raise ValueError(f"Negative lost cell: {key}")
        if not _close_ratio(row["share_of_lost"], count, int(row["lost41"])):
            raise ValueError(f"Lost cell share differs: {key}")
        totals[base] += count
    if seen != expected_keys or len(lost_cell_rows) != 210 * 4:
        raise ValueError("Incomplete lost-cell grid")
    for group in expected_groups:
        if totals[group] != int(snap[group]["lost41"]):
            raise ValueError(f"Four-cell lost denominator closure failed: {group}")
    return True


def validate_recovery_costs(recovery_rows, snapshot_rows, lost_cell_rows):
    if not recovery_rows or tuple(recovery_rows[0]) != tuple(RECOVERY_FIELDS):
        raise ValueError("Recovery field order differs")
    snapshot_by_key = {
        (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
        for r in snapshot_rows
    }
    cells = {
        (r["model_id"], r["segment_id"], r["family"], r["cell"]): int(r["count"])
        for r in lost_cell_rows
    }
    expected_groups = {
        (model_id, segment_id, family)
        for model_id in METHODS for segment_id in SEGMENT_LABELS
        for family in FAMILY_SCOPES
    }
    seen = set()
    for row in recovery_rows:
        group = (row["model_id"], row["segment_id"], row["family"])
        if group in seen or group not in expected_groups:
            raise ValueError(f"Unexpected or duplicate recovery row: {group}")
        seen.add(group)
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError(f"Recovery training group differs: {group}")
        names = ("both_intermediate", "only_D_rX", "only_X_rD",
                 "neither_intermediate")
        counts = [int(row[name]) for name in names]
        if any(c < 0 for c in counts):
            raise ValueError(f"Negative recovery cell: {group}")
        if counts != [cells[group + (name,)] for name in names]:
            raise ValueError(f"Recovery cell differs: {group}")
        lost = sum(counts)
        if lost != int(row["lost41"]):
            raise ValueError(f"Recovery lost closure failed: {group}")
        both, only_d, only_x, neither = counts
        expected = {
            "recovered_by_D_rX": both + only_d,
            "recovered_by_X_rD": both + only_x,
            "recovered_by_either": both + only_d + only_x,
            "factorial_interaction_plus1": neither,
            "factorial_interaction_minus1": both,
            "factorial_interaction_zero": only_d + only_x,
        }
        for name, value in expected.items():
            if int(row[name]) != value:
                raise ValueError(f"Recovery field differs: {name} {group}")
        if int(row["factorial_interaction_plus1"]) + int(
                row["factorial_interaction_minus1"]) + int(
                row["factorial_interaction_zero"]) != lost:
            raise ValueError(f"Interaction closure failed: {group}")
        if int(row["recovered_by_D_rX"]) > int(row["lost41"]) or int(
                row["recovered_by_X_rD"]) > int(row["lost41"]):
            raise ValueError(f"Recovery exceeds lost total: {group}")
        for condition, prefix in (
                ("D/rD", "D_rD"), ("D/rX", "D_rX"),
                ("X/rD", "X_rD"), ("X/rX", "X_rX")):
            snap = snapshot_by_key[group + (condition,)]
            if int(row["reference"]) != int(snap["reference"]):
                raise ValueError(f"Recovery reference differs: {group}")
            for suffix in ("tp", "fp", "fn"):
                if int(row[f"{suffix}_{prefix}"]) != int(snap[suffix]):
                    raise ValueError(f"Recovery {suffix} differs: {group} {condition}")
        if int(row["delta_fp_D_rX_vs_D_rD"]) != int(row["fp_D_rX"]) - int(row["fp_D_rD"]):
            raise ValueError("D/rX delta vs D/rD differs")
        if int(row["delta_fp_D_rX_vs_X_rX"]) != int(row["fp_D_rX"]) - int(row["fp_X_rX"]):
            raise ValueError("D/rX delta vs X/rX differs")
        if int(row["delta_fp_X_rD_vs_X_rX"]) != int(row["fp_X_rD"]) - int(row["fp_X_rX"]):
            raise ValueError("X/rD delta vs X/rX differs")
        if int(row["delta_fp_X_rD_vs_D_rD"]) != int(row["fp_X_rD"]) - int(row["fp_D_rD"]):
            raise ValueError("X/rD delta vs D/rD differs")
    if seen != expected_groups or len(recovery_rows) != 210:
        raise ValueError("Incomplete recovery grid")
    return True


def validate_reference_events(ref_rows, snapshot_rows, pattern_rows, lost_cell_rows):
    if not ref_rows or tuple(ref_rows[0]) != tuple(REFERENCE_EVENT_FIELDS):
        raise ValueError("Reference event field order differs")
    snap = {
        (r["model_id"], r["segment_id"], r["family"]): r
        for r in snapshot_rows if r["condition"] == "D/rD"
    }
    snap_by_condition = {
        (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
        for r in snapshot_rows
    }
    expected_refs = {
        (model_id, segment_id, family, ref_index)
        for model_id in METHODS for segment_id in SEGMENT_IDS
        for family in DRUM_FAMILIES
        for ref_index in range(int(snap[(model_id, segment_id, family)]["reference"]))
    }
    seen = set()
    hit_counts = Counter()
    lost_counts = Counter()
    pattern_counts = Counter()
    cell_counts = Counter()
    for row in ref_rows:
        key = (row["model_id"], row["segment_id"], row["family"],
               int(row["ref_index"]))
        if key in seen or key not in expected_refs:
            raise ValueError(f"Unexpected or duplicate reference event: {key}")
        seen.add(key)
        base = key[:3]
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError(f"Reference training group differs: {key}")
        bits = [int(row[f"hit_{CONDITION_KEYS[c]}"]) for c in CONDITIONS]
        if any(bit not in (0, 1) for bit in bits):
            raise ValueError(f"Bad hit bit: {key}")
        pattern = "".join(str(bit) for bit in bits)
        if row["pattern16"] != pattern:
            raise ValueError(f"Pattern differs from hit bits: {key}")
        d_hit, x_hit = bits[0], bits[3]
        status = (
            "both" if d_hit and x_hit else
            "lost" if d_hit and not x_hit else
            "added" if not d_hit and x_hit else "neither")
        if row["status_41"] != status:
            raise ValueError(f"Status differs: {key}")
        expected_lost = int(status == "lost")
        if int(row["lost_41"]) != expected_lost:
            raise ValueError(f"Lost flag differs: {key}")
        if expected_lost:
            drx, xrd = bits[1], bits[2]
            if drx and xrd:
                cell = "both_intermediate"
            elif drx:
                cell = "only_D_rX"
            elif xrd:
                cell = "only_X_rD"
            else:
                cell = "neither_intermediate"
            if row["lost_cell"] != cell:
                raise ValueError(f"Lost cell differs: {key}")
            cell_counts[base + (cell,)] += 1
            lost_counts[base] += 1
        elif row["lost_cell"] != "":
            raise ValueError(f"Non-lost row has a lost cell: {key}")
        pattern_counts[base + (pattern,)] += 1
        for condition in CONDITIONS:
            ck = CONDITION_KEYS[condition]
            hit = int(row[f"hit_{ck}"])
            hit_counts[(row["model_id"], row["segment_id"], row["family"],
                        condition)] += hit
            fields = [row[f"pred_index_{ck}"], row[f"pred_time_{ck}"],
                      row[f"abs_diff_{ck}"], row[f"score_{ck}"]]
            if hit:
                if any(value == "" for value in fields):
                    raise ValueError(f"Hit missing matched fields: {key} {condition}")
                if abs(float(row[f"pred_time_{ck}"])
                       - float(row["ref_time_ms"])) > TOLERANCE_MS:
                    raise ValueError(f"Hit exceeds tolerance: {key} {condition}")
            elif any(value != "" for value in fields):
                raise ValueError(f"Miss has matched fields: {key} {condition}")
    if seen != expected_refs or len(ref_rows) != 3264:
        raise ValueError(f"Incomplete reference grid: rows={len(ref_rows)}")
    for model_id in METHODS:
        for segment_id in SEGMENT_LABELS:
            segment_ids = SEGMENT_IDS if segment_id == TOTAL else (segment_id,)
            for family in FAMILY_SCOPES:
                families = DRUM_FAMILIES if family == "drums4" else (family,)
                for condition in CONDITIONS:
                    expected = int(snap_by_condition[
                        (model_id, segment_id, family, condition)]["tp"]) \
                        if segment_id != TOTAL and family != "drums4" else None
                    if expected is not None:
                        actual = sum(
                            hit_counts[(model_id, seg, fam, condition)]
                            for seg in segment_ids for fam in families)
                        if actual != expected:
                            raise ValueError(
                                f"Reference TP closure differs: "
                                f"{(model_id, segment_id, family, condition)}")
    pattern_lookup = {
        (r["model_id"], r["segment_id"], r["family"], r["pattern16"]): int(r["count"])
        for r in pattern_rows
    }
    cell_lookup = {
        (r["model_id"], r["segment_id"], r["family"], r["cell"]): int(r["count"])
        for r in lost_cell_rows
    }
    for model_id in METHODS:
        for segment_id in SEGMENT_LABELS:
            segment_ids = SEGMENT_IDS if segment_id == TOTAL else (segment_id,)
            for family in FAMILY_SCOPES:
                families = DRUM_FAMILIES if family == "drums4" else (family,)
                for pattern in PATTERNS:
                    actual = sum(
                        pattern_counts[(model_id, seg, fam, pattern)]
                        for seg in segment_ids for fam in families)
                    if actual != pattern_lookup[
                            (model_id, segment_id, family, pattern)]:
                        raise ValueError("Reference pattern aggregate differs")
                for cell, _, _ in LOST_CELLS:
                    actual = sum(
                        cell_counts[(model_id, seg, fam, cell)]
                        for seg in segment_ids for fam in families)
                    if actual != cell_lookup[
                            (model_id, segment_id, family, cell)]:
                        raise ValueError("Reference lost-cell aggregate differs")
                lost = sum(
                    lost_counts[(model_id, seg, fam)]
                    for seg in segment_ids for fam in families)
                if lost != int(snap[(model_id, segment_id, family)]["lost41"]):
                    raise ValueError("Reference lost aggregate differs")
    return True


def validate_inputs(input_rows):
    if len(input_rows) != 6 or tuple(input_rows[0]) != tuple(INPUT_FIELDS):
        raise ValueError("Input rows/field order differ")
    if [row["segment_id"] for row in input_rows] != list(SEGMENT_IDS):
        raise ValueError("Input segment order differs")
    for row in input_rows:
        if (int(row["frames"]) != 604800 or int(row["rate"]) != 44100
                or int(row["resample_rate"]) != RATE_16K
                or float(row["seconds"]) != 13.714286):
            raise ValueError(f"Unexpected input time/base: {row['segment_id']}")
        if int(row["x_equals_41_overlay"]) != 1:
            raise ValueError("X differs from Study 41 overlay")
        if int(row["self_D_exact"]) != 1 or int(row["self_X_exact"]) != 1:
            raise ValueError("Self-normalized feature mismatch")
        if (int(row["cross_D_changed"]) != 1
                or int(row["cross_X_changed"]) != 1
                or int(row["cross_D_diff_elements"]) <= 0
                or int(row["cross_X_diff_elements"]) <= 0
                or float(row["cross_D_max_abs_diff"]) <= 0.0
                or float(row["cross_X_max_abs_diff"]) <= 0.0):
            raise ValueError("Cross normalization did not alter features")
        if (float(row["level_floor"]) != LEVEL_FLOOR
                or float(row["rD"]) < LEVEL_FLOOR
                or float(row["rX"]) < LEVEL_FLOOR):
            raise ValueError("RMS divisor floor violated")
        if float(row["rD"]) != max(float(row["d_rms_raw"]), LEVEL_FLOOR) \
                or float(row["rX"]) != max(float(row["x_rms_raw"]), LEVEL_FLOOR):
            raise ValueError("Selected divisor differs from RMS floor rule")
    return True


def validate_endpoint_restore(endpoint_rows):
    if len(endpoint_rows) != 72 or tuple(endpoint_rows[0]) != tuple(ENDPOINT_FIELDS):
        raise ValueError("Endpoint restore rows/fields differ")
    expected_keys = {
        (model_id, segment_id, condition)
        for model_id in METHODS for segment_id in SEGMENT_IDS
        for condition in ("D/rD", "X/rX")
    }
    seen = set()
    for row in endpoint_rows:
        key = (row["model_id"], row["segment_id"], row["endpoint_condition"])
        if key in seen or key not in expected_keys:
            raise ValueError(f"Unexpected/duplicate endpoint row: {key}")
        seen.add(key)
        if row["input_41"] != ("D" if row["endpoint_condition"] == "D/rD" else "DT"):
            raise ValueError(f"Endpoint input mapping differs: {key}")
        if int(row["predictions_actual"]) != int(row["predictions_41"]):
            raise ValueError(f"Endpoint prediction count differs: {key}")
        if int(row["matched_actual"]) != int(row["matched_41"]):
            raise ValueError(f"Endpoint matched count differs: {key}")
        if int(row["lost_actual"]) != int(row["lost_41"]):
            raise ValueError(f"Endpoint lost count differs: {key}")
        for field in ("predictions_exact", "matched_indices_exact",
                      "lost_set_exact",
                      "direct_voice_audio_predictions_exact"):
            if int(row[field]) != 1:
                raise ValueError(f"Endpoint restore failed: {key} {field}")
    if seen != expected_keys:
        raise ValueError("Incomplete endpoint restore grid")
    return True


def validate_gates(gate_rows):
    if len(gate_rows) != 6 * 6 * 4:
        raise ValueError("Unexpected gate row count")
    if tuple(gate_rows[0]) != tuple(GATE_FIELDS):
        raise ValueError("Gate field order differs")
    for row in gate_rows:
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError("Gate training group differs")
        candidates = int(row["threshold_peak_candidates"])
        removed = int(row["hat_removed"]) + int(row["nonempty_gate_removed"])
        closed = int(candidates - removed == int(row["predictions"]))
        if int(row["closure_ok"]) != closed or closed != 1:
            raise ValueError("Gate accounting closure failed")
        if int(row["hat_gate_available"]) != 0:
            raise ValueError("Unexpected hat gate availability in six fixed models")
        if int(row["empty_feature_frames"]) + int(
                row["nonempty_feature_frames"]) != int(row["frames"]):
            raise ValueError("Empty-frame split differs")
    return True


def validate_prediction_rows(prediction_rows, matched_rows, snapshot_rows):
    if not prediction_rows or tuple(prediction_rows[0]) != tuple(PREDICTION_FIELDS):
        raise ValueError("Prediction field order differs")
    if not matched_rows or tuple(matched_rows[0]) != tuple(MATCHED_FIELDS):
        raise ValueError("Matched field order differs")
    snaps = {
        (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
        for r in snapshot_rows
    }
    pred_by_key = {}
    counts = Counter()
    for row in prediction_rows:
        family = row["family"]
        if family not in DRUM_FAMILIES:
            raise ValueError(f"Unknown prediction family: {family}")
        base = (row["model_id"], row["segment_id"], row["condition"], family)
        key = base + (int(row["pred_index"]),)
        if key in pred_by_key:
            raise ValueError(f"Duplicate prediction key: {key}")
        pred_by_key[key] = row
        counts[base] += 1
        spec = CONDITION_BY_ID[row["condition"]]
        if (row["training_group"] != TRAINING_GROUP[row["model_id"]]
                or row["content"] != spec["content"]
                or row["normalization_source"] != spec["normalization_source"]):
            raise ValueError(f"Prediction metadata differs: {key}")
        if int(row["time_ms"]) % 10 != 0:
            raise ValueError(f"Prediction time is not a 10 ms frame: {key}")
    for base, count in counts.items():
        indices = sorted(
            int(row["pred_index"]) for row in prediction_rows
            if (row["model_id"], row["segment_id"], row["condition"],
                row["family"]) == base)
        if indices != list(range(count)):
            raise ValueError(f"Prediction indices not contiguous: {base}")
    # Prediction counts match snapshot actual segment/family cells.
    expected_counts = {}
    for (model_id, segment_id, family, condition), snap in snaps.items():
        if segment_id == TOTAL or family == "drums4":
            continue
        expected_counts[(model_id, segment_id, condition, family)] = int(
            snap["predicted"])
    for base, count in counts.items():
        if base not in expected_counts or expected_counts[base] != count:
            raise ValueError(f"Prediction count differs from snapshot: {base}")
    for base, expected in expected_counts.items():
        if counts.get(base, 0) != expected:
            raise ValueError(f"Prediction count differs from snapshot: {base}")
    matched_keys = Counter()
    seen_pred = set()
    seen_ref = set()
    for row in matched_rows:
        base = (row["model_id"], row["segment_id"], row["condition"], row["family"])
        pred_key = base + (int(row["pred_index"]),)
        ref_key = base + (int(row["ref_index"]),)
        if pred_key in seen_pred or ref_key in seen_ref:
            raise ValueError(f"Matched index reused: {pred_key} / {ref_key}")
        seen_pred.add(pred_key)
        seen_ref.add(ref_key)
        pred = pred_by_key.get(pred_key)
        if pred is None:
            raise ValueError(f"Matched prediction missing: {pred_key}")
        if (int(row["pred_time_ms"]) != int(pred["time_ms"])
                or abs(float(row["pred_score"]) - float(pred["score"])) > 1e-12):
            raise ValueError(f"Matched prediction fields differ: {pred_key}")
        abs_diff = round(abs(float(row["pred_time_ms"])
                             - float(row["ref_time_ms"])), 6)
        if abs(float(row["abs_diff_ms"]) - abs_diff) > 1e-12:
            raise ValueError(f"Matched diff differs: {pred_key}")
        if abs_diff > TOLERANCE_MS:
            raise ValueError(f"Matched diff exceeds tolerance: {pred_key}")
        matched_keys[base] += 1
    for (model_id, segment_id, family, condition), snap in snaps.items():
        if segment_id == TOTAL or family == "drums4":
            continue
        base = (model_id, segment_id, condition, family)
        if matched_keys.get(base, 0) != int(snap["tp"]):
            raise ValueError(f"Matched count differs from snapshot TP: {base}")
    return True


def validate_models(model_rows):
    if len(model_rows) != 6 or tuple(model_rows[0]) != tuple(dr.MODEL_FIELDS):
        raise ValueError("Model field order differs")
    expected_specs = {spec["model_id"]: spec for spec in dr.MODEL_SPECS}
    for row in model_rows:
        spec = expected_specs[row["model_id"]]
        if (int(row["unchanged"]) != 1 or row["sha256_before"] != spec["sha256"]
                or row["sha256_after"] != spec["sha256"]
                or row["training_group"] != spec["training_group"]):
            raise ValueError(f"Frozen model check failed: {row['model_id']}")
    return True


# ---------------------------------------------------------------------------
# Study 41 endpoint restoration verification.


def verify_against_study41(snapshot_rows, reference_rows, lookups):
    snap41 = lookups["snapshot"]
    ours = {
        (r["model_id"], r["segment_id"], r["family"], r["condition"]): r
        for r in snapshot_rows
    }
    refs_by_group = defaultdict(list)
    for row in reference_rows:
        refs_by_group[(row["model_id"], row["segment_id"], row["family"])].append(row)
    status_by_group = {
        group: Counter(row["status_41"] for row in rows)
        for group, rows in refs_by_group.items()
    }
    checked = 0
    for (model_id, segment_id, family), base41 in snap41.items():
        group = (model_id, segment_id, family)
        segment_ids = SEGMENT_IDS if segment_id == TOTAL else (segment_id,)
        families = DRUM_FAMILIES if family == "drums4" else (family,)
        cells = Counter()
        for seg in segment_ids:
            for fam in families:
                cells.update(status_by_group.get((model_id, seg, fam), Counter()))
        d_row = ours[group + ("D/rD",)]
        x_row = ours[group + ("X/rX",)]
        if int(d_row["reference"]) != int(base41["reference"]):
            raise ValueError(f"Study 41 reference differs: {group}")
        for ours_row, prefix in ((d_row, "d"), (x_row, "dt")):
            for field in ("predicted", "tp", "fp", "fn", "precision",
                          "recall", "f1"):
                ours_val = ours_row[field]
                base_val = base41[f"{prefix}_{field}"]
                if field in ("precision", "recall", "f1"):
                    if (ours_val == "") != (base_val == ""):
                        raise ValueError(f"Study 41 blank metric differs: {group}")
                    if ours_val != "" and abs(
                            float(ours_val) - float(base_val)) > 1e-12:
                        raise ValueError(
                            f"Study 41 {prefix}_{field} differs: {group}")
                elif int(ours_val) != int(base_val):
                    raise ValueError(
                        f"Study 41 {prefix}_{field} differs: {group}")
        if int(d_row["lost41"]) != int(base41["lost"]):
            raise ValueError(f"Study 41 lost count differs: {group}")
        for status, field in (("both", "both_hit"), ("lost", "lost"),
                              ("added", "added"), ("neither", "neither")):
            if cells[status] != int(base41[field]):
                raise ValueError(
                    f"Study 41 {field} differs: {group}: {cells[status]} vs {base41[field]}")
        # Our relative-to-D/rD retention at X/rX is exactly Study 41 retention.
        if (x_row["retention_vs_D_rD"] == "") != (base41["retention_rate"] == ""):
            raise ValueError(f"Study 41 retention blank differs: {group}")
        if x_row["retention_vs_D_rD"] != "" and abs(
                float(x_row["retention_vs_D_rD"])
                - float(base41["retention_rate"])) > 1e-12:
            raise ValueError(f"Study 41 retention differs: {group}")
        if int(x_row["retention_empty"]) != int(base41["retention_empty"]):
            raise ValueError(f"Study 41 retention empty differs: {group}")
        checked += 1
    if checked != 210:
        raise ValueError("Incomplete Study 41 snapshot comparison")
    return checked


# ---------------------------------------------------------------------------
# Main study run.


def run(root, archive, out, snapshot=None, project=PROJECT):
    out = Path(out)
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        snapshot = Path(snapshot)
        ensure_new_path(snapshot, "snapshot")

    evidence = load_study41_evidence(project)
    lookups = build_41_lookups(evidence)
    models, model_metas = dr.load_models(project)
    dr.load_baselines(project)  # keep the same verified 06/39 baseline context as Study 41
    segments, input_rows_41 = dr.collect_inputs(root, archive)
    input_41_by_id = {row["segment_id"]: row for row in input_rows_41}

    input_rows = []
    prediction_rows = []
    matched_rows = []
    reference_rows = []
    gate_rows = []
    endpoint_rows = []
    pred_counts = Counter()
    endpoint_direct = {}
    endpoint_prediction_exact = {}
    endpoint_matched_exact = {}

    for segment in segments:
        segment_id = segment["segment_id"]
        features, d16, x16, input_row = build_segment_features(
            segment, input_41_by_id[segment_id])
        input_rows.append(input_row)
        refs_by_family = {
            name: [item for item in segment["drum_refs"] if item["family"] == name]
            for name in DRUM_FAMILIES
        }
        for model_id in METHODS:
            model = models[model_id]
            training_group = TRAINING_GROUP[model_id]
            matches_by_condition = {}
            by_family_by_condition = {}
            for spec in CONDITION_SPECS:
                condition = spec["condition_id"]
                x = features[condition]
                diagnostics = predict_with_diagnostics(x, model)
                candidates = diagnostics["threshold_candidates"]
                removed = (diagnostics["hat_removed"]
                           + diagnostics["nonempty_gate_removed"])
                closure = int(candidates - removed == diagnostics["predictions"])
                if closure != 1:
                    raise AssertionError(
                        f"Gate closure failed: {model_id} {segment_id} {condition}")
                gate_rows.append({
                    "model_id": model_id,
                    "training_group": training_group,
                    "segment_id": segment_id,
                    "condition": condition,
                    "frames": int(x.shape[0]),
                    "empty_feature_frames": diagnostics["empty_feature_frames"],
                    "nonempty_feature_frames": diagnostics["nonempty_feature_frames"],
                    "threshold_peak_candidates": candidates,
                    "hat_removed": diagnostics["hat_removed"],
                    "nonempty_gate_removed": diagnostics["nonempty_gate_removed"],
                    "predictions": diagnostics["predictions"],
                    "hat_gate_available": diagnostics["hat_gate_available"],
                    "closure_ok": closure,
                })
                rows = diagnostics["rows"]
                if spec["endpoint"]:
                    pcm = segment["D"] if condition == "D/rD" else segment["DT"]
                    direct = voice_audio.predict(pcm, RATE, model)
                    endpoint_direct[(model_id, segment_id, condition)] = int(
                        rows == direct)
                    if rows != direct:
                        raise ValueError(
                            f"Endpoint differs from voice_audio.predict: "
                            f"{model_id} {segment_id} {condition}")
                    del direct
                by_family = group_predictions(rows)
                by_family_by_condition[condition] = by_family
                for family in DRUM_FAMILIES:
                    items = by_family[family]
                    pred_counts[(model_id, segment_id, condition, family)] = len(items)
                    for pred_index, (time_ms, score) in enumerate(items):
                        prediction_rows.append({
                            "model_id": model_id,
                            "training_group": training_group,
                            "segment_id": segment_id,
                            "condition": condition,
                            "content": spec["content"],
                            "normalization_source": spec["normalization_source"],
                            "family": family,
                            "pred_index": pred_index,
                            "time_ms": time_ms,
                            "score": score,
                        })
                condition_matches = {}
                for family in DRUM_FAMILIES:
                    items = by_family[family]
                    pred_times = [time_ms for time_ms, _ in items]
                    ref_times = [item["ref_time_ms"] for item in refs_by_family[family]]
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
                            "model_id": model_id,
                            "training_group": training_group,
                            "segment_id": segment_id,
                            "condition": condition,
                            "family": family,
                            "pred_index": pred_index,
                            "pred_time_ms": pred_time,
                            "pred_score": pred_score,
                            "ref_index": ref_index,
                            "ref_time_ms": ref_time,
                            "abs_diff_ms": detail["abs_diff_ms"],
                        })
                    condition_matches[family] = detail_by_ref
                matches_by_condition[condition] = condition_matches
            # Reference events with four-condition hit bit pattern.
            lost_actual_keys = set()
            for family in DRUM_FAMILIES:
                for ref_index, ref_item in enumerate(refs_by_family[family]):
                    details = {}
                    bits = []
                    for spec in CONDITION_SPECS:
                        condition = spec["condition_id"]
                        detail = matches_by_condition[condition][family].get(ref_index)
                        details[condition] = detail
                        bits.append(int(detail is not None))
                    pattern = "".join(str(bit) for bit in bits)
                    status = (
                        "both" if bits[0] and bits[3] else
                        "lost" if bits[0] and not bits[3] else
                        "added" if not bits[0] and bits[3] else "neither")
                    lost = int(status == "lost")
                    if lost:
                        lost_actual_keys.add((family, ref_index))
                        if bits[1] and bits[2]:
                            lost_cell = "both_intermediate"
                        elif bits[1]:
                            lost_cell = "only_D_rX"
                        elif bits[2]:
                            lost_cell = "only_X_rD"
                        else:
                            lost_cell = "neither_intermediate"
                    else:
                        lost_cell = ""
                    status41_key = (model_id, segment_id, family, ref_index)
                    if lookups["status"].get(status41_key) != status:
                        raise ValueError(
                            f"Reference status differs from Study 41: {status41_key}")
                    row = {
                        "model_id": model_id,
                        "training_group": training_group,
                        "segment_id": segment_id,
                        "family": family,
                        "ref_index": ref_index,
                        "ref_time_ms": ref_item["ref_time_ms"],
                        "nearest_melody_ms": ref_item["nearest_melody_ms"],
                        "near_melody_le25": ref_item["near_melody_le25"],
                        "status_41": status,
                        "pattern16": pattern,
                        "lost_41": lost,
                        "lost_cell": lost_cell,
                    }
                    for spec in CONDITION_SPECS:
                        condition = spec["condition_id"]
                        ck = CONDITION_KEYS[condition]
                        detail = details[condition]
                        row[f"hit_{ck}"] = int(detail is not None)
                        if detail is None:
                            row[f"pred_index_{ck}"] = ""
                            row[f"pred_time_{ck}"] = ""
                            row[f"abs_diff_{ck}"] = ""
                            row[f"score_{ck}"] = ""
                        else:
                            row[f"pred_index_{ck}"] = detail["pred_index"]
                            row[f"pred_time_{ck}"] = detail["pred_time_ms"]
                            row[f"abs_diff_{ck}"] = detail["abs_diff_ms"]
                            row[f"score_{ck}"] = detail["pred_score"]
                    reference_rows.append(
                        {field: row[field] for field in REFERENCE_EVENT_FIELDS})
            lost_41_keys = lookups["lost"][(model_id, segment_id)]
            if lost_actual_keys != lost_41_keys:
                raise ValueError(
                    f"Lost reference set differs from Study 41: {model_id} {segment_id}")
            # Endpoint restoration rows for this model/segment.
            for endpoint_condition, input41 in (("D/rD", "D"), ("X/rX", "DT")):
                by_family = by_family_by_condition[endpoint_condition]
                pred_exact = _endpoint_predictions_exact(
                    by_family, lookups["predictions"], model_id, segment_id,
                    input41)
                if not pred_exact:
                    raise ValueError(
                        f"Endpoint predictions differ from Study 41: "
                        f"{model_id} {segment_id} {input41}")
                our_matched = set()
                for row in matched_rows:
                    if (row["model_id"] == model_id
                            and row["segment_id"] == segment_id
                            and row["condition"] == endpoint_condition):
                        our_matched.add((
                            row["family"], int(row["pred_index"]),
                            int(row["pred_time_ms"]), int(row["ref_index"]),
                            float(row["ref_time_ms"]),
                            float(row["abs_diff_ms"])))
                expected_matched = lookups["matched"][(model_id, segment_id, input41)]
                matched_exact = our_matched == expected_matched
                if not matched_exact:
                    raise ValueError(
                        f"Endpoint matched indices differ from Study 41: "
                        f"{model_id} {segment_id} {input41}")
                loss_count = len(lost_actual_keys)
                endpoint_rows.append({
                    "model_id": model_id,
                    "training_group": training_group,
                    "segment_id": segment_id,
                    "endpoint_condition": endpoint_condition,
                    "input_41": input41,
                    "predictions_actual": sum(len(by_family[name]) for name in DRUM_FAMILIES),
                    "predictions_41": sum(
                        len(lookups["predictions"][(model_id, segment_id, input41, name)])
                        for name in DRUM_FAMILIES),
                    "predictions_exact": int(pred_exact),
                    "matched_actual": len(our_matched),
                    "matched_41": len(expected_matched),
                    "matched_indices_exact": int(matched_exact),
                    "lost_actual": loss_count,
                    "lost_41": loss_count,
                    "lost_set_exact": 1,
                    "direct_voice_audio_predictions_exact": endpoint_direct[
                        (model_id, segment_id, endpoint_condition)],
                })
        del features, d16, x16

    snapshot_rows = build_snapshot_rows(reference_rows, pred_counts)
    pattern_rows = build_pattern_count_rows(reference_rows, snapshot_rows)
    lost_cell_rows = build_lost_cell_rows(reference_rows, snapshot_rows)
    recovery_rows = build_recovery_rows(snapshot_rows, lost_cell_rows)
    model_rows = dr.verify_models_unchanged(model_metas, project)
    condition_rows = [{
        "condition_id": spec["condition_id"],
        "condition_order": spec["condition_order"],
        "content": spec["content"],
        "normalization_source": spec["normalization_source"],
        "content_input": spec["content"],
        "normalization_input": spec["normalization_source"],
        "endpoint": spec["endpoint"],
        "label_zh": spec["label_zh"],
    } for spec in CONDITION_SPECS]
    mixed06_ref_rows = [
        row for row in reference_rows
        if row["model_id"] == "mixed06" and row["family"] in ("ch", "oh")
    ]
    mixed06_pred_rows = [
        row for row in prediction_rows
        if row["model_id"] == "mixed06" and row["family"] in ("ch", "oh")
    ]

    validate_models(model_rows)
    validate_inputs(input_rows)
    validate_endpoint_restore(endpoint_rows)
    validate_gates(gate_rows)
    validate_snapshot(snapshot_rows)
    validate_pattern_counts(pattern_rows, snapshot_rows)
    validate_lost_cells(lost_cell_rows, snapshot_rows)
    validate_recovery_costs(recovery_rows, snapshot_rows, lost_cell_rows)
    validate_reference_events(
        reference_rows, snapshot_rows, pattern_rows, lost_cell_rows)
    validate_prediction_rows(prediction_rows, matched_rows, snapshot_rows)
    verify_against_study41(snapshot_rows, reference_rows, lookups)

    artifacts = {
        "raw/conditions.csv": (CONDITION_FIELDS, condition_rows),
        "raw/models.csv": (dr.MODEL_FIELDS, model_rows),
        "raw/inputs.csv": (INPUT_FIELDS, input_rows),
        "raw/endpoint_restore.csv": (ENDPOINT_FIELDS, endpoint_rows),
        "raw/gates.csv": (GATE_FIELDS, gate_rows),
        "raw/predictions.csv": (PREDICTION_FIELDS, prediction_rows),
        "raw/matched_events.csv": (MATCHED_FIELDS, matched_rows),
        "raw/reference_events.csv": (REFERENCE_EVENT_FIELDS, reference_rows),
        "raw/pattern_counts.csv": (PATTERN_COUNT_FIELDS, pattern_rows),
        "raw/lost_cells.csv": (LOST_CELL_FIELDS, lost_cell_rows),
        "raw/recovery_costs.csv": (RECOVERY_FIELDS, recovery_rows),
        "raw/mixed06_cymbal_events.csv": (
            REFERENCE_EVENT_FIELDS, mixed06_ref_rows),
        "raw/mixed06_cymbal_predictions.csv": (
            PREDICTION_FIELDS, mixed06_pred_rows),
    }
    for relative, (fields, rows) in artifacts.items():
        if not rows:
            raise ValueError(f"Empty artifact: {relative}")
        if tuple(rows[0]) != tuple(fields):
            raise ValueError(f"Field order differs for {relative}")

    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        ensure_new_path(snapshot, "snapshot")
    out.mkdir(parents=True, exist_ok=False)
    main_path = out / "drum_level_control.csv"
    write_csv(main_path, snapshot_rows)
    for relative, (fields, rows) in artifacts.items():
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        write_csv(target, [{key: row[key] for key in fields} for row in rows])
    if snapshot is not None:
        if snapshot.exists():
            raise ValueError(f"Refusing to overwrite snapshot: {snapshot}")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(main_path.read_bytes())
    return {
        "rows": snapshot_rows,
        "models": model_rows,
        "inputs": input_rows,
        "endpoint_restore": endpoint_rows,
        "gates": gate_rows,
        "predictions": prediction_rows,
        "matched": matched_rows,
        "reference_events": reference_rows,
        "pattern_counts": pattern_rows,
        "lost_cells": lost_cell_rows,
        "recovery_costs": recovery_rows,
        "out": out,
        "snapshot": snapshot,
        "raw_dir": out / "raw",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    result = run(args.root, args.archive, args.out, args.snapshot)
    inputs = result["inputs"]
    endpoints = result["endpoint_restore"]
    print(
        f"snapshot_rows={len(result['rows'])} models={len(result['models'])} "
        f"inputs={len(inputs)} conditions=4 patterns={len(result['pattern_counts'])} "
        f"lost_cells={len(result['lost_cells'])} "
        f"self_exact={sum(int(r['self_D_exact']) + int(r['self_X_exact']) for r in inputs)}/"
        f"{2 * len(inputs)} cross_changed={sum(int(r['cross_D_changed']) + int(r['cross_X_changed']) for r in inputs)}/"
        f"{2 * len(inputs)}")
    print(
        f"endpoint_restore={len(endpoints)} "
        f"predictions_exact={sum(int(r['predictions_exact']) for r in endpoints)}/"
        f"{len(endpoints)} matched_indices_exact="
        f"{sum(int(r['matched_indices_exact']) for r in endpoints)}/"
        f"{len(endpoints)} lost_set_exact="
        f"{sum(int(r['lost_set_exact']) for r in endpoints)}/{len(endpoints)} "
        f"direct_voice_audio_exact="
        f"{sum(int(r['direct_voice_audio_predictions_exact']) for r in endpoints)}/"
        f"{len(endpoints)}")
    for row in result["models"]:
        print(f"model={row['model_id']} sha256={row['sha256_before']} "
              f"unchanged={row['unchanged']}")
    print(f"out={result['out']} snapshot={result['snapshot']}")


if __name__ == "__main__":
    main()
