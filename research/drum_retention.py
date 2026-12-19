"""Study 41: paired D / D+T / T intervention on the six Groove tests.

Study 39 compared pure-drum recordings of different duration with 8-bar
overlays.  This study keeps the exact 8-bar drum layer D and the exact same
scaled melody layer T as Study 06's overlay, asserts D+T equals that overlay
sample by sample, and compares the fixed synthetic-only and real-drum-trained
models on D, D+T and T.  No model is trained, tuned or recalibrated, and no
time alignment is performed.  Only original stereo inputs are evaluated:
for the two mono source recordings D is the mono resampled layer broadcast to
two channels, exactly as in the 06 overlay; there is no extra downmix input.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

import groove_data
import groove_eval
import listening
from listening import BAR, RATE
from onsets import matches
from reproduce import write_csv
from voice_audio import NAMES, predict
from voice_study import family as sample_family

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"

STUDY06_SNAPSHOT = "groove_eval.csv"
STUDY06_SHA256 = (
    "9cb5fee9447ecbe1f3843aee73e71ccc81b859f3b50d2a416d1d0d470462c91f")
STUDY39_SNAPSHOT = "groove_transfer.csv"
STUDY39_SHA256 = (
    "9ba82c1c5b415cb2c1315af642e0df804dea08a6fe1b76428f39affec7cc3bf9")
TEST_BARS = (1, 9, 25, 33, 41, 49)
TOLERANCE_MS = 25
INPUTS = ("D", "DT", "T")
DRUM_FAMILIES = ("kick", "snare", "oh", "ch")
TONAL_FAMILIES = ("bass", "piano", "lead")
ALL_FAMILIES = tuple(NAMES)
FAMILY_SCOPES = DRUM_FAMILIES + ("drums4",)
STRATA = ("all", "near_melody_le25", "other")
STRATUM_NEAR = "near_melody_le25"
STRATUM_OTHER = "other"
TOTAL = "TOTAL"
SEGMENT_IDS = tuple(groove_data.TEST)

MODEL_SPECS = (
    {
        "model_id": "orig",
        "role": "05原模型",
        "source_study": "05",
        "file": "local/voices.npz",
        "sha256": "4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace",
        "training": "05 synthetic sample combinations",
        "training_group": "synthetic_only",
        "uses_real_drums": 0,
        "uses_real_melody_overlay": 0,
    },
    {
        "model_id": "mono36",
        "role": "36单声道专用",
        "source_study": "36",
        "file": "local/paired-voice-36/models/mono.npz",
        "sha256": "6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5",
        "training": "36 synthetic seeds 11-14, downmix only, lambda 10",
        "training_group": "synthetic_only",
        "uses_real_drums": 0,
        "uses_real_melody_overlay": 0,
    },
    {
        "model_id": "joint36",
        "role": "36配对联合",
        "source_study": "36",
        "file": "local/paired-voice-36/models/joint.npz",
        "sha256": "b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26",
        "training": "36 synthetic seeds 11-14, stereo+downmix equal weight, lambda 20",
        "training_group": "synthetic_only",
        "uses_real_drums": 0,
        "uses_real_melody_overlay": 0,
    },
    {
        "model_id": "multi38",
        "role": "38五宽度单模型",
        "source_study": "38",
        "file": "local/width-voice-38/models/multi.npz",
        "sha256": "4dbab3c8d242ca9863ebc88b6fb1792207b9bc4fb2d04cc8957966120df2931c",
        "training": "38 synthetic seeds 11-14, five widths equal weight, lambda 50",
        "training_group": "synthetic_only",
        "uses_real_drums": 0,
        "uses_real_melody_overlay": 0,
    },
    {
        "model_id": "joint06",
        "role": "06联合(含真实鼓)",
        "source_study": "06",
        "file": "local/voices-joint.npz",
        "sha256": "af139ed343d7644a91c0fe411b7bd56a2e6e52b2464279454dbb8b7ba9cdafd3",
        "training": "05 synthetic + six real Groove train performances",
        "training_group": "real_drums_added",
        "uses_real_drums": 1,
        "uses_real_melody_overlay": 0,
    },
    {
        "model_id": "mixed06",
        "role": "06混合(含真实鼓与随机旋律)",
        "source_study": "06",
        "file": "local/voices-joint-mixed.npz",
        "sha256": "22eccf1a979fe102d9f735c9c9e0ce883160cb694831977c36ed11873adb25e7",
        "training": "06 joint + six real Groove train performances with random melody overlays",
        "training_group": "real_drums_and_mixed_added",
        "uses_real_drums": 1,
        "uses_real_melody_overlay": 1,
    },
)
METHODS = tuple(spec["model_id"] for spec in MODEL_SPECS)
TRAINING_GROUP = {spec["model_id"]: spec["training_group"] for spec in MODEL_SPECS}

SNAPSHOT_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "stratum",
    "tolerance_ms", "reference",
    "d_predicted", "d_tp", "d_fp", "d_fn", "d_precision", "d_recall", "d_f1",
    "dt_predicted", "dt_tp", "dt_fp", "dt_fn", "dt_precision", "dt_recall",
    "dt_f1", "both_hit", "lost", "added", "neither", "retention_denominator",
    "retention_rate", "retention_empty", "t_drum_false_positive",
    "t_coincidental_hits", "dt_t_hit_overlap",
)
MODEL_FIELDS = (
    "model_id", "role", "source_study", "file", "bytes", "expected_sha256",
    "sha256_before", "sha256_after", "unchanged", "training",
    "training_group", "uses_real_drums", "uses_real_melody_overlay",
)
INPUT_FIELDS = (
    "segment_id", "drummer", "bar", "source_frames", "source_rate",
    "source_channels", "source_mono", "source_pcm_sha256", "frames", "rate",
    "seconds", "d_channels", "t_channels", "dt_channels", "mono_broadcast",
    "d_different_samples", "d_max_abs_channel_diff", "d_identical_channels",
    "d_pcm_sha256", "t_pcm_sha256", "dt_pcm_sha256", "overlay_pcm_sha256",
    "dt_overlay_exact", "dt_overlay_max_abs_diff", "reference_exact",
    "overlay_reference_sha256", "rebuilt_reference_sha256", "scale",
    "melody_part_events", "melody_ref_count", "drum_ref_count",
    "near_melody_ref_count", "other_melody_ref_count",
)
ENDPOINT_FIELDS = (
    "model_id", "source_study", "source_snapshot", "source_method",
    "segment_id", "track", "family", "tolerance_ms", "baseline_seconds",
    "actual_seconds", "baseline_reference", "actual_reference",
    "baseline_predicted", "actual_predicted", "baseline_hits", "actual_hits",
    "baseline_false_positive", "actual_false_positive", "baseline_f1",
    "actual_f1", "match",
)
PREDICTION_FIELDS = (
    "model_id", "training_group", "segment_id", "input", "family",
    "pred_index", "time_ms", "score", "nearest_melody_ms",
    "near_melody_le25", "assigned_stratum",
)
REFERENCE_EVENT_FIELDS = (
    "model_id", "training_group", "segment_id", "family", "ref_index",
    "ref_time_ms", "nearest_melody_ms", "near_melody_le25", "status",
    "d_hit", "d_pred_index", "d_pred_time_ms", "d_abs_diff_ms",
    "dt_hit", "dt_pred_index", "dt_pred_time_ms", "dt_abs_diff_ms",
    "t_hit", "t_pred_index", "t_pred_time_ms", "t_abs_diff_ms",
    "dt_t_hit_overlap",
)
MATCHED_FIELDS = (
    "model_id", "training_group", "segment_id", "input", "family",
    "pred_index", "pred_time_ms", "ref_index", "ref_time_ms", "abs_diff_ms",
    "near_melody_le25", "note",
)
FAILURE_FIELDS = (
    "rule", "model_id", "training_group", "segment_id", "family", "stratum",
    "count_stratum", "ref_index", "ref_time_ms", "nearest_melody_ms",
    "near_melody_le25", "status", "d_hit", "d_pred_index",
    "d_pred_time_ms", "d_abs_diff_ms", "dt_hit", "dt_pred_index",
    "dt_pred_time_ms", "dt_abs_diff_ms", "t_hit", "t_pred_index",
    "t_pred_time_ms", "t_abs_diff_ms", "segment_family_reference",
    "segment_family_d_tp", "segment_family_dt_tp", "segment_family_both",
    "segment_family_lost", "segment_family_added", "segment_family_neither",
    "segment_family_retention_rate", "note",
)

_PROTECTED_OUTPUT_ROOTS = (
    DATA,
    PROJECT / "local" / "paired-voice-36",
    PROJECT / "local" / "width-voice-38",
    PROJECT / "local" / "voice-width-37",
    PROJECT / "local" / "mix-choice-34",
    PROJECT / "local" / "side-ablation-35",
    PROJECT / "local" / "groove-transfer-39",
    PROJECT / "local" / "pick-transfer-40",
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def pcm_sha256(pcm):
    array = np.ascontiguousarray(np.asarray(pcm, dtype="<f8"))
    return sha256_bytes(array.tobytes())


def reference_sha256(reference):
    payload = json.dumps(
        {key: [float(value) for value in reference[key]]
         for key in sorted(reference)},
        separators=(",", ":"), ensure_ascii=True)
    return sha256_bytes(payload.encode("utf-8"))


def _inside(path, root):
    try:
        path.relative_to(root.resolve())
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


def load_models(project=PROJECT):
    """Load and verify the six frozen models by digest and layout."""
    project = Path(project)
    models = {}
    metas = []
    for spec in MODEL_SPECS:
        path = project / spec["file"]
        if not path.is_file():
            raise ValueError(f"Missing frozen model: {path}")
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if digest != spec["sha256"]:
            raise ValueError(
                f"Unexpected model SHA-256 for {spec['model_id']}: {digest}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if set(archive.files) != {
                    "names", "center", "bias", "weights", "thresholds"}:
                raise ValueError(f"Unexpected model keys: {archive.files}")
            model = {key: np.array(archive[key]) for key in archive.files}
        if tuple(str(name) for name in model["names"]) != ALL_FAMILIES:
            raise ValueError("Incompatible model classes")
        expected_shapes = {
            "center": (672,), "bias": (7,), "weights": (672, 7),
            "thresholds": (7,),
        }
        for key, shape in expected_shapes.items():
            if model[key].shape != shape:
                raise ValueError(f"Unexpected {key} shape: {model[key].shape}")
            if not np.all(np.isfinite(model[key])):
                raise ValueError(f"Non-finite model array: {key}")
        models[spec["model_id"]] = model
        metas.append({
            "model_id": spec["model_id"],
            "role": spec["role"],
            "source_study": spec["source_study"],
            "file": spec["file"],
            "bytes": len(raw),
            "expected_sha256": spec["sha256"],
            "sha256_before": digest,
            "sha256_after": "",
            "unchanged": "",
            "training": spec["training"],
            "training_group": spec["training_group"],
            "uses_real_drums": spec["uses_real_drums"],
            "uses_real_melody_overlay": spec["uses_real_melody_overlay"],
        })
    return models, metas


def verify_models_unchanged(metas, project=PROJECT):
    """Re-hash models after inference and fail on any byte change."""
    project = Path(project)
    result = []
    for meta in metas:
        path = project / meta["file"]
        after = file_sha256(path)
        if after != meta["sha256_before"] or after != meta["expected_sha256"]:
            raise ValueError(f"Frozen model changed during evaluation: {path}")
        row = dict(meta)
        row["sha256_after"] = after
        row["unchanged"] = 1
        result.append(row)
    return result


def load_baselines(project=PROJECT):
    """Verify and load the fixed 06 and 39 historical snapshots."""
    project = Path(project)
    paths = {
        "06": (project / "research" / "data" / STUDY06_SNAPSHOT, STUDY06_SHA256),
        "39": (project / "research" / "data" / STUDY39_SNAPSHOT, STUDY39_SHA256),
    }
    local39 = project / "local" / "groove-transfer-39" / "build" / STUDY39_SNAPSHOT
    if local39.is_file() and file_sha256(local39) != STUDY39_SHA256:
        raise ValueError(f"Study 39 local snapshot differs: {local39}")
    loaded = {}
    for label, (path, expected) in paths.items():
        if not path.is_file():
            raise ValueError(f"Missing historical snapshot: {path}")
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if digest != expected:
            raise ValueError(f"Historical snapshot SHA-256 differs: {path}")
        loaded[label] = list(csv.DictReader(
            io.StringIO(raw.decode("utf-8-sig"))))
    return loaded


def match_indices(pred, ref, tol):
    """Study 06 ordered one-to-one matching, returning (pred, ref) indices.

    The greedy scan is identical to onsets.matches (earliest feasible pair);
    every call also asserts the count equals onsets.matches.  Both output
    indices are strictly unique and the tolerance boundary is inclusive.
    """
    if tol < 0:
        raise ValueError("Tolerance must be nonnegative")
    pred = list(pred)
    ref = list(ref)
    pred_order = sorted(range(len(pred)), key=lambda i: (pred[i], i))
    ref_order = sorted(range(len(ref)), key=lambda i: (ref[i], i))
    i = j = 0
    pairs = []
    while i < len(pred_order) and j < len(ref_order):
        delta = pred[pred_order[i]] - ref[ref_order[j]]
        if abs(delta) <= tol:
            pairs.append((pred_order[i], ref_order[j]))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    if len(pairs) != matches(pred, ref, tol):
        raise AssertionError("Indexed matching count differs from onsets.matches")
    if len({pair[0] for pair in pairs}) != len(pairs):
        raise AssertionError("Prediction index reused")
    if len({pair[1] for pair in pairs}) != len(pairs):
        raise AssertionError("Reference index reused")
    return pairs


def decompose_overlay(chart, sounds, bar, pcm, rate, reference):
    """Rebuild Study 06 overlay as D (drums) + T (scaled melody) exactly.

    D is the resample_poly output truncated to 8*BAR frames; for a one-channel
    source the mono layer is broadcast to two identical channels.  T is the
    same scaled melody layer as groove_eval.overlay.  The scale is computed on
    the pre-broadcast resampled array, matching groove_eval.overlay bit for bit.
    """
    source = np.asarray(pcm)
    if (source.ndim != 2 or source.shape[1] not in (1, 2) or not len(source)
            or not np.all(np.isfinite(source)) or rate <= 0):
        raise ValueError("Expected nonempty finite mono or stereo PCM")
    start, length = bar * BAR, 8 * BAR
    part = [(t - start, f, p) for t, f, p in chart
            if start <= t < start + length
            and sample_family(f) in TONAL_FAMILIES]
    pitched = listening.render(part, sounds, length)
    raw = resample_poly(source, RATE, rate, axis=0)[:length]
    if raw.shape != (length, source.shape[1]) or not np.all(np.isfinite(raw)):
        raise ValueError("Unexpected resampled drum layer")
    if not np.any(pitched) or not np.any(raw):
        raise ValueError("Need two nonempty eight-bar layers")
    # Same scale expression as groove_eval.overlay (raw is pre-broadcast).
    scale = np.sqrt(np.mean(raw ** 2) / np.mean(pitched ** 2))
    source_channels = int(source.shape[1])
    if source_channels == 1:
        drums = np.ascontiguousarray(
            np.repeat(np.asarray(raw, dtype=np.float64), 2, axis=1))
        broadcast = 1
        if not (np.array_equal(drums[:, 0], raw[:, 0])
                and np.array_equal(drums[:, 0], drums[:, 1])):
            raise AssertionError("Mono broadcast differs from source")
    else:
        drums = np.ascontiguousarray(np.asarray(raw, dtype=np.float64))
        broadcast = 0
    tonal = np.asarray(scale * pitched, dtype=np.float64)
    combined = drums + tonal
    if drums.shape != (length, 2) or tonal.shape != (length, 2):
        raise ValueError("Expected two-channel D, T and D+T layers")
    labels = {key: [t for t in times if t < length * 1000 / RATE]
              for key, times in reference.items()}
    for name in TONAL_FAMILIES:
        labels[name] = sorted({t * 1000 / RATE for t, f, _ in part
                               if sample_family(f) == name})
    return {
        "D": drums,
        "T": tonal,
        "DT": combined,
        "reference": labels,
        "part": part,
        "scale": float(scale),
        "length": length,
        "start": start,
        "source_channels": source_channels,
        "broadcast": broadcast,
        "raw": raw,
    }


def _nearest_ms(time_ms, candidates):
    if not candidates:
        return ""
    return round(float(min(abs(time_ms - item) for item in candidates)), 6)


def _nearest_raw(time_ms, candidates):
    if not candidates:
        return float("inf")
    return float(min(abs(time_ms - item) for item in candidates))


def collect_inputs(root, archive):
    """Verify 06 recordings/archive, build D/T/DT and assert exact overlay."""
    root = Path(root)
    records = groove_eval.verify(root)
    tests = [row for row in records if row["split"] == "test"]
    if [row["id"] for row in tests] != list(SEGMENT_IDS):
        raise ValueError("Test recordings or order differ from Study 06")
    charts, sounds = listening.load_archive(Path(archive))
    chart = charts["7KA"]
    segments, input_rows = [], []
    total_drums = total_melody = total_near = total_other = 0
    for bar, record in zip(TEST_BARS, tests, strict=True):
        segment_id = record["id"]
        drummer = segment_id.split("/")[0]
        pcm, rate, reference = groove_eval.recording(root, record)
        official_pcm, official_rate, official_ref = groove_eval.overlay(
            chart, sounds, bar, pcm, rate, reference)
        rebuilt = decompose_overlay(chart, sounds, bar, pcm, rate, reference)
        if official_rate != RATE:
            raise ValueError("Unexpected overlay rate")
        if not np.array_equal(rebuilt["DT"], official_pcm):
            max_diff = float(np.max(np.abs(rebuilt["DT"] - official_pcm)))
            raise ValueError(
                f"D+T differs from Study 06 overlay for {segment_id}: {max_diff}")
        if rebuilt["reference"] != official_ref:
            raise ValueError(f"Reference differs from Study 06 for {segment_id}")
        drums = rebuilt["D"]
        tonal = rebuilt["T"]
        combined = rebuilt["DT"]
        left, right = drums[:, 0], drums[:, 1]
        different = int(np.count_nonzero(left != right))
        max_diff = float(np.max(np.abs(left - right)))
        melody_times = sorted(t for name in TONAL_FAMILIES
                              for t in official_ref[name])
        drum_refs = []
        for name in DRUM_FAMILIES:
            for ref_index, ref_time in enumerate(official_ref[name]):
                nearest = _nearest_raw(ref_time, melody_times)
                near = int(nearest <= TOLERANCE_MS)
                drum_refs.append({
                    "segment_id": segment_id,
                    "drummer": drummer,
                    "family": name,
                    "ref_index": ref_index,
                    "ref_time_ms": ref_time,
                    "nearest_melody_ms": round(nearest, 6),
                    "near_melody_le25": near,
                    "stratum": STRATUM_NEAR if near else STRATUM_OTHER,
                })
        near_count = sum(item["near_melody_le25"] for item in drum_refs)
        other_count = len(drum_refs) - near_count
        total_drums += len(drum_refs)
        total_melody += len(melody_times)
        total_near += near_count
        total_other += other_count
        official_hash = reference_sha256(official_ref)
        rebuilt_hash = reference_sha256(rebuilt["reference"])
        input_row = {
            "segment_id": segment_id,
            "drummer": drummer,
            "bar": bar,
            "source_frames": int(len(pcm)),
            "source_rate": int(rate),
            "source_channels": int(pcm.shape[1]),
            "source_mono": int(pcm.shape[1] == 1),
            "source_pcm_sha256": pcm_sha256(pcm),
            "frames": int(len(drums)),
            "rate": int(RATE),
            "seconds": round(len(drums) / RATE, 6),
            "d_channels": int(drums.shape[1]),
            "t_channels": int(tonal.shape[1]),
            "dt_channels": int(combined.shape[1]),
            "mono_broadcast": int(rebuilt["broadcast"]),
            "d_different_samples": different,
            "d_max_abs_channel_diff": max_diff,
            "d_identical_channels": int(different == 0),
            "d_pcm_sha256": pcm_sha256(drums),
            "t_pcm_sha256": pcm_sha256(tonal),
            "dt_pcm_sha256": pcm_sha256(combined),
            "overlay_pcm_sha256": pcm_sha256(official_pcm),
            "dt_overlay_exact": int(np.array_equal(combined, official_pcm)),
            "dt_overlay_max_abs_diff": float(
                np.max(np.abs(combined - official_pcm))),
            "reference_exact": int(rebuilt["reference"] == official_ref),
            "overlay_reference_sha256": official_hash,
            "rebuilt_reference_sha256": rebuilt_hash,
            "scale": rebuilt["scale"],
            "melody_part_events": len(rebuilt["part"]),
            "melody_ref_count": len(melody_times),
            "drum_ref_count": len(drum_refs),
            "near_melody_ref_count": near_count,
            "other_melody_ref_count": other_count,
        }
        input_rows.append(input_row)
        segments.append({
            "segment_id": segment_id,
            "drummer": drummer,
            "bar": bar,
            "D": drums,
            "T": tonal,
            "DT": combined,
            "reference": official_ref,
            "drum_refs": drum_refs,
            "melody_refs": melody_times,
            "input_row": input_row,
        })
    if len(segments) != 6 or total_drums != 544 or total_melody != 708:
        raise ValueError(
            f"Unexpected reference totals: drums={total_drums}, melody={total_melody}")
    if total_near + total_other != total_drums:
        raise ValueError("Stratified reference counts do not close")
    return segments, input_rows


def predict_all(segments, models):
    """Run frozen voice_audio.predict on D, D+T and T for every model."""
    predictions = {}
    rows = []
    for segment in segments:
        segment_id = segment["segment_id"]
        predictions[segment_id] = {}
        for model_id in METHODS:
            model = models[model_id]
            predictions[segment_id][model_id] = {}
            for input_id in INPUTS:
                pcm = segment[input_id]
                events = predict(pcm, RATE, model)
                by_family = {}
                for name in ALL_FAMILIES:
                    items = [(int(t), float(score)) for t, f, score in events
                             if f == name]
                    items.sort(key=lambda item: (item[0], item[1]))
                    by_family[name] = items
                    for pred_index, (time_ms, score) in enumerate(items):
                        rows.append({
                            "model_id": model_id,
                            "training_group": TRAINING_GROUP[model_id],
                            "segment_id": segment_id,
                            "input": input_id,
                            "family": name,
                            "pred_index": pred_index,
                            "time_ms": time_ms,
                            "score": round(score, 6),
                            "nearest_melody_ms": "",
                            "near_melody_le25": "",
                            "assigned_stratum": "",
                        })
                predictions[segment_id][model_id][input_id] = by_family
    return predictions, rows


def analyze_events(segments, predictions):
    """Match D, D+T and T to the same 544 drum references with indices."""
    prediction_rows = []
    reference_rows = []
    matched_rows = []
    event_data = {}
    pred_data = {}
    for segment in segments:
        segment_id = segment["segment_id"]
        melody_times = segment["melody_refs"]
        refs_by_family = {name: [item for item in segment["drum_refs"]
                                 if item["family"] == name]
                          for name in DRUM_FAMILIES}
        for model_id in METHODS:
            training_group = TRAINING_GROUP[model_id]
            for name in DRUM_FAMILIES:
                ref_items = refs_by_family[name]
                ref_times = [item["ref_time_ms"] for item in ref_items]
                matches_by_input = {}
                matched_pred_to_ref = {}
                for input_id in INPUTS:
                    items = predictions[segment_id][model_id][input_id][name]
                    pred_times = [time_ms for time_ms, _ in items]
                    pairs = match_indices(pred_times, ref_times, TOLERANCE_MS)
                    ref_map = {}
                    pred_map = {}
                    for pred_index, ref_index in pairs:
                        pred_time = pred_times[pred_index]
                        ref_time = ref_times[ref_index]
                        detail = {
                            "pred_index": pred_index,
                            "pred_time_ms": pred_time,
                            "ref_index": ref_index,
                            "ref_time_ms": ref_time,
                            "abs_diff_ms": round(abs(pred_time - ref_time), 6),
                        }
                        ref_map[ref_index] = detail
                        pred_map[pred_index] = ref_index
                        matched_rows.append({
                            "model_id": model_id,
                            "training_group": training_group,
                            "segment_id": segment_id,
                            "input": input_id,
                            "family": name,
                            "pred_index": pred_index,
                            "pred_time_ms": pred_time,
                            "ref_index": ref_index,
                            "ref_time_ms": ref_time,
                            "abs_diff_ms": round(abs(pred_time - ref_time), 6),
                            "near_melody_le25": ref_items[ref_index][
                                "near_melody_le25"],
                            "note": ("coincidental_control"
                                     if input_id == "T" else "drum_match"),
                        })
                    matches_by_input[input_id] = ref_map
                    matched_pred_to_ref[input_id] = pred_map
                # Build event rows and prediction rows with stratum attribution.
                events = []
                for ref_index, ref_item in enumerate(ref_items):
                    d_match = matches_by_input["D"].get(ref_index)
                    dt_match = matches_by_input["DT"].get(ref_index)
                    t_match = matches_by_input["T"].get(ref_index)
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
                    event = {
                        **ref_item,
                        "status": status,
                        "d_hit": d_hit,
                        "dt_hit": dt_hit,
                        "t_hit": t_hit,
                        "d_match": d_match,
                        "dt_match": dt_match,
                        "t_match": t_match,
                        "dt_t_hit_overlap": int(dt_hit and t_hit),
                    }
                    events.append(event)
                    reference_rows.append({
                        "model_id": model_id,
                        "training_group": training_group,
                        "segment_id": segment_id,
                        "family": name,
                        "ref_index": ref_index,
                        "ref_time_ms": ref_item["ref_time_ms"],
                        "nearest_melody_ms": ref_item["nearest_melody_ms"],
                        "near_melody_le25": ref_item["near_melody_le25"],
                        "status": status,
                        "d_hit": d_hit,
                        "d_pred_index": "" if d_match is None else d_match["pred_index"],
                        "d_pred_time_ms": "" if d_match is None else d_match["pred_time_ms"],
                        "d_abs_diff_ms": "" if d_match is None else d_match["abs_diff_ms"],
                        "dt_hit": dt_hit,
                        "dt_pred_index": "" if dt_match is None else dt_match["pred_index"],
                        "dt_pred_time_ms": "" if dt_match is None else dt_match["pred_time_ms"],
                        "dt_abs_diff_ms": "" if dt_match is None else dt_match["abs_diff_ms"],
                        "t_hit": t_hit,
                        "t_pred_index": "" if t_match is None else t_match["pred_index"],
                        "t_pred_time_ms": "" if t_match is None else t_match["pred_time_ms"],
                        "t_abs_diff_ms": "" if t_match is None else t_match["abs_diff_ms"],
                        "dt_t_hit_overlap": int(dt_hit and t_hit),
                    })
                event_data[(model_id, segment_id, name)] = events
                for input_id in INPUTS:
                    items = predictions[segment_id][model_id][input_id][name]
                    pred_rows = []
                    for pred_index, (time_ms, score) in enumerate(items):
                        own_nearest = _nearest_raw(time_ms, melody_times)
                        own_near = int(own_nearest <= TOLERANCE_MS)
                        matched_ref = matched_pred_to_ref[input_id].get(pred_index)
                        if matched_ref is None:
                            assigned = STRATUM_NEAR if own_near else STRATUM_OTHER
                        else:
                            assigned = ref_items[matched_ref]["stratum"]
                        pred_row = {
                            "model_id": model_id,
                            "training_group": training_group,
                            "segment_id": segment_id,
                            "input": input_id,
                            "family": name,
                            "pred_index": pred_index,
                            "time_ms": time_ms,
                            "score": round(score, 6),
                            "nearest_melody_ms": (
                                "" if own_nearest == float("inf")
                                else round(own_nearest, 6)),
                            "near_melody_le25": own_near,
                            "assigned_stratum": assigned,
                            "_matched_ref_index": matched_ref,
                        }
                        pred_rows.append(pred_row)
                        prediction_rows.append({
                            key: pred_row[key] for key in PREDICTION_FIELDS})
                    pred_data[(model_id, segment_id, input_id, name)] = pred_rows
    return {
        "prediction_rows": prediction_rows,
        "reference_rows": reference_rows,
        "matched_rows": matched_rows,
        "event_data": event_data,
        "pred_data": pred_data,
    }


def _ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def _empty_counts():
    return {
        "reference": 0,
        "d_predicted": 0, "d_tp": 0, "d_fp": 0, "d_fn": 0,
        "dt_predicted": 0, "dt_tp": 0, "dt_fp": 0, "dt_fn": 0,
        "both_hit": 0, "lost": 0, "added": 0, "neither": 0,
        "t_drum_false_positive": 0, "t_coincidental_hits": 0,
        "dt_t_hit_overlap": 0,
    }


def _stratum_selected(value, stratum):
    return stratum == "all" or value == stratum


def aggregate_counts(event_data, pred_data, model_id, segment_ids, families,
                     stratum):
    counts = _empty_counts()
    for segment_id in segment_ids:
        for name in families:
            events = event_data[(model_id, segment_id, name)]
            for event in events:
                if not _stratum_selected(event["stratum"], stratum):
                    continue
                counts["reference"] += 1
                counts["d_tp"] += event["d_hit"]
                counts["dt_tp"] += event["dt_hit"]
                counts["dt_t_hit_overlap"] += event["dt_t_hit_overlap"]
                counts["t_coincidental_hits"] += event["t_hit"]
                if event["status"] == "both":
                    counts["both_hit"] += 1
                elif event["status"] == "lost":
                    counts["lost"] += 1
                elif event["status"] == "added":
                    counts["added"] += 1
                else:
                    counts["neither"] += 1
            for input_id, prefix in (("D", "d"), ("DT", "dt")):
                for pred in pred_data[(model_id, segment_id, input_id, name)]:
                    if _stratum_selected(pred["assigned_stratum"], stratum):
                        counts[prefix + "_predicted"] += 1
            for pred in pred_data[(model_id, segment_id, "T", name)]:
                if _stratum_selected(pred["assigned_stratum"], stratum):
                    counts["t_drum_false_positive"] += 1
    counts["d_fp"] = counts["d_predicted"] - counts["d_tp"]
    counts["dt_fp"] = counts["dt_predicted"] - counts["dt_tp"]
    counts["d_fn"] = counts["reference"] - counts["d_tp"]
    counts["dt_fn"] = counts["reference"] - counts["dt_tp"]
    return counts


def _metrics_from_counts(counts, prefix):
    reference = counts["reference"]
    predicted = counts[prefix + "_predicted"]
    tp = counts[prefix + "_tp"]
    fp = counts[prefix + "_fp"]
    fn = counts[prefix + "_fn"]
    if fp < 0 or fn < 0 or tp + fp != predicted or tp + fn != reference:
        raise AssertionError(f"Count closure failed for {prefix}: {counts}")
    return {
        prefix + "_predicted": predicted,
        prefix + "_tp": tp,
        prefix + "_fp": fp,
        prefix + "_fn": fn,
        prefix + "_precision": _ratio(tp, predicted),
        prefix + "_recall": _ratio(tp, reference),
        prefix + "_f1": _ratio(2 * tp, reference + predicted),
    }


def _build_row(model_id, segment_id, family, stratum, counts):
    if counts["both_hit"] + counts["lost"] != counts["d_tp"]:
        raise AssertionError("both+lost != D TP")
    if counts["both_hit"] + counts["added"] != counts["dt_tp"]:
        raise AssertionError("both+added != D+T TP")
    if counts["added"] + counts["neither"] != counts["d_fn"]:
        raise AssertionError("added+neither != D FN")
    if counts["lost"] + counts["neither"] != counts["dt_fn"]:
        raise AssertionError("lost+neither != D+T FN")
    if (counts["both_hit"] + counts["lost"] + counts["added"]
            + counts["neither"] != counts["reference"]):
        raise AssertionError("Four-cell table does not close to reference")
    denominator = counts["both_hit"] + counts["lost"]
    if denominator != counts["d_tp"]:
        raise AssertionError("Retention denominator differs from D TP")
    row = {
        "model_id": model_id,
        "training_group": TRAINING_GROUP[model_id],
        "segment_id": segment_id,
        "family": family,
        "stratum": stratum,
        "tolerance_ms": TOLERANCE_MS,
        "reference": counts["reference"],
    }
    row.update(_metrics_from_counts(counts, "d"))
    row.update(_metrics_from_counts(counts, "dt"))
    row.update({
        "both_hit": counts["both_hit"],
        "lost": counts["lost"],
        "added": counts["added"],
        "neither": counts["neither"],
        "retention_denominator": denominator,
        "retention_rate": _ratio(counts["both_hit"], denominator),
        "retention_empty": int(denominator == 0),
        "t_drum_false_positive": counts["t_drum_false_positive"],
        "t_coincidental_hits": counts["t_coincidental_hits"],
        "dt_t_hit_overlap": counts["dt_t_hit_overlap"],
    })
    if row["t_coincidental_hits"] > row["t_drum_false_positive"]:
        raise AssertionError("T coincidental hits exceed T false positives")
    if row["dt_t_hit_overlap"] > min(row["dt_tp"], row["t_coincidental_hits"]):
        raise AssertionError("D+T/T overlap exceeds component hits")
    return row


def build_snapshot_rows(event_data, pred_data):
    rows = []
    segment_sets = [(segment_id, (segment_id,)) for segment_id in SEGMENT_IDS]
    segment_sets.append((TOTAL, SEGMENT_IDS))
    family_sets = [(name, (name,)) for name in DRUM_FAMILIES]
    family_sets.append(("drums4", DRUM_FAMILIES))
    for model_id in METHODS:
        for segment_label, segment_ids in segment_sets:
            for family_label, families in family_sets:
                for stratum in STRATA:
                    counts = aggregate_counts(
                        event_data, pred_data, model_id, segment_ids, families,
                        stratum)
                    rows.append(_build_row(
                        model_id, segment_label, family_label, stratum,
                        counts))
    validate_snapshot(rows)
    return rows


def _additive_fields():
    return (
        "reference",
        "d_predicted", "d_tp", "d_fp", "d_fn",
        "dt_predicted", "dt_tp", "dt_fp", "dt_fn",
        "both_hit", "lost", "added", "neither",
        "t_drum_false_positive", "t_coincidental_hits", "dt_t_hit_overlap",
    )


def validate_snapshot(rows):
    """Check grid, unique keys, closures, retention blanks and additivity."""
    if not rows:
        raise ValueError("Empty snapshot")
    if tuple(rows[0]) != tuple(SNAPSHOT_FIELDS):
        raise ValueError("Snapshot field order differs")
    expected_keys = {
        (model_id, segment_id, family, stratum)
        for model_id in METHODS
        for segment_id in SEGMENT_IDS + (TOTAL,)
        for family in FAMILY_SCOPES
        for stratum in STRATA
    }
    by_key = {}
    for row in rows:
        key = (row["model_id"], row["segment_id"], row["family"],
               row["stratum"])
        if key in by_key or key not in expected_keys:
            raise ValueError(f"Unexpected or duplicate snapshot key: {key}")
        if int(row["tolerance_ms"]) != TOLERANCE_MS:
            raise ValueError("Unexpected tolerance")
        if row["training_group"] != TRAINING_GROUP[row["model_id"]]:
            raise ValueError("Training group differs")
        by_key[key] = row
        counts = {name: int(row[name]) for name in _additive_fields()}
        if any(value < 0 for value in counts.values()):
            raise ValueError(f"Negative count: {key}")
        if counts["both_hit"] + counts["lost"] != counts["d_tp"]:
            raise ValueError(f"D TP closure: {key}")
        if counts["both_hit"] + counts["added"] != counts["dt_tp"]:
            raise ValueError(f"D+T TP closure: {key}")
        if counts["added"] + counts["neither"] != counts["d_fn"]:
            raise ValueError(f"D FN closure: {key}")
        if counts["lost"] + counts["neither"] != counts["dt_fn"]:
            raise ValueError(f"D+T FN closure: {key}")
        if (counts["both_hit"] + counts["lost"] + counts["added"]
                + counts["neither"] != counts["reference"]):
            raise ValueError(f"Four-cell closure: {key}")
        if counts["d_tp"] + counts["d_fp"] != counts["d_predicted"]:
            raise ValueError(f"D predicted closure: {key}")
        if counts["dt_tp"] + counts["dt_fp"] != counts["dt_predicted"]:
            raise ValueError(f"D+T predicted closure: {key}")
        if counts["d_tp"] + counts["d_fn"] != counts["reference"]:
            raise ValueError(f"D reference closure: {key}")
        if counts["dt_tp"] + counts["dt_fn"] != counts["reference"]:
            raise ValueError(f"D+T reference closure: {key}")
        if int(row["retention_denominator"]) != counts["d_tp"]:
            raise ValueError(f"Retention denominator: {key}")
        empty = counts["d_tp"] == 0
        if int(row["retention_empty"]) != int(empty):
            raise ValueError(f"Retention empty flag: {key}")
        if empty:
            if row["retention_rate"] != "":
                raise ValueError(f"Retention should be blank: {key}")
        else:
            expected_rate = round(counts["both_hit"] / counts["d_tp"], 9)
            if row["retention_rate"] == "" or abs(
                    float(row["retention_rate"]) - expected_rate) > 1e-12:
                raise ValueError(f"Retention rate differs: {key}")
        for prefix in ("d", "dt"):
            for metric, numerator, denominator in (
                ("precision", counts[prefix + "_tp"],
                 counts[prefix + "_predicted"]),
                ("recall", counts[prefix + "_tp"], counts["reference"]),
                ("f1", 2 * counts[prefix + "_tp"],
                 counts["reference"] + counts[prefix + "_predicted"]),
            ):
                field = prefix + "_" + metric
                expected = _ratio(numerator, denominator)
                if expected == "":
                    if row[field] != "":
                        raise ValueError(f"{field} should be blank: {key}")
                elif row[field] == "" or abs(
                        float(row[field]) - expected) > 1e-12:
                    raise ValueError(f"{field} differs: {key}")
        if counts["t_coincidental_hits"] > counts["t_drum_false_positive"]:
            raise ValueError(f"T coincidental closure: {key}")
        if counts["dt_t_hit_overlap"] > min(
                counts["dt_tp"], counts["t_coincidental_hits"]):
            raise ValueError(f"D+T/T overlap closure: {key}")
    if set(by_key) != expected_keys or len(rows) != 630:
        raise ValueError(f"Incomplete snapshot grid: rows={len(rows)}")
    additive = _additive_fields()
    # near + other = all for every additive field.
    for model_id in METHODS:
        for segment_id in SEGMENT_IDS + (TOTAL,):
            for family in FAMILY_SCOPES:
                all_row = by_key[(model_id, segment_id, family, "all")]
                near_row = by_key[
                    (model_id, segment_id, family, STRATUM_NEAR)]
                other_row = by_key[
                    (model_id, segment_id, family, STRATUM_OTHER)]
                for name in additive:
                    if int(all_row[name]) != (
                            int(near_row[name]) + int(other_row[name])):
                        raise ValueError(
                            f"Stratum additivity differs: {name} "
                            f"{(model_id, segment_id, family)}")
        # TOTAL = sum of six segments.
        for family in FAMILY_SCOPES:
            for stratum in STRATA:
                total_row = by_key[(model_id, TOTAL, family, stratum)]
                parts = [by_key[(model_id, segment_id, family, stratum)]
                         for segment_id in SEGMENT_IDS]
                for name in additive:
                    if int(total_row[name]) != sum(
                            int(row[name]) for row in parts):
                        raise ValueError(
                            f"Segment total differs: {name} "
                            f"{(model_id, family, stratum)}")
        # drums4 = sum of four families.
        for segment_id in SEGMENT_IDS + (TOTAL,):
            for stratum in STRATA:
                micro = by_key[(model_id, segment_id, "drums4", stratum)]
                parts = [by_key[(model_id, segment_id, family, stratum)]
                         for family in DRUM_FAMILIES]
                for name in additive:
                    if int(micro[name]) != sum(
                            int(row[name]) for row in parts):
                        raise ValueError(
                            f"Family micro differs: {name} "
                            f"{(model_id, segment_id, stratum)}")
        total_ref = int(by_key[(model_id, TOTAL, "drums4", "all")][
            "reference"])
        if total_ref != 544:
            raise ValueError(f"Total drum reference differs: {model_id} {total_ref}")
        if int(by_key[(model_id, TOTAL, "drums4", STRATUM_NEAR)][
                "reference"]) + int(by_key[(model_id, TOTAL, "drums4",
                                           STRATUM_OTHER)]["reference"]) != 544:
            raise ValueError("Total near/other reference does not close")
    return True


def endpoint_alignment(segments, predictions, baselines):
    """Reproduce 39 original overlay and 06 joint/mixed rows from D+T."""
    rows39 = baselines["39"]
    rows06 = baselines["06"]
    lookup39 = {}
    for row in rows39:
        if (row["material"] == "overlay" and row["input"] == "original"
                and row["method"] in ("orig", "mono36", "joint36", "multi38")):
            key = (row["method"], row["segment_id"], row["family"],
                   int(row["tolerance_ms"]))
            if key in lookup39:
                raise ValueError(f"Duplicate 39 overlay baseline key: {key}")
            lookup39[key] = row
    lookup06 = {}
    for row in rows06:
        if row["track"].startswith("overlay/") and row["method"] in (
                "joint", "mixed"):
            segment_id = row["track"][len("overlay/"):]
            key = (row["method"], segment_id, row["family"],
                   int(row["tolerance_ms"]))
            if key in lookup06:
                raise ValueError(f"Duplicate 06 overlay baseline key: {key}")
            lookup06[key] = row
    if len(lookup39) != 336 or len(lookup06) != 168:
        raise ValueError(
            f"Unexpected baseline grid: 39={len(lookup39)} 06={len(lookup06)}")
    alignment = []
    for segment in segments:
        segment_id = segment["segment_id"]
        for model_id in METHODS:
            for family in ALL_FAMILIES:
                ref_times = segment["reference"].get(family, [])
                pred_times = [time_ms for time_ms, _ in
                              predictions[segment_id][model_id]["DT"][family]]
                for tolerance in (25, 50):
                    hits = matches(pred_times, ref_times, tolerance)
                    predicted = len(pred_times)
                    reference = len(ref_times)
                    actual_f1 = (
                        round(2 * hits / (reference + predicted), 6)
                        if reference + predicted else "")
                    if model_id in ("orig", "mono36", "joint36", "multi38"):
                        base = lookup39[(model_id, segment_id, family, tolerance)]
                        source_study = "39"
                        source_snapshot = STUDY39_SNAPSHOT
                        source_method = model_id
                        track = "overlay/" + segment_id
                    else:
                        base_method = "joint" if model_id == "joint06" else "mixed"
                        base = lookup06[
                            (base_method, segment_id, family, tolerance)]
                        source_study = "06"
                        source_snapshot = STUDY06_SNAPSHOT
                        source_method = base_method
                        track = "overlay/" + segment_id
                    base_f1 = base["f1"].strip()
                    if base_f1 == "":
                        base_f1_norm = ""
                    else:
                        base_f1_norm = round(float(base_f1), 6)
                    expected = {
                        "seconds": round(float(base["seconds"]), 6),
                        "reference": int(base["reference"]),
                        "predicted": int(base["predicted"]),
                        "hits": int(base["hits"]),
                        "false_positive": int(base["false_positive"]),
                        "f1": base_f1_norm,
                    }
                    actual = {
                        "seconds": round(len(segment["DT"]) / RATE, 6),
                        "reference": reference,
                        "predicted": predicted,
                        "hits": hits,
                        "false_positive": predicted - hits,
                        "f1": actual_f1,
                    }
                    match = int(expected == actual)
                    if not match:
                        raise ValueError(
                            f"Endpoint alignment differs: {model_id} "
                            f"{segment_id} {family} {tolerance}: "
                            f"expected={expected} actual={actual}")
                    alignment.append({
                        "model_id": model_id,
                        "source_study": source_study,
                        "source_snapshot": source_snapshot,
                        "source_method": source_method,
                        "segment_id": segment_id,
                        "track": track,
                        "family": family,
                        "tolerance_ms": tolerance,
                        "baseline_seconds": expected["seconds"],
                        "actual_seconds": actual["seconds"],
                        "baseline_reference": expected["reference"],
                        "actual_reference": actual["reference"],
                        "baseline_predicted": expected["predicted"],
                        "actual_predicted": actual["predicted"],
                        "baseline_hits": expected["hits"],
                        "actual_hits": actual["hits"],
                        "baseline_false_positive": expected["false_positive"],
                        "actual_false_positive": actual["false_positive"],
                        "baseline_f1": expected["f1"],
                        "actual_f1": actual["f1"],
                        "match": match,
                    })
    if len(alignment) != 504 or sum(
            int(row["match"]) for row in alignment) != 504:
        raise ValueError("Endpoint alignment grid incomplete")
    return alignment


def _failure_detail(rule, model_id, event, segment_family_row,
                    count_stratum, note):
    def _match_fields(prefix, match):
        if match is None:
            return {
                prefix + "_hit": 0,
                prefix + "_pred_index": "",
                prefix + "_pred_time_ms": "",
                prefix + "_abs_diff_ms": "",
            }
        return {
            prefix + "_hit": 1,
            prefix + "_pred_index": match["pred_index"],
            prefix + "_pred_time_ms": match["pred_time_ms"],
            prefix + "_abs_diff_ms": match["abs_diff_ms"],
        }
    row = {
        "rule": rule,
        "model_id": model_id,
        "training_group": TRAINING_GROUP[model_id],
        "segment_id": event["segment_id"],
        "family": event["family"],
        "stratum": event["stratum"],
        "count_stratum": count_stratum,
        "ref_index": event["ref_index"],
        "ref_time_ms": event["ref_time_ms"],
        "nearest_melody_ms": event["nearest_melody_ms"],
        "near_melody_le25": event["near_melody_le25"],
        "status": event["status"],
    }
    row.update(_match_fields("d", event["d_match"]))
    row.update(_match_fields("dt", event["dt_match"]))
    row.update(_match_fields("t", event["t_match"]))
    row.update({
        "segment_family_reference": int(segment_family_row["reference"]),
        "segment_family_d_tp": int(segment_family_row["d_tp"]),
        "segment_family_dt_tp": int(segment_family_row["dt_tp"]),
        "segment_family_both": int(segment_family_row["both_hit"]),
        "segment_family_lost": int(segment_family_row["lost"]),
        "segment_family_added": int(segment_family_row["added"]),
        "segment_family_neither": int(segment_family_row["neither"]),
        "segment_family_retention_rate": segment_family_row[
            "retention_rate"],
        "note": note,
    })
    return row


def failure_rows(event_data, snapshot_rows):
    """Deterministic failure examples for lost, originally missed and added."""
    by_key = {(row["model_id"], row["segment_id"], row["family"],
               row["stratum"]): row for row in snapshot_rows}
    output = []

    def first_event(model_id, segment_id, family, predicate, stratum="all"):
        events = event_data[(model_id, segment_id, family)]
        for event in events:
            if stratum != "all" and event["stratum"] != stratum:
                continue
            if predicate(event):
                return event
        return None

    def add_rule(rule, model_id, segment_id, family, predicate, stratum,
                 note):
        event = first_event(model_id, segment_id, family, predicate, stratum)
        if event is None:
            return
        detail_row = by_key[(model_id, segment_id, family, stratum)]
        output.append(_failure_detail(
            rule, model_id, event, detail_row, stratum, note))

    segment_index = {segment: i for i, segment in enumerate(SEGMENT_IDS)}
    family_index = {name: i for i, name in enumerate(DRUM_FAMILIES)}
    for model_id in METHODS:
        # Per-family deterministic worst segment and first event in it.
        for family in DRUM_FAMILIES:
            specs = (
                ("worst_lost_segment_family", "lost",
                 lambda event: event["status"] == "lost"),
                ("worst_original_miss_segment_family", "neither",
                 lambda event: event["status"] == "neither"),
                ("worst_added_segment_family", "added",
                 lambda event: event["status"] == "added"),
            )
            for rule, field, predicate in specs:
                candidates = [
                    (by_key[(model_id, segment_id, family, "all")],
                     segment_id)
                    for segment_id in SEGMENT_IDS
                ]
                best_row, best_segment = min(
                    candidates,
                    key=lambda item: (-int(item[0][field]),
                                      segment_index[item[1]]))
                if int(best_row[field]) == 0:
                    continue
                add_rule(
                    rule, model_id, best_segment, family, predicate, "all",
                    f"max {field} across six segments; "
                    f"{field}={best_row[field]} "
                    f"of reference={best_row['reference']} "
                    f"in this segment/family")
        # Overall worst segment/family per transition type and stratum.
        for rule, field, predicate, stratum in (
            ("worst_lost_family_segment", "lost",
             lambda event: event["status"] == "lost", "all"),
            ("worst_original_miss_family_segment", "neither",
             lambda event: event["status"] == "neither", "all"),
            ("worst_added_family_segment", "added",
             lambda event: event["status"] == "added", "all"),
            ("worst_near_melody_lost_family_segment", "lost",
             lambda event: event["status"] == "lost", STRATUM_NEAR),
            ("worst_other_lost_family_segment", "lost",
             lambda event: event["status"] == "lost", STRATUM_OTHER),
        ):
            candidates = []
            for segment_id in SEGMENT_IDS:
                for family in DRUM_FAMILIES:
                    row = by_key[(model_id, segment_id, family, stratum)]
                    candidates.append((row, segment_id, family))
            best_row, best_segment, best_family = min(
                candidates,
                key=lambda item: (
                    -int(item[0][field]),
                    segment_index[item[1]],
                    family_index[item[2]]))
            if int(best_row[field]) == 0:
                continue
            add_rule(
                rule, model_id, best_segment, best_family, predicate, stratum,
                f"max {field} across segment/family; stratum={stratum}; "
                f"{field}={best_row[field]} "
                f"of reference={best_row['reference']} "
                f"in this segment/family/stratum")
    return output


def build_artifacts(alignment, input_rows, model_rows, analysis, snapshot_rows):
    return {
        "raw/models.csv": (MODEL_FIELDS, model_rows),
        "raw/inputs.csv": (INPUT_FIELDS, input_rows),
        "raw/endpoint_alignment.csv": (ENDPOINT_FIELDS, alignment),
        "raw/predictions.csv": (PREDICTION_FIELDS, analysis["prediction_rows"]),
        "raw/reference_events.csv": (
            REFERENCE_EVENT_FIELDS, analysis["reference_rows"]),
        "raw/matched_events.csv": (MATCHED_FIELDS, analysis["matched_rows"]),
        "raw/failures.csv": (
            FAILURE_FIELDS,
            failure_rows(analysis["event_data"], snapshot_rows)),
    }


def run(root, archive, out, snapshot=None, project=PROJECT):
    """Validate frozen inputs, run paired intervention and write new outputs."""
    out = Path(out)
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        snapshot = Path(snapshot)
        ensure_new_path(snapshot, "snapshot")
    baselines = load_baselines(project)
    models, model_metas = load_models(project)
    segments, input_rows = collect_inputs(root, archive)
    predictions, _ = predict_all(segments, models)
    analysis = analyze_events(segments, predictions)
    alignment = endpoint_alignment(segments, predictions, baselines)
    snapshot_rows = build_snapshot_rows(
        analysis["event_data"], analysis["pred_data"])
    model_rows = verify_models_unchanged(model_metas, project)
    artifacts = build_artifacts(
        alignment, input_rows, model_rows, analysis, snapshot_rows)
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        ensure_new_path(snapshot, "snapshot")
    out.mkdir(parents=True, exist_ok=False)
    main_path = out / "drum_retention.csv"
    write_csv(main_path, snapshot_rows)
    raw_dir = out / "raw"
    for relative, (fields, art_rows) in artifacts.items():
        if not art_rows:
            raise ValueError(f"Empty artifact: {relative}")
        if tuple(art_rows[0]) != tuple(fields):
            raise ValueError(f"Field order differs for {relative}")
        write_csv(out / relative, [
            {key: row[key] for key in fields} for row in art_rows])
    if snapshot is not None:
        if snapshot.exists():
            raise ValueError(f"Refusing to overwrite snapshot: {snapshot}")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(main_path.read_bytes())
    return {
        "rows": snapshot_rows,
        "models": model_rows,
        "inputs": input_rows,
        "alignment": alignment,
        "failures": artifacts["raw/failures.csv"][1],
        "out": out,
        "snapshot": snapshot,
        "raw_dir": raw_dir,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    result = run(args.root, args.archive, args.out, args.snapshot)
    alignment = result["alignment"]
    print(f"snapshot_rows={len(result['rows'])} "
          f"models={len(result['models'])} "
          f"inputs={len(result['inputs'])} "
          f"endpoint_match={sum(int(r['match']) for r in alignment)}/"
          f"{len(alignment)} failures={len(result['failures'])}")
    for row in result["models"]:
        print(f"model={row['model_id']} sha256={row['sha256_before']} "
              f"unchanged={row['unchanged']}")
    print(f"out={result['out']} snapshot={result['snapshot']}")


if __name__ == "__main__":
    main()
