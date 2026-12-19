"""Study 39: frozen First Time models transferred to the six Groove tests.

Strictly reuses Study 06's groove_eval.verify, recording, overlay and score on
the six archived test recordings and original bar map (1, 9, 25, 33, 41, 49).
No model is trained, tuned or recalibrated; Study 06's joint/mixed models are
not loaded.  Four existing models are frozen by file SHA-256: original,
Study 36 mono/joint and Study 38 multi.  Pure drum and overlay materials are
each scored on their original PCM and on left/right mean duplicated to two
channels.  A one-channel source keeps its single channel for the original
input and is marked degenerate for the downmix.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

import groove_data
import groove_eval
import listening
from reproduce import write_csv
from voice_audio import NAMES

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"
STUDY06_SNAPSHOT = "groove_eval.csv"
STUDY06_SHA256 = (
    "9cb5fee9447ecbe1f3843aee73e71ccc81b859f3b50d2a416d1d0d470462c91f")
TEST_BARS = (1, 9, 25, 33, 41, 49)
MATERIALS = ("drums", "overlay")
INPUTS = ("original", "mono")
TOLERANCES = (25, 50)
DRUM_FAMILIES = ("kick", "snare", "oh", "ch")
TONAL_FAMILIES = ("bass", "piano", "lead")
SCOPES_BY_MATERIAL = {
    "drums": ("drums4", "drums_nondrum_outputs"),
    "overlay": ("all7", "drums4", "tonal3"),
}
SCOPE_FAMILIES = {
    "drums4": DRUM_FAMILIES,
    "tonal3": TONAL_FAMILIES,
    "all7": tuple(NAMES),
    "drums_nondrum_outputs": TONAL_FAMILIES,
}

MODEL_SPECS = (
    {
        "model_id": "orig",
        "role": "原模型（05冻结）",
        "source_study": "05",
        "file": "local/voices.npz",
        "sha256": "4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace",
        "training": "05 synthetic sample combinations",
    },
    {
        "model_id": "mono36",
        "role": "36单声道专用",
        "source_study": "36",
        "file": "local/paired-voice-36/models/mono.npz",
        "sha256": "6ac0bc5ec375eac708e18c2614b209d4cb521f90812665143dd32e14a68f88b5",
        "training": "36 synthetic seeds 11-14, downmix only, lambda 10",
    },
    {
        "model_id": "joint36",
        "role": "36配对联合",
        "source_study": "36",
        "file": "local/paired-voice-36/models/joint.npz",
        "sha256": "b2f71794db9556dd2898f66edbfdbb174a8d0e71fff5f248658e94c305f9ac26",
        "training": "36 synthetic seeds 11-14, stereo+downmix equal weight, lambda 20",
    },
    {
        "model_id": "multi38",
        "role": "38五宽度单模型",
        "source_study": "38",
        "file": "local/width-voice-38/models/multi.npz",
        "sha256": "4dbab3c8d242ca9863ebc88b6fb1792207b9bc4fb2d04cc8957966120df2931c",
        "training": "38 synthetic seeds 11-14, five widths equal weight, lambda 50",
    },
)
METHODS = tuple(spec["model_id"] for spec in MODEL_SPECS)

SCORE_FIELDS = (
    "segment_id", "drummer", "material", "track", "input", "method",
    "family", "tolerance_ms", "seconds", "reference", "predicted", "hits",
    "false_positive", "f1",
)
CHANNEL_FIELDS = (
    "segment_id", "drummer", "material", "track", "frames", "rate", "seconds",
    "source_channels", "different_samples", "max_abs_channel_diff",
    "identical_channels", "source_mono", "original_channels", "mono_channels",
    "downmix_degenerate", "source_pcm_sha256", "original_pcm_sha256",
    "mono_pcm_sha256",
)
MODEL_FIELDS = (
    "model_id", "role", "source_study", "file", "bytes", "expected_sha256",
    "sha256_before", "sha256_after", "unchanged", "training",
)
SUMMARY_FIELDS = (
    "material", "method", "input", "tolerance_ms", "scope", "reference",
    "predicted", "hits", "false_positive", "false_negative", "precision",
    "recall", "f1",
)
NONDRUM_FIELDS = (
    "segment_id", "drummer", "method", "input", "tolerance_ms", "family",
    "reference", "predicted", "hits", "false_positive",
)
DRUMMER_FIELDS = (
    "drummer", "segment_id", "material", "method", "input", "tolerance_ms",
    "scope", "reference", "predicted", "hits", "false_positive",
    "false_negative", "precision", "recall", "f1", "delta_hits",
    "delta_predicted", "delta_false_positive", "delta_false_negative",
    "delta_f1",
)
FAILURE_FIELDS = (
    "case", "method", "input", "tolerance_ms", "material", "segment_id",
    "drummer", "track", "family", "reference", "predicted", "hits",
    "false_positive", "false_negative", "note",
)
BASELINE_FIELDS = (
    "track", "family", "tolerance_ms", "baseline_seconds", "actual_seconds",
    "baseline_reference", "actual_reference", "baseline_predicted",
    "actual_predicted", "baseline_hits", "actual_hits",
    "baseline_false_positive", "actual_false_positive", "baseline_f1",
    "actual_f1", "match",
)

_PROTECTED_OUTPUT_ROOTS = (
    DATA,
    PROJECT / "local" / "paired-voice-36",
    PROJECT / "local" / "width-voice-38",
    PROJECT / "local" / "voice-width-37",
    PROJECT / "local" / "mix-choice-34",
    PROJECT / "local" / "side-ablation-35",
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def pcm_sha256(pcm):
    array = np.ascontiguousarray(np.asarray(pcm, dtype="<f8"))
    return sha256_bytes(array.tobytes())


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
    """Load and verify the four frozen models by file digest and layout."""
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
        if tuple(str(name) for name in model["names"]) != tuple(NAMES):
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


def downmix_stereo(pcm):
    """Left/right mean duplicated into two identical float64 channels."""
    source = np.asarray(pcm)
    if (source.ndim != 2 or source.shape[1] not in (1, 2)
            or not len(source) or not np.all(np.isfinite(source))):
        raise ValueError("Expected nonempty finite mono or stereo PCM")
    audio = np.asarray(source, dtype=np.float64)
    mean = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
    return np.ascontiguousarray(
        np.repeat(mean[:, None], 2, axis=1), dtype=np.float64)


def prepare_inputs(pcm):
    """Return original (channels preserved) and duplicated stereo downmix."""
    source = np.asarray(pcm)
    if (source.ndim != 2 or source.shape[1] not in (1, 2)
            or not len(source) or not np.all(np.isfinite(source))):
        raise ValueError("Expected nonempty finite mono or stereo PCM")
    channels = int(source.shape[1])
    if channels == 2:
        left = np.asarray(source[:, 0], dtype=np.float64)
        right = np.asarray(source[:, 1], dtype=np.float64)
        different = int(np.count_nonzero(left != right))
        max_diff = float(np.max(np.abs(left - right)))
    else:
        different = 0
        max_diff = 0.0
    mono = downmix_stereo(source)
    diagnostics = {
        "frames": len(source),
        "source_channels": channels,
        "different_samples": different,
        "max_abs_channel_diff": max_diff,
        "identical_channels": int(different == 0),
        "source_mono": int(channels == 1),
        "original_channels": channels,
        "mono_channels": int(mono.shape[1]),
        "downmix_degenerate": int(channels == 1),
        "source_pcm_sha256": pcm_sha256(source),
        "original_pcm_sha256": pcm_sha256(source),
        "mono_pcm_sha256": pcm_sha256(mono),
    }
    inputs = {"original": source, "mono": mono}
    return inputs, diagnostics


def validate_closure(rows):
    """Check exact 6x2x2x4x7x2 grid, keys and count closure."""
    expected_ids = list(groove_data.TEST)
    expected_keys = {
        (segment, material, input_id, method, family, tolerance)
        for segment in expected_ids
        for material in MATERIALS
        for input_id in INPUTS
        for method in METHODS
        for family in NAMES
        for tolerance in TOLERANCES
    }
    seen = set()
    for row in rows:
        key = (row["segment_id"], row["material"], row["input"],
               row["method"], row["family"], int(row["tolerance_ms"]))
        if key in seen or key not in expected_keys:
            raise ValueError(f"Unexpected or duplicate score key: {key}")
        seen.add(key)
        expected_track = (row["segment_id"] if row["material"] == "drums"
                          else "overlay/" + row["segment_id"])
        if row["track"] != expected_track:
            raise ValueError(f"Track mapping differs: {row}")
        if row["drummer"] != row["segment_id"].split("/")[0]:
            raise ValueError(f"Drummer mapping differs: {row}")
        reference = int(row["reference"])
        predicted = int(row["predicted"])
        hits = int(row["hits"])
        false_positive = int(row["false_positive"])
        if not (0 <= hits <= min(reference, predicted)):
            raise ValueError(f"Invalid hit count: {row}")
        if false_positive != predicted - hits:
            raise ValueError(f"False-positive closure differs: {row}")
        if row["material"] == "drums" and row["family"] in TONAL_FAMILIES:
            if reference != 0 or hits != 0:
                raise ValueError(f"Tonal reference on pure drums: {row}")
    if seen != expected_keys or len(rows) != 1344:
        raise ValueError(
            f"Incomplete grid: rows={len(rows)}, keys={len(seen)}")
    return True


def collect_scores(root, archive, models):
    """Run Study 06 verify/recording/overlay/score over the six test rows."""
    root = Path(root)
    records = groove_eval.verify(root)
    tests = [row for row in records if row["split"] == "test"]
    if [row["id"] for row in tests] != list(groove_data.TEST):
        raise ValueError("Test recordings or order differ from Study 06")
    charts, sounds = listening.load_archive(Path(archive))
    chart = charts["7KA"]
    rows, channels = [], []
    for bar, record in zip(TEST_BARS, tests, strict=True):
        segment = record["id"]
        drummer = segment.split("/")[0]
        pcm, rate, reference = groove_eval.recording(root, record)
        overlay_pcm, overlay_rate, overlay_ref = groove_eval.overlay(
            chart, sounds, bar, pcm, rate, reference)
        material_data = (
            ("drums", pcm, rate, reference, segment),
            ("overlay", overlay_pcm, overlay_rate, overlay_ref,
             "overlay/" + segment),
        )
        for material, material_pcm, material_rate, material_ref, track in material_data:
            inputs, diagnostics = prepare_inputs(material_pcm)
            channel_row = {
                "segment_id": segment,
                "drummer": drummer,
                "material": material,
                "track": track,
                "frames": diagnostics["frames"],
                "rate": material_rate,
                "seconds": round(diagnostics["frames"] / material_rate, 6),
                **{key: diagnostics[key] for key in (
                    "source_channels", "different_samples",
                    "max_abs_channel_diff", "identical_channels",
                    "source_mono", "original_channels", "mono_channels",
                    "downmix_degenerate", "source_pcm_sha256",
                    "original_pcm_sha256", "mono_pcm_sha256")},
            }
            channels.append(channel_row)
            for input_id in INPUTS:
                scored = list(groove_eval.score(
                    track, inputs[input_id], material_rate, material_ref,
                    models))
                for score_row in scored:
                    if score_row["track"] != track:
                        raise ValueError("Unexpected score track")
                    row = {
                        "segment_id": segment,
                        "drummer": drummer,
                        "material": material,
                        "track": score_row["track"],
                        "input": input_id,
                        "method": score_row["method"],
                        "family": score_row["family"],
                        "tolerance_ms": int(score_row["tolerance_ms"]),
                        "seconds": score_row["seconds"],
                        "reference": int(score_row["reference"]),
                        "predicted": int(score_row["predicted"]),
                        "hits": int(score_row["hits"]),
                        "false_positive": int(score_row["false_positive"]),
                        "f1": score_row["f1"],
                    }
                    rows.append(row)
    validate_closure(rows)
    if len(channels) != 12:
        raise ValueError(f"Expected 12 material channel rows, got {len(channels)}")
    return rows, channels


def _norm_f1(value):
    if value is None:
        return ""
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return ""
    return round(float(value), 6)


def baseline_alignment(rows, baseline_path=None):
    """Compare orig/original rows exactly with Study 06 frozen rows."""
    path = (DATA / STUDY06_SNAPSHOT if baseline_path is None
            else Path(baseline_path))
    if not path.is_file():
        raise ValueError(f"Missing Study 06 baseline: {path}")
    raw = path.read_bytes()
    if sha256_bytes(raw) != STUDY06_SHA256:
        raise ValueError("Study 06 snapshot SHA-256 differs")
    baseline_rows = list(csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig"))))
    expected_tracks = set(groove_data.TEST) | {
        "overlay/" + item for item in groove_data.TEST}
    frozen = {}
    for row in baseline_rows:
        if row["method"] != "frozen" or row["track"] not in expected_tracks:
            continue
        key = (row["track"], row["family"], int(row["tolerance_ms"]))
        if key in frozen:
            raise ValueError(f"Duplicate Study 06 baseline key: {key}")
        frozen[key] = row
    actual_rows = [row for row in rows
                   if row["method"] == "orig" and row["input"] == "original"]
    actual = {(row["track"], row["family"], int(row["tolerance_ms"])): row
              for row in actual_rows}
    if len(actual_rows) != 168 or set(actual) != set(frozen):
        raise ValueError(
            f"Baseline grid mismatch: actual={len(actual)} frozen={len(frozen)}")
    alignment, mismatches = [], []
    for row in actual_rows:
        key = (row["track"], row["family"], int(row["tolerance_ms"]))
        base = frozen[key]
        expected_seconds = round(float(base["seconds"]), 6)
        actual_seconds = round(float(row["seconds"]), 6)
        expected_values = {
            "seconds": expected_seconds,
            "reference": int(base["reference"]),
            "predicted": int(base["predicted"]),
            "hits": int(base["hits"]),
            "false_positive": int(base["false_positive"]),
            "f1": _norm_f1(base["f1"]),
        }
        actual_values = {
            "seconds": actual_seconds,
            "reference": int(row["reference"]),
            "predicted": int(row["predicted"]),
            "hits": int(row["hits"]),
            "false_positive": int(row["false_positive"]),
            "f1": _norm_f1(row["f1"]),
        }
        match = int(expected_values == actual_values)
        if not match:
            mismatches.append((key, expected_values, actual_values))
        alignment.append({
            "track": row["track"],
            "family": row["family"],
            "tolerance_ms": int(row["tolerance_ms"]),
            "baseline_seconds": expected_values["seconds"],
            "actual_seconds": actual_values["seconds"],
            "baseline_reference": expected_values["reference"],
            "actual_reference": actual_values["reference"],
            "baseline_predicted": expected_values["predicted"],
            "actual_predicted": actual_values["predicted"],
            "baseline_hits": expected_values["hits"],
            "actual_hits": actual_values["hits"],
            "baseline_false_positive": expected_values["false_positive"],
            "actual_false_positive": actual_values["false_positive"],
            "baseline_f1": expected_values["f1"],
            "actual_f1": actual_values["f1"],
            "match": match,
        })
    if mismatches:
        raise ValueError(f"Study 06 frozen baseline mismatch: {mismatches[:3]}")
    return alignment


def _ratio(numerator, denominator, digits=9):
    return "" if denominator == 0 else round(numerator / denominator, digits)


def _micro_metrics(sub):
    reference = sum(int(row["reference"]) for row in sub)
    predicted = sum(int(row["predicted"]) for row in sub)
    hits = sum(int(row["hits"]) for row in sub)
    false_positive = sum(int(row["false_positive"]) for row in sub)
    return {
        "reference": reference,
        "predicted": predicted,
        "hits": hits,
        "false_positive": false_positive,
        "false_negative": reference - hits,
        "precision": _ratio(hits, predicted),
        "recall": _ratio(hits, reference),
        "f1": _ratio(2 * hits, reference + predicted),
    }


def scope_counts(rows, material, method, input_id, tolerance_ms, scope,
                 segment_id=None):
    families = SCOPE_FAMILIES[scope]
    sub = [row for row in rows
           if row["material"] == material
           and row["method"] == method
           and row["input"] == input_id
           and int(row["tolerance_ms"]) == int(tolerance_ms)
           and row["family"] in families
           and (segment_id is None or row["segment_id"] == segment_id)]
    return _micro_metrics(sub)


def summary_rows(rows):
    """Micro P/R/F1 summaries; nondrum outputs are counted separately."""
    output = []
    for material in MATERIALS:
        for method in METHODS:
            for input_id in INPUTS:
                for tolerance in TOLERANCES:
                    for scope in SCOPES_BY_MATERIAL[material]:
                        metrics = scope_counts(
                            rows, material, method, input_id, tolerance, scope)
                        row = {
                            "material": material,
                            "method": method,
                            "input": input_id,
                            "tolerance_ms": tolerance,
                            "scope": scope,
                            **metrics,
                        }
                        if scope == "drums_nondrum_outputs":
                            row["precision"] = ""
                            row["recall"] = ""
                            row["f1"] = ""
                        output.append(row)
    return output


def nondrum_output_rows(rows):
    output = []
    for segment in groove_data.TEST:
        drummer = segment.split("/")[0]
        for method in METHODS:
            for input_id in INPUTS:
                for tolerance in TOLERANCES:
                    for family in TONAL_FAMILIES:
                        matches = [row for row in rows
                                   if row["segment_id"] == segment
                                   and row["material"] == "drums"
                                   and row["method"] == method
                                   and row["input"] == input_id
                                   and int(row["tolerance_ms"]) == tolerance
                                   and row["family"] == family]
                        if len(matches) != 1:
                            raise ValueError("Missing nondrum output row")
                        row = matches[0]
                        output.append({
                            "segment_id": segment,
                            "drummer": drummer,
                            "method": method,
                            "input": input_id,
                            "tolerance_ms": tolerance,
                            "family": family,
                            "reference": int(row["reference"]),
                            "predicted": int(row["predicted"]),
                            "hits": int(row["hits"]),
                            "false_positive": int(row["false_positive"]),
                        })
    return output


def drummer_summary_rows(rows):
    """Per-drummer counts and deltas against orig for the same condition."""
    output = []
    for segment in groove_data.TEST:
        drummer = segment.split("/")[0]
        for material in MATERIALS:
            scopes = (("drums4",) if material == "drums"
                      else ("all7", "drums4", "tonal3"))
            for method in METHODS:
                for input_id in INPUTS:
                    for tolerance in TOLERANCES:
                        for scope in scopes:
                            metrics = scope_counts(
                                rows, material, method, input_id, tolerance,
                                scope, segment_id=segment)
                            base = scope_counts(
                                rows, material, "orig", input_id, tolerance,
                                scope, segment_id=segment)
                            delta_f1 = ""
                            if metrics["f1"] != "" and base["f1"] != "":
                                delta_f1 = round(metrics["f1"] - base["f1"], 9)
                            output.append({
                                "drummer": drummer,
                                "segment_id": segment,
                                "material": material,
                                "method": method,
                                "input": input_id,
                                "tolerance_ms": tolerance,
                                "scope": scope,
                                **metrics,
                                "delta_hits": metrics["hits"] - base["hits"],
                                "delta_predicted": (
                                    metrics["predicted"] - base["predicted"]),
                                "delta_false_positive": (
                                    metrics["false_positive"]
                                    - base["false_positive"]),
                                "delta_false_negative": (
                                    metrics["false_negative"]
                                    - base["false_negative"]),
                                "delta_f1": delta_f1,
                            })
    return output


def _failure_base(case, row, note):
    return {
        "case": case,
        "method": row["method"],
        "input": row["input"],
        "tolerance_ms": int(row["tolerance_ms"]),
        "material": row["material"],
        "segment_id": row["segment_id"],
        "drummer": row["drummer"],
        "track": row["track"],
        "family": row["family"],
        "reference": int(row["reference"]),
        "predicted": int(row["predicted"]),
        "hits": int(row["hits"]),
        "false_positive": int(row["false_positive"]),
        "false_negative": int(row["reference"]) - int(row["hits"]),
        "note": note,
    }


def _pick_worst(rows, metric, material, families, method, input_id,
                tolerance):
    candidates = []
    for row in rows:
        if (row["material"] != material or row["method"] != method
                or row["input"] != input_id
                or int(row["tolerance_ms"]) != tolerance
                or row["family"] not in families):
            continue
        value = (int(row["false_positive"]) if metric == "false_positive"
                 else int(row["reference"]) - int(row["hits"]))
        if value > 0:
            candidates.append(((-value, row["segment_id"], row["family"]), row))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def failure_rows(rows):
    """Deterministic worst miss/false-positive examples per model and input."""
    output = []
    for method in METHODS:
        for input_id in INPUTS:
            for tolerance in TOLERANCES:
                picks = (
                    ("drums_worst_miss", "false_negative", "drums",
                     DRUM_FAMILIES, "max false_negative among drums4"),
                    ("drums_worst_false_positive", "false_positive", "drums",
                     DRUM_FAMILIES, "max false_positive among drums4"),
                    ("overlay_worst_miss", "false_negative", "overlay",
                     tuple(NAMES), "max false_negative among all7"),
                    ("overlay_worst_false_positive", "false_positive",
                     "overlay", tuple(NAMES),
                     "max false_positive among all7"),
                    ("overlay_tonal_worst_miss", "false_negative", "overlay",
                     TONAL_FAMILIES, "max false_negative among tonal3"),
                )
                for case, metric, material, families, note in picks:
                    row = _pick_worst(rows, metric, material, families,
                                      method, input_id, tolerance)
                    if row is not None:
                        output.append(_failure_base(case, row, note))
                sub = [row for row in rows
                       if row["material"] == "drums"
                       and row["method"] == method
                       and row["input"] == input_id
                       and int(row["tolerance_ms"]) == tolerance
                       and row["family"] in TONAL_FAMILIES]
                total = sum(int(row["predicted"]) for row in sub)
                if total > 0:
                    per_segment = {
                        segment: sum(int(row["predicted"]) for row in sub
                                     if row["segment_id"] == segment)
                        for segment in groove_data.TEST}
                    best = min(groove_data.TEST,
                               key=lambda s: (-per_segment[s],
                                              groove_data.TEST.index(s)))
                    breakdown = {
                        family: sum(int(row["predicted"]) for row in sub
                                    if row["family"] == family)
                        for family in TONAL_FAMILIES}
                    row = next(item for item in sub
                               if item["segment_id"] == best)
                    output.append({
                        "case": "drums_nondrum_outputs",
                        "method": method,
                        "input": input_id,
                        "tolerance_ms": tolerance,
                        "material": "drums",
                        "segment_id": best,
                        "drummer": best.split("/")[0],
                        "track": best,
                        "family": "bass+piano+lead",
                        "reference": 0,
                        "predicted": total,
                        "hits": 0,
                        "false_positive": total,
                        "false_negative": 0,
                        "note": (
                            "total over six segments; breakdown "
                            f"bass={breakdown['bass']},"
                            f"piano={breakdown['piano']},"
                            f"lead={breakdown['lead']}; "
                            f"shown segment predicted={per_segment[best]}"),
                    })
    return output


def build_artifacts(rows, channels, model_rows, alignment):
    return {
        "raw/channels.csv": (CHANNEL_FIELDS, channels),
        "raw/models.csv": (MODEL_FIELDS, model_rows),
        "raw/baseline_alignment.csv": (BASELINE_FIELDS, alignment),
        "raw/summary.csv": (SUMMARY_FIELDS, summary_rows(rows)),
        "raw/nondrum_outputs.csv": (NONDRUM_FIELDS, nondrum_output_rows(rows)),
        "raw/drummer_summary.csv": (
            DRUMMER_FIELDS, drummer_summary_rows(rows)),
        "raw/failures.csv": (FAILURE_FIELDS, failure_rows(rows)),
    }


def run(root, archive, out, snapshot=None, project=PROJECT):
    """Validate/load frozen inputs, compute all scores and write new outputs."""
    out = Path(out)
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        snapshot = Path(snapshot)
        ensure_new_path(snapshot, "snapshot")
    models, model_metas = load_models(project)
    rows, channels = collect_scores(root, archive, models)
    alignment = baseline_alignment(rows)
    model_rows = verify_models_unchanged(model_metas, project)
    artifacts = build_artifacts(rows, channels, model_rows, alignment)
    ensure_new_path(out, "output directory", protected=_PROTECTED_OUTPUT_ROOTS)
    if snapshot is not None:
        ensure_new_path(snapshot, "snapshot")
    out.mkdir(parents=True, exist_ok=False)
    main_path = out / "groove_transfer.csv"
    write_csv(main_path, rows)
    raw_dir = out / "raw"
    for relative, (fields, art_rows) in artifacts.items():
        if not art_rows:
            raise ValueError(f"Empty artifact: {relative}")
        if tuple(art_rows[0]) != tuple(fields):
            raise ValueError(f"Field order differs for {relative}")
        write_csv(out / relative, [{key: row[key] for key in fields}
                                   for row in art_rows])
    if snapshot is not None:
        if snapshot.exists():
            raise ValueError(f"Refusing to overwrite snapshot: {snapshot}")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(main_path.read_bytes())
    return {
        "rows": rows,
        "channels": channels,
        "models": model_rows,
        "alignment": alignment,
        "summary": summary_rows(rows),
        "failures": failure_rows(rows),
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
          f"channels={len(result['channels'])} "
          f"baseline_match={sum(int(r['match']) for r in alignment)}/"
          f"{len(alignment)} summary={len(result['summary'])} "
          f"failures={len(result['failures'])}")
    for row in result["models"]:
        print(f"model={row['model_id']} sha256={row['sha256_before']} "
              f"unchanged={row['unchanged']}")
    print(f"out={result['out']} snapshot={result['snapshot']}")


if __name__ == "__main__":
    main()
