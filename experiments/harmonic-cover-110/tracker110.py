"""110 cropped-dual PCM-only tracker with three initialization scorers.

Public entry: track(pcm, sample_rate) on cropped simultaneous-dual stereo PCM.
Only the initialization pair scoring of 105 is changed; candidates, minimum
separation, tie-breaking, low/high memory aggregation, and all inference
methods are reused unchanged from the read-only 105/101 low-level parts.

Variants returned under result["variants"]:
  - orig105:  original 105 fundamental-sum initialization (exact reproduction)
  - additive: control score sum_k |X(k)|^2 * (w_a(k) + w_b(k))
  - joint:    score sum_k |X(k)|^2 * max(w_a(k), w_b(k))
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_T101_DIR = Path(__file__).resolve().parent.parent / "melody-crossing-101"
_T105_DIR = Path(__file__).resolve().parent.parent / "duet-memory-105"
for _p in (_T101_DIR, _T105_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tracker101 as _t101  # noqa: E402
import tracker105 as _t105  # noqa: E402

WINDOW_MS = _t101.WINDOW_MS
HOP_MS = _t101.HOP_MS
FFT_SIZE = _t101.FFT_SIZE
MIDI_MIN = _t101.MIDI_MIN
MIDI_MAX = _t101.MIDI_MAX
TOP_K = _t101.TOP_K
N_HARMONICS = _t101.N_HARMONICS
INIT_END_MS = _t105.INIT_END_MS
MIN_INIT_SEPARATION = _t105.MIN_INIT_SEPARATION
METHODS = _t105.METHODS
VARIANTS = ("orig105", "additive", "joint")

RESULT_KEYS = (
    "frame_times_ms",
    "candidates",
    "init_pair",
    "memory_obj1_low",
    "memory_obj2_high",
    "memory_obj1_low_norm",
    "memory_obj2_high_norm",
    "main",
    "baseline1_fundamental",
    "baseline2_sorted",
    "baseline3_continuity",
)


def l2_unit(vector: np.ndarray) -> np.ndarray:
    """L2-normalize; zero vector maps to zero vector without NaN."""
    return _t101.l2_unit(vector)


def half_width_hz(sample_rate: int, window_samples: int) -> float:
    """Triangle half-width fs/window_samples (10 Hz for a 100 ms window)."""
    fs = float(sample_rate)
    ws = float(window_samples)
    if fs <= 0.0 or ws <= 0.0:
        raise ValueError("sample_rate and window_samples must be positive")
    return fs / ws


def midi_to_hz(midi: int | float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


@lru_cache(maxsize=16)
def _all_harmonic_weight_table(
    sample_rate: int,
    window_samples: int,
    fft_size: int = FFT_SIZE,
    n_harmonics: int = N_HARMONICS,
):
    fs = int(sample_rate)
    fft_n = int(fft_size)
    if fs <= 0 or int(window_samples) <= 0 or fft_n <= 0:
        raise ValueError("invalid weight-table parameters")
    midis = np.arange(MIDI_MIN, MIDI_MAX + 1, dtype=np.int64)
    k = np.arange(fft_n // 2 + 1, dtype=np.float64)
    freq_x = k * float(fs) / float(fft_n)
    hw = half_width_hz(fs, int(window_samples))
    weights = np.zeros((len(midis), len(freq_x)), dtype=np.float64)
    for i, m in enumerate(midis):
        f0 = midi_to_hz(int(m))
        w = np.zeros_like(freq_x)
        for h in range(1, int(n_harmonics) + 1):
            hf = float(h) * f0
            if hf > float(fs) / 2.0:
                continue
            tri = 1.0 - np.abs(freq_x - hf) / hw
            tri = np.maximum(tri, 0.0)
            np.maximum(w, tri, out=w)
        weights[i] = w
    return midis, freq_x, weights


def harmonic_weight_table(sample_rate: int, window_samples: int, fft_size: int = FFT_SIZE, n_harmonics: int = N_HARMONICS) -> np.ndarray:
    """Return (36, fft_size//2+1) harmonic triangle weights for MIDI 45..80."""
    _midis, _freq_x, weights = _all_harmonic_weight_table(
        int(sample_rate), int(window_samples), int(fft_size), int(n_harmonics)
    )
    return np.array(weights, dtype=np.float64, copy=True)


def candidate_harmonic_weights(candidate_midis, sample_rate: int, window_samples: int, fft_size: int = FFT_SIZE) -> np.ndarray:
    """Select weight rows for candidate MIDI numbers (original candidate order)."""
    _midis, _freq_x, table = _all_harmonic_weight_table(
        int(sample_rate), int(window_samples), int(fft_size), N_HARMONICS
    )
    rows = []
    for m in candidate_midis:
        mi = int(m)
        if not (MIDI_MIN <= mi <= MIDI_MAX):
            raise ValueError(f"candidate MIDI out of range: {mi}")
        rows.append(table[mi - MIDI_MIN])
    if not rows:
        return np.zeros((0, int(fft_size) // 2 + 1), dtype=np.float64)
    return np.stack(rows, axis=0).astype(np.float64, copy=True)


def pair_score(power: np.ndarray, w_a: np.ndarray, w_b: np.ndarray, mode: str) -> float:
    """Pair score over all rfft bins; shared bins counted once for joint max."""
    p = np.asarray(power, dtype=np.float64)
    wa = np.asarray(w_a, dtype=np.float64)
    wb = np.asarray(w_b, dtype=np.float64)
    if p.shape != wa.shape or p.shape != wb.shape:
        raise ValueError("power/weight shape mismatch")
    if mode == "joint":
        return float(np.sum(p * np.maximum(wa, wb)))
    if mode == "additive":
        return float(np.sum(p * (wa + wb)))
    raise ValueError(f"unknown pair score mode: {mode}")


def eligible_pairs(candidates, min_separation: int = MIN_INIT_SEPARATION) -> list[tuple[int, int]]:
    cands = sorted(int(c) for c in candidates)
    pairs: list[tuple[int, int]] = []
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            if (b - a) < int(min_separation):
                continue
            pairs.append((a, b))
    return pairs


def pick_best_pair(
    candidates,
    pair_scores: dict[tuple[int, int], float],
    min_separation: int = MIN_INIT_SEPARATION,
) -> tuple[int, int]:
    """Pick max-score eligible ascending pair; ties keep lexicographically smallest."""
    cands = sorted(int(c) for c in candidates)
    best_pair: tuple[int, int] | None = None
    best_score: float | None = None
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            if (b - a) < int(min_separation):
                continue
            key = (a, b)
            if key not in pair_scores:
                raise KeyError(f"missing pair score for {key}")
            score = float(pair_scores[key])
            if best_score is None or score > best_score:
                best_score = score
                best_pair = key
    if best_pair is None:
        raise ValueError("no candidate pair satisfies minimum separation")
    return best_pair


def select_init_pair_original(candidates, fundamentals, midi_min: int = MIDI_MIN, min_separation: int = MIN_INIT_SEPARATION) -> tuple[int, int]:
    """Exact 105 original initialization selection (fundamental-sum)."""
    return _t105.select_init_pair(
        candidates, fundamentals, midi_min=int(midi_min), min_separation=int(min_separation)
    )


def select_init_pair_weighted(
    candidates,
    power: np.ndarray,
    weight_rows: dict[int, np.ndarray],
    mode: str,
    min_separation: int = MIN_INIT_SEPARATION,
) -> tuple[int, int]:
    pairs = eligible_pairs(candidates, min_separation=min_separation)
    scores = {
        (a, b): pair_score(power, weight_rows[a], weight_rows[b], mode)
        for (a, b) in pairs
    }
    return pick_best_pair(candidates, scores, min_separation=min_separation)


def variant_result(res110: dict[str, Any], variant: str) -> dict[str, Any]:
    """Flatten one variant of a tracker110 result into the 105 result schema."""
    v = res110["variants"][variant]
    return {
        "frame_times_ms": res110["frame_times_ms"],
        "candidates": res110["candidates"],
        "init_pair": v["init_pair"],
        "memory_obj1_low": v["memory_obj1_low"],
        "memory_obj2_high": v["memory_obj2_high"],
        "memory_obj1_low_norm": v["memory_obj1_low_norm"],
        "memory_obj2_high_norm": v["memory_obj2_high_norm"],
        "main": v["main"],
        "baseline1_fundamental": v["baseline1_fundamental"],
        "baseline2_sorted": v["baseline2_sorted"],
        "baseline3_continuity": v["baseline3_continuity"],
    }


def variant_equals_105(res110: dict[str, Any], res105: dict[str, Any], variant: str = "orig105") -> bool:
    r = variant_result(res110, variant)
    return all(r[k] == res105[k] for k in RESULT_KEYS)


def results_identical(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Exact full-result equality including all three variants and candidates."""
    if a["frame_times_ms"] != b["frame_times_ms"]:
        return False
    if a["candidates"] != b["candidates"]:
        return False
    for v in VARIANTS:
        for k in (
            "init_pair",
            "memory_obj1_low",
            "memory_obj2_high",
            "memory_obj1_low_norm",
            "memory_obj2_high_norm",
            "main",
            "baseline1_fundamental",
            "baseline2_sorted",
            "baseline3_continuity",
        ):
            if a["variants"][v][k] != b["variants"][v][k]:
                return False
    return True


def track(pcm, sample_rate):
    """Infer three initialization variants' two-object pitch tracks from cropped PCM.

    Public params are exactly (pcm, sample_rate). No prompt/hint/truth/grid.
    """
    arr = np.asarray(pcm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected stereo PCM shape (n_samples, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("PCM contains non-finite values")
    if int(sample_rate) != sample_rate or int(sample_rate) <= 0:
        raise ValueError(f"invalid sample_rate: {sample_rate}")
    fs = int(sample_rate)
    n_samples = int(arr.shape[0])

    times = _t101.frame_times_ms(n_samples, fs)
    if not times:
        raise ValueError("PCM too short for any 100 ms past-window frame")
    window_samples = (WINDOW_MS * fs) // 1000
    hann = np.hanning(window_samples)
    mono = 0.5 * (arr[:, 0] + arr[:, 1])

    midis, bins, valid = _t101.harmonic_bin_table(fs, FFT_SIZE)
    n_midi = int(len(midis))
    n_frames = len(times)
    all_amps = np.empty((n_frames, n_midi, N_HARMONICS), dtype=np.float64)
    init_power: dict[int, np.ndarray] = {}
    for idx, t_ms in enumerate(times):
        end = (int(t_ms) * fs) // 1000
        seg = mono[end - window_samples : end] * hann
        spectrum = np.abs(np.fft.rfft(seg, n=FFT_SIZE))
        all_amps[idx] = _t101.sample_harmonic_amplitudes(spectrum, bins, valid)
        if int(t_ms) <= INIT_END_MS:
            init_power[idx] = spectrum * spectrum

    funds = all_amps[:, :, 0]
    candidates: list[list[int]] = []
    for idx in range(n_frames):
        candidates.append(list(_t101.top6_candidates(funds[idx])))

    init_pairs: dict[str, list[tuple[int, int] | None]] = {
        v: [None] * n_frames for v in VARIANTS
    }
    low_vecs: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTS}
    high_vecs: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTS}
    last_init_pair: dict[str, tuple[int, int] | None] = {v: None for v in VARIANTS}
    init_count = 0

    for idx, t_ms in enumerate(times):
        if int(t_ms) > INIT_END_MS:
            continue
        init_count += 1
        cands = candidates[idx]
        orig_pair = select_init_pair_original(cands, funds[idx])
        weights = candidate_harmonic_weights(cands, fs, window_samples)
        weight_rows = {int(c): weights[i] for i, c in enumerate(cands)}
        power = init_power[idx]
        additive_pair = select_init_pair_weighted(cands, power, weight_rows, "additive")
        joint_pair = select_init_pair_weighted(cands, power, weight_rows, "joint")
        selected = {
            "orig105": orig_pair,
            "additive": additive_pair,
            "joint": joint_pair,
        }
        for v in VARIANTS:
            pair = selected[v]
            init_pairs[v][idx] = (int(pair[0]), int(pair[1]))
            last_init_pair[v] = (int(pair[0]), int(pair[1]))
            low_vecs[v].append(all_amps[idx, int(pair[0]) - MIDI_MIN, :])
            high_vecs[v].append(all_amps[idx, int(pair[1]) - MIDI_MIN, :])

    if init_count == 0 or any(last_init_pair[v] is None for v in VARIANTS):
        raise ValueError("PCM has no initialization frames (t_ms <= 1000)")

    memories: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for v in VARIANTS:
        mem_low = _t105.equal_weight_unit_memory(low_vecs[v])
        mem_high = _t105.equal_weight_unit_memory(high_vecs[v])
        memories[v] = (mem_low, mem_high)

    method_pairs: dict[str, dict[str, list[tuple[int, int] | None]]] = {
        v: {name: [None] * n_frames for name in METHODS} for v in VARIANTS
    }
    prev_b3 = {
        v: (int(last_init_pair[v][0]), int(last_init_pair[v][1]))  # type: ignore[index]
        for v in VARIANTS
    }

    for idx, t_ms in enumerate(times):
        if int(t_ms) <= INIT_END_MS:
            continue
        cands = candidates[idx]
        units: dict[int, np.ndarray] = {}
        for m in cands:
            units[int(m)] = l2_unit(all_amps[idx, int(m) - MIDI_MIN, :])
        b1_pair = _t105.pick_baseline1_pair(cands, funds[idx])
        for v in VARIANTS:
            mem_low, mem_high = memories[v]
            cos1 = np.zeros(n_midi, dtype=np.float64)
            cos2 = np.zeros(n_midi, dtype=np.float64)
            for m in cands:
                mi = int(m)
                u = units[mi]
                cos1[mi - MIDI_MIN] = float(np.dot(u, mem_low))
                cos2[mi - MIDI_MIN] = float(np.dot(u, mem_high))
            main_pair = _t105.pick_main_pair(cands, cos1, cos2, funds[idx])
            b2_pair = _t105.pick_baseline2_pair(main_pair)
            b3_pair = _t105.pick_baseline3_pair(cands, prev_b3[v])
            prev_b3[v] = b3_pair
            method_pairs[v]["main"][idx] = main_pair
            method_pairs[v]["baseline1_fundamental"][idx] = b1_pair
            method_pairs[v]["baseline2_sorted"][idx] = b2_pair
            method_pairs[v]["baseline3_continuity"][idx] = b3_pair

    variants_out: dict[str, Any] = {}
    for v in VARIANTS:
        mem_low, mem_high = memories[v]
        variants_out[v] = {
            "init_pair": init_pairs[v],
            "memory_obj1_low": [float(x) for x in mem_low],
            "memory_obj2_high": [float(x) for x in mem_high],
            "memory_obj1_low_norm": float(math.sqrt(float(np.dot(mem_low, mem_low)))),
            "memory_obj2_high_norm": float(math.sqrt(float(np.dot(mem_high, mem_high)))),
            "main": method_pairs[v]["main"],
            "baseline1_fundamental": method_pairs[v]["baseline1_fundamental"],
            "baseline2_sorted": method_pairs[v]["baseline2_sorted"],
            "baseline3_continuity": method_pairs[v]["baseline3_continuity"],
        }
    return {
        "frame_times_ms": [int(t) for t in times],
        "candidates": candidates,
        "variants": variants_out,
    }
