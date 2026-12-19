"""114 PCM-only tracker: 110 joint initialization + decoupled inference selection.

Public entry: track(pcm, sample_rate) on 13-note no-prompt centered stereo PCM.
Initialization and frozen two-object memory are exactly the 110 `joint` variant.
Inference methods:
  - orig110:    110 joint main (ordered cosine-sum selection)
  - new_cos:    unordered joint harmonic-coverage pair (no separation limit),
                then frozen-memory cosine-sum identity assignment
  - fund2_cos:  strongest two fundamentals pair, then same cosine assignment
  - new_lowhigh: new method's chosen unordered pair assigned low->obj1, high->obj2
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_BASE_DIR = Path(__file__).resolve().parent
_T101_DIR = _BASE_DIR.parent / "melody-crossing-101"
_T105_DIR = _BASE_DIR.parent / "duet-memory-105"
_T110_DIR = _BASE_DIR.parent / "harmonic-cover-110"
for _p in (_T101_DIR, _T105_DIR, _T110_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tracker101 as _t101  # noqa: E402
import tracker105 as _t105  # noqa: E402
import tracker110 as _t110  # noqa: E402

WINDOW_MS = _t101.WINDOW_MS
HOP_MS = _t101.HOP_MS
FFT_SIZE = _t101.FFT_SIZE
MIDI_MIN = _t101.MIDI_MIN
MIDI_MAX = _t101.MIDI_MAX
TOP_K = _t101.TOP_K
N_HARMONICS = _t101.N_HARMONICS
INIT_END_MS = _t105.INIT_END_MS
MIN_INIT_SEPARATION = _t105.MIN_INIT_SEPARATION

METHODS = ("orig110", "new_cos", "fund2_cos", "new_lowhigh")


def l2_unit(vector: np.ndarray) -> np.ndarray:
    """L2-normalize; zero vector maps to zero vector without NaN."""
    return _t101.l2_unit(vector)


def eligible_pairs_unrestricted(candidates) -> list[tuple[int, int]]:
    """All ascending distinct candidate pairs (no pitch-separation restriction)."""
    cands = sorted({int(c) for c in candidates})
    pairs: list[tuple[int, int]] = []
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            pairs.append((a, b))
    return pairs


def joint_pair_score(power: np.ndarray, w_a: np.ndarray, w_b: np.ndarray) -> float:
    """110 joint pair score: sum_k power_k * max(w_a(k), w_b(k))."""
    return _t110.pair_score(power, w_a, w_b, "joint")


def select_init_joint_pair(
    candidates,
    power: np.ndarray,
    weight_rows: dict[int, np.ndarray],
    min_separation: int = MIN_INIT_SEPARATION,
) -> tuple[int, int]:
    """110 joint initialization pair: separation >=3, max score, tie lex smallest."""
    return _t110.select_init_pair_weighted(
        candidates,
        power,
        weight_rows,
        "joint",
        min_separation=int(min_separation),
    )


def select_inference_joint_pair(
    candidates,
    power: np.ndarray,
    weight_rows: dict[int, np.ndarray],
    fundamentals: np.ndarray,
) -> tuple[int, int]:
    """Unrestricted unordered pair maximizing 110 joint score.

    Ties: larger fund[a]+fund[b], then lexicographically smaller ascending pair.
    """
    cands = sorted({int(c) for c in candidates})
    funds = np.asarray(fundamentals, dtype=np.float64)
    best_pair: tuple[int, int] | None = None
    best_score: float | None = None
    best_fsum: float | None = None
    for i, a in enumerate(cands):
        wa = weight_rows[a]
        for b in cands[i + 1 :]:
            wb = weight_rows[b]
            score = joint_pair_score(power, wa, wb)
            fsum = float(funds[a - MIDI_MIN]) + float(funds[b - MIDI_MIN])
            if best_score is None:
                take = True
            elif score > best_score:
                take = True
            elif score == best_score:
                take = best_fsum is None or fsum > best_fsum
            else:
                take = False
            if take:
                best_score = score
                best_fsum = fsum
                best_pair = (a, b)
    if best_pair is None:
        raise ValueError("no unordered distinct candidate pair")
    return best_pair


def assign_identity_cos(
    pair: tuple[int, int] | list[int],
    cos_obj1: np.ndarray,
    cos_obj2: np.ndarray,
) -> tuple[int, int]:
    """Assign two fixed distinct pitches to obj1/obj2 by frozen-memory cosine sum.

    Ties choose the lexicographically smaller ordered MIDI tuple.
    """
    a, b = int(pair[0]), int(pair[1])
    if a == b:
        raise ValueError("identity assignment requires distinct pitches")
    lo, hi = (a, b) if a < b else (b, a)
    c1 = np.asarray(cos_obj1, dtype=np.float64)
    c2 = np.asarray(cos_obj2, dtype=np.float64)
    score_lowhigh = float(c1[lo - MIDI_MIN]) + float(c2[hi - MIDI_MIN])
    score_highlow = float(c1[hi - MIDI_MIN]) + float(c2[lo - MIDI_MIN])
    if score_highlow > score_lowhigh:
        return (hi, lo)
    return (lo, hi)


def results_identical(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Exact full-result equality across candidates, init, memory and all methods."""
    for key in (
        "frame_times_ms",
        "candidates",
        "init_pair",
        "memory_obj1_low",
        "memory_obj2_high",
        "memory_obj1_low_norm",
        "memory_obj2_high_norm",
    ):
        if a[key] != b[key]:
            return False
    for name in METHODS:
        if a["methods"][name] != b["methods"][name]:
            return False
    return True


def track(pcm, sample_rate):
    """Infer frame-wise ordered object pitch pairs from stereo PCM and sample rate.

    Public params are exactly (pcm, sample_rate). No prompt/truth/grid input.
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
    all_power = np.empty((n_frames, FFT_SIZE // 2 + 1), dtype=np.float64)
    for idx, t_ms in enumerate(times):
        end = (int(t_ms) * fs) // 1000
        seg = mono[end - window_samples : end] * hann
        spectrum = np.abs(np.fft.rfft(seg, n=FFT_SIZE))
        all_amps[idx] = _t101.sample_harmonic_amplitudes(spectrum, bins, valid)
        all_power[idx] = spectrum * spectrum

    funds = all_amps[:, :, 0]
    candidates: list[list[int]] = []
    for idx in range(n_frames):
        candidates.append([int(m) for m in _t101.top6_candidates(funds[idx])])

    weight_table = _t110.harmonic_weight_table(
        fs, window_samples, FFT_SIZE, N_HARMONICS
    )

    init_pair: list[tuple[int, int] | None] = [None] * n_frames
    low_vecs: list[np.ndarray] = []
    high_vecs: list[np.ndarray] = []
    init_count = 0
    for idx, t_ms in enumerate(times):
        if int(t_ms) > INIT_END_MS:
            continue
        init_count += 1
        cands = candidates[idx]
        weight_rows = {
            int(c): weight_table[int(c) - MIDI_MIN] for c in cands
        }
        pair = select_init_joint_pair(
            cands, all_power[idx], weight_rows, MIN_INIT_SEPARATION
        )
        lo, hi = int(pair[0]), int(pair[1])
        init_pair[idx] = (lo, hi)
        low_vecs.append(all_amps[idx, lo - MIDI_MIN, :])
        high_vecs.append(all_amps[idx, hi - MIDI_MIN, :])
    if init_count == 0:
        raise ValueError("PCM has no initialization frames (t_ms <= 1000)")

    mem_low = _t105.equal_weight_unit_memory(low_vecs)
    mem_high = _t105.equal_weight_unit_memory(high_vecs)

    methods: dict[str, list[tuple[int, int] | None]] = {
        name: [None] * n_frames for name in METHODS
    }
    for idx, t_ms in enumerate(times):
        if int(t_ms) <= INIT_END_MS:
            continue
        cands = candidates[idx]
        funds_row = funds[idx]
        cos1 = np.zeros(n_midi, dtype=np.float64)
        cos2 = np.zeros(n_midi, dtype=np.float64)
        for m in cands:
            mi = int(m)
            u = l2_unit(all_amps[idx, mi - MIDI_MIN, :])
            cos1[mi - MIDI_MIN] = float(np.dot(u, mem_low))
            cos2[mi - MIDI_MIN] = float(np.dot(u, mem_high))

        orig_pair = _t105.pick_main_pair(cands, cos1, cos2, funds_row)

        weight_rows = {
            int(c): weight_table[int(c) - MIDI_MIN] for c in cands
        }
        new_pair = select_inference_joint_pair(
            cands, all_power[idx], weight_rows, funds_row
        )
        new_cos_pair = assign_identity_cos(new_pair, cos1, cos2)

        fund2_pair = _t105.pick_baseline1_pair(cands, funds_row)
        fund2_cos_pair = assign_identity_cos(fund2_pair, cos1, cos2)

        methods["orig110"][idx] = (int(orig_pair[0]), int(orig_pair[1]))
        methods["new_cos"][idx] = (int(new_cos_pair[0]), int(new_cos_pair[1]))
        methods["fund2_cos"][idx] = (int(fund2_cos_pair[0]), int(fund2_cos_pair[1]))
        methods["new_lowhigh"][idx] = (int(new_pair[0]), int(new_pair[1]))

    return {
        "frame_times_ms": [int(t) for t in times],
        "candidates": candidates,
        "init_pair": init_pair,
        "memory_obj1_low": [float(x) for x in mem_low],
        "memory_obj2_high": [float(x) for x in mem_high],
        "memory_obj1_low_norm": float(math.sqrt(float(np.dot(mem_low, mem_low)))),
        "memory_obj2_high_norm": float(math.sqrt(float(np.dot(mem_high, mem_high)))),
        "methods": {name: methods[name] for name in METHODS},
    }
