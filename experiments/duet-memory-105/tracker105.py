"""105 cropped-dual PCM-only two-object identity tracker.

Public entry: track(pcm, sample_rate) on cropped simultaneous-dual stereo PCM.
Reuses only the low-level 101 spectral/candidate components; never calls the
prompt-bearing 101 tracker or reads truth/templates/grids.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Reuse only 101 low-level parts from the read-only sibling directory.
_T101_DIR = Path(__file__).resolve().parent.parent / "melody-crossing-101"
if str(_T101_DIR) not in sys.path:
    sys.path.insert(0, str(_T101_DIR))

import tracker101 as _t101  # noqa: E402

WINDOW_MS = _t101.WINDOW_MS
HOP_MS = _t101.HOP_MS
FFT_SIZE = _t101.FFT_SIZE
MIDI_MIN = _t101.MIDI_MIN
MIDI_MAX = _t101.MIDI_MAX
TOP_K = _t101.TOP_K
N_HARMONICS = _t101.N_HARMONICS

INIT_END_MS = 1000
INFER_START_MS = 1020
MIN_INIT_SEPARATION = 3
METHODS = (
    "main",
    "baseline1_fundamental",
    "baseline2_sorted",
    "baseline3_continuity",
)


def l2_unit(vector: np.ndarray) -> np.ndarray:
    """L2-normalize; zero vector maps to zero vector without NaN."""
    return _t101.l2_unit(vector)


def equal_weight_unit_memory(raw_vectors) -> np.ndarray:
    """Unit-normalize each raw harmonic vector, equal-weight mean, then L2-normalize."""
    vecs = [l2_unit(np.asarray(v, dtype=np.float64)) for v in raw_vectors]
    if not vecs:
        raise ValueError("no initialization vectors")
    total = np.zeros(N_HARMONICS, dtype=np.float64)
    for v in vecs:
        total = total + v
    return l2_unit(total / float(len(vecs)))


def select_init_pair(
    candidates,
    fundamentals: np.ndarray,
    midi_min: int = MIDI_MIN,
    min_separation: int = MIN_INIT_SEPARATION,
) -> tuple[int, int]:
    """Pick (low, high) maximizing fund[a]+fund[b] with b-a>=min_separation.

    Ties choose the lexicographically smallest ascending MIDI tuple (a, b).
    """
    cands = sorted(int(c) for c in candidates)
    funds = np.asarray(fundamentals, dtype=np.float64)
    best_pair: tuple[int, int] | None = None
    best_sum: float | None = None
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            if (b - a) < int(min_separation):
                continue
            fsum = float(funds[a - int(midi_min)]) + float(funds[b - int(midi_min)])
            if best_sum is None or fsum > best_sum:
                best_sum = fsum
                best_pair = (a, b)
    if best_pair is None:
        raise ValueError("no candidate pair satisfies minimum separation")
    return best_pair


def pick_main_pair(
    candidates,
    cos_obj1: np.ndarray,
    cos_obj2: np.ndarray,
    fundamentals: np.ndarray,
    midi_min: int = MIDI_MIN,
) -> tuple[int, int]:
    """Ordered distinct pair maximizing cos1[p1]+cos2[p2].

    Ties: larger fund[p1]+fund[p2], then lexicographically smaller (p1, p2).
    """
    cands = sorted(int(c) for c in candidates)
    c1 = np.asarray(cos_obj1, dtype=np.float64)
    c2 = np.asarray(cos_obj2, dtype=np.float64)
    funds = np.asarray(fundamentals, dtype=np.float64)
    best_pair: tuple[int, int] | None = None
    best_score: float | None = None
    best_fsum: float | None = None
    for p1 in cands:
        for p2 in cands:
            if p1 == p2:
                continue
            score = float(c1[p1 - int(midi_min)]) + float(c2[p2 - int(midi_min)])
            fsum = float(funds[p1 - int(midi_min)]) + float(funds[p2 - int(midi_min)])
            pair = (p1, p2)
            better = False
            if best_score is None:
                better = True
            elif score > best_score:
                better = True
            elif score == best_score:
                if best_fsum is None or fsum > best_fsum:
                    better = True
                elif fsum == best_fsum and best_pair is not None and pair < best_pair:
                    better = True
            if better:
                best_score = score
                best_fsum = fsum
                best_pair = pair
    if best_pair is None:
        raise ValueError("no ordered distinct candidate pair")
    return best_pair


def pick_baseline1_pair(
    candidates,
    fundamentals: np.ndarray,
    midi_min: int = MIDI_MIN,
) -> tuple[int, int]:
    """Take the two strongest fundamentals (tie smaller MIDI), return sorted low-high."""
    cands = sorted(int(c) for c in candidates)
    funds = np.asarray(fundamentals, dtype=np.float64)
    ordered = sorted(
        cands,
        key=lambda m: (-float(funds[m - int(midi_min)]), m),
    )
    if len(ordered) < 2:
        raise ValueError("need at least two candidates")
    return tuple(sorted(ordered[:2]))  # type: ignore[return-value]


def pick_baseline2_pair(main_pair: tuple[int, int]) -> tuple[int, int]:
    """Baseline 2: main's chosen pair, then only sorted low-high."""
    a, b = int(main_pair[0]), int(main_pair[1])
    return (a, b) if a < b else (b, a)


def pick_baseline3_pair(
    candidates,
    prev_pair: tuple[int, int],
) -> tuple[int, int]:
    """Memoryless unordered pair minimizing |a-prev1|+|b-prev2|; tie lex smallest."""
    cands = sorted(int(c) for c in candidates)
    prev1, prev2 = int(prev_pair[0]), int(prev_pair[1])
    best_pair: tuple[int, int] | None = None
    best_cost: int | None = None
    for i, a in enumerate(cands):
        for b in cands[i + 1 :]:
            cost = abs(a - prev1) + abs(b - prev2)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_pair = (a, b)
    if best_pair is None:
        raise ValueError("no unordered distinct candidate pair")
    return best_pair


def track(pcm, sample_rate):
    """Infer two ordered object pitch tracks from cropped stereo PCM and sample rate.

    Public params are exactly (pcm, sample_rate). No prompt/hints/truth/grid.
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
    for idx, t_ms in enumerate(times):
        end = (int(t_ms) * fs) // 1000
        seg = mono[end - window_samples : end] * hann
        spectrum = np.abs(np.fft.rfft(seg, n=FFT_SIZE))
        all_amps[idx] = _t101.sample_harmonic_amplitudes(spectrum, bins, valid)

    funds = all_amps[:, :, 0]
    candidates: list[list[int]] = []
    for idx in range(n_frames):
        candidates.append(list(_t101.top6_candidates(funds[idx])))

    init_pair: list[tuple[int, int] | None] = [None] * n_frames
    low_raw_vectors: list[np.ndarray] = []
    high_raw_vectors: list[np.ndarray] = []
    init_count = 0
    last_init_pair: tuple[int, int] | None = None

    for idx, t_ms in enumerate(times):
        if int(t_ms) <= INIT_END_MS:
            low, high = select_init_pair(candidates[idx], funds[idx])
            init_pair[idx] = (low, high)
            last_init_pair = (low, high)
            low_raw_vectors.append(all_amps[idx, low - MIDI_MIN, :])
            high_raw_vectors.append(all_amps[idx, high - MIDI_MIN, :])
            init_count += 1

    if init_count == 0 or last_init_pair is None:
        raise ValueError("PCM has no initialization frames (t_ms <= 1000)")

    mem_obj1 = equal_weight_unit_memory(low_raw_vectors)
    mem_obj2 = equal_weight_unit_memory(high_raw_vectors)

    method_pairs: dict[str, list[tuple[int, int] | None]] = {
        name: [None] * n_frames for name in METHODS
    }
    prev_b3 = (int(last_init_pair[0]), int(last_init_pair[1]))

    for idx, t_ms in enumerate(times):
        if int(t_ms) <= INIT_END_MS:
            continue
        cands = candidates[idx]
        units: dict[int, np.ndarray] = {}
        cos1 = np.zeros(n_midi, dtype=np.float64)
        cos2 = np.zeros(n_midi, dtype=np.float64)
        for m in cands:
            u = l2_unit(all_amps[idx, m - MIDI_MIN, :])
            units[m] = u
            cos1[m - MIDI_MIN] = float(np.dot(u, mem_obj1))
            cos2[m - MIDI_MIN] = float(np.dot(u, mem_obj2))

        main_pair = pick_main_pair(cands, cos1, cos2, funds[idx])
        b1_pair = pick_baseline1_pair(cands, funds[idx])
        b2_pair = pick_baseline2_pair(main_pair)
        b3_pair = pick_baseline3_pair(cands, prev_b3)
        prev_b3 = b3_pair

        method_pairs["main"][idx] = main_pair
        method_pairs["baseline1_fundamental"][idx] = b1_pair
        method_pairs["baseline2_sorted"][idx] = b2_pair
        method_pairs["baseline3_continuity"][idx] = b3_pair

    return {
        "frame_times_ms": [int(t) for t in times],
        "candidates": candidates,
        "init_pair": init_pair,
        "memory_obj1_low": [float(x) for x in mem_obj1],
        "memory_obj2_high": [float(x) for x in mem_obj2],
        "memory_obj1_low_norm": float(math.sqrt(float(np.dot(mem_obj1, mem_obj1)))),
        "memory_obj2_high_norm": float(math.sqrt(float(np.dot(mem_obj2, mem_obj2)))),
        "main": method_pairs["main"],
        "baseline1_fundamental": method_pairs["baseline1_fundamental"],
        "baseline2_sorted": method_pairs["baseline2_sorted"],
        "baseline3_continuity": method_pairs["baseline3_continuity"],
    }


def results_identical(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Exact field-wise equality for two track() outputs."""
    keys = (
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
    return all(a[k] == b[k] for k in keys)
