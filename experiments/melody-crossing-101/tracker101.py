"""101 PCM-only melody-identity tracker (no truth, grid, templates or gains passed in)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

WINDOW_MS = 100
HOP_MS = 20
FRAME_START_MS = 100
PROMPT_END_MS = 1000
FFT_SIZE = 8192
MIDI_MIN = 45
MIDI_MAX = 80
TOP_K = 6
N_HARMONICS = 8


def l2_unit(vector: np.ndarray) -> np.ndarray:
    """L2-normalize; a zero vector maps to a zero vector (never NaN)."""
    arr = np.asarray(vector, dtype=np.float64)
    norm = math.sqrt(float(np.dot(arr, arr)))
    if norm == 0.0:
        return np.zeros_like(arr)
    return arr / norm


@lru_cache(maxsize=16)
def harmonic_bin_table(fs: int, fft_size: int = FFT_SIZE):
    """Return midis, nearest FFT bins (36x8), and >Nyquist validity mask."""
    fs = int(fs)
    fft_size = int(fft_size)
    midis = np.arange(MIDI_MIN, MIDI_MAX + 1, dtype=np.int64)
    base = 440.0 * (2.0 ** ((midis.astype(np.float64) - 69.0) / 12.0))
    harmonics = np.arange(1, N_HARMONICS + 1, dtype=np.float64)
    freqs = base[:, np.newaxis] * harmonics[np.newaxis, :]
    valid = freqs <= (fs / 2.0)
    nearest = np.floor(freqs * float(fft_size) / float(fs) + 0.5).astype(np.int64)
    bins = np.clip(nearest, 0, fft_size // 2)
    midis.setflags(write=False)
    bins.setflags(write=False)
    valid.setflags(write=False)
    return midis, bins, valid


def sample_harmonic_amplitudes(
    magnitude: np.ndarray,
    bins: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Gather fundamental + harmonics 1..8 nearest-bin magnitudes; >Nyquist -> 0."""
    vals = np.asarray(magnitude, dtype=np.float64)[bins]
    return np.where(valid, vals, 0.0)


def frame_times_ms(n_samples: int, fs: int) -> list[int]:
    if int(fs) != fs or int(fs) <= 0:
        raise ValueError(f"sample_rate must be a positive integer, got {fs}")
    fs = int(fs)
    if (WINDOW_MS * fs) % 1000 != 0:
        raise ValueError(f"100 ms window is not an integer number of samples at {fs} Hz")
    window_samples = (WINDOW_MS * fs) // 1000
    times: list[int] = []
    t_ms = FRAME_START_MS
    while True:
        end_num = t_ms * fs
        if end_num % 1000 != 0:
            raise ValueError(f"frame {t_ms} ms is not an integer sample at {fs} Hz")
        end = end_num // 1000
        start = end - window_samples
        if start < 0:
            raise ValueError(f"frame {t_ms} ms has no full past 100 ms window")
        if end > int(n_samples):
            break
        times.append(int(t_ms))
        t_ms += HOP_MS
    return times


def top6_candidates(
    fundamental_amplitudes: np.ndarray,
    midi_min: int = MIDI_MIN,
    top_k: int = TOP_K,
) -> tuple[int, ...]:
    """Strongest fundamentals first; exact ties prefer smaller MIDI."""
    amps = np.asarray(fundamental_amplitudes, dtype=np.float64)
    order = sorted(
        range(len(amps)),
        key=lambda i: (-float(amps[i]), int(midi_min) + i),
    )
    return tuple(int(midi_min) + i for i in order[: int(top_k)])


def pick_main(
    candidates,
    harmonic_amplitudes: np.ndarray,
    memory_unit: np.ndarray,
    midi_min: int = MIDI_MIN,
) -> int:
    """Max cosine with fixed memory; ties choose smaller MIDI; zero vectors give cos 0."""
    amps = np.asarray(harmonic_amplitudes, dtype=np.float64)
    mem = np.asarray(memory_unit, dtype=np.float64)
    best_midi: int | None = None
    best_cos: float | None = None
    for cand in sorted(int(m) for m in candidates):
        vec = l2_unit(amps[cand - int(midi_min)])
        cos = float(np.dot(vec, mem))
        if best_cos is None or cos > best_cos:
            best_cos = cos
            best_midi = cand
    if best_midi is None:
        raise ValueError("empty candidate set")
    return best_midi


def pick_greedy(
    candidates,
    fundamental_amplitudes: np.ndarray,
    prev_midi: int,
    midi_min: int = MIDI_MIN,
) -> int:
    """Nearest to previous; distance tie -> stronger fundamental; then smaller MIDI."""
    amps = np.asarray(fundamental_amplitudes, dtype=np.float64)

    def key(midi: int):
        return (
            abs(int(midi) - int(prev_midi)),
            -float(amps[int(midi) - int(midi_min)]),
            int(midi),
        )

    return int(min((int(m) for m in candidates), key=key))


def track(pcm, sample_rate):
    """Infer frame-wise melody estimates from stereo PCM and sample rate only.

    Public params are exactly (pcm, sample_rate). PCM must be (n_samples, 2).
    """
    arr = np.asarray(pcm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected stereo PCM shape (n_samples, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("PCM contains non-finite values")
    if int(sample_rate) != sample_rate or int(sample_rate) <= 0:
        raise ValueError(f"invalid sample_rate: {sample_rate}")
    fs = int(sample_rate)

    times = frame_times_ms(int(arr.shape[0]), fs)
    window_samples = (WINDOW_MS * fs) // 1000
    hann = np.hanning(window_samples)
    mono = 0.5 * (arr[:, 0] + arr[:, 1])

    midis, bins, valid = harmonic_bin_table(fs, FFT_SIZE)
    n_midi = int(len(midis))
    n_frames = len(times)
    all_amps = np.empty((n_frames, n_midi, N_HARMONICS), dtype=np.float64)
    for idx, t_ms in enumerate(times):
        end = (int(t_ms) * fs) // 1000
        seg = mono[end - window_samples : end] * hann
        spectrum = np.abs(np.fft.rfft(seg, n=FFT_SIZE))
        all_amps[idx] = sample_harmonic_amplitudes(spectrum, bins, valid)

    funds = all_amps[:, :, 0]
    candidates: list[tuple[int, ...]] = []
    strongest: list[int] = []
    for idx in range(n_frames):
        cands = top6_candidates(funds[idx])
        candidates.append(cands)
        strongest.append(cands[0])

    # Fixed timbre memory, learned only from prompt frames 0.1 s .. 1.0 s.
    memory_sum = np.zeros(N_HARMONICS, dtype=np.float64)
    prompt_count = 0
    for idx, t_ms in enumerate(times):
        if t_ms <= PROMPT_END_MS:
            m = strongest[idx]
            vec = all_amps[idx, m - MIDI_MIN, :]
            memory_sum += l2_unit(vec)
            prompt_count += 1
    if prompt_count > 0:
        memory = l2_unit(memory_sum / float(prompt_count))
    else:
        memory = np.zeros(N_HARMONICS, dtype=np.float64)

    main_preds: list[int] = []
    baseline_fundamental: list[int] = []
    baseline_greedy: list[int] = []
    last_prompt_idx = -1
    for idx, t_ms in enumerate(times):
        if t_ms <= PROMPT_END_MS:
            last_prompt_idx = idx

    prev: int | None = None
    for idx in range(n_frames):
        cands = candidates[idx]
        main_preds.append(
            pick_main(cands, all_amps[idx], memory)
        )
        strongest_midi = strongest[idx]
        baseline_fundamental.append(strongest_midi)

        if idx == 0 or idx == last_prompt_idx:
            cur = strongest_midi
        else:
            cur = pick_greedy(cands, funds[idx], int(prev))
        baseline_greedy.append(cur)
        prev = cur

    return {
        "frame_times_ms": times,
        "candidates": [list(c) for c in candidates],
        "main": main_preds,
        "baseline_fundamental": baseline_fundamental,
        "baseline_greedy": baseline_greedy,
        "memory_vector": [float(x) for x in memory],
    }
