"""101 synthesizer: new controlled stereo PCM only (no audio files written)."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

import numpy as np

FS = 16000
BASE_SEED = 101
NOTE_MS = 250
N_PROMPT = 4
N_DUAL = 13
N_NOTES = N_PROMPT + N_DUAL
NOTE_SAMPLES = FS * NOTE_MS // 1000
TOTAL_SAMPLES = NOTE_SAMPLES * N_NOTES

PHASE_SEEDS = (0, 1, 2)
CENTERS = (60, 64, 67)
DIRECTIONS = (1, -1)
SWAPS = (0, 1)
SHAPES = ("crossing", "return")
LEVELS_DB = (0, 6)
TIMBRE_IDS = (1, 2)

TIMBRE_1 = (1.0, 0.75, 0.15, 0.5, 0.1, 0.35, 0.08, 0.25)
TIMBRE_2 = (1.0, 0.12, 0.7, 0.1, 0.45, 0.08, 0.30, 0.06)
TIMBRES = {1: TIMBRE_1, 2: TIMBRE_2}
TIMBRE_TO_SOURCE = {1: 0, 2: 1}

CASE_COLUMNS = [
    "case_id",
    "kind",
    "center",
    "direction",
    "swap",
    "shape",
    "level_db",
    "phase_seed",
    "timbre_A",
    "timbre_B",
    "timbre_pool",
    "prompt_pitches",
    "prompt_phase_source_A",
    "dual_pA",
    "dual_pB",
    "dual_gainA",
    "dual_gainB",
    "phase_source_A_dual_truth",
    "phase_source_B_dual_truth",
    "pcm_rendering",
    "canonical_shape",
    "paired_pcm_id",
    "paired_pcm_array_equal",
    "pcm_sha256",
    "n_samples",
    "sample_rate",
    "n_frames",
]


def midi_to_hz(midi: int | float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def direction_token(direction: int) -> str:
    if direction == 1:
        return "p"
    if direction == -1:
        return "m"
    raise ValueError(f"unsupported direction: {direction}")


def prompt_pitches(center: int, direction: int) -> list[int]:
    return [int(center + direction * (k - 6)) for k in (-4, -3, -2, -1)]


def dual_pitches(center: int, direction: int, shape: str, j: int) -> tuple[int, int]:
    if not (0 <= j < N_DUAL):
        raise ValueError(f"dual index out of range: {j}")
    if shape == "crossing":
        p_a = center + direction * (j - 6)
    elif shape == "return":
        p_a = center - direction * abs(j - 6)
    else:
        raise ValueError(f"unknown shape: {shape}")
    return int(p_a), int(2 * center - p_a)


def dual_pitch_lists(center: int, direction: int, shape: str) -> tuple[list[int], list[int]]:
    pa: list[int] = []
    pb: list[int] = []
    for j in range(N_DUAL):
        a, b = dual_pitches(center, direction, shape, j)
        pa.append(a)
        pb.append(b)
    return pa, pb


def relative_gain(level_db: int) -> float:
    return float(10.0 ** (float(level_db) / 20.0))


def dual_gains(level_db: int) -> tuple[list[float], list[float]]:
    g_rel = relative_gain(level_db)
    gains_a: list[float] = []
    gains_b: list[float] = []
    for j in range(N_DUAL):
        if j <= 6:
            gains_a.append(1.0)
            gains_b.append(g_rel)
        else:
            gains_a.append(g_rel)
            gains_b.append(1.0)
    return gains_a, gains_b


@lru_cache(maxsize=8)
def phase_tables(phase_seed: int) -> np.ndarray:
    """Two independent harmonic-phase sources for a phase seed.

    Returns shape (2, 17, 8): source, global note slot, harmonic 1..8.
    Root entropy is fixed seed 101; three phase seeds are indices 0,1,2.
    """
    if phase_seed not in PHASE_SEEDS:
        raise ValueError(f"unknown phase seed index: {phase_seed}")
    tables = []
    for source in (0, 1):
        seed_seq = np.random.SeedSequence([BASE_SEED, int(phase_seed), int(source)])
        rng = np.random.default_rng(seed_seq)
        tables.append(rng.uniform(0.0, 2.0 * np.pi, size=(N_NOTES, 8)))
    arr = np.stack(tables, axis=0)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=8)
def note_envelope(fs: int = FS) -> np.ndarray:
    duration_s = NOTE_MS / 1000.0
    ramp_s = 0.010
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float64) / float(fs)
    env = np.ones(n, dtype=np.float64)
    mask_in = t < ramp_s
    env[mask_in] = 0.5 * (1.0 - np.cos(np.pi * t[mask_in] / ramp_s))
    mask_out = t > (duration_s - ramp_s)
    env[mask_out] = 0.5 * (
        1.0 + np.cos(np.pi * (t[mask_out] - (duration_s - ramp_s)) / ramp_s)
    )
    env.setflags(write=False)
    return env


def normalized_note(
    timbre_id: int,
    pitch_midi: int,
    harmonic_phases: np.ndarray,
    fs: int = FS,
) -> np.ndarray:
    """One shaped note, globally RMS-normalized to exactly 1 before gain."""
    if timbre_id not in TIMBRES:
        raise ValueError(f"unknown timbre: {timbre_id}")
    ratios = TIMBRES[timbre_id]
    phases = np.asarray(harmonic_phases, dtype=np.float64)
    if phases.shape != (8,):
        raise ValueError(f"expected 8 harmonic phases, got {phases.shape}")
    n = int(round(fs * NOTE_MS / 1000))
    t = np.arange(n, dtype=np.float64) / float(fs)
    f0 = midi_to_hz(pitch_midi)
    wave = np.zeros(n, dtype=np.float64)
    for harmonic, ratio in enumerate(ratios, start=1):
        freq = harmonic * f0
        if freq > fs / 2.0:
            continue
        wave += float(ratio) * np.sin(2.0 * np.pi * freq * t + phases[harmonic - 1])
    shaped = wave * note_envelope(fs)
    rms = float(np.sqrt(np.mean(shaped * shaped)))
    if rms == 0.0:
        return np.zeros_like(shaped)
    return shaped / rms


def positive_case_id(
    center: int,
    direction: int,
    swap: int,
    shape: str,
    level_db: int,
    phase_seed: int,
) -> str:
    return (
        f"pos_c{center}_d{direction_token(direction)}_sw{swap}_"
        f"{shape}_l{level_db}_p{phase_seed}"
    )


def positive_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for center in CENTERS:
        for direction in DIRECTIONS:
            for swap in SWAPS:
                for shape in SHAPES:
                    for level_db in LEVELS_DB:
                        for phase_seed in PHASE_SEEDS:
                            specs.append(
                                {
                                    "case_id": positive_case_id(
                                        center, direction, swap, shape, level_db, phase_seed
                                    ),
                                    "kind": "positive",
                                    "center": center,
                                    "direction": direction,
                                    "swap": swap,
                                    "shape": shape,
                                    "level_db": level_db,
                                    "phase_seed": phase_seed,
                                }
                            )
    return specs


def synthesize_positive(spec: dict[str, Any]) -> np.ndarray:
    center = int(spec["center"])
    direction = int(spec["direction"])
    swap = int(spec["swap"])
    shape = str(spec["shape"])
    level_db = int(spec["level_db"])
    phase_seed = int(spec["phase_seed"])
    phases = phase_tables(phase_seed)

    if swap == 0:
        timbre_a, timbre_b = 1, 2
    elif swap == 1:
        timbre_a, timbre_b = 2, 1
    else:
        raise ValueError(f"swap must be 0 or 1, got {swap}")
    src_a = TIMBRE_TO_SOURCE[timbre_a]
    src_b = TIMBRE_TO_SOURCE[timbre_b]

    mono = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    for n, pitch in enumerate(prompt_pitches(center, direction)):
        note = normalized_note(timbre_a, pitch, phases[src_a, n])
        mono[n * NOTE_SAMPLES : (n + 1) * NOTE_SAMPLES] = note

    gains_a, gains_b = dual_gains(level_db)
    for j in range(N_DUAL):
        n = N_PROMPT + j
        pitch_a, pitch_b = dual_pitches(center, direction, shape, j)
        note_a = normalized_note(timbre_a, pitch_a, phases[src_a, n]) * gains_a[j]
        note_b = normalized_note(timbre_b, pitch_b, phases[src_b, n]) * gains_b[j]
        mono[n * NOTE_SAMPLES : (n + 1) * NOTE_SAMPLES] = note_a + note_b

    pcm = np.repeat(mono[:, np.newaxis], 2, axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float64)


def positive_case_row(spec: dict[str, Any], pcm: np.ndarray) -> dict[str, Any]:
    center = int(spec["center"])
    direction = int(spec["direction"])
    swap = int(spec["swap"])
    shape = str(spec["shape"])
    level_db = int(spec["level_db"])
    phase_seed = int(spec["phase_seed"])
    timbre_a, timbre_b = (1, 2) if swap == 0 else (2, 1)
    src_a = TIMBRE_TO_SOURCE[timbre_a]
    src_b = TIMBRE_TO_SOURCE[timbre_b]
    pa, pb = dual_pitch_lists(center, direction, shape)
    gains_a, gains_b = dual_gains(level_db)
    prompt = prompt_pitches(center, direction)
    return {
        "case_id": spec["case_id"],
        "kind": "positive",
        "center": center,
        "direction": direction,
        "swap": swap,
        "shape": shape,
        "level_db": level_db,
        "phase_seed": phase_seed,
        "timbre_A": timbre_a,
        "timbre_B": timbre_b,
        "timbre_pool": "",
        "prompt_pitches": ";".join(str(x) for x in prompt),
        "prompt_phase_source_A": ";".join([str(src_a)] * N_PROMPT),
        "dual_pA": ";".join(str(x) for x in pa),
        "dual_pB": ";".join(str(x) for x in pb),
        "dual_gainA": ";".join(format(x, ".17g") for x in gains_a),
        "dual_gainB": ";".join(format(x, ".17g") for x in gains_b),
        "phase_source_A_dual_truth": ";".join([str(src_a)] * N_DUAL),
        "phase_source_B_dual_truth": ";".join([str(src_b)] * N_DUAL),
        "pcm_rendering": "full_positive_synthesis",
        "canonical_shape": shape,
        "paired_pcm_id": "",
        "paired_pcm_array_equal": "",
        "pcm_sha256": pcm_sha256(pcm),
        "n_samples": int(pcm.shape[0]),
        "sample_rate": FS,
        "n_frames": "",
    }


def negative_pair_id(center: int, direction: int, timbre: int, phase_seed: int) -> str:
    return (
        f"negpair_c{center}_d{direction_token(direction)}_"
        f"T{timbre}_p{phase_seed}"
    )


def negative_case_id(pair_id: str, shape: str) -> str:
    return f"{pair_id}_{shape}"


def negative_pair_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for center in CENTERS:
        for direction in DIRECTIONS:
            for timbre in TIMBRE_IDS:
                for phase_seed in PHASE_SEEDS:
                    pid = negative_pair_id(center, direction, timbre, phase_seed)
                    specs.append(
                        {
                            "pair_id": pid,
                            "center": center,
                            "direction": direction,
                            "timbre": timbre,
                            "phase_seed": phase_seed,
                        }
                    )
    return specs


def synthesize_negative(
    center: int,
    direction: int,
    timbre: int,
    phase_seed: int,
    hypothesis: str,
) -> np.ndarray:
    """Same-timbre, 0 dB pair member.

    hypothesis='crossing': canonical phase sources A=0, B=1 everywhere.
    hypothesis='return':   phase sources are swapped for dual j>=7
                           (A=1, B=0), making PCM sample-identical to crossing.
    """
    if timbre not in TIMBRES:
        raise ValueError(f"unknown timbre: {timbre}")
    if hypothesis not in ("crossing", "return"):
        raise ValueError(f"unknown hypothesis: {hypothesis}")
    phases = phase_tables(phase_seed)

    mono = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    for n, pitch in enumerate(prompt_pitches(center, direction)):
        note = normalized_note(timbre, pitch, phases[0, n])
        mono[n * NOTE_SAMPLES : (n + 1) * NOTE_SAMPLES] = note

    for j in range(N_DUAL):
        n = N_PROMPT + j
        pitch_a, pitch_b = dual_pitches(center, direction, hypothesis, j)
        if hypothesis == "return" and j >= 7:
            src_a, src_b = 1, 0
        else:
            src_a, src_b = 0, 1
        note_a = normalized_note(timbre, pitch_a, phases[src_a, n])
        note_b = normalized_note(timbre, pitch_b, phases[src_b, n])
        mono[n * NOTE_SAMPLES : (n + 1) * NOTE_SAMPLES] = note_a + note_b

    pcm = np.repeat(mono[:, np.newaxis], 2, axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float64)


def negative_case_row(
    pair_spec: dict[str, Any],
    hypothesis: str,
    canonical_pcm: np.ndarray,
    array_equal_verified: bool,
) -> dict[str, Any]:
    center = int(pair_spec["center"])
    direction = int(pair_spec["direction"])
    timbre = int(pair_spec["timbre"])
    phase_seed = int(pair_spec["phase_seed"])
    pa, pb = dual_pitch_lists(center, direction, hypothesis)
    prompt = prompt_pitches(center, direction)
    if hypothesis == "crossing":
        src_a_dual = [0] * N_DUAL
        src_b_dual = [1] * N_DUAL
    else:
        src_a_dual = [0] * 7 + [1] * 6
        src_b_dual = [1] * 7 + [0] * 6
    return {
        "case_id": negative_case_id(pair_spec["pair_id"], hypothesis),
        "kind": "negative_same_timbre",
        "center": center,
        "direction": direction,
        "swap": "",
        "shape": hypothesis,
        "level_db": 0,
        "phase_seed": phase_seed,
        "timbre_A": timbre,
        "timbre_B": timbre,
        "timbre_pool": timbre,
        "prompt_pitches": ";".join(str(x) for x in prompt),
        "prompt_phase_source_A": ";".join(["0"] * N_PROMPT),
        "dual_pA": ";".join(str(x) for x in pa),
        "dual_pB": ";".join(str(x) for x in pb),
        "dual_gainA": ";".join(["1"] * N_DUAL),
        "dual_gainB": ";".join(["1"] * N_DUAL),
        "phase_source_A_dual_truth": ";".join(str(x) for x in src_a_dual),
        "phase_source_B_dual_truth": ";".join(str(x) for x in src_b_dual),
        "pcm_rendering": "canonical_crossing_reused_for_both_truths",
        "canonical_shape": "crossing",
        "paired_pcm_id": pair_spec["pair_id"],
        "paired_pcm_array_equal": "1" if array_equal_verified else "0",
        "pcm_sha256": pcm_sha256(canonical_pcm),
        "n_samples": int(canonical_pcm.shape[0]),
        "sample_rate": FS,
        "n_frames": "",
    }


def pcm_sha256(pcm: np.ndarray) -> str:
    arr = np.ascontiguousarray(pcm, dtype="<f8")
    return hashlib.sha256(arr.tobytes(order="C")).hexdigest()
