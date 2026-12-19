"""114 synthesizer: new controlled stereo PCM only (no audio files written).

New 13-note no-prompt trajectory, 16 kHz centered stereo, two paired timbre
conditions (static 101 harmonics; pitch-dependent fixed absolute resonance),
and same-timbre equal-amplitude negative pairs. Only reads synth101 for phase
tables, envelope, base timbres and PCM hashing.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_BASE_DIR = Path(__file__).resolve().parent
_T101_DIR = _BASE_DIR.parent / "melody-crossing-101"
if str(_T101_DIR) not in sys.path:
    sys.path.insert(0, str(_T101_DIR))

import synth101 as _s101  # noqa: E402

FS = 16000
NOTE_MS = 250
N_DUAL = 13
NOTE_SAMPLES = FS * NOTE_MS // 1000
TOTAL_SAMPLES = NOTE_SAMPLES * N_DUAL

REL_D = (-5, -3, -4, -2, -3, -1, 0, 2, 1, 4, 3, 6, 5)
CONDITIONS = ("static", "varying")
CENTERS = (60, 64, 67)
DIRECTIONS = (1, -1)
SWAPS = (0, 1)
SHAPES = ("crossing", "return")
LEVELS_DB = (0, 6)
PHASE_SEEDS = (0, 1, 2)
TIMBRES = (1, 2)

RESONANCE_F = {1: 900.0, 2: 1700.0}
RESONANCE_WIDTH = 300.0
RESONANCE_FLOOR = 0.25

CASE_COLUMNS = [
    "case_id",
    "kind",
    "pair_id",
    "peer_case_id",
    "timbre_condition",
    "center",
    "direction",
    "swap",
    "shape",
    "level_db",
    "phase_seed",
    "timbre_A",
    "timbre_B",
    "timbre_pool",
    "dual_pA",
    "dual_pB",
    "dual_gainA",
    "dual_gainB",
    "phase_source_A_dual",
    "phase_source_B_dual",
    "pcm_rendering",
    "canonical_shape",
    "paired_pcm_id",
    "paired_pcm_array_equal",
    "pcm_sha256",
    "n_samples",
    "sample_rate",
    "n_frames",
    "truth_obj1_voice",
    "truth_obj2_voice",
    "truth_obj1_pitches",
    "truth_obj2_pitches",
]


def direction_token(direction: int) -> str:
    if direction == 1:
        return "p"
    if direction == -1:
        return "m"
    raise ValueError(f"unsupported direction: {direction}")


def relative_offsets(shape: str) -> tuple[int, ...]:
    if shape == "crossing":
        return tuple(REL_D)
    if shape == "return":
        return tuple(-int(d) if j >= 7 else int(d) for j, d in enumerate(REL_D))
    raise ValueError(f"unknown shape: {shape}")


def dual_pitches(center: int, direction: int, shape: str) -> tuple[list[int], list[int]]:
    offs = relative_offsets(shape)
    pa = [int(center) + int(direction) * int(x) for x in offs]
    pb = [2 * int(center) - p for p in pa]
    return pa, pb


def truth_identities(center: int, direction: int, shape: str):
    pa, pb = dual_pitches(center, direction, shape)
    if pa[0] == pb[0]:
        raise ValueError("j=0 pitches must differ")
    if pa[0] < pb[0]:
        return "A", "B", pa, pb
    return "B", "A", pb, pa


def timbre_ratios(timbre: int, condition: str, pitch_midi: int) -> tuple[float, ...]:
    if timbre not in TIMBRES:
        raise ValueError(f"unknown timbre: {timbre}")
    base = _s101.TIMBRES[int(timbre)]
    if condition == "static":
        return tuple(float(x) for x in base)
    if condition != "varying":
        raise ValueError(f"unknown timbre condition: {condition}")
    f0 = _s101.midi_to_hz(int(pitch_midi))
    center_f = RESONANCE_F[int(timbre)]
    out: list[float] = []
    for h, ratio in enumerate(base, start=1):
        hf = float(h) * f0
        gain = RESONANCE_FLOOR + math.exp(
            -0.5 * ((hf - center_f) / RESONANCE_WIDTH) ** 2
        )
        out.append(float(ratio) * float(gain))
    return tuple(out)


def synthesize_note(
    timbre: int,
    condition: str,
    pitch_midi: int,
    phases_row: np.ndarray,
    fs: int = FS,
) -> np.ndarray:
    """One enveloped, RMS-normalized note (unit RMS before external gain)."""
    phases = np.asarray(phases_row, dtype=np.float64)
    if phases.shape != (8,):
        raise ValueError(f"expected 8 phase values, got {phases.shape}")
    fs_int = int(fs)
    n = int(round(fs_int * NOTE_MS / 1000.0))
    t = np.arange(n, dtype=np.float64) / float(fs_int)
    f0 = _s101.midi_to_hz(int(pitch_midi))
    ratios = timbre_ratios(timbre, condition, pitch_midi)
    wave = np.zeros(n, dtype=np.float64)
    for harmonic, ratio in enumerate(ratios, start=1):
        freq = float(harmonic) * f0
        if freq > float(fs_int) / 2.0:
            continue
        wave += float(ratio) * np.sin(
            2.0 * np.pi * freq * t + float(phases[harmonic - 1])
        )
    shaped = wave * _s101.note_envelope(fs_int)
    rms = float(np.sqrt(np.mean(shaped * shaped)))
    if rms == 0.0:
        return np.zeros_like(shaped)
    return shaped / rms


def timbre_pair(swap: int) -> tuple[int, int]:
    if int(swap) == 0:
        return 1, 2
    if int(swap) == 1:
        return 2, 1
    raise ValueError(f"swap must be 0 or 1, got {swap}")


def positive_factor_specs() -> list[dict]:
    specs: list[dict] = []
    for center in CENTERS:
        for direction in DIRECTIONS:
            for swap in SWAPS:
                for shape in SHAPES:
                    for level_db in LEVELS_DB:
                        for phase_seed in PHASE_SEEDS:
                            specs.append(
                                {
                                    "center": int(center),
                                    "direction": int(direction),
                                    "swap": int(swap),
                                    "shape": shape,
                                    "level_db": int(level_db),
                                    "phase_seed": int(phase_seed),
                                }
                            )
    return specs


def positive_pair_id(spec: dict) -> str:
    return (
        f"c{int(spec['center'])}_d{direction_token(int(spec['direction']))}_"
        f"sw{int(spec['swap'])}_{spec['shape']}_l{int(spec['level_db'])}_"
        f"p{int(spec['phase_seed'])}"
    )


def positive_case_id(spec: dict, condition: str) -> str:
    return f"pos_{condition}_{positive_pair_id(spec)}"


def synthesize_positive(spec: dict, condition: str) -> np.ndarray:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown timbre condition: {condition}")
    center = int(spec["center"])
    direction = int(spec["direction"])
    swap = int(spec["swap"])
    shape = str(spec["shape"])
    level_db = int(spec["level_db"])
    phase_seed = int(spec["phase_seed"])
    timbre_a, timbre_b = timbre_pair(swap)
    src_a = _s101.TIMBRE_TO_SOURCE[timbre_a]
    src_b = _s101.TIMBRE_TO_SOURCE[timbre_b]
    phases = _s101.phase_tables(phase_seed)
    gains_a, gains_b = _s101.dual_gains(level_db)
    pa, pb = dual_pitches(center, direction, shape)
    mono = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    for j in range(N_DUAL):
        n = 4 + j
        note_a = synthesize_note(
            timbre_a, condition, pa[j], phases[src_a, n]
        ) * float(gains_a[j])
        note_b = synthesize_note(
            timbre_b, condition, pb[j], phases[src_b, n]
        ) * float(gains_b[j])
        mono[j * NOTE_SAMPLES : (j + 1) * NOTE_SAMPLES] = note_a + note_b
    pcm = np.repeat(mono[:, np.newaxis], 2, axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float64)


def positive_row(spec: dict, condition: str, pcm: np.ndarray) -> dict:
    center = int(spec["center"])
    direction = int(spec["direction"])
    swap = int(spec["swap"])
    shape = str(spec["shape"])
    level_db = int(spec["level_db"])
    phase_seed = int(spec["phase_seed"])
    timbre_a, timbre_b = timbre_pair(swap)
    src_a = _s101.TIMBRE_TO_SOURCE[timbre_a]
    src_b = _s101.TIMBRE_TO_SOURCE[timbre_b]
    pa, pb = dual_pitches(center, direction, shape)
    gains_a, gains_b = _s101.dual_gains(level_db)
    voice1, voice2, t1, t2 = truth_identities(center, direction, shape)
    other_condition = "varying" if condition == "static" else "static"
    other = dict(spec)
    return {
        "case_id": positive_case_id(spec, condition),
        "kind": "positive",
        "pair_id": positive_pair_id(spec),
        "peer_case_id": positive_case_id(other, other_condition),
        "timbre_condition": condition,
        "center": center,
        "direction": direction,
        "swap": swap,
        "shape": shape,
        "level_db": level_db,
        "phase_seed": phase_seed,
        "timbre_A": timbre_a,
        "timbre_B": timbre_b,
        "timbre_pool": "",
        "dual_pA": ";".join(str(x) for x in pa),
        "dual_pB": ";".join(str(x) for x in pb),
        "dual_gainA": ";".join(format(float(x), ".17g") for x in gains_a),
        "dual_gainB": ";".join(format(float(x), ".17g") for x in gains_b),
        "phase_source_A_dual": ";".join(str(src_a) for _ in range(N_DUAL)),
        "phase_source_B_dual": ";".join(str(src_b) for _ in range(N_DUAL)),
        "pcm_rendering": f"positive_{condition}_101_harmonics"
        if condition == "static"
        else "positive_varying_absolute_resonance",
        "canonical_shape": shape,
        "paired_pcm_id": "",
        "paired_pcm_array_equal": "",
        "pcm_sha256": _s101.pcm_sha256(pcm),
        "n_samples": int(pcm.shape[0]),
        "sample_rate": FS,
        "n_frames": 158,
        "truth_obj1_voice": voice1,
        "truth_obj2_voice": voice2,
        "truth_obj1_pitches": ";".join(str(x) for x in t1),
        "truth_obj2_pitches": ";".join(str(x) for x in t2),
    }


def negative_pair_specs() -> list[dict]:
    specs: list[dict] = []
    for condition in CONDITIONS:
        for center in CENTERS:
            for direction in DIRECTIONS:
                for timbre in TIMBRES:
                    for phase_seed in PHASE_SEEDS:
                        specs.append(
                            {
                                "timbre_condition": condition,
                                "center": int(center),
                                "direction": int(direction),
                                "timbre": int(timbre),
                                "phase_seed": int(phase_seed),
                            }
                        )
    return specs


def negative_pair_id(pair_spec: dict) -> str:
    return (
        f"negpair_{pair_spec['timbre_condition']}_"
        f"c{int(pair_spec['center'])}_d{direction_token(int(pair_spec['direction']))}_"
        f"T{int(pair_spec['timbre'])}_p{int(pair_spec['phase_seed'])}"
    )


def negative_case_id(pair_spec: dict, shape: str) -> str:
    return (
        f"neg_{pair_spec['timbre_condition']}_"
        f"c{int(pair_spec['center'])}_d{direction_token(int(pair_spec['direction']))}_"
        f"T{int(pair_spec['timbre'])}_p{int(pair_spec['phase_seed'])}_{shape}"
    )


def synthesize_negative(
    center: int,
    direction: int,
    timbre: int,
    phase_seed: int,
    condition: str,
    hypothesis: str,
) -> np.ndarray:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown timbre condition: {condition}")
    if hypothesis not in SHAPES:
        raise ValueError(f"unknown hypothesis: {hypothesis}")
    if timbre not in TIMBRES:
        raise ValueError(f"unknown timbre: {timbre}")
    pa, pb = dual_pitches(int(center), int(direction), hypothesis)
    phases = _s101.phase_tables(int(phase_seed))
    mono = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    for j in range(N_DUAL):
        n = 4 + j
        if hypothesis == "return" and j >= 7:
            src_a, src_b = 1, 0
        else:
            src_a, src_b = 0, 1
        note_a = synthesize_note(int(timbre), condition, pa[j], phases[src_a, n])
        note_b = synthesize_note(int(timbre), condition, pb[j], phases[src_b, n])
        mono[j * NOTE_SAMPLES : (j + 1) * NOTE_SAMPLES] = note_a + note_b
    pcm = np.repeat(mono[:, np.newaxis], 2, axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float64)


def negative_row(
    pair_spec: dict,
    hypothesis: str,
    canonical_pcm: np.ndarray,
    array_equal_verified: bool,
) -> dict:
    condition = str(pair_spec["timbre_condition"])
    center = int(pair_spec["center"])
    direction = int(pair_spec["direction"])
    timbre = int(pair_spec["timbre"])
    phase_seed = int(pair_spec["phase_seed"])
    pa, pb = dual_pitches(center, direction, hypothesis)
    voice1, voice2, t1, t2 = truth_identities(center, direction, hypothesis)
    if hypothesis == "crossing":
        src_a = [0] * N_DUAL
        src_b = [1] * N_DUAL
    else:
        src_a = [0] * 7 + [1] * 6
        src_b = [1] * 7 + [0] * 6
    other = "return" if hypothesis == "crossing" else "crossing"
    return {
        "case_id": negative_case_id(pair_spec, hypothesis),
        "kind": "negative_same_timbre",
        "pair_id": negative_pair_id(pair_spec),
        "peer_case_id": negative_case_id(pair_spec, other),
        "timbre_condition": condition,
        "center": center,
        "direction": direction,
        "swap": "",
        "shape": hypothesis,
        "level_db": 0,
        "phase_seed": phase_seed,
        "timbre_A": timbre,
        "timbre_B": timbre,
        "timbre_pool": timbre,
        "dual_pA": ";".join(str(x) for x in pa),
        "dual_pB": ";".join(str(x) for x in pb),
        "dual_gainA": ";".join("1" for _ in range(N_DUAL)),
        "dual_gainB": ";".join("1" for _ in range(N_DUAL)),
        "phase_source_A_dual": ";".join(str(x) for x in src_a),
        "phase_source_B_dual": ";".join(str(x) for x in src_b),
        "pcm_rendering": "canonical_crossing_reused_for_both_truths",
        "canonical_shape": "crossing",
        "paired_pcm_id": negative_pair_id(pair_spec),
        "paired_pcm_array_equal": "1" if array_equal_verified else "0",
        "pcm_sha256": _s101.pcm_sha256(canonical_pcm),
        "n_samples": int(canonical_pcm.shape[0]),
        "sample_rate": FS,
        "n_frames": 158,
        "truth_obj1_voice": voice1,
        "truth_obj2_voice": voice2,
        "truth_obj1_pitches": ";".join(str(x) for x in t1),
        "truth_obj2_pitches": ";".join(str(x) for x in t2),
    }
