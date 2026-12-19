"""128 synthesizer: in-memory controlled context-probe PCM (no file I/O).

Formal grid: 60 base groups (5 centers x 2 motives x 2 timbre swaps x 3 phase
seeds) x 2 shapes (crossing/return) x 3 conditions (clear/bridge/blind) = 360
synthetic probe cases. No audio is ever written; all synthesis is in memory.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

_BASE_DIR = Path(__file__).resolve().parent
_LOCAL_DIR = _BASE_DIR.parent
_P114_DIR = _LOCAL_DIR / "pitch-identity-114"
_P101_DIR = _LOCAL_DIR / "melody-crossing-101"
for _p in (_P114_DIR, _P101_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import synth101 as _s101  # noqa: E402
import synth114 as _s114  # noqa: E402

FS = 16000
NOTE_MS = 250
NOTE_SAMPLES = FS * NOTE_MS // 1000
N_NOTES = 13
TOTAL_SAMPLES = NOTE_SAMPLES * N_NOTES

PREFIX_NOTES = 7
PREFIX_SAMPLES = PREFIX_NOTES * NOTE_SAMPLES
J7_START = 7 * NOTE_SAMPLES
J7_END = 8 * NOTE_SAMPLES
PROBE_START = 8 * NOTE_SAMPLES
PROBE_END = 10 * NOTE_SAMPLES
RECOVERY_START = 10 * NOTE_SAMPLES
RECOVERY_END = TOTAL_SAMPLES

CENTERS = (56, 59, 62, 65, 68)
MOTIVES = ("a", "b")
SWAPS = (0, 1)
PHASE_SEEDS = (0, 1, 2)
SHAPES = ("crossing", "return")
CONDITIONS = ("clear", "bridge", "blind")
PROBE_NOTES = (8, 9)
MAIN_NOTES = (7, 8, 9, 10, 11, 12)
RECOVERY_NOTES = (10, 11, 12)
METHODS = ("N", "F", "dp_all", "dp_nr", "dp_nf", "dp_notime")

L_PREFIX = (-6, -4, -5, -2, -2, -1, 0)
H_PREFIX = (5, 5, 3, 4, 2, 1, 0)
MOTIVE_LOW = {
    "a": (-1, -3, -2, -4, -4, -5),
    "b": (-2, -1, -4, -3, -6, -4),
}
MOTIVE_HIGH = {
    "a": (2, 2, 4, 3, 5, 6),
    "b": (1, 4, 3, 5, 4, 3),
}


def _is_int(value) -> bool:
    return type(value) is int


def formal_offsets(motive: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if motive not in MOTIVES:
        raise ValueError(f"unknown motive: {motive!r}")
    low = tuple(int(x) for x in L_PREFIX) + tuple(int(x) for x in MOTIVE_LOW[motive])
    high = tuple(int(x) for x in H_PREFIX) + tuple(int(x) for x in MOTIVE_HIGH[motive])
    return low, high


def validate_track(
    center: int,
    low_pitches,
    high_pitches,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate a 13-note low/high pitch track (j6 is the only unison)."""
    if not _is_int(center):
        raise ValueError(f"center must be int, got {center!r}")
    low = tuple(low_pitches)
    high = tuple(high_pitches)
    if len(low) != N_NOTES or len(high) != N_NOTES:
        raise ValueError("low/high tracks must have exactly 13 notes")
    out_low: list[int] = []
    out_high: list[int] = []
    for j in range(N_NOTES):
        lo, hi = low[j], high[j]
        if not _is_int(lo) or not _is_int(hi):
            raise ValueError(f"pitches at j={j} must be integers")
        if not (45 <= lo <= 80) or not (45 <= hi <= 80):
            raise ValueError(f"pitches at j={j} out of MIDI 45..80: {(lo, hi)}")
        if j == 6:
            if lo != hi:
                raise ValueError(f"j=6 must be unison, got {(lo, hi)}")
        elif not lo < hi:
            raise ValueError(f"j={j} requires low < high, got {(lo, hi)}")
        out_low.append(int(lo))
        out_high.append(int(hi))
    if not out_low[0] < out_high[0]:
        raise ValueError("j=0 must have distinct low/high pitches")
    return tuple(out_low), tuple(out_high)


def pitch_trace(center: int, motive: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    offsets_low, offsets_high = formal_offsets(motive)
    low = tuple(int(center) + x for x in offsets_low)
    high = tuple(int(center) + x for x in offsets_high)
    return validate_track(center, low, high)


def truth_from_pitches(low_pitches, high_pitches, shape: str):
    if shape not in SHAPES:
        raise ValueError(f"unknown shape: {shape!r}")
    low = tuple(int(x) for x in low_pitches)
    high = tuple(int(x) for x in high_pitches)
    if len(low) != N_NOTES or len(high) != N_NOTES:
        raise ValueError("low/high tracks must have exactly 13 notes")
    t1: list[int] = []
    t2: list[int] = []
    for j in range(N_NOTES):
        if j <= 6:
            t1.append(low[j])
            t2.append(high[j])
        elif shape == "crossing":
            t1.append(high[j])
            t2.append(low[j])
        else:
            t1.append(low[j])
            t2.append(high[j])
    return tuple(t1), tuple(t2)


def truth_trace(center: int, motive: str, shape: str):
    low, high = pitch_trace(center, motive)
    return truth_from_pitches(low, high, shape)


def object_timbres(swap: int) -> tuple[int, int]:
    if not _is_int(swap) or swap not in SWAPS:
        raise ValueError(f"swap must be 0 or 1, got {swap!r}")
    return (1, 2) if swap == 0 else (2, 1)


def base_id(center: int, motive: str, swap: int, phase_seed: int) -> str:
    return f"base_c{int(center)}_m{motive}_sw{int(swap)}_p{int(phase_seed)}"


def case_id(
    condition: str,
    center: int,
    motive: str,
    shape: str,
    swap: int,
    phase_seed: int,
) -> str:
    return (
        f"ctx_{condition}_c{int(center)}_m{motive}_{shape}_"
        f"sw{int(swap)}_p{int(phase_seed)}"
    )


def base_groups() -> list[dict]:
    groups: list[dict] = []
    for center in CENTERS:
        for motive in MOTIVES:
            for swap in SWAPS:
                for phase_seed in PHASE_SEEDS:
                    groups.append(
                        {
                            "base_id": base_id(center, motive, swap, phase_seed),
                            "center": int(center),
                            "motive": motive,
                            "swap": int(swap),
                            "phase_seed": int(phase_seed),
                        }
                    )
    return groups


def case_specs() -> list[dict]:
    specs: list[dict] = []
    for group in base_groups():
        for shape in SHAPES:
            for condition in CONDITIONS:
                specs.append(
                    {
                        "case_id": case_id(
                            condition,
                            group["center"],
                            group["motive"],
                            shape,
                            group["swap"],
                            group["phase_seed"],
                        ),
                        "kind": "synthetic_probe",
                        "base_id": group["base_id"],
                        "condition": condition,
                        "center": group["center"],
                        "motive": group["motive"],
                        "shape": shape,
                        "timbre_swap": group["swap"],
                        "phase_seed": group["phase_seed"],
                    }
                )
    return specs


def array_sha256(arr: np.ndarray) -> str:
    """SHA-256 of contiguous little-endian float64 C-order bytes (lowercase)."""
    data = np.ascontiguousarray(arr, dtype="<f8")
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def pcm_case_hashes(pcm: np.ndarray) -> dict[str, str]:
    arr = np.asarray(pcm)
    if arr.shape != (TOTAL_SAMPLES, 2):
        raise ValueError(f"expected PCM shape {(TOTAL_SAMPLES, 2)}, got {arr.shape}")
    return {
        "pcm_sha256": array_sha256(arr),
        "prefix_sha256": array_sha256(arr[:PREFIX_SAMPLES]),
        "j7_sha256": array_sha256(arr[J7_START:J7_END]),
        "probe_sha256": array_sha256(arr[PROBE_START:PROBE_END]),
        "recovery_sha256": array_sha256(arr[RECOVERY_START:RECOVERY_END]),
    }


def _note(timbre: int, pitch_midi: int, phase_row: np.ndarray) -> np.ndarray:
    return _s114.synthesize_note(
        int(timbre), "varying", int(pitch_midi), np.asarray(phase_row, dtype=np.float64), FS
    )


def synthesize_trace(
    center: int,
    low_pitches,
    high_pitches,
    shape: str,
    swap: int,
    condition: str,
    phase_seed: int,
) -> np.ndarray:
    """Synthesize one case from an explicit validated low/high pitch track."""
    low, high = validate_track(center, low_pitches, high_pitches)
    if shape not in SHAPES:
        raise ValueError(f"unknown shape: {shape!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition!r}")
    if phase_seed not in _s101.PHASE_SEEDS:
        raise ValueError(f"unknown phase_seed: {phase_seed!r}")
    t1, t2 = truth_from_pitches(low, high, shape)
    timbre_obj1, timbre_obj2 = object_timbres(swap)
    src_obj1 = _s101.TIMBRE_TO_SOURCE[timbre_obj1]
    src_obj2 = _s101.TIMBRE_TO_SOURCE[timbre_obj2]
    phases = _s101.phase_tables(int(phase_seed))

    def clear_segment(j: int) -> np.ndarray:
        slot = 4 + j
        note1 = _note(timbre_obj1, t1[j], phases[src_obj1, slot])
        note2 = _note(timbre_obj2, t2[j], phases[src_obj2, slot])
        if j == 6:
            # Unison: explicit object order obj1 waveform + obj2 waveform.
            return note1 + note2
        if t1[j] == low[j] and t2[j] == high[j]:
            low_note, high_note = note1, note2
        elif t2[j] == low[j] and t1[j] == high[j]:
            low_note, high_note = note2, note1
        else:
            raise AssertionError(f"truth pitches do not match track at j={j}")
        return low_note + high_note

    def masked_segment(j: int) -> np.ndarray:
        slot = 4 + j
        if low[j] >= high[j]:
            raise AssertionError(f"masked note j={j} requires distinct low/high pitches")
        low_note = _note(1, low[j], phases[0, slot])
        high_note = _note(1, high[j], phases[1, slot])
        return low_note + high_note

    mono = np.zeros(TOTAL_SAMPLES, dtype=np.float64)
    for j in range(N_NOTES):
        if condition == "clear":
            seg = clear_segment(j)
        elif condition == "bridge":
            seg = masked_segment(j) if j in PROBE_NOTES else clear_segment(j)
        else:
            seg = masked_segment(j) if j >= 7 else clear_segment(j)
        start = j * NOTE_SAMPLES
        mono[start : start + NOTE_SAMPLES] = seg
    pcm = np.repeat(mono[:, np.newaxis], 2, axis=1)
    return np.ascontiguousarray(pcm, dtype=np.float64)


def synthesize_spec(spec: dict) -> np.ndarray:
    low, high = pitch_trace(int(spec["center"]), str(spec["motive"]))
    return synthesize_trace(
        int(spec["center"]),
        low,
        high,
        str(spec["shape"]),
        int(spec["swap"] if "swap" in spec else spec["timbre_swap"]),
        str(spec["condition"]),
        int(spec["phase_seed"]),
    )
