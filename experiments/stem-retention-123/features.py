"""Shared constants, formatting and hash helpers for study 123.

No chart/MIDI reader is imported here; Phase A uses only PCM stems.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA_PLAN_SEAL = "stem-retention-123-plan-seal-v1"
SCHEMA_FREEZE = "stem-retention-123-freeze-v1"
SCHEMA_INPUTS = "stem-retention-123-input-hashes-v1"
SCHEMA_A_CLOSURE = "stem-retention-123-closure-118-v1"
SCHEMA_B_CLOSURE = "stem-retention-123-baseline-118-v1"
SCHEMA_SUMMARY = "stem-retention-123-summary-v1"
SCHEMA_VERDICT = "stem-retention-123-verdict-v1"
SCHEMA_RUN_MANIFEST = "stem-retention-123-recompute-manifest-v1"

SCHEMA_118_FREEZE = "group-start-118-freeze-v1"
SCHEMA_102_FREEZE = "retention-recurrence-102-freeze-v1"

SECT_SHA = "9022f68edeab22a602cb22de02bd1fba0cacdff940ea7a9977f32a1a7e5e43c7"
MULD_SHA = "321c0f674d8d0d17981416eb46e030ef82b9420ac405febae753e66ed35468c7"
SECT_PREFIX = "fretsonfire-songs-sectoid-1.dfsg"
MULD_PREFIX = "fretsonfire-songs-muldjord-2.dfsg"

PLAN_REL = "local/stem-retention-123/plan.md"
PLAN_SEAL_REL = "local/stem-retention-123/logs/plan_sha256.json"
OUR_DIR_REL = "local/stem-retention-123"

REF_118_REL = "local/group-start-118"
REF_118_FROZEN_REL = f"{REF_118_REL}/build/run1"
REF_118_RECOMPUTE_REL = f"{REF_118_REL}/recompute/run1"
REF_102_REL = "local/retention-recurrence-102"
REF_102_FROZEN_REL = f"{REF_102_REL}/build/run1"
REF_102_RECOMPUTE_REL = f"{REF_102_REL}/recompute/run1"

PIN_118_MANIFEST = "24e565acf5a87b98fc712ce9e73b80213531c21a69333f2cbed1113398ecc50c"
PIN_118_SONGS = "5a9a1fc419a2ab6f0a4b58c8506783d3f1c6b7e89711196e8117283466867596"
PIN_118_PULSE = "20be9aabbe279070e9b0b5fbf0fdad4730e82c2f0c677a4563d3746955df2237"
PIN_TIER_MAP = "7aa73e8b8b9ba1ae543abe5ac07d389f1144236cae2430b0d8dd44aaa501c54d"

FOF_SONGS = [
    {
        "song": "sectoid:Escape from chaosland",
        "group": "FoF",
        "author": "Sectoid",
        "title": "Escape from chaosland",
        "original_split": "train",
        "archive_rel": "local/sectoid.tar.gz",
        "archive_prefix": SECT_PREFIX,
        "archive_sha": SECT_SHA,
    },
    {
        "song": "sectoid:Feelings",
        "group": "FoF",
        "author": "Sectoid",
        "title": "Feelings",
        "original_split": "train",
        "archive_rel": "local/sectoid.tar.gz",
        "archive_prefix": SECT_PREFIX,
        "archive_sha": SECT_SHA,
    },
    {
        "song": "sectoid:Metal madness",
        "group": "FoF",
        "author": "Sectoid",
        "title": "Metal madness",
        "original_split": "validation",
        "archive_rel": "local/sectoid.tar.gz",
        "archive_prefix": SECT_PREFIX,
        "archive_sha": SECT_SHA,
    },
    {
        "song": "sectoid:War of freedom",
        "group": "FoF",
        "author": "Sectoid",
        "title": "War of freedom",
        "original_split": "test",
        "archive_rel": "local/sectoid.tar.gz",
        "archive_prefix": SECT_PREFIX,
        "archive_sha": SECT_SHA,
    },
    {
        "song": "muldjord:armygeddon",
        "group": "FoF",
        "author": "Muldjord",
        "title": "armygeddon",
        "original_split": "external",
        "archive_rel": "local/muldjord.tar.gz",
        "archive_prefix": MULD_PREFIX,
        "archive_sha": MULD_SHA,
    },
    {
        "song": "muldjord:chaos_god",
        "group": "FoF",
        "author": "Muldjord",
        "title": "chaos_god",
        "original_split": "external",
        "archive_rel": "local/muldjord.tar.gz",
        "archive_prefix": MULD_PREFIX,
        "archive_sha": MULD_SHA,
    },
    {
        "song": "muldjord:internal_degeneration",
        "group": "FoF",
        "author": "Muldjord",
        "title": "internal_degeneration",
        "original_split": "external",
        "archive_rel": "local/muldjord.tar.gz",
        "archive_prefix": MULD_PREFIX,
        "archive_sha": MULD_SHA,
    },
    {
        "song": "muldjord:mutilated_mime",
        "group": "FoF",
        "author": "Muldjord",
        "title": "mutilated_mime",
        "original_split": "external",
        "archive_rel": "local/muldjord.tar.gz",
        "archive_prefix": MULD_PREFIX,
        "archive_sha": MULD_SHA,
    },
]
FOF_ORDER = [x["song"] for x in FOF_SONGS]
FOF_BY_SONG = {x["song"]: x for x in FOF_SONGS}
FOF_SCORES = {
    "scores/sectoid__Escape_from_chaosland.csv": "c6fef198fca35b0ab8db81a5fa563a3b0adf3b1ff7040e7cc890ec1d9b71e893",
    "scores/sectoid__Feelings.csv": "f5f4f9a28b1e448ae35c979cf7c8a3c453b64b18ab2552f7688db72b01d49943",
    "scores/sectoid__Metal_madness.csv": "e03250117caf5a240fe29c88f9502cd6b58b71a9451f31352cb5f08f279c6efa",
    "scores/sectoid__War_of_freedom.csv": "ee4c7f807ff0264904631b85242af9edd92cb89cb0ed06cd3c23cab0bfb76de5",
    "scores/muldjord__armygeddon.csv": "2013f2ac65f98f5da36c842a9e30036426cdd1535c18fa2089f78c25f2e36670",
    "scores/muldjord__chaos_god.csv": "67c357cbc6578c2bd351d6f1d302aba6d5051e043828d6bad09417cb8cd5f1bb",
    "scores/muldjord__internal_degeneration.csv": "f7cd0dccbcedb9d3d813e8ba596d5fede3bbd4cd46987ee520e1157cb60d2abd",
    "scores/muldjord__mutilated_mime.csv": "bb085781fabfe3566c8b03bfe1055580ce5d799db05ad4dbf90881230c78895d",
}

PULSE118_FIELDS = (
    "song", "bpm", "period_ms", "phase_ms", "contrast", "alternative_bpm", "n_beats", "K",
)
PULSE123_FIELDS = [
    "song", "bpm", "period_ms", "phase_ms", "contrast", "alternative_bpm", "n_beats", "K",
    "shift4_cells", "shift35_cells",
]
SCORE118_FIELDS = (
    "song", "group", "author", "cell", "time_ms",
    "pre_activity", "post_activity", "start_score", "end_score",
    "activity_sum", "ctrl_flux_sum", "ctrl_rms",
    "arms_ok", "zero_denom", "shift4_ok", "shift35_ok",
    "span_ok", "pcm_complete", "main_layer_ok",
)
SCORE123_FIELDS = [
    "song", "group", "author", "cell", "time_ms",
    "guitar_flux_sum", "backing_flux_sum", "mix_flux_sum",
    "guitar_rms", "backing_rms", "mix_rms",
    "arms_ok", "zero_denom", "shift4_ok", "shift35_ok",
    "span_ok", "pcm_complete", "main_layer_ok",
]
TIER_MAP_FIELDS = [
    "song", "group", "author", "tier", "tier_base", "series_id",
    "is_duplicate", "duplicate_of_tier", "series_hash", "n_events",
    "counted_events", "tail_ignored",
]
SCOPES = ("Sectoid", "Muldjord", "FoF")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path: Path, obj) -> None:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def fmt_num(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    v = float(value)
    if not math.isfinite(v):
        return ""
    if v == 0.0:
        v = 0.0
    return repr(v)


def fmt_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return fmt_num(value)
    return str(value)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    import csv

    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fieldnames)
        for r in rows:
            w.writerow([fmt_cell(r.get(name)) for name in fieldnames])


def score_filename(song: str) -> str:
    safe = song.replace(":", "__").replace(" ", "_").replace("/", "_")
    return f"scores/{safe}.csv"


def safe_rel(rel: str, exc_cls=ValueError) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise exc_cls(f"Unsafe relative path: {rel!r}")
    return p


def load_plan_seal(root: Path) -> dict:
    root = Path(root).resolve()
    plan_path = root / PLAN_REL
    seal_path = root / PLAN_SEAL_REL
    if not plan_path.is_file() or not seal_path.is_file():
        raise RuntimeError("Plan or seal missing")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    actual = sha256_file(plan_path)
    if seal.get("schema") != SCHEMA_PLAN_SEAL:
        raise RuntimeError("Bad plan seal schema")
    if seal.get("sha256") != actual or int(seal.get("bytes", -1)) != plan_path.stat().st_size:
        raise RuntimeError("Plan seal mismatch")
    return {"sha256": actual, "bytes": plan_path.stat().st_size, "seal": seal}
