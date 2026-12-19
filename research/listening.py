"""Build a local listening study from the pinned DJ AE archive."""
import argparse
import base64
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from reproduce import ARCHIVE_SHA256, parse, read_csv

RATE = 44100
BAR = 75600  # 4 beats at 140 BPM
PRE = 2 * RATE
POST = RATE


def events(z, variant, keys=7):
    raw = z.read(f"first_time/_first_time_{keys}k_{variant}.bms")
    chart = parse(raw)
    if chart["flags"]:
        raise ValueError(chart["flags"])
    return sorted((round((m + Fraction(i, n)) * BAR), f, p)
                  for m, i, n, f, p in chart["ev"])


def render(events, sounds, end):
    mix = np.zeros((end, 2), dtype=np.float64)
    for t, name, _ in events:
        if t >= end:
            break
        wave = sounds[name][:end-t]
        mix[t:t+len(wave)] += wave
    return mix


def load_archive(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected archive version")
    with ZipFile(path) as z:
        charts = {f"{k}K{v.upper()}": events(z, v, k)
                  for k in (5, 7, 14) for v in "nha"}
        sounds = {}
        for n in z.namelist():
            if not n.lower().endswith(".ogg"):
                continue
            data, rate = sf.read(io.BytesIO(z.read(n)))
            if rate != RATE or data.shape[1:] != (2,):
                raise ValueError(n)
            sounds[Path(n).stem.lower() + ".wav"] = data
    return charts, sounds


def build(path):
    charts, sounds = load_archive(path)
    normal, hyper = charts["7KN"], charts["7KH"]
    rows = [r for r in read_csv("first_time_swaps.csv") if r["keys"] == "7"]
    centers = [round((int(r["measure"]) + Fraction(r["measure_fraction"])) * BAR)
               for r in rows]
    if len(set(centers)) != 6 or len(rows) != 6:
        raise ValueError("Expected six distinct trials")
    end = max(centers) + POST
    mix = render(normal, sounds, end)
    if not np.array_equal(mix, render(hyper, sounds, end)):
        raise ValueError("Mix differs between charts")
    clips, trials = {}, []
    for t, row in zip(centers, rows):
        for chart, field in [(normal, "normal_samples"), (hyper, "hyper_samples")]:
            if [f for at, f, p in chart if at == t and p] != [row[field]]:
                raise ValueError(row)
        names = [f for at, f, _ in normal if at == t]
        key = str(t)
        clips[key] = mix[t-PRE:t+POST]
        for name in names:
            clips[name] = sounds[name]
        trials.append(dict(row, mix=key, names=names))
    gain = 0.93 / max(np.abs(x).max() for x in clips.values())
    encoded = {}
    for key, wave in clips.items():
        buf = io.BytesIO()
        sf.write(buf, wave * gain, RATE, format="WAV", subtype="PCM_16")
        encoded[key] = base64.b64encode(buf.getvalue()).decode()
    print("Equal N/H mix through frame", end-1, "gain", gain)
    print("Distinct PCM excerpts:", len({encoded[t["mix"]] for t in trials}))
    return dict(clips=encoded, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = build(args.archive)
    template = Path(__file__).with_name("listening.html").read_text(encoding="utf8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("/*DATA*/null", json.dumps(data)), encoding="utf8")

