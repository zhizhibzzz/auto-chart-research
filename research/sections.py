"""Controlled listening stimuli for two First Time 7K ANOTHER questions."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from listening import BAR, RATE, load_archive, render


def bass_trials(chart, sounds, mix):
    piano = [e for e in chart if e[1].startswith("b_piano_")]
    times = {t for t, _, _ in piano}
    bass = [(t, f, p) for t, f, p in chart if p and f.startswith("b_bass_")]
    if len(bass) != 43 or any(t not in times for t, _, _ in bass):
        raise ValueError("Unexpected playable bass overlap")
    piano_mix = render(piano, sounds, len(mix))
    clips, trials = {}, []
    for bar in (34, 36, 38, 40):
        lo, hi = bar * BAR, (bar+1) * BAR
        targets = [(t-lo, f, p) for t, f, p in bass if lo <= t < hi]
        if len(targets) != 6:
            raise ValueError(bar)
        solo = render(targets, sounds, BAR)
        for condition in ("with", "without"):
            key = f"{bar}-{condition}"
            ref = mix[lo:hi].copy()
            if condition == "without":
                ref -= piano_mix[lo:hi]
            clips[key+"a"] = ref
            clips[key+"b"] = ref - solo
            clips[key+"s"] = solo
            trials.append(dict(bar=bar, key=key, piano=condition, count=len(targets)))
    return clips, trials


def stimuli(archive, out, bass=False):
    charts, sounds = load_archive(archive)
    chart = charts["7KA"]
    mix = render(chart, sounds, 57 * BAR)
    clips = {}
    trials = []
    for bar in (() if bass else (25, 26, 33, 34)):
        lo, hi = bar * BAR, (bar+1) * BAR
        part = [(t-lo, f, p) for t, f, p in chart if lo <= t < hi
                and f.startswith("b_piano_") and len(Path(f).stem.split("_")[-1]) == 1]
        if not part:
            raise ValueError(bar)
        duration = BAR + RATE // 2
        full = mix[lo:lo+duration]
        solo = render(part, sounds, duration)
        other = full - solo
        np.testing.assert_allclose(other + solo, full, atol=1e-12)
        clips[f"{bar}a"] = full
        clips[f"{bar}b"] = other
        clips[f"{bar}s"] = solo
        trials.append(dict(bar=bar, count=len(part)))
    # Preserve the preceding two measures, then vary only which notes are marked.
    start = 47 * BAR
    clips["tail"] = mix[start:]
    common = [(t-start)/RATE for t, _, p in chart if t >= start and p]
    lead = [(t-start)/RATE for t, f, p in chart if t >= 49*BAR and 'b_lead_' in f and not p]
    if len(lead) != 96 or sum(t >= 2*BAR/RATE for t in common) != 2:
        raise ValueError("Unexpected ending")
    if bass:
        clips, trials = bass_trials(chart, sounds, mix)
    gain = .93 / max(np.max(np.abs(x)) for x in clips.values())
    out.mkdir(exist_ok=True, parents=True)
    for key, x in clips.items():
        sf.write(out / (key + ".wav"), x * gain, RATE, subtype="PCM_16")
    data = dict(bass=bass, trials=trials, sparse=common, dense=sorted(common+lead), change=2*BAR/RATE)
    template = Path(__file__).with_name("sections.html").read_text(encoding="utf-8-sig")
    (out / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(data)), encoding="utf8")
    print(trials, "tail", len(common), len(common+lead), "gain", gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bass", action="store_true")
    args = parser.parse_args()
    stimuli(args.archive, args.output, args.bass)
