"""Small reproducible subset of Study 128, using only in-memory synthetic audio."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
for directory in ("pitch-identity-114", "voice-path-126", "context-bridge-128"):
    sys.path.insert(0, str(ROOT / "experiments" / directory))

import synth128
import tracker114
import path126


def infer(pcm, sr):
    """Infer identities before seeing any notes, shape or true timbre."""
    features = tracker114.track(pcm, sr)
    times = features["frame_times_ms"]
    predictions = features["methods"]
    at = [i for i, t in enumerate(times) if t > tracker114.INIT_END_MS]
    paths = path126.solve_methods(
        [predictions["new_cos"][i] for i in at],
        [predictions["fund2_cos"][i] for i in at],
    )
    return {key: dict(zip((times[i] for i in at), path, strict=True))
            for key, path in paths.items()}


def measure(group):
    """Score each probe note equally even when the number of frames differs."""
    frames = {}
    truth = {}
    hashes = {}
    for shape in synth128.SHAPES:
        for condition in synth128.CONDITIONS:
            key = shape, condition
            pcm = synth128.synthesize_spec(dict(group, shape=shape, condition=condition))
            hashes[key] = synth128.array_sha256(pcm)
            frames[key] = infer(pcm, synth128.FS)
        truth[shape] = synth128.truth_trace(group["center"], group["motive"], shape)

    if hashes["crossing", "blind"] != hashes["return", "blind"]:
        raise ValueError("Blind control: the two recordings differ")
    if frames["crossing", "blind"] != frames["return", "blind"]:
        raise ValueError("Blind control: the predictions differ")

    for condition in synth128.CONDITIONS:
        for method in ("N", "dp_all"):
            by_note = []
            for j in synth128.PROBE_NOTES:
                results = []
                times = frames["crossing", condition][method]
                for t in times:
                    if not 120 <= t - j * synth128.NOTE_MS <= 220:
                        continue
                    ordered, unordered = [], []
                    for shape in synth128.SHAPES:
                        ref = tuple(line[j] for line in truth[shape])
                        pred = frames[shape, condition][method][t]
                        ordered.append(pred == ref)
                        unordered.append(sorted(pred) == sorted(ref))
                    results.append((int(all(ordered)), sum(ordered), sum(unordered)))
                if not results:
                    raise ValueError("No inference frames for probe")
                by_note.append(tuple(Fraction(sum(xs), len(results) * scale)
                                     for xs, scale in zip(zip(*results), (1, 2, 2))))
            yield (condition, method), tuple(map(mean, zip(*by_note)))


def run(full=False):
    groups = synth128.base_groups()
    if not full:
        groups = groups[:1]
    totals = defaultdict(list)
    for group in groups:
        for key, row in measure(group):
            totals[key].append(row)
    print(f"{len(groups)} groups, {len(groups) * 6} synthetic cases")
    print("condition method paired ordered unordered")
    for key, rows in totals.items():
        print(*key, *map(mean, zip(*rows)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full", action="store_true", help="run all 60 groups (360 cases)")
    run(cli.parse_args().full)
