"""Compare global and windowed selection on identical ranked PCM peaks."""
import argparse

from pathlib import Path

from listening import BAR, RATE, load_archive, render
from onsets import detect, matches
from reproduce import write_csv


def allocate(counts, budget, mode):
    """Highest averages with capacity limits; earlier windows break exact ties."""
    if mode not in ('uniform', 'proportional'):
        raise ValueError(mode)
    weights = counts if mode == 'proportional' else [1] * len(counts)
    used = [0] * len(counts)
    for _ in range(min(budget, sum(counts))):
        i = max((i for i, n in enumerate(counts) if used[i] < n),
                key=lambda i: weights[i] / (used[i] + 1))
        used[i] += 1
    return used


def select(peaks, budget, seconds, mode, width=8):
    if mode == 'global':
        return list(peaks[:budget])
    windows = [[] for _ in range((seconds + width - 1) // width)]
    for t in peaks:
        windows[max(0, int(t // width))].append(t)
    quotas = allocate([len(w) for w in windows], budget, mode)
    return [t for w, q in zip(windows, quotas) for t in w[:q]]


def evaluate(path):
    charts, sounds = load_archive(path)
    cache = {}
    rows = []
    for key, chart in charts.items():
        signature = tuple((t, f) for t, f, _ in chart)
        if signature not in cache:
            pcm = render(chart, sounds, 57 * BAR)[BAR:]
            cache[signature] = next(p for name, p, _ in detect(pcm) if name == 'flux')
        peaks = cache[signature]
        ref = sorted({(t-BAR)/RATE for t, _, p in chart if p})
        for mode in ('global', 'uniform', 'proportional'):
            top = select(peaks, 288, 96, mode)
            if len(set(top)) != 288:
                raise ValueError(key)
            for ms in (25, 50):
                tol = ms/1000 + 1e-10
                hits = matches(top, ref, tol)
                # Include peaks just before the ending in the diagnostic window
                # so early detections can match its first downbeat.
                boundary = 48 * BAR / RATE
                tail = [t for t in top if t >= boundary - tol]
                ending = [t for t in ref if t >= boundary]
                tail_hits = matches(tail, ending, tol)
                rows.append(dict(chart=key, mode=mode, tolerance_ms=ms, selected=len(top),
                                 reference=len(ref), hits=hits, f1=round(2*hits/(len(top)+len(ref)), 5),
                                 tail_selected=len(tail), tail_reference=len(ending),
                                 tail_hits=tail_hits, tail_unmatched=len(tail)-tail_hits))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    write_csv(args.output, evaluate(args.archive))

