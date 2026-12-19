"""First Time E2. Detection sees PCM only. All timing units in scoring are seconds."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, resample_poly

from listening import BAR, RATE, load_archive, render
from reproduce import write_csv


def matches(pred, ref, tol):
    """Earliest feasible pair preserves maximum cardinality for ordered intervals."""
    pred, ref = sorted(pred), sorted(ref)
    i = j = count = 0
    while i < len(pred) and j < len(ref):
        delta = pred[i] - ref[j]
        if abs(delta) <= tol:
            count += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return count


def detect(pcm):
    mono = resample_poly(pcm.mean(axis=1), 160, 441)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, (1056, 256)), 512)[::80]
    windowed = frames * np.hanning(512)
    energy = np.linalg.norm(windowed, axis=1)
    spectrum = np.abs(np.fft.rfft(windowed))
    flux = np.maximum(0, np.diff(spectrum, axis=0, prepend=0)).sum(axis=1)
    rise = np.maximum(0, np.diff(energy, prepend=0))
    # Estimate a repeating interval from audio alone, searching 300 to 800 ms.
    centered = flux - flux.mean()
    lag = max(range(60, 161), key=lambda d: np.sum(centered[d:] * centered[:-d]))
    support = np.zeros_like(flux)
    for d in (lag, 2 * lag):
        support[d:] += flux[:-d]
        support[:-d] += flux[d:]
    for name, curve, score in [('energy', rise, rise), ('flux', flux, flux),
                               ('rhythm', flux, flux + support / 4)]:
        peaks = find_peaks(curve, height=curve.max()*0.001, distance=10)[0]
        peaks = peaks[(peaks >= 7) & (peaks < 10 + len(mono) / 80)]
        order = peaks[np.argsort(-score[peaks], kind='stable')]
        yield name, (order - 10) * 0.005, lag * 5 if name == 'rhythm' else ''


def evaluate(path):
    charts, sounds = load_archive(path)
    groups = {}
    for key, chart in charts.items():
        groups.setdefault(tuple((t, f) for t, f, _ in chart), []).append(key)
    rows = []
    for signature, keys in groups.items():
        pcm = render(charts[keys[0]], sounds, 57 * BAR)[BAR:]
        budget = int(len(pcm) / RATE * 3)
        for method, peaks, lag in detect(pcm):
            top = peaks[:budget]
            for key in keys:
                ref = {(t-BAR)/RATE for t, _, p in charts[key] if p}
                for ms in (25, 50):
                    tol = ms / 1000 + 1e-10
                    hits = matches(top, ref, tol)
                    rows.append(dict(chart=key, method=method, tolerance_ms=ms,
                                     lag_ms=lag, reference=len(ref), peaks=len(peaks),
                                     selected=len(top), hits=hits,
                                     all_recall=round(matches(peaks, ref, tol)/len(ref), 5),
                                     precision=round(hits/len(top), 5),
                                     recall=round(hits/len(ref), 5),
                                     f1=round(2*hits/(len(top)+len(ref)), 5)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_csv(args.output, evaluate(args.archive))

