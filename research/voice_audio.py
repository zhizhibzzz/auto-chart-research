"""Audio-only inference. The model is trained separately by voice_study.py."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly

NAMES = ('bass', 'piano', 'lead', 'kick', 'snare', 'oh', 'ch')


def features(pcm, rate):
    if pcm.ndim != 2 or pcm.shape[1] not in (1, 2) or not len(pcm) or rate <= 0:
        raise ValueError('Expected nonempty mono or stereo audio')
    audio = resample_poly(pcm, 16000, int(rate), axis=0)
    level = np.sqrt(np.mean(audio**2))
    if not np.isfinite(level):
        raise ValueError('Non-finite audio')
    audio /= max(level, 1e-7)
    mid = audio.mean(axis=1)
    side = (audio[:, 0]-audio[:, -1])/2
    # Evaluate a centered 40 ms Hann window every 10 ms, in bounded FFT batches.
    edges = np.unique(np.rint(np.geomspace(1, 321, 81)).astype(int))[:-1]
    window = np.hanning(640)
    result = []
    for signal in (mid, side):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, (320,319)), 640)[::160]
        bands = []
        for start in range(0, len(frames), 1024):
            spec = np.abs(np.fft.rfft(frames[start:start+1024]*window))
            bands.append(np.log1p(np.add.reduceat(spec, edges, axis=1)))
        result.append(np.vstack(bands))
    bands = np.hstack(result)
    pad = np.pad(bands, ((5, 8), (0, 0)))
    return np.hstack([pad[5+d:5+d+len(bands)] for d in (-5, -2, 0, 2, 5, 8)])


def peaks(scores, threshold):
    return find_peaks(np.r_[-np.inf, scores, -np.inf], height=threshold, distance=5)[0]-1


def hat_patch(x, at):
    """Describe relative high-band attack and decay in the mid and side channels."""
    frames = x.reshape(len(x), 6, 2, -1)[:, 2, :, -20:]
    sample = frames[np.clip(np.asarray(at)[:, None]+np.arange(-4, 13), 0, len(x)-1)]
    profile = np.stack([sample[:, a:b].mean(axis=1) for a, b in
                        ((0, 3), (3, 6), (6, 9), (9, 13), (13, 17))], axis=1)
    relative = profile-profile[:, :1]
    return np.concatenate((relative[:, 1:].reshape(len(sample), 160),
                           profile.mean(axis=3).reshape(len(sample), 10)), axis=1)


def hat_vote(x, at, model):
    """Fraction of open examples among the 11 nearest training patches."""
    bank = model['hat_bank']
    norms = (bank*bank).sum(axis=1)
    votes = []
    for start in range(0, len(at), 128):
        batch = hat_patch(x, at[start:start+128])
        distances = norms - 2*(batch @ bank.T)
        neighbors = np.argpartition(distances, 10, axis=1)[:, :11]
        votes.extend(model['hat_labels'][neighbors].mean(axis=1))
    return np.asarray(votes)


def predict(pcm, rate, model):
    x = features(pcm, rate)
    scores = (x-model['center']) @ model['weights'] + model['bias']
    rows = []
    for i, name in enumerate(NAMES):
        indices = peaks(scores[:, i], model['thresholds'][i])
        if name == 'oh' and 'hat_bank' in model:
            indices = indices[hat_vote(x, indices, model) >= model['hat_min']]
        for t in indices:
            if np.any(x[t]):
                rows.append((int(t)*10, name, round(float(scores[t, i]), 6)))
    return sorted(rows)


def infer(path, model_path, output):
    pcm, rate = sf.read(path, always_2d=True)
    with np.load(model_path, allow_pickle=False) as model:
        if tuple(model['names']) != NAMES:
            raise ValueError('Unexpected model classes')
        rows = predict(pcm, rate, model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('time_ms', 'family', 'score'))
        writer.writerows(rows)
    print(len(rows), 'detections')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('audio', type=Path)
    cli.add_argument('model', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    infer(args.audio, args.model, args.output)
