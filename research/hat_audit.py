"""Count open-hat predictions near known closed hats in tracks with zero open labels."""
import argparse
from pathlib import Path

import numpy as np

from groove_data import verify
from groove_eval import recording
from reproduce import write_csv
from voice_audio import predict


def audit(root, model_path):
    rows = []
    with np.load(model_path, allow_pickle=False) as z:
        model = dict(z)
    for row in verify(root):
        if row['split'] != 'test':
            continue
        pcm, rate, ref = recording(root, row)
        if ref['oh']:
            continue
        times = [t for t, name, _ in predict(pcm, rate, model) if name == 'oh']
        close = sum(any(abs(t-u) <= 25 for u in ref['ch']) for t in times)
        rows.append(dict(track=row['id'], predictions=len(times), near_closed=close,
                         other=len(times)-close, closed_reference=len(ref['ch'])))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('root', 'model', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    write_csv(args.output, audit(args.root, args.model))
