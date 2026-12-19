"""Link same-family detections into activity runs. Retain isolated events."""
import argparse
import csv

from pathlib import Path


def runs(events, gap=500):
    if gap <= 0:
        raise ValueError('Expected positive gap in ms')
    active = {}
    segments = []
    for t, family, score in sorted(events):
        if family not in active or t-active[family][-1][0] > gap:
            active[family] = []
            segments.append(active[family])
        active[family].append((t, family, score))
    return segments


def annotate(events, gap=500):
    result = []
    for index, segment in enumerate(runs(events, gap), 1):
        for j, (t, name, score) in enumerate(segment):
            result.append(dict(time_ms=t, family=name, score=score, run_id=index,
                               position=j+1, length=len(segment), start_ms=segment[0][0],
                               last_onset_ms=segment[-1][0]))
    return sorted(result, key=lambda r: (r['time_ms'], r['family']))


def link_quality(predicted, reference, gap=500, tolerance=25):
    """Credit links only if both ends map to consecutive reference events."""
    predicted, reference = sorted(predicted), sorted(reference)
    aligned = {}
    j = 0
    for i, t in enumerate(predicted):
        while j < len(reference) and reference[j] < t-tolerance:
            j += 1
        if j < len(reference) and reference[j] <= t+tolerance:
            aligned[i] = j
            j += 1

    def edges(times):
        return {i for i in range(1, len(times)) if times[i]-times[i-1] <= gap}
    pred, ref = edges(predicted), edges(reference)
    hits = sum(aligned.get(i) in ref and aligned.get(i-1) == aligned[i]-1 for i in pred)
    return len(ref), len(pred), hits


def evaluate(root, archive, model_path):
    import numpy as np
    from groove_data import verify
    from groove_eval import recording
    from voice_audio import NAMES, predict
    from voice_study import family
    from listening import load_archive, BAR, RATE, render
    with np.load(model_path, allow_pickle=False) as source:
        model = dict(source)
    if tuple(model['names']) != NAMES:
        raise ValueError('Model mismatch')
    charts, sounds = load_archive(archive)
    chart = charts['7KA']
    truth = {name: sorted({(t-BAR)*1000/RATE for t, f, _ in chart if family(f) == name})
             for name in NAMES}
    def inputs():
        yield 'FirstTime7KA', render(chart, sounds, 57*BAR)[BAR:], RATE, truth
        for row in verify(root, extra=True):
            if row['split'] == 'test':
                yield row['id'], *recording(root, row)
    out = []
    for track, pcm, rate, labels in inputs():
        events = predict(pcm, rate, model)
        for name in NAMES:
            times = [t for t, f, _ in events if f == name]
            for gap in (250, 500, 1000):
                n, p, h = link_quality(times, labels.get(name, []), gap)
                out.append(dict(track=track, family=name, gap_ms=gap, reference=n,
                                predicted=p, hits=h, f1=round(2*h/(n+p), 6) if n+p else ''))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest='command', required=True)
    segments = commands.add_parser('link')
    segments.add_argument('events', type=Path)
    segments.add_argument('output', type=Path)
    segments.add_argument('--gap', type=int, default=500)
    study = commands.add_parser('evaluate')
    for key in ('root', 'archive', 'model', 'output'):
        study.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.command == 'link':
        with args.events.open(encoding='utf-8-sig') as f:
            rows = annotate([(int(r['time_ms']), r['family'], float(r['score']))
                             for r in csv.DictReader(f)], args.gap)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames='time_ms family score run_id position length start_ms last_onset_ms'.split())
            writer.writeheader()
            writer.writerows(rows)
    else:
        from reproduce import write_csv
        write_csv(args.output, evaluate(args.root, args.archive, args.model))

