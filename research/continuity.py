"""Grouped holdout for single-choice sample ranking with known playable times."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from reproduce import read_corpus, read_csv, write_csv


def examples(events):
    labels = defaultdict(set)
    for m, i, length, f, p in events:
        labels[m + Fraction(i, length), f].add(p)
    times, files = defaultdict(dict), defaultdict(list)
    for (t, f), states in sorted(labels.items()):
        if len(states) == 1:
            times[t][f] = next(iter(states))
            files[f].append(t)
    sequence = [t for t in times if any(times[t].values())]
    played = set(sequence)
    rate = len(played) / len(times)
    counts = {f: sum(t in played for t in ts) for f, ts in files.items()}
    for j, t in enumerate(sequence):
        options = times[t]
        if len(options) < 2 or sum(options.values()) != 1:
            continue
        neighbors = [sequence[k] for k in (j-1, j+1) if 0 <= k < len(sequence)]
        x = []
        for f in options:
            n = len(files[f])-1
            prior = (counts[f]-1+4*rate)/(n+4)
            nearby = [u for u in files[f] if u != t and abs(u-t) <= 2]
            local = (sum(u in played for u in nearby)+2*prior)/(len(nearby)+2)
            repeated = [u for u in neighbors if f in times[u]]
            x.append([prior, local, np.log1p(n), np.log1p(len(nearby)),
                      len(repeated), sum(len(times[u]) == 1 for u in repeated),
                      sum(abs(u-t) <= Fraction(1, 8) for u in repeated)])
        yield np.array(x), np.array(list(options.values()), dtype=float)


def groups(rows):
    # Merge packages transitively when a normalized title crosses package boundaries.
    ids = {r['pack']: r['pack'] for r in rows}
    titles = {}
    for r in rows:
        title = ' '.join(r['title'].casefold().split())
        if title:
            a = ids[r['pack']]
            b = ids[titles.setdefault(title, r['pack'])]
            if a != b:
                ids = {k: min(a, b) if v in (a, b) else v for k, v in ids.items()}
    return ids


def credit(scores, y):
    winners = scores >= scores.max()-1e-12
    return y[winners].mean()


def evaluate(root):
    rows = [r for r in read_csv('objeCraft.csv') if r['status'] == 'include']
    group = groups(rows)
    charts = {(c['pack'], c['chart_file']): c for c in read_corpus(root)}
    stats = defaultdict(lambda: np.zeros((7, 8)))
    trials = {}
    for r in rows:
        key = r['pack'], r['chart']
        trials[key] = list(examples(charts[key]['ev']))
        if len(trials[key]) != int(r['trials']):
            raise ValueError(key)
        for x, y in trials[key]:
            z = x - x.mean(axis=0)
            stats[group[key[0]]] += z.T @ np.column_stack((z, y-y.mean())) / len(y)
    total = sum(stats.values())
    output = []
    for r in rows:
        key = r['pack'], r['chart']
        holdout = group[key[0]]
        train = total - stats[holdout]
        models = [np.linalg.solve(train[:p, :p]+np.eye(p), train[:p, -1]) for p in (4, 7)]
        scores = np.zeros(3)
        for x, y in trials[key]:
            scores += [credit(x[:, 1], y)] + [credit(x[:, :len(w)] @ w, y) for w in models]
        if abs(scores[0]-float(r['local'])) > 1e-6:
            raise ValueError(('baseline mismatch', key, scores[0], r['local']))
        output.append(dict(pack=key[0], chart=key[1], player=r['player'], holdout=holdout,
                           trials=len(trials[key]), local=round(scores[0], 9),
                           base=round(scores[1], 9), continuity=round(scores[2], 9)))
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    write_csv(args.output, evaluate(args.root))
