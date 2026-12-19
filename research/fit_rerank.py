"""Fit the existing anonymous sample-choice ranker on all included objeCraft charts."""
import argparse
import json
from pathlib import Path

import numpy as np

from continuity import examples
from reproduce import read_corpus, read_csv


def fit(root):
    charts = {(c['pack'],c['chart_file']): c for c in read_corpus(root)}
    stats = np.zeros((7,8))
    count = 0
    for row in read_csv('objeCraft.csv'):
        if row['status'] != 'include':
            continue
        chart = charts[row['pack'],row['chart']]
        trials = 0
        for x,y in examples(chart['ev']):
            z = x-x.mean(axis=0)
            stats += z.T @ np.column_stack((z,y-y.mean())) / len(y)
            trials += 1
        if trials != int(row['trials']):
            raise ValueError(row['chart'])
        count += trials
    if count != 16786:
        raise ValueError(count)
    return dict(version=1,trials=count,weights=np.linalg.solve(stats[:,:7]+np.eye(7),stats[:,-1]).tolist())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    model = fit(args.root)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(model,indent=2)+'\n',encoding='utf8')
    print(model)
