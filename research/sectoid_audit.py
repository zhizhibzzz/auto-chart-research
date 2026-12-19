"""Post-hoc timing audit only. Never shift predictions or reference events."""
import argparse
from pathlib import Path
import hashlib
import numpy as np
from sectoid import songs,chart_times
from sectoid_study import peaks,path_for
from pulse import flux
from reproduce import write_csv


def audit(path):
    rows = []
    for role in ('train','validation','test'):
        for title,rate,g,b,raw in songs(path,role):
            duration = len(g)*1000/rate
            charts = chart_times(raw,duration)
            for name,pcm in [('mix',(g+b)*.5),('guitar_only',g),('backing_only',b)]:
                env = flux(pcm,rate)
                idx = peaks(env,duration)
                ts = np.asarray(path_for((idx+1)*5,env[idx],int(len(g)*3/rate)))
                for base,ref in charts.items():
                    r = np.asarray(ref,dtype='<f8')
                    i = np.searchsorted(r,ts)
                    early = ts-r[i.clip(max=len(r)-1)]
                    late = ts-r[(i-1).clip(min=0)]
                    delta = np.where(abs(early)<=abs(late),early,late)
                    rows.append(dict(song=title,split=role,base=base,method=name,
                                     timing_sha256=hashlib.sha256(r.tobytes()).hexdigest(),
                                     reference=len(r),selected=len(ts),
                                     early50=int(((delta>=-50)&(delta< -25)).sum()),
                                     within25=int((abs(delta)<=25).sum()),
                                     late50=int(((delta>25)&(delta<=50)).sum()),
                                     outside=int((abs(delta)>50).sum())))
    return rows


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix.lower()!='.csv':
        cli.error('Use a new CSV path')
    write_csv(args.output,audit(args.archive))
