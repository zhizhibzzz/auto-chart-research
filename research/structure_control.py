"""Known edit boundaries, returning material and a same-loop negative control."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from groove_data import verify
from reproduce import write_csv
from structure import sections


def fragments(root, offset=1):
    clips = {}
    for r in verify(root,True):
        if r['split']!='test':
            continue
        pcm,rate = sf.read(root/r['audio_filename'],always_2d=True)
        x = resample_poly(pcm,16000,rate,axis=0)[offset*16000:(offset+8)*16000]
        if len(x)!=8*16000:
            raise ValueError(r['id'])
        if x.shape[1]==1:
            x=np.repeat(x,2,axis=1)
        x /= np.sqrt(np.mean(x*x))
        fade=np.linspace(0,1,320)[:,None]
        x[:320]*=fade
        x[-320:]*=fade[::-1]
        clips[r['id']] = x
    return clips


def evaluate(root,method='texture',offset=1):
    clips=fragments(root,offset)
    out=[]
    for a,b in list(permutations(clips,2))+[(k,k) for k in clips]:
        if a!=b and a.split('/')[0]==b.split('/')[0]:
            continue
        parts=sections(np.concatenate([clips[a],clips[b],clips[a]]),16000,method)
        cuts=[r['start_ms'] for r in parts[1:]]
        reference=[] if a==b else [8000,16000]
        hits=sum(any(abs(t-u)<=500 for u in cuts) for t in reference)
        # Score recurrence only when three segments were correctly isolated.
        valid = hits==2 and len(cuts)==2
        out.append(dict(first=a,middle=b,kind='repeat' if a==b else 'return',
                        reference=len(reference),predicted=len(cuts),hits=hits,
                        clean=int(valid),returns=int(parts[-1]['similar_to_ms']==0) if valid else '',
                        boundaries=' '.join(map(str,cuts))))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--method',choices=('texture','contrast'),default='texture')
    cli.add_argument('--offset',type=int,choices=(1,10),default=1)
    args=cli.parse_args()
    write_csv(args.output,evaluate(args.root,args.method,args.offset))
