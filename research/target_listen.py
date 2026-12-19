"""Blind clicks and aligned stem checks for the validation song only."""
import argparse
import csv
import secrets
import tarfile
from pathlib import Path
import numpy as np
import soundfile as sf
from sectoid import songs,chart_times
from target_frames import infer,score,normalize


def build(archive,weights,out):
    title,rate,g,b,raw = next(songs(archive,'validation'))
    with np.load(weights,allow_pickle=False) as data:
        models = {k:data[k] for k in ('frame','displaced')}
    mix = (g+b)*.5
    paths,full = infer(mix,rate,models)
    muted = score(normalize(b,np.sqrt(np.mean(mix*mix,dtype=float))),rate,models)
    ref = np.asarray(chart_times(raw,len(mix)*1000/rate)[96])
    out.mkdir(parents=True,exist_ok=False)
    with tarfile.open(archive) as a:
        license_file = f'fretsonfire-songs-sectoid-1.dfsg/{title}/License.txt'
        (out/'License.txt').write_bytes(a.extractfile(license_file).read())
    clips = {'original':mix,'guitar':g*.5,'backing':b*.5}
    clips = {k:x[30*rate:45*rate] for k,x in clips.items()}
    gain = .75/max(1.,*(np.max(np.abs(x)) for x in clips.values()))
    for name,x in clips.items():
        sf.write(out/(name+'.wav'),x*gain,rate,subtype='FLOAT')
    names = ['flux','frame','displaced']
    secrets.SystemRandom().shuffle(names)
    tick = np.arange(round(.025*rate))/rate
    click = .12*np.sin(2*np.pi*1200*tick)*np.exp(-tick*150)
    with (out/'key.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['clip','method','song_ms','clip_ms','nearest_delta_ms','drop_without_guitar'])
        for label,name in zip('ABC',names):
            audio = clips['original']*gain
            for t in paths[name][1]:
                if 30000<=t<45000:
                    i = round((t-30000)*rate/1000)
                    dst = audio[i:i+len(click)]
                    dst += click[:len(dst),None]
                    delta = t-ref[np.argmin(abs(ref-t))]
                    drop = full[name][t//10]-muted[name][t//10] if name in models else ''
                    w.writerow([label,name,t,t-30000,round(delta,3),drop])
            sf.write(out/(label+'.wav'),audio,rate,subtype='FLOAT')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('archive','weights','out'):
        cli.add_argument(name,type=Path)
    build(**vars(cli.parse_args()))
