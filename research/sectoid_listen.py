"""Blind validation clips with a separate local key."""
import argparse
import csv
from pathlib import Path
import secrets
import numpy as np
import soundfile as sf
from sectoid import songs
from sectoid_study import fit,predict


def build(archive,out):
    model = fit(archive)
    _,rate,g,b,_ = next(songs(archive,'validation'))
    mix = (g+b)*.5
    paths = predict(mix,rate,model)
    out.mkdir(parents=True,exist_ok=False)
    source = mix[30*rate:45*rate].copy()
    gain = .75/max(1.,np.abs(source).max())
    sf.write(out/'original.wav',source*gain,rate)
    methods = list(paths)
    secrets.SystemRandom().shuffle(methods)
    tick = np.arange(round(rate*.025))/rate
    click = .12*np.sin(2*np.pi*1200*tick)*np.exp(-tick*150)
    with (out/'key.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['clip','method','song_ms','clip_ms'])
        for name,method in zip('ABC',methods):
            audio = source*gain
            for t in paths[method][1]:
                if 30000<=t<45000:
                    i = round((t-30000)*rate/1000)
                    dst = audio[i:i+len(click)]
                    dst += click[:len(dst),None]
                    w.writerow([name,method,t,t-30000])
            sf.write(out/(name+'.wav'),audio,rate)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive',type=Path)
    cli.add_argument('out',type=Path)
    build(**vars(cli.parse_args()))
