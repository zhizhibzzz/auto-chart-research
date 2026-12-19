"""Pinned StepMania 5 song sample. Download only on explicit --fetch."""
import argparse
import hashlib
import re
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

REV = '7cbaff8ce2dcbede32dd3d6f3f2d8fafeafd674e'
BASE = f'https://raw.githubusercontent.com/stepmania/stepmania/{REV}/Songs/StepMania%205/'
SONGS = {
    'under': ("Goin' Under","Goin' Under.ogg","Goin' Under.ssc",
              '9d211f2fee8bc5327119ea9b1b6bb77f88226c5a1317628ad2467734fe4cb483',
              'd29fa1147bb9018b04ab1bfdbb7ef867d70baa2a1f4d748b54af7c00c377dac5'),
    'mecha': ('MechaTribe Assault','Mecha-Tribe Assault.ogg','Mecha-Tribe Assault.ssc',
              '6eb052cf8081ebb01d4b30e8db34e9eeca692635e2c1ed3ba7f7bd131c1b65c3',
              'a594bd13b0728ecb2e9eb8e56ddb0e1744c0d2eef80466a42ea299703615e426'),
    'spring': ('Springtime','Kommisar - Springtime.mp3','Springtime.ssc',
               '97529087ffa2909beac1d78d6756571e85c3c16f468f056760c189793678ea18',
               'df30022b90bd1f70d21ae4aca03e1f1236916a35aebc0f7147d82616022b2882')
}


def files(root,fetch=False):
    for key,(folder,audio,chart,ha,hc) in SONGS.items():
        paths = []
        for name,digest in ((audio,ha),(chart,hc)):
            path = root/(key+Path(name).suffix)
            missing = fetch and not path.exists()
            if missing:
                with urlopen(BASE+quote(folder+'/'+name),timeout=90) as stream:
                    data = stream.read(6000000)
            else:
                data = path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError(f'Unexpected SHA-256 for {path}')
            if missing:
                root.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as f:
                    f.write(data)
            paths.append(path)
        yield key,*paths


def timeline(tags):
    if any(tags.get(k) for k in ('STOPS','DELAYS','WARPS','FAKES')):
        raise ValueError('Unsupported timing segment')
    signatures = tags.get('TIMESIGNATURES','0=4=4')
    if list(map(Fraction,signatures.split('=')))!=[0,4,4]:
        raise ValueError('Expected 4/4')
    bpms = [tuple(map(Fraction,item.split('='))) for item in tags['BPMS'].split(',')]
    if bpms[0][0]!=0 or any(b<=0 for _,b in bpms) or any(
            x[0]>=y[0] for x,y in zip(bpms,bpms[1:])):
        raise ValueError('Expected positive tempos from beat zero')
    start = -1000*Fraction(tags['OFFSET'])
    def ms(beat):
        total = start
        for i,(at,bpm) in enumerate(bpms):
            if beat<=at:
                break
            end = min(beat,bpms[i+1][0]) if i+1<len(bpms) else beat
            total += (end-at)*60000/bpm
        return float(total)
    return ms


def charts(text):
    # Only the dance-single subset present in these three pinned files.
    def tags(block):
        return {k:v.strip() for k,v in re.findall(r'#(\w+):([^;]*);',block)}
    header,*blocks = re.sub(r'//[^\n]*','',text).split('#NOTEDATA:;')
    shared = tags(header)
    for block in blocks:
        local = tags(block)
        if local.get('STEPSTYPE')!='dance-single':
            continue
        ms = timeline({**shared,**local})
        times = []
        for bar,measure in enumerate(local['NOTES'].split(',')):
            rows = measure.split()
            if not rows or any(not re.fullmatch('[01234M]{4}',r) for r in rows):
                raise ValueError('Unsupported dance-single rows')
            for i,row in enumerate(rows):
                if set('124').intersection(row):
                    times.append(ms(4*bar+Fraction(4*i,len(rows))))
        yield local['DIFFICULTY'],local.get('CREDIT',''),times


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    cli.add_argument('--fetch',action='store_true')
    args = cli.parse_args()
    for key,_,path in files(args.root,args.fetch):
        for level,credit,times in charts(path.read_text(encoding='utf-8-sig')):
            print(key,level,len(times),round(times[0],3),round(times[-1],3),credit)
