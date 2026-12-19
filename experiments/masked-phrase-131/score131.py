"""Score the frozen grids against chart labels, without supplying labels to feature extraction."""
import argparse, tarfile, sys
from collections import defaultdict
from fractions import Fraction as F
from build131 import HERE,PLAN,ANCHOR,verify,sha,read,check,write,np,io,csv,json,Path

ROOT=HERE.parent.parent
OLD=HERE.parent/'stem-retention-123/recompute/run1'
HASHES={'tier_map.csv':'c4c3f84e5901e1fcaefc790e4ffd9da540a8b4f777010ef8331fbd042c0f9aaf',
        'strata.csv':'caafbe49311c1ac1052e1eff7bf6766ef9f1d5c06b321e0783fbd896a22c2de8'}
LIBS={'research/sectoid.py':'52ae19446a334c5b083a9b1e0a884a5accd9f7ec3ab09651e9ef0745bb658dbc',
      'experiments/group-start-118/evaluation_rules.py':'4cc07b4d1540b7076b7d2bdb3ea947ae38694f8e1e9e36ee2f03241520cb72d5'}
ARCH={'sectoid':(1,'9022f68edeab22a602cb22de02bd1fba0cacdff940ea7a9977f32a1a7e5e43c7'),
      'muldjord':(2,'321c0f674d8d0d17981416eb46e030ef82b9420ac405febae753e66ed35468c7')}
METHODS=['local','remote','phase','sim','top1']

def mean(v):
    v=list(v)
    return sum(v,F())/len(v)

def wins(v,w):
    a=sum(x>y for x in v for y in w)
    b=sum(x==y for x in v for y in w)
    return a,b,len(v)*len(w)-a-b

def auc(count):
    a,b,c=count
    return F(2*a+b,2*(a+b+c))

def raw_csv(name):
    return list(csv.DictReader(io.StringIO(read(OLD/name,HASHES[name]).decode('utf-8-sig'))))

def libraries():
    for file,h in LIBS.items():
        read(ROOT/file,h)
        sys.path.insert(0,str((ROOT/file).parent))
    import sectoid, evaluation_rules
    for module,name in zip((sectoid,evaluation_rules),LIBS):
        check(Path(module.__file__).resolve()==ROOT/name,'shadowed')
    return sectoid,evaluation_rules

def charts(records):
    for author,(version,h) in ARCH.items():
        path=HERE.parent/(author+'.tar.gz')
        with path.open('rb') as stream:
            import hashlib
            digest=hashlib.sha256()
            for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
            check(digest.hexdigest()==h,'archive')
            stream.seek(0)
            with tarfile.open(fileobj=stream,mode='r:gz') as archive:
                for r in records:
                    s=r['meta']
                    if s['author'].lower()!=author: continue
                    name=f"fretsonfire-songs-{author}-{version}.dfsg/{s['title']}/notes.mid"
                    yield r,archive.extractfile(name).read()

def layer_rows(lock):
    sectoid,er=libraries()
    tiers={(r['song'],int(r['tier_base'])):r for r in raw_csv('tier_map.csv')}
    old={(r['song'],int(r['pair_index']),int(r['block']),int(r['phase_bin'])):r for r in raw_csv('strata.csv')}
    check(len(tiers)==27 and len(old)==1284,'old counts')
    total=0
    for rec,raw in charts(lock['songs']):
        s=rec['meta']
        name=s['song']
        series=[]
        for base,l in sectoid.chart_times(raw,s['duration_ms']).items():
            t=tiers.pop((name,base))
            check(t['series_hash']==er.series_sha(l) and int(t['n_events'])==len(l),'series')
            check(int(t['is_duplicate'])==(l in series),'tier dedup')
            if l not in series: series.append(l)
        total+=len(series)
        buf=read(HERE/'run1/frozen'/rec['file'],rec['sha256'])
        x=np.load(io.BytesIO(buf),allow_pickle=False)
        fields={int(r[0]):list(map(float,r[1:6])) for r in x}
        check(len(fields)==s['main_layer_cells'],'grid length')
        for p,(low,high) in enumerate(zip(series,series[1:])):
            bins=defaultdict(lambda:[[],[]])
            for t,keep in zip(high,er.match_points(high,low)['labels']):
                cell=int(t/5+0.5)
                if cell in fields:
                    b=er.block_index(t)
                    f=er.phase_bin(t,s['pulse_phase_ms'],s['period_ms'])
                    bins[b,f][int(keep)].append(fields[cell])
            for b in range(s['n_blocks_8s']):
                for f in range(3):
                    ref=old.pop((name,p,b,f))
                    neg,pos=bins[b,f]
                    check([len(pos),len(neg)]==[int(ref['n_retained']),int(ref['n_unretained'])],'label closure')
                    row=dict(song=name,pair=p,block=b,phase_bin=f,keep=len(pos),drop=len(neg))
                    for i,m in enumerate(METHODS):
                        count=wins([r[i] for r in pos],[r[i] for r in neg])
                        if m=='local' and pos and neg:
                            check(count==tuple(int(ref['flux_m_'+k]) for k in ('wins','ties','losses')),'local closure')
                        row[m]=auc(count) if pos and neg else ''
                        for k,v in zip('WTL',count): row[m+k]=v
                    yield row
    check(not tiers and not old and total==25,'closure')

def summarize(rows):
    return {k:mean(r[k] for r in rows) for k in METHODS}

def table(rows):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()

def evaluate(lock):
    layers=list(layer_rows(lock))
    ok=[r for r in layers if r['remote']!='']
    pairs=[]
    for name,p in sorted({(r['song'],r['pair']) for r in layers}):
        sub=[r for r in ok if (r['song'],r['pair'])==(name,p)]
        pairs.append(dict(song=name,pair=p,n=len(sub),**(summarize(sub) if sub else dict.fromkeys(METHODS,''))))
    songs=[]
    for rec in lock['songs']:
        name=rec['meta']['song']
        sub=[r for r in pairs if r['song']==name and r['n']]
        songs.append(dict(song=name,n=len(sub),**(summarize(sub) if sub else dict.fromkeys(METHODS,''))))
    valid=[s for s in songs if s['n']]
    counts=[len(pairs),sum(p['n']>0 for p in pairs),len(valid),len(ok),sum(r['keep']*r['drop'] for r in ok)]
    check(counts==[17,16,7,225,11570],'evaluable')
    macro=summarize(valid)
    summary=dict(counts=counts,macro=macro,pooled={m:auc([sum(r[m+k] for r in ok) for k in 'WTL']) for m in METHODS},
        excluding={s['song']:summarize([x for x in valid if x!=s]) for s in valid},
        authors={a:summarize([s for s in valid if s['song'].startswith(a+':')]) for a in ARCH})
    n=sum(r['remote']>r['phase'] for r in valid)
    verdict=dict(above_half=macro['remote']>F(1,2),above_phase=macro['remote']>macro['phase'],
                 above_local=macro['remote']>macro['local'],five_songs=n>=5)
    for a,q in summary['authors'].items():
        verdict[a+'_half']=q['remote']>F(1,2)
        verdict[a+'_phase']=q['remote']>q['phase']
    summary.update(criteria=verdict,songs_above_phase=n,primary_supported=all(verdict.values()))
    print(counts,verdict,n)
    for label,q in [('all',macro),*summary['authors'].items(),('pooled',summary['pooled'])]:
        print(label,{k:round(float(v),6) for k,v in q.items()})
    return {'layers.csv':table(layers),'pairs.csv':table(pairs),'songs.csv':table(songs),
        'failures.csv':table([r for r in ok if r['remote']<=max(F(1,2),r['phase'],r['local'])]),
        'summary.json':json.dumps(summary,indent=2,default=str).encode()}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('anchor')
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    verify()
    lock=json.loads(read(HERE/'run1/frozen/lock.json',args.anchor))
    check(lock['plan']==PLAN and lock['source']==ANCHOR and lock['code']==sha((HERE/'build131.py').read_bytes()),'lock')
    check(not args.out.exists(),'exists')
    result=evaluate(lock)
    args.out.mkdir(exist_ok=False)
    for f,blob in result.items(): write(args.out/f,blob)
