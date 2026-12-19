"""Independent of the path solver. Exact, matched time windows only."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path
from collections import defaultdict
from io129 import (ANCHOR, PLAN, PATH_HASH, GLOBAL, METHODS, LAGS, CUTS, TIMES,
                   require, source, checked, records, encoded, digest, csv_bytes, store)

def avg(items):
    items=list(items)
    require(len(items)>0,"empty denominator")
    return sum(items,F(0))/len(items)

def window(j):
    return tuple(t for t in TIMES if divmod(t,250)[0]==j and 120<=t%250<=220)

def parse_paths(data):
    all_cases=defaultdict(dict)
    for r in records(data):
        cid,t=r["case_id"],int(r["t_ms"])
        require(t in TIMES and t not in all_cases[cid], "grid")
        for lag in LAGS:
            require(int(r[f"end_{lag}"])==min(TIMES[-1],t+lag//20*20), "lag")
        preds={}
        for m in METHODS:
            if m in CUTS and not 2100<=t<=2500:
                require(r[m]=="","outside cut")
                continue
            p=tuple(map(int,r[m].split()))
            require(len(p)==2 and p[0]!=p[1], "not a pair")
            preds[m]=p
        require(all(sorted(x)==sorted(preds["N"]) for x in preds.values()), "pitch drift")
        all_cases[cid][t]=preds
    require(all(tuple(rows)==TIMES for rows in all_cases.values()),"missing prediction")
    return dict(all_cases)

def group_cases(data,paths):
    groups=defaultdict(dict)
    seen=set()
    for c in records(data):
        i=c["case_id"]
        require(i not in seen and i in paths,"case id")
        seen.add(i)
        a,b=[list(map(int,c[f"truth_obj{k}_pitches"].split(";"))) for k in (1,2)]
        key=c["base_id"],c["condition"]
        require(c["shape"] not in groups[key],"duplicate shape")
        groups[key][c["shape"]]=(c,paths[i],list(zip(a,b)))
    require(seen==set(paths) and len(groups)==180,"groups")
    return groups

def controls(cond,x,y):
    if cond=="blind":
        require(x[0]["pcm_sha256"]==y[0]["pcm_sha256"] and x[1]==y[1],"blind mismatch")
    if cond=="bridge":
        require(x[0]["probe_sha256"]==y[0]["probe_sha256"],"probe hash")
        for t in TIMES:
            if 2100<=t<=2500:
                for m in ("N","inside"):
                    require(x[1][t][m]==y[1][t][m],"inside mismatch")

def stats(xs,ys,ref):
    require(len(xs)==len(ys)==len(ref)>0,"unmatched")
    pairs=[a and b for a,b in zip(xs,ys)]
    return dict(frames=len(xs), hits=sum(pairs), P=avg(pairs), crossing=avg(xs),
                returning=avg(ys), D=avg(xs+ys),
                gain=avg(a and not b for a,b in zip(pairs,ref)),
                loss=avg(b and not a for a,b in zip(pairs,ref)))

def panel(key, shapes):
    base,cond=key
    x,y=shapes["crossing"],shapes["return"]
    controls(cond,x,y)
    common=dict(base=base,condition=cond,center=x[0]["center"],motive=x[0]["motive"],
                swap=x[0]["timbre_swap"],seed=x[0]["phase_seed"])
    for j in range(7,13):
        require(x[2][j]==y[2][j][::-1] and x[2][j]!=y[2][j],"truth shape")
        ts=window(j)
        def hits(z,m):
            return [z[1][t][m]==z[2][j] for t in ts]
        ref=[a and b for a,b in zip(hits(x,"full"),hits(y,"full"))]
        for m in METHODS if j in (8,9) else GLOBAL:
            xs,ys=hits(x,m),hits(y,m)
            s=stats(xs,ys,ref)
            s["U"]=avg(sorted(z[1][t][m])==sorted(z[2][j]) for z in (x,y) for t in ts)
            if cond=="blind" or (cond=="bridge" and m=="inside"):
                require(s["P"]==0 and s["D"]<=F(1,2),"negative control")
            yield dict(**common,j=j,method=m,**s)

def summarize(rows):
    fields=("P","D","U","crossing","returning","gain","loss")
    return {k:avg(r[k] for r in rows) for k in fields}

def outcome(a,b):
    return dict(all_pass=int(all(x["hits"]==x["frames"] for x in (a,b))),
                none_pass=int(a["hits"]+b["hits"]==0),
                both_majority=int(all(2*x["hits"]>x["frames"] for x in (a,b))))

def verdict(p0,pfull,pa,pb,shape0,shapen,rec_drop,clear_drop,controls_ok):
    return dict(retention=pfull>0 and p0>=F(4,5)*pfull,
        motives=pa>0 and pb>0, crossing=shape0[0]>=shapen[0], returning=shape0[1]>=shapen[1],
        recovery=rec_drop<=F(1,50), clear=clear_drop<=F(1,50), controls=controls_ok)

def score(groups):
    notes=[r for k,v in groups.items() for r in panel(k,v)]
    pairs=defaultdict(list)
    bands=defaultdict(list)
    for r in notes:
        if r["j"] in (8,9):
            pairs[r["condition"],r["method"],r["base"]].append(r)
        if r["method"] in GLOBAL:
            for name,usable in (("main",True),("recovery",r["j"]>=10)):
                if usable:
                    bands[r["condition"],r["method"],name].append(r)
    bygroup=[]
    for (cond,m,g),ab in pairs.items():
        a,b=ab
        require((a["j"],b["j"])==(8,9),"missing note")
        bygroup.append(dict(condition=cond,method=m,base=g,center=a["center"],motive=a["motive"],
                       hits=a["hits"]+b["hits"],frames=a["frames"]+b["frames"],
                       **outcome(a,b),**summarize(ab)))
    aggregates=defaultdict(list)
    for r in bygroup:
        for axis in ("all","center","motive"):
            aggregates[r["condition"],r["method"],axis,r.get(axis,"all")].append(r)
    table={}
    for k,items in aggregates.items():
        c,m,axis,val=k
        counts={fld:sum(r[fld] for r in items) for fld in ("all_pass","none_pass","both_majority","hits","frames")}
        counts["partial"]=len(items)-counts["all_pass"]-counts["none_pass"]
        table[k]=dict(condition=c,method=m,axis=axis,value=val,n=len(items),**counts,**summarize(items))
    overall={m:table["bridge",m,"all","all"] for m in METHODS}
    for m,x in overall.items():
        require(x["P"]-overall["full"]["P"]==x["gain"]-x["loss"],"gain loss")
    def band(c,m,k):
        return avg(r["D"] for r in bands[c,m,k])
    def shape(m):
        return tuple(overall[m][key] for key in ("crossing","returning"))
    full,left,right,inside=[overall[m]["P"] for m in ("full","left","right","inside")]
    require(full==F(89,360) and overall["N"]["P"]==0, "128 reference mismatch")
    require(len(groups)==180 and all(table[c,"full","all","all"]["n"]==60 for c in ("clear","blind","bridge")), "coverage")
    checks=verdict(overall["L0"]["P"],full,table["bridge","L0","motive","a"]["P"],
                  table["bridge","L0","motive","b"]["P"],shape("L0"),shape("N"),
                  band("bridge","N","recovery")-band("bridge","L0","recovery"),
                  band("clear","N","main")-band("clear","L0","main"),
                  all(table["blind",m,"all","all"]["P"]==0 and table["blind",m,"all","all"]["D"]<=F(1,2)
                      for m in METHODS) and inside==0)
    effect=dict(full_minus_left=full-left,full_minus_right=full-right,left_minus_inside=left-inside,
                right_minus_inside=right-inside,interaction=full-left-right+inside)
    summary=dict(supported=all(checks.values()),checks=checks,contrasts=effect,
                 probe={m:x["P"] for m,x in overall.items()},grid={j:list(window(j)) for j in range(7,13)})
    return {"summary.json":encoded(summary),"probe.csv":csv_bytes(table.values()),
        "groups.csv":csv_bytes(bygroup),"group_notes.csv":csv_bytes(notes),
        "by_note.csv":csv_bytes(dict(condition=c,method=m,j=j,**summarize(
            [r for r in notes if (r["condition"],r["method"],r["j"])==(c,m,j)]))
            for c,m,j in sorted(set((r["condition"],r["method"],r["j"]) for r in notes))),
        "segments.csv":csv_bytes(dict(condition=c,method=m,segment=k,**summarize(v))
                   for (c,m,k),v in bands.items())}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("frozen",type=Path)
    parser.add_argument("anchor")
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    require(not a.out.exists(),"exists")
    meta=json.loads(checked(a.frozen/"hashes.json",a.anchor))
    require((meta["plan"],meta["anchor128"],meta["solver"])==(PLAN,ANCHOR,PATH_HASH),"source locks")
    data=checked(a.frozen/"paths.csv",meta["predictions"])
    truth=source("cases.csv")
    outputs=score(group_cases(truth,parse_paths(data)))
    checked(a.frozen/"hashes.json",a.anchor)
    checked(a.frozen/"paths.csv",meta["predictions"])
    require(source("cases.csv")==truth,"truth changed")
    outputs["closure.json"]=encoded(dict(anchor=a.anchor,truth=digest(truth),
        evaluator=digest(Path(__file__).read_bytes()),files={k:digest(v) for k,v in outputs.items()}))
    store(a.out,outputs)
    print(outputs["summary.json"].decode())

if __name__=="__main__":
    main()
