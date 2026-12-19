"""Prediction-only path ablation, no case or truth metadata."""
import argparse
import bisect
from functools import lru_cache
from io129 import (HERE, LOCAL, ANCHOR, PATH_HASH, PLAN, LAGS, TIMES, METHODS, CUTS,
                   checked, source, digest, require, records, csv_bytes, encoded, store)

solver = LOCAL / "voice-path-126/path126.py"
scope = {}
exec(compile(checked(solver, PATH_HASH), str(solver), "exec"), scope)
solve = scope["solve_method"]

def stop(times, i, lag):
    return bisect.bisect_right(times, times[i]+lag)

def paths(n, f, times):
    """An end point is solved once per input; no later observations reach that solve."""
    inside = [i for i,t in enumerate(times) if 2100 <= t <= 2500]
    lo, hi = min(inside), max(inside)+1
    @lru_cache(maxsize=None)
    def segment(a,b):
        return solve(n[a:b], f[a:b], "dp_nr")
    result = {"N":n, "full":segment(0,len(n))}
    for key, a,b in (("left",0,hi), ("right",lo,len(n)), ("inside",lo,hi)):
        part = segment(a,b)
        result[key] = tuple(part[i-a] if lo <= i < hi else None for i in range(len(n)))
    for lag in LAGS:
        result[f"L{lag}"] = tuple(segment(0,stop(times,i,lag))[i] for i in range(len(n)))
    segment.cache_clear()
    return result

def build_case(cid, rows):
    times = tuple(int(r["t_ms"]) for r in rows)
    require(times == TIMES and all(int(r["frame_index"])==i+46 for i,r in enumerate(rows)), "grid")
    def track(m):
        return tuple((int(r[m+"_obj1"]), int(r[m+"_obj2"])) for r in rows)
    n, f = track("N"), track("F")
    pred = paths(n,f,times)
    require(pred["full"] == track("dp_nr"), "full != frozen dp_nr")
    for i,t in enumerate(times):
        row = dict(case_id=cid,t_ms=t)
        for lag in LAGS:
            row[f"end_{lag}"] = times[stop(times,i,lag)-1]
        require(n[i][0]!=n[i][1], "duplicate pitch")
        for m in METHODS:
            pair=pred[m][i]
            if pair is None:
                require(m in CUTS and not 2100<=t<=2500, "missing")
                row[m]=""
            else:
                require(pair in (n[i], n[i][::-1]), "pitch drift")
                row[m] = " ".join(map(str,pair))
        yield row

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=__import__("pathlib").Path)
    out=parser.parse_args().out
    require(not out.exists(),"output exists")
    inp=source("predictions.csv")
    groups={}
    for row in records(inp):
        groups.setdefault(row["case_id"],[]).append(row)
    require(len(groups)==360, "case count")
    data=csv_bytes(r for cid, group in groups.items() for r in build_case(cid,group))
    require(source("predictions.csv")==inp, "source changed")
    checked(solver,PATH_HASH)
    meta=encoded(dict(plan=PLAN, anchor128=ANCHOR, solver=PATH_HASH, source=digest(inp),
                      cases=len(groups), rows=sum(map(len,groups.values())),
                      code={k:digest((HERE/k).read_bytes()) for k in ("build129.py","io129.py")},
                      predictions=digest(data)))
    store(out, {"paths.csv":data, "hashes.json":meta})
    print(meta.decode(), "frozen_sha256="+digest(meta))

if __name__=="__main__":
    main()
