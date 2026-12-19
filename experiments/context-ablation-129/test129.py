import unittest
from fractions import Fraction as F
from pathlib import Path
from build129 import paths, build_case, solve, stop
from evaluate129 import stats, avg, window, verdict, parse_paths, controls, outcome
from io129 import TIMES, checked, csv_bytes

class Checks(unittest.TestCase):
    def setUp(self):
        self.n=tuple((50+i%3,65) if i%5 else (65,50+i%3) for i in range(len(TIMES)))
        self.out=paths(self.n,self.n,TIMES)
    def test_future(self):
        n=self.n[:60]+((40,41),)*(len(TIMES)-60)
        other=paths(n,n,TIMES)
        for lag in [0,100,250,500]:
            k=60-lag//20
            self.assertEqual(self.out[f"L{lag}"][:k],other[f"L{lag}"][:k])
    def test_bounds(self):
        self.assertEqual(TIMES[stop(TIMES,0,250)-1],1260)
        self.assertEqual(stop(TIMES,105,500),len(TIMES))
        self.assertEqual([t for t,x in zip(TIMES,self.out["inside"]) if x],list(range(2100,2501,20)))
        self.assertEqual(window(8),tuple(range(2120,2221,20)))
        self.assertEqual(window(9),tuple(range(2380,2461,20)))
    def test_fixed_pitch(self):
        for v in self.out.values():
            for a,b in zip(v,self.n):
                if a: self.assertEqual(sorted(a),sorted(b))
        self.assertEqual(self.out["L0"][-1], self.out["full"][-1])
    def test_roundtrip(self):
        rr=[]
        for i,t in enumerate(TIMES):
            r=dict(t_ms=t,frame_index=i+46)
            for k,v in (("N",self.n),("F",self.n),("dp_nr",self.out["full"])):
                r[k+"_obj1"],r[k+"_obj2"]=v[i]
            rr.append(r)
        actual=parse_paths(csv_bytes(build_case("case",rr)))["case"]
        for i,t in enumerate(TIMES):
            for m,seq in self.out.items(): self.assertEqual(actual[t].get(m),seq[i])
        rr[10]["t_ms"]+=1
        with self.assertRaises(ValueError): list(build_case("case",rr))
    def test_equal_notes(self):
        a=stats([1]*6,[1]*6,[0]*6)
        b=stats([0]*5,[1]*5,[1]*5)
        self.assertEqual(avg([a["P"],b["P"]]), F(1,2))
        self.assertEqual(a["gain"],1)
        self.assertEqual(b["loss"],1)
        self.assertEqual(outcome(dict(hits=3,frames=6),dict(hits=3,frames=5))["both_majority"],0)
    def test_blind(self):
        x=({"pcm_sha256":"a"},{t:self.out["full"][i] for i,t in enumerate(TIMES)})
        controls("blind",x,x)
        with self.assertRaises(ValueError): controls("blind",x,(x[0],{}))
    def test_boundary(self):
        args=[F(1,5),F(1,4),1,1,(1,1),(1,1),F(1,50),0,True]
        self.assertTrue(all(verdict(*args).values()))
        for i,v in [(0,F(199,1000)),(2,0),(6,F(1,49)),(8,False)]:
            copy=args.copy()
            copy[i]=v
            self.assertFalse(all(verdict(*copy).values()))
    def test_hash_rejection(self):
        with self.assertRaises(ValueError): checked(Path(__file__),"0"*64)
