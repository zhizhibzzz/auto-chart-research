import itertools
import random
import unittest

from pick_audio import choose, local_bonus, select


class DensityReward(unittest.TestCase):
    def test_clusters_and_window_edges(self):
        self.assertEqual(local_bonus([]),[])
        self.assertEqual(local_bonus([0]*20),[.15]*20)
        times = [0,25,26,100,200,300,400,500,600,1000,1026]
        self.assertAlmostEqual(local_bonus(times)[0],1.2/9)
        self.assertAlmostEqual(local_bonus(times)[1],1.2/9)
        self.assertAlmostEqual(local_bonus(times)[2],1.2/10)

    def test_rest_excludes_attacks(self):
        events = [(0,'kick',1),(200,'kick',1),(300,'lead',1.28)]
        extra = [(t,'oh',2) for t in range(400,1000,40)]
        for mode in ('local','mean'):
            def selected(source):
                rows = select(source,dict(kick=1,lead=1,oh=1),2,mode,rests=[(400,1000)])
                return [r['onset_ms'] for r in rows if r['selection']]
            self.assertEqual(selected(events+extra),selected(events))

    def test_invalid(self):
        for bonus in ([],[1,2],[-1],[float('nan')],float('inf')):
            with self.assertRaises(ValueError):
                choose([0],['bass'],[0],1,bonus)

    def test_exhaustive(self):
        rng = random.Random(35822)
        for _ in range(350):
            n = rng.randrange(10)
            times = list(itertools.accumulate(rng.choices([0,40,60,100,500,501],k=n)))
            names = rng.choices('abc',k=n)
            scores = [rng.randint(-10,10)/10 for _ in times]
            rewards = [rng.random() for _ in times]
            budget = rng.randrange(11)
            spacing = rng.choice([60,100,180])
            def value(path):
                pairs = zip(path,path[1:])
                return len(path),sum(scores[i] for i in path)+sum(
                    rewards[j] for i,j in pairs if names[i]==names[j] and times[j]-times[i]<=500)
            def legal(path):
                return all(times[j]-times[i]>=spacing for i,j in zip(path,path[1:]))
            optimum = max(value(path) for k in range(min(n,budget)+1)
                          for path in itertools.combinations(range(n),k) if legal(path))
            def solve(bonus):
                return choose(times,names,scores,budget,bonus,spacing)
            result = solve(rewards)
            self.assertTrue(legal(result))
            self.assertEqual(len(result),optimum[0])
            self.assertAlmostEqual(value(result)[1],optimum[1])
            self.assertEqual(solve([.15]*n),solve(.15))
