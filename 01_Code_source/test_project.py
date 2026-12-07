import unittest
import numpy as np
from experiments import instances
from memetic import run,METHODS,constrained_allocation,quality_reward,adaptive_beta
from game_theory import CongestionGame
from itertools import product
class Tests(unittest.TestCase):
    def test_adaptive_beta(self):
        q=[0,.1,.2]
        self.assertAlmostEqual(adaptive_beta(q,0,'both'),.01)
        self.assertAlmostEqual(adaptive_beta(q,10,'both'),.12)
        self.assertAlmostEqual(adaptive_beta(q,20,'both'),.12)
        self.assertAlmostEqual(adaptive_beta(q,0,'scale'),.065)
        self.assertAlmostEqual(adaptive_beta(q,10,'stagnation'),.60)
        self.assertEqual(adaptive_beta([1,1,1],10,'both'),0)
        p=instances()['eil51']
        r=run(p,'nash-v23-no-congestion',budget=253,pop_size=20)
        self.assertTrue(all(b==0 for _,b in r['beta_history']))
        r=run(p,'nash-v24',budget=253,pop_size=20)
        self.assertEqual(r['beta_history'][0][1],0)
    def test_reward(self):
        self.assertLess(quality_reward(1,2,1,1,1,.15),0)
        self.assertEqual(quality_reward(1,1,1,1,1,.15),0)
        self.assertAlmostEqual(quality_reward(2,1,2,2,0,0),.25)
        self.assertGreater(quality_reward(2,1,2,2,1,.15),quality_reward(2,1,2,2,0,.15))
    def test_all(self):
        ps=instances()
        for name in ['eil51','rastrigin']:
            p=ps[name]
            for m in METHODS:
                r=run(p,m,seed=4,budget=253,pop_size=20)
                self.assertEqual(r['evals'],253)
                self.assertAlmostEqual(p.evaluate(np.array(r['solution'])),r['best'])
                self.assertTrue(np.all(np.diff(np.array(r['history'])[:,1])<=0))
                self.assertTrue(np.allclose(np.array(r['allocations'])[:,1:].sum(axis=1),1))
                if name=='eil51': self.assertEqual(sorted(r['solution']),list(range(p.n)))
                else: self.assertTrue(np.all(np.array(r['solution'])>=p.low) and np.all(np.array(r['solution'])<=p.high))
    def test_constrained_allocation(self):
        rng=np.random.default_rng(42)
        for n in range(1,13):
            for beta in (0., .3, 1.):
                q=rng.uniform(-1,1,3)
                a=constrained_allocation(q,beta,n,rng)
                self.assertEqual(len(a),n)
                if n<3:
                    self.assertEqual(len(set(a)),n)
                    continue
                self.assertTrue(np.all(np.bincount(a,minlength=3)>=1))
                game=CongestionGame(1-q,beta,n)
                # Enumerate feasible load vectors to verify global potential minimum.
                vals=[game.potential(np.repeat(np.arange(3),[i,j,n-i-j]))
                      for i in range(1,n-1) for j in range(1,n-i)]
                self.assertAlmostEqual(game.potential(a),min(vals))
    def test_floor_in_run(self):
        r=run(instances()['eil51'],budget=253,pop_size=20)
        for used,*shares in r['allocations']:
            n=min(12,(253-used+7)//8)
            if n>=3: self.assertTrue(all(x>=1/n-1e-12 for x in shares))
    def test_reproducibility(self):
        p=instances()['eil51']; a=run(p,budget=300); b=run(p,budget=300); self.assertEqual(a['history'],b['history'])
if __name__=='__main__': unittest.main()
