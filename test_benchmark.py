import unittest
import numpy as np
from benchmark import Backend, Counter, episodes, prepare, BUDGETS
from aak_core import LinearQLearner

class PilotTests(unittest.TestCase):
    def test_tree_weights(self):
        b=Backend('offline'); t=b.tree('a',(1.,0.),[(0.,1.),(1.,0.)])
        a=b.engine.attend((1.,0.),t)
        self.assertAlmostEqual(sum(n.weight for n in a.node_attention),1.)
        self.assertGreater(a.node_attention[0].weight,a.node_attention[1].weight)
    def test_q_update(self):
        q=LinearQLearner(2,3,seed=42)
        q.update((1.,0.),2,1.,(0.,0.),terminal=True)
        np.testing.assert_allclose(q.q_values((1.,0.)),[0,0,.1])
    def test_splits_and_nested_budgets(self):
        b=Backend('offline'); c=Counter('regex',None)
        a=episodes(11,0,5,b); z=episodes(11,2,5,b)
        self.assertFalse({e.episode_id for e in a}&{e.episode_id for e in z})
        for e in z:
            for t in (False,True):
                _,state,costs,hits,ids=prepare(e,b,t,c)
                self.assertEqual(len(state),6)
                self.assertEqual(len(set(ids)),10)
                self.assertTrue(all(x<y for x,y in zip(costs,costs[1:])))
                self.assertTrue(all(x<=y for x,y in zip(hits,hits[1:])))
                self.assertEqual(len(costs),len(BUDGETS))
if __name__=='__main__': unittest.main()
