import tempfile, unittest
from pathlib import Path
import numpy as np
from sanad_hok import *
from scipy.optimize import minimize

class TestHOK(unittest.TestCase):
    def test_hulls(self):
        A=np.array([[2.,-1],[2.,1]])
        B=np.array([[0.,-.5],[0.,.5]])
        r=best_proximity(A,B)
        self.assertAlmostEqual(r['lower'],2,places=7);self.assertAlmostEqual(r['upper'],2,places=7)
        r=best_proximity(np.array([[1.,0],[-1.,0]]),np.array([[0.,1],[0.,-1]]))
        self.assertLess(r['upper'],1e-7)
    def test_fixed_point_oracle(self):
        q=np.array([1.,0]); D=np.array([[0.,1],[1.,0],[-1.,0]])
        z,c=fixed_point(q,D,np.array([1.,0.,0.]),k=1,tol=1e-10)
        A=D[0]-D[1:]; bp=best_proximity(D[:1],D[1:]);m=max(bp['lower'],1.)
        f=lambda x:.5*np.sum((x-q)**2)+.25*np.sum(np.maximum(m-A@x,0)**2)
        o=minimize(f,q,method='BFGS',tol=1e-10)
        self.assertLess(np.linalg.norm(z-o.x),1e-6);self.assertTrue(c['converged']);self.assertLess(c['error_bound'],1e-10)
        self.assertLessEqual(c['contraction'],.8)
        self.assertFalse(fixed_point(q,D,np.ones(3),k=1)[1]['rank_certificate'])
        self.assertFalse(fixed_point(q,D,np.array([1.,0.,0.]),k=1,max_iter=0)[1]['converged'])
    def test_memory_and_scope(self):
        D=np.array([[1.,0],[0.,1],[-1.,0]])
        docs=[dict(id=str(i),text=str(i)) for i in range(3)]
        calls=[]
        def encode(t,is_query): calls.append(t);return np.array([[1.,0] for _ in t])
        with tempfile.TemporaryDirectory() as p:
            m=Memory(Path(p)/'m.db','model','corpus');e=Engine(docs,D,encode,'model',None,m)
            r=e.search('question',adaptive=True,scope='A',candidates=2)
            self.assertEqual(r['results'][0]['id'],'0');self.assertEqual(r['certificate']['pairs'],0)
            self.assertEqual(m.confirmed('A','general','question'),{})
            m.label('A','general',r['query_id'],'1',2);m.label('A','general',r['query_id'],'0',0)
            r=e.search('question',adaptive=True,scope='A',candidates=2)
            self.assertTrue(r['query_cache_hit']);self.assertEqual(len(calls),1)
            self.assertTrue(any(x['feedback_support']>0 for x in r['results']))
            self.assertTrue(e.search('another question',adaptive=True,scope='A',candidates=2,limit=2,approximate=True)['graph_shortlist_used'])
            self.assertFalse(e.search('question',adaptive=True,scope='B',candidates=2)['query_cache_hit'])
            r=e.search('question',adaptive=False,candidates=2);self.assertTrue(all(x['feedback_support']==0 for x in r['results']))
            m.clear_scope('A');self.assertEqual(m.confirmed('A','general','question'),{});m.close()
            with self.assertRaises(ValueError): Memory(Path(p)/'m.db','wrong','corpus')
    def test_preference_fit(self):
        vec={'q':[1.,0.],'p':[0.,1.],'n':[1.,0.]}
        enc=lambda texts,b:np.array([vec[x] for x in texts]);t=fit_preference({'argument':[dict(q='q',positive=['p'],negative=['n'],grades=[1,0])]},enc,'m')
        q=enc(['q'],1)[0];D=enc(['p','n'],0)
        self.assertGreater(t.predict(q,D)[0],t.predict(q,D)[1])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'h.npz';t.save(p);np.testing.assert_allclose(Preference.load(p,'m').predict(q,D),t.predict(q,D))
            with self.assertRaises(ValueError):Preference.load(p,'wrong')
    def test_ndcg(self):self.assertAlmostEqual(ndcg([1,0],[0,1]),1/np.log2(3))
if __name__=='__main__':unittest.main(verbosity=2)
