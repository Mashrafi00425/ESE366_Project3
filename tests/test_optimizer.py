import sys, unittest, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from optimize import *
DEVICE={'sms':8,'threads_sm':1536,'regs_sm':65536,'shared_sm':167936,'l2':2097152,'l1_unified':192*1024}
# Artificial profile solely for unit testing the optimization mechanics.
def fixture():
    n=[dict(i=i,cpu=c,gpu=g,regs=24,shared=2048 if i in (0,2) else 0,active=4,threads=256,blocks=32,barriers=8) for i,(c,g) in enumerate(zip([4,.05,.4,.02,.1],[.2,.015,.06,.015,.04]))]
    e=[dict(i=i,bytes=b,up=.01+b/1e8,down=.015+b/1e8) for i,b in enumerate([3072*64*4,128*64*4,128*64*4,64*10*4,64*10*4,64*10*4])]
    return {'nodes':n,'edges':e}
class Test(unittest.TestCase):
    def test_weights(self):
        p=fixture();ns,es=graph_weights(p,128,64,Config(),DEVICE)
        self.assertEqual(len(ns),5);self.assertEqual(len(es),6)
        self.assertEqual(es[0]['W1E'],3072*64*4);self.assertEqual(es[0]['W2E'],1)
        self.assertTrue(all(0<n['occupancy']<=1 and 0<n['lane_eff']<=1 for n in ns))
        _,es2=graph_weights(p,128,64,Config(),DEVICE,{'bytes':1.25})
        self.assertEqual(es2[0]['W1E'],es[0]['W1E']*1.25)
    def test_annealing(self):
        cs=[Config(),Config(half=1)];ws=[graph_weights(fixture(),128,64,c,DEVICE) for c in cs]
        acc=[.42,.39];s,v,exact,trace=anneal(cs,ws,acc,.42,.01)
        self.assertEqual(s.idx,0);self.assertAlmostEqual(v,exact,places=8)
        self.assertTrue(all(a['best']>=b['best'] for a,b in zip(trace,trace[1:])))
        self.assertTrue(math.isinf(objective(State(31,1),cs,ws,acc,.42,.01)))
        self.assertTrue(math.isinf(objective(State(0,0,2),cs,ws,acc,.42,.01)))
    def test_candidates(self):
        self.assertEqual(len(candidates()),len(set(candidates())))
        self.assertTrue({0,1}=={c.half for c in candidates()})
if __name__=='__main__':unittest.main()
