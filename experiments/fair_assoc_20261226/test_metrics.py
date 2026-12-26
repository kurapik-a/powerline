import unittest
import numpy as np
from metrics import measure,ratios,distances,assign

class Protocol(unittest.TestCase):
    def test_straight_subpixel(self):
        np.testing.assert_allclose(distances([[.5,0],[.5,.4]],[[0,0],[1,0]]),[0,.4])
    def test_swapped(self):
        slots=np.array([[1,2],[5,6]])
        r,_,_=measure(slots,[dict(a=1,b=6),dict(a=5,b=2)],[0,0,1,1])
        self.assertEqual([r[k] for k in ('tp','fp','fn','cross','recovered')],[0,2,2,2,0])
        self.assertEqual(ratios(r)['edge_f1'],0)
    def test_continuous_and_missing(self):
        r,_,_=measure(np.array([[0,1],[2,-1],[4,6]]),[],[0,1,2,2])
        self.assertEqual((r['continuous'],r['fn'],r['both'],r['recovered']),(1,1,2,1))
        self.assertAlmostEqual(ratios(r)['recovery'],100/3)
        self.assertIsNone(ratios(r)['precision'])
    def test_chain_is_not_direct(self):
        r,_,_=measure(np.array([[1,4]]),[dict(a=1,b=2),dict(a=3,b=4)],[0,-1,0])
        self.assertEqual((r['recovered'],r['tp'],r['fn'],r['unknown']),(1,0,1,2))
    def test_edge_outside_scope(self):
        r,hit,_=measure(np.array([[1,2]]),[dict(a=2,b=1),dict(a=4,b=6)],[0,0,1,2])
        self.assertEqual(hit,{(1,2)})
        self.assertEqual((r['fp'],r['cross'],ratios(r)['edge_f1']),(0,1,100))
    def test_assignment(self):
        left=[[x,0] for x in range(21)]
        right=[[x,0] for x in range(40,61)]
        c=dict(left_stub=left,right_stub=right,left_end=[21,0],right_end=[39,0])
        s=assign([c,c],[left,right],lambda p,_:(p,None))
        self.assertEqual((s>=0).sum(),2)
        self.assertEqual(set(s.ravel()),{-1,1,2})
    def test_empty(self):
        r,_,_=measure(np.empty((0,2),int),[],[])
        self.assertIsNone(ratios(r)['edge_f1'])
if __name__=='__main__':unittest.main()
