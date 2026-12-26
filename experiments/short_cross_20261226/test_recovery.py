from paired import *
from scoring import crossings
import unittest
class Tests(unittest.TestCase):
    def test_preserve_long(self):
        edges={(0,2):False}
        self.assertEqual(compact(edges,{},'anchored'),edges)
    def test_anchor(self):
        edges={(0,2):True}
        z=dict(d=3,lo=40,hi=210,par=1.,rms=2.,align=.4,heat=.3,step=3.,near=3.,angle=8)
        self.assertEqual(compact(edges,{(0,2):z},'anchored'),edges)
        z['lo']=15
        self.assertFalse(compact(edges,{(0,2):z},'anchored'))
    def test_turn(self):
        edges={(0,2):True}
        z=dict(d=0,lo=25,hi=30,par=.5,rms=.1,align=.9,heat=.95,step=1.,near=2.,angle=3)
        self.assertFalse(compact(edges,{(0,2):z},'anchored'))
    def test_dual(self):
        paths=[None,None];opts=([(0,2,5,None),(1,4,7,None)],['a','b'])
        p,links=attach(paths,{},paired_only(paths,opts),1)
        self.assertEqual(links,{(4,7):False})
        self.assertEqual(p[-2:],['a','b'])
    def test_intersection(self):
        doc=dict(instances=[dict(fragments=[dict(polyline_xy=p)]) for p in [[[0,0],[8,8]],[[0,8],[8,0]]]])
        self.assertEqual(crossings(doc).query([4,4])[0],0)
    def test_empty(self):
        p,s,pi=associate_paired([],([],[],[],[],[],[]),{}, {},None,[],'anchored')
        self.assertEqual((p,s,pi),([],{},[]))
if __name__=='__main__':unittest.main()
