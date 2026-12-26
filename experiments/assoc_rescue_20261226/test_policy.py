import unittest
from policy import choose,assemble,proposals,np,g
from safe import decode
from texture import texture

class TestPolicy(unittest.TestCase):
    def test_busy(self):
        self.assertEqual(choose({(0,2):True},{(0,4):(.1,False)},3),{(0,2):True})
    def test_cycle(self):
        init={(1,2):False,(3,4):False}
        self.assertEqual(choose(init,{(0,5):(.2,False)},3),init)
    def test_bend(self):
        a=np.array([[i,.6*i] for i in range(-25,1)])
        b=np.array([[i+60,-.6*i] for i in range(26)])
        ds=[g.fit_endpoint_geometry(p,k) for p in (a,b) for k in (0,1)]
        self.assertIn((1,2),proposals(ds))
        self.assertEqual(texture(np.ones((100,100,3),np.uint8),1,2,ds)[2],0)
    def test_hidden(self):
        p=np.array([[0.,0.],[1.,1.]])
        out=assemble([p,p+50],{(1,2):False},{})
        self.assertEqual([len(x) for x in out],[2])
        self.assertTrue(np.array_equal(out[0][1],p+50))
    def test_empty(self):
        self.assertEqual(decode([],{},None,{}),([],[]))
    def test_match(self):
        out=choose({},{(0,2):(.5,True),(1,2):(.2,False),(0,4):(.1,True)},3)
        self.assertEqual(out,{(0,4):True,(1,2):False})
if __name__=='__main__':unittest.main()
