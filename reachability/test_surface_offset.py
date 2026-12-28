import unittest
import numpy as np
from core.fast_paint_coverage import VTKSurface
from core.surface_offset import strokes, assemble
from test_standard_special_patterns import PROFILE


class OffsetTests(unittest.TestCase):
    def generate(self,width,second=False):
        v=np.array([[0,0,0],[150,0,0],[150,width,0],[0,width,0]],float)
        f=np.array([[0,1,2],[0,2,3]])
        if second:
            v=np.vstack([v,v+[200,0,0]])
            f=np.vstack([f,f+4])
        self.surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        rows,missing=strokes(v,f,np.arange(len(f))//2,np.ones(len(f),bool),
                             self.surface,38.,5.,lambda:None)
        self.assertFalse(missing)
        return rows

    def test_inset_and_independent_spray_distance(self):
        rows=self.generate(90)
        self.assertEqual(len(rows),1)
        _,p,n,narrow=rows[0]
        self.assertFalse(narrow)
        np.testing.assert_allclose(p.min(0),[30,30,0],atol=.1)
        np.testing.assert_allclose(p.max(0),[120,60,0],atol=.1)
        for distance in (50.,90.):
            route=assemble(rows,self.surface,distance,lambda:None)
            np.testing.assert_allclose(route["nozzle_mm"][:,2],distance)

    def test_separate(self):
        rows=self.generate(100,True)
        self.assertEqual({r[0] for r in rows},{0,1})
        for label,p,_,_ in rows:
            self.assertTrue(np.all((p[:,0]>=200*label)&(p[:,0]<=150+200*label)))

    def test_narrow(self):
        rows=self.generate(30)
        self.assertTrue(rows)
        self.assertTrue(all(row[-1] for row in rows))
        np.testing.assert_allclose(rows[0][1][:,1],15,atol=.1)

    def test_fill(self):
        rows=self.generate(220)
        self.assertGreater(len(rows),2)
        for _,p,_,_ in rows:
            self.assertTrue(np.all(p[:,:2]>=29.8))
            self.assertTrue(np.all(p[:,:2]<=[120.2,190.2]))

    def test_gap_blocks_continuous_spray(self):
        from core.flange_auto import guide_curve
        rows=self.generate(100,True)
        route=assemble(rows,self.surface,50.,lambda:None)
        with self.assertRaisesRegex(ValueError,"Cavity ray|Discontinuous"):
            guide_curve([route],kind="big_hole")
