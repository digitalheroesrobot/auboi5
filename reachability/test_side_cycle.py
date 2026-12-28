import unittest
import numpy as np
from core.side_cycle import slots,transfer,cycle


class CycleTests(unittest.TestCase):
    def test_reserve(self):
        self.assertEqual(list(slots((0,10),(0,10))),[])
        self.assertEqual(list(slots((5,21),(3,30))),[(15,21,5),(5,11,11)])
        self.assertEqual(list(slots((5,21),(12,14))),[])

    def test_unwrapped(self):
        self.assertGreater(transfer(np.full(6,-3.),np.full(6,3.),np.ones((2,6))),14.)

    def test_timing(self):
        row=dict(left=0.,xmax=0.,xmin=0.,axis=[0,-1,0],low=0.,high=10.,
                 ends=np.zeros((2,6)).tolist(),seconds=1.,y=100.,index=0)
        v=dict(rows=[row],reference_s=[0.,25.],bounds=np.ones((2,6)),x=120.)
        data=dict(vertical=v,passage=dict(speed_mm_s=10.,seconds=1.),
                  points_mm=np.array([[0.,0.,5.],[0.,0.,6.]]),weights_mm2=np.ones(2),
                  face_ids=np.zeros(2,int),excluded=np.array([False,True]))
        class Surface:
            def clear_to_plane(self,a,b):return self.open
        surface=Surface()
        for surface.open in (True,False):
            out=cycle(data,np.array([[0.,0.,0.],[0.,0.,10.],[10.,0.,0.]]),
                      np.array([[0,1,2]]),np.eye(4),surface,50.,lambda:None,lambda _:None)
            self.assertFalse(out["executable"])
            self.assertEqual(out["mask"].tolist(),[surface.open,False])
            first,last=out["schedule"][0]["start_s"],out["schedule"][-1]["end_s"]
            t=out["other_start_s"]
            self.assertTrue(0<=t<=15 and (t+10==first or last==t))
