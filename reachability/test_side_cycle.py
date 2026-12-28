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

    def test_stage_five(self):
        from core.side_trajectory import trajectory
        row=dict(left=10.,xmax=10.,axis=[0,0,1],quat=[0.,0.,0.,1.],low=0.,high=50.,
                 y=100.,seconds=1.)
        v=dict(rows=[row],base_rotation=np.eye(3))
        items=[dict(row=0,up=True,start_s=10.,end_s=11.,transfer_s=0.,offset_x=20.),
               dict(row=0,up=False,start_s=12.,end_s=13.,transfer_s=1.,offset_x=50.)]
        c=dict(schedule=items,percent=90.,relative_speed=0.,world_x0=0.,
               other_start_s=0.,reference_s=[0.,15.])
        def make():return trajectory(v,c,30.,np.eye(4),lambda:None)
        path=make()
        self.assertFalse(path["executable"])
        self.assertTrue(path["met"])
        self.assertTrue(path["spray_on"].all())
        self.assertTrue(path["transfer"].any())
        self.assertTrue(np.all(np.diff(path["time_s"])>0))
        self.assertLessEqual(np.diff(path["time_s"]).max(),.010001)
        np.testing.assert_allclose(path["display_mm"][[0,-1],0],[20.,50.])
        np.testing.assert_allclose(path["world_mm"][[0,-1],0],[320.,440.])
        c["percent"]=89.999
        self.assertFalse(make()["met"])
        c["other_start_s"]=1.
        with self.assertRaises(ValueError):make()
        c["other_start_s"]=0.
        items[-1].update(start_s=11.,end_s=12.,transfer_s=0.)
        with self.assertRaises(ValueError):make()

    def test_reorder_preserves_strokes(self):
        from core.side_cycle import reorder
        rows=[dict(quat=[0,0,0,1],y=0.,low=0.,high=10.,seconds=1.)]
        items=[dict(row=0,up=True,offset_x=x) for x in [0.,200.,5.]]
        ordered=reorder(items,rows,10.,250.,lambda:None)
        self.assertEqual(sorted(i["offset_x"] for i in ordered),[0.,5.,200.])
        self.assertLess(ordered[-1]["end_s"],15.)
        for prev,nxt in zip(ordered,ordered[1:]):
            self.assertAlmostEqual(prev["end_s"]+nxt["transfer_s"],nxt["start_s"])

    def test_proximity_blocks_area_only_pass(self):
        from core.side_trajectory import screen_proximity
        path=dict(display_mm=np.array([[0.,1.,0.],[0.,80.,0.]]),met=True)
        screen_proximity(path,dict(points_mm=np.zeros((1,3))),np.eye(4))
        self.assertTrue(path["coverage_met"])
        self.assertFalse(path["met"])
        self.assertEqual(path["too_close"].tolist(),[True,False])
