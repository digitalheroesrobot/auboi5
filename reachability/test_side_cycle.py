import unittest
import numpy as np
from core.side_cycle import slots,transfer,cycle


class CycleTests(unittest.TestCase):
    def test_reserve(self):
        self.assertEqual(list(slots((0,10),(0,10))),[(0,10,None)])
        self.assertEqual(list(slots((5,21),(3,30))),[(5,21,None)])
        self.assertEqual(list(slots((5,21),(12,14))),[(12,14,None)])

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
            self.assertEqual(out["percent"],50. if surface.open else 0.)
            self.assertEqual(out["mask"].tolist(),[surface.open,False])
            first,last=out["schedule"][0]["start_s"],out["schedule"][-1]["end_s"]
            self.assertIsNone(out["other_start_s"])
            self.assertEqual(out["reserve_s"],0)
            self.assertTrue(0<=first<last<=25)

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
        for percent in (70., 80., 89.99, 90.):
            c["percent"]=percent
            self.assertTrue(make()["met"])
        c["percent"]=69.9
        self.assertFalse(make()["met"])
        c["other_start_s"]=1.
        self.assertFalse(make()["met"])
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
        from core.side_validation import clearance
        from core.fast_paint_coverage import VTKSurface
        surface=VTKSurface(np.array([[-100.,0,-100],[100.,0,-100],[0.,0,100]]),
                           np.array([[0,1,2]]),{},1.)
        path=dict(display_mm=np.array([[0.,19.99,0.],[0.,20.,0.]]),met=True)
        clearance(path,np.eye(4),surface,lambda:None)
        self.assertTrue(path["coverage_met"])
        self.assertFalse(path["met"])
        self.assertEqual(path["too_close"].tolist(),[True,False])

    def test_full_pose_ik_and_disconnect(self):
        from core.side_validation import kinematics,join
        from test_d1_vertical import fixture
        from scipy.spatial.transform import Rotation
        model=fixture()
        p,r,*_=model.fk(np.array([.3,.4,.7,-.5,.6,1.2]))
        path=dict(world_mm=np.tile(p*1000,(3,1)),world_quat_xyzw=np.tile(Rotation.from_matrix(r).as_quat(),(3,1)))
        def run():return kinematics(path,np.eye(4),model,lambda:None,lambda _:None)
        result=run()
        self.assertTrue(result["continuous"])
        self.assertLessEqual(result["peak_step_deg"],15.0)
        for q in result["joints_rad"]:
            np.testing.assert_allclose(model.fk(q)[1],r,atol=1e-6)
        path["world_mm"][1]=10000.
        result=run()
        self.assertEqual(result["first_break"],1)
        self.assertGreater(result["ik_counts"][2],0)
        self.assertNotIn("joints_rad",result)
        self.assertFalse(len(join(np.zeros((1,6)),np.full((1,6),2*np.pi))[0]))

    def test_moving_scene(self):
        from core.side_validation import scene_check
        class Scene:
            model={"joints":list(range(6))}
            def place(self,p):self.p=p
            def waypoint_wall_clear(self,q):return True
            def valid(self,q):return self.p[0,3]<.15
            def verify(self):pass
        req=dict(joints_rad=np.zeros((2,6)),origin_x_mm=[100,200])
        result=scene_check(Scene(),np.eye(4),np.eye(4),req,lambda:None)
        self.assertEqual(result["blocked"],[1])
        self.assertFalse(result["executable"])
