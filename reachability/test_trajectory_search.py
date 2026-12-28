"""Offline cross-mode search and conveyor recovery regression tests."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from test_d1_vertical import fixture
from core.side_reschedule import rebuild, recover
from core.side_trajectory import trajectory
from core.side_motion import conveyor
from Trajectory_Search import ranked, aimed_frames, spline_bounds
from Aubo_Full_Pose import proposals


def stop():
    pass


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.model=fixture()
        self.model.chain[-1]=(np.array([.2,0,.15]),Rotation.from_euler("y",90,degrees=True).as_matrix(),None,None)
        self.limits=np.array([[2.5]*6,[3.]*6])
        self.clock=np.linspace(0,1,51)
        self.q=np.array([.3,1.1,-1.2,-.5,.9,1.2])+.02*self.clock[:,None]
        self.xyz,self.frames=map(np.array,zip(*(self.model.fk(q)[:2] for q in self.q)))

    def test_full_pose_and_fixed_clock(self):
        paths=list(ranked(self.model,self.xyz,self.frames,self.clock,self.limits,stop))
        self.assertTrue(paths)
        for q,scale in paths:
            xyz,r=map(np.array,zip(*(self.model.fk(j)[:2] for j in q)))
            np.testing.assert_allclose(xyz,self.xyz,atol=1e-7)
            np.testing.assert_allclose(r,self.frames,atol=1e-7)
            self.assertLessEqual(abs(np.diff(q,axis=0)).max(),np.deg2rad(15))
        first=next(proposals(self.model,self.xyz,self.frames,self.clock,self.limits,stop))
        np.testing.assert_allclose(first,paths[0][0])
        _,report=spline_bounds(self.clock*.001,first,self.model,self.limits,.01)
        self.assertFalse(report["dynamics_ok"])

    def test_no_skipping_and_no_clock_repair(self):
        self.xyz[19]=[20,30,40]
        self.assertFalse(list(ranked(self.model,self.xyz,self.frames,self.clock,self.limits,stop)))
        self.clock[10]=self.clock[9]
        with self.assertRaises(ValueError):
            list(ranked(self.model,self.xyz,self.frames,self.clock,self.limits,stop))

    def test_roll_keeps_axis(self):
        target=aimed_frames(self.model,self.xyz,self.frames,135)
        np.testing.assert_allclose(target[:,:,2],self.frames[:,:,2],atol=1e-12)
        self.assertGreater(abs(target-self.frames).max(),.1)

    def test_passage_uses_real_conveyor_and_all_strokes(self):
        row=dict(axis=[0,0,1],low=20.,high=100.,y=100.,quat=[0,0,0,1],seconds=1.)
        vertical=dict(rows=[dict(left=0.,xmax=0.)],base_rotation=np.eye(3))
        plan=dict(relative_speed=0.,reference_s=(0.,10.),percent=92.,world_x0=0.,schedule=[
            dict(section=row,start_s=1.,end_s=2.,offset_x=20.,transfer_s=0.,up=True),
            dict(section=row,start_s=3.,end_s=4.,offset_x=-20.,transfer_s=1.,up=False)])
        self.assertIsNone(rebuild(plan,5.,4.))
        updated=rebuild(plan,5.,np.array([1.5,2.,2.]))
        self.assertEqual(plan["schedule"][0]["section"]["seconds"],1.)
        for speed in (20.,45.):
            path=trajectory(vertical,updated,speed,np.eye(4),stop)
            conveyor(path,np.eye(4),dict(workspace_x_min_m=0,workspace_x_max_m=2,
                                        workspace_conveyor_speed_mm_s=speed))
            self.assertEqual(path["display_mm"][:,2].max(),100.)
            self.assertTrue(path["spray_on"].all())
            np.testing.assert_allclose(path["display_mm"][[0,-1],0],[20,-20])
        plan["relative_speed"]=10.
        self.assertFalse(list(recover(vertical,plan,30.,np.eye(4),np.eye(4),self.model,self.limits,stop,print)))

    def test_recover_with_rotated_base_and_calibrated_gun(self):
        self._check_rotated_base()

    def _check_rotated_base(self):
        base=np.eye(4)
        base[:3,:3]=Rotation.from_euler('z',.6).as_matrix()
        base[:3,3]=[.5,.2,.3]
        x,y,z=(base[:3,:3]@self.xyz[0]+base[:3,3])*1000
        r=base[:3,:3]@self.frames[0]
        row=dict(axis=r[:,2],low=z,high=z+10,y=y,
                 quat=Rotation.from_matrix(r).as_quat(),seconds=1.)
        vertical=dict(rows=[dict(left=0.,xmax=0.)],base_rotation=np.eye(3))
        original=dict(relative_speed=0.,reference_s=(0.,10.),percent=92.,world_x0=0.,schedule=[
            dict(section=row,start_s=4.,end_s=5.,offset_x=x-90,transfer_s=0.,up=True)])
        plan,path=next(recover(vertical,original,20.,np.eye(4),base,self.model,self.limits,stop,lambda _:None))
        self.assertTrue(path["rescheduled"])
        np.testing.assert_allclose(path["display_mm"][:,0],x-90)
        axes=Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()[:,:,2]
        np.testing.assert_allclose(axes,np.tile(r[:,2],(len(axes),1)),atol=1e-10)
        self.assertFalse(path["executable"])

    def test_verified_never_returns_rejected_trajectory(self):
        from Trajectory_Search import verified
        count=[]
        def validate(q):
            count.append(q)
            return None if len(count)==1 else "passed"
        args=(self.model,self.xyz,self.frames,self.clock,self.limits,stop)
        self.assertEqual(next(verified(*args,validate)), "passed")
        self.assertEqual(len(count),2)
        def unavailable(q):
            raise RuntimeError("scene unavailable")
        with self.assertRaisesRegex(RuntimeError,"scene unavailable"):
            next(verified(*args,unavailable))

    def test_alternative_orders_preserve_strokes_and_rebuild_links(self):
        from core.side_reschedule import _orders
        row=dict(axis=[0,0,1],low=20.,high=100.,y=100.,quat=[0,0,0,1],seconds=1.)
        vertical=dict(rows=[dict(left=0.,xmax=0.)],base_rotation=np.eye(3))
        items=[dict(section=row,offset_x=x,transfer_s=gap,up=True)
               for x,gap in [(0.,0.),(30.,1.),(60.,2.)]]
        cycle=dict(relative_speed=0.,reference_s=(0.,10.),percent=92.,world_x0=0.,schedule=items)
        reverse,shifted=list(_orders(cycle,250.))
        self.assertEqual([i["transfer_s"] for i in reverse["schedule"]],[0.,2.,1.])
        self.assertTrue(all(not i["up"] for i in reverse["schedule"]))
        self.assertEqual([i["offset_x"] for i in shifted["schedule"]],[60.,0.,30.])
        self.assertAlmostEqual(shifted["schedule"][1]["transfer_s"],.75)
        for option in (reverse,shifted):
            plan=rebuild(option,5.,1.)
            path=trajectory(vertical,plan,30.,np.eye(4),stop)
            self.assertTrue(path["spray_on"].all())
            self.assertTrue(np.all(np.diff(path["time_s"])>0))
            self.assertEqual(sorted(i["offset_x"] for i in plan["schedule"]),[0.,30.,60.])
        self.assertEqual(items[2]["transfer_s"],2.)
        self.assertFalse(list(_orders(dict(cycle,relative_speed=1.),250.)))

    def test_refine_after_coarse_roll_search_fails(self):
        from unittest.mock import patch
        from core import side_reschedule as sr
        original=sr.aimed_frames
        angles=[]
        def aim(model,xyz,frames,angle):
            angles.append(angle)
            return original(model,xyz,frames,angle)
        def filtered(*args,**kwargs):
            if angles[-1] == 170:
                yield from ranked(*args,**kwargs)
        with patch.object(sr,"aimed_frames",aim),patch.object(sr,"ranked",filtered):
            self._check_rotated_base()
        self.assertIn(180,angles)
        self.assertEqual(angles[-1],170)

    def test_retime_rejected_branch_after_first_clock_is_exhausted(self):
        from unittest.mock import patch
        from core import side_reschedule as sr
        row=dict(axis=[0,0,1],low=20.,high=100.,y=100.,quat=[0,0,0,1],seconds=1.)
        vertical=dict(rows=[dict(left=0.,xmax=0.)],base_rotation=np.eye(3))
        plan=dict(relative_speed=0.,reference_s=(0.,10.),percent=92.,world_x0=0.,schedule=[
            dict(section=row,start_s=1.,end_s=2.,offset_x=20.,transfer_s=0.,up=True)])
        def candidates(model,xyz,rot,t,*args,**kwargs):
            yield np.zeros((len(t),6)),np.array([.5])
            yield np.ones((len(t),6)),np.array([1.2 if t[-1]-t[0]<1.1 else .9])
        with patch.object(sr,"ranked",candidates):
            options=sr._search(vertical,30.,np.eye(4),np.eye(4),self.model,self.limits,
                               stop,lambda _:None,plan,[1.5],[180],5,1.12)
            first,path=next(options)
            retry,new=next(options)
            self.assertFalse(list(options))
        self.assertNotIn("branch_retimed",first)
        self.assertTrue(retry["branch_retimed"])
        self.assertAlmostEqual(retry["seconds"],1.23)
        self.assertTrue(new["spray_on"].all())
        self.assertGreater(len(new["time_s"]),len(path["time_s"]))
        np.testing.assert_allclose(new["display_mm"][[0,-1]],path["display_mm"][[0,-1]])
        self.assertEqual(plan["schedule"][0]["section"]["seconds"],1.)
        conveyor(new,np.eye(4),dict(workspace_x_min_m=0,workspace_x_max_m=2,
                                    workspace_conveyor_speed_mm_s=30.))
        with patch.object(sr,"ranked",candidates):
            tight=dict(plan,reference_s=(1.,2.))
            self.assertEqual(len(list(sr._search(vertical,30.,np.eye(4),np.eye(4),self.model,
                self.limits,stop,lambda _:None,tight,[1.5],[180],5,1.12))),1)
