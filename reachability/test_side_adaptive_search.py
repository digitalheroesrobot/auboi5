"""Side F6 proposal generation, without a running planning scene."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from core.side_initial import placements
from core.side_rays import LockedRays
from core.side_seed import clear_runs, repair_contacts
from core.side_validation import validate


class AdaptiveSide(TestCase):
    def test_first_x_and_bounded_fallback(self):
        path=dict(origin_x_mm=np.array([120.,240.]),time_s=np.array([4.,8.]),
                  world_mm=np.array([[-20.,0,0],[0.,0,0]]))
        args=dict(reference_s=[1.,12.]),path,30.,np.eye(4),SimpleNamespace()
        for enabled in (False,True):
            rows=list(placements(*args,preferred_x_mm=76.,expand_if=lambda:enabled))
            self.assertAlmostEqual(rows[0][1]+120.,76.)
            self.assertEqual(len(set(rows)),len(rows))
            for centre,dx in rows:
                self.assertTrue(3<=centre<=10)
                self.assertAlmostEqual(centre,6+dx/30)
            if enabled:
                self.assertIn((3.,-90.),rows)
                self.assertIn((10.,120.),rows)
        self.assertTrue(all(dx>=-90 for _,dx in placements(*args,preferred_x_mm=-500)))

    def test_link_early_exit_and_distance_bound(self):
        class Plane:
            rays=0
            nearest=0
            def first_hit(self,p,end):
                self.rays+=1
                if 9<p[0]<11:return None
                return p+[0,0,100],0
            def closest_point(self,p):
                self.nearest+=1
                return None,None,abs(p[0]-30)
        surface=Plane()
        rays=LockedRays(surface,np.eye(3),np.zeros(3),lambda:None)
        a,b=((0,0,0),(0,0,0,1)),((20,0,0),(0,0,0,1))
        self.assertFalse(rays.link(a,b))
        self.assertFalse(rays.link(b,a))
        self.assertEqual(surface.rays,1)
        points=np.zeros((61,3))
        points[:,0]=np.arange(61)
        expected=(np.abs(points[:,0]-30)>=22)&(points[:,0]!=10)
        np.testing.assert_equal(rays.valid(points,np.array([0.,0.,1.])),expected)
        self.assertLess(surface.nearest,len(points))

    def test_only_whole_runs_no_gap_bridge_or_stale_area(self):
        plan=dict(relative_speed=0.,mask=[True]*5,percent=99.,schedule=[
            dict(row=i,section={},start_s=2*i,end_s=2*i+1,transfer_s=float(i>0)) for i in range(5)])
        path=dict(time_s=np.arange(0,10,.5))
        # Middle stroke and final transfer are blocked.
        report=dict(gun_collision=np.isin(path["time_s"],[4,7.5]))
        runs=list(clear_runs(plan,path,report))
        self.assertEqual([[i["row"] for i in r["schedule"]] for r in runs],[[0,1],[3],[4]])
        self.assertTrue(all(r["schedule"][0]["transfer_s"]==0 and "mask" not in r for r in runs))
        self.assertEqual(plan["schedule"][3]["transfer_s"],1.)
        self.assertFalse(list(clear_runs(dict(plan,relative_speed=5.),path,report)))
        with patch("core.side_seed.reassess",side_effect=ValueError("below minimum")) as check:
            self.assertFalse(list(repair_contacts(plan,path,report,None,None,None,np.eye(4),
                                                  None,60.,lambda:None,lambda _:None)))
            self.assertEqual(check.call_count,3)

    def test_contacts_scoped_to_one_trajectory(self):
        calls=[]
        def branch(*args,**kw):
            calls.append(kw["gun_contacts"])
            first=kw["solution"] is None
            return dict(gun_collision=np.zeros(3,bool),scene="COLLISION",passed=False,
                        at2_passed=True,ik_counts=[1]*3,peak_step_deg=0.,
                        _pending=[np.zeros((3,6))] if first else [])
        with patch("core.side_validation._validate",side_effect=branch):
            for _ in range(2):
                validate({"met":True},None,None,None,None,None,None,None,None,lambda:None,lambda _:None,motion={})
        self.assertEqual([x is None for x in calls],[True,False,True,False])

    def test_seed_checked_first_and_fresh_search_on_failure(self):
        from contextlib import ExitStack
        from threading import Event
        from core.side_scope import analyse
        vertices=np.array([[-1.,0.,0.],[1.,0.,0.],[0.,0.,1.]])
        base=np.eye(4)
        base[1,3]=.5
        item=dict(section=dict(seconds=1.),start_s=1.,end_s=2.,transfer_s=0.,up=True,offset_x=0.)
        plan=dict(percent=80.,relative_speed=0.,seconds=1.,schedule=[item],reference_s=(0.,5.),
                  mask=np.array([True]),status="TIMED_SAMPLE_ONLY")
        path=dict(time_s=[1.,2.],origin_x_mm=[30.,60.],world_mm=np.eye(2,3),
                  world_quat_xyzw=[[0,0,0,1]]*2,spray_on=[True,True],met=True)
        success=dict(scene="CLEAR_AT_SAMPLES",passed=True,stages={"6-9":True},
                     _at4={"checked":True},saved_side_joints=True)
        failure=dict(scene="BLOCKED_BY_CAD",passed=False,stages={},gun_collision=[False,False])
        for retry in (0,1,2):
            with ExitStack() as stack:
                def mock(name,value):
                    return stack.enter_context(patch("core."+name,return_value=value))
                mock("fast_paint_coverage.VTKSurface",None)
                mock("visible_side.CameraView",SimpleNamespace(direction=np.array([0.,-1.,0.]),
                     mask=lambda *a:np.array([False]),parallel=True,surface=None))
                mock("fast_paint_coverage._triangle_samples",(vertices[:1],np.array([0]),np.ones(1),
                                                            np.array([[0.,-2.,0.]]),np.ones(1)))
                mock("side_scope.multi_plane",{})
                mock("side_scope.automatic_report",dict(passed=True,percent=100.,excluded=np.array([False])))
                mock("side_vertical_screen.installed",dict(percent=100.,max_speed=300.))
                mock("side_passage.passage",dict(speed_mm_s=30.,status="OK"))
                mock("side_seed.reassess",(plan,path))
                fresh=mock("side_cycle.cycle",dict(plan,percent=95.))
                mock("side_reschedule.trajectory",dict(path,world_mm=np.zeros((2,3))))
                mock("side_validation.clearance",None)
                check=mock("side_validation.validate",None)
                recovery=mock("side_corridor.recover",[])
                if retry==2:
                    second=dict(item,start_s=3.,end_s=4.,transfer_s=1.)
                    larger=dict(plan,schedule=[item,second],seconds=3.,percent=95.)
                    mock("side_reschedule.schedules",[(larger,dict(path,world_mm=np.zeros((2,3))))])
                    mock("side_fast.recover_local",[])
                    recovery.return_value=[(larger,dict(path,world_mm=np.ones((2,3))))]
                    check.side_effect=[failure.copy(),dict(failure,scene="INCOMPLETE_IK"),success.copy()]
                else:
                    check.side_effect=[failure.copy(),success.copy()] if retry else [success.copy()]
                result=analyse(vertices,[[0,1,2]],[1],[True],[1],{1:"visible_side"},
                               dict(spray_cone_angle_deg=50.),None,Event(),lambda _:None,
                               product=np.eye(4),robot_base=base,vertical_config=({},100.,300.),
                               side_seed="proposal.npz")
                self.assertTrue(result["at4"]["checked"])
                self.assertEqual(recovery.call_count,int(retry==2))
                self.assertEqual(fresh.call_count,int(bool(retry)))
                self.assertEqual(check.call_count,1+int(retry))
