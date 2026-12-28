"""Offline F6 tests, with synthetic six-axis URDF and isolated scene transport."""
import unittest
from unittest.mock import patch
from threading import Event
import numpy as np
from scipy.spatial.transform import Rotation
from core.side_motion import conveyor, bounds
from core.side_validation import clearance, validate
from test_d1_vertical import fixture, Scene


class FTests(unittest.TestCase):
    def setUp(self):
        self.model = fixture()
        self.frame = np.eye(4)
        self.motion = dict(workspace_x_min_m=.1, workspace_x_max_m=1.,
                           workspace_conveyor_speed_mm_s=30.)
        p,r,*_ = self.model.fk(np.array([.3,.4,.7,-.5,.6,1.2]))
        t = np.array([.5,.51,.52])
        world = np.tile(1000*p,(3,1))
        origin = 100+30*t
        display = world.copy()
        display[:,0] -= origin
        self.path = dict(time_s=t, origin_x_mm=origin, world_mm=world, display_mm=display,
                         world_quat_xyzw=np.tile(Rotation.from_matrix(r).as_quat(),(3,1)),
                         spray_on=np.ones(3,dtype=bool),met=True)

    def test_clock(self):
        for key,value in (("workspace_conveyor_speed_mm_s",31.),("workspace_x_min_m",0.),
                          ("workspace_x_max_m",.1151)):
            with self.assertRaises(ValueError):
                conveyor(self.path,self.frame,dict(self.motion,**{key:value}))
        for key in ("time_s","origin_x_mm","display_mm"):
            path = {k:np.copy(v) for k,v in self.path.items()}
            path[key][1] = path[key][0]
            with self.assertRaises(ValueError):
                conveyor(path,self.frame,self.motion)

    def test_interior_margin_and_limits(self):
        q = np.zeros((4,6))
        def check():
            return bounds(np.arange(4.),q,self.model,Scene.model)[1]
        q[:,0] = [3.,3.12,3.12,3.]
        self.assertFalse(check()["position_ok"])
        q[:,0] = [0.,1.1,2.2,3.3]
        self.assertGreater(check()["velocity_ratio"][0],1.)
        q[:,0] = [0.,.6,0.,.6]
        self.assertGreater(check()["acceleration_ratio"][0],1.)
        self.assertFalse(check()["dynamics_ok"])
        with self.assertRaises(KeyError):
            bounds(np.arange(4.),q,self.model,dict(Scene.model,limits={j:{} for j in Scene.model["joints"]}))

    def test_directional_range(self):
        from core.fast_paint_coverage import VTKSurface
        surface=VTKSurface(np.array([[-100.,-100,0],[100.,-100,0],[0.,100,0]]),
                           np.array([[0,1,2]]),{},1.)
        for z,ok in ((-79.,False),(-80.,True),(-150.,True),(-151.,False),(100.,False)):
            path=dict(display_mm=np.array([[0.,0.,z]]),world_quat_xyzw=[[0,0,0,1]],met=True)
            clearance(path,self.frame,surface,lambda:None)
            self.assertEqual(path["met"],ok)

    def pipeline(self,blocked=(),checked=5,mid_distance=100.,mid_gun=False,finalize=None,early=False):
        class Surface:
            def closest_point(self,p):return None,None,95.
            def first_hit(self,p,end):
                distance=mid_distance if self.mid else 100.
                return p+(end-p)*distance/150.001,0
            def collides(self,p,axis):return self.mid and mid_gun
            mid=False
        surface=Surface()
        def stop():pass
        clearance(self.path,self.frame,surface,stop)
        def scan(req,*args):
            np.testing.assert_allclose(req["side_six"]["origin_x_mm"],np.linspace(115,115.6,5))
            self.assertTrue(req["side_six"]["early_reject"])
            return dict(checked=checked,early_reject=early,robot_model_sha256="verified",blocked=list(blocked))
        def progress(msg):
            if "6-5" in msg:surface.mid=True
        spec=dict(Scene.model,urdf="",base="0",tip="7")
        with patch("core.aubo_preview.load_model",return_value=(spec,None)), \
             patch("Axial_IK.AxialIK",return_value=self.model), \
             patch("core.aubo_atx.validate_profile"),patch("core.aubo_atx.run_scan",scan), \
             patch("auboi5_painting_moveit.tcp.model_identity",return_value="verified"):
            return validate(self.path,self.frame,self.frame,surface,{},[],[],"robot1",
                            Event(),stop,progress,motion=self.motion,finalize=finalize)

    def test_partial_result_can_only_reject(self):
        result=self.pipeline(checked=2,blocked=[4],early=True)
        self.assertEqual(result["scene"],"COLLISION")
        self.assertEqual(result["robot_collision"],[2])
        self.assertFalse(result["passed"])
        self.assertEqual(result["at3_samples"],0)
        self.assertEqual(self.pipeline(checked=2,early=True)["scene"],"UNAVAILABLE")

    def test_complete_sample_gate(self):
        result=self.pipeline()
        self.assertTrue(result["passed"],result)
        self.assertEqual(list(result["stages"].values()),[True]*8+[None])
        self.assertTrue(result["at2_passed"])
        self.assertEqual(result["at3_samples"],5)
        self.assertFalse(result["executable"])
        for kwargs in (dict(blocked=[1]),dict(checked=3),dict(mid_distance=75.),dict(mid_gun=True)):
            self.assertFalse(self.pipeline(**kwargs)["passed"])
        self.motion["workspace_conveyor_speed_mm_s"]=20.
        self.assertFalse(self.pipeline()["passed"])

    def test_final_validation_retries_the_next_at3_clear_branch(self):
        from unittest.mock import Mock
        first=np.tile([.3,.4,.7,-.5,.6,1.2],(3,1))
        second=first.copy()
        second[:,0]+=.1
        solution=dict(continuous=True,peak_step_deg=0.,joints_rad=first,ik_counts=np.ones(3),
                      alternatives=[second])
        output={"export":"verified"}
        finish=Mock(side_effect=[ValueError("AT4 rejected the first branch"),output])
        with patch("core.side_validation.kinematics",return_value=solution) as ik:
            result=self.pipeline(finalize=finish)
        ik.assert_called_once()
        self.assertEqual(finish.call_count,2)
        np.testing.assert_array_equal(finish.call_args_list[0].args[0]["joints_rad"],first)
        np.testing.assert_array_equal(result["joints_rad"],second)
        self.assertEqual(result["branches_checked"],2)
        self.assertEqual(result["branch_history"][0]["at4_error"],"AT4 rejected the first branch")
        self.assertTrue(result["stages"]["6-9"])
        self.assertIs(result["_at4"],output)

    def test_final_validation_stays_locked_after_failed_at3_or_spray_gap(self):
        from unittest.mock import Mock
        finish=Mock()
        failed=self.pipeline(blocked=[1],finalize=finish)
        self.assertEqual(failed["branch_history"][0]["intervals"],1)
        self.assertFalse(failed["passed"])
        self.assertTrue(failed["at2_passed"])
        self.assertEqual(failed["at3_samples"],0)
        self.path["spray_on"][1]=False
        failed=self.pipeline(finalize=finish)
        self.assertFalse(failed["stages"]["6-8"])
        self.assertFalse(failed["passed"])
        finish.assert_not_called()

    def test_dynamic_and_margin_veto(self):
        for values,stage in (([0.,.001,0.],"6-6"),([3.135]*3,"6-5")):
            route=np.zeros((3,6))
            route[:,0]=values
            with patch("core.side_validation.kinematics",return_value=dict(
                    continuous=True,peak_step_deg=.06,joints_rad=route,ik_counts=np.ones(3))):
                result=self.pipeline()
                self.assertFalse(result["stages"][stage])
                self.assertFalse(result["passed"])
                self.assertFalse(result["executable"])

    def test_electrostatic_vertical_to_continuous_ik(self):
        from core.side_tool import vertical_paths
        from core.side_validation import kinematics
        from auboi5_painting_moveit.tcp import DEFAULT_TCP
        offset=np.array(DEFAULT_TCP["xyz_mm"])/1000.
        mount=Rotation.from_euler("xyz",DEFAULT_TCP["rpy_deg"],degrees=True).as_matrix()
        self.model.chain[-1]=(offset,mount,None,None)
        p,r,*_=self.model.fk(np.array([.3,.4,.7,-.5,.6,1.2]))
        points=np.tile(p,(13,1))
        points[:,2]+=np.linspace(0,.01,13)
        rotations=np.tile(r,(13,1,1))
        stop=lambda:None
        options=list(vertical_paths(self.model,points,rotations,np.linspace(0,60,13),
                                    np.ones((2,6)),stop))
        self.assertTrue(options)
        for _,_,joints,roll in options:
            target=rotations@Rotation.from_rotvec([0,0,roll]).as_matrix()
            path=dict(world_mm=points*1000,world_quat_xyzw=Rotation.from_matrix(target).as_quat())
            result=kinematics(path,self.frame,self.model,stop,lambda _:None)
            self.assertTrue(result["continuous"])
            for route in (joints,result["joints_rad"]):
                for i,q in enumerate(route):
                    xyz,actual,*_=self.model.fk(q)
                    np.testing.assert_allclose(xyz,points[i],atol=1e-6)
                    np.testing.assert_allclose(actual,target[i],atol=1e-6)
        from core.side_vertical_screen import screen
        axis=r[:,2]
        target=points*1000+110*axis
        data=dict(points_mm=target,auto=dict(area=100.),multi=dict(owner=np.zeros(len(target),int),
                  settings=[dict(reverse=False,y_mm=1000*p[1],area_mm2=100.,spray=axis.tolist())]))
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=.05,workspace_x_resolution_mm=25.,
                    workspace_conveyor_speed_mm_s=30.)
        result=screen(data,self.frame,self.frame,motion,150.,350.,self.model,
                      np.ones((2,6)),stop,lambda _:None)
        self.assertTrue(result["mask"].all())
