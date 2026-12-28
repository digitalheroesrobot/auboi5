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
                         world_quat_xyzw=np.tile(Rotation.from_matrix(r).as_quat(),(3,1)),met=True)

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

    def pipeline(self,blocked=(),checked=5,mid_distance=100.,mid_gun=False):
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
            return dict(checked=checked,robot_model_sha256="verified",blocked=list(blocked))
        def progress(msg):
            if "6-5" in msg:surface.mid=True
        spec=dict(Scene.model,urdf="",base="0",tip="7")
        with patch("core.aubo_preview.load_model",return_value=(spec,None)), \
             patch("Axial_IK.AxialIK",return_value=self.model), \
             patch("core.aubo_atx.validate_profile"),patch("core.aubo_atx.run_scan",scan), \
             patch("auboi5_painting_moveit.tcp.model_identity",return_value="verified"):
            return validate(self.path,self.frame,self.frame,surface,{},[],[],"robot1",
                            Event(),stop,progress,motion=self.motion)

    def test_complete_sample_gate(self):
        result=self.pipeline()
        self.assertTrue(result["passed"],result)
        self.assertEqual(list(result["stages"].values()),[True]*7)
        self.assertFalse(result["executable"])
        for kwargs in (dict(blocked=[1]),dict(checked=3),dict(mid_distance=75.),dict(mid_gun=True)):
            self.assertFalse(self.pipeline(**kwargs)["passed"])
        self.motion["workspace_conveyor_speed_mm_s"]=20.
        self.assertFalse(self.pipeline()["passed"])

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
