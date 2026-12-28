import unittest
from threading import Event
from unittest.mock import patch
import numpy as np
from core.big_hole import inspect, analyse
from core.cavity_contour import entrance, build, next_inset
from core.fast_paint_coverage import VTKSurface
from core.flange_auto import guide_curve
from test_standard_special_patterns import PROFILE

VIEW = dict(direction=np.array([0.,0.,-1.]))


def box():
    v = np.array([[x,y,z] for z in [-85,0] for y in [0,180] for x in [0,240]],float)
    f = np.array([t for a,b,c,d in [(0,1,3,2),(0,4,5,1),(1,5,7,3),(3,7,6,2),(2,6,4,0)]
                  for t in [(a,b,c),(a,c,d)]])
    return v,f


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.v,self.f = box()
        self.g = inspect(self.v,self.f,np.ones(10,bool),VIEW,PROFILE)
        self.geometry = entrance(self.g)

    def test_closed_projected_path(self):
        surface = VTKSurface(self.v,self.f,PROFILE,1.,solid_gun=True)
        surface.cavity_normals = self.g["normals"]
        route = build(self.g,self.geometry,surface,50,5,[30],{1},lambda:None)
        self.assertTrue(route["spray_on"].all())
        length,pos,rotation = guide_curve([route],kind="big_hole")
        t = np.linspace(0,length,1201)
        xyz = pos(t)
        frames = rotation(t).as_matrix()
        np.testing.assert_allclose(frames[0],frames[-1],atol=1e-7)
        np.testing.assert_allclose(xyz[0],xyz[-1],atol=1e-6)
        np.testing.assert_allclose(xyz[:,:2].min(0),[30,30],atol=.1)
        np.testing.assert_allclose(xyz[:,:2].max(0),[210,150],atol=.1)
        self.assertTrue(np.all(-frames[:,2,2]>=np.cos(np.deg2rad(5))-1e-8))
        for dim in (0,1):
            for sign in (-1,1):
                i = np.argmax(sign*xyz[:,dim])
                self.assertGreater(sign*frames[i,dim,2],.085)

    def test_coverage_gate(self):
        with patch("core.aubo_atx.validate_profile"), patch("core.flange_auto._inspect") as motion:
            result = analyse(self.v,self.f,np.ones(10,int),np.ones(10,bool),{1},{},PROFILE,
                5.,Event(),lambda msg:None,product=np.eye(4),robot_base=np.eye(4),
                vertical_config=({},180.,300.),robot_name="robot1",view=VIEW,cavity_contour=True)
        self.assertIn("visit_count",result,result.get("reason"))
        self.assertGreater(len(result["contour_insets_mm"]),1)
        self.assertGreater(result["regions"]["Wall"]["missed"],0)
        self.assertFalse(result["executable"])
        motion.assert_not_called()

    def test_no_unnecessary_pass(self):
        result=dict(excess_samples=0,visit_count=np.ones(10),coverage_face_ids=np.arange(10))
        self.assertIsNone(next_inset(self.g,self.geometry,result,30,35))

    def test_single_contour_handoff_after_coverage(self):
        with patch("core.aubo_atx.validate_profile"), patch("core.big_hole.verify_coverage"), \
                patch("core.flange_auto._inspect") as motion:
            result = analyse(self.v,self.f,np.ones(10,int),np.ones(10,bool),{1},{},PROFILE,
                5.,Event(),lambda msg:None,product=np.eye(4),robot_base=np.eye(4),
                vertical_config=({},180.,300.),robot_name="robot1",view=VIEW,cavity_contour=True)
        motion.assert_called_once()
        route, = motion.call_args.args[1]
        self.assertTrue(route["fixed_roll"])
        self.assertTrue(route["spray_on"].all())
        self.assertEqual(result["contour_insets_mm"],[30.])

    def test_reject_concavity(self):
        a,b,i = self.g["rim"].pop(0)
        mid = .75*(a+b)/2+.25*self.g["center"]
        self.g["rim"][:0] = [(a,mid,i),(mid,b,i)]
        with self.assertRaisesRegex(ValueError,"Concave"):
            entrance(self.g)
