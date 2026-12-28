import unittest
from threading import Event
from unittest.mock import patch
import numpy as np
from core.big_hole import inspect, analyse
from core.cavity_contour import entrance, build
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

    def test_closed_planar_path(self):
        route = build(self.g,self.geometry,5,{1},lambda:None)
        self.assertTrue(route["spray_on"].all())
        length,pos,rotation = guide_curve([route],kind="big_hole")
        t = np.linspace(0,length,1201)
        xyz = pos(t)
        frames = rotation(t).as_matrix()
        np.testing.assert_allclose(xyz[:,2],-20,atol=1e-8)
        np.testing.assert_allclose(self.geometry[0],[120,90,0],atol=1e-8)
        self.assertAlmostEqual(length,4*sum(self.geometry[2])+2*np.pi*self.geometry[3])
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
        self.assertEqual(result["contour_insets_mm"],[30.])
        self.assertTrue(result["distance_or_incidence_failed"])
        self.assertGreater(result["regions"]["Wall"]["missed"],0)
        self.assertFalse(result["executable"])
        motion.assert_not_called()

    def test_rotated_entrance(self):
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler("xyz",[.5,.7,.4]).as_matrix()
        v = self.v@R.T+[8,12,-3]
        g = inspect(v,self.f,np.ones(10,bool),dict(direction=-R[:,2]),PROFILE)
        route = build(g,entrance(g),5,{1},lambda:None)
        points = (route["nozzle_mm"]-[8,12,-3])@R
        np.testing.assert_allclose(points.min(0),[30,30,-20],atol=1e-6)
        np.testing.assert_allclose(points.max(0),[210,150,-20],atol=1e-6)

    def test_single_contour_handoff_after_coverage(self):
        self.v[:4,2] = -20-50*np.cos(np.deg2rad(5))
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

    def test_shallow_cavity(self):
        with self.assertRaisesRegex(ValueError,"too shallow"):
            entrance(dict(self.g,depth=20.))

    def test_distance_failure_blocks_even_with_full_coverage(self):
        with patch("core.aubo_atx.validate_profile"), patch("core.big_hole.verify_coverage"), \
                patch("core.flange_auto._inspect") as motion:
            report = analyse(self.v,self.f,np.ones(10,int),np.ones(10,bool),{1},{},PROFILE,
                5.,Event(),lambda msg:None,product=np.eye(4),robot_base=np.eye(4),
                vertical_config=({},180.,300.),robot_name="robot1",view=VIEW,cavity_contour=True)
        motion.assert_not_called()
        self.assertIn("standoff",report["reason"])
        self.assertFalse(report["executable"])

    def test_sloping_floor_does_not_move_orbit(self):
        self.v[:4,2] -= [0,10,5,15]
        g = inspect(self.v,self.f,np.ones(10,bool),VIEW,PROFILE)
        route = build(g,entrance(g),5,{1},lambda:None)
        np.testing.assert_allclose(route["nozzle_mm"][:,2],-20,atol=1e-9)
