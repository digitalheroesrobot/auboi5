import unittest
from threading import Event
from unittest.mock import patch
import numpy as np
from core.big_hole import analyse
from test_cavity_selection import pocket, VIEW, PROFILE


def port():
    v,f,labels=pocket()
    # Rectangular tube with a through port and a complete outside shell.
    v=np.vstack([v,v[8:12]-[0,0,85]])
    sides=[]
    for i,j in [(0,1),(1,3),(3,2),(2,0)]:
        sides.extend([[8+i,8+j,12+i],[12+i,8+j,12+j],
                      [i,j,12+i],[j,12+j,12+i]])
    v[:,:2]*=[127/240,87/180]
    return v,np.vstack([f[2:],sides]),np.r_[labels[2:],np.full(len(sides),11)]


def run(v,f,labels,profile=PROFILE):
    return analyse(v,f,labels,np.ones(len(f),bool),{10},{},profile,5.,Event(),
        lambda msg:None,product=np.eye(4),robot_base=np.eye(4),
        vertical_config=({},180.,300.),robot_name="robot1",
        view=dict(VIEW,atx_open_orbit=True),cavity_contour=True)


@patch("core.aubo_atx.validate_profile")
class OpenOrbit(unittest.TestCase):
    def test_atx_port(self,_):
        v,f,labels=port()
        with patch("core.flange_auto._inspect") as inspect:
            report=run(v,f,labels)
        self.assertTrue(report.get("open_orbit"),report.get("reason"))
        inspect.assert_called_once()
        self.assertTrue(inspect.call_args.kwargs["cavity_surface"].open_orbit)
        self.assertTrue(inspect.call_args.args[1][0]["spray_on"].all())
        self.assertFalse(report["coverage_verified"])
        self.assertNotIn("at4",report)
        self.assertAlmostEqual(report["corner_radius_mm"],10.8)

    def test_blind_orbit_without_floor_analysis(self,_):
        v,f,labels=port()
        # Seal both ends of the bottom annulus with separate recessed and outer caps.
        v=np.vstack([v,v[:4]-[0,0,30]])
        caps=[[0,1,3],[0,3,2],[16,17,19],[16,19,18]]
        for i,j in [(0,1),(1,3),(3,2),(2,0)]:
            caps.extend([[12+i,12+j,16+i],[16+i,12+j,16+j]])
        f=np.vstack([f[:-16],np.array(f[-16:]).reshape(4,4,3)[:,:2].reshape(-1,3),caps])
        labels=np.r_[labels[:-8],np.full(len(caps),12)]
        with patch("core.cavity_selection.interior",side_effect=AssertionError), patch("core.flange_auto._inspect") as motion:
            report=run(v,f,labels)
        self.assertTrue(report.get("open_orbit"),report.get("reason"))
        motion.assert_called_once()
        axes=report["guide_axes"]
        np.testing.assert_allclose(-axes[:,2],np.cos(np.deg2rad(10)),atol=1e-6)
        points=report["guides"][0]
        hits=points-axes*(points[:,2:3]/axes[:,2:3])
        self.assertTrue(((hits[:,:2]>0)&(hits[:,:2]<[127,87])).all())
        self.assertTrue(motion.call_args.args[1][0]["spray_on"].all())

    def test_missing_triangle_preserves_simulation_replay(self,_):
        v,f,labels=port()
        with patch("core.flange_auto._inspect") as inspect:
            def simulated_pass(report,*args,**kwargs):
                report["at4"]={"mock":True}
            inspect.side_effect=simulated_pass
            result=run(v,f[:-1],labels[:-1])
        inspect.assert_called_once()
        self.assertFalse(result["preview_only"])
        self.assertIn("mesh_warning",result)
        self.assertEqual(result["tilt_deg"],10.)
        self.assertTrue(result["at4"]["mock"])
        self.assertNotIn("reason",result)
        self.assertFalse(result["executable"])
        self.assertEqual(inspect.call_args.kwargs["cavity_surface"].f6_mesh_warning,result["mesh_warning"])

    def test_open_mesh_still_checks_gun(self,_):
        v,f,labels=port()
        with patch("core.flange_auto._inspect") as inspect:
            result=run(v,f[:-1],labels[:-1],dict(PROFILE,gun_body_diameter_mm=120.,nozzle_length_mm=5.))
        inspect.assert_not_called()
        self.assertIn("clearance",result["reason"])

    def test_gun_contact_blocks(self,_):
        with patch("core.flange_auto._inspect") as inspect:
            result=run(*port(),profile=dict(PROFILE,gun_body_diameter_mm=120.,nozzle_length_mm=5.))
        inspect.assert_not_called()
        self.assertIn("clearance",result["reason"])


class ReplayRoundTrip(unittest.TestCase):
    def test_open_orbit_csv_joint_json_and_reimport(self):
        from test_f_replay import ReplayTest
        fixture=ReplayTest("test_roundtrip")
        fixture.setUp()
        fixture.path.update(hole_guide=True,nearest_cad_mm=np.full(5,30.))
        fixture.path.pop("spray_mm")
        self.assertEqual(fixture.export()[0]["validated_job"]["plan"]["status"],"F6_HOLE_SPLINE")
        fixture.test_roundtrip()
