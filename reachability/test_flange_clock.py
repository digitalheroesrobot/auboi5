import unittest
import numpy as np
from Flange_Clock import flange_rows, propose_clock


class FlangeClockTests(unittest.TestCase):
    def test_provenance(self):
        from core.trajectory_4 import at4_source_records
        rows=[dict(_atx_special_kind="flange",_atx_calculated_speed=True,
                   surface_point_source="PICKED_SURFACE" if i%2 else "CIRCULAR_VOID_PLANE")
              for i in range(206)]
        self.assertTrue(flange_rows(at4_source_records(rows)))
        for change in (dict(_hole_route=True),dict(_atx_special_kind="flange_side"),
                       dict(_atx_side_source_group=4),dict(_atx_calculated_speed=False),
                       dict(spray_on=False),dict(surface_point_source="INTERNAL_BORE_SURFACE")):
            self.assertFalse(flange_rows([dict(rows[0],**change)]+rows[1:]))

    def test_clock_preserves_all_knots_and_window(self):
        t=np.linspace(0.,2*np.pi,206)
        xyz=.08*np.c_[np.sin(t),np.cos(t),np.zeros_like(t)]
        q=np.c_[xyz, .4*np.sin(t), .6*np.cos(t), np.zeros_like(t)]
        dt=propose_clock(q,xyz,np.full(6,2.5),np.full(6,3.),10/3,.35,lambda:None)
        self.assertEqual(len(dt),206)
        self.assertEqual(dt[0],0.)
        self.assertAlmostEqual(dt[-1],10/3)
        self.assertTrue(np.all(np.diff(dt)>0))
        self.assertGreater(np.diff(dt)[0],np.median(np.diff(dt)))
        xyz[1]=xyz[0]
        self.assertIsNone(propose_clock(q,xyz,np.ones(6),np.ones(6),10/3,.35,lambda:None))

    def test_offset_tool_preserves_different_face_paths(self):
        from test_d1_vertical import fixture
        from scipy.spatial.transform import Rotation
        from Flange_Clock import (fixed_axis_candidates,propose_profile,
                                  retime_profile)
        from Compute_Backend import batch_fk_cpu
        model=fixture()
        model.chain[-1]=(np.array([.2,0.,.15]),Rotation.from_euler("y",90,degrees=True).as_matrix(),None,None)
        seed=np.array([.3,1.1,-1.2,-.5,.9,1.2])
        p,r,*_=model.fk(seed)
        for n,radius,window in [(51,.012,2.),(89,.025,4.)]:
            with self.subTest(n=n):
                u=np.linspace(0.,2*np.pi,n)
                xyz=p+radius*(np.cos(u[:,None])*r[:,0]+np.sin(u[:,None])*r[:,1])
                source=np.c_[xyz,np.tile(Rotation.from_matrix(r).as_quat(),(n,1))]
                def candidates(seconds,roll):
                    return fixed_axis_candidates(model,source,np.tile(seed,(n,1)),
                        np.full(6,2.),np.full(6,3.),seconds,.35,roll,lambda:None)
                q,poses,t=next(candidates(window,0.))
                actual,frames,*_=batch_fk_cpu(model,q)
                np.testing.assert_allclose(actual,xyz,atol=1e-8,rtol=0)
                np.testing.assert_allclose(frames,Rotation.from_quat(source[:,3:]).as_matrix(),atol=1e-7)
                self.assertAlmostEqual(t[-1],window)
                self.assertTrue(np.all(np.diff(t)>0))
                from Painting_Timing import (retime_exterior_window,validate_paint_geometry,
                                             validation_samples,PlanRejected)
                from unittest.mock import patch
                def certify(plan):
                    validate_paint_geometry(plan,model,poses,list(validation_samples(plan)))
                with patch("Painting_Timing.joint_count",return_value=6):
                    def retime(seconds):
                        return retime_exterior_window(q,model,np.full(6,2.),np.full(6,3.),
                            paint_speed=2*np.pi*radius/window,window=seconds,maximum_speed=.35,
                            preferred_clock=t,geometry_check=certify)
                    plan=retime(window)
                    self.assertEqual(len(plan["side_source_times_s"]),n)
                    self.assertAlmostEqual(plan["duration"],window)
                    with self.assertRaises(PlanRejected):
                        retime(.01)

                    # The flange-specific profile keeps the exact joint path
                    # and source knots while redistributing time under live limits.
                    profile=propose_profile(q,actual,np.full(6,2.),np.full(6,3.),
                                            window,.35,lambda:None)
                    self.assertIsNotNone(profile)
                    self.assertLessEqual(profile["peak_joint_acceleration_ratio"],1.+1e-6)
                    self.assertIsNone(propose_profile(q,actual,np.full(6,2.),np.full(6,3.),
                                                      .01,.35,lambda:None))
                    flange_plan=retime_profile(q,model,np.full(6,2.),np.full(6,3.),
                        paint_speed=2*np.pi*radius/window,window=window,maximum_speed=.35,
                        geometry_check=certify,profile=profile)
                    self.assertEqual(len(flange_plan["side_source_times_s"]),n)
                    self.assertAlmostEqual(flange_plan["duration"],window)
                    np.testing.assert_allclose(
                        flange_plan["spline"](flange_plan["_flange_source_times_s"]),
                        q,atol=1e-8,rtol=0.)
                source[2,:3]=source[1,:3]
                self.assertEqual(list(candidates(window,90.)),[])

    def test_offset_tool_does_not_flatten_different_spray_axes(self):
        from test_d1_vertical import fixture
        from Flange_Clock import fixed_axis_candidates
        source=np.tile([.2,.3,.4,0.,0.,0.,1.],(5,1))
        source[:,0]+=np.arange(5)*.01
        source[2,3]=.1
        self.assertEqual(list(fixed_axis_candidates(fixture(),source,np.zeros((5,6)),
            np.ones(6),np.ones(6),4.,.35,180.,lambda:None)),[])
