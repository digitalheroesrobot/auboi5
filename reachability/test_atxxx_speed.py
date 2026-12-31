"""Product-relative AT4 speed checks for proposed ATXXX passes."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from core import atxxx_compensation as comp


class TouchupSpeed(TestCase):
    def setUp(self):
        self.station=dict(maximum=350.,rate=150.,windows=[(2.,4.)])
        self.stop=lambda:None

    def test_only_current_pass_is_rebuilt(self):
        attempts=[]
        def build(st,rows,tools,stop,admit):
            attempts.append(st["rate"])
            return dict(duration=7./st["rate"])
        with patch.object(comp,"_solve_at_rate",side_effect=build), \
             patch.object(comp,"_tcp_peak",side_effect=[353.,345.]):
            tr=comp._solve(self.station,[],[None],self.stop,lambda _:True)
        self.assertEqual(attempts[0],346.5)
        self.assertAlmostEqual(attempts[1],346.5**2/353.)
        self.assertGreater(tr["duration"],7./346.5)
        self.assertEqual(tr["peak_tcp_mm_s"],345.)
        self.assertEqual(self.station,dict(maximum=350.,rate=150.,windows=[(2.,4.)]))

    def test_lower_cap_and_no_longer_fits(self):
        with patch.object(comp,"_solve_at_rate",side_effect=[{},None]) as build, \
             patch.object(comp,"_tcp_peak",return_value=122.):
            tr=comp._solve(dict(self.station,maximum=120.),[],[None],self.stop)
        self.assertIsNone(tr)
        self.assertAlmostEqual(build.call_args_list[0].args[0]["rate"],118.8)
        self.assertLess(build.call_args_list[1].args[0]["rate"],118.8)

    def test_persistent_overspeed_does_not_escape(self):
        with patch.object(comp,"_solve_at_rate",return_value={}) as build, \
             patch.object(comp,"_tcp_peak",return_value=351.):
            self.assertIsNone(comp._solve(self.station,[],[None],self.stop))
        self.assertEqual(build.call_count,5)

    def test_relative_speed_uses_rotated_base_and_interior_samples(self):
        st=dict(motion=dict(workspace_conveyor_speed_mm_s=30.),
                base=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]]))
        t=np.array([0.,.009,.018])
        q=np.zeros((3,6))
        q[:,0]=t
        track=dict(points=np.c_[t*300,t*0,t*0],time=t+3.,joints_rad=q)
        def fk(model,positions,stop):
            jac=np.zeros((len(positions),3,6))
            jac[:,1,0]=.33
            jac[1,1,0]=.381
            return None,None,jac,None
        with patch("Compute_Backend.batch_fk_cpu",side_effect=fk):
            peak=comp._tcp_peak(track,st,None,self.stop)
        self.assertAlmostEqual(peak,351.)
