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
