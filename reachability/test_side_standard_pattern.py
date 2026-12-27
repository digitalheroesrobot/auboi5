"""Station-fixed repeating patterns: geometry, timing, and no executable export."""
import threading
import unittest
import numpy as np
from core.side_standard_pattern import cycle, standardize
from core.standard_target_preview import build_standard_target_preview
from core.visible_side_conveyor import config
from core.fast_paint_coverage import VTKSurface
from test_visible_side import panel, VIEW
from test_standard_special_patterns import PROFILE
from test_visible_side_conveyor import MOTION, BOUNDS

class StandardPatternTests(unittest.TestCase):
    def test_closed_regular_raster_and_round_turns(self):
        e=np.eye(3)
        xyz,paint,starts,controls=cycle(e[2],e[0],-e[1],50.,0.,100.,[0.,20.,40.,60.],.4)
        np.testing.assert_array_equal(xyz[0],xyz[-1])
        np.testing.assert_allclose(xyz[:,1],-50.)
        for j,a in enumerate(starts):
            end=np.flatnonzero(~paint[a+1:])[0]+a
            self.assertAlmostEqual(abs(xyz[end,2]-xyz[a,2]),100.)
            self.assertAlmostEqual(xyz[end,0],j*20.)
            self.assertEqual(np.sign(xyz[end,2]-xyz[a,2]),(-1)**j)
        ds=np.diff(xyz,axis=0)
        tangents=ds/np.linalg.norm(ds,axis=1)[:,None]
        self.assertGreater(np.min(np.sum(tangents[1:]*tangents[:-1],axis=1)),.99)
        self.assertGreater(tangents[0]@tangents[-1],.99)

    def test_both_modes_conveyor_scope_and_preservation(self):
        v,f=panel();l=np.ones(len(f),int);cfg=config(np.eye(4),MOTION,BOUNDS)
        r=build_standard_target_preview(v,f,l,l>0,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,side_conveyor=cfg,
            connect_side_paths=True,standard_side_pattern="vertical")
        regional=r["side_connected_path"]
        saved=regional["nozzle_mm"].copy()
        original=r["coverage_surface_mm"].copy()
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        vertical=r["standard_side_pattern"]
        horizontal=standardize(r,regional,v,f,l,[1],VIEW,cfg,surface,PROFILE,5.,threading.Event(),mode="horizontal")
        for q in (vertical,horizontal):
            self.assertFalse(q["executable"])
            self.assertEqual(q["mechanical_invalid_count"],0)
            self.assertAlmostEqual(q["sampled_swept_coverage_percent"],100.,delta=.2)
            np.testing.assert_array_equal(q["nozzle_mm"][0],q["nozzle_mm"][-1])
            self.assertTrue(np.all(np.diff(q["clock_s"])>0))
            self.assertAlmostEqual(q["cycle_travel_mm"],q["cycle_time_s"]*cfg["conveyor_mm_s"])
            self.assertAlmostEqual(q["vertical_extent_mm"],np.ptp(original[:,2]))
            self.assertEqual(len(q["coverage_witness_passed"]),len(original))
            np.testing.assert_allclose(q["pass_station_mm"]-q["pass_product_local_mm"],
                q["pass_conveyor_offset_mm"][:,None]*np.asarray(cfg["axis"])[None,:])
            self.assertFalse(np.any(q["pass_spray_on"]&~q["pass_mechanical_valid"]))
        self.assertLessEqual(vertical["station_x_span_mm"],cfg["corridor_mm"]+1e-8)
        self.assertAlmostEqual(horizontal["stroke_extent_mm"],np.ptp(original[:,0]))
        np.testing.assert_array_equal(original,r["coverage_surface_mm"])
        np.testing.assert_array_equal(saved,regional["nozzle_mm"])
        # Conveyor speed changes the required recurrence, not the station geometry.
        faster=standardize(r,regional,v,f,l,[1],VIEW,dict(cfg,conveyor_mm_s=cfg["conveyor_mm_s"]*2),
                           surface,PROFILE,5.,threading.Event())
        np.testing.assert_allclose(faster["nozzle_mm"],vertical["nozzle_mm"])
        self.assertAlmostEqual(faster["required_vertical_speed_mm_s"],2*vertical["required_vertical_speed_mm_s"])

    def test_unavailable_and_cancelled_remain_non_executable(self):
        out=standardize({}, {}, None,None,None,None,None,None,None,None,None,threading.Event())
        self.assertFalse(out["executable"])
        self.assertEqual(out["status"],"STANDARD_PATTERN_UNAVAILABLE")
