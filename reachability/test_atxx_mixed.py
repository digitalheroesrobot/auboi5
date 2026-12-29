"""Offline ATXX placement, clock and six-axis preflight checks. No controller."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from threading import Event

import numpy as np
from scipy.spatial.transform import Rotation

from core import atxx, atxx_auto as auto, f6_cell
from core.f6_groups import GROUP
from core.aubo_workplace import station_matrix
from test_d1_vertical import fixture


class MixedPlacement(TestCase):
    def test_all_subsets_on_three_stations(self):
        # Synthetic F6 knots, with the same product path for all methods to
        # force an initial overlap. Solve actual IK and spline bounds again.
        model = fixture()
        model.chain[-1] = (np.array([.2,0,.145]), Rotation.from_euler("y",90,degrees=True).as_matrix(), None, None)
        limits = np.array([[2.5]*6,[3.]*6])
        t = np.linspace(0.,.5,61)
        q = np.array([.3,1.1,-1.2,-.5,.9,1.2]) + .02*t[:,None]
        xyz,rot = map(np.array,zip(*(model.fk(row)[:2] for row in q)))
        motion = dict(workspace_x_min_m=0., workspace_x_max_m=5.1, workspace_conveyor_speed_mm_s=30.)
        for name,position in (("robot1",[.94,.655,.8]),("robot2",[.395,-.5,.5]),("robot3",[1.7,-.55,.8])):
            base = station_matrix(dict(position=position,rpy_deg=[0.,0.,180. if position[1]<0 else 0.]))
            frame = np.eye(4)
            frame[0,3] = position[0]
            x = 1000*position[0]
            display = 1000*(xyz@base[:3,:3].T+base[:3,3])
            display[:,0] -= t*30
            src = dict(time_s=t,origin_x_mm=x+30*t,display_mm=display,
                       world_quat_xyzw=Rotation.from_matrix(base[:3,:3]@rot).as_quat())
            for n in range(1,5):
                for kinds in combinations(GROUP,n):
                    with self.subTest(robot=name,methods=kinds):
                        for batch in auto.pack(dict.fromkeys(kinds,15.),dict.fromkeys(kinds,x),
                                               0.,5100.,30.,limits[0]):
                            self.assertEqual(set(batch),set(kinds))
                            if auto.SIDE in batch:
                                self.assertEqual(max(batch,key=batch.get),auto.SIDE)
                            windows = sorted(batch.values())
                            self.assertTrue(all(a[1]<b[0] for a,b in zip(windows,windows[1:])))
                            try:
                                for k,bounds in batch.items():
                                    path,_ = auto.preflight(src,bounds,frame,base,motion,model,limits,
                                                           lambda:None,redistribute=k=="hole")
                                    self.assertFalse(path["executable"])
                                    np.testing.assert_allclose(path["origin_x_mm"][[0,-1]],bounds)
                            except ValueError:
                                continue
                            break
                        else:
                            self.fail("No feasible synthetic schedule")

    def test_oversized_job_never_compresses_clocks(self):
        widths = dict(hole=80.,large_opening=20.)
        self.assertFalse(list(auto.pack(widths,widths,0.,100.,30.,np.ones(6))))

    def test_opening_uses_specialized_solver_once(self):
        motion = dict(workspace_x_min_m=0., workspace_x_max_m=1., workspace_conveyor_speed_mm_s=30.)
        ctx = dict(product=np.eye(4),vertical_config=(motion,100.,250.))
        kind = "large_opening"
        path = dict(time_s=[0,.01],origin_x_mm=[0,.3],world_mm=[[0,0,0],[1.3,0,0]],
                    display_mm=[[0,0,0],[1,0,0]],world_quat_xyzw=[[0,0,0,1]]*2,spray_on=[True]*2)
        def compute(ctx,robot,job,root,event,progress,*,capture):
            return {"key":"orbit"},capture(dict(trajectory=path))
        inputs = ctx,"robot3",None,{kind:({27},{})}
        with TemporaryDirectory() as tmp, patch.object(auto.station,"_inputs",inputs,create=True), \
                patch.object(f6_cell,"_event",Event(),create=True), \
                patch.object(auto.checks,"opening_candidate",side_effect=compute) as solve, \
                patch.object(auto.checks,"candidate") as replay:
            auto.original("orbit",kind,(0.,1000.),Path(tmp))
            solve.assert_called_once()
            self.assertEqual(replay.call_args.kwargs["record"]["key"],"orbit")
            self.assertNotIn("joints_rad",auto.source(Path(tmp),kind))

    def test_side_last_pruning_matches_post_filter(self):
        from test_atxx import item
        bank = {k:[item(k,x,x+10) for x in (0,40,100,200)] for k in GROUP}
        args = bank,30.,np.ones(6),set()
        expected = [r for r,p in atxx.schedules(*args) if p[-1]["method"]==auto.SIDE]
        self.assertTrue(expected)
        self.assertEqual(expected,[r for r,p in atxx.schedules(*args,side_last=True)])
