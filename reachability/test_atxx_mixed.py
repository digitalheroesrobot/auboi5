"""Offline ATXX placement, clock and six-axis preflight checks. No controller."""
from itertools import combinations, permutations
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
            for n in range(1,len(GROUP)+1):
                for kinds in combinations(GROUP,n):
                    with self.subTest(robot=name,methods=kinds):
                        for batch in auto.pack(dict.fromkeys(kinds,15.),dict.fromkeys(kinds,x),
                                               0.,5100.,30.,limits[0]):
                            self.assertEqual(set(batch),set(kinds))
                            self.assertEqual(tuple(batch),tuple(sorted(batch,key=batch.get)))
                            windows = sorted(batch.values())
                            self.assertTrue(all(a[1]<b[0] for a,b in zip(windows,windows[1:])))
                            try:
                                for k,bounds in batch.items():
                                    path,_ = auto.preflight(src,bounds,frame,base,motion,model,limits,
                                                           lambda:None,redistribute=k in ("hole",auto.SIDE),
                                                           speed_cap=350. if k==auto.SIDE else None)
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
        bank = {k:[item(k,x,x+10) for x in (0,40,100,200,300)] for k in GROUP}
        args = bank,30.,np.ones(6),set()
        expected = [r for r,p in atxx.schedules(*args) if p[-1]["method"]==auto.SIDE]
        self.assertTrue(expected)
        self.assertEqual(expected,[r for r,p in atxx.schedules(*args,side_last=True)])


class CandidateReuse(TestCase):
    def test_every_order_including_side_first_and_middle(self):
        for kinds in (("flange",auto.SIDE,"hole"),tuple(GROUP)):
            proposals=auto.pack(dict.fromkeys(kinds,20.),dict.fromkeys(kinds,200.),
                                0.,500.,30.,np.ones(6)*3)
            self.assertEqual({tuple(sorted(p,key=p.get)) for p in proposals},set(permutations(kinds)))

    def test_existing_alternative_can_complete_each_order(self):
        from test_atxx import item
        for order in permutations(("flange","hole",auto.SIDE)):
            bank={k:[item(k,i*60.,i*60.+40.)] for i,k in enumerate(order)}
            middle=order[1]
            saved=bank[middle][0]
            bank[middle].insert(0,item(middle,10.,130.))
            plans=atxx.schedules(bank,30.,np.ones(6),set(),added={saved["payload_id"]})
            self.assertEqual(len(plans),1)
            self.assertEqual(tuple(c["method"] for c in plans[0][1]),order)
            self.assertIs(plans[0][1][1],saved)

    def test_new_candidate_reused_before_next_wave(self):
        from test_atxx import item
        bank={auto.SIDE:[item(auto.SIDE,100,150)],"flange":[],"hole":[]}
        proposals=[{auto.SIDE:(100,150),"flange":(210,250),"hole":(270,310)},
                   {"hole":(0,40),auto.SIDE:(100,150),"flange":(210,250)}]
        stream=auto.reuse_batches(proposals,bank,set(bank),dict(flange=210,hole=270,visible_side=100))
        self.assertEqual(next(stream),dict(flange=(210,250),hole=(270,310)))
        bank["flange"].append(item("flange",210,250))
        self.assertEqual(next(stream),dict(hole=(0,40)))
        self.assertEqual(list(stream),[])

    def test_repair_between_saved_groups(self):
        from test_atxx import item
        bank={"flange":[item("flange",0,100)],"hole":[item("hole",400,500)],auto.SIDE:[]}
        proposals=list(auto.gap_repairs(bank,{auto.SIDE:100},{auto.SIDE:200},
                                         {auto.SIDE},0.,500.,30.,np.ones(6)*3))
        self.assertEqual(proposals,[(auto.SIDE,{"flange":(0,100),auto.SIDE:(200,300),"hole":(400,500)})])

    def test_side_redistribution_rechecks_dynamics_and_keeps_clock(self):
        t=np.linspace(0.,.2,41)
        src=dict(origin_x_mm=30*t,time_s=t,display_mm=np.c_[t*20,t*0,t*0],
                 world_quat_xyzw=np.tile([0.,0.,0.,1.],(len(t),1)))
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
        def branches(model,xyz,*args):
            q=np.zeros((len(xyz),6))
            return [(q,None)]
        def check(ok):
            return (None,dict(position_ok=True,dynamics_ok=ok,velocity_ratio=[.8 if ok else 1.2],
                              acceleration_ratio=[.5],margin_deg=[10]))
        with patch("Trajectory_Search.ranked",side_effect=branches), \
             patch("Trajectory_Search.spline_bounds",side_effect=[check(False),check(True)]) as bounds, \
             patch("Trajectory_Search.demand",return_value=np.r_[np.ones(20)*1.5,np.ones(21)]):
            path,n=auto.preflight(src,(200.,206.),np.eye(4),np.eye(4),motion,None,None,
                                  lambda:None,redistribute=True,refinements=4,speed_cap=50.)
        self.assertEqual((n,bounds.call_count),(1,2))
        np.testing.assert_allclose(path["origin_x_mm"][[0,-1]],[200,206])
        self.assertAlmostEqual(auto.mean_speed(path),20.)
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
