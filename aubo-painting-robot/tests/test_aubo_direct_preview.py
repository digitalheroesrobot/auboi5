"""Display-only replay of already imported AT4/AT5 tracks."""
import ast
from pathlib import Path
import unittest
import numpy as np
from core.aubo_replay import PaintGroup,Track,preview_clock,preview_boundaries,preview_time,clock
from core.aubo_rviz import replay_pose
from core.aubo_replay_approach import approach_key,accept_prepared_approach

class DirectPreviewTests(unittest.TestCase):
    def track(self,station,start,end):
        q=np.zeros((2,6));q[0]=.1;q[1]=.2
        g=PaintGroup("a",np.array([0.,(end-start)/.03]),np.array([start,end]),q)
        return Track(station,Path(station+".csv"),(g,),.03)
    def test_configured_conveyor_position_and_three_distinct_paint_windows(self):
        tracks=[self.track("robot1",.115,.215),self.track("robot2",.175,.275),self.track("robot3",.245,.345)]
        origin,duration,speed=preview_clock(tracks,.015)
        self.assertAlmostEqual(origin,.015);self.assertAlmostEqual(duration,11.);self.assertAlmostEqual(speed,.03)
        boundaries=preview_boundaries(tracks,origin,duration,speed)
        elapsed=0.
        # Simulate a late renderer; it must show each start/end in order.
        visited=[]
        while elapsed<duration:
            next_time=preview_time(elapsed,duration,boundaries)
            self.assertGreater(next_time,elapsed)
            elapsed=next_time
            visited.append(origin+elapsed*speed)
        np.testing.assert_allclose(visited,[.115,.175,.215,.245,.275,.345],atol=1e-12)
        for track in tracks:
            q,state,spray=replay_pose(track,origin,np.zeros(6))
            self.assertFalse(spray)
            np.testing.assert_array_equal(q,track.groups[0].joints[0])
            self.assertTrue(replay_pose(track,track.start,np.zeros(6))[2])
            self.assertFalse(replay_pose(track,track.end,np.zeros(6))[2])
        self.assertAlmostEqual(clock(tracks)[0],.115) # original checked clock unchanged
    def test_rewind_if_configured_position_would_skip_paint(self):
        track=self.track("robot1",.115,.215)
        self.assertAlmostEqual(preview_clock([track],.3)[0],.115)
        self.assertEqual(preview_clock([],1.2),(1.2,0.,0.))
        self.assertEqual(preview_clock([track]),clock([track]))
        with self.assertRaises(ValueError):preview_clock([track],float("nan"))
    def test_at4_gap_holds_then_jumps_only_as_display(self):
        a=self.track("robot1",.1,.2)
        b=self.track("robot1",.3,.4)
        g=PaintGroup("b",b.groups[0].time,b.groups[0].world_x,b.groups[0].joints+.5)
        t=Track(a.station,a.path,a.groups+(g,),a.speed)
        q,state,spray=replay_pose(t,.25,np.zeros(6))
        np.testing.assert_array_equal(q,a.groups[0].joints[-1])
        self.assertIn("Transfer not validated",state);self.assertFalse(spray)
        np.testing.assert_array_equal(replay_pose(t,.3,np.zeros(6))[0],g.joints[0])
    def test_play_command_never_calls_preflight(self):
        # Protect the real worker's command dispatch from accidental
        # reintroduction of a blocking planner in the default Play branch.
        tree=ast.parse((Path(__file__).resolve().parents[2]/"reachability/Aubo_RViz_Replay.py").read_text(),feature_version=(3,10))
        def branch(action):
            return next(node for node in ast.walk(tree) if isinstance(node,ast.If)
                and isinstance(node.test,ast.BoolOp) and any(
                isinstance(v,ast.Compare) and isinstance(v.left,ast.Name) and v.left.id=="action"
                and isinstance(v.comparators[0],ast.Constant) and v.comparators[0].value==action
                for v in node.test.values))
        def calls(node):
            return {n.func.id for stmt in node.body for n in ast.walk(stmt)
                    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
        self.assertNotIn("start_planner",calls(branch("play")))
        self.assertIn("start_planner",calls(branch("check_play")))
        # Only preparation may call the approach worker. Never on Play.
        load_branch=next(node for node in ast.walk(tree) if isinstance(node,ast.If)
            and isinstance(node.test,ast.Compare) and isinstance(node.test.left,ast.Name)
            and node.test.left.id=="action" and isinstance(node.test.ops[0],ast.In))
        self.assertIn("queue_preparation",calls(load_branch))

    def test_cached_approach_is_bound_to_exact_start_tracks_and_product_x(self):
        t=self.track("robot1",.115,.215);tracks={"robot1":t}
        starts={s:np.zeros(6) for s in ("robot1","robot2","robot3")}
        key=approach_key(tracks,starts,.015)
        self.assertEqual(key,approach_key(tracks,{s:q.copy() for s,q in starts.items()},.015))
        self.assertNotEqual(key,approach_key(tracks,starts,.02))
        moved={**starts,"robot2":np.ones(6)*.01}
        self.assertNotEqual(key,approach_key(tracks,moved,.015))
        added={**tracks,"robot2":self.track("robot2",.15,.25)}
        self.assertNotEqual(key,approach_key(added,starts,.015))

    def test_approach_only_result_requires_sampled_approach_not_at4_recheck(self):
        import copy
        starts={s:[0.]*6 for s in ("robot1","robot2","robot3")}
        goal=[.1]*6
        req=dict(request_id="new",scope="approach_only",starts=starts,goals={"robot1":goal})
        result=dict(request_id="new",scope="approach_only",approach_sampled_collision_passed=True,
            combined_sampled_collision_passed=False,sample_times=None,
            plans={"robot1":dict(times=[0.,1.],joints=[starts["robot1"],goal])})
        schedule=accept_prepared_approach(result,req)
        self.assertEqual(schedule.duration,1.)
        np.testing.assert_allclose(schedule.sample(1.)["robot1"],goal)
        for bad in (dict(result,request_id="old"),dict(result,approach_sampled_collision_passed=False),
                    dict(result,plans={})):
            with self.assertRaises(ValueError):accept_prepared_approach(bad,req)
        bad=copy.deepcopy(result);bad["plans"]["robot1"]["joints"][-1]=[.2]*6
        with self.assertRaisesRegex(ValueError,"endpoint"):accept_prepared_approach(bad,req)
        with self.assertRaisesRegex(ValueError,"synchronized"):
            accept_prepared_approach(dict(result,scope="combined"),dict(req,scope="combined"))

    def test_worker_combined_trajectory_check_only_in_explicit_scope(self):
        tree=ast.parse((Path(__file__).resolve().parents[2]/"reachability/Aubo_Replay_Approach.py").read_text(),feature_version=(3,10))
        combined=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=="combined")
        def calls(nodes):
            return [n for statement in nodes for n in ast.walk(statement)
                    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="synchronized_samples"]
        self.assertEqual(len(calls(combined.body)),1)
        self.assertEqual(len(calls(combined.orelse)),0)
        self.assertEqual(len(calls(tree.body)),1)
