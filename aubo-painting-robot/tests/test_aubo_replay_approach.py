import unittest
import numpy as np
from core.aubo_replay_approach import approach_path, smooth_approach, collision_samples, sample_approach, ApproachSchedule, restore_movegroup_path, MOVEGROUP_TRIALS

class ApproachTests(unittest.TestCase):
    def test_exact_endpoints_and_dense_samples(self):
        start=np.zeros(6);mid=np.full(6,.2);goal=np.full(6,.4)
        limits=[dict(max_velocity=3.,max_acceleration=3.) for _ in range(6)]
        plan=approach_path([start,mid,goal],start,goal,limits)
        np.testing.assert_array_equal(sample_approach(plan,0),start)
        np.testing.assert_array_equal(sample_approach(plan,plan["times"][-1]),goal)
        samples=collision_samples(plan)
        np.testing.assert_array_equal(samples[0],start)
        np.testing.assert_array_equal(samples[-1],goal)
        self.assertLessEqual(np.max(np.abs(np.diff(samples,axis=0))),np.deg2rad(.25))
        with self.assertRaisesRegex(ValueError,"endpoint mismatch"):
            approach_path([start,mid],start,goal,limits)

    def test_serial_pre_roll_and_unloaded_robot_hold(self):
        start=np.zeros(6);goal=np.full(6,.2)
        plan=dict(times=[0.,2.],joints=[start.tolist(),goal.tolist()])
        starts={s:start for s in ("robot1","robot2","robot3")}
        schedule=ApproachSchedule(dict(robot1=plan,robot2=plan),starts)
        self.assertEqual(schedule.duration,4.)
        np.testing.assert_allclose(schedule.sample(1.)["robot1"],goal/2)
        np.testing.assert_array_equal(schedule.sample(1.)["robot2"],start)
        np.testing.assert_array_equal(schedule.sample(3.)["robot1"],goal)
        np.testing.assert_allclose(schedule.sample(3.)["robot2"],goal/2)
        np.testing.assert_array_equal(schedule.sample(4.)["robot3"],start)


    def test_continuous_retime_fast_with_dense_movegroup_knots(self):
        start=np.zeros(6);goal=np.array([1.,-.6,.4,0.,.2,0.])
        q=np.linspace(start,goal,101)
        limits=[dict(max_velocity=3.,max_acceleration=3.) for _ in range(6)]
        bounds=np.tile([-3.,3.],(6,1))
        slow=approach_path(q,start,goal,limits)
        plan=smooth_approach(q,start,goal,limits,bounds)
        self.assertLess(plan["times"][-1],slow["times"][-1]/3)
        c=np.asarray(plan["controls"]);dt=np.diff(plan["times"])
        dv=3*np.diff(c,axis=1)/dt[:,None,None]
        da=2*np.diff(dv,axis=1)/dt[:,None,None]
        self.assertLessEqual(np.abs(dv).max(),3.)
        self.assertLessEqual(np.abs(da).max(),3.)
        np.testing.assert_allclose(dv[:-1,-1],dv[1:,0],atol=1e-9)
        np.testing.assert_allclose(dv[0,0],0,atol=1e-12)
        np.testing.assert_allclose(dv[-1,-1],0,atol=1e-12)
        samples=collision_samples(plan)
        self.assertLessEqual(np.max(np.abs(np.diff(samples,axis=0))),np.deg2rad(.25))
        np.testing.assert_array_equal(sample_approach(plan,0),start)
        np.testing.assert_array_equal(sample_approach(plan,plan["times"][-1]),goal)

    def test_native_velocity_hull_and_position_overshoot_rejection(self):
        q=np.zeros((3,6));q[1,0]=.5;q[2,0]=1.
        v=np.zeros_like(q);v[1,0]=.8
        limits=[dict(max_velocity=2.,max_acceleration=4.) for _ in range(6)]
        bounds=np.tile([-2.,2.],(6,1))
        plan=smooth_approach(q,q[0],q[-1],limits,bounds,times=[0,1,2],velocities=v)
        np.testing.assert_allclose(sample_approach(plan,plan["times"][1]),q[1])
        v[1,0]=40.
        with self.assertRaisesRegex(ValueError,"position hull"):
            smooth_approach(q,q[0],q[-1],limits,bounds,times=[0,1,2],velocities=v)

    def test_explicit_certified_order_is_used_for_playback(self):
        start=np.zeros(6);goal=np.full(6,.2)
        plan=dict(times=[0.,2.],joints=[start.tolist(),goal.tolist()])
        starts={s:start for s in ("robot1","robot2","robot3")}
        plans=dict(robot1=plan,robot2=plan)
        schedule=ApproachSchedule(plans,starts,["robot2","robot1"])
        np.testing.assert_allclose(schedule.sample(1.)["robot2"],goal/2)
        np.testing.assert_array_equal(schedule.sample(1.)["robot1"],start)
        np.testing.assert_allclose(schedule.sample(3.)["robot1"],goal/2)
        with self.assertRaisesRegex(ValueError,"order"):
            ApproachSchedule(plans,starts,["robot2","robot2"])


    def test_recovery_preserves_exact_csv_goal_and_samples_connector(self):
        start=np.zeros(6);mid=np.full(6,.2);goal=np.full(6,.4)
        near=goal.copy();near[2]-=.004
        q,native=restore_movegroup_path([start,mid,near],start,goal,tolerance=.005)
        self.assertFalse(native)
        np.testing.assert_array_equal(q[-2],near)
        np.testing.assert_array_equal(q[-1],goal)
        limits=[dict(max_velocity=3.,max_acceleration=3.) for _ in range(6)]
        samples=collision_samples(approach_path(q,start,goal,limits))
        np.testing.assert_array_equal(samples[-1],goal)
        self.assertTrue(np.any(np.all(samples==near,axis=1)))

    def test_reverse_recovery_restores_both_exact_endpoints(self):
        start=np.zeros(6);goal=np.full(6,.4);near=start.copy();near[2]=.001
        q,native=restore_movegroup_path([goal,np.full(6,.2),near],
                                       start,goal,reverse=True,tolerance=.002)
        self.assertFalse(native)
        np.testing.assert_array_equal(q[0],start)
        np.testing.assert_array_equal(q[1],near)
        np.testing.assert_array_equal(q[-1],goal)

    def test_recovery_never_accepts_outside_goal_or_altered_start(self):
        start=np.zeros(6);goal=np.full(6,.4)
        with self.assertRaisesRegex(ValueError,"outside search tolerance"):
            restore_movegroup_path([start,goal+.006],start,goal,tolerance=.005)
        with self.assertRaisesRegex(ValueError,"start mismatch"):
            restore_movegroup_path([start+.001,goal],start,goal,tolerance=.005)
        with self.assertRaisesRegex(ValueError,"no motion"):
            restore_movegroup_path([start],start,start+.001,tolerance=.005)
        q,native=restore_movegroup_path([start,goal],start,goal)
        self.assertTrue(native)
        np.testing.assert_array_equal(q[-1],goal)

    def test_trials_prioritize_exact_and_cover_both_directions(self):
        self.assertEqual(MOVEGROUP_TRIALS[0][1:3],(False,1e-5))
        self.assertEqual({(r,t) for _,r,t,*_ in MOVEGROUP_TRIALS},
                         {(r,t) for r in (False,True) for t in (1e-5,.002,.005)})
        self.assertLessEqual(sum(x[-1] for x in MOVEGROUP_TRIALS),25.)
