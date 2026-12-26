import unittest
import numpy as np
from core.aubo_replay_approach import approach_path, collision_samples, sample_approach, ApproachSchedule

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
