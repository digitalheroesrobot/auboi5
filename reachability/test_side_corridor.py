"""Offline tests for the final Side fallback. No simulation certificates."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from core.side_corridor import placements, candidates, rolls, screened
from core.side_motion import conveyor
from core.side_trajectory import trajectory
from core.side_wall import WallScreen
from test_side_plans import robot
from test_d1_vertical import fixture


class CorridorTests(TestCase):
    def setUp(self):
        self.model = fixture()
        pos, mat, *_ = self.model.fk(np.array([.2,-.6,.8,.3,1.1,.7]))
        p = 1000*pos
        self.base = np.eye(4)
        self.base[0,3] = .45
        self.vertical = dict(rows=[dict(left=0., xmax=0.)], base_rotation=np.eye(3))
        row = dict(seconds=1., y=p[1], low=p[2], high=p[2]+5.,
                   quat=Rotation.from_matrix(mat).as_quat().tolist(), axis=mat[:,2].tolist())
        items = [dict(section=row, offset_x=p[0]+i*5, start_s=i*2., end_s=i*2.+1.,
                      transfer_s=float(i), up=i==0) for i in range(2)]
        self.plan = dict(reference_s=(0.,100.), seconds=3., relative_speed=0.,
                         percent=92., schedule=items, world_x0=0.)
        self.stop = lambda: None
        self.walls = WallScreen(robot('<sphere radius=".04"/>'), None, np.eye(4))
        self.ctx = (self.vertical, 10., np.eye(4), self.base, self.model,
                    np.ones((2,6))*3., 350., self.walls, self.stop)

    def test_preserves_strokes_and_solves_dense_moving_ik(self):
        original = deepcopy(self.plan)
        def clear(q, x):
            self.assertTrue(np.all(np.diff(x) >= 0))
            return np.ones(len(q), bool)
        plan, path = next(candidates(self.plan, self.ctx, clear, self.stop_log))
        self.assertEqual(original, self.plan)
        for a,b in zip(plan["schedule"], original["schedule"]):
            for key in ("axis","low","high","y"):
                self.assertEqual(a["section"][key], b["section"][key])
            self.assertEqual(a["offset_x"], b["offset_x"])
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
        self.assertNotIn("passed", path)
        self.assertEqual(path["_atx_joints"].shape, (len(path["time_s"]),6))
        conveyor(path, np.eye(4), dict(workspace_x_min_m=0., workspace_x_max_m=1.,
                                      workspace_conveyor_speed_mm_s=10.))
        nominal = trajectory(self.vertical, plan, 10., np.eye(4), self.stop)
        np.testing.assert_allclose(path["display_mm"], nominal["display_mm"])
        axis = lambda p: Rotation.from_quat(p["world_quat_xyzw"]).as_matrix()[:,:,2]
        np.testing.assert_allclose(axis(path), axis(nominal), atol=1e-10)

    @staticmethod
    def stop_log(_):
        pass

    def test_locked_geometry_and_window(self):
        for update in (dict(relative_speed=1.), dict(reference_s=(0.,1.)), dict(turn_strength=.2)):
            self.assertFalse(list(placements(dict(self.plan, **update), self.vertical, self.base, 10.)))

    def test_blocked_probes_cannot_be_used_for_motion(self):
        trial = next(placements(self.plan, self.vertical, self.base, 10.))
        path = trajectory(self.vertical, trial, 10., np.eye(4), self.stop)
        blocked = lambda q,x: np.zeros(len(q), bool)
        self.assertFalse(list(rolls(path, trial, self.model, self.base, self.walls, blocked, self.stop)))
        path.update(_atx_joints=np.zeros((len(path["time_s"]),6)), roll_family=0)
        with patch("core.side_corridor.solve", return_value=None) as retry:
            self.assertFalse(list(screened((trial, path, np.zeros(len(path["time_s"]))), blocked, self.ctx)))
            self.assertTrue(retry.called)

    def test_batch_wall_gaps_match_individual_samples(self):
        poses = np.zeros((12,6))
        poses[:,0] = np.linspace(-2.,2.,len(poses))
        gaps = self.walls.margins(poses, self.stop)
        np.testing.assert_allclose(gaps, [self.walls.margin(q[None],self.stop) for q in poses])
        self.assertAlmostEqual(gaps.min(), self.walls.margin(poses,self.stop))
