import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from ATX_Pose_Feasibility import _analytic_fast_pass,_fast_batch
from core.atx_route_draft import rank_group

class WallScreenTests(unittest.TestCase):
    def test_analytic_tries_alternative_wall_clear_branch(self):
        model=SimpleNamespace(lower=np.full(6,-3.),upper=np.full(6,3.),center=np.zeros(6))
        model.fk=lambda q:(np.zeros(3),np.eye(3),None,None)
        bad=np.zeros(6);good=np.array([0.,0.,1.,0.,0.,0.])
        checked=[]
        scene=SimpleNamespace(waypoint_wall_clear=lambda q:q[2]>.5,
                              valid_many=lambda qs:checked.extend(qs) or [True]*len(qs))
        with patch("Compute_Backend._native_chain",return_value=True),patch("Aubo_Axial_Analytic.dimensions",return_value=object()),patch("Aubo_Axial_Analytic.axial_branches",return_value=[bad,good]):
            result=_analytic_fast_pass(model,[(np.zeros(3),np.eye(3),[bad])],scene,lambda:None)
        self.assertEqual(result[0]["joints_rad"],good.tolist())
        self.assertEqual(checked,[good.tolist()])
    def test_numerical_wall_collision_does_not_call_live(self):
        model=SimpleNamespace(lower=np.full(6,-3.),upper=np.full(6,3.),center=np.zeros(6))
        model.fk=lambda q:(np.zeros(3),np.eye(3),None,None)
        calls=[]
        scene=SimpleNamespace(waypoint_wall_clear=lambda q:False,valid_many=lambda qs:calls.extend(qs))
        out=_fast_batch(model,[(np.zeros(3),np.eye(3),[np.zeros(6)])],scene,None,1,lambda:None,initial_accepted=[None])
        self.assertEqual(out,[None]);self.assertEqual(calls,[])
    def test_ranked_route_retries_not_drops_rows(self):
        group=dict(group=1,pose_count=2,strokes=[dict(length_mm=100.,points=[dict(atx_pose_ids=[0]),dict(atx_pose_ids=[1])])],windows=[(.1,.2),(.3,.4)])
        def wall(candidate):
            if candidate["start_x_m"]<.2:raise ValueError("back wall")
            return True
        result=rank_group([group],{},1,.1,20,350,wall_check=wall)
        self.assertEqual(result["start_x_m"],.3)
        self.assertEqual(result["covered_pose_ids"],[0,1])
        with self.assertRaisesRegex(ValueError,"No wall-clear"):
            rank_group([group],{},1,.1,20,350,wall_check=lambda c:(_ for _ in ()).throw(ValueError("wall")))
