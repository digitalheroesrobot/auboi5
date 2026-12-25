"""Six-axis knot cleanup and additional IK hypotheses, without ROS."""
import json, os, unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from Aubo_Kinematics import prune_numerical_knots, nullspace_seeds, posture_penalty, predictive_solution
from Painting_Timing import clean_positions


class Model:
    lower=np.full(6,-2.)
    upper=np.full(6,2.)
    def fk(self,q):
        return np.asarray(q[:3]),Rotation.from_rotvec(q[3:]).as_matrix(),np.eye(3,6),np.eye(3,6,k=3)
    def solve(self,p,r,seed):return (np.asarray(seed),0.,0.,0.)


class AuboKinematicsTests(unittest.TestCase):
    def test_endpoint_preserved_for_numerical_duplicate(self):
        q=np.zeros((4,6));q[1,0]=.01;q[2,0]=.02;q[3,0]=.02+8e-9
        actual=prune_numerical_knots(q,Model())
        np.testing.assert_array_equal(actual,q[[0,1,3]])

    def test_real_rotation_is_not_removed(self):
        q=np.zeros((3,6));q[1,0]=.01;q[2]=q[1];q[2,5]=.01
        np.testing.assert_array_equal(prune_numerical_knots(q,Model()),q)

    def test_aubo_only_cleanup_and_all_stations(self):
        q=np.zeros((4,6));q[1,0]=.01;q[2,0]=.02;q[3,0]=.02+8e-9
        context=dict(joints=[f"j{i}" for i in range(6)],base="base",tip="sprayer_tcp",group="arm",sha256="0"*64)
        for station in ("robot1","robot2","robot3"):
            with patch.dict(os.environ,{"AUBO_ANALYSIS_STATION":station,"AUBO_MOTION_CONTEXT":json.dumps(context),
                                         "ROS_DOMAIN_ID":"85","ROS_LOCALHOST_ONLY":"1"}):
                np.testing.assert_array_equal(clean_positions(q,Model()),q[[0,1,3]])
        with patch.dict(os.environ,{"AUBO_ANALYSIS_STATION":""}):
            seven=np.column_stack((q,np.zeros(len(q))))
            np.testing.assert_array_equal(clean_positions(seven,Model()),seven)

    def test_null_seed_stays_within_bounds(self):
        q=np.zeros(6)
        seeds=nullspace_seeds(Model(),q)
        self.assertEqual(len(seeds),2)
        for s in seeds:
            self.assertTrue(np.all(s>=Model.lower) and np.all(s<=Model.upper))
        self.assertTrue(np.isfinite(posture_penalty(Model(),q)))

    def test_predictive_continuation_prefers_constant_velocity(self):
        prior=np.zeros(6);previous=np.full(6,.01)
        base=(previous.copy(),0.,0.,0.)
        result=predictive_solution(Model(),(np.zeros(3),np.eye(3)),previous,prior,.1,.1,
                                  (np.ones(6),np.ones(6)),base)
        np.testing.assert_allclose(result[0],np.full(6,.02))


if __name__=="__main__":unittest.main()
