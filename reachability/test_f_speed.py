"""Equivalence and safety regression tests for accelerated F scene checks."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import numpy as np
from scipy.spatial.transform import Rotation
from test_d1_vertical import fixture
from Aubo_ATX import Scene
from Aubo_Full_Pose import _layers, solutions, solver_frame, wrist_pose
from Aubo_Axial_Analytic import dimensions
from Compute_Backend import batch_fk_cpu, batch_poses_cpu


class SpeedTests(unittest.TestCase):
    def test_layers_match_scalar_physical_representations(self):
        model=fixture()
        model.chain[-1]=(np.array([.2,0,.15]),Rotation.from_euler("y",90,degrees=True).as_matrix(),None,None)
        model.upper[:]=2*np.pi
        model.lower[:]=-2*np.pi
        wrist,tool=solver_frame(model)
        geom=dimensions(wrist)
        q=np.random.default_rng(1564).uniform(-3.,3.,(67,6))
        xyz,r=batch_poses_cpu(model,q)
        p0,r0,*_=batch_fk_cpu(model,q)
        np.testing.assert_array_equal(p0,xyz)
        np.testing.assert_array_equal(r0,r)
        xyz[30:35]=20
        stop=lambda:None
        layers=list(_layers(model,wrist,geom,tool,xyz,r,stop))
        self.assertEqual(len(layers),len(q))
        for actual,p,rotation in zip(layers,xyz,r):
            expected=solutions(wrist,geom,*wrist_pose(p,rotation,tool),stop)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)

    def test_runtime_reads_every_parameter_and_graph_again(self):
        scene=Scene.__new__(Scene)
        scene.tcp_settings={}
        scene.expected="expected"
        scene.verify_graph=Mock()
        scene.parameters=object()
        model=dict(urdf="<robot/>",srdf="<robot/>",base="base")
        data=dict(robot_description=NS(string_value="urdf"),
                  robot_description_semantic=NS(string_value="srdf"),
                  allow_trajectory_execution=NS(type=1,bool_value=False),
                  disable_capabilities=NS(string_value="MoveGroupExecuteTrajectoryAction MoveGroupMoveAction"),
                  velocity=NS(type=3,double_value=2.))
        calls=[]
        def call(client,req):
            calls.append(req.names)
            return NS(values=[data[k] for k in req.names])
        scene.call=call
        with patch.dict(sys.modules,{"rcl_interfaces.srv":NS(GetParameters=NS(Request=NS))}), \
             patch("Aubo_ATX.prepare_model",return_value=model) as parse, \
             patch("Aubo_ATX.model_identity",return_value="expected") as identity, \
             patch("Aubo_ATX.assert_tcp_matches"), \
             patch("Aubo_ATX.expected_limit_parameters",return_value=[("velocity",2.)]):
            scene.model=scene.verify_runtime()
            scene.verify_runtime()
            self.assertEqual(list(map(len,calls)),[4,1,5])
            parse.assert_called_once()
            data["velocity"].double_value=1.
            with self.assertRaisesRegex(RuntimeError,"velocity"):
                scene.verify_runtime()
            data["velocity"].double_value=2.
            data["allow_trajectory_execution"].bool_value=True
            with self.assertRaisesRegex(RuntimeError,"planning-only"):
                scene.verify_runtime()
            data["allow_trajectory_execution"].bool_value=False
            data["robot_description"].string_value="changed"
            identity.return_value="other"
            with self.assertRaisesRegex(RuntimeError,"model/TCP"):
                scene.verify_runtime()
            self.assertEqual(scene.verify_graph.call_count,5)
