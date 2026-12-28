import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from core.side_validation import scene_check
from Aubo_Batch import connect


class Scene:
    model={"joints":list("abcdef")}
    def __init__(self):
        self.checked=[]
        self.serial=[]
        self.wall=[]
        self.verified=False
        self.calls=0

    def place(self,pose):
        self.xyz=pose[:3,3]

    def valid(self,q):
        i=int(q[0])
        self.serial.append(i)
        return i%19!=0

    def f_batch(self,q,offsets):
        self.calls+=1
        self.checked.extend(self.xyz+offsets)
        return (q[:,0]%19!=0).astype(np.uint8),min(len(q),4)

    def waypoint_wall_clear(self,q):
        self.wall.append(int(q[0]))
        return q[0]%17!=0

    def verify(self):
        self.verified=True


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.scene=Scene()
        self.robot=np.eye(4)
        self.robot[:3,:3]=Rotation.from_euler("xyz",[.1,-.6,2.]).as_matrix()
        self.robot[:3,3]=[.94,.64,.8]
        self.product=np.eye(4)
        self.product[:3,3]=[1,.1,1.2]

    def run_path(self,n,stop=lambda:None):
        q=np.zeros((n,6))
        q[:,0]=np.arange(n)
        x=101+np.arange(n)*.15
        with patch("builtins.print"):
            return scene_check(self.scene,self.robot,self.product,
                               dict(joints_rad=q,origin_x_mm=x),stop)

    @patch.dict(os.environ,AUBO_AT3_COMPARE="0")
    def test_exact_rotated_4517(self):
        result=self.run_path(4517)
        self.assertEqual(self.scene.calls,36)
        self.assertEqual(len(self.scene.serial),72)
        self.assertEqual(self.scene.wall,list(range(4517)))
        self.assertTrue(self.scene.verified)
        self.assertFalse(result["executable"])
        world=np.tile(self.product[:3,3],(4517,1))
        world[:,0]=(101+np.arange(4517)*.15)/1000.
        np.testing.assert_allclose(self.scene.checked,
             (world-self.robot[:3,3])@self.robot[:3,:3],atol=1e-14,rtol=0)
        self.scene=Scene()
        self.scene.f_batch=None
        self.assertEqual(result,self.run_path(4517))

    @patch.dict(os.environ,AUBO_AT3_COMPARE="1")
    def test_compare_and_last_singleton(self):
        self.run_path(257)
        self.assertEqual(self.scene.serial,list(range(257)))
        self.scene.f_batch=lambda q,d:([0,1,0,1],1)
        with self.assertRaisesRegex(RuntimeError,"disagreement at sample 3"):
            self.run_path(4)

    def test_malformed_or_disagreeing(self):
        for flags in ([0,1],[0,1,255],[0,1,0],[1,1,1]):
            self.scene.f_batch=lambda q,d:(flags,1)
            with self.assertRaises(RuntimeError):
                self.run_path(3)

    def test_cancellation(self):
        def stop():
            if self.scene.calls:
                raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            self.run_path(257,stop)
        self.assertEqual(self.scene.calls,1)
        self.assertFalse(self.scene.verified)

    def test_serial_override(self):
        with patch.dict(os.environ,AUBO_AT3_SERIAL="1"):
            self.assertIsNone(connect(NS()))

    @patch.dict(os.environ,AUBO_AT3_SERIAL="0")
    def test_provider_and_snapshot_are_verified(self):
        import sys
        from unittest.mock import Mock
        service=NS(Request=NS)
        scene=Mock(id="auboi5_atx_fixture", model=Scene.model)
        scene.node.get_node_names_and_namespaces.return_value=[("move_group","/")]
        scene.node.get_service_names_and_types_by_node.return_value=[("/auboi5/check_batch",[])]
        scene.call.return_value=NS(error="",snapshot="live",valid=[1,0],workers=2)
        with patch.dict(sys.modules,{"auboi5_collision_batch.srv":NS(CheckBatch=service)}):
            check=connect(scene)
        args=(np.zeros((2,6)),np.zeros((2,3)))
        self.assertEqual(check(*args),([1,0],2))
        scene.verify_snapshot.assert_called_once_with("live")
        scene.verify_snapshot.side_effect=RuntimeError("changed mesh")
        with self.assertRaisesRegex(RuntimeError,"changed mesh"):
            check(*args)
        scene.node.get_node_names_and_namespaces.return_value.append(("rogue","/"))
        with self.assertRaisesRegex(RuntimeError,"provider"):
            check(*args)
        self.assertEqual(scene.call.call_count,2)
