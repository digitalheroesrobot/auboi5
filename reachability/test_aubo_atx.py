"""AUBO six-axis scan regression, using upstream model + mock collision service."""
import os
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP, model_identity
from Axial_IK import AxialIK
from Compute_Backend import get_backend
from ATX_Pose_Feasibility import scan
from Aubo_ATX import Scene, geometry_matches, rigid, validate_geometry, verify_limit_profile
from unittest.mock import patch
import sys


class FakeScene:
    def __init__(self, q, accepted):
        self.arm=q
        self.accepted=accepted
        self.placements=[]
    def place(self,t):
        self.placements.append(t.copy())
    def verify(self):pass
    def valid(self,q):return self.accepted


class AuboTests(unittest.TestCase):
    def test_live_limit_profile_reports_mismatch(self):
        expected=[("joint.max_velocity",2.518508),("joint.has_velocity_limits",True)]
        correct=[SimpleNamespace(type=3,double_value=2.518508),
                 SimpleNamespace(type=1,bool_value=True)]
        verify_limit_profile(expected,correct)
        with self.assertRaisesRegex(RuntimeError,r"joint.max_velocity: live 0.5, expected 2.518508"):
            verify_limit_profile(expected,[SimpleNamespace(type=3,double_value=.5),correct[1]])
        with self.assertRaisesRegex(RuntimeError,"missing or invalid ROS type 0"):
            verify_limit_profile(expected,[SimpleNamespace(type=0),correct[1]])
        with self.assertRaisesRegex(RuntimeError,"incomplete"):
            verify_limit_profile(expected,correct[:1])
        with self.assertRaisesRegex(RuntimeError,"joint.has_velocity_limits"):
            verify_limit_profile(expected,[correct[0],SimpleNamespace(type=1,bool_value=False)])
        verify_limit_profile([("joint.max_velocity",2.)],[SimpleNamespace(type=2,integer_value=2)])

    def test_mesh_identity(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1.]])
        f=np.array([[0,1,2],[0,1,3]])
        validate_geometry(v,f)
        order=[2,0,3,1]
        inv=np.argsort(order)
        self.assertTrue(geometry_matches(v,f,v,f))
        self.assertTrue(geometry_matches(v[order],inv[f][::-1],v,f))
        self.assertFalse(geometry_matches(v+.001,f,v,f))
        self.assertFalse(geometry_matches(v,np.array([[0,1,2],[1,2,3]]),v,f))
        with self.assertRaises(ValueError):rigid(np.diag([2,1,1,1]))

    def test_wall_box_verification_rejects_changed_geometry(self):
        from core.aubo_workplace import local_boxes
        matrix,size=local_boxes(np.eye(4))["side_wall"]
        def pose(m):
            xyz=m[:3,3];q=Rotation.from_matrix(m[:3,:3]).as_quat()
            return SimpleNamespace(position=SimpleNamespace(x=xyz[0],y=xyz[1],z=xyz[2]),
                                   orientation=SimpleNamespace(x=q[0],y=q[1],z=q[2],w=q[3]))
        primitive=SimpleNamespace(type=1,dimensions=size.tolist())
        obj=SimpleNamespace(header=SimpleNamespace(frame_id="base"),primitives=[primitive],
                            primitive_poses=[pose(matrix)],meshes=[],planes=[],subframe_names=[],pose=pose(np.eye(4)))
        scene=Scene.__new__(Scene);scene.identity={"base"}
        with patch.dict(sys.modules,{"shape_msgs.msg":SimpleNamespace(SolidPrimitive=SimpleNamespace(BOX=1))}):
            scene.check_wall(obj,matrix,size)
            primitive.dimensions[1]+=.01
            with self.assertRaisesRegex(RuntimeError,"geometry changed"):
                scene.check_wall(obj,matrix,size)
            primitive.dimensions=size.tolist()
            obj.primitive_poses[0].position.y+=.01
            with self.assertRaisesRegex(RuntimeError,"geometry changed"):
                scene.check_wall(obj,matrix,size)

    def test_real_vendor_six_axis_scan(self):
        vendor=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not vendor:self.skipTest("Set AUBO_TEST_MODEL_DIR to pinned vendor fixture")
        p=Path(vendor)
        bare=prepare_model((p/"model.urdf").read_text(),(p/"model.srdf").read_text())
        m=prepare_model(*attach_tcp(bare,DEFAULT_TCP))
        self.assertEqual(model_identity(m),model_identity(prepare_model(m["urdf"],m["srdf"])))
        changed=prepare_model(*attach_tcp(bare,DEFAULT_TCP|{"xyz_mm":[0,0,221]}))
        self.assertNotEqual(model_identity(m),model_identity(changed))
        model=AxialIK(m["urdf"],m["base"],m["tip"],m["joints"])
        q=np.array([.1,.2,-.2,.3,-.2,.1])
        p,r,*_=model.fk(q)
        poses=[dict(pose_id=1,nozzle_mm=(p*1000).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist())]
        for accepted in (True,False):
            scene=FakeScene(q,accepted)
            result=scan(model,poses,np.eye(4),np.eye(4),0,0,.005,scene,
                        workers=1,backend=get_backend("cpu"),joint_names=m["joints"],
                        budget_s=20,progress=lambda _:None)
            self.assertTrue(result["complete"])
            self.assertEqual(result["best_pass_count"],int(accepted))
            self.assertFalse(result["executable"])
            self.assertEqual(result["joint_names"],m["joints"])
            self.assertEqual(len(scene.placements),1)
            if accepted:self.assertEqual(len(result["stations"][0]["solutions"][0]["joints_rad"]),6)
            else:self.assertEqual(result["stations"][0]["unresolved_ids"],[0])
