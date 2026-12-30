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


class InterruptedScan(unittest.TestCase):
    def setUp(self):
        from tempfile import TemporaryDirectory
        from threading import Event
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.event=Event()
        self.log=[]

    def run_worker(self,script):
        from core.aubo_atx import _run_checked
        _run_checked([sys.executable,"-u","-c",script,str(self.root)],{},
                     self.root,{"side_six":{}},self.event,self.log.append,"F AT3")

    def test_signal_restarts_full_serial_scan_once(self):
        import json
        self.run_worker("""
import os,sys,signal,json
from pathlib import Path
root=Path(sys.argv[1])
if os.getenv("AUBO_AT3_SERIAL")!="1":
    (root/"parallel-scene.json").touch()
    print("[F AT3 · 6-2] MoveIt 1152/2431 · 4 workers")
    os.kill(os.getpid(),signal.SIGKILL)
assert os.environ["AUBO_AT3_RETRY"]=="1"
(root/"result.json").write_text(json.dumps(list(range(2431))))
""")
        self.assertEqual(json.loads((self.root/"result.json").read_text()),list(range(2431)))
        self.assertTrue(any("SIGKILL" in s and "sample 1" in s for s in self.log))

    def test_explicit_error_and_cancel_never_retry(self):
        from core import aubo_atx
        (self.root/"parallel-scene.json").touch()
        (self.root/"worker-error").touch()
        with patch.object(aubo_atx,"_launch",return_value=(1,"MoveIt disagreement")) as launch:
            with self.assertRaisesRegex(RuntimeError,"exit 1"):
                self.run_worker("")
            self.event.set()
            with self.assertRaisesRegex(RuntimeError,"cancelled"):
                self.run_worker("")
            self.assertEqual(launch.call_count,1)

    def test_no_result_after_two_attempts(self):
        from core import aubo_atx
        (self.root/"parallel-scene.json").touch()
        with patch.object(aubo_atx,"_launch",return_value=(-9,"1152/2431")) as launch:
            with self.assertRaisesRegex(RuntimeError,"interrupted twice"):
                self.run_worker("")
            self.assertEqual(launch.call_count,2)
        self.assertFalse((self.root/"result.json").exists())

    def test_only_exact_interrupted_snapshot_can_be_restored(self):
        scene=Scene.__new__(Scene)
        scene.id="auboi5_atx_"+"a"*32
        scene.expected="model"
        scene.background=("fixed",)
        scene.arm=np.zeros(6)
        scene.target=np.eye(4)
        wall=scene.id+"_wall"
        scene.walls={wall:(np.eye(4),np.ones(3))}
        scene.parallel_checkpoint=self.root/"parallel-scene.json"
        target=np.eye(4)
        target[0,3]=.6
        scene._checkpoint(target)
        objects=[SimpleNamespace(id=wall),SimpleNamespace(id=scene.id)]
        scene.original=SimpleNamespace(world=SimpleNamespace(collision_objects=objects))
        scene.fingerprint=lambda _:scene.background
        scene.arm_state=lambda _:scene.arm
        scene.read=lambda:scene.original
        scene.verify_runtime=lambda:None
        scene.check_wall=lambda *args:None
        def product(obj,pose):
            if not np.array_equal(pose,np.eye(4)):
                raise RuntimeError("pose changed")
        scene.check_product=product
        with patch.object(Scene,"restore",autospec=True) as restore:
            objects.append(SimpleNamespace(id="foreign"))
            with self.assertRaisesRegex(RuntimeError,"Cannot verify"):
                scene._restore_interrupted(scene.parallel_checkpoint,lambda:None)
            objects.pop()
            scene.arm[0]=1.
            with self.assertRaisesRegex(RuntimeError,"identity changed"):
                scene._restore_interrupted(scene.parallel_checkpoint,lambda:None)
            restore.assert_not_called()
            scene.arm[0]=0.
            scene._restore_interrupted(scene.parallel_checkpoint,lambda:None)
            restore.assert_called_once()

    def test_serial_retry_checks_all_samples_and_detects_collision_in_prior_prefix(self):
        from core.side_validation import scene_check
        count=2431
        q=np.zeros((count,6))
        q[:,0]=np.arange(count)/1000.
        req=dict(joints_rad=q,origin_x_mm=np.arange(count)*.15,early_reject=True)
        for contact in (None,73):
            seen=[]
            scene=FakeScene(q[0],True)
            scene.model={"joints":list("abcdef")}
            scene.f_batch=None
            scene.waypoint_wall_clear=lambda row: True
            def valid(row):
                seen.append(round(row[0]*1000))
                return seen[-1]!=contact
            scene.valid=valid
            with patch.dict(os.environ,AUBO_AT3_COMPARE="0"),patch("builtins.print"):
                result=scene_check(scene,np.eye(4),np.eye(4),req,lambda:None)
            self.assertEqual(result["blocked"],[] if contact is None else [contact])
            # Both modes distribute the first 128 probes across the path.
            self.assertEqual(seen[0],0)
            self.assertEqual(result["checked"],len(seen))
            self.assertEqual(len(set(seen)),len(seen))
            if contact is None:
                self.assertEqual(sorted(seen),list(range(count)))
            else:
                self.assertEqual(seen[-1],contact)
                self.assertTrue(result["early_reject"])
