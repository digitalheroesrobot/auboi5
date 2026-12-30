"""Saved joint tracks are proposals. Exercise real FK, clock and spline checks."""
import unittest
from unittest.mock import Mock,patch
import numpy as np
from scipy.spatial.transform import Rotation
from test_d1_vertical import fixture,Scene
from core.side_validation import saved_solution,validate


class SavedSide(unittest.TestCase):
    def setUp(self):
        self.model=fixture()
        self.q=np.tile([.2,-.6,.8,.3,1.1,.7],(5,1))
        self.base=np.eye(4)
        self.base[:3,:3]=Rotation.from_euler("z",.4).as_matrix()
        self.base[:3,3]=[.7,.2,.1]
        p,r,*_=self.model.fk(self.q[0])
        world=np.tile((self.base[:3,:3]@p+self.base[:3,3])*1000,(5,1))
        x=np.arange(5)*.3
        self.path=dict(time_s=np.arange(5)*.01,origin_x_mm=x,world_mm=world,
            display_mm=world-x[:,None]*[1,0,0],spray_on=np.ones(5,bool),
            world_quat_xyzw=np.tile(Rotation.from_matrix(self.base[:3,:3]@r).as_quat(),(5,1)),
            met=True,bad_spray=np.zeros(5,bool),too_close=np.zeros(5,bool),too_far=np.zeros(5,bool),
            rescheduled=True,_side_joints=self.q.copy())
        self.motion=dict(workspace_x_min_m=0,workspace_x_max_m=1,workspace_conveyor_speed_mm_s=30.)
        self.spec=dict(Scene.model,urdf="",base="",tip="")
        def mock(name,value=None):
            patcher=patch(name,return_value=value)
            self.addCleanup(patcher.stop)
            return patcher.start()
        mock("core.aubo_preview.load_model",(self.spec,None))
        mock("Axial_IK.AxialIK",self.model)
        mock("core.side_validation.gun_test",np.zeros(5,bool))
        mock("core.side_validation.clearance").side_effect=lambda p,*_:p.update(
            bad_spray=np.zeros(4,bool),too_close=np.zeros(4,bool),too_far=np.zeros(4,bool))
        mock("core.aubo_atx.validate_profile")
        mock("auboi5_painting_moveit.tcp.model_identity","model")
        self.clear=dict(checked=9,blocked=[],robot_model_sha256="model")
        self.scan=mock("core.aubo_atx.run_scan",self.clear)
        self.ik=mock("core.side_validation.kinematics",dict(continuous=True,peak_step_deg=0.,
                      ik_counts=np.ones(5),joints_rad=self.q))
        self.finish=Mock(return_value={"verified":True})
        self.log=[]

    def check(self):
        return validate(self.path,np.eye(4),self.base,None,{},None,None,"robot1",None,
                        lambda:None,self.log.append,motion=self.motion,finalize=self.finish)

    def test_generated_atx_reuses_only_the_joint_proposal(self):
        self.path["_atx_joints"]=self.path.pop("_side_joints")
        out=self.check()
        self.assertTrue(out["optimized_atx_joints"])
        self.assertNotIn("saved_side_joints",out)
        self.assertNotIn("_atx_joints",self.path)
        self.ik.assert_not_called()
        self.scan.assert_called_once()
        self.finish.assert_called_once()

    def test_generated_atx_rejected_replay_tries_another_branch(self):
        self.path["_atx_joints"]=self.path.pop("_side_joints")
        self.finish.side_effect=ValueError("invalid replay")
        out=self.check()
        self.assertFalse(out["passed"])
        self.ik.assert_called_once()
        self.assertNotIn("_at4",out)

    def test_saved_exact_clock_no_ik(self):
        out=self.check()
        self.assertTrue(out.get("_at4"),self.log)
        self.assertTrue(out["saved_side_joints"])
        self.assertEqual(out["at3_samples"],9)
        self.ik.assert_not_called()
        self.finish.assert_called_once()
        self.assertNotIn("_side_joints",self.path)
        np.testing.assert_allclose(self.scan.call_args.args[0]["side_six"]["joints_rad"][::2],self.q)

    def test_changed_tcp_recomputes_ik(self):
        self.path["_side_joints"][2,5]+=.01
        out=self.check()
        self.ik.assert_called_once()
        self.assertTrue(out.get("_at4"),self.log)
        self.assertNotIn("saved_side_joints",out)

    def test_collision_no_duplicate_or_certificate(self):
        self.scan.return_value=dict(self.clear,blocked=[1],cause="self")
        out=self.check()
        self.assertEqual(out["scene"],"COLLISION",self.log)
        self.ik.assert_called_once()
        self.scan.assert_called_once()
        self.finish.assert_not_called()

    def test_failed_replay_does_not_pass(self):
        self.finish.side_effect=ValueError("invalid replay")
        out=self.check()
        self.assertFalse(out["passed"])
        self.ik.assert_called_once()
        self.assertNotIn("_at4",out)

    def test_invalid_joint_data(self):
        for q in (self.q[:-1],self.q+np.nan,self.q+10,self.q+np.eye(5,6)):
            with self.assertRaises(ValueError):
                saved_solution(q,self.path,self.base,self.model,lambda:None)

    def test_distinct_branch_can_recover_after_contact(self):
        # Isolate the branch handoff. The ordinary IK solver supplies the alternate.
        alternate=self.q.copy()
        alternate[:,5]+=.1
        self.ik.return_value["alternatives"]=[alternate]
        self.scan.side_effect=[dict(self.clear,blocked=[1],cause="product"),self.clear]
        out=self.check()
        self.assertTrue(out["passed"],self.log)
        self.assertNotIn("saved_side_joints",out)
        self.assertEqual(self.scan.call_count,2)
        np.testing.assert_allclose(out["joints_rad"],alternate)
        self.finish.assert_called_once()

    def test_fixed_inspection_imports_only_joint_hint(self):
        import json
        from tempfile import TemporaryDirectory
        from core.atxx_saved import read_path
        ctx=dict(vertices=np.eye(3),faces=np.array([[0,1,2]]),labels=np.array([5]),
                 product=np.eye(4),profile=dict(spray_cone_angle_deg=60),
                 vertical_config=(self.motion,150,350))
        raw={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in self.path.items()
             if not k.startswith("_")}
        with TemporaryDirectory() as tmp:
            name=tmp+"/side.npz"
            np.savez(name,vertices_mm=ctx["vertices"],faces=ctx["faces"],product=ctx["product"],
                     face_ids=[0],cycle_json=json.dumps(dict(cone_deg=60)),trajectory_json=json.dumps(raw),
                     six_json=json.dumps(dict(passed=True,stages={"6-9":True},joints_rad=self.q.tolist())))
            imported=read_path(name,"visible_side",ctx,np.array([True]),{5})
        np.testing.assert_array_equal(imported["_side_joints"],self.q)
        self.assertNotIn("passed",imported)
        self.assertFalse(imported["executable"])
