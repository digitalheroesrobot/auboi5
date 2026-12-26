"""Six-axis pinned-model CUDA qualification, fallback and stage regressions.

Emulated CUDA exercises dispatch and exact math without a GPU. Set
AUBO_REQUIRE_CUDA=1 on an NVIDIA workstation to require a real device.
All tests are offline and never start ROS, MoveIt or hardware.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

import Compute_Backend as compute
from Axial_IK import AxialIK
from ATX_Pose_Feasibility import scan
from AT3_Ranking import rank_positions
from Fixed_X_Dynamics import source_seeds
from AT5_Planner import retreat_nodes, _checked, _plan
from Painting_Timing import PlanRejected
from scipy.interpolate import CubicSpline
from auboi5_painting_moveit.model import prepare_model
from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP

ROOT=Path(__file__).resolve().parents[1]


class Device:
    def __init__(self,index):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass


class EmulatedCuPy:
    cuda=SimpleNamespace(Device=Device,runtime=SimpleNamespace(
        getDeviceCount=lambda:1,getDeviceProperties=lambda _:{'name':b'emulated CUDA'}))
    asnumpy=staticmethod(np.asarray)
    def __getattr__(self,key):return getattr(np,key)


def gpu():
    return compute.ComputeBackend("gpu",importer=lambda _:EmulatedCuPy(),log=lambda _:None)


def cpu():
    return compute.ComputeBackend("cpu",log=lambda _:None)


def vendor_model():
    override=os.getenv("AUBO_TEST_MODEL_DIR")
    directory=Path(override) if override else ROOT/"src/aubo_ros2_driver/aubo_description/urdf"
    urdf=directory/("model.urdf" if override else "aubo_i5.urdf")
    srdf=directory/("model.srdf" if override else "aubo_i5.srdf")
    if not urdf.is_file() or not srdf.is_file():
        if os.getenv("AUBO_REQUIRE_CUDA")=="1":
            raise AssertionError("Pinned vendor fixture required for real CUDA validation")
        raise unittest.SkipTest("Initialize vendor submodules or set AUBO_TEST_MODEL_DIR")
    bare=prepare_model(urdf.read_text(),srdf.read_text())
    m=prepare_model(*attach_tcp(bare,DEFAULT_TCP))
    return AxialIK(m["urdf"],m["base"],m["tip"],m["joints"])


def env(model,station="robot1"):
    context=dict(joints=model.names,base="base_link",tip="sprayer_tcp",
                 group="arm",sha256="a"*64)
    return dict(AUBO_ANALYSIS_STATION=station,ROS_DOMAIN_ID="85",
                ROS_LOCALHOST_ONLY="1",AUBO_MOTION_CONTEXT=json.dumps(context))


class Scene:
    def __init__(self,q,accepted):
        self.arm=q;self.accepted=accepted;self.checks=0
    def place(self,t):pass
    def verify(self):pass
    def valid(self,q):
        self.checks+=1
        assert len(q)==6
        return self.accepted


class VendorGPU(unittest.TestCase):
    def setUp(self):
        self.model=vendor_model()
        self.q=np.array([.1,.2,-.2,.3,-.2,.1])

    def test_model_qualification_cached_and_does_not_count_work(self):
        m=self.model;b=gpu()
        self.assertTrue(compute.qualify_six_axis_backend(m,b))
        self.assertEqual(b.gpu_calls,0)
        with patch("Compute_Backend.damped_axial_proposals",side_effect=AssertionError("cached model")):
            self.assertTrue(compute.qualify_six_axis_backend(m,b))
        self.assertEqual(len(b._qualified_models),1)

    def test_qualification_failure_disables_device_and_cpu_fk_preserved(self):
        m=self.model;b=gpu()
        original=compute._batch_fk
        def bad(xp,*args,**kwargs):
            if xp is not np:raise RuntimeError("CUDA device lost")
            return original(xp,*args,**kwargs)
        with patch("Compute_Backend._batch_fk",side_effect=bad):
            self.assertFalse(compute.qualify_six_axis_backend(m,b))
            self.assertEqual(b.name,"CPU")
            a=compute.optimizer_fk_batch(m,np.tile(self.q,(512,1)),b)
        np.testing.assert_allclose(a[0],np.tile(m.fk(self.q)[0],(512,1)),atol=1e-10)
        self.assertIn("six-axis model self-test",b.reason)

    def test_atx_gpu_seeds_never_bypass_cpu_collision(self):
        m=self.model
        p,r,*_=m.fk(self.q)
        poses=[dict(pose_id=1,nozzle_mm=(p*1000).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist())]
        for accepted in (True,False):
            for b in (cpu(),gpu()):
                scene=Scene(self.q,accepted)
                result=scan(m,poses,np.eye(4),np.eye(4),0.,0.,.005,scene,
                    workers=1,backend=b,joint_names=m.names,budget_s=30,progress=lambda _:None)
                self.assertTrue(result["complete"])
                self.assertEqual(result["best_pass_count"],int(accepted))
                self.assertFalse(result["executable"])
                self.assertGreater(scene.checks,0)
                # The native analytical fast pass may solve an accepted
                # pose without launching a GPU kernel. A colliding branch
                # must still exercise the numerical GPU fallback.
                if b.name=="GPU" and not accepted:self.assertGreater(result["gpu_batches"],0)

    def test_atx_cuda_kernel_error_preserves_cpu_search(self):
        m=self.model;b=gpu()
        self.assertTrue(compute.qualify_six_axis_backend(m,b))
        p,r,*_=m.fk(self.q)
        poses=[dict(pose_id=1,nozzle_mm=(p*1000).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist())]
        scene=Scene(self.q,True)
        with patch("Compute_Backend.damped_axial_proposals",side_effect=RuntimeError("CUDA batch failed")), \
                patch("ATX_Pose_Feasibility._analytic_fast_pass",side_effect=lambda model,tasks,*args,**kwargs:[None]*len(tasks)):
            result=scan(m,poses,np.eye(4),np.eye(4),0.,0.,.005,scene,workers=1,
                backend=b,joint_names=m.names,budget_s=30,progress=lambda _:None)
        self.assertEqual(b.name,"CPU")
        self.assertEqual(result["best_pass_count"],1)
        self.assertGreater(scene.checks,0)

    def test_at2_candidate_fk_source_seed_parity_all_stations(self):
        m=self.model
        samples=np.linspace(self.q,self.q+np.array([.1,.1,-.1,.1,-.1,.1]),512)
        p,r,*_=compute._batch_fk(np,m.chain,samples)
        indices=np.r_[np.arange(0,512,32),511]
        poses=np.c_[p[indices],Rotation.from_matrix(r[indices]).as_quat()]
        for station in ("robot1","robot2","robot3"):
            with patch.dict(os.environ,env(m,station)):
                with patch("Compute_Backend.get_backend",return_value=cpu()):
                    expected=source_seeds(m,samples,poses)
                b=gpu()
                with patch("Compute_Backend.get_backend",return_value=b):
                    actual=source_seeds(m,samples,poses)
                np.testing.assert_array_equal(actual,expected)
                self.assertGreater(b.gpu_calls,0)

    def test_at3_six_axis_ranking_keeps_every_x_and_matches_cpu(self):
        m=self.model;p,r,*_=m.fk(self.q)
        xs=[.08,-.03,0.,.002,.11,-.06]
        args=(m,self.q,np.stack([p,p]),np.stack([r,r]),xs,0.,[1.,0.,0.])
        with patch.dict(os.environ,env(m)):
            expected,_=rank_positions(*args,cpu(),budget_s=60)
            b=gpu();actual,info=rank_positions(*args,b,budget_s=60)
            self.assertEqual(info["ranked"],len(xs))
            self.assertCountEqual(actual,xs)
            self.assertEqual(actual,expected)
            self.assertGreater(b.gpu_calls,0)
            # Runtime error AFTER qualification repeats the complete CPU kernel.
            def error(xp,*a,**kw):
                if xp is not np:raise RuntimeError("CUDA lost")
                return original(xp,*a,**kw)
            original=compute._batch_fk_prepared
            with patch("Compute_Backend._batch_fk_prepared",side_effect=error):
                fallback,_=rank_positions(*args,b,budget_s=60)
            self.assertEqual(fallback,expected)
            self.assertEqual(b.name,"CPU")

    def test_at4_full_frame_fk_jacobian_and_runtime_fallback(self):
        m=self.model; rng=np.random.default_rng(51)
        q=rng.uniform(m.lower+.1*m.span,m.upper-.1*m.span,(520,6))
        expected=compute.optimizer_fk_batch(m,q,cpu(),full_orientation=True)
        b=gpu();actual=compute.optimizer_fk_batch(m,q,b,full_orientation=True)
        self.assertEqual(actual[2].shape,(520,3,6))
        self.assertEqual(actual[3].shape,(520,9,6))
        self.assertGreater(b.gpu_calls,0)
        for a,e in zip(actual,expected):np.testing.assert_allclose(a,e,atol=1e-10,rtol=1e-10)
        original=compute._batch_fk
        def broken(xp,*args,**kwargs):
            if xp is not np:raise RuntimeError("CUDA lost")
            return original(xp,*args,**kwargs)
        with patch("Compute_Backend._batch_fk",side_effect=broken):
            fallback=compute.optimizer_fk_batch(m,q,b,full_orientation=True)
        self.assertEqual(b.name,"CPU")
        for a,e in zip(fallback,expected):np.testing.assert_allclose(a,e,atol=1e-10,rtol=1e-10)

    def test_at5_recovery_uses_cpu_ik_and_never_bypasses_collision(self):
        m=self.model;q=self.q
        z=np.zeros(6);a=(q,z,z);b=(q+.02,z,z)
        real=m.solve
        calls=[]
        def solve(*args):
            calls.append(args)
            # Reproduce the initial CPU branch failing; allow exact CPU
            # refinement of the CUDA-generated alternatives afterward.
            return None if len(calls)<=8 else real(*args)
        backend=gpu()
        with patch.dict(os.environ,env(m)),patch.object(m,"solve",side_effect=solve), \
                patch("Compute_Backend.get_backend",return_value=backend):
            recovered=list(retreat_nodes(m,a,b,2.,lambda:None))
            self.assertGreater(backend.gpu_calls,0)
            self.assertGreater(len(calls),8)
            self.assertTrue(recovered)
            # Regardless of recovery, the unchanged moving-scene gate rejects
            # a proposed transfer as soon as any sample collides.
            ra,rb=recovered[0]
            curve=CubicSpline([0.,1.,2.],[q,ra,rb])
            with self.assertRaisesRegex(PlanRejected,"collision"):
                _checked(_plan(curve),0.,0.,.03,lambda x,q:False,lambda:None,
                         lambda n:None,lambda s:None,"GPU candidate")

    def test_actual_cuda_on_vendor_model(self):
        b=compute.ComputeBackend("gpu")
        if b.cp is None:
            if os.getenv("AUBO_REQUIRE_CUDA")=="1":self.fail(b.reason)
            self.skipTest("Real NVIDIA CUDA unavailable: "+b.reason)
        m=self.model
        self.assertTrue(compute.qualify_six_axis_backend(m,b),b.reason)
        # AT4 full-frame numerical proposals versus the CPU path.
        q=np.linspace(self.q,self.q+.04,512)
        result=compute.optimizer_fk_batch(m,q,b,full_orientation=True)
        expected=compute.optimizer_fk_batch(m,q,cpu(),full_orientation=True)
        self.assertEqual(result[3].shape,(512,9,6))
        for actual,ref in zip(result,expected):np.testing.assert_allclose(actual,ref,atol=1e-10,rtol=1e-10)
        self.assertGreater(b.gpu_calls,0)
        # ATX real CUDA proposals plus an independent (mock) collision gate.
        before=b.gpu_calls
        p,r,*_=m.fk(self.q)
        poses=[dict(pose_id=1,nozzle_mm=(p*1000).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist())]
        scene=Scene(self.q,False)
        result=scan(m,poses,np.eye(4),np.eye(4),0.,0.,.005,scene,workers=1,
            backend=b,joint_names=m.names,budget_s=60,progress=lambda _:None)
        self.assertEqual(result["best_pass_count"],0)
        self.assertGreater(scene.checks,0)
        self.assertGreater(b.gpu_calls,before)
        with patch.dict(os.environ,env(m)):
            # AT2 source-seed matching, and AT3 six-axis ranking.
            xyz,rot,*_=compute._batch_fk(np,m.chain,q)
            ids=np.r_[np.arange(0,512,32),511]
            witnesses=np.c_[xyz[ids],Rotation.from_matrix(rot[ids]).as_quat()]
            before=b.gpu_calls
            with patch("Compute_Backend.get_backend",return_value=cpu()):
                reference=source_seeds(m,q,witnesses)
            with patch("Compute_Backend.get_backend",return_value=b):
                actual=source_seeds(m,q,witnesses)
            np.testing.assert_array_equal(actual,reference)
            self.assertGreater(b.gpu_calls,before)
            before=b.gpu_calls
            xs=[.08,-.03,0.,.002]
            ranked,info=rank_positions(m,self.q,np.stack([p,p]),np.stack([r,r]),
                xs,0.,[1.,0.,0.],b,budget_s=60)
            self.assertCountEqual(ranked,xs)
            self.assertEqual(info["ranked"],len(xs))
            self.assertGreater(b.gpu_calls,before)
            # AT5 recovery must still refine CUDA proposals with scalar CPU IK.
            before=b.gpu_calls
            original=m.solve
            calls=[]
            def solve(*args):
                calls.append(args)
                return None if len(calls)<=8 else original(*args)
            z=np.zeros(6)
            with patch.object(m,"solve",side_effect=solve),patch("Compute_Backend.get_backend",return_value=b):
                self.assertTrue(list(retreat_nodes(m,(self.q,z,z),(self.q+.02,z,z),2.,lambda:None)))
            self.assertGreater(len(calls),8)
            self.assertGreater(b.gpu_calls,before)
        self.assertEqual(b.name,"GPU",b.reason)


if __name__=="__main__":
    unittest.main()

