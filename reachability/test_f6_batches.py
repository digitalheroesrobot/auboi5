"""Offline service parity tests, including retry and station provenance."""
import os
from contextlib import redirect_stdout
from io import StringIO
from threading import Event
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from Aubo_Batch import SIZE,check_station
from core.flange_regions import live_regions,scan_stations
from core.paintable_area import inspect_positions


def stop():
    pass


class Scene:
    arm=np.zeros(6)
    model={"joints":list("abcdef")}
    def __init__(self):
        self.serial=0
        self.calls=[]
        self.poses=[]
        self.verified=0
    def place(self,pose):
        self.poses.append(pose.copy())
    def waypoint_wall_clear(self,q):
        return int(q[0])%23!=0
    def valid(self,q):
        self.serial+=1
        return self.passes(q)
    def passes(self,q):
        return int(q[0])%19!=0 or q[1]==1
    def batch(self,q,offsets):
        np.testing.assert_array_equal(offsets,np.zeros((len(q),3)))
        self.calls.append(len(q))
        return np.array([self.passes(j) for j in q],int),min(4,len(q))
    def collision_cause(self,q):
        if self.passes(q):raise RuntimeError("stale")
        return "peer"
    def verify(self):
        self.verified+=1


class Model:
    lower=np.full(6,-10000.)
    upper=-lower
    def seeds(self,arm,count):
        return [np.zeros(6),np.ones(6)]
    def solve(self,p,r,seed):
        index=round(p[0]*1000)
        if index%31==0:return None
        q=seed.copy()
        q[0]=index
        return (q,)


def payload(n):
    return dict(distance=100.,rows=[dict(point=[float(i),0.,0.],normal=[0.,0.,1.],
                axes=[[0.,0.,-1.]],failures={}) for i in range(1,n+1)])


class BatchTests(unittest.TestCase):
    def test_equivalent_with_retries(self):
        data=payload(4517)
        data["rows"][33].update(axes=[],failures={"gun_clearance":17})
        a,b=Scene(),Scene()
        with redirect_stdout(StringIO()),patch.dict(os.environ,AUBO_AT3_COMPARE="0"):
            serial=live_regions(a,Model(),np.eye(4),np.eye(4),data,stop)
            parallel=live_regions(b,Model(),np.eye(4),np.eye(4),data,stop,batch=b.batch)
        self.assertEqual(serial,parallel)
        self.assertEqual(b.verified,1)
        self.assertLessEqual(max(b.calls),SIZE)
        self.assertLess(b.serial+len(b.calls),a.serial/10)
        self.assertEqual(serial["checks"][18]["failures"],{"peer":1})
        self.assertEqual(serial["checks"][22]["failures"],{"wall":2})

    def test_one_geometry_pass_multiple_placements(self):
        scene=Scene()
        ctx=dict(product=np.eye(4),vertices=np.array([[0.,0,0],[10.,0,0],[0,10.,0]]),
                 faces=np.array([[0,1,2]]))
        data=dict(selected={1},labels=[1],allowed=[True],profile=dict(standoff_mm=100,
            gun_collision_clearance_mm=2),robot_base=np.eye(4),robot_name="robot2",spacing_mm=30.)
        def scan(req,*args):
            out=scan_stations(scene,Model(),np.eye(4),np.array(req["product"]),
                              req["flange_regions"],stop,scene.batch,None)
            return dict(out,robot_model_sha256="m",workplace_sha256="w")
        with patch("core.aubo_atx.validate_profile"),patch("core.aubo_atx.run_scan",side_effect=scan) as send, \
             patch("core.paintable_area.visible_axes",return_value=([np.array([0.,0.,-1.])],{})) as axes:
            results=inspect_positions(ctx,data,[100,200,300],Event(),lambda _:None)
        self.assertEqual(axes.call_count,1)
        self.assertEqual(send.call_count,1)
        self.assertEqual(scene.verified,3)
        np.testing.assert_allclose([x[0,3] for x in scene.poses],[.1,.2,.3])
        self.assertEqual([r[2][0]["q_rad"][0] for r in results],[103,203,303])
        np.testing.assert_equal(ctx["product"],np.eye(4))

    def test_gpu_is_proposal_only(self):
        backend=SimpleNamespace(cp=object())
        data=payload(10)
        poses=np.array([[i/1000.,0.,.1] for i in range(1,11)])
        axes=np.tile(np.diag([1.,-1.,-1.]),(10,1,1))
        model=Model()
        def solve(p,r,seed):
            if seed[1]==.5:
                return None
            return Model.solve(model,p,r,seed)
        model.solve=solve
        expected=live_regions(Scene(),model,np.eye(4),np.eye(4),data,stop)
        for proposal in (np.full((10,6),.5),[],np.full((10,6),np.nan)):
            scene=Scene()
            with patch("Compute_Backend.axial_gpu_seed_batch",return_value=proposal) as gpu, \
                 patch("Compute_Backend.batch_poses_cpu",return_value=(poses,axes)), \
                 patch.object(model,"solve",wraps=solve) as cpu:
                actual=live_regions(scene,model,np.eye(4),np.eye(4),data,stop,batch=scene.batch,backend=backend)
                gpu.assert_called_once()
                self.assertEqual(cpu.call_count,20 if np.shape(proposal)==(10,6) and np.isfinite(proposal).all() else 10)
                self.assertEqual(actual,expected)
                self.assertEqual(scene.calls,[10])

    def test_bad_replies_and_cancellation(self):
        scene=Scene()
        q=np.ones((4,6))
        for flags,workers in (([1],1),([1,2,1,1],2),([1]*4,5),([0,1,1,1],1),([1,1,1,0],1)):
            with self.assertRaises(RuntimeError):
                check_station(scene,lambda *_:(flags,workers),q,stop)
        with patch.dict(os.environ,AUBO_AT3_COMPARE="1"),self.assertRaisesRegex(RuntimeError,"disagreement"):
            check_station(scene,lambda *_:([1,0,1,1],2),q,stop)
        cancel=Event()
        def service(*args):
            cancel.set()
            return [1]*4,2
        def check():
            if cancel.is_set():raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            check_station(scene,service,q,check)
