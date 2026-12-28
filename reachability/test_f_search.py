"""F6 rejection, collision identity and full-path acceptance regressions."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import os
import unittest

import numpy as np
from Aubo_ATX import Scene as Worker
from core.f_search_progress import SearchProgress
from core.side_validation import scene_check,prioritize
from core.standard_waypoints import PROGRESS_PREFIX
from test_at3_batch import Scene


@patch.dict(os.environ,AUBO_AT3_COMPARE="0")
class SearchTests(unittest.TestCase):
    def check(self,n,hit=None,parallel=True):
        scene=Scene()
        scene.valid=lambda q:q[0]!=hit
        scene.waypoint_wall_clear=lambda q:True
        scene.collision_cause=lambda q:"product"
        visited=[]
        def batch(q,offsets):
            visited.extend(q[:,0].astype(int))
            np.testing.assert_allclose(scene.xyz[0]+offsets[:,0],(q[:,0]+1)/1000,atol=1e-12)
            return np.array([scene.valid(row) for row in q],dtype=int),1
        scene.f_batch=batch if parallel else None
        q=np.zeros((n,6))
        q[:,0]=np.arange(n)
        with patch("builtins.print"):
            result=scene_check(scene,np.eye(4),np.eye(4),
                dict(joints_rad=q,origin_x_mm=np.arange(n)+1,early_reject=True),lambda:None)
        self.assertTrue(scene.verified)
        return result,visited

    def test_early_probe_preserves_indices(self):
        result,seen=self.check(11913,11912)
        self.assertEqual(result["checked"],128)
        self.assertEqual(len(seen),128)
        self.assertEqual(result["blocked"],[11912])
        self.assertTrue(result["early_reject"])
        self.assertEqual(result["cause"],"product")

    def test_dense_rejection(self):
        result,_=self.check(11913,1)
        self.assertEqual(result["checked"],256)
        self.assertEqual(result["blocked"],[1])

    def test_clear_checks_every_original_pose_once(self):
        result,seen=self.check(11019)
        self.assertEqual(result["checked"],11019)
        self.assertEqual(sorted(seen),list(range(11019)))
        self.assertFalse(result["blocked"])

    def test_serial(self):
        result,_=self.check(11913,0,False)
        self.assertEqual(result["checked"],1)
        self.assertEqual(result["blocked"],[0])
        self.assertEqual(self.check(257,None,False)[0]["checked"],257)

    def test_contact_classification(self):
        scene=NS(id="cad",robot_links={"arm","wrist"},wall_ids={"robot2_link":"peer_box","X":"wall_box"},
                 request=lambda q:q,valid_client=None)
        for name,cause in (("cad","product"),("peer_box","peer"),("wall_box","wall"),
                           ("wrist","self"),("other","unknown")):
            contact=NS(contact_body_1="arm",contact_body_2=name)
            scene.call=lambda *_:NS(valid=False,contacts=[contact])
            self.assertEqual(Worker.collision_cause(scene,None),cause)

    def test_reorder_without_pruning(self):
        a,b=np.zeros((2,6)),np.zeros((2,6))
        a[1,0]=1.
        b[1,4]=1.
        for cause,first in (("wall",a),("product",b)):
            pending=[b,a]
            prioritize(pending,dict(collision_cause=cause,joints_rad=np.zeros_like(a),robot_intervals=[1]))
            self.assertIs(pending[0],first)
            self.assertEqual(len(pending),2)

    def test_meter_and_duplicates(self):
        events=[]
        with patch("core.f_search_progress.monotonic",side_effect=[0,0,1,2,3]):
            meter=SearchProgress(events.append,8)
            for _ in range(4):meter.begin("test")
        data=json.loads(events[-1][len(PROGRESS_PREFIX):])
        self.assertEqual((data["done"],data["remaining_s"]),(3,5))
        path=dict(time_s=[1,2],origin_x_mm=[10,20],world_mm=np.zeros((2,3)),
                  world_quat_xyzw=np.zeros((2,4)),spray_on=[True,True])
        self.assertTrue(meter.unique(path))
        self.assertFalse(meter.unique(path.copy()))
        self.assertTrue(meter.unique(dict(path,time_s=[2,3])))
        angles=meter.rolls([180,160,240])
        self.assertEqual(next(angles),180)
        meter.cause="self"
        self.assertEqual(list(angles),[240,160])
