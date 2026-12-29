import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from core.side_roll_search import anchors, choose, profiles, probe_scene, probes
from core.side_validation import scene_check
from test_d1_vertical import fixture


class RollTests(unittest.TestCase):
    def test_only_changes_roll(self):
        t=np.linspace(0,2,251)
        r=Rotation.from_rotvec(np.c_[t,t/2,np.sin(t)])
        path=dict(time_s=t,world_mm=np.c_[t,t,t],world_quat_xyzw=r.as_quat(),
                  spray_on=np.ones(len(t),bool),origin_x_mm=30*t)
        idx=anchors(path,dict(robot_intervals=[72],robot_collision=[196]))
        self.assertTrue({0,72,196,250}<=set(idx))
        for test in profiles(path,idx,np.sin(t[idx])):
            for k in ("world_mm","time_s","spray_on","origin_x_mm"):
                np.testing.assert_array_equal(path[k],test[k])
            actual=Rotation.from_quat(test["world_quat_xyzw"])
            np.testing.assert_allclose(actual.as_matrix()[:,:,2],r.as_matrix()[:,:,2],atol=1e-12)
            self.assertGreater((actual*r.inv()).magnitude().max(),.2)

    def test_clear_path_or_no_proposal(self):
        layer=np.repeat(np.arange(3),2)
        roll=np.tile([0.,.4],3)
        q=np.zeros((6,6))
        ok=np.array([True,True,False,True,True,True])
        self.assertAlmostEqual(choose(q,layer,roll,ok,[0,1,2],lambda:None)[1],.4)
        ok[3]=False
        self.assertIsNone(choose(q,layer,roll,ok,[0,1,2],lambda:None))

    def test_installed_transform_used_in_probes(self):
        m=fixture()
        m.chain[-1]=(np.array([.2,0,.145]),Rotation.from_euler("y",90,degrees=True).as_matrix(),None,None)
        p,r,*_=m.fk(np.array([.3,.4,.7,-.5,.6,1.2]))
        path=dict(world_mm=np.array([1000*p]),world_quat_xyzw=np.array([Rotation.from_matrix(r).as_quat()]))
        q,layer,angles=probes(m,path,np.eye(4),[0],lambda:None)
        self.assertGreater(len(set(angles)),1)
        for row in q:
            xyz,mat,*_=m.fk(row)
            np.testing.assert_allclose(xyz,p,atol=1e-6)
            np.testing.assert_allclose(mat[:,2],r[:,2],atol=1e-6)

    def test_probes_never_used_as_a_trajectory(self):
        q=np.zeros((3,6))
        q[:,0]=[0,1,2]
        scene=SimpleNamespace(model=dict(joints=list("abcdef")),valid=lambda j:j[0]!=1,
            waypoint_wall_clear=lambda j:j[0]!=2,place=lambda p:None,verify=lambda:None)
        x=[10,10,10]
        for batch in (None,lambda j,offset:(np.array([1,0,1]),1)):
            scene.f_batch=batch
            result=probe_scene(scene,np.eye(4),np.eye(4),dict(roll_probes=q,origin_x_mm=x),lambda:None)
            self.assertEqual(result["blocked"],[1,2])
            self.assertTrue(result["proposal_only"])
            self.assertFalse(result["executable"])
            with self.assertRaises(ValueError):
                scene_check(scene,np.eye(4),np.eye(4),dict(joints_rad=q,origin_x_mm=x),lambda:None)
