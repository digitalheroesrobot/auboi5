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

    def test_disjoint_families_cannot_supply_one_corridor(self):
        from core.side_roll_search import corridors
        def search(labels):
            return list(corridors(np.zeros((3,6)),np.arange(3),np.zeros(3),
                                  np.ones(3,bool),np.arange(3),np.array(labels),lambda:None))
        self.assertFalse(search([1,2,1]))
        self.assertEqual([row[0] for row in search([2,2,2])],[2])

    def test_conveyor_placements(self):
        from core.side_roll_search import placements
        plan=dict(relative_speed=0,reference_s=(1,10),schedule=[dict(start_s=1,end_s=3)])
        path=dict(time_s=np.arange(1.,4.),origin_x_mm=np.arange(1.,4.)*30,
                  world_mm=np.ones((3,3)),spray_on=np.ones(3,bool))
        options=list(placements(plan,path,30))
        self.assertEqual(len(options),4)
        for shifted,p in options:
            np.testing.assert_allclose(p['origin_x_mm'],30*p['time_s'])
            np.testing.assert_allclose(p['world_mm'][:,0]-p['origin_x_mm'],[ -29,-59,-89])
            np.testing.assert_array_equal(p['world_mm'][:,1:],1)
            np.testing.assert_array_equal(p['spray_on'],True)
            row=shifted['schedule'][0]
            np.testing.assert_allclose([row['start_s'],row['end_s']],p['time_s'][::2])
            self.assertTrue(1<=row['start_s']<row['end_s']<=10)
        self.assertEqual(plan['schedule'][0]['start_s'],1)
        self.assertEqual(len(list(placements(dict(plan,relative_speed=1),path,30))),1)

    def test_smoothed_collision_between_knots(self):
        from core.side_roll_search import screen_curves
        def screen(q,x):
            np.testing.assert_allclose(x,np.repeat([0,15,30,60,90],2))
            return ~((q[:,0]==1)&(x==60))
        curves=[lambda t:np.zeros((len(t),6)),lambda t:np.ones((len(t),6))]
        passed=screen_curves(curves,np.array([0.,1.,3.]),[0,30,90],np.array([0,2]),screen)
        np.testing.assert_array_equal(passed,[True,False])

    def test_only_complete_families_need_probes(self):
        from core.side_roll_search import complete_families
        layer=np.array([0,0,1,1,2,2])
        labels=np.array([3,4,3,4,3,7])
        np.testing.assert_array_equal(complete_families(layer,labels,3),
                                      [True,False,True,False,True,False])

    def test_constant_fallback_preserves_clock_and_axis(self):
        from core.side_roll_search import constant_profiles
        safe=np.ones((4,24),bool)
        safe[0,:]=False
        path=dict(time_s=np.arange(4.),spray_on=np.ones(4,bool),
                  world_quat_xyzw=Rotation.from_rotvec(np.eye(4,3)).as_quat())
        self.assertEqual(list(constant_profiles(path,safe)),[])
        safe[0,5]=True
        proposal,=constant_profiles(path,safe)
        self.assertIs(proposal["time_s"],path["time_s"])
        self.assertIs(proposal["spray_on"],path["spray_on"])
        r=Rotation.from_quat(path["world_quat_xyzw"])
        delta=r.inv()*Rotation.from_quat(proposal["world_quat_xyzw"])
        np.testing.assert_allclose(delta.as_rotvec(),np.tile([0,0,5*np.pi/12],(4,1)),atol=1e-12)

    def test_only_complete_clear_track_reaches_at4(self):
        from unittest.mock import patch,Mock
        from core import side_validation as v
        from contextlib import ExitStack
        def path(n):
            return dict(time_s=np.arange(n)*.01,origin_x_mm=np.arange(n)*.3,
                        met=True,spray_on=np.ones(n,bool),bad_spray=np.zeros(n,bool),
                        too_close=np.zeros(n,bool),too_far=np.zeros(n,bool),joints_rad=np.zeros((n,6)))
        mid=path(1)
        mid["origin_x_mm"][:]=.15
        spec=dict(urdf="",base="",tip="",joints=[])
        with ExitStack() as stack:
            for name,value in (("core.side_motion.conveyor",30.),("core.aubo_preview.load_model",(spec,None)),
                    ("Axial_IK.AxialIK",None),("core.side_validation.gun_test",np.zeros(1,bool)),
                    ("core.side_validation.clearance",None),("core.side_motion.midpoints",mid),
                    ("core.aubo_atx.validate_profile",None),("auboi5_painting_moveit.tcp.model_identity","model"),
                    ("core.side_motion.bounds",(None,dict(position_ok=True,dynamics_ok=True))),
                    ("core.side_validation.kinematics",dict(continuous=True,peak_step_deg=0.,
                        ik_counts=np.ones(2),joints_rad=np.zeros((2,6))))):
                stack.enter_context(patch(name,return_value=value))
            scan=stack.enter_context(patch("core.aubo_atx.run_scan"))
            for partial,blocked,probe,passed in [(True,[0],False,False),(False,[1],False,False),
                    (False,[],True,False),(False,[],False,True)]:
                logs=[]
                scan.return_value=dict(checked=1 if partial else 3,blocked=blocked,early_reject=partial,
                                       proposal_only=probe,robot_model_sha256="model")
                finish=Mock(return_value={"ok":True})
                result=v.validate(path(2),np.eye(4),np.eye(4),None,{},None,None,"robot1",
                                  None,lambda:None,logs.append,motion={},finalize=finish)
                self.assertEqual(result["passed"],passed,logs)
                self.assertEqual(finish.call_count,int(passed))
                if passed:
                    self.assertTrue(result["stages"]["6-9"])
                    self.assertIn("[F AT3] PASS"," ".join(logs))
                if blocked:
                    self.assertIn("AT4 skipped"," ".join(logs))
