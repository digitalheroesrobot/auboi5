import unittest
from unittest.mock import patch
import numpy as np
from core.side_seed import reassess,snapshot
from core.side_reschedule import schedules,_passes


class SideSeedTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.eye(4)
        self.frame[0,3]=.590
        self.v=np.array([[-1.,-1.,100.],[0.,1.,100.],[1.,-1.,100.]])
        self.f=np.array([[0,1,2]])
        self.data=dict(points_mm=np.array([[0.,0.,100.]]),face_ids=np.array([0]),
                       excluded=np.array([False]),weights_mm2=np.ones(1),
                       vertical=dict(reference_s=[1.,10.],base_rotation=np.eye(3),rows=[dict(left=0,xmax=0)]),
                       passage=dict(speed_mm_s=30.))
        row=dict(axis=[0,0,1],quat=[0,0,0,1],low=0.,high=2.,y=0.,seconds=1.)
        item=dict(index=0,up=True,section=row,transfer_s=0.,start_s=2.,end_s=3.,offset_x=0.)
        self.plan=dict(relative_speed=0.,schedule=[item],percent=100.,seconds=1.,reference_s=[1.,10.])
        self.seed=(np.eye(4),self.plan,np.array([[0.,0.,0.,1.]]))

    def run_seed(self,clear=True):
        class Surface:
            def clear_to_plane(self,p,target):return clear
        return reassess(self.seed,self.data,self.v,self.f,self.frame,Surface(),70.,lambda:None)

    def test_rebuild_current_conveyor_no_certificate(self):
        plan,path=self.run_seed()
        self.assertEqual(plan["percent"],100)
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
        np.testing.assert_allclose(path["display_mm"][:,0],590)
        np.testing.assert_allclose(path["world_mm"][:,0],30*path["time_s"])
        self.assertNotIn("joints_rad",path)
        self.assertIsNone(snapshot(dict(cycle=plan),self.frame))

    def test_old_mask_cannot_override_obstruction(self):
        self.plan["mask"]=[True]
        with self.assertRaisesRegex(ValueError,"0.0000%"):self.run_seed(False)

    def test_more_centres_and_rolls(self):
        passes=list(_passes({},self.plan,30.))
        self.assertTrue(any(270 in angles and max(times)>8 for _,times,angles,_,_ in passes))

    def test_alternatives_before_full_recovery(self):
        previous=self.run_seed()
        with patch("core.side_reschedule.trajectory",return_value={"new":True}):
            options=schedules({},[previous[0],self.plan],30.,None,None,None,lambda:None,lambda _:None,previous=previous)
            self.assertIs(next(options),previous)
            self.assertTrue(next(options)[1]["new"])

    def test_wall_reorders_without_losing_original_passes(self):
        from types import SimpleNamespace
        from core.side_reschedule import trial_count
        plan=self.plan
        plan["schedule"].append(dict(plan["schedule"][0],start_s=4.,end_s=5.,transfer_s=1.,offset_x=5.))
        plan["seconds"]=3.
        meter=SimpleNamespace(cause="wall",begin=lambda _:None)
        with patch("core.side_reschedule.trajectory",return_value={}), \
             patch("core.aubo_preview.load_model",return_value=(dict(urdf="",base="",tip="",joints=[]),None)), \
             patch("Axial_IK.AxialIK"),patch("D1_Vertical.limits"), \
             patch("core.side_reschedule._search",return_value=[]) as search:
            list(schedules({},[plan],30.,None,None,None,lambda:None,lambda _:None,meter))
            self.assertEqual(search.call_args_list[0].args[8]["order_change"],"reverse")
            self.assertEqual(1+sum(len(c.args[9])*len(c.args[10]) for c in search.call_args_list),
                             trial_count({},[plan],30.))
