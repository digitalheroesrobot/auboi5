import unittest
from unittest.mock import patch
import numpy as np
from core.side_cycle import region_trials
from core.side_validation import clearance
from test_f6_regions import V,F,VTKSurface,PROFILE


class Partial(unittest.TestCase):
    def setUp(self):
        self.surface=VTKSurface(V,F,PROFILE,1.,solid_gun=True)
        pts=np.array([[10.,10.,0],[210.,10.,0]])
        self.data=dict(points_mm=pts,weights_mm2=np.array([3.,1.]),face_ids=np.array([0,1]),
                       excluded=np.zeros(2,bool))
        t=np.arange(7)*.01
        pos=pts[[0,0,0,1,1,1,1]]+[0.,0.,100.]
        path=dict(time_s=t,world_mm=pos,display_mm=pos,origin_x_mm=t*30,
                  world_quat_xyzw=np.tile([1.,0,0,0],(7,1)),spray_on=np.ones(7,bool),
                  transfer=np.array([False,False,False,True,False,False,False]),met=False)
        self.plan=dict(schedule=[dict(start_s=0.,end_s=.06)],cone_deg=70.)
        self.path=path

    def run_trial(self,valid):
        region=type("Region",(),dict(kind="visible_side",hits=lambda *_:np.array(valid,bool)))()
        with patch("core.side_validation.gun_test",return_value=np.zeros(7,bool)):
            return list(region_trials([(self.plan,self.path)],region,self.data,V,F,np.eye(4),
                                      self.surface,lambda:None,lambda *_:None))

    def test_preserve_clock_and_breaks(self):
        full,left,right=self.run_trial([1,1,1,0,1,1,1])
        self.assertEqual(full[0]["percent"],100)
        self.assertEqual(left[0]["percent"],75)
        self.assertEqual(right[0]["percent"],25)
        for (_,path),sl in zip((left,right),(slice(0,3),slice(4,7))):
            clearance(path,np.eye(4),self.surface,lambda:None)
            self.assertFalse(path["coverage_met"])
            self.assertTrue(path["partial_region"])
            self.assertTrue(path["spray_on"].all())
            for k in ("origin_x_mm","time_s","world_quat_xyzw"):
                np.testing.assert_array_equal(path[k],self.path[k][sl])

    def test_only_transfer_reaches_second_target(self):
        self.path["display_mm"][4:]=self.path["display_mm"][0]
        self.assertEqual(self.run_trial([1]*7)[0][0]["percent"],100)
        self.path["spray_on"][3]=False
        self.assertFalse(self.run_trial([1]*7)[0][1]["met"])

    def test_no_bridge_or_fake_coverage(self):
        self.assertEqual(len(self.run_trial([1,0,1,0,1,0,1])),1)
        self.data["excluded"][1]=True
        self.assertEqual(len(self.run_trial([0,0,0,0,1,1,1])),1)

    def test_valid_contiguous_route_below_global_target(self):
        self.path["display_mm"][:]=self.path["display_mm"][0]
        full,partial=self.run_trial([1]*7)
        self.assertFalse(full[1]["met"])
        self.assertEqual(partial[0]["percent"],75)
        self.assertFalse(partial[1]["full_target_met"])
