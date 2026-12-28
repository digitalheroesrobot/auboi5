import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from core.side_recovery import contacts,local_roll,detours,CollisionRetries
from core.side_reschedule import rebuild


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        row=dict(seconds=1.,y=0.,low=1.,high=10.,quat=[0,0,0,1])
        items=[dict(index=i,transfer_s=float(i>0),offset_x=20.*i,section=row,
                    start_s=2.*i,end_s=2.*i+1,up=True) for i in range(4)]
        self.plan=dict(schedule=items,relative_speed=0.,seconds=7.,percent=95.,reference_s=[0,20])
        self.path=dict(time_s=np.arange(0.,7.01,.01))
        self.report=dict(robot_collision=[150],robot_intervals=[350],scene="COLLISION",
                         collision_cause="self",at2_passed=True,checked_samples=128)

    def test_uses_midpoints_and_knots(self):
        np.testing.assert_allclose(contacts(self.plan,self.path,self.report),[1.5,3.505])

    def test_local_rotation_preserves_axes(self):
        t=self.path["time_s"]
        r=Rotation.from_rotvec(np.column_stack((np.sin(t),np.cos(t),t))).as_matrix()
        plan=dict(self.plan,contact_phases=(1.5,3.505),local_roll_deg=35,alternate_spin=True)
        out=local_roll(r,t,plan)
        np.testing.assert_allclose(out[:,:,2],r[:,:,2],atol=1e-12)
        self.assertGreater(np.linalg.norm(out[150]-r[150]),.3)
        np.testing.assert_allclose(out[[0,-1]],r[[0,-1]])

    def test_reversals_keep_all_strokes_and_rebuild_clock(self):
        routes=list(detours(self.plan,(1.5,3.5),SimpleNamespace(link=lambda a,b:True),300,lambda:None))
        self.assertTrue(routes)
        for route in routes:
            trial=rebuild(route,10.,1.)
            self.assertEqual(sorted(x["index"] for x in trial["schedule"]),[0,1,2,3])
            self.assertEqual(trial["schedule"][0]["transfer_s"],0)
            for a,b in zip(trial["schedule"],trial["schedule"][1:]):
                self.assertAlmostEqual(b["start_s"]-a["end_s"],b["transfer_s"])
        self.assertTrue(all(x["up"] for x in self.plan["schedule"]))

    def test_invalid_connections_rejected(self):
        self.assertFalse(list(detours(self.plan,(1.5,),SimpleNamespace(link=lambda a,b:False),300,lambda:None)))

    def test_retry_not_recursive_or_moving(self):
        retries=CollisionRetries()
        for attrs in (dict(relative_speed=20.),dict(contact_retry=True)):
            retries.record(dict(self.plan,**attrs),self.path,self.report)
        self.assertFalse(retries.seeds)
        for cause in ("wall","product","self"):
            retries.record(self.plan,self.path,dict(self.report,collision_cause=cause))
        self.assertEqual({a for a,_,_ in retries.selected()},{"wall","product","self"})
