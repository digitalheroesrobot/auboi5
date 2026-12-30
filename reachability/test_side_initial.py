"""No inspection file, controller, scene service or saved IK required."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from core.side_initial import traversals, placements, proposals, turn_path, score
from core.side_reschedule import rebuild


class InitialSide(TestCase):
    def setUp(self):
        section=dict(low=10.,high=30.,y=50.,quat=[0,0,0,1],axis=[0.,0.,1.],seconds=.5,
                     left=0.,xmax=0.)
        rows=[dict(row=i,index=i,section=section,up=bool(i%2),transfer_s=float(i),
                   offset_x=20.*i) for i in range(3)]
        self.plan=dict(schedule=rows,world_x0=0.,relative_speed=0.,percent=95.,
                       seconds=4.5,reference_s=(1.,12.))
        self.v=dict(rows=[section],base_rotation=np.eye(3),max_speed=300.)
        self.base=np.eye(4)
        self.model=SimpleNamespace(lower=np.full(6,-5.),upper=np.full(6,5.),
                                   chain=[(np.zeros(3),)])
        self.limits=np.ones((2,6))

    def test_orders_keep_each_witness_and_dont_mutate(self):
        options=list(traversals(self.plan,250.))
        self.assertEqual(len(options),4)
        for order in options:
            trial=rebuild(order,6.,1.)
            self.assertEqual(sorted(i["row"] for i in trial["schedule"]),[0,1,2])
            self.assertEqual(trial["schedule"][0]["transfer_s"],0.)
            self.assertEqual(trial["percent"],95.)
        self.assertEqual([i["row"] for i in options[1]["schedule"]],[2,1,0])
        self.assertTrue(options[1]["schedule"][0]["up"])
        self.assertEqual([i["transfer_s"] for i in self.plan["schedule"]],[0.,1.,2.])

    def test_local_turn_repair_and_unrepairable_stroke(self):
        plan=rebuild(dict(self.plan,turn_strength=.2),6.,1.)
        def block(path,*_):
            bad=np.zeros(len(path["time_s"]),bool)
            bad[np.flatnonzero(path["transfer"])[0]]=True
            path.update(met=False,too_close=bad,too_far=bad,bad_spray=bad)
        with patch("core.side_validation.clearance") as check:
            check.side_effect=lambda path,*args: block(path) if check.call_count==1 else None
            trial,path=turn_path(self.v,plan,30.,self.base,object(),lambda:None)
        self.assertEqual(trial["original_links"],[1])
        self.assertNotIn("original_links",plan)
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
        with patch("core.side_validation.clearance",side_effect=block):
            self.assertIsNone(turn_path(self.v,plan,30.,self.base,object(),lambda:None))

    def test_clock_respects_reference_and_actual_speed(self):
        path=dict(time_s=np.array([4.,8.]),world_mm=np.array([[-20.,0,0],[0.,0,0]]))
        for speed in (15.,55.):
            options=list(placements(self.plan,path,speed,self.base,self.model))
            self.assertEqual(len(options),3)
            for centre,shift in options:
                self.assertTrue(1.<=centre-2<centre+2<=12.)
                self.assertAlmostEqual((centre-6)*speed,shift)
            self.assertAlmostEqual(options[-1][1],10.,places=4)

    def test_sparse_screen_bounded_and_cancellable(self):
        def routes(model,xyz,target,stop):
            yield np.zeros((len(xyz),6))
        def cancel():
            raise InterruptedError()
        args=(self.v,self.plan,30.,self.base,self.base,self.model,self.limits)
        with patch("core.side_initial.branches",side_effect=routes):
            rows=list(proposals(*args,lambda:None))
            self.assertEqual(len(rows),3)
            self.assertTrue(all(a[2]==200 for a in rows))
            with self.assertRaises(InterruptedError):
                list(proposals(*args,cancel))
        with patch("core.side_initial.branches",return_value=[]):
            self.assertEqual(list(proposals(*args,lambda:None)),[])

    def test_acceleration_and_wrist_cost(self):
        t=np.arange(4.)
        q=np.zeros((4,6))
        baseline=score(q,t,self.limits,self.model)
        q[1,5]=.1
        wrist=score(q,t,self.limits,self.model)
        q[1,5]=2.
        self.assertLess(baseline,wrist)
        self.assertLess(wrist,score(q,t,self.limits,self.model))

    def test_first_clock_preserves_unrefined_fallback(self):
        from core.side_fast import first_candidates
        from core.side_trajectory import trajectory
        from core.f6_retime import retime
        plan=rebuild(dict(self.plan,initial_order="forward"),6.,1.)
        path=trajectory(self.v,plan,30.,self.base,lambda:None)
        q=np.zeros((len(path["time_s"]),6))
        fast=retime(path,np.diff(path["time_s"])*.9,30.,.5)
        with patch("core.side_fast.early_sweeps",return_value=iter([(plan,dict(path,_side_joints=q))])), \
             patch("core.side_speed.refinements",return_value=iter(())), \
             patch("core.f6_retime.proposals",return_value=iter([dict(fast,_atx_joints=q+1)])), \
             patch("core.side_fast.shortlist") as local:
            candidates=first_candidates(self.v,[plan],30.,self.base,self.base,self.model,
                                        self.limits,{},300.,None,lambda:None,lambda _:None)
            first,quick=next(candidates)
            original,slow=next(candidates)
            local.assert_not_called()
        self.assertLess(first["seconds"],original["seconds"])
        np.testing.assert_array_equal(quick["_side_joints"],q+1)
        np.testing.assert_array_equal(slow["_side_joints"],q)
        self.assertTrue(quick["spray_on"].all())
        self.assertFalse(quick["executable"])
        self.assertNotIn("passed",quick)
