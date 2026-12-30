"""Offline checks for ATX station selection and ATXX incremental search."""
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from core import atxx, atxx_auto, integrated_f6
from core.atx_route_draft import select_sampled_groups
from test_atxx import item


class SearchTests(TestCase):
    def test_repeated_windows_and_missing_station(self):
        for method in ("internal_circular", "contour", "planar_circle"):
            poses = [dict(group_id=1, surface_id=7, pose_id=i) for i in range(6)]
            data = dict(world_x_m=list(range(7)), poses=poses, surface_groups={"7":1},
                        surface_methods={"7":method}, stations=[
                            dict(index=i, solutions=[dict(pose_index=j) for j in (0,1,3,4,5)])
                            for i in (0,1,3,4,5,6)])
            def select(**kwargs):
                return select_sampled_groups(data, availability={1:dict(total=6)}, **kwargs)
            route, = select(selected_windows={})["groups"]
            self.assertEqual((route["start_x_m"],route["end_x_m"]), (3,6))
            self.assertEqual(route["covered_pose_ids"],
                             [3,4,5] if method=="internal_circular" else [0,1,3,4,5])
            self.assertFalse(select(selected_windows={1:(0,6)})["groups"])
            for p in poses:
                p["special_kind"] = method
            self.assertFalse(select(selected_windows={})["groups"])

    def test_incremental_matches_exhaustive(self):
        rng = np.random.default_rng(92)
        bank = {k:[] for k in ("hole","flange","large_opening","visible_side")}
        for side_last in (False,True):
            for values in bank.values():
                values.clear()
            tried = set()
            for wave in range(9):
                added = set()
                for i,k in enumerate(bank):
                    if wave and i!=wave%4:
                        continue
                    start = int(rng.integers(100))*10+wave
                    c = item(k,start,start+15, rng.random())
                    bank[k].append(c)
                    added.add(c["payload_id"])
                def ranks(**kwargs):
                    return [r for r,_ in atxx.schedules(bank,30.,np.ones(6),tried,
                                                        side_last=side_last,**kwargs)]
                expected = ranks()
                self.assertEqual(ranks(added=added), expected)
                tried.update(r[-1] for r in expected)
            self.assertTrue(tried)
            with self.assertRaises(InterruptedError):
                atxx.schedules(bank,30.,np.ones(6),set(),stop=interrupt_search)

    def test_fixed_anchors_and_nested_gaps(self):
        widths = dict(hole=100.,flange=50.,visible_side=100.)
        starts = dict(hole=50.,flange=800.,visible_side=600.)
        options = list(atxx_auto.pack(widths,starts,0.,900.,30.,np.full(6,3.),
                                      fixed={"hole","visible_side"}))
        self.assertTrue(options)
        for plan in options:
            self.assertEqual(plan["hole"],(50.,150.))
            self.assertEqual(plan["visible_side"],(600.,700.))
            self.assertTrue(150.<plan["flange"][0]<plan["flange"][1]<600.)
        occupied = [item("hole",100,600),item("flange",350,400)]
        self.assertEqual(list(atxx._gaps(0,900,occupied)),[(600,900),(0,100)])

    def test_sparse_patch_ids_and_incomplete_replay(self):
        ctx = dict(vertices=None,faces=None,profile=dict(spray_cone_angle_deg=60,standoff_mm=80),
                   labels=np.array([2,900000,2]))
        geom = (None,np.arange(3),np.array([7.,3.,1.]),None,None)
        for method in ("hole","flange","large_opening"):
            with patch.object(integrated_f6,"geometry",{method:geom,"cad":None},create=True), \
                    patch("core.fast_paint_coverage.cone_hit_indices",return_value=[0,1]), \
                    patch("core.compute_backend.get_backend",return_value=None):
                def replay(n):
                    return integrated_f6.coverage(ctx,None,method,[2,900000],np.zeros((n,3)),
                                                  [[0.,0.,0.,1.]],Event())
                self.assertEqual(replay(1),{"2":.875,"900000":1.})
                with self.assertRaises(ValueError):
                    replay(2)


def interrupt_search():
    raise InterruptedError
