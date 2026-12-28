import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from core.side_cycle import hits,clear_segments
from core.side_scope import normal_directions
from core.side_reschedule import _passes
from core.side_vertical_screen import screen


class AdaptiveSideTests(unittest.TestCase):
    def test_moving_first_hit(self):
        row=dict(seconds=1.,low=0.,high=20.,axis=[0,-1,0],y=100.)
        points=np.array([[0.,0.,0.],[0.,0.,20.],[0.,0.,500.],[0.,0.,10.]])
        normals=np.tile([0.,1.,0.],(4,1))
        normals[-1]*=-1
        for up in [True,False]:
            valid,p=hits(row,up,2.,points,normals,60.,30.,.5,5.,lambda:None)
            self.assertEqual(valid.tolist(),[True,True,False,False])
            np.testing.assert_allclose(p[:2],[[0.,100.,0 if up else 20]]*2)

    def test_direction_tracks_rotated_normal(self):
        for sign in (-1,1):
            n=np.array([[.6,.8*sign,0],[0,sign,0]])
            directions=normal_directions(n,np.array([3.,1.]),sign)
            np.testing.assert_allclose(directions[0],n[0])
            self.assertTrue(all(sign*v[1]>0 for v in directions))

    def test_alignment_uses_actual_stroke_offset(self):
        row=dict(left=0,xmax=0)
        item=dict(start_s=4.,end_s=6.,section={},offset_x=30.)
        plan=dict(relative_speed=0.,reference_s=[0.,10.],seconds=2.,schedule=[item])
        for x in (60.,110.):
            options=_passes(dict(x=x,rows=[row]),plan,10.)
            self.assertIn((x-30.)/10.,next(options)[1])

    def test_station_outside_initial_shortlist(self):
        rows=[dict(index=i,area=50.,xmin=0.,xmax=0.) for i in range(2)]
        data=dict(multi=dict(owner=np.arange(2)),auto=dict(area=100.))
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=.5,
                    workspace_x_resolution_mm=10.,workspace_conveyor_speed_mm_s=30.)
        def branch(model,inv,x,row,*args):
            if row["index"]==1 and x!=370.:return None
            return dict(seconds=1.,margin=1.,demand=x)
        with patch.dict(sys.modules,{"core.side_tool":SimpleNamespace(solver_frame=lambda _:None)}), \
             patch("core.side_vertical_screen.bands",return_value=rows), \
             patch("core.side_vertical_screen.branch",side_effect=branch):
            result=screen(data,np.eye(4),np.eye(4),motion,100.,300.,None,np.ones((2,6)),lambda:None,lambda _:None)
        self.assertEqual(result["x"],370.)
        self.assertEqual(result["percent"],100.)

    def test_batch_visibility_matches_scalar(self):
        from core.fast_paint_coverage import VTKSurface
        v=np.array([[-20.,-20.,0],[20.,-20.,0],[0.,20.,0]])
        surface=VTKSurface(v,np.array([[0,1,2]]),{},1.)
        p=np.tile([0.,0.,100.],(4,1))
        q=np.array([[0.,0.,0.],[0.,0.,-10.],[0.,0.,100.],[80.,0.,-10.]])
        expected=[surface.clear_to_plane(a,b) for a,b in zip(p,q)]
        self.assertEqual(clear_segments(surface,p,q,lambda:None).tolist(),expected)
