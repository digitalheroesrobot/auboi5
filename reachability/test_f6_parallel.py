"""Offline tests for station-local parallel geometry and joined openings."""
from threading import Barrier, Event, get_ident
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from core.f6_parallel import ordered_map, lanes
from core.f6_station import tasks
from core.f6_openings import inspect
from core.standard_special_patterns import design_special_guides
from test_standard_special_patterns import PROFILE, flange_mesh, bore_mesh
from test_cavity_selection import pocket


def doubled(mesh):
    v,f,labels=mesh
    return np.vstack((v,v+[500.,0.,0.])),np.vstack((f,f+len(v))),np.r_[labels,labels+16]


class ParallelTests(TestCase):
    def test_workers(self):
        sync=Barrier(2,timeout=5)
        def fn(i):
            sync.wait()
            return i,get_ident()
        rows=list(ordered_map(fn,[4,2],2,lambda:None))
        self.assertEqual([i for i,_ in rows],[4,2])
        self.assertNotEqual(rows[0][1],rows[1][1])
        with patch("core.f6_parallel.capacity",return_value=8):
            self.assertEqual(lanes(4,1000),2)
            self.assertEqual(lanes(2,600000),1)

    def compare(self,mesh,kind):
        v,f,labels=doubled(mesh)
        methods={17:kind,1:kind}
        views={i:dict(parallel=True,direction=np.array([0.,0.,1.])) for i in methods}
        def guides(workers):
            event=Event()
            event.guide_workers=workers
            return design_special_guides(v,f,labels,np.isin(labels,[1,17]),set(methods),
                    methods,{1:4,17:4},PROFILE,5.,event,lambda _:None,hole_entry_views=views)[0]
        a,b=guides(1),guides(2)
        self.assertEqual([r["surface_id"] for r in b],[1,17])
        for x,y in zip(a,b):
            for key in ("nozzle_mm","quat_xyzw","spray_on"):
                np.testing.assert_array_equal(x[key],y[key])

    def test_bores(self):
        self.compare(bore_mesh(depth=20.),"hole")

    def test_flange(self):
        self.compare(flange_mesh(),"flange")

    def test_two_entrances(self):
        v,f,labels=doubled(pocket())
        labels=np.where(labels==10,27,labels)
        base=np.eye(4)
        base[2,3]=1.
        ctx=dict(vertices=v,faces=f,labels=labels,product=np.eye(4),bases={"robot1":base},
                 methods={str(i):"large_opening" if i in (26,27) else "visible_side"
                          for i in np.unique(labels)})
        mask=np.ones(len(f),bool)
        work=tasks(ctx,"robot1",mask,lambda:None)
        self.assertEqual(set(work),{"large_opening"})
        ids,views=work["large_opening"]
        self.assertEqual(ids,{26,27})
        event=Event()
        event.guide_workers=2
        with patch("core.cavity_motion.check_open_orbit",side_effect=lambda info,route,*a:route):
            route=inspect(v,f,labels,mask,views["entrances"],PROFILE,5.,event,print,
                          np.eye(4),base,({},100.,300.),"robot1",lambda:None)
        self.assertTrue(route["spray_on"].all())
        points=route["nozzle_mm"]
        self.assertGreater(np.ptp(points[:,0]),500.)
        self.assertGreater(points[:,2].max(),20.)
        self.assertLessEqual(np.linalg.norm(np.diff(points,axis=0),axis=1).max(),2.00001)
        mask[0]=False
        with self.assertRaisesRegex(ValueError,"unapproved"):
            tasks(ctx,"robot1",mask,lambda:None)

    def test_visibility_reuse_always_rescans_station(self):
        from core.f6_regions import assess
        from test_f6_regions import V,F,scan
        event=Event()
        event.geometry_samples={}
        calls=[]
        def inspect_positions(ctx,data,positions,event,progress):
            cache=data["_geometry_cache"]
            calls.append((positions[0],bool(cache)))
            cache["samples"]=True
            report=scan()
            report["passed"][:]=True
            return [(None,None,None,report)]
        data=dict(robot_name="robot1",selected={1,2},allowed=np.ones(2,bool),spacing_mm=5.)
        with patch("core.paintable_area.inspect_positions",inspect_positions):
            for x in [100,150,200]:
                if x==200:
                    data["spacing_mm"]=2.5
                assess(dict(vertices=V,faces=F),data,[x],event,lambda _:None)
        self.assertEqual(calls,[(100,False),(150,True),(200,False)])
