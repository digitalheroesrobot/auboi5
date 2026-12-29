import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from core.cell_plan import make_plan, Partition, manual_override, measurement, workload
from core.cell_areas import allocate
from core.paintable_area import direction_batch, directions, inspect_positions
from core.aubo_workplace import STATIONS
from Compute_Backend import get_backend
from test_standard_special_patterns import PROFILE

V=np.array([[0.,0,0],[90,0,0],[0,90,0],[200,0,0],[280,0,0],[200,80,0]])
F=np.array([[0,1,2],[3,4,5]])
P=np.array([[10.,10,0],[60,10,0],[210,10,0]])
M=dict(workspace_x_min_m=.1,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
def scan():
    return dict(points_mm=P,face_ids=np.array([0,0,1]),normals=np.tile([0.,0,1],(3,1)),
        patch_ids=np.array([1,1,2]),weights_mm2=np.array([2000.,2050,3200]),
        selected_area_mm2=7250.,passed=np.array([True,False,True]),robot_base=np.eye(4),
        model_sha256="a",workplace_sha256="b",robot_name="robot2",joint_names=list("abcdef"),standoff_mm=50.)


class Plan(TestCase):
    def setUp(self):
        self.ctx = dict(vertices=V,faces=F,product=np.eye(4))
        r = scan()
        r.update(draft_owner_index=np.array([0,1,-1]),passed=np.eye(3,dtype=bool),
                 robot_model_sha256="a",workplace_sha256=np.array(["b","b","b"]))
        r["patch_ids"][:] = 1
        r["passed"][2,2] = False
        self.r = r
        self.members, self.plan = make_plan(r,self.ctx,PROFILE,M)
        self.plan = json.loads(json.dumps(self.plan))

    def test_persisted_subregions(self):
        self.assertEqual(self.members,{1:("robot1","robot2")})
        for i in range(2):
            mask = Partition(self.plan,[1,1],STATIONS[i],scan(),self.plan["context"])
            np.testing.assert_equal(mask.contains(P,np.array([0,0,1])), np.eye(3,dtype=bool)[i])
            self.assertFalse(mask.contains(P[:1],[-1])[0])
        self.assertIsNone(manual_override(self.plan,{1}))
        with self.assertRaises(ValueError):
            Partition(self.plan,[1,1],"robot1",scan(),"different")
        with self.assertRaises(ValueError):
            Partition(self.plan,[1,1],"robot1",dict(scan(),model_sha256="x"),self.plan["context"])

    def test_one_geometry_for_three_stations(self):
        cache = {}
        data = dict(profile=dict(standoff_mm=100,gun_collision_clearance_mm=2),
                    selected={1},labels=[1,2],allowed=[True,False],spacing_mm=200,
                    robot_base=np.eye(4),_geometry_cache=cache)
        def simulated(req,*args):
            return dict(robot_model_sha256="m",workplace_sha256="s",joint_names=list("abcdef"),
                        checks=[dict(status="unresolved",failures={"ik":1}) for _ in req["flange_regions"]["rows"]])
        with patch("core.aubo_atx.validate_profile"),patch("core.aubo_atx.run_scan",side_effect=simulated) as scans, \
             patch("core.paintable_area.visible_axes",return_value=([],{"ik":1})) as probe:
            for name in STATIONS:
                inspect_positions(self.ctx,dict(data,robot_name=name),[0],Event(),lambda _:None)
        self.assertEqual(scans.call_count,3)
        self.assertEqual(probe.call_count,len(cache["samples"][0]))

    def test_axes(self):
        normals = np.random.default_rng(7).normal(size=(500,3))
        normals /= np.linalg.norm(normals,axis=1)[:,None]
        axes = direction_batch(normals,get_backend("cpu"))
        np.testing.assert_allclose(axes,[list(directions(n)) for n in normals],atol=1e-14)

    def test_time_and_window(self):
        phase = dict(context="k",verified_mm2=100.,conveyor=30.,requested=100.,
                     model="a",signature="b",method="flange",target_patches=[1])
        records = []
        for name,seconds in zip(STATIONS,[2.,1.,3.]):
            replay = dict(time_s=[0,seconds],origin_x_mm=[0,seconds*30.])
            r = dict(phase2=dict(phase,robot=name),at4=dict(region_display=replay))
            records.append(measurement(r))
            replay["origin_x_mm"][1]+=5
            self.assertIsNone(measurement(r))
        rates = workload(records, dict(model_sha256="a",workplace_sha256=["b"]*3),M,100)
        np.testing.assert_allclose(rates,[.02,.01,.03])
        starts = np.zeros((3,1))
        def decide():
            return allocate([1],[100.],np.ones((3,1),bool),[],(rates,starts,5.))[0][0]
        self.assertEqual(decide(),1)
        starts[1,0]=4.9
        self.assertEqual(decide(),0)

    def test_forecast_conveyor_idle_and_load(self):
        from core.cell_plan import forecast
        r = forecast(np.array([0,0,1,-1]), np.array([2.,3.,2.,1.]),
                     (np.ones(3),np.array([[0.,7.,0.,0.],[0.,0.,2.,0.],[0.,0.,0.,0.]]),9.))
        np.testing.assert_equal(r["active_s"],[5.,2.,0.])
        np.testing.assert_equal(r["finish_s"],[10.,4.,0.])
        np.testing.assert_equal(r["overrun_s"],[1.,0.,0.])
        np.testing.assert_equal(r["idle_s"],[5.,2.,0.])
