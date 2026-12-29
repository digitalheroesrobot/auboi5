from threading import Event
from unittest.mock import patch
import unittest
import numpy as np
from core.f6_regions import (Regions, current, merge, stations, run, GROUP, metrics,
                             front_arcs, nonsingular)
from core.fast_paint_coverage import VTKSurface
from test_standard_special_patterns import PROFILE
from test_d1_vertical import fixture
import test_f_replay

V=np.array([[0.,0,0],[90,0,0],[0,90,0],[200,0,0],[280,0,0],[200,80,0]])
F=np.array([[0,1,2],[3,4,5]])
P=np.array([[10.,10,0],[60,10,0],[210,10,0]])
Q=np.tile([1.,0,0,0],(3,1))
M=dict(workspace_x_min_m=.1,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
def scan():
    return dict(points_mm=P,face_ids=np.array([0,0,1]),normals=np.tile([0.,0,1],(3,1)),
        patch_ids=np.array([1,1,2]),weights_mm2=np.array([2000.,2050,3200]),
        selected_area_mm2=7250.,passed=np.array([True,False,True]),robot_base=np.eye(4),
        model_sha256="a",workplace_sha256="b",robot_name="robot2",joint_names=list("abcdef"),standoff_mm=50.)

def region():
    r=scan()
    return Regions("flange",r,r["passed"],V,F,[100],dict(spray_cone_angle_deg=45))

class TestRegions(unittest.TestCase):
    def test_components_partial_and_areas(self):
        a=region()
        self.assertEqual(len(a.components),2)
        np.testing.assert_array_equal(a.contains(P,np.array([0,0,1])),a.ok)
        summary=a.summary({})
        self.assertIsNone(summary["verified_mm2"])
        self.assertEqual(summary["unresolved_mm2"],2050.)
        self.assertIn("unchecked",metrics(dict(phase2=summary)))
        summary=a.summary(dict(at4=dict(region_hits=np.array([1,1,0],bool))))
        self.assertEqual(summary["verified_mm2"],2000.)
        self.assertEqual(summary["remaining_mm2"],5250.)

    def test_station_union_stale_rejection(self):
        r=scan()
        self.assertTrue(merge([r,dict(r,passed=~r["passed"])]).all())
        for field in ("workplace_sha256","model_sha256","robot_name"):
            with self.assertRaises(ValueError):merge([r,dict(r,**{field:"changed"})])
        base=np.eye(4)
        base[0,3]=.75
        xs=stations(V,F,base,np.eye(4),M)
        self.assertAlmostEqual(xs[0],610.)
        self.assertTrue(all(100<=x<=1000 for x in xs))

    def test_real_cad_first_hit_and_partial_arc(self):
        a=region()
        s=VTKSurface(V,F,PROFILE,1.,solid_gun=True)
        path=dict(display_mm=P+[0,0,50],world_quat_xyzw=Q,flange_standoff_mm=50.)
        with self.assertRaisesRegex(ValueError,"sample 1"):
            a.check(path,np.eye(4),s,lambda:None)
        path["display_mm"][1]=[15.,10.,50.]
        np.testing.assert_array_equal(a.check(path,np.eye(4),s,lambda:None,dense=True),a.ok)
        g=dict(nozzle_mm=np.array([[10.,10,50],[15,10,50],[60,10,50]]),quat_xyzw=Q,spray_on=np.ones(3,bool))
        token=current.set(a)
        try:
            arcs=front_arcs([g],s,50.,lambda:None)
            self.assertEqual(len(arcs[0]["nozzle_mm"]),2)
            g["spray_on"][1]=False
            with self.assertRaises(ValueError):front_arcs([g],s,50.,lambda:None)
        finally:current.reset(token)

    def test_worker_refines_and_resets(self):
        seen=[]
        def inspect(ctx,data,x,event,progress):
            seen.append(data["spacing_mm"])
            r=scan()
            if not data["allowed"][1]:
                for key in ("points_mm","face_ids","normals","patch_ids","weights_mm2","passed"):
                    r[key]=r[key][:2]
            return [(None,None,None,r) for _ in x]
        def analyse(*args,**kwargs):
            self.assertIsNotNone(current.get())
            return dict(status="FLANGE_INSPECTION")
        with patch("core.paintable_area.inspect_positions",inspect):
            result=run(analyse,"flange",None,V,F,np.array([1,2]),np.ones(2,bool),{1,2},{},
                dict(spray_cone_angle_deg=60),5.,Event(),lambda _:None,product=np.eye(4),
                robot_base=np.eye(4),vertical_config=(M,100,300),robot_name="robot2")
        self.assertEqual(set(seen),{2.5,5.})
        self.assertIsNone(current.get())
        self.assertEqual(result["phase2"]["selected_mm2"],7250.)

    def test_full_jacobian_and_method_groups(self):
        self.assertFalse(nonsingular(fixture(),np.zeros((2,6)),lambda:None))
        case=test_f_replay.ReplayTest()
        case.setUp()
        self.assertTrue(nonsingular(case.model,case.q,lambda:None))
        groups=set()
        for kind in GROUP:
            a=region()
            a.kind=kind
            token=current.set(a)
            try:
                group,_,settings=case.export()
                self.assertEqual(settings["current_x"],0.)
                groups.add(group["group_id"])
                self.assertTrue(all(r["spray_on"] for r in group["validated_job"]["source_records"]))
            finally:current.reset(token)
        self.assertEqual(len(groups),4)

    def test_large_opening_targets_shell_and_retains_original_collision_mesh(self):
        from test_cavity_selection import pocket, VIEW
        v,f,labels=pocket()
        def assessment(ctx,data,*args):
            self.assertEqual(set(np.flatnonzero(data["allowed"])),set(range(10)))
            self.assertIs(ctx["faces"],f)
            r=scan()
            return r,r["passed"]
        with patch("core.f6_regions.assess",assessment),patch("core.big_hole.analyse",
                side_effect=[dict(reason="opening not cleared"),dict(status="CAVITY_INSPECTION",attempts=[])]) as call:
            result=run(None,"large_opening",VIEW,v,f,labels,np.ones(len(f),bool),{10},{},
                       PROFILE,5.,Event(),lambda _:None,product=np.eye(4),robot_base=np.eye(4),
                       vertical_config=(M,100,300),robot_name="robot2")
        self.assertTrue(call.call_args_list[0].kwargs["cavity_contour"])
        self.assertTrue(call.call_args_list[1].kwargs["surface_offset"])
        self.assertNotIn("at4",result)

    def test_reverse_keeps_bore_depth_tilt_and_entry(self):
        from core.standard_special_patterns import _hole_orbit
        from core.f6_regions import reverse_bores
        g=_hole_orbit(2,np.zeros(3),np.array([0.,0.,1.]),np.eye(3)[:,:2],15.,5.,Event(),90.)
        alt=reverse_bores([g])[0]
        ring=np.asarray(g["phases"])=="ring"
        np.testing.assert_allclose(alt["nozzle_mm"][~ring],g["nozzle_mm"][~ring])
        np.testing.assert_allclose(alt["nozzle_mm"][ring],g["nozzle_mm"][ring][::-1])
        np.testing.assert_allclose(alt["nozzle_mm"][ring,2],25.)
        np.testing.assert_allclose(alt["direction"][ring,2],np.cos(np.radians(10.)))
        self.assertTrue(alt["spray_on"].all())

    def test_no_reachable_sample_never_runs_generator(self):
        from unittest.mock import Mock
        analyser=Mock()
        with patch("core.f6_regions.assess",return_value=(scan(),np.zeros(3,bool))):
            result=run(analyser,"visible_side",None,V,F,np.array([1,2]),np.ones(2,bool),{1,2},{},
                       PROFILE,None,Event(),lambda _:None,product=np.eye(4),robot_base=np.eye(4),
                       vertical_config=(M,100,300),robot_name="robot2")
        analyser.assert_not_called()
        self.assertFalse(result["executable"])
        self.assertEqual(result["phase2"]["paintable_mm2"],0)

    def test_at4_import_runs_final_region_check(self):
        case=test_f_replay.ReplayTest()
        case.setUp()
        a=region()
        token=current.set(a)
        try:
            with patch.object(a,"check",return_value=a.ok) as check:
                case.test_roundtrip()
                self.assertTrue(check.call_args.kwargs["dense"])
        finally:
            current.reset(token)
