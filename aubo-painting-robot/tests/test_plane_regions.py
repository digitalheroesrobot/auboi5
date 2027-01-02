import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from core.plane_regions import (edit, refine, restore, planes, restrict, display_regions,
                                plane_equation, incomplete)


def area(v, f):
    a, b, c = v[f].transpose(1,0,2)
    return np.linalg.norm(np.cross(b-a,c-a), axis=1).sum()/2


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[-50,-20,0],[50,-20,0],[50,20,0],[-50,20,0]], float)
        self.f = np.array([[0,1,2],[0,2,3]])
        self.mesh = SimpleNamespace(vertices=self.v,faces=self.f)
        self.labels = np.array([7,7])
        self.owners, self.rules = {}, {}

    def assign(self, robot, sign, overlap=20, remove=False):
        plane = plane_equation(0,sign,overlap,1) if sign else None
        self.owners, self.rules, _ = edit(self.v,self.f,self.labels,self.owners,self.rules,
                                          {7},robot,remove,plane)

    def test_two_robots_share_only_overlap(self):
        self.assign('robot1',1)
        self.assertEqual(incomplete(self.mesh,self.labels,self.rules,self.owners), {7})
        self.assign('robot2',-1)
        self.assertFalse(incomplete(self.mesh,self.labels,self.rules,self.owners))
        self.assertEqual(restore(json.loads(json.dumps(self.rules)),self.owners),self.rules)
        v,f,parent = refine(self.v,self.f,planes(self.rules))
        self.assertAlmostEqual(area(v,f),4000)
        a,b = [restrict(np.ones(len(f),bool),v,f,self.labels[parent],self.rules,r)
               for r in ('robot1','robot2')]
        self.assertAlmostEqual(area(v,f[a]),2400)
        self.assertAlmostEqual(area(v,f[b]),2400)
        self.assertAlmostEqual(area(v,f[a&b]),800)
        self.assertTrue((a|b).all())
        self.assertEqual(len(self.f),2)
        self.assertEqual(len(self.v),4)

    def test_zero_overlap_and_repeated_edits(self):
        self.assign('robot1',1,0)
        self.assign('robot1',1,0)
        self.assertEqual(len(self.rules[7]['robot1']),1)
        self.assign('robot1',-1,0)
        self.assertFalse(self.rules)
        self.assign(None,1,0)
        v,f,_,keep,_=display_regions(self.mesh,self.labels,self.owners,self.rules,None,None,None,'robot1',())
        self.assertAlmostEqual(area(v,f[keep]),2000)
        self.assertLessEqual(v[f[keep],0].max(),0)
        self.assign(None,None)
        self.assertEqual((self.owners,self.rules),({},{}))

    def test_cad_axes_and_units(self):
        np.testing.assert_allclose(plane_equation(1,1,20,1000),(0,1,0,.01))
        np.testing.assert_allclose(plane_equation(0,-1,20,1000),(-1,0,0,.01))

    def test_split_along_existing_vertices(self):
        v,f,parent=refine(self.v,self.f,[(.4,1.,0.,0.)])
        self.assertAlmostEqual(area(v,f),4000)
        self.assertTrue(np.all(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])[:,2]>0))
        self.assertEqual(set(parent),{0,1})

    def test_automatic_planning_uses_same_geometry_for_all_robots(self):
        self.assign('robot1',1)
        self.assign('robot2',-1)
        path=Path(__file__).resolve().parents[1]/'app/main_window.py'
        tree=ast.parse(path.read_text())
        methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
                 and n.name in ('_planning_regions','_robot_paintable_mask')]
        env=dict(np=np,MM_PER_UNIT={'mm':1},FACE_PAINTABLE_CANDIDATE=1)
        exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),'exec'),env)
        ui=type('Main',(),{m.name:env[m.name] for m in methods})()
        ui._eligible_painting_areas=lambda:{7}
        ui.coordinate_unit='mm'
        ui.current_mesh=self.mesh
        ui.painting_area_assignments=self.owners
        ui.reference_plane=SimpleNamespace(rules=self.rules)
        ui.current_stage1_result={'patch_labels':self.labels}
        ui.current_stage2_result={'face_status_labels':[1,1]}
        v,f,labels,target=ui._planning_regions(combined=True)
        self.assertAlmostEqual(area(v,f[target]),4000)
        for robot in ('robot1','robot2'):
            ui.selected_robot=robot
            vr,fr,lr,mask=ui._planning_regions(f6=True)
            np.testing.assert_array_equal(vr,v)
            np.testing.assert_array_equal(fr,f)
            np.testing.assert_array_equal(lr,labels)
            self.assertAlmostEqual(area(vr,fr[mask]),2400)
            route, active = ui._planning_regions(recording=True)
            np.testing.assert_array_equal(route.faces, fr)
            np.testing.assert_array_equal(route.vertices, vr)
            np.testing.assert_array_equal(active, mask)

    def test_trajectory_entry_refreshes_robot_colors_at_zero_overlap(self):
        from unittest.mock import Mock
        from core.painting_geometry import route_exclusion_rgb
        self.assign("robot1", 1, 0)
        self.assign("robot2", -1, 0)
        path = Path(__file__).resolve().parents[1] / "app/main_window.py"
        methods = [n for n in ast.walk(ast.parse(path.read_text()))
                   if isinstance(n, ast.FunctionDef) and n.name in
                   ("_planning_regions", "_robot_paintable_mask", "_start_interactive_spray_path")]
        env = dict(np=np, MM_PER_UNIT={"mm": 1}, FACE_PAINTABLE_CANDIDATE=1,
                   _calculate_spray_footprint=lambda *_: dict(included_angle_deg=30))
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), env)
        ui = type("Main", (), {m.name: env[m.name] for m in methods})()
        ui.current_mesh = self.mesh
        ui.coordinate_unit = "mm"
        ui._operation_running = False
        ui.viewer = Mock(_interactive_spray_active=False)
        ui.reference_plane = SimpleNamespace(rules=self.rules)
        ui.painting_area_assignments = self.owners
        ui._source_unit_ready = lambda: True
        ui._eligible_painting_areas = lambda: {7}
        ui.current_stage1_result = dict(patch_labels=self.labels)
        ui.current_stage2_result = dict(face_status_labels=[1, 1])
        ui.robot_settings = dict(waypoint_spacing_mm=1)
        ui._get_current_spray_parameters = lambda: dict(sprayer_profile={}, standoff_mm=100, coating_process={})
        ui._refresh_workflow_ui, ui.status_bar, ui.analysis_summary = Mock(), Mock(), Mock()
        for robot, sign in (("robot1", 1), ("robot2", -1)):
            ui.selected_robot = robot
            ui._start_interactive_spray_path()
            args = ui.viewer.start_interactive_spray_path.call_args.kwargs
            mesh, excluded = args["route_mesh"], args["excluded_face_mask"]
            rgb = route_exclusion_rgb(np.zeros((len(mesh.faces), 3)), excluded)
            red = (rgb == [255, 48, 48]).all(axis=1)
            self.assertAlmostEqual(mesh.area_faces[~red].sum(), 2000)
            self.assertTrue((sign * mesh.triangles[~red, :, 0] >= 0).all())
            self.assertIs(ui.current_mesh, self.mesh)

    def test_recording_preserves_step_face_and_interpolates_uv(self):
        from core.plane_regions import recording_mesh
        self.assign("robot1", 1, 0)
        self.assign("robot2", -1, 0)
        v, f, parent = refine(self.v, self.f, planes(self.rules))
        self.mesh._step_brep_context = dict(triangle_face_ids=np.array([10, 11]),
            triangle_uv_valid=np.ones(2, bool), triangle_uvs=self.v[self.f, :2])
        route = recording_mesh(self.mesh, v, f, parent)
        context = route._step_brep_context
        np.testing.assert_array_equal(context["triangle_face_ids"], 10 + parent)
        np.testing.assert_allclose(context["triangle_uvs"], v[f, :2], atol=1e-10)
        self.assertEqual(len(self.mesh.faces), 2)
        self.assertIs(recording_mesh(self.mesh, self.v, self.f, np.arange(2)), self.mesh)

    def test_whole_methods_survive_mixed_plane_selection(self):
        from core.painting_geometry import surface_ownership
        from core.plane_regions import reconcile
        from unittest.mock import Mock
        catalogue = dict(patches=[
            dict(patch_id=7, surface_type="visible_side"),
            dict(patch_id=8, surface_type="flange"),
            dict(patch_id=9, surface_type="hole"),
            dict(patch_id=10, surface_type="large_opening"),
            dict(patch_id=11, surface_type="flange", attached_to=8),
            dict(patch_id=12, surface_type="visible_side", rear_flange=True)])
        sides, whole = surface_ownership(catalogue)
        self.assertEqual(sides, {7,12})
        self.assertEqual(whole, {8,9,10,11})
        labels = np.repeat(np.arange(7,13),2)
        mesh = SimpleNamespace(vertices=self.v, faces=np.tile(self.f, (6,1)))
        path = Path(__file__).resolve().parents[1]/"app/main_window.py"
        names = {"_assign_selected_painting_area","_planning_regions","_robot_paintable_mask"}
        methods = [n for n in ast.walk(ast.parse(path.read_text()))
                   if isinstance(n,ast.FunctionDef) and n.name in names]
        env=dict(np=np,MM_PER_UNIT={"mm":1},FACE_PAINTABLE_CANDIDATE=1,STAGE_SURFACE_IDENTIFICATION=2)
        exec(compile(ast.Module(body=methods,type_ignores=[]),str(path),"exec"),env)
        ui=type("Main",(),{m.name:env[m.name] for m in methods})()
        ui.current_stage1_result={"patch_labels":labels}
        ui.current_stage2_result={"face_status_labels":np.ones(len(labels))}
        ui.active_stage=2
        ui.current_mesh=mesh
        ui.coordinate_unit="mm"
        ui.stage_completed={}
        ui._f6_plan=None
        ui._painting_area_editable=lambda:True
        ui._eligible_painting_areas=lambda:sides|whole
        ui._visible_area_selection=lambda:(sides|whole)-{11}
        ui._effective_geometry_groups=lambda:catalogue
        ui.painting_area_assignments={}
        ui.reference_plane=Mock(rules={})
        ui.reference_plane.overlap.value.return_value=20
        for attr in ("_save_painting_areas","_refresh_patch_progress","_refresh_workflow_ui",
                     "_show_surface_identification_summary","status_bar","_refresh_area_display"):
            setattr(ui,attr,Mock())
        for sign,robot in [(1,"robot1"),(-1,"robot2")]:
            plane=(sign,0.,0.,10.)
            ui.reference_plane.equation.return_value=plane
            ui._assign_selected_painting_area(robot)
            rules=ui.reference_plane.rules
            owners=ui.painting_area_assignments
            self.assertEqual(set(rules),sides)
            for pid in whole:
                self.assertEqual(owners[pid],(robot,))
            v,f,parent,mask,_=display_regions(mesh,labels,owners,rules,sides|whole,
                                             plane,None,"all",(),sides)
            for pid in whole|sides:
                self.assertAlmostEqual(area(v,f[mask & (labels[parent]==pid)]),2400 if pid in sides else 4000)
        for robot in ("robot1","robot2"):
            ui.selected_robot=robot
            v,f,ids,mask=ui._planning_regions(f6=True)
            for pid in whole:
                np.testing.assert_array_equal(f[ids==pid],self.f)
                self.assertEqual(int(mask[ids==pid].sum()),2 if robot=="robot2" else 0)
            for pid in sides:
                self.assertAlmostEqual(area(v,f[mask & (ids==pid)]),2400)
        ui._assign_selected_painting_area("robot1",patch_id=11)
        for pid in (8,11):
            self.assertEqual(ui.painting_area_assignments[pid],("robot1",))
        ui._assign_selected_painting_area(None,patch_id=9)
        self.assertNotIn(9,ui.painting_area_assignments)
        catalogue["patches"][0]["surface_type"]="hole"
        result,kept,conflicts=reconcile(catalogue,owners,rules)
        self.assertEqual(conflicts,{7})
        self.assertNotIn(7,result)
        self.assertEqual(set(kept),{12})
        result,kept,conflicts=reconcile(catalogue,{7:("robot1",)},{7:rules[7]})
        self.assertEqual((result,kept,conflicts),({7:("robot1",)},{},set()))
