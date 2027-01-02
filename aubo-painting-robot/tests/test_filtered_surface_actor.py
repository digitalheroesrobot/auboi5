"""Verify actual VTK render passes without creating a desktop window."""
import ast
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np


class FilteredActorTest(unittest.TestCase):
    def test_depth_writing_actor_and_original_pick_ids(self):
        import pyvista as pv
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer
        path = Path(__file__).resolve().parents[1]/"ui/viewer_3d.py"
        names = {"_to_polydata", "_split_filtered_surface_colors",
                 "_refresh_surface_picker_colors", "set_surface_robot_assignments",
                 "set_selected_patch"}
        nodes = [n for n in ast.walk(ast.parse(path.read_text()))
                 if isinstance(n,ast.FunctionDef) and n.name in names]
        ns = {"np":np, "pv":pv}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns)
        view = type("Viewer",(),{k:ns[k] for k in names})()
        mesh = pv.Cube().triangulate()
        view.current_mesh = Mock(vertices=mesh.points,faces=mesh.faces.reshape(-1,4)[:,1:])
        view._surface_selection_mesh = mesh
        view._surface_selection_base_rgb = np.zeros((12,3),np.uint8)
        view.display_mode = "patches"
        view.patch_labels = np.repeat(np.arange(6),2)
        view.selected_patch_id = view._selected_surface_group = view._isolated_patch_id = None
        view._surface_excluded_ids = set()
        view.plotter = Mock(renderer=vtkRenderer())
        view._pose_actor = vtkActor()
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        view._pose_actor.SetMapper(mapper)
        key = "Surface Selection RGBA"
        mesh.cell_data[key] = np.full((12,4),255,np.uint8)
        original = mesh.faces.copy()
        owners = {0:"robot1",1:("robot1","robot2"),2:"robot2"}
        view.set_surface_robot_assignments(owners,{0,1})
        solid = view._filtered_surface_actor
        self.assertTrue(solid.GetForceOpaque())
        self.assertFalse(solid.GetPickable())
        self.assertFalse(solid.HasTranslucentPolygonalGeometry())
        cells = pv.wrap(solid.GetMapper().GetInput())
        self.assertEqual(cells.n_cells,4)
        np.testing.assert_array_equal(cells.cell_data["Assignment RGB"][0],[75,168,255])
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],[0]*4+[20]*8)
        view.set_selected_patch(0)
        self.assertFalse(view.plotter.renderer.HasViewProp(solid))
        selected = view._filtered_surface_actor
        self.assertTrue(selected.GetForceOpaque())
        cells = pv.wrap(selected.GetMapper().GetInput())
        self.assertEqual(cells.n_cells,2)
        # Focus keeps the robot ownership color.
        np.testing.assert_array_equal(cells.cell_data["Assignment RGB"][0],[75,168,255])
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],[0]*2+[20]*10)
        view.set_selected_patch(1)
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],[20]*2+[0]*2+[20]*8)
        view.set_selected_patch(None)
        solid = view._filtered_surface_actor
        self.assertEqual(solid.GetMapper().GetInput().GetNumberOfCells(),4)
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],[0]*4+[20]*8)
        view.set_surface_robot_assignments(owners,{1,2})
        self.assertFalse(view.plotter.renderer.HasViewProp(solid))
        view.set_surface_robot_assignments(owners)
        self.assertIsNone(view._filtered_surface_actor)
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],255)
        view.set_selected_patch(2)
        self.assertTrue(view._filtered_surface_actor.GetForceOpaque())
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],[20]*4+[0]*2+[20]*6)
        view.set_selected_patch(None)
        self.assertIsNone(view._filtered_surface_actor)
        np.testing.assert_array_equal(mesh.cell_data[key][:,3],255)
        np.testing.assert_array_equal(mesh.faces,original)

        # A single CAD patch crosses the YZ plane. Keep the source picker intact.
        from types import SimpleNamespace
        view.reference_plane = SimpleNamespace(active=True, rules={}, scope="all",
                                               equation=lambda: (1.,0.,0.,.1))
        view.set_selected_patch(2)
        overlay = view._filtered_surface_actor
        self.assertFalse(overlay.GetPickable())
        part = pv.wrap(overlay.GetMapper().GetInput())
        self.assertAlmostEqual(part.points[part.regular_faces,0].min(), -.1)
        self.assertAlmostEqual(part.area, .6)
        np.testing.assert_array_equal(mesh.faces, original)
        view.reference_plane.rules = {2: {"robot2": [(True,1.,0.,0.,.1)]}}
        view.reference_plane.scope = "robot2"
        view.set_selected_patch(None)
        view.set_surface_robot_assignments(owners, {2})
        assigned = pv.wrap(view._filtered_surface_actor.GetMapper().GetInput())
        self.assertAlmostEqual(assigned.area, .6)
        view.reference_plane.active = False
        view.set_surface_robot_assignments(owners)
        self.assertIsNone(view._filtered_surface_actor)
