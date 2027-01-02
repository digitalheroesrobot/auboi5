"""Immediate surface checkbox edits through the Qt signal and planning masks."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QLabel

from app.main_window import (MainWindow, SurfaceSelectionRow, DECISION_PAINT,
    STAGE_SURFACE_IDENTIFICATION, STAGE_SPRAY_TRAJECTORY, STAGE_SPRAY_SIMULATION)
from core.painting_geometry import assign_robot_area
from ui.robot_assignments import SurfaceOwners, AssignmentOverview
from ui.viewer_3d import ProductViewer


class RobotAssignment(TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"areas.json"
        self.row = SurfaceSelectionRow(7)
        self.addCleanup(self.row.close)
        self.owner = SurfaceOwners(7)
        QVBoxLayout(self.row).addWidget(self.owner)
        self.row.watch_controls()
        self.row.resize(900,80)
        self.row.show()
        self.app.processEvents()
        self.kind = "large_opening"
        mesh = SimpleNamespace(vertices=np.array([[-1.,0,0],[1.,0,0],[0.,1,0]]),
                               faces=np.array([[0,1,2]]))
        w = self.w = SimpleNamespace(
            active_stage=STAGE_SURFACE_IDENTIFICATION, stage_completed={},
            _operation_running=False, interactive_spray_path=None, _f6_plan=None,
            viewer=SimpleNamespace(set_surface_robot_assignments=Mock()),
            current_mesh=mesh, coordinate_unit="mm", current_stage1_result={"patch_labels":[7]},
            current_stage2_result={"face_status_labels":[1]},
            patch_inspection={7:dict(inspected=True,decision=DECISION_PAINT)},
            painting_area_assignments={}, area_overview=AssignmentOverview(),
            patch_row_widgets={7:dict(owner=self.owner,row=self.row,method=None,type_marker=QLabel())},
            reference_plane=SimpleNamespace(rules={},side_ids={7},follow_patch=Mock(),
                equation=lambda:(1.,0.,0.,0.),side=Mock(),overlap=Mock(value=lambda:0.)),
            _effective_geometry_groups=lambda:dict(patches=[dict(patch_id=7,surface_type=self.kind)]),
            _painting_area_storage=lambda:(self.path,"mesh"), _all_patches_inspected=lambda:True,
            patch_progress_label=QLabel(),status_bar=Mock(),_refresh_workflow_ui=Mock(),
            _show_surface_identification_summary=Mock(),_refresh_stage2_action_visibility=Mock())
        for name in ("_commit_area_assignments","_assign_selected_painting_area","_painting_area_editable","_planning_regions",
                     "_eligible_painting_areas","_robot_paintable_mask","_save_painting_areas",
                     "_refresh_patch_progress","_refresh_area_display","_filter_area_rows",
                     "_partial_areas","_refresh_area_buttons","_sync_painting_area_completion",
                     "_painting_area_ready","_painting_area_complete"):
            setattr(w,name,getattr(MainWindow,name).__get__(w))
        self.owner.changed.connect(lambda pid,r,checked:
            w._assign_selected_painting_area(r,remove=not checked,patch_id=pid))
        w._refresh_area_display()

    def test_each_robot_and_surface(self):
        w=self.w
        for self.kind in ("large_opening","flange","hole","visible_side","rear_flange"):
            for robot,box in self.owner.boxes.items():
                with self.subTest(robot=robot,kind=self.kind):
                    w.selected_robot=robot
                    QTest.mouseClick(box,Qt.LeftButton,pos=QPoint(7,box.height()//2))
                    self.assertTrue(w._planning_regions()[-1].any())
                    w.stage_completed.update({STAGE_SPRAY_TRAJECTORY:True,STAGE_SPRAY_SIMULATION:True})
                    QTest.mouseClick(box,Qt.LeftButton,pos=box.rect().center())
                    self.assertFalse(box.isChecked())
                    self.assertFalse(w._painting_area_ready())
                    self.assertFalse(w._planning_regions()[-1].any())
                    self.assertFalse(w._planning_regions(f6=True)[-1].any())
                    self.assertFalse(w._planning_regions(recording=True)[-1].any())
                    self.assertFalse(w.stage_completed[STAGE_SPRAY_TRAJECTORY])
                    self.assertFalse(w.stage_completed[STAGE_SPRAY_SIMULATION])
                    self.assertEqual(json.loads(self.path.read_text())["assignments"],{})
                    w.viewer.set_surface_robot_assignments.assert_called_with({},None)

    def test_opposite_plane_preserves_other_owner(self):
        self.kind="visible_side"
        w=self.w
        w.painting_area_assignments={7:("robot1","robot2")}
        w.reference_plane.rules={7:{"robot1":[(True,-1.,0.,0.,0.)],"robot2":[(True,1.,0.,0.,0.)]}}
        w._refresh_area_display()
        self.assertFalse(self.path.exists())
        self.owner.boxes["robot1"].click()
        self.assertEqual(w.painting_area_assignments,{7:("robot2",)})
        self.assertEqual(set(w.reference_plane.rules[7]),{"robot2"})
        w.selected_robot="robot2"
        self.assertEqual(w._planning_regions()[-1].sum(),1)
        w.selected_robot="robot1"
        self.assertFalse(w._planning_regions()[-1].any())

    def test_whole_and_split_colors_match_for_all_memberships(self):
        from core.painting_geometry import robot_area_color, robot_area_colors
        from core.plane_regions import display_regions

        robots = ("robot1", "robot2", "robot3")
        for bits in range(8):
            members = tuple(r for i, r in enumerate(robots) if bits & (1 << i))
            owners = {7: members}
            expected = list(bytes.fromhex(robot_area_color(members)[1:]))
            np.testing.assert_array_equal(robot_area_colors([7], owners), [expected])
            *_, rgb = display_regions(self.w.current_mesh, [7], owners, {}, 7,
                                      (1., 0., 0., 0.), None, "all", set())
            np.testing.assert_array_equal(rgb, [expected, expected])

    def test_linked_siblings_in_any_order(self):
        catalogue=dict(patches=[dict(patch_id=i,attached_to=7) for i in (8,9)])
        owners={p:("robot3",) for p in (7,8,9,10)}
        updated,changed=assign_robot_area(owners,{9},owners,catalogue,"robot3",remove=True)
        self.assertEqual(changed,{7,8,9})
        self.assertEqual(updated,{10:("robot3",)})

    def _build_surface_18_row(self, adjacent=False):
        from PySide6.QtWidgets import QWidget
        w = self.w
        import trimesh
        w.current_mesh = trimesh.Trimesh(w.current_mesh.vertices,w.current_mesh.faces,process=False)
        w.selected_robot = "robot3"
        w.current_stage1_result["patch_labels"] = np.array([18])
        w.patch_inspection = {18:w.patch_inspection[7]}
        w.painting_area_assignments = {18:("robot1","robot3")}
        w.reference_plane.active = True
        w.reference_plane.rules = {18:{"robot3":[(True,1.,0.,0.,0.)]}}
        w._effective_geometry_groups = lambda:dict(patches=[dict(
            patch_id=18,type="side_surface",surface_type="visible_side",group_id=4,reason="test")])
        if adjacent:
            w.current_mesh = trimesh.util.concatenate([w.current_mesh, w.current_mesh.copy().apply_translation([3,0,0])])
            w.current_stage1_result["patch_labels"] = np.array([18,19])
            w.current_stage2_result["face_status_labels"] = [1,1]
            w.patch_inspection[19] = dict(w.patch_inspection[18])
            w.painting_area_assignments[19] = ("robot1","robot3")
            w._effective_geometry_groups = lambda:dict(patches=[dict(
                patch_id=i,type="side_surface",surface_type="visible_side",group_id=4,reason="test")
                for i in (18,19)])
        w.patch_inspection_panel = QWidget()
        self.addCleanup(w.patch_inspection_panel.close)
        w.patch_rows_layout = QVBoxLayout(w.patch_inspection_panel)
        w._select_patch_in_viewer = w._on_viewer_surface_reclicked = w._toggle_selected_surface = Mock()
        if adjacent:
            for name in ("_select_patch_in_viewer","_highlight_patch_row","_highlight_patch_rows",
                         "_show_full_product_view","_on_viewer_background_clicked"):
                setattr(w,name,getattr(MainWindow,name).__get__(w))
        w._on_surface_owner_toggled = MainWindow._on_surface_owner_toggled.__get__(w)
        w._clear_patch_rows = MainWindow._clear_patch_rows.__get__(w)
        MainWindow._build_patch_rows(w)
        owner = w.patch_row_widgets[18]["owner"]
        owner.show()

        return owner

    def _configure_surface_viewer(self):
        """Exercise the production VTK color arrays without an OpenGL window."""
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer
        w = self.w
        v = w.viewer
        v.display_mode = "patches"
        v.reference_plane = w.reference_plane
        v.patch_labels = w.current_stage1_result["patch_labels"]
        v.selected_patch_id = 18
        v._selected_surface_group = v._isolated_patch_id = None
        v._surface_excluded_ids = set()
        v.current_mesh = w.current_mesh
        v.plotter = SimpleNamespace(renderer=vtkRenderer(), render=Mock())
        v._to_polydata = ProductViewer._to_polydata
        v._surface_selection_mesh = v._to_polydata(w.current_mesh)
        v._surface_selection_mesh.cell_data["Surface Selection RGBA"] = np.zeros((len(v.patch_labels),4),np.uint8)
        v._surface_selection_base_rgb = np.zeros((len(v.patch_labels),3),np.uint8)
        v._pose_actor = vtkActor()
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(v._surface_selection_mesh)
        v._pose_actor.SetMapper(mapper)
        for name in ("_refresh_surface_picker_colors","_split_filtered_surface_colors",
                     "select_surface_patch","set_selected_patch","set_surface_robot_assignments"):
            setattr(v,name,getattr(ProductViewer,name).__get__(v))
        w._refresh_area_display()
        self.app.processEvents()

    def _configure_route_viewer(self):
        w, v = self.w, self.w.viewer
        w._source_unit_ready = lambda:True
        w._get_current_spray_parameters = lambda:dict(standoff_mm=100.,coating_process={},
            sprayer_profile=dict(spray_cone_angle_deg=45.,overlap_percent=10.))
        w.robot_settings = dict(waypoint_spacing_mm=5.)
        w._stage_available = lambda stage:True
        w._workflow_stage_history = []
        w._refresh_back_page_button = w._show_stage3_ready_summary = w.analysis_summary = Mock()
        w._start_interactive_spray_path = MainWindow._start_interactive_spray_path.__get__(w)
        v.set_recorded_path_page = Mock()
        # Use the actual recording mesh, exclusion mask and route color calculation.
        v.start_interactive_spray_path = ProductViewer.start_interactive_spray_path.__get__(v)
        v._interactive_route_generation_only = True
        v._interactive_spray_display_mode = "paint_color"
        v._interactive_selected_paint_rgb = ProductViewer._interactive_selected_paint_rgb.__get__(v)
        v._interactive_recorded_replay_actor = None
        v._actor_matrix_array = lambda:np.eye(4)
        v._get_source_mm_factor = lambda:None
        v.plotter.iren = Mock()
        v.plotter.iren.interactor.GetInteractorStyle.return_value = None
        for name in ("_interactive_remove_selected_point_visuals","_interactive_end_point_edit_mode",
                     "_render_product","set_transfer_sprayer_profile","_interactive_recorded_replay_timer",
                     "interactive_recorded_path_panel","clear_transfer_previews","interaction_mode_panel",
                     "working_distance_spin","_update_interaction_mode_indicators"):
            setattr(v,name,Mock())
        v._interactive_spray_active = False
        v.finish_interactive_spray_path = Mock(side_effect=lambda:setattr(v,"_interactive_spray_active",False))

    def test_surface_18_shared_focus_and_route_entry(self):
        from core.painting_geometry import robot_area_colors
        owner = self._build_surface_18_row()
        self._configure_surface_viewer()
        w, v = self.w, self.w.viewer

        def focused_colors():
            return v._filtered_surface_actor.GetMapper().GetInput().cell_data["Assignment RGB"]
        np.testing.assert_array_equal(focused_colors(),robot_area_colors([18],w.painting_area_assignments))
        box = owner.boxes["robot3"]
        self.assertTrue(box.isChecked())
        QTest.mouseClick(box,Qt.LeftButton,pos=QPoint(7,box.height()//2))
        self.assertFalse(box.isChecked())
        self.assertTrue(owner.boxes["robot1"].isChecked())
        self.assertEqual(json.loads(self.path.read_text())["assignments"],{"18":["robot1"]})
        self.assertEqual(v._surface_robot_assignments,{18:("robot1",)})
        self.assertFalse(w.reference_plane.rules)
        np.testing.assert_array_equal(focused_colors(),robot_area_colors([18],{18:("robot1",)}))
        v.reference_plane.active = False
        v._refresh_surface_picker_colors()
        np.testing.assert_array_equal(v._surface_selection_mesh.cell_data["Surface Selection RGBA"][:,:3],
                                      robot_area_colors([18],{18:("robot1",)}))

        self._configure_route_viewer()
        for robot,excluded in (("robot1",False),("robot3",True)):
            w.active_stage = STAGE_SURFACE_IDENTIFICATION
            w.selected_robot = robot
            with patch("app.main_window.QMessageBox.critical") as error:
                MainWindow._select_workflow_stage(w,STAGE_SPRAY_TRAJECTORY)
                if error.called:
                    self.fail(error.call_args.args[-1])
            np.testing.assert_array_equal(v._interactive_spray_excluded_face_mask,[excluded])
            rgb = ProductViewer._interactive_paint_rgb(v)
            np.testing.assert_array_equal(rgb,[[255,48,48]] if excluded else [[168,168,168]])
        v.finish_interactive_spray_path.assert_called_once()

    def test_adjacent_rows_isolate_and_recolor_the_clicked_surface(self):
        from vtkmodules.vtkRenderingCore import vtkActor
        self._build_surface_18_row(adjacent=True)
        self._configure_surface_viewer()
        w, v = self.w, self.w.viewer
        v._product_edge_actor = vtkActor()
        v.reference_plane.actor = vtkActor()
        rows = w.patch_row_widgets
        for row in rows.values():
            row["owner"].show()
        self.app.processEvents()
        rows[18]["select_button"].click()
        self.assertEqual(v._isolated_patch_id,18)
        box = rows[19]["owner"].boxes["robot3"]
        QTest.mouseClick(box,Qt.LeftButton,pos=QPoint(7,box.height()//2))
        self.assertEqual(v._isolated_patch_id,19)
        self.assertEqual(w._highlighted_patch_row_ids,{19})
        self.assertEqual(w.painting_area_assignments[19],("robot1",))
        self.assertEqual(w.painting_area_assignments[18],("robot1","robot3"))
        for actor in (v._pose_actor,v._product_edge_actor,v.reference_plane.actor):
            self.assertFalse(actor.GetVisibility())
        def colors():
            data = v._filtered_surface_actor.GetMapper().GetInput()
            self.assertEqual(data.GetNumberOfCells(),1)
            self.assertGreaterEqual(data.GetBounds()[0],2.)
            return data.cell_data["Assignment RGB"]
        np.testing.assert_array_equal(colors(),[[75,168,255]])
        rows[19]["owner"].boxes["robot1"].click()
        np.testing.assert_array_equal(colors(),[[132,143,155]])
        w._on_viewer_background_clicked()
        self.assertIsNone(v._isolated_patch_id)
        for actor in (v._pose_actor,v._product_edge_actor,v.reference_plane.actor):
            self.assertTrue(actor.GetVisibility())

    def test_first_viewer_pick_isolates_row_and_tracks_owner_changes(self):
        from PySide6.QtWidgets import QPushButton, QWidget
        from ui.standard_surface_picker import SurfaceClickObserver

        self._build_surface_18_row(adjacent=True)
        self._configure_surface_viewer()
        w, v = self.w, self.w.viewer
        w.patch_scroll = Mock()
        w._expand_patch_inspection_section = Mock()
        w.show_all_surfaces_button = QPushButton()
        self.addCleanup(w.show_all_surfaces_button.close)
        w.show_all_surfaces_button.clicked.connect(lambda: MainWindow._reset_surface_view(w))
        w.area_overview.filter_changed.connect(lambda: MainWindow._on_area_filter_changed(w))
        rows = w.patch_row_widgets
        for row in rows.values():
            row["owner"].show()
        v.set_selected_patch(None)
        v.isVisible = lambda: True
        v._interactive_spray_active = v._hook_pick_active = False
        v._patch_cell_picker = Mock()
        v._patch_cell_picker.GetActor.return_value = v._pose_actor
        v._patch_cell_picker.GetCellId.return_value = 1
        v.plotter.iren = Mock()
        v.plotter.iren.interactor.GetRenderWindow.return_value.GetSize.return_value = (320,240)
        v.patch_selected = SimpleNamespace(emit=MainWindow._on_viewer_patch_selected.__get__(w))
        v.surface_background_clicked = SimpleNamespace(emit=w._on_viewer_background_clicked)
        widget = v.plotter.interactor = QWidget()
        widget.resize(320,240)
        widget.show()
        self.addCleanup(widget.close)
        observer = SurfaceClickObserver(widget,ProductViewer._on_surface_picker_click.__get__(v),
                                        with_modifiers=True)
        self.addCleanup(observer.close)

        def click(hit):
            v._patch_cell_picker.Pick.return_value = hit
            QTest.mouseClick(widget,Qt.LeftButton,pos=QPoint(50,70))
            self.app.processEvents()

        click(True)
        self.assertEqual(v._isolated_patch_id,19)
        self.assertFalse(v._pose_actor.GetVisibility())
        self.assertTrue(rows[18]["row"].isHidden())
        self.assertFalse(rows[19]["row"].isHidden())
        self.assertIn("1 of 2",w.area_overview.matches.text())
        rows[19]["owner"].boxes["robot3"].click()
        self.assertTrue(rows[18]["row"].isHidden())
        self.assertTrue(w.show_all_surfaces_button.isVisible())
        rgb = v._filtered_surface_actor.GetMapper().GetInput().cell_data["Assignment RGB"]
        np.testing.assert_array_equal(rgb,[[75,168,255]])
        self.assertEqual(w.painting_area_assignments[18],("robot1","robot3"))
        click(False)
        self.assertTrue(all(not item["row"].isHidden() for item in rows.values()))
        self.assertIsNone(v._isolated_patch_id)
        self.assertTrue(v._pose_actor.GetVisibility())
        w.area_overview.search.setText("19")
        click(True)
        self.assertEqual(v._isolated_patch_id,19)
        w.show_all_surfaces_button.click()
        self.assertTrue(all(not item["row"].isHidden() for item in rows.values()))
        self.assertIsNone(v._isolated_patch_id)
        self.assertEqual(w.area_overview.search.text(),"")
