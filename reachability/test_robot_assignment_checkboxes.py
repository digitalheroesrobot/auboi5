"""Immediate surface checkbox edits through the Qt signal and planning masks."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QVBoxLayout, QLabel

from app.main_window import (MainWindow, SurfaceSelectionRow, DECISION_PAINT,
    STAGE_SURFACE_IDENTIFICATION, STAGE_SPRAY_TRAJECTORY, STAGE_SPRAY_SIMULATION)
from core.painting_geometry import assign_robot_area
from ui.robot_assignments import SurfaceOwners, AssignmentOverview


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
        for name in ("_assign_selected_painting_area","_painting_area_editable","_planning_regions",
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

    def test_linked_siblings_in_any_order(self):
        catalogue=dict(patches=[dict(patch_id=i,attached_to=7) for i in (8,9)])
        owners={p:("robot3",) for p in (7,8,9,10)}
        updated,changed=assign_robot_area(owners,{9},owners,catalogue,"robot3",remove=True)
        self.assertEqual(changed,{7,8,9})
        self.assertEqual(updated,{10:("robot3",)})
