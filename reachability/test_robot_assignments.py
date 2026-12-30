"""Exercise Qt assignment controls with the real MainWindow handlers, without ROS."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace, MethodType
from unittest import TestCase
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget
from ui.robot_assignments import AssignmentOverview, SurfaceOwners, distribution


class RobotAssignments(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        path = Path(__file__).resolve().parents[1]/"aubo-painting-robot/app/main_window.py"
        names = {"_assign_selected_painting_area", "_filter_area_rows", "_refresh_area_display",
                 "_refresh_area_buttons", "_visible_area_selection"}
        tree = ast.parse(path.read_text())
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
        cls.handlers = {"STAGE_SURFACE_IDENTIFICATION": 2}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), cls.handlers)
        cls.names = names

    def setUp(self):
        w = self.w = SimpleNamespace(
            current_stage2_result={}, active_stage=2, stage_completed={}, _f6_plan=None,
            _highlighted_patch_row_ids={1, 2}, painting_area_assignments={1:("robot1","robot2"), 2:"robot3"},
            _eligible_painting_areas=lambda: {1,2,3}, _effective_geometry_groups=lambda: {},
            _painting_area_editable=lambda: True, viewer=Mock(), status_bar=Mock(),
            _save_painting_areas=Mock(), _refresh_workflow_ui=Mock(), _show_surface_identification_summary=Mock(),
            robot_area_controls=QWidget(), robot_area_buttons=[QPushButton()],
            area_overview=AssignmentOverview(), patch_row_widgets={})
        for name in self.names:
            setattr(w, name, MethodType(self.handlers[name], w))
        w.area_overview.filter_changed.connect(lambda: w._filter_area_rows())
        w._refresh_patch_progress = w._refresh_area_display
        for pid in range(1,5):
            owner = SurfaceOwners(pid)
            owner.changed.connect(lambda p,r,c: w._assign_selected_painting_area(r,remove=not c,patch_id=p))
            w.patch_row_widgets[pid] = dict(row=QWidget(), owner=owner, method=None,
                                            type_marker=QLabel("Flange" if pid==1 else "Bore"))
        w._refresh_area_display()
        self.addCleanup(self.close_widgets)

    def close_widgets(self):
        for item in self.w.patch_row_widgets.values():
            for widget in item.values():
                if widget is not None:
                    widget.close()

    def test_unique_totals_and_overlaps(self):
        s, t = distribution(range(1,5), {1,2,3}, self.w.painting_area_assignments)
        self.assertEqual(sum(s.values()), 4)
        self.assertEqual(s,dict(robot1=0,robot2=0,robot3=1,shared=1,unassigned=1,other=1))
        self.assertEqual([t[k] for k in ("robot1","robot2","robot3")],[1,1,1])
        self.assertEqual(sum(distribution([],set(),{})[0].values()),0)

    def test_filter_and_bulk_edit(self):
        w = self.w
        scope = w.area_overview.scope
        for key,expected in (("robot1",{1}),("robot2",{1}),("robot3",{2}),("shared",{1}),
                             ("unassigned",{3}),("other",{4}),("all",{1,2,3,4})):
            scope.setCurrentIndex(scope.findData(key))
            visible=w.viewer.set_surface_robot_assignments.call_args.args[1]
            self.assertEqual(visible,None if key=="all" else expected)
            self.assertEqual({i for i,v in w.patch_row_widgets.items() if not v["row"].isHidden()},expected)
        w.area_overview.search.setText("fLaNgE")
        self.assertEqual(w._visible_area_selection(),{1})
        w._assign_selected_painting_area("robot3")
        self.assertEqual(w.painting_area_assignments[1],("robot1","robot2","robot3"))
        w.area_overview.search.setText("2")
        w._assign_selected_painting_area(None)
        self.assertEqual(set(w.painting_area_assignments),{1})

    def test_single_checkbox_preserves_other_owners_and_refreshes_filter(self):
        w = self.w
        w.area_overview.scope.setCurrentIndex(1)
        box = w.patch_row_widgets[1]["owner"].boxes["robot1"]
        self.assertTrue(box.isChecked())
        box.click()
        self.assertEqual(w.painting_area_assignments[1],("robot2",))
        self.assertEqual(w.painting_area_assignments[2],("robot3",))
        self.assertTrue(w.patch_row_widgets[1]["row"].isHidden())
        self.assertEqual(w.viewer.set_surface_robot_assignments.call_args.args[1],set())
        self.assertFalse(w.patch_row_widgets[4]["owner"].isEnabled())
        w._save_painting_areas.assert_called_once()
        self.assertEqual(w.area_overview.ring.sectors["shared"],0)
        w.active_stage=1
        w._refresh_area_buttons()
        self.assertTrue(all(not v["row"].isHidden() for v in w.patch_row_widgets.values()))
