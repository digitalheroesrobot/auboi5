import ast
import unittest
from types import SimpleNamespace
from pathlib import Path
from core.atx_route_draft import finalized_timing_rows,report_timing,report_metrics
from core.confirmed_world_x import FIELD


class WorkflowTests(unittest.TestCase):
    def test_applied_side_group_can_be_reoptimized_without_bypassing_context(self):
        # Test the actual UI eligibility method without requiring Qt/VTK.
        path=Path(__file__).resolve().parents[1]/"app/main_window.py"
        tree=ast.parse(path.read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_side_optimization_available")
        env={"STAGE_SPRAY_TRAJECTORY":3}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),env)
        mesh=object()
        settings={"robots":{"robot1":{}},"product_world":{"x":0.}}
        handoff=dict(mesh=mesh,robot="robot1",side_groups={11},applied_groups={11},
                     catalogue={},availability={},robot_settings={},world_settings=settings)
        ui=SimpleNamespace(_atx_handoff=handoff,current_mesh=mesh,selected_robot="robot1",
                           active_stage=3,robot_settings={},world_robot_settings=settings)
        enabled=env["_side_optimization_available"]
        self.assertTrue(enabled(ui))
        handoff["applied_groups"].clear()
        self.assertTrue(enabled(ui))
        ui.selected_robot="robot2"
        self.assertFalse(enabled(ui))
        ui.selected_robot="robot1"
        ui.robot_settings={"different":True}
        self.assertFalse(enabled(ui))

    def test_product_setup_back_page_keeps_existing_right_action_button_visible(self):
        path=Path(__file__).resolve().parents[1]/"app/main_window.py"
        source=path.read_text()
        tree=ast.parse(source)
        refresh=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
                     and n.name=="_refresh_workflow_ui")
        visibility_calls=[
            n for n in ast.walk(refresh)
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr=="setVisible" and isinstance(n.func.value,ast.Attribute)
            and n.func.value.attr=="start_analysis_button"
        ]
        self.assertTrue(visibility_calls)
        expression=ast.unparse(visibility_calls[0].args[0])
        self.assertIn("self.active_stage == STAGE_PRODUCT_SETUP",expression)
        self.assertIn("self.current_mesh is not None",expression)
        self.assertIn("CONTINUE TO GEOMETRY INSPECTION",source)
        self.assertIn("layout.addWidget(self.action_footer)",source)

    def test_finalized_timing_matches_materialized_arc(self):
        records=[dict(group_id=1,stroke_id=0,nozzle_point_product=[x,0,0],
                      _atx_target_speed_mm_s=50.,_atx_end_x_m=.8,_atx_window_s=2.,
                      _atx_painting_time_s=2.,**{FIELD:.7}) for x in (0.,40.,100.)]
        row=finalized_timing_rows(records,1.)[0]
        self.assertEqual(row["length"],100.)
        self.assertEqual(row["time"],2.)
        self.assertEqual(row["speed"],50.)
        route=dict(start_x_m=.7,end_x_m=.8,poses=[{"nozzle_mm":[0,0,0]},{"nozzle_mm":[100,0,0]}])
        self.assertIn("estimated required velocity 50.000",report_timing(route,50.))

    def test_dense_guide_and_window_time(self):
        pts=[dict(nozzle=x,surface=x) for x in ([0,0,0],[30,40,0],[60,0,0])]
        poses=[dict(pose_id=i,surface_id=1,standard_stroke_index=0,
                    standard_point_index=j,nozzle_mm=pts[j]["nozzle"]) for i,j in enumerate((0,2))]
        route=dict(start_x_m=.7,end_x_m=.8,poses=poses,source_poses=poses,
                   _standard_strokes={0:dict(points=pts)})
        m=report_metrics(route,50.)
        self.assertAlmostEqual(m["length"],100.)
        self.assertAlmostEqual(m["time"],2.)
        self.assertAlmostEqual(m["speed"],50.)
        self.assertIn("Dense guide estimate",m["status"])
        edited=report_metrics(route,50.,start_x=.7,end_x=.9,edited=True)
        self.assertAlmostEqual(edited["window"],4.)
        self.assertIsNone(edited["speed"])
        self.assertIsNone(edited["length"])

    def test_no_unchecked_gap_or_cross_stroke_distance(self):
        source=[dict(pose_id=i,surface_id=1 if i<5 else 2,nozzle_mm=[x,0,0])
                for i,x in enumerate((0,10,100,200,220,1000,1030))]
        route=dict(start_x_m=0.,end_x_m=.1,source_poses=source,
                   poses=[p for p in source if p["pose_id"]!=2])
        m=report_metrics(route,50.)
        self.assertAlmostEqual(m["length"],60.)
        self.assertAlmostEqual(m["speed"],30.)

    def test_side_schedule_separates_painting_time_from_window(self):
        route=dict(start_x_m=.7,end_x_m=.9,side_partials=[
            dict(length_mm=100.,painting_time_s=1.,speed_mm_s=100.),
            dict(length_mm=100.,painting_time_s=2.,speed_mm_s=50.)])
        m=report_metrics(route,50.)
        self.assertAlmostEqual(m["window"],4.)
        self.assertEqual(m["length"],200.)
        self.assertEqual(m["time"],3.)
        self.assertEqual(m["speed_range"],(50.,100.))
        self.assertIn("validation required",m["status"])
        self.assertIn("preview only",report_metrics(dict(route,preview_only=True),50.)["status"])

    def test_single_station_and_unavailable_route(self):
        route=dict(start_x_m=.7,end_x_m=.7,poses=[{"nozzle_mm":[0,0,0]},{"nozzle_mm":[100,0,0]}])
        m=report_metrics(route,50.)
        self.assertEqual(m["length"],100.)
        self.assertIsNone(m["time"])
        self.assertIsNone(m["speed"])
        self.assertAlmostEqual(report_metrics(None,50.,start_x=.7,end_x=.8)["window"],2.)
        self.assertIsNone(report_metrics(None,50.,start_x=.7,end_x=.8)["length"])

    def test_timing_widget_updates_on_group_and_window_changes(self):
        path=Path(__file__).resolve().parents[1]/"ui/trajectory_x_report.py"
        tree=ast.parse(path.read_text())
        methods={n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
        self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                            and n.func.attr=="refresh_timing" for n in ast.walk(methods["sync_window"])))
        self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                            and n.func.attr=="refresh_timing" for n in ast.walk(methods["window_edited"])))
        self.assertIn("Selected group — painting timing",path.read_text())


if __name__=="__main__":
    unittest.main()
