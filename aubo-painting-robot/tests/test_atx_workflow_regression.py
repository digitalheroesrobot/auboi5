import ast
import unittest
from types import SimpleNamespace
from pathlib import Path
from core.atx_route_draft import finalized_timing_rows,report_timing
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


if __name__=="__main__":
    unittest.main()
