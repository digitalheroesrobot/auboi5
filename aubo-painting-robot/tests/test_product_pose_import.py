import ast
from pathlib import Path


MAIN_WINDOW = (
    Path(__file__).resolve().parents[1] / "app" / "main_window.py"
)


def _method_source(class_name, method_name):
    tree = ast.parse(MAIN_WINDOW.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name == method_name:
                    return ast.unparse(member)
    raise AssertionError(f"Missing {class_name}.{method_name}")


def test_step_import_snapshots_active_world_pose_before_loading_geometry():
    source = _method_source("MainWindow", "load_part")
    snapshot = source.index("world_pose_record_to_matrix")
    load = source.index("load_step(selected_path)")
    apply = source.index("_apply_product_world_pose_for_import")
    assert snapshot < load < apply


def test_step_import_does_not_replace_settings_pose_with_identity_on_new_path():
    source = _method_source("MainWindow", "_apply_product_world_pose_for_import")
    assert "self.world_robot_settings" not in source
    assert "np.eye" not in source
    assert "_pending_world_product_transform_m = matrix.copy()" in source
    assert "self._apply_pending_world_product_transform()" in source


def test_step_import_uses_world_translation_and_orientation_snapshot():
    source = _method_source("MainWindow", "load_part")
    assert 'self.world_robot_settings["product_world"]' in source
    assert "configured_product_transform_m" in source
