"""Regression tests for Qt/VTK surface selection and actor identity."""

from pathlib import Path
import unittest

from ui.standard_surface_picker import framebuffer_position, same_vtk_object


class _VtkWrapper:
    def __init__(self, address):
        self.address = address

    def GetAddressAsString(self, _):
        return self.address


class SurfacePickerRegressionTests(unittest.TestCase):
    def test_framebuffer_position_scales_and_flips_y(self):
        self.assertEqual(
            framebuffer_position((50,  25), (100, 50), (200, 100)),
            (100, 49),
        )
        self.assertEqual(
            framebuffer_position((0, 0), (100, 50), (200, 100)),
            (0, 99),
        )

    def test_framebuffer_position_rejects_points_outside_widget(self):
        self.assertIsNone(framebuffer_position((-1, 10), (100, 50), (200, 100)))
        self.assertIsNone(framebuffer_position((100, 10), (100, 50), (200, 100)))

    def test_vtk_wrappers_compare_by_native_address(self):
        self.assertTrue(same_vtk_object(_VtkWrapper("Addr=0x1234"), _VtkWrapper("Addr=0x1234")))
        self.assertFalse(same_vtk_object(_VtkWrapper("Addr=0x1234"), _VtkWrapper("Addr=0x5678")))
        self.assertFalse(same_vtk_object(None, _VtkWrapper("Addr=0x1234")))

    def test_standard_dialog_observes_the_actual_render_widget(self):
        source = (Path(__file__).resolve().parents[1] / "ui" /
                  "standard_waypoints_dialog.py").read_text(encoding="utf-8")
        self.assertIn(
            "SurfaceClickObserver(self.plot.interactor,self.on_surface_click)",
            source,
        )
        self.assertIn("widget=self.plot.interactor", source)
        self.assertIn("same_vtk_object(self.picker.GetActor(),self.actor)", source)

    def test_f6_surface_type_editor_is_connected_and_enabled_per_highlight(self):
        source = (Path(__file__).resolve().parents[1] / "ui" /
                  "standard_waypoints_dialog.py").read_text(encoding="utf-8")
        self.assertIn("self.patch_method.currentIndexChanged.connect(self.change_patch_method)", source)
        self.assertIn("self.patch_method.setEnabled(editable)", source)
        self.assertIn("atxx=self.atxx", source)

    def test_main_viewer_uses_native_actor_identity_for_face_picking(self):
        source = (Path(__file__).resolve().parents[1] / "ui" /
                  "viewer_3d.py").read_text(encoding="utf-8")
        self.assertIn(
            "same_vtk_object(picker.GetActor(),self._pose_actor)",
            source,
        )

    def test_linked_surface_editor_updates_parent_instead_of_being_disabled(self):
        source = (Path(__file__).resolve().parents[1] / "app" /
                  "main_window.py").read_text(encoding="utf-8")
        self.assertIn('method_editor.setEnabled(suggested["type"]!="invalid")', source)
        self.assertIn(
            'target_patch_id=int(suggested["attached_to"]) if attached else int(patch_id)',
            source,
        )
        self.assertIn('"This control edits the parent surface', source)


if __name__ == "__main__":
    unittest.main()
