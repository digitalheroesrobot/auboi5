import os
import unittest
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkActor, vtkPolyDataMapper
from vtkmodules.vtkFiltersSources import vtkCubeSource
from ui.reference_plane import ReferencePlane, facing_plane


class Viewer(QObject):
    product_transform_changed = Signal(object)

    def __init__(self):
        super().__init__()
        renderer = vtkRenderer()
        self.plotter = SimpleNamespace(renderer=renderer, camera=renderer.GetActiveCamera(),
                                       render=lambda: None)
        self._pose_actor = vtkActor()
        mapper = vtkPolyDataMapper()
        cube = vtkCubeSource()
        mapper.SetInputConnection(cube.GetOutputPort())
        self._pose_actor.SetMapper(mapper)
        self.pose = np.eye(4)

    def get_product_transform(self):
        return self.pose.copy()


class PlaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.viewer = Viewer()
        self.panel = ReferencePlane(self.viewer)
        self.panel.set_active(True)

    def test_signed_views_and_tie(self):
        for axis, name in zip(np.eye(3), ("YZ", "XZ", "XY")):
            for sign in (1, -1):
                self.assertEqual(facing_plane(np.eye(3), axis * sign), name)
        self.assertEqual(facing_plane(np.eye(3), (1, 1, 1)), "XY")

    def test_auto_latches_and_uses_selected_frame(self):
        self.viewer.pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        cam = self.viewer.plotter.camera
        cam.SetPosition(0, 0, 10)
        self.panel.auto_button.click()
        self.assertEqual(self.panel.plane.currentText(), "XY")
        cam.SetPosition(10, 0, 0)
        self.panel.sync()
        self.assertEqual(self.panel.plane.currentText(), "XY")
        self.panel.auto_button.click()
        self.assertEqual(self.panel.plane.currentText(), "YZ")
        self.panel.frame.setCurrentText("CAD")
        self.panel.auto_button.click()
        self.assertEqual(self.panel.plane.currentText(), "XY")
        self.assertEqual(self.panel.actor.GetBounds()[:2], (0, 0))

    def test_manual_pose_and_cleanup(self):
        self.assertIsNone(self.panel.actor)
        for index, name in enumerate(("YZ", "XZ", "XY")):
            self.panel.plane.setCurrentText(name)
            actor = self.panel.actor
            self.assertFalse(actor.GetPickable())
            self.assertFalse(actor.GetUseBounds())
            self.assertEqual(actor.GetBounds()[2*index:2*index+2], (0, 0))
        renderer = self.viewer.plotter.renderer
        self.assertEqual(renderer.GetActors().GetNumberOfItems(), 1)
        renderer.RemoveAllViewProps()
        self.panel.sync()
        self.assertEqual(renderer.GetActors().GetNumberOfItems(), 1)
        self.panel.frame.setCurrentText("CAD")
        self.viewer.pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.viewer.product_transform_changed.emit(self.viewer.pose)
        self.assertEqual(self.panel.actor.GetBounds()[:2], (0, 0))
        self.panel.set_active(False)
        self.assertEqual(renderer.GetActors().GetNumberOfItems(), 0)
        self.panel.set_active(True)
        self.panel.clear()
        self.assertIsNone(self.panel.actor)

    def test_side_and_overlap_stay_fixed_after_camera_rotation(self):
        self.viewer.plotter.camera.SetPosition(-10,0,0)
        self.panel.auto_button.click()
        self.assertEqual(self.panel.side.currentText(), "-X")
        self.panel.overlap.setValue(20)
        self.assertTrue(self.panel.accepts([10,0,0]))
        self.assertFalse(self.panel.accepts([11,0,0]))
        self.viewer.plotter.camera.SetPosition(10,0,0)
        self.assertFalse(self.panel.accepts([11,0,0]))
        self.panel.side.setCurrentIndex(0)
        self.assertTrue(self.panel.accepts([11,0,0]))
        self.assertFalse(self.panel.accepts([-11,0,0]))
        self.panel.clear()
        self.assertTrue(self.panel.accepts([-11,0,0]))

    def test_negative_half_remains_pickable_for_whole_features(self):
        self.panel.side_ids = {7}
        self.panel.plane.setCurrentText("YZ")
        self.panel.side.setCurrentIndex(0)
        self.assertFalse(self.panel.accepts([-5,0,0], 7))
        for pid in (8,9,10):
            self.assertTrue(self.panel.accepts([-5,0,0], pid))
