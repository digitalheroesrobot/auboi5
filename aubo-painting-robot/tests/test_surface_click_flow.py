"""Exercise the Qt click observer and VTK picker without opening an OpenGL window."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from vtkmodules.vtkRenderingCore import (vtkActor, vtkCellPicker, vtkPolyDataMapper,
                                         vtkRenderer, vtkRenderWindow)
from ui.viewer_3d import ProductViewer
from ui.standard_surface_picker import SurfaceClickObserver


class SurfaceClickTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        view = self.view = ProductViewer.__new__(ProductViewer)
        QWidget.__init__(view)
        view.resize(400, 200)
        view.show()
        self.addCleanup(view.hide)
        renderer = vtkRenderer()
        window = self.window = vtkRenderWindow()
        window.SetSize(800, 400)
        window.AddRenderer(renderer)
        view.plotter = Mock(renderer=renderer, interactor=view)
        view.plotter.iren.interactor.GetRenderWindow.return_value = window
        view.current_mesh = SimpleNamespace(
            vertices=np.array([[-2.,-1,0],[0,-1,0],[-1,1,0],[2,-1,0],[1,1,0]]),
            faces=np.array([[0,1,2],[1,3,4]]))
        mesh = view._to_polydata(view.current_mesh)
        view._surface_selection_mesh = mesh
        mesh.cell_data["Surface Selection RGBA"] = np.full((2,4),255,np.uint8)
        view._surface_selection_base_rgb = np.zeros((2,3),np.uint8)
        view.display_mode = "patches"
        view.patch_labels = np.array([0,17])
        view._isolated_patch_id = view.selected_patch_id = view._selected_surface_group = None
        view._last_surface_click = view._surface_filter_ids = None
        view._surface_excluded_ids = set()
        view._surface_robot_assignments = {17:"robot1"}
        view._interactive_spray_active = view._hook_pick_active = False
        view._pose_actor = vtkActor()
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        view._pose_actor.SetMapper(mapper)
        renderer.AddActor(view._pose_actor)
        camera = renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetParallelScale(1.)
        camera.SetPosition(0,0,5)
        renderer.ResetCameraClippingRange()
        view._patch_cell_picker = vtkCellPicker()
        view._surface_click_observer = SurfaceClickObserver(
            view, view._on_surface_picker_click, with_modifiers=True)
        self.addCleanup(view._surface_click_observer.close)
        self.hits = []
        view.patch_selected.connect(self.hits.append)
        self.app.processEvents()

    def click(self, x, modifiers=Qt.NoModifier):
        QTest.mouseClick(self.view, Qt.LeftButton, modifiers, QPoint(x,100))
        self.app.processEvents()

    def test_change_face(self):
        self.click(100)
        self.assertEqual(self.hits,[0])
        self.click(300)
        self.assertEqual(self.hits,[0,17])
        self.assertTrue(self.view._pose_actor.GetVisibility())
        self.assertEqual(self.view.selected_patch_id,17)

    def test_shift_repeat_and_background(self):
        shifted, repeated, cleared = [], [], []
        self.view.surface_shift_clicked.connect(shifted.append)
        self.view.surface_reclicked.connect(repeated.append)
        self.view.surface_background_clicked.connect(lambda: cleared.append(True))
        self.click(100)
        self.click(100)
        self.click(300,Qt.ShiftModifier)
        self.click(10)
        self.assertEqual(repeated,[0])
        self.assertEqual(shifted,[17])
        self.assertEqual(cleared,[True])

    def test_list_isolation_and_return_to_cad(self):
        self.view.select_surface_patch(0)
        self.assertFalse(self.view._pose_actor.GetVisibility())
        self.click(100)
        self.click(300)
        self.assertEqual(self.hits,[0,17])

    def test_hook_mode_does_not_block_surface_page(self):
        view = self.view
        view._hook_pick_active = True
        view._prepare_product_mesh = lambda mesh: mesh
        view._set_trajectory_controls_visible = Mock()
        view._render_product = Mock()
        view.show_surface_patches(view.current_mesh, view.patch_labels)
        self.click(100)
        self.assertEqual(self.hits,[0])

    def test_yz_plane_follows_single_pick_only(self):
        from ui.reference_plane import ReferencePlane
        view = self.view
        panel = view.reference_plane = ReferencePlane(view)
        self.addCleanup(panel.deleteLater)
        panel.side_ids = {0,17}
        panel.set_active(True)
        shifted = []
        view.surface_shift_clicked.connect(shifted.append)
        self.click(100)
        self.assertEqual(panel.side.currentText(), "-X")
        self.click(300, Qt.ShiftModifier)
        self.assertEqual(shifted, [])
        self.click(300)
        self.assertEqual(panel.side.currentText(), "+X")
        self.assertEqual(self.hits,[0,17])
        self.assertTrue(view._pose_actor.GetVisibility())
