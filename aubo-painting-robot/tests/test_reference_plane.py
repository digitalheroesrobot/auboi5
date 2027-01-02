import os
import unittest
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkActor, vtkPolyDataMapper
from vtkmodules.vtkFiltersSources import vtkCubeSource
from ui.reference_plane import ReferencePlane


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

    def test_only_three_cad_planes(self):
        box = self.panel.plane
        self.assertEqual([box.itemText(i) for i in range(box.count())], ["XY","YZ","XZ"])
        self.assertEqual(box.currentText(), "YZ")
        self.assertEqual(self.panel.side.currentText(), "+X")
        self.assertEqual(self.panel.actor.GetBounds()[:2], (0, 0))

    def test_product_rotation_moves_display_but_keeps_cad_cut(self):
        self.viewer.pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.viewer.pose[:3, 3] = [1,2,3]
        self.viewer.product_transform_changed.emit(self.viewer.pose)
        self.assertEqual(self.panel.actor.GetBounds()[4:], (3, 3))
        self.assertEqual(self.panel.equation(), (1,0,0,0))

    def test_manual_pose_and_cleanup(self):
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
        self.viewer.pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.viewer.product_transform_changed.emit(self.viewer.pose)
        self.assertEqual(self.panel.actor.GetBounds()[:2], (0, 0))
        self.panel.set_active(False)
        self.assertEqual(renderer.GetActors().GetNumberOfItems(), 0)
        self.panel.set_active(True)
        self.panel.clear()
        self.assertEqual(self.panel.plane.currentText(), "YZ")

    def test_side_and_overlap_stay_fixed_after_camera_rotation(self):
        self.viewer.plotter.camera.SetPosition(-10,0,0)
        self.panel.side.setCurrentIndex(1)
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
        self.assertFalse(self.panel.accepts([-1,0,0]))
        self.assertEqual(self.panel.overlap.value(), 0)

    def test_negative_half_remains_pickable_for_whole_features(self):
        self.panel.side_ids = {7}
        self.panel.plane.setCurrentText("YZ")
        self.panel.side.setCurrentIndex(0)
        self.assertFalse(self.panel.accepts([-5,0,0], 7))
        for pid in (8,9,10):
            self.assertTrue(self.panel.accepts([-5,0,0], pid))

    def test_click_and_assign_individual_curved_patches_on_both_sides(self):
        from core.plane_regions import edit, display_regions
        mesh = SimpleNamespace(vertices=np.array([[-4,0,0],[-1,0,0],[0,1,0],
                                                 [4,0,0],[1,0,0],[0,1,0]], float),
                               faces=np.array([[0,1,2],[3,4,5]]))
        self.viewer.current_mesh = mesh
        self.viewer.patch_labels = labels = np.array([7,8])
        self.panel.side_ids = {7,8}
        owners, rules = {}, {}
        for pid, x, robot in [(7,-2,"robot1"),(8,2,"robot2")]:
            self.panel.follow_patch(pid, (x,0,0))
            plane = self.panel.equation()
            _,_,parent,mask,_ = display_regions(mesh,labels,owners,rules,pid,plane,
                                              None,"all",(),self.panel.side_ids)
            self.assertEqual(labels[parent[mask]].tolist(), [pid])
            owners,rules,changed = edit(mesh.vertices,mesh.faces,labels,owners,rules,
                                        {pid},robot,False,plane)
            self.assertEqual(changed,{pid})
        self.assertEqual(owners,{7:("robot1",),8:("robot2",)})
        self.panel.follow_patch(7)
        self.assertEqual(self.panel.side.currentText(), "-X")
        self.panel.follow_patch(8)
        self.assertEqual(self.panel.side.currentText(), "+X")

    def test_overlap_and_whole_features_do_not_flip_side(self):
        self.panel.side_ids = {7}
        self.panel.overlap.setValue(20)
        self.panel.follow_patch(7, (-9,0,0))
        self.panel.follow_patch(8, (-30,0,0))
        self.assertEqual(self.panel.side.currentText(), "+X")
        self.panel.follow_patch(7, (-11,0,0))
        self.assertEqual(self.panel.side.currentText(), "-X")
        self.assertEqual(self.panel.overlap.value(), 20)
