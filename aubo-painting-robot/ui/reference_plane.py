"""Preview one coordinate plane without modifying the product or its assignments."""
import numpy as np
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QComboBox, QPushButton
from vtkmodules.vtkFiltersSources import vtkPlaneSource
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

# Basis columns for each plane and its positive normal.
AXES = {"XY": (0, 1, 2), "YZ": (1, 2, 0), "XZ": (2, 0, 1)}


def facing_plane(rotation, direction):
    """Pick the most face-on plane from either side. Ties prefer XY, YZ, XZ."""
    local = np.abs(rotation.T @ direction)
    return max(AXES, key=lambda name: local[AXES[name][2]])


class ReferencePlane(QWidget):
    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.active = False
        self.actor = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Plane"))
        self.frame = QComboBox()
        self.frame.addItems(["World", "CAD"])
        self.frame.setToolTip("World stays fixed. CAD follows the product axes.")
        row.addWidget(self.frame)
        self.plane = QComboBox()
        self.plane.addItems(["Off", *AXES])
        row.addWidget(self.plane)
        self.auto_button = QPushButton("Auto")
        self.auto_button.setToolTip("Pick the plane most directly facing the camera once. Select Off to hide.")
        row.addWidget(self.auto_button)
        self.auto_button.clicked.connect(self.choose)
        self.frame.currentIndexChanged.connect(self.refresh)
        self.plane.currentIndexChanged.connect(self.refresh)
        viewer.product_transform_changed.connect(self.sync)

    def matrix(self):
        return self.viewer.get_product_transform() if self.frame.currentText() == "CAD" else np.eye(4)

    def choose(self):
        if self.active and self.viewer._pose_actor is not None:
            direction = self.viewer.plotter.camera.GetDirectionOfProjection()
            self.plane.setCurrentText(facing_plane(self.matrix()[:3, :3], direction))

    def clear(self):
        self.plane.setCurrentIndex(0)

    def set_active(self, active):
        if self.active != active:
            self.active = active
            self.refresh()

    def refresh(self):
        if self.active and self.plane.currentIndex() == 0 and self.actor is None:
            return
        self.sync()
        self.viewer.plotter.render()

    def sync(self):
        """Also called after a scene rebuild. Do not trigger a nested render."""
        viewer = self.viewer
        name = self.plane.currentText()
        if self.actor is not None:
            viewer.plotter.renderer.RemoveActor(self.actor)
            self.actor = None
        if not self.active or name not in AXES or viewer._pose_actor is None:
            return
        matrix = self.matrix()
        origin = matrix[:3, 3]
        i, j, _ = AXES[name]
        bounds = np.asarray(viewer._pose_actor.GetBounds()).reshape(3, 2)
        extent = np.max(np.abs(bounds - origin[:, None]), axis=1)
        radius = max(float(np.linalg.norm(extent)) * 1.05, 1e-6)
        u, v = matrix[:3, i] * radius, matrix[:3, j] * radius
        source = vtkPlaneSource()
        source.SetOrigin(*(origin - u - v))
        source.SetPoint1(*(origin + u - v))
        source.SetPoint2(*(origin - u + v))
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        self.actor.PickableOff()
        self.actor.UseBoundsOff()
        prop = self.actor.GetProperty()
        prop.SetColor(0.18, 0.78, 1.0)
        prop.SetOpacity(0.22)
        prop.LightingOff()
        prop.EdgeVisibilityOn()
        prop.SetEdgeColor(0.4, 0.9, 1.0)
        prop.SetLineWidth(2)
        viewer.plotter.renderer.AddActor(self.actor)
