"""Select a half-space of the displayed World or CAD frame."""
import numpy as np
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QComboBox, QPushButton, QVBoxLayout, QDoubleSpinBox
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
        self.unit_scale = lambda: 1.0
        self.rules = {}
        self.scope = "all"
        self.side_ids = set()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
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
        self.plane.setToolTip("Split Curved Surface only. Flange fronts, bores and large openings stay whole.")
        self.options = QWidget()
        controls = QHBoxLayout(self.options)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("Curved only"))
        self.side = QComboBox()
        controls.addWidget(self.side)
        controls.addWidget(QLabel("Overlap"))
        self.overlap = QDoubleSpinBox()
        self.overlap.setRange(0, 100000)
        self.overlap.setSuffix(" mm")
        self.overlap.setKeyboardTracking(False)
        self.overlap.setToolTip("Total shared width. Each side extends by half the entered width.")
        controls.addWidget(self.overlap)
        layout.addWidget(self.options)
        self.options.hide()
        self.side.currentIndexChanged.connect(self.refresh)
        self.overlap.valueChanged.connect(self.refresh)
        self.frame.currentIndexChanged.connect(self.orient)
        self.plane.currentIndexChanged.connect(self.orient)
        viewer.product_transform_changed.connect(self.refresh)

    def matrix(self):
        return self.viewer.get_product_transform() if self.frame.currentText() == "CAD" else np.eye(4)

    def choose(self):
        if self.active and self.viewer._pose_actor is not None:
            direction = self.viewer.plotter.camera.GetDirectionOfProjection()
            name = facing_plane(self.matrix()[:3, :3], direction)
            if self.plane.currentText() == name:
                self.orient()
            else:
                self.plane.setCurrentText(name)

    def orient(self):
        name = self.plane.currentText()
        self.options.setVisible(name in AXES)
        if name in AXES:
            axis = AXES[name][2]
            direction = self.viewer.plotter.camera.GetDirectionOfProjection()
            self.side.blockSignals(True)
            self.side.clear()
            self.side.addItems(["+" + "XYZ"[axis], "-" + "XYZ"[axis]])
            self.side.setCurrentIndex(int(self.matrix()[:3, axis] @ direction > 0))
            self.side.blockSignals(False)
        self.refresh()

    def equation(self):
        from core.plane_regions import plane_equation
        name = self.plane.currentText()
        if not self.active or name not in AXES:
            return None
        return plane_equation(self.viewer.get_product_transform(), self.matrix(), AXES[name][2],
                              1 if self.side.currentIndex() == 0 else -1,
                              self.overlap.value(), self.unit_scale())

    def accepts(self, point, patch_id=None):
        if patch_id is not None and patch_id not in self.side_ids:
            return True
        plane = self.equation()
        return plane is None or np.dot(point, plane[:3]) + plane[3] >= -1e-9

    def clear(self):
        self.rules = {}
        self.side_ids = set()
        self.plane.setCurrentIndex(0)
        self.overlap.setValue(0)

    def set_active(self, active):
        if self.active != active:
            self.active = active
            self.refresh()

    def refresh(self):
        if self.plane.currentIndex() == 0 and self.actor is None and not self.rules:
            return
        self.sync()
        if getattr(self.viewer, "display_mode", None) == "patches":
            self.viewer._refresh_surface_picker_colors()
        else:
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
