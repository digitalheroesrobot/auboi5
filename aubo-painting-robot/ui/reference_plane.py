"""Select a half-space of the product CAD frame."""
import numpy as np
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QComboBox, QVBoxLayout, QDoubleSpinBox
from vtkmodules.vtkFiltersSources import vtkPlaneSource
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

# Basis columns for each plane and its positive normal.
AXES = {"XY": (0, 1, 2), "YZ": (1, 2, 0), "XZ": (2, 0, 1)}


DEFAULT_PLANE = "YZ"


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
        row.addWidget(QLabel("CAD Plane"))
        self.plane = QComboBox()
        self.plane.addItems(list(AXES))
        self.plane.setCurrentText(DEFAULT_PLANE)
        row.addWidget(self.plane)
        self.plane.setToolTip("Split Curved Surface only. Flange fronts, bores and large openings stay whole.")
        self.options = QWidget()
        controls = QHBoxLayout(self.options)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("Curved only"))
        self.side = QComboBox()
        self.side.setToolTip("Click a curved face to select its side. Overlap keeps the current side.")
        controls.addWidget(self.side)
        controls.addWidget(QLabel("Overlap"))
        self.overlap = QDoubleSpinBox()
        self.overlap.setRange(0, 100000)
        self.overlap.setSuffix(" mm")
        self.overlap.setKeyboardTracking(False)
        self.overlap.setToolTip("Total shared width. Each side extends by half the entered width.")
        controls.addWidget(self.overlap)
        layout.addWidget(self.options)
        self.orient()
        self.side.currentIndexChanged.connect(self.refresh)
        self.overlap.valueChanged.connect(self.refresh)
        self.plane.currentIndexChanged.connect(self.orient)
        viewer.product_transform_changed.connect(self.refresh)

    def orient(self):
        axis = AXES[self.plane.currentText()][2]
        self.side.blockSignals(True)
        self.side.clear()
        self.side.addItems(["+" + "XYZ"[axis], "-" + "XYZ"[axis]])
        self.side.blockSignals(False)
        self.refresh()

    def equation(self):
        from core.plane_regions import plane_equation
        if not self.active:
            return None
        axis = AXES[self.plane.currentText()][2]
        return plane_equation(axis, 1 if self.side.currentIndex() == 0 else -1,
                              self.overlap.value(), self.unit_scale())

    def accepts(self, point, patch_id=None):
        if patch_id is not None and patch_id not in self.side_ids:
            return True
        plane = self.equation()
        return plane is None or np.dot(point, plane[:3]) + plane[3] >= -1e-9

    def follow_patch(self, patch_id, point=None):
        """Follow a single pick in CAD coordinates without changing the chosen plane."""
        if not self.active or patch_id not in self.side_ids:
            return
        if point is not None:
            if self.accepts(point, patch_id):
                return
        else:
            # A list row has no hit position. Keep the side for straddling faces,
            # but allow a patch touching the plane at only an edge to be picked.
            mesh = self.viewer.current_mesh
            faces = np.asarray(mesh.faces)[np.asarray(self.viewer.patch_labels) == patch_id]
            if not len(faces):
                return
            plane = self.equation()
            d = np.asarray(mesh.vertices)[faces] @ plane[:3] + plane[3]
            if d.max() > 1e-9 or np.any((d >= -1e-9).all(axis=1)):
                return
        self.side.setCurrentIndex(1 - self.side.currentIndex())

    def clear(self):
        self.rules = {}
        self.side_ids = set()
        self.plane.setCurrentText(DEFAULT_PLANE)
        self.side.setCurrentIndex(0)
        self.overlap.setValue(0)

    def set_active(self, active):
        if self.active != active:
            self.active = active
            self.refresh()

    def refresh(self):
        if not self.active and self.actor is None:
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
        matrix = viewer.get_product_transform()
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
