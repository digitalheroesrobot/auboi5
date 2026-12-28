"""Robot/TCP view inside the existing painting application."""
import math
import xml.etree.ElementTree as ET
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
                                QDoubleSpinBox, QPushButton, QMessageBox, QWidget)
from auboi5_painting_moveit.tcp import load_tcp, save_tcp, validate_tcp
from core.aubo_preview import load_model, link_transforms, joint_bounds, origin_matrix


class AuboRobotDialog(QDialog):
    def __init__(self, workspace, parent, product=None, station="robot1"):
        super().__init__(parent)
        self.workspace, self.product = workspace, product
        self.setWindowTitle(f"AUBO i5 — {station.upper()} / Sprayer TCP")
        self.resize(1130, 730)
        layout = QVBoxLayout(self)
        note = QLabel("Standard i5 proxy · simulation only · imported electrostatic spray-gun mesh. "
                      "No robot motion is sent. TCP +Z is the spray direction; XYZ/RPY are measured from the wrist flange. "
                      "Only the flange-to-nozzle transform is editable; mesh dimensions come from the supplied STL.")
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QHBoxLayout()
        layout.addLayout(row, 1)
        self.plotter = QtInteractor(self)
        row.addWidget(self.plotter.interactor, 1)
        controls = QWidget(self)
        form = QFormLayout(controls)
        row.addWidget(controls)
        settings = load_tcp()
        model, _ = load_model(workspace, settings)
        self.editors = {}
        for key, labels, lo, hi, suffix in (
            ("xyz_mm", ("TCP X","TCP Y","TCP Z"), -2000, 2000, " mm"),
            ("rpy_deg", ("TCP roll","TCP pitch","TCP yaw"), -360, 360, "°"),
            ("body_length_mm", ("Mesh body length",), 1, 1000, " mm"),
            ("body_diameter_mm", ("Mounting collar diameter",), 1, 1000, " mm"),
            ("clearance_mm", ("Cell guard padding",), 0, 100, " mm"),
        ):
            values = settings[key] if isinstance(settings[key], list) else [settings[key]]
            editors = []
            for label, value in zip(labels, values):
                e = QDoubleSpinBox()
                e.setRange(lo,hi); e.setDecimals(3); e.setSuffix(suffix); e.setValue(value)
                if key not in ("xyz_mm", "rpy_deg"):
                    e.setReadOnly(True)
                editors.append(e); form.addRow(label,e)
            self.editors[key] = editors
        form.addRow(QLabel("Preview joint angles (not commands)"))
        self.joints = []
        for name,(lo,hi) in zip(model["joints"],joint_bounds(model)):
            e = QDoubleSpinBox()
            e.setDecimals(3); e.setRange(math.ceil(math.degrees(lo)*1000)/1000,math.floor(math.degrees(hi)*1000)/1000)
            e.setSuffix("°"); e.setValue(math.degrees(model["initial"][name]))
            form.addRow(name,e); self.joints.append(e)
        preview = QPushButton("UPDATE 3D PREVIEW")
        preview.clicked.connect(self.refresh)
        form.addRow(preview)
        save = QPushButton("SAVE TCP CONFIGURATION")
        save.clicked.connect(self.save)
        form.addRow(save)
        self.info = QLabel()
        self.info.setWordWrap(True)
        form.addRow(self.info)
        close = QPushButton("CLOSE")
        close.clicked.connect(self.accept)
        form.addRow(close)
        self._mesh_cache = {}
        self.refresh(reset=True)

    def settings(self):
        d = {"schema_version":1}
        for key, editors in self.editors.items():
            vals = [e.value() for e in editors]
            d[key] = vals if len(vals)>1 else vals[0]
        return validate_tcp(d)

    def refresh(self, _checked=False, *, reset=False):
        try:
            model, mesh_path = load_model(self.workspace, self.settings())
            transforms = link_transforms(model,[math.radians(e.value()) for e in self.joints])
            self.plotter.clear()
            self.plotter.set_background("#142331",top="#253d4e")
            if self.product is not None:
                vertices, faces = self.product
                cells = np.c_[np.full(len(faces),3), faces].astype(np.int64).ravel()
                self.plotter.add_mesh(pv.PolyData(vertices,cells),color="#a6b4bd",opacity=.65)
            for link in ET.fromstring(model["urdf"]).findall("link"):
                name=link.get("name")
                for shape in link.findall("collision"):
                    geo=shape.find("geometry")
                    m=geo.find("mesh")
                    c=geo.find("cylinder")
                    if m is not None:
                        path=mesh_path(m.get("filename"))
                        if path not in self._mesh_cache:
                            self._mesh_cache[path]=pv.read(str(path))
                        mesh=self._mesh_cache[path].copy()
                        if m.get("scale"):
                            mesh.points = mesh.points*np.asarray([float(x) for x in m.get("scale").split()])
                    elif c is not None:
                        mesh=pv.Cylinder(direction=(0,0,1),radius=float(c.get("radius")),height=float(c.get("length")))
                    else:
                        continue
                    mesh.transform(transforms[name] @ origin_matrix(shape.find("origin")),inplace=True)
                    self.plotter.add_mesh(mesh,color="#32cbd1" if name=="sprayer_tcp" else "#d7e0e6",
                                          smooth_shading=True)
            tcp=transforms[model["tip"]]
            start=tcp[:3,3]
            self.plotter.add_mesh(pv.Sphere(radius=.008,center=start),color="#ffbc65")
            self.plotter.add_mesh(pv.Arrow(start=start,direction=tcp[:3,2],scale=.12),color="#ffbc65")
            self.plotter.add_axes()
            self.plotter.show_grid()
            if reset:
                self.plotter.reset_camera()
            self.plotter.render()
            self.info.setText("Nozzle exit in robot base (m):\n" + ", ".join(f"{v:.4f}" for v in start) +
                              "\nOrange arrow = spray direction. Collision envelope preview only.")
            return True
        except Exception as exc:
            QMessageBox.warning(self,"AUBO preview",str(exc))
            return False

    def save(self):
        if not self.refresh():
            return
        try:
            path=save_tcp(self.settings())
            self.info.setText(f"Saved: {path}\nRestart the MoveIt simulation to apply the new TCP.")
        except Exception as exc:
            QMessageBox.warning(self,"TCP settings",str(exc))

    def done(self,result):
        self.plotter.close()
        super().done(result)
