"""Show every independent nominal target before optional checked-route planning."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import QDialog,QVBoxLayout,QHBoxLayout,QLabel,QCheckBox,QPushButton
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera


class StandardTargetPreview(QDialog):
    def __init__(self,vertices,faces,product,camera,robot,result,parent=None,*,allow_continue=True):
        super().__init__(parent)
        self.setWindowTitle(robot.upper()+" — Standard waypoints · complete nominal target preview")
        self.resize(1200,820)
        layout=QVBoxLayout(self)
        n=len(result["nozzle_mm"])
        area=result["represented_area_mm2"]/result["selected_area_mm2"]*100.
        stats=QLabel(f"{n:,} waypoints · {result['represented_face_count']:,}/{result['selected_face_count']:,} selected CAD faces · "
                     f"{area:.2f}% nominal target area represented · 90° incidence · "
                     f"{result['standoff_mm']:.3f} mm spray distance · {result['footprint_mm']:.2f} mm footprint")
        stats.setWordWrap(True);layout.addWidget(stats)
        note=QLabel("All design targets are shown, including potentially obstructed or unreachable targets. "
                    "This is ideal geometric coverage, not validated coating or a connected robot trajectory. "
                    "No automatic removal, IK, wall or collision screening has occurred.")
        aubo=bool(getattr(parent,"aubo_simulation",False))
        if aubo:
            note.setText(note.text()+" Close this preview and run Analyse Trajectory X for six-axis AUBO validation.")
        if result["degenerate_face_count"]:
            note.setText(note.text()+f" {result['degenerate_face_count']} zero-area triangles have no defined spray normal.")
        note.setWordWrap(True);layout.addWidget(note)
        controls=QHBoxLayout()
        self.tcp=QCheckBox("Nozzle waypoints");self.tcp.setChecked(True)
        self.targets=QCheckBox("Surface impact points");self.targets.setChecked(True)
        self.rays=QCheckBox("Spray directions");self.rays.setChecked(False)
        for checkbox in (self.tcp,self.targets,self.rays):controls.addWidget(checkbox)
        controls.addStretch();layout.addLayout(controls)
        self.plot=QtInteractor(self,auto_update=False)
        layout.addWidget(self.plot.interactor,1)
        self.plot.set_background("#0a1420")
        points=preview_world_points(vertices,product)
        faces=np.asarray(faces,int)
        self.plot.add_mesh(pv.PolyData(points,np.c_[np.full(len(faces),3),faces].ravel()),
                           color="#8796a5",opacity=.40,render=False)
        chosen=faces[result["selected_mask"]]
        self.plot.add_mesh(pv.PolyData(points,np.c_[np.full(len(chosen),3),chosen].ravel()),
                           color="#2ba9ae",opacity=.38,render=False)
        self.nozzle=preview_world_points(result["nozzle_mm"],product)
        self.impact=preview_world_points(result["surface_mm"],product)
        self.actors={
            "tcp":self.plot.add_points(self.nozzle,color="#ffda64",point_size=5,render_points_as_spheres=True,render=False),
            "targets":self.plot.add_points(self.impact,color="#32dce2",point_size=4,render_points_as_spheres=True,render=False)}
        self.ray_actor=None
        self.tcp.toggled.connect(lambda checked:self._visible("tcp",checked))
        self.targets.toggled.connect(lambda checked:self._visible("targets",checked))
        self.rays.toggled.connect(self._rays)
        _apply_camera(self.plot,camera)
        self.plot.render()
        buttons=QHBoxLayout()
        buttons.addStretch()
        close=QPushButton("Close preview");close.clicked.connect(self.reject);buttons.addWidget(close)
        if allow_continue and not aubo:
            proceed=QPushButton("Generate checked route candidates")
            proceed.setToolTip("Separate geometry and robot checks may withhold unsafe candidates. The complete nominal preview remains unchanged.")
            proceed.clicked.connect(self.accept);buttons.addWidget(proceed)
        layout.addLayout(buttons)

    def _visible(self,key,checked):
        self.actors[key].SetVisibility(checked)
        self.plot.render()

    def _rays(self,checked):
        if checked and self.ray_actor is None:
            n=len(self.nozzle)
            pts=np.stack((self.nozzle,self.impact),axis=1).reshape(-1,3)
            lines=np.c_[np.full(n,2),np.arange(2*n).reshape(n,2)].ravel()
            self.ray_actor=self.plot.add_mesh(pv.PolyData(pts,lines=lines),color="#27c6e7",line_width=1,opacity=.65,render=False)
        if self.ray_actor is not None:self.ray_actor.SetVisibility(checked)
        self.plot.render()

    def done(self,code):
        self.plot.close()
        super().done(code)
