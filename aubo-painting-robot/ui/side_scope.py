"""Read-only inspection of selected CAD samples in world millimetres."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QPushButton,QComboBox,QDoubleSpinBox,QHBoxLayout
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera


class SideScope(QDialog):
    def __init__(self,ctx,data,parent):
        super().__init__(parent)
        self.setWindowTitle("F AUTO SIDE · Stages 1–2 · Surface and distance inspection")
        self.resize(1120,780)
        layout=QVBoxLayout(self)
        self.ctx=ctx
        self.data=data
        self.xyz=preview_world_points(data["points_mm"],ctx["product"])
        self.visible_xyz=self.xyz[data["visible"]]
        red,yellow,green=data["area_mm2"]
        summary=(f"Selected side {red+yellow+green:,.0f} mm²   ·   Visible {green+yellow:,.0f} mm²   ·   "
                 f"Green ≤60° {green:,.0f}   ·   Yellow >60° {yellow:,.0f}   ·   Red hidden / back / outside view {red:,.0f} mm²")
        if len(self.visible_xyz):
            x,y,z=np.ptp(self.visible_xyz,axis=0)
            summary+=f"\nVisible sample span   X {x:.1f} mm   ·   Z {z:.1f} mm   ·   Y depth range {y:.1f} mm"
        else:
            summary+="\nNo visible samples. Change the viewing direction or selection."
        layout.addWidget(QLabel(summary))
        layout.addWidget(QLabel("Grey = CAD reference. Angles use the viewing ray. Sample estimates only. No trajectory or IK."))
        self.layers=QComboBox()
        self.layers.addItems(["3D · CAD and selection","3D · Selected samples only","X–Z · Visible samples coloured by World Y"])
        layout.addWidget(self.layers)
        self.window_data=data.get("distance")
        self.details=QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        if self.window_data:
            self.layers.addItems(["2 · Nozzle plane and distance · 3D","2 · Distance map · X–Z"])
            row=QHBoxLayout()
            self.controls=QLabel("Nozzle World Y (mm)")
            row.addWidget(self.controls)
            self.nozzle_y=QDoubleSpinBox()
            self.nozzle_y.setDecimals(6)
            self.nozzle_y.setRange(*self.window_data["span"])
            self.nozzle_y.setKeyboardTracking(False)
            self.nozzle_y.setValue(self.window_data["best_y_mm"])
            row.addWidget(self.nozzle_y)
            self.best_button=QPushButton("Best sampled area")
            row.addWidget(self.best_button)
            row.addStretch()
            layout.addLayout(row)
            self.best_button.clicked.connect(self.reset_y)
            self.nozzle_y.valueChanged.connect(lambda _:self.draw(self.layers.currentIndex()))
        else:
            self.details.setText("Stage 2 · "+data["distance_error"])
        self.plot=QtInteractor(self)
        layout.addWidget(self.plot.interactor,1)
        button=QPushButton("Close")
        button.clicked.connect(self.reject)
        layout.addWidget(button)
        self.layers.currentIndexChanged.connect(self.draw)
        if self.window_data:self.layers.setCurrentIndex(3)
        else:self.draw(0)

    def reset_y(self):
        self.nozzle_y.setValue(self.window_data["best_y_mm"])

    def distance_layer(self,flat):
        from core.side_scope import NEAR_MM,FAR_MM
        data=self.data
        sign=data["side_sign"]
        y=self.nozzle_y.value()
        gap=sign*(y-self.xyz[:,1])
        valid=data["eligible"]
        near=valid & (gap<NEAR_MM-1e-6)
        far=valid & (gap>FAR_MM+1e-6)
        ok=valid & ~near & ~far
        w=data["weights_mm2"]
        common=self.window_data["common"]
        interval=(f"Eligible samples · common Y {common[0]:.3f} … {common[1]:.3f} mm" if common
                  else f"No common Y · excess depth {self.window_data['missing_mm']:.2f} mm")
        percent=100*w[ok].sum()/w.sum()
        if not ok.all():percent=min(99.99,percent)
        self.details.setText(f"{interval}   ·   Spray {'−Y' if sign>0 else '+Y'}   ·   "
            f"In range {w[ok].sum():,.0f} mm² of {w.sum():,.0f} selected ({percent:.2f}%)\n"
            "Green 80–150 mm   ·   Orange too close   ·   Blue too far   ·   Red hidden or angle excluded   ·   "
            "Distance simulation only. Gun clearance, robot reach and coating quality unverified.")
        for mask,color in ((~valid,"#ef4545"),(near,"#ffa332"),(far,"#409fff"),(ok,"#31da87")):
            pts=self.xyz[mask]
            if len(pts):
                self.plot.add_points(pts*[1,0,1] if flat else pts,color=color,point_size=4)
        if flat:
            self.plot.view_xz()
            self.plot.enable_parallel_projection()
            self.plot.reset_camera()
        else:
            xmin,_,zmin=self.xyz.min(0)
            xmax,_,zmax=self.xyz.max(0)
            plane=pv.PolyData(np.array([[xmin,y,zmin],[xmax,y,zmin],[xmax,y,zmax],[xmin,y,zmax]]),
                              np.array([4,0,1,2,3]))
            self.plot.add_mesh(plane,color="#76ebff",opacity=.22,show_edges=True)
            _apply_camera(self.plot,self.ctx["camera"])
            self.plot.reset_camera()

    def draw(self,index):
        plot=self.plot
        restore=(plot.camera_position,plot.camera.GetParallelScale()) if (
            index>=3 and getattr(self,"_last_layer",None)==index) else None
        self._last_layer=index
        plot.clear()
        plot.set_background("#162330")
        if self.window_data:
            self.details.setVisible(index>=3)
            for widget in (self.nozzle_y,self.controls,self.best_button):
                widget.setVisible(index>=3)
        if index>=3:
            self.distance_layer(index==4)
        elif index==2:
            xyz=self.visible_xyz
            if len(xyz):
                plot.add_mesh(pv.PolyData(xyz*np.array([1.,0.,1.])),scalars=xyz[:,1],
                              cmap="viridis",point_size=5,scalar_bar_args={"title":"World Y (mm)"})
                plot.view_xz()
                plot.enable_parallel_projection()
                plot.reset_camera()
                plot.show_bounds(show_yaxis=False,xtitle="X (mm)",ztitle="Z (mm)")
            else:
                plot.add_text("No visible samples")
        else:
            if index==0:
                f=self.ctx["faces"]
                mesh=pv.PolyData(preview_world_points(self.ctx["vertices"],self.ctx["product"]),
                                 np.c_[np.full(len(f),3),f].ravel())
                plot.add_mesh(mesh,color="#b3bdc6",opacity=.25)
            for k,color in enumerate(("#ff5252","#ffd34d","#33dc83")):
                pts=self.xyz[self.data["classes"]==k]
                if len(pts):plot.add_points(pts,color=color,point_size=4)
            _apply_camera(plot,self.ctx["camera"])
        if restore:
            plot.camera_position=restore[0]
            plot.camera.SetParallelScale(restore[1])
            plot.renderer.ResetCameraClippingRange()
        plot.render()

    def done(self,code):
        self.plot.close()
        super().done(code)
