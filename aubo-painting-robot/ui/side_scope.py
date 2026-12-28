"""Read-only inspection of selected CAD samples in world millimetres."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QPushButton,QComboBox
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera


class SideScope(QDialog):
    def __init__(self,ctx,data,parent):
        super().__init__(parent)
        self.setWindowTitle("F AUTO SIDE · Stage 1 only · Surface inspection")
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
        self.plot=QtInteractor(self)
        layout.addWidget(self.plot.interactor,1)
        button=QPushButton("Close")
        button.clicked.connect(self.reject)
        layout.addWidget(button)
        self.layers.currentIndexChanged.connect(self.draw)
        self.draw(0)

    def draw(self,index):
        plot=self.plot
        plot.clear()
        plot.set_background("#162330")
        if index==2:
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
        plot.render()

    def done(self,code):
        self.plot.close()
        super().done(code)
