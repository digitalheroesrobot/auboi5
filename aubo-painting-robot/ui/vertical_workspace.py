"""Sampled vertical reach map. Animation is local to this dialog."""
import threading
from pathlib import Path
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QThread,Signal,QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QPushButton,QLabel,
                               QSpinBox,QComboBox,QProgressBar,QMessageBox)
from core import compute_backend
from core.aubo_preview import load_model
from Axial_IK import AxialIK
from Vertical_Workspace import study
from scipy.spatial.transform import Rotation


class Scan(QThread):
    progress=Signal(int,int)
    def __init__(self,args,refresh,parent):
        super().__init__(parent)
        self.args=args
        self.refresh=refresh
        self.cancel=threading.Event()
        self.result=None
        self.error=None

    def run(self):
        def stop():
            if self.cancel.is_set():raise InterruptedError
        try:
            self.result=study(*self.args,stop,self.progress.emit,self.refresh)
        except InterruptedError:
            pass
        except Exception as exc:
            self.error=str(exc)


class VerticalWorkspace(QDialog):
    def __init__(self,base,mesh,speed,parent):
        super().__init__(parent)
        self.setWindowTitle("Analyse Vertical Workspace · AUBO i5")
        self.resize(1150,820)
        self.base=base
        self.mesh=mesh
        self.worker=None
        self.data=None
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.spec,_=load_model(Path(__file__).resolve().parents[2])
        m=self.spec
        self.model=AxialIK(m["urdf"],m["base"],m["tip"],m["joints"])
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel("World coordinates in mm · Kinematic estimate only. Check the moving product, walls, hoses and self-collision in ATX / MoveIt."))
        self.ranges=[]
        origin=base[:3,3]*1000
        center=mesh.center if mesh is not None else origin+[0,500,300]
        side=1 if center[1]>=origin[1] else -1
        front=(mesh.bounds[2] if side>0 else mesh.bounds[3]) if mesh is not None else center[1]
        y=front-side*125
        zmin,zmax=mesh.bounds[4:6] if mesh is not None else (origin[2],origin[2]+600)
        row=QHBoxLayout()
        layout.addLayout(row)
        def spin(label,value,low=-50000,high=50000):
            row.addWidget(QLabel(label))
            box=QSpinBox()
            box.setRange(low,high)
            box.setValue(round(value))
            row.addWidget(box)
            return box
        for label,lo,hi,step in (("X",origin[0]-600,origin[0]+600,100),
                                  ("Y",y-50,y+50,25),("Z",zmin-50,zmax+50,20)):
            self.ranges.append((spin(label+" min",lo),spin("max",hi),spin("step",step,1,500)))
        row=QHBoxLayout()
        layout.addLayout(row)
        self.yaw=spin("Aim yaw from +X (°)",side*90,-180,180)
        self.tilt=spin("Elevation (°)",0,-85,85)
        self.stroke_height_spin=spin("Required stroke",max(1,zmax-zmin),1,5000)
        self.speed=spin("Mean mm/s",speed,1,350)
        self.run=QPushButton("Analyse / reuse cache")
        self.run.clicked.connect(lambda:self.start(False))
        row.addWidget(self.run)
        self.force=QPushButton("Recalculate")
        self.force.clicked.connect(lambda:self.start(True))
        row.addWidget(self.force)
        self.cancel=QPushButton("Cancel")
        self.cancel.clicked.connect(self.stop)
        row.addWidget(self.cancel)
        self.bar=QProgressBar()
        layout.addWidget(self.bar)
        row=QHBoxLayout()
        layout.addLayout(row)
        self.metric_combo=QComboBox()
        self.metric_combo.addItems(["Feasibility","Stroke height","Mean speed","Joint margin","Minimum singular value"])
        self.metric_combo.currentIndexChanged.connect(self.draw)
        row.addWidget(self.metric_combo)
        self.legend=QLabel()
        row.addWidget(self.legend)
        self.refine=QPushButton("Refine selected XY")
        self.refine.clicked.connect(self.zoom)
        row.addWidget(self.refine)
        self.play=QPushButton("Pause / play")
        self.play.clicked.connect(self.toggle)
        row.addWidget(self.play)
        self.plot=QtInteractor(self,auto_update=False)
        layout.addWidget(self.plot.interactor,1)
        self.plot.set_background("#12202e")
        self.info=QLabel("Select Analyse, then click a stroke to inspect the joint motion.")
        layout.addWidget(self.info)
        self.stroke_height_spin.valueChanged.connect(self.draw)
        self.speed.valueChanged.connect(self.draw)
        self.actors={}
        self.plot.enable_mesh_picking(callback=self.pick,show_message=False,show=False,left_clicking=True,use_actor=True)
        self.draw()

    def zoom(self):
        if self.worker or not self.selected:return
        for key,(low,high,spacing) in zip(("x","y"),self.ranges):
            middle=round(self.selected[key]*1000)
            half=spacing.value()
            low.setValue(middle-half)
            high.setValue(middle+half)
            spacing.setValue(max(2,half//5))
        zstep=self.ranges[2][-1]
        zstep.setValue(max(2,zstep.value()//4))
        self.start(False)

    def stop(self):
        if self.worker:self.worker.cancel.set()

    def start(self,refresh):
        if self.worker:return
        self.timer.stop()
        yaw,tilt=np.deg2rad([self.yaw.value(),self.tilt.value()])
        axis=[np.cos(yaw)*np.cos(tilt),np.sin(yaw)*np.cos(tilt),np.sin(tilt)]
        box=[(a.value()/1000,b.value()/1000) for a,b,_ in self.ranges]
        steps=[c.value()/1000 for _,_,c in self.ranges]
        self.worker=Scan((self.model,self.spec,self.base,axis,box,steps),refresh,self)
        self.bar.setValue(0)
        self.worker.progress.connect(self.update_bar)
        self.worker.finished.connect(self.completed)
        self.run.setEnabled(False)
        self.force.setEnabled(False)
        self.worker.start()

    def update_bar(self,i,n):
        self.bar.setValue(int(i*100/n))

    def completed(self):
        worker=self.worker
        self.worker=None
        self.run.setEnabled(True)
        self.force.setEnabled(True)
        if worker.error:QMessageBox.warning(self,"Vertical workspace",worker.error)
        if worker.result:
            self.data=worker.result
            self.bar.setValue(100)
            self.draw()
        worker.deleteLater()

    def draw(self,*args):
        self.timer.stop()
        self.selected=None
        self.plot.clear()
        self.actors={}
        if self.mesh is not None:
            self.plot.add_mesh(self.mesh,opacity=.18,color="silver",pickable=False,render=False)
        self.plot.add_axes()
        if self.data:
            rows=self.data["rows"]
            mode=self.metric_combo.currentIndex()
            key=["height","height","speed","margin","sigma"][mode]
            maximum=max(r[key] for r in rows)
            self.legend.setText("Green meets both · Yellow slow · Orange short · Red no run" if not mode else
                f"Red → green · 0 to {maximum*[1,1000,1000,57.29578,1][mode]:.3f} "+["","mm","mm/s","deg",""][mode])
            for r in rows:
                if mode and maximum:
                    fraction=r[key]/maximum
                    color=(1.-fraction,fraction,.25)
                else:
                    color=("#f05252" if not r["height"] else "#fa9030" if r["height"]*1000+1e-6<self.stroke_height_spin.value()
                           else "#facc15" if r["speed"]*1000<self.speed.value() else "#32cd88")
                ends=np.array([[r["x"],r["y"],r[k]] for k in ("low","high")])*1000
                actor=self.plot.add_mesh(pv.Line(*ends),color=color,line_width=6,render=False)
                self.actors[actor.GetAddressAsString("")]=r
            best=max(rows,key=lambda r:(r["height"]*1000>=self.stroke_height_spin.value(),r["speed"]*1000>=self.speed.value(),r["height"],r["margin"]))
            if best["height"]:self.select(best)
            else:self.info.setText("No continuous stroke in this sampled box.")
        self.plot.reset_camera()
        self.plot.render()

    def pick(self,actor):
        row=self.actors.get(actor.GetAddressAsString(""))
        if row is not None:self.select(row)

    def select(self,row):
        self.timer.stop()
        self.selected=row
        self.plot.remove_actor("arm",render=False)
        self.info.setText(f"X {row['x']*1000:.0f}  Y {row['y']*1000:.0f}  Z {row['low']*1000:.0f} … {row['high']*1000:.0f} mm   "
                          f"Stroke {row['height']*1000:.0f} mm   Estimated maximum mean {row['speed']*1000:.1f} mm/s   "
                          f"Margin {np.degrees(row['margin']):.1f}°   σ min {row['sigma']:.4f}")
        if row["joints"]:
            self.frame=0
            self.animate()
            self.timer.start(40)
        else:self.plot.render()

    def toggle(self):
        if self.timer.isActive():self.timer.stop()
        elif self.selected and self.selected["joints"]:self.timer.start(40)

    def animate(self):
        row=self.selected
        duration=row["height"]/min(row["speed"],self.speed.value()/1000)
        phase=1-abs((self.frame*.04/duration)%2-1)
        q=[np.interp(phase,row["phase"],values) for values in zip(*row["joints"])]
        self.frame+=1
        p=self.base[:3,3].copy()
        rot=self.base[:3,:3].copy()
        nodes=[p]
        for delta,R,index,axis in self.model.chain:
            p=p+rot@delta
            nodes.append(p)
            rot=rot@R
            if index is not None:rot=rot@Rotation.from_rotvec(axis*q[index]).as_matrix()
        self.plot.add_mesh(pv.lines_from_points(np.asarray(nodes)*1000),name="arm",line_width=10,
                           color="#82cdff",pickable=False,reset_camera=False,render_lines_as_tubes=True)

    def done(self,code):
        self.stop()
        if self.worker:self.worker.wait()
        self.timer.stop()
        self.plot.close()
        super().done(code)
