"""Three-station ATXX comparison. The current route and CAD viewer are untouched."""
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget, QScrollArea)

from core.atxxx import analyse, ROBOTS
from core.atxx import final_directory

COLORS = np.array([[190,201,212],[65,163,255],[47,201,147],[255,206,68],
                   [255,142,48],[255,206,68],[255,206,68],[255,72,94]],np.uint8)
NAMES = ("Missed","Robot 1 only","Robot 2 only","R1 + R2","Robot 3 only",
         "R1 + R3","R2 + R3","All three")


class Analysis(QThread):
    progress = Signal(str)

    def __init__(self, parent, args, process):
        super().__init__(parent)
        self.args = args
        self.process = process
        self.stop = Event()
        self.result = self.error = None

    def run(self):
        try:
            self.result = analyse(*self.args, self.stop, self.progress.emit, process=self.process)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Comparison(QDialog):
    def __init__(self, parent, vertices, faces, target, labels, process):
        super().__init__(parent)
        self.setWindowTitle("ATXXX · Three-robot coverage")
        self.geometry_data = vertices, faces, target, labels
        self.process = process
        self.job = None
        self.paths = {}
        self.fields = {}
        self.resize(590,360)
        layout = QVBoxLayout(self)
        note = QLabel("Choose one final ATXX result per robot. The analysis includes all reviewed "
                      "Paint surfaces on the open product, even those with no assigned robot.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.inputs = QWidget()
        grid = QGridLayout(self.inputs)
        grid.setContentsMargins(0,0,0,0)
        for i,robot in enumerate(ROBOTS):
            field = QLabel("No NPZ selected")
            self.fields[robot] = field
            button = QPushButton("Browse…")
            button.clicked.connect(lambda _,r=robot:self.choose(r))
            grid.addWidget(QLabel(f"Robot {i+1}"),i,0)
            grid.addWidget(field,i,1)
            grid.addWidget(button,i,2)
        grid.setColumnStretch(1,1)
        self.film = QCheckBox("Estimate dry film using current coating settings (slower)")
        grid.addWidget(self.film,3,0,1,3)
        layout.addWidget(self.inputs)
        self.status = QLabel("Product-local simulation · Read only")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.start = QPushButton("Analyse coverage")
        self.start.setEnabled(False)
        self.start.clicked.connect(self.analyse)
        self.cancel = QPushButton("Close")
        self.cancel.clicked.connect(self.reject)
        actions.addWidget(self.cancel)
        actions.addWidget(self.start)
        layout.addLayout(actions)

    def choose(self, robot):
        filename,_ = QFileDialog.getOpenFileName(self,robot+" · Final ATXX result",
            self.paths.get(robot,str(final_directory(robot))),"ATXX result (*.npz)")
        if not filename:
            return
        try:
            with np.load(filename,allow_pickle=False) as data:
                if str(data.get("ml_source",""))!="ATXX" or str(data.get("robot",""))!=robot:
                    raise ValueError(f"Choose a final ATXX NPZ for {robot}.")
        except Exception as exc:
            QMessageBox.warning(self,"ATXXX",str(exc))
            return
        self.paths[robot]=filename
        self.fields[robot].setText(Path(filename).name)
        self.fields[robot].setToolTip(filename)
        self.start.setEnabled(len(self.paths)==3)

    def analyse(self):
        self.inputs.setEnabled(False)
        self.start.setEnabled(False)
        self.cancel.setText("Cancel")
        self.job=Analysis(self,([self.paths[k] for k in ROBOTS],*self.geometry_data),
                          self.process if self.film.isChecked() else None)
        self.job.progress.connect(self.status.setText)
        self.job.finished.connect(self.finished_job)
        self.job.start()

    def reject(self):
        if self.job is not None:
            self.job.stop.set()
            self.status.setText("Cancelling…")
            return
        super().reject()

    def closeEvent(self,event):
        if self.job is not None:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)

    def finished_job(self):
        job,self.job=self.job,None
        job.deleteLater()
        self.inputs.setEnabled(True)
        self.start.setEnabled(True)
        self.cancel.setText("Close")
        if job.stop.is_set():
            self.status.setText("Cancelled")
        elif job.error:
            self.status.setText(job.error)
        else:
            self.status.setText("Analysis complete")
            try:
                view=Results(self,job.result,*self.geometry_data[:3])
                view.exec()
                view.deleteLater()
            except Exception as exc:
                QMessageBox.warning(self,"ATXXX",str(exc))


class Results(QDialog):
    def __init__(self,parent,data,vertices,faces,target):
        super().__init__(parent)
        import pyvista as pv
        from pyvistaqt import QtInteractor
        self.data=data
        self.setWindowTitle("ATXXX · Combined spray coverage · Simulation")
        self.resize(1200,780)
        layout=QHBoxLayout(self)
        self.plot=QtInteractor(self,auto_update=False)
        self.plot.set_background("#0A1520",top="#193048")
        layout.addWidget(self.plot.interactor,1)
        side=QScrollArea()
        side.setWidgetResizable(True)
        side.setFixedWidth(360)
        layout.addWidget(side)
        panel=QWidget()
        side.setWidget(panel)
        box=QVBoxLayout(panel)
        area=data["area"]
        total=area.sum()
        counts=data["by_mask"]

        def label(text):
            line=QLabel(text)
            line.setWordWrap(True)
            box.addWidget(line)
            return line

        def stat(name,value,color=None):
            line=QHBoxLayout()
            bullet="" if color is None else '<font color="#%02x%02x%02x">●</font> ' % tuple(color)
            line.addWidget(QLabel(bullet+name))
            line.addStretch()
            line.addWidget(QLabel(f"{value:,.1f}   {100*value/total:.2f}%"))
            box.addLayout(line)

        for warning in data.get("warnings", []):
            note=label(warning)
            note.setStyleSheet("color:#ffce44; background:#352b18; padding:8px;")
        label(f"<b>Target area · {total:,.1f} mm²</b>")
        stat("Covered",total-counts[0])
        stat("Overlap ≥ 2",counts[[3,5,6,7]].sum())
        self.mode=QComboBox()
        self.mode.addItems(["All contributions","Missed only","Overlap only",
                            "Robot 1","Robot 2","Robot 3","R1 + R2 only","R1 + R3 only",
                            "R2 + R3 only","All three only"])
        box.addWidget(self.mode)
        label("<b>Area by combination · mm²</b>")
        for i in (1,2,4,3,5,6,7,0):
            stat(NAMES[i],counts[i],COLORS[i])
        label("<b>Per robot · includes shared area</b>")
        for i,robot in enumerate(ROBOTS):
            stat(f"Robot {i+1}",counts[(np.arange(8)&(1<<i))!=0].sum())
        if data["film"] is not None:
            film,goal=data["film"],data["target_um"]
            self.mode.addItem("Dry film estimate")
            label(f"<b>Estimated dry film · target {goal:g} µm</b>")
            label(f"Mean {np.average(film,weights=area):.1f} µm · Peak {film.max():.1f} µm")
            stat("Below target",area[film<goal].sum())
            stat("Above target",area[film>goal].sum())
            label("Uncalibrated estimate using the current coating settings and visible cone hits.")
        label("Overlap counts distinct robots. Repeated passes by one robot count once. "
              "Dark grey surfaces are outside the target.")
        self.legend=label("")
        self.detail=label("")
        reset=QPushButton("Reset view")
        reset.clicked.connect(lambda:self.plot.view_isometric())
        box.addWidget(reset)
        close=QPushButton("Close")
        close.clicked.connect(self.accept)
        box.addWidget(close)
        box.addStretch()
        tri=data["triangles"]
        self.mesh=pv.PolyData(tri.reshape(-1,3),np.c_[np.full(len(tri),3),
                              np.arange(3*len(tri)).reshape(-1,3)].ravel())
        if (~target).any():
            other=faces[~target]
            self.plot.add_mesh(pv.PolyData(vertices,np.c_[np.full(len(other),3),other].ravel()),
                               color="#607587",opacity=.16,pickable=False)
        self.mesh.cell_data["sample"]=np.arange(len(tri))
        self.plot.add_axes()
        self.plot.enable_surface_point_picking(self.inspect_cell,show_message=False,
            show_point=False,use_picker=True,picker="cell",tolerance=.001)
        self.mode.currentIndexChanged.connect(self.redraw)
        self.redraw(0)
        self.plot.view_isometric()
        self.finished.connect(lambda _:self.plot.close())

    def inspect_cell(self,point,picker):
        mesh=picker.GetDataSet()
        cell=picker.GetCellId()
        if mesh is None or cell<0:
            return
        samples=mesh.GetCellData().GetArray("sample")
        if samples is None:
            return
        i=int(samples.GetTuple1(cell))
        text=f"Surface {self.data['labels'][i]} · {NAMES[self.data['bits'][i]]}"
        if self.data["film"] is not None:
            text+=f" · Estimated {self.data['film'][i]:.2f} µm"
        self.detail.setText(text)

    def redraw(self,index):
        self.detail.setText("Right-click a visible target to inspect its coverage.")
        bits=self.data["bits"]
        self.legend.setText("")
        if index==10:
            ratio=self.data["film"]/self.data["target_um"]
            colors=np.array([[190,201,212],[73,168,255],[50,210,150],[255,96,80]],np.uint8)
            rgb=colors[np.where(ratio==0,0,np.where(ratio<.9,1,np.where(ratio<=1.1,2,3)))]
            self.legend.setText("Grey 0 · Blue below 90% · Green 90–110% · Red above 110% of target")
            mask=np.ones(len(bits),bool)
        else:
            rgb=COLORS[bits]
            if index==0:
                mask=np.ones(len(bits),bool)
            elif index==1:
                mask=bits==0
            elif index==2:
                mask=np.isin(bits,[3,5,6,7])
            elif index<=5:
                mask=(bits & (1<<(index-3)))!=0
            else:
                mask=bits==(3,5,6,7)[index-6]
        self.plot.remove_actor("coverage",reset_camera=False,render=False)
        self.plot.remove_actor("context",reset_camera=False,render=False)
        if mask.any():
            part=self.mesh if mask.all() else self.mesh.extract_cells(mask)
            self.plot.add_mesh(part,scalars=rgb[mask],preference="cell",rgb=True,
                name="coverage",lighting=False,reset_camera=False,show_scalar_bar=False)
        else:
            self.legend.setText("No surfaces in this category.")
        if not mask.all():
            self.plot.add_mesh(self.mesh.extract_cells(~mask),color="#8FA2B0",opacity=.09,
                               name="context",reset_camera=False,pickable=False)
        self.plot.render()
