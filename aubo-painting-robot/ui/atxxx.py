"""Three-station ATXX comparison. The current route and CAD viewer are untouched."""
import json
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


STATUS = {"Keep":"#24cd88", "Overlap":"#ffd044", "Candidate":"#ff425c", "No hit":"#acb6ca", "Touch-up":"#ed91ff"}
ROUTE_COLORS = ["#41a3ff","#2fc993","#ff8e30"]


CHECK_STYLE = """
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #9cb5ca;
                       border-radius: 3px; background: #102131; }
QCheckBox::indicator:checked { background: #35d6df; border: 2px solid #caefff; }
"""


class Analysis(QThread):
    progress = Signal(str)

    def __init__(self, parent, args, process, compensate=False, optimize_spray=False, balance=False):
        super().__init__(parent)
        self.compensate = compensate
        self.optimize_spray = optimize_spray
        self.balance = balance
        self.args = args
        self.process = process
        self.stop = Event()
        self.result = self.error = None

    def run(self):
        try:
            self.result = analyse(*self.args, self.stop, self.progress.emit, process=self.process,
                                  compensate=self.compensate,optimize_spray=self.optimize_spray,balance=self.balance,
                                  auto_finish=self.balance)
            if self.balance and not self.stop.is_set():
                from core.atxxx_balance import publish
                try:
                    parent=final_directory("robot1").parents[1]/"ATXXX"/"final"
                    parent.mkdir(parents=True,exist_ok=True)
                    folder=publish(self.result,*self.args[1:3],parent,self.stop,self.progress.emit)
                    self.result["export_folder"]=str(folder)
                    self.result["export_report"]=json.loads((folder/"simulation.json").read_text())
                except Exception as exc:
                    self.result["export_error"]=str(exc) or type(exc).__name__
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class MergeJob(QThread):
    progress = Signal(str)

    def __init__(self,parent,args):
        super().__init__(parent)
        self.args=args
        self.stop=Event()
        self.result=self.error=None

    def run(self):
        try:
            if self.args[0].get("balance"):
                from core.atxxx_balance import publish
            else:
                from core.atxxx_merge import publish
            self.result=publish(*self.args,self.stop,self.progress.emit)
        except Exception as exc:
            self.error=str(exc) or type(exc).__name__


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
        self.film = QCheckBox("Estimate dry film and detect omission candidates")
        self.film.setStyleSheet(CHECK_STYLE)
        self.film.setChecked(True)
        grid.addWidget(self.film,3,0,1,3)
        self.compensate = QCheckBox("Compensate missed areas and thin film (simulation only)")
        self.compensate.setStyleSheet(CHECK_STYLE)
        self.compensate.setToolTip("Dry film enabled: include below-target areas. Otherwise fill missed areas only.")
        grid.addWidget(self.compensate,4,0,1,3)
        self.optimize=QCheckBox("Optimize spray ON/OFF · preserve motion and timing")
        self.optimize.setStyleSheet(CHECK_STYLE)
        self.optimize.setToolTip("Recheck all three paths with dry film enabled. Uses original ATXX paths only.")
        self.optimize.toggled.connect(self.change_mode)
        grid.addWidget(self.optimize,5,0,1,3)
        self.balance=QCheckBox("Balance 3 robots · fill gaps && auto-export")
        self.balance.setStyleSheet(CHECK_STYLE)
        self.balance.setToolTip("Check conveyor deadlines, rebuild transfers and save NPZ, CSV and joint JSON under trajectories/ATXXX/final.")
        self.balance.toggled.connect(self.change_balance)
        grid.addWidget(self.balance,6,0,1,3)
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

    def change_balance(self,enabled):
        if enabled:
            self.previous_balance=(self.optimize.isChecked(),self.film.isChecked(),self.compensate.isChecked())
            self.optimize.setChecked(False)
            self.film.setChecked(False)
            self.compensate.setChecked(False)
        else:
            optimize,film,compensate=self.previous_balance
            if not optimize:
                self.film.setChecked(film)
                self.compensate.setChecked(compensate)
            self.optimize.setChecked(optimize)
        self.optimize.setEnabled(not enabled)
        self.film.setEnabled(not enabled and not self.optimize.isChecked())
        self.compensate.setEnabled(not enabled and not self.optimize.isChecked())

    def change_mode(self,enabled):
        if enabled:
            self.previous=(self.film.isChecked(),self.compensate.isChecked())
            self.film.setChecked(True)
            self.compensate.setChecked(False)
        else:
            film,compensate=self.previous
            self.film.setChecked(film)
            self.compensate.setChecked(compensate)
        self.film.setEnabled(not enabled)
        self.compensate.setEnabled(not enabled)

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
                          self.process if self.film.isChecked() else None,
                          self.compensate.isChecked(),self.optimize.isChecked(),self.balance.isChecked())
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
        self.merge_job=None
        self.geometry_data=vertices,faces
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
        opt=data.get("optimization")
        self.colors=dict(STATUS)
        balance=data.get("balance")
        if balance:
            report=balance["report"]
            label("<b>Spray ON · recorded → proposed</b>")
            for robot in ROBOTS:
                before=report["before"][robot]
                after=report["after"][robot]
                reserve=report["recorded_margins_deg"][robot]
                line=label(f"{robot} · {before:.3f} → {after:.3f} s · min {min(reserve):.1f}°")
                line.setToolTip("Recorded joint reserve · "+" / ".join(f"J{i+1} {v:.1f}°" for i,v in enumerate(reserve)))
                label(f"With transfers · {report['original_elapsed_s'][robot]:.2f} → "
                      f"{report['projected_elapsed_s'][robot]:.2f} s")
                label(f"Reachable trials {report['feasible'][robot]} / {report['examined'][robot]} tested")
            old=np.ptp(list(report["before"].values()))
            new=np.ptp(list(report["after"].values()))
            label(f"<b>Spray time spread · {old:.2f} → {new:.2f} s</b>")
            label(f"Conveyor {report['speed_mm_s']:g} mm/s · Recorded reserve includes transfers.")
            for move in report["moves"]:
                a,b=move["destination_mm"]
                label(f"{move['donor']} → {move['receiver']} · {move['method']} {move['patches']} · "
                      f"{move['seconds']:.3f} s · X {a:.1f}–{b:.1f} mm · reserve {move['margin_deg']:.1f}°")
            label(f"Added passes · {report.get('added_passes',0)}")
            saved=data.get("export_report")
            if saved:
                stats=saved["coverage"]
                label(f"<b>Simulation · {saved['status']} · {stats['covered_percent']:.4f}%</b>")
                label(f"Missed {stats['original_missed_mm2']:,.2f} → {stats['missed_mm2']:,.2f} mm²"
                      f" · {stats['missed_samples']} samples")
                label(f"Last spray X {saved['finish_mm']:.2f} mm · Time to exit")
                for r,gap in saved["exit_margin_s"].items():
                    label(f"{r} · {gap:.3f} s")
                label("NPZ / CSV / joint JSON · "+data["export_folder"])
            elif report["moves"] or data.get("export_error") or report.get("added_passes"):
                self.merge=QPushButton("Validate transfers && cell · Save")
                self.merge.clicked.connect(self.validate_merge)
                box.addWidget(self.merge)
                self.merge_note=label("Preview only · "+data.get("export_error","Validation pending."))
            else:
                label("No feasible improvement found in the tested windows. Original assignment retained.")

        if opt:
            self.colors.update({"Spray OFF":"#ff5277","Restored":"#70ddff"})
            old=opt["before_bits"]
            changed=opt["candidates"]-opt["restored"]
            label(f"<b>Spray OFF · {changed} segments · {opt['saved_s']:.3f} s</b>")
            label(f"{opt['restored']} restored · Motion time unchanged")
            for i,plan in enumerate(opt["plans"]):
                label(f"R{i+1} · Spray time saved {plan['saved_s']:.3f} s")
            stat("Overlap before",area[np.isin(old,[3,5,6,7])].sum())
            stat("Missed before",area[old==0].sum())
            stat("Missed after",area[data["bits"]==0].sum())
            stat("Below target before",area[opt["before_film"]<data["target_um"]].sum())
            stat("Below target after",area[data["film"]<data["target_um"]].sum())
            save=QPushButton("Save spray plans · simulation NPZ")
            save.clicked.connect(self.save_plans)
            box.addWidget(save)
        preview=data.get("compensation")
        if preview:
            stat("Covered before",area[preview["before_bits"]!=0].sum())
            label(f"<b>{len(preview['regions'])} missed regions · {len(preview['passes'])} proposed passes</b>")
            for robot,reason in preview["unavailable"].items():
                label(f"{robot} unavailable · {reason}")
            if data["film"] is not None:
                stat("Below target before",preview["before_deficit"])
                stat("Below target after",preview["after_deficit"])
            if preview["passes"]:
                self.merge=QPushButton("Validate && merge · AT2–AT5")
                self.merge.clicked.connect(self.validate_merge)
                box.addWidget(self.merge)
                self.merge_note=label("Separate simulation CSV + joint JSON for changed robots only.")
            label("Preview only. Added passes require MoveIt collision and transfer validation. "
                  "Saved files are unchanged. Omission candidates use original film support only.")
            details=QComboBox()
            details.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            details.setMinimumContentsLength(20)
            for j,region in enumerate(preview["regions"],1):
                available=sorted({r[-1] for a in region["attempts"] for r in a["accessible"]})
                chosen=[a["selected"][-1] for a in region["attempts"] if a["selected"]]
                details.addItem(f"#{j} · Surface {region['patch']} · Reach {','.join(available) or '–'}"
                                f" · Used {','.join(chosen) or '–'} · Left {region['residual_mm2']:.1f} mm²")
            box.addWidget(details)
        stat("Projected covered" if preview else "Covered",total-counts[0])
        stat("Overlap ≥ 2",counts[[3,5,6,7]].sum())
        self.mode=QComboBox()
        self.mode.addItems(["All contributions","Missed only","Overlap only",
                            "Robot 1","Robot 2","Robot 3","R1 + R2 only","R1 + R3 only",
                            "R2 + R3 only","All three only"])
        box.addWidget(self.mode)
        label("<b>Spray paths · display only</b>")
        switches=QHBoxLayout()
        box.addLayout(switches)
        self.robots=[]
        for i,color in enumerate(ROUTE_COLORS):
            button=QCheckBox(f"Robot {i+1}")
            button.setChecked(True)
            button.setStyleSheet(CHECK_STYLE+f"QCheckBox {{color:{color}; font-weight:bold;}}")
            self.robots.append(button)
            switches.addWidget(button)
        options=QHBoxLayout()
        self.arrows=QCheckBox("Spray arrows")
        self.arrows.setChecked(True)
        self.cones=QCheckBox("Spray cones")
        options.addWidget(self.arrows)
        options.addWidget(self.cones)
        box.addLayout(options)
        self.filter=QComboBox()
        self.filter.addItems(["By robot","By segment status","All overlaps incl. candidates",
                              "Candidates only","Keep only","No target hit","Touch-ups only"])
        if opt:
            self.filter.setItemText(2,"Remaining overlaps")
            self.filter.setItemText(3,"Spray OFF only")
            self.filter.setItemText(6,"Restored only")
            self.filter.setItemText(4,"Keep only")
        if balance:
            self.filter.removeItem(6)
            self.filter.removeItem(3)
            self.filter.setItemText(2,"Overlap only")
        self.filter.setCurrentIndex(0 if balance else 1)
        box.addWidget(self.filter)
        self.totals=label("")
        self.segment=QComboBox()
        self.segment.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.segment.setMinimumContentsLength(20)
        box.addWidget(self.segment)
        self.info=label("")
        label("Arrows and cones sample the spray axis and full reach. Filters affect paths only.")
        if opt:
            label("Pink lines mark motion with spray disabled. Estimates use the sampled CAD and current settings.")
        elif balance:
            label("Path colors show the proposed robot assignment. Film estimation is off.")
        elif data["film"] is None:
            label("Enable dry film estimation to detect omission candidates.")
        else:
            label("Red candidates rely on other robots meeting the estimated target throughout. "
                  "Review before editing. Paths are unchanged.")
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
        if preview:
            self.mode.addItems(["Before compensation","Newly covered only"])
        if balance:
            self.mode.addItems(["Original assignment","Reassigned areas"])
        if opt:
            self.mode.addItems(["Before optimization","Before dry film","Changed coverage only"])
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
        self.route_actors=[]
        self.segment.currentIndexChanged.connect(self.draw_paths)
        for option in (self.arrows,self.cones):
            option.setStyleSheet(CHECK_STYLE)
            option.toggled.connect(self.draw_paths)
        for button in self.robots:
            button.toggled.connect(self.list_segments)
        self.filter.currentIndexChanged.connect(self.list_segments)
        self.list_segments()
        if preview or opt or balance:
            self.mode.currentIndexChanged.connect(self.list_segments)
        self.mode.currentIndexChanged.connect(self.redraw)
        self.redraw(0)
        self.plot.view_isometric()
        self.finished.connect(lambda _:self.plot.close())

    def save_plans(self):
        from core.atxxx_optimization import save_plans
        parent=QFileDialog.getExistingDirectory(self,"Save spray simulation in a new folder")
        if parent:
            try:
                dest=save_plans(self.data,parent)
                QMessageBox.information(self,"Simulation plans saved",str(dest))
            except Exception as exc:
                QMessageBox.warning(self,"ATXXX",str(exc))

    def validate_merge(self):
        if self.merge_job is not None:
            self.merge_job.stop.set()
            self.merge_note.setText("Cancelling validation…")
            return
        folder=QFileDialog.getExistingDirectory(self,"Save validated simulation in new subfolder")
        if not folder:
            return
        self.merge_job=MergeJob(self,(self.data,*self.geometry_data,folder))
        self.merge.setText("Cancel validation")
        self.merge_job.progress.connect(self.merge_note.setText)
        self.merge_job.finished.connect(self.merge_finished)
        self.merge_job.start()

    def merge_finished(self):
        job,self.merge_job=self.merge_job,None
        self.merge.setText("Validate transfers && cell · Save" if self.data.get("balance")
                           else "Validate && merge · AT2–AT5")
        if job.result:
            message=f"Simulation saved · {job.result}"
            try:
                saved=json.loads((job.result/"simulation.json").read_text())
                if "cell" in saved:
                    message+=f" · {saved['cell']['samples']:,} synchronized samples checked"
                stats=saved["coverage"]
                message+=f" · Replay missed {stats['missed_mm2']:,.1f} mm²"
                if "below_target_mm2" in stats:
                    message+=f" · Below target {stats['below_target_mm2']:,.1f} mm²"
            except (OSError,ValueError,KeyError):
                pass
            self.merge_note.setText(message)
        else:
            self.merge_note.setText(f"No export · {job.error}")
        job.deleteLater()

    def done(self,result):
        if self.merge_job is not None:
            self.validate_merge()
            return
        super().done(result)

    def closeEvent(self,event):
        if self.merge_job is not None:
            event.ignore()
            self.validate_merge()
        else:
            super().closeEvent(event)

    def display_tracks(self):
        if self.mode.currentText()=="Original assignment":
            return self.data["balance"]["original_tracks"]
        return self.data["overlays"]

    def list_segments(self, *_):
        self.segment.blockSignals(True)
        self.segment.clear()
        self.segment.addItem("All matching segments")
        self.matches=[]
        counts=dict.fromkeys(self.colors,0)
        mode=self.filter.currentIndex()
        allowed=(STATUS, STATUS, ("Overlap","Candidate"), ("Candidate",), ("Keep",), ("No hit",), ("Touch-up",))[mode]
        if self.data.get("optimization"):
            allowed=(self.colors,self.colors,("Overlap",),("Spray OFF",),("Keep",),
                     ("No hit",),("Restored",))[mode]
        if self.data.get("balance"):
            allowed=(STATUS,STATUS,("Overlap",),("Keep",),("No hit",))[mode]
        for i,track in enumerate(self.display_tracks()):
            if not self.robots[i].isChecked():
                continue
            for seg in track["segments"]:
                status=seg["status"]
                if status=="Touch-up" and self.mode.currentText()=="Before compensation":
                    continue
                counts[status]+=1
                if status not in allowed:
                    continue
                start,end=track["time"][[seg["start"],seg["end"]]]
                self.matches.append((i,seg))
                if "region" in seg:
                    x0,x1=seg["x_mm"]
                    self.segment.addItem(f"#{seg['region']} · R{i+1} · X {x0:.2f}–{x1:.2f} mm · {status}")
                else:
                    self.segment.addItem(f"R{i+1}  {start:.3f}–{end:.3f} s  ·  {status}")
        self.totals.setText(" &nbsp; ".join(
            f'<font color="{self.colors[k]}">● {k} {n}</font>' for k,n in counts.items() if n))
        self.segment.blockSignals(False)
        self.draw_paths()

    def draw_paths(self, *_):
        import pyvista as pv
        for name in self.route_actors:
            self.plot.remove_actor(name,reset_camera=False,render=False)
        self.route_actors.clear()

        def add(mesh,color,**style):
            name=f"route-{len(self.route_actors)}"
            self.route_actors.append(name)
            self.plot.add_mesh(mesh,name=name,color=color,lighting=False,reset_camera=False,
                               pickable=False,render=False,**style)

        choice=self.segment.currentIndex()
        rows=self.matches[choice-1:choice] if choice>0 else self.matches
        self.info.setText(f"{len(rows)} segments shown" if rows else "No matching segments")
        if choice>0:
            _,seg=rows[0]
            before=self.mode.currentText() in ("Before optimization","Before dry film")
            shared=seg.get("before_shared",seg["shared"]) if before else seg["shared"]
            if seg["status"]=="Spray OFF" and not before:
                self.info.setText(f"Spray OFF · Original footprint {seg['area']:,.1f} mm²")
            else:
                self.info.setText(f"Footprint {seg['area']:,.1f} mm² · Shared {shared:,.1f} mm²")
        for i,track in enumerate(self.display_tracks()):
            lines={}
            samples=[]
            points=track["points"]
            for robot,seg in rows:
                if robot!=i:
                    continue
                a,b=seg["start"],seg["end"]
                status=seg["status"]
                lines.setdefault(status,[]).extend([b-a+1,*range(a,b+1)])
                before=self.mode.currentText() in ("Before optimization","Before dry film")
                if status!="Spray OFF" or before:
                    samples.append((a+b)//2)
            if not lines:
                continue
            for status,cells in lines.items():
                color=self.colors[status] if self.filter.currentIndex() else ROUTE_COLORS[i]
                if status=="Spray OFF":
                    color=STATUS["Candidate"] if before else self.colors[status]
                mesh=pv.PolyData(points,lines=np.asarray(cells,dtype=np.int64))
                add(mesh,color,line_width=6 if status in ("Overlap","Candidate") else 3)
            color=ROUTE_COLORS[i]
            if not samples:
                continue
            if self.arrows.isChecked():
                ids=np.asarray(samples)[np.linspace(0,len(samples)-1,min(16,len(samples)),dtype=int)]
                arrows=pv.PolyData(points[ids])
                arrows["axis"]=track["axes"][ids]
                length=min(32.,float(track["depth"][ids].min())*.65)
                add(arrows.glyph(orient="axis",scale=False,factor=length,geom=pv.Arrow()),color)
            if self.cones.isChecked():
                for index in np.linspace(0,len(samples)-1,min(3,len(samples)),dtype=int):
                    j=samples[index]
                    axis=track["axes"][j]
                    h=track["depth"][j]
                    radius=h*np.tan(np.deg2rad(track["cone"])/2)
                    cone=pv.Cone(center=points[j]+axis*h/2,direction=-axis,height=h,
                                 radius=radius,resolution=36,capping=False)
                    add(cone,color,opacity=.18)
                    add(cone.extract_feature_edges(boundary_edges=True,feature_edges=False,
                            manifold_edges=False,non_manifold_edges=False),color,opacity=.7)
        self.plot.render()

    def inspect_cell(self,point,picker):
        mesh=picker.GetDataSet()
        cell=picker.GetCellId()
        if mesh is None or cell<0:
            return
        samples=mesh.GetCellData().GetArray("sample")
        if samples is None:
            return
        i=int(samples.GetTuple1(cell))
        bits,film=self.data["bits"],self.data["film"]
        if self.mode.currentText()=="Before compensation":
            preview=self.data["compensation"]
            bits,film=preview["before_bits"],preview["before_film"]
        if self.mode.currentText() in ("Before optimization","Before dry film"):
            opt=self.data["optimization"]
            bits,film=opt["before_bits"],opt["before_film"]
        if self.mode.currentText()=="Original assignment":
            bits=self.data["balance"]["before_bits"]
        text=f"Surface {self.data['labels'][i]} · {NAMES[bits[i]]}"
        if film is not None:
            text+=f" · Estimated {film[i]:.2f} µm"
        self.detail.setText(text)

    def redraw(self,index):
        self.detail.setText("Right-click a visible target to inspect its coverage.")
        bits=self.data["bits"]
        self.legend.setText("")
        if self.mode.itemText(index) in ("Original assignment","Reassigned areas"):
            original=self.data["balance"]["before_bits"]
            before=self.mode.itemText(index)=="Original assignment"
            rgb=COLORS[original if before else bits]
            mask=np.ones(len(bits),bool) if before else original!=bits
        elif self.mode.itemText(index) in ("Before compensation","Newly covered only"):
            before=self.data["compensation"]["before_bits"]
            if self.mode.itemText(index)=="Before compensation":
                rgb=COLORS[before]
                mask=np.ones(len(bits),bool)
            else:
                rgb=COLORS[bits]
                mask=(before==0)&(bits!=0)
        elif self.mode.itemText(index) in ("Before optimization","Changed coverage only"):
            old=self.data["optimization"]["before_bits"]
            before=self.mode.itemText(index)=="Before optimization"
            rgb=COLORS[old if before else bits]
            mask=np.ones(len(bits),bool) if before else old!=bits
        elif index==10 or self.mode.itemText(index)=="Before dry film":
            film=self.data["film"] if index==10 else self.data["optimization"]["before_film"]
            ratio=film/self.data["target_um"]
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
