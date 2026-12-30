"""Non-executable independent pose report, with a World X station selector."""
import csv
import json
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,
    QPushButton,QFileDialog,QMessageBox,QTabWidget,QWidget,QCheckBox,QGridLayout,QGroupBox,QDialogButtonBox,QScrollArea,QPlainTextEdit)
from core.standard_waypoints import preview_world_points
from ui.standard_waypoints_dialog import _apply_camera
from ui.atx_group_graph import ATXGroupGraph
from core.atx_group_availability import catalogue_filename,surfaces_without_sparse_controls,selected_windows as read_selected_windows,selected_pose_rows,export_windows


def d1_pass(result, gid):
    """Read the recorded D1 clock and transform product coordinates to station mm."""
    rows=[p for p in result["poses"] if p["group_id"]==gid]
    cfg=result.get("side_conveyor") or {}
    if len(rows)<2 or "axis" not in cfg or not all(
            p.get("d1_start_m") is not None and p.get("d1_time_s") is not None for p in rows):
        return None
    rows.sort(key=lambda p:p["special_point_index"])
    start=rows[0]["d1_start_m"]
    t=np.array([p["d1_time_s"] for p in rows])
    offsets=np.array([p["conveyor_offset_m"] for p in rows])
    if not (all(p["d1_start_m"]==start for p in rows) and np.all(np.diff(t)>0)
            and np.allclose(offsets*1000,t*cfg["conveyor_mm_s"],atol=1e-6,rtol=0)):
        return None
    xyz=np.array([p["nozzle_mm"] for p in rows])+1000*offsets[:,None]*np.asarray(cfg["axis"])
    spray=np.array([p["spray_on"] for p in rows],bool)
    on=spray[1:] & spray[:-1]
    seconds=float(np.diff(t)[on].sum())
    length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1)[on].sum())
    grid=result["world_x_m"]
    lo=int(np.argmin(np.abs(np.asarray(grid)-start)))
    end=start+offsets[-1]
    hi=int(np.searchsorted(grid,end-1e-9))
    if abs(grid[lo]-start)>1e-9 or hi<=lo or seconds<=0:return None
    return dict(lo=lo,hi=hi,start=start,end=end,length=length,time=seconds,
                speed=length/seconds,window=float(t[-1]),conveyor=cfg["conveyor_mm_s"],
                missing=sum(p["face"]<0 for p in rows))


class ATXPoseReport(QDialog):
    def __init__(self,vertices,faces,product,camera,result,parent=None,*,prepared=None,availability=None, optimize_side=True, selected_windows=None, excluded_groups=(), side_context=None):
        super().__init__(parent)
        self.result=result
        self.provisional=result.get("status")=="ATX_HOLE_IK_PROVISIONAL"
        self.pass_label="IK-provisional" if self.provisional else "passed"
        self.selected_routes=[]
        self.finish_requested=False
        self.routes=list((prepared or {}).get("groups",[]))
        self.failed_groups=list((prepared or {}).get("failed_groups",[]))
        from core.atx_side_surface import side_group_ids
        self._side_groups=side_group_ids(result)
        self._optimize_side=optimize_side
        self._side_context=side_context
        self._excluded_groups=set(excluded_groups)
        self._selected_windows=read_selected_windows(result,selected_windows)
        self.routes=[r for r in self.routes if r["group"] not in self._excluded_groups]
        self.failed_groups=[r for r in self.failed_groups if r["group"] not in self._excluded_groups]
        self._availability=availability
        self.d1=None
        self._window_dirty=False
        self.route_plot=None; self.plot=None
        self._station_drawn=None; self._route_drawn=None; self._closing=False
        self.vertices=vertices; self.faces=faces; self.product=product; self.camera=camera
        self.setWindowTitle(result.get("robot_name","robot1").upper()+" — Analyse Trajectory X ("+("Hole IK only — PROVISIONAL" if self.provisional else "independent poses")+")")
        self.resize(1100,780)
        layout=QVBoxLayout(self)
        details=QWidget()
        detail_layout=QVBoxLayout(details)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(details)
        grid=result["world_x_m"]
        best=result["best_x_m"]
        headline=QLabel(f"World X {grid[0]:.3f}–{grid[-1]:.3f} m · {len(result['poses'])} sparse controls · "
            + (f"Best tested X {best:.4f} m: {result['best_pass_count']} {self.pass_label}" if best is not None else f"No {self.pass_label} poses")
            + f" · {'Full sampled scan' if result['complete'] else 'PARTIAL scan'} · {result['elapsed_s']:.1f}s")
        headline.setWordWrap(True); layout.addWidget(headline)
        if result.get("interruption_reason"):
            warning=QLabel("Scan interrupted: "+str(result["interruption_reason"]))
            warning.setWordWrap(True);layout.addWidget(warning)
        zones=result.get("best_zone_sampled_m",[])
        zone=QLabel("High-count sampled X bands (at least 80% of best fully checked station): "
            + (", ".join(f"{a:.4f}–{b:.4f} m" for a,b in zones) if zones else "None fully checked"))
        zone.setWordWrap(True); detail_layout.addWidget(zone)
        note=QLabel("Green: pose + live collision check passed. Orange: attempted, unresolved. "
            "Grey: not checked or outside conservative reach bound. No connecting lines, motion, acceleration, "
            "painting speed or coating coverage certification. This report cannot be executed.")
        if result.get("side_conveyor"):
            note.setText(note.text()+" Side Surface X values are cycle START positions; each control is checked at its own conveyor arrival. Other methods retain stationary X.")
        if self.provisional:
            note.setText("PROVISIONAL HOLE MODE — Blue: IK/FK and joint bounds passed only. "
                "Robot collision checking was NOT performed. AT2 must validate the entire route. "
                "Orange: unresolved. Grey: not checked/outside bound. Not executable.")
        if result.get("loaded_from_file"):
            note.setText("LOADED HISTORICAL ATX RESULT — no IK or collision scan was rerun. "
                "Saved counts are historical planning hints; live validation is required for any motion. "
                +note.text())
        missing=surfaces_without_sparse_controls(result)
        if missing:
            note.setText(note.text()+"\nNo direct sparse controls on surfaces: "
                +", ".join(map(str,missing))+". Pose percentages exclude these surfaces; neighboring spray coverage is separate.")
        note.setWordWrap(True); detail_layout.addWidget(note)
        self.station=QComboBox()
        self.stations={s["index"]:s for s in result["stations"]}
        for i,x in enumerate(grid):
            s=self.stations.get(i)
            desc=f"{len(s['solutions'])}/{len(result['poses'])} {self.pass_label}" if s else "untested"
            self.station.addItem(f"X={x:.5f} m · {desc}",i)
        if self.provisional or result.get("loaded_from_file"):
            layout.addWidget(QLabel("Historical or provisional results — live validation required before motion."))
        layout.addWidget(QLabel("Independent poses only · See Timing & diagnostics for coating and motion limits."))
        timing_box=QGroupBox("Selected group — painting timing")
        timing_layout=QGridLayout(timing_box)
        self.timing_values={}
        for i,(key,title) in enumerate((
                ("length","Painting distance"),("window","Conveyor window"),
                ("time","Painting time"),("speed","Painting speed / velocity"),
                ("conveyor","Conveyor speed"))):
            timing_layout.addWidget(QLabel(title),0,i)
            value=QLabel("—"); value.setStyleSheet("font-weight: bold;")
            timing_layout.addWidget(value,1,i)
            self.timing_values[key]=value
        self.timing_status=QLabel();self.timing_status.setWordWrap(True)
        timing_layout.addWidget(self.timing_status,2,0,1,5)
        self.stroke_results=QPlainTextEdit()
        self.stroke_results.setReadOnly(True)
        self.stroke_results.setMaximumHeight(100)
        self.stroke_results.setVisible(False)
        timing_layout.addWidget(self.stroke_results,3,0,1,5)
        detail_layout.addWidget(timing_box)
        self.tabs=QTabWidget(self); layout.addWidget(self.tabs,1)
        self.graph=ATXGroupGraph(result,self,availability=availability)
        graph_scroll=QScrollArea()
        graph_scroll.setWidgetResizable(True)
        graph_scroll.setWidget(self.graph)
        self.tabs.addTab(graph_scroll,"Group availability vs X")
        detail_layout.addWidget(self.graph.overview)
        detail_layout.addWidget(self.graph.legend)
        # Range selectors operate on the exact sampled station indices,
        # rather than inferring feasibility between arbitrary coordinates.
        self.quick_metrics=QLabel()
        self.quick_metrics.setWordWrap(True)
        self.graph.layout().insertWidget(1,self.quick_metrics)
        self.d1_button=QPushButton()
        self.d1_button.clicked.connect(self.choose_d1)
        self.graph.layout().addWidget(self.d1_button)
        window_controls=QHBoxLayout()
        self.window_start=QComboBox();self.window_end=QComboBox()
        for i,x in enumerate(grid):
            self.window_start.addItem(f"{x:.6f} m",i)
            self.window_end.addItem(f"{x:.6f} m",i)
        window_controls.addWidget(QLabel("Start X"));window_controls.addWidget(self.window_start)
        window_controls.addWidget(QLabel("End X"));window_controls.addWidget(self.window_end)
        use=QPushButton("Use selected X area");use.clicked.connect(self.apply_window)
        window_controls.addWidget(use)
        reset=QPushButton("Use recommended area");reset.clicked.connect(self.reset_window)
        window_controls.addWidget(reset)
        self.graph.layout().addLayout(window_controls)
        self.window_info=QLabel();self.window_info.setWordWrap(True)
        self.graph.layout().addWidget(self.window_info)
        self.graph.groups.currentIndexChanged.connect(self.sync_window)
        self.window_start.currentIndexChanged.connect(self.window_edited)
        self.window_end.currentIndexChanged.connect(self.window_edited)
        view=QWidget(self); view_layout=QVBoxLayout(view)
        view_layout.addWidget(self.station)
        self.info=QLabel(); view_layout.addWidget(self.info)
        self.station_view=view; self.station_layout=view_layout
        self.tabs.addTab(view,"3D waypoints")
        self.graph.station_selected.connect(self.station.setCurrentIndex)
        self.graph.show_3d.connect(lambda:self.tabs.setCurrentIndex(1))
        self.tabs.currentChanged.connect(self._draw_visible_tab)
        if prepared is not None:
            summary=QLabel(f"{len(self.routes)} available group(s) · {len(self.failed_groups)} unavailable. "
                "Apply ATX groups to materialize and CAD-check their routes automatically. "
                "ATX uses the exact calculated length / assigned time. "
                "Speeds above the configured maximum are rejected; AT2 and AT4 must still pass the proposed speed.")
            if self._side_groups and not self._optimize_side:
                summary.setText(summary.text()+"\nSide surfaces: choose an X area, close this report, "
                    "then click OPTIMIZE SIDE SURFACE to build connected vertical strokes.")
            if self.failed_groups:
                summary.setText(summary.text()+"\n"+"\n".join(
                    f"Group {r['group']}: {r['reason']}" for r in self.failed_groups))
            summary.setWordWrap(True); detail_layout.addWidget(summary)
        if prepared is not None:
            route_view=QWidget(self); route_layout=QVBoxLayout(route_view)
            self.route_choice=QComboBox()
            for route in self._preview_routes():
                self.route_choice.addItem(f"Group {route['group']} — X={route['start_x_m']:.6f} m"+(" — unscheduled" if route.get("preview_only") else ""))
            route_layout.addWidget(self.route_choice)
            self.c_runs=QComboBox()
            self.c_runs.setToolTip("Select one independently checked partial spray run. Gaps are not connected.")
            self.c_runs.activated.connect(self._choose_c_run)
            route_layout.addWidget(self.c_runs)
            if self._side_groups and self._optimize_side:
                self.baseline_preview=QCheckBox("Show conveyor-compensated vertical baseline")
                self.baseline_preview.setChecked(True)
                self.baseline_preview.toggled.connect(self._baseline_preview_changed)
                route_layout.addWidget(self.baseline_preview)
                self.virtual_preview=QCheckBox("Virtual strip alignment (reference only)")
                self.virtual_preview.setChecked(True)
                self.virtual_preview.toggled.connect(self._baseline_preview_changed)
                route_layout.addWidget(self.virtual_preview)
            self.route_info=QLabel(); self.route_info.setWordWrap(True); route_layout.addWidget(self.route_info)
            self.side_motion_view=QCheckBox("Show conveyor-compensated TCP proposal")
            self.side_motion_view.setChecked(False)
            self.side_motion_view.setVisible(False)
            self.side_motion_view.toggled.connect(self._baseline_preview_changed)
            route_layout.addWidget(self.side_motion_view)
            self.side_waypoint_details=QPlainTextEdit()
            self.side_waypoint_details.setReadOnly(True)
            self.side_waypoint_details.setMaximumHeight(145)
            self.side_waypoint_details.setVisible(False)
            route_layout.addWidget(self.side_waypoint_details)
            self.route_view=route_view; self.route_layout=route_layout
            self.tabs.addTab(route_view,"Provisional sparse groups" if self.provisional else "Routes & runs")
            self.route_choice.currentIndexChanged.connect(self.draw_route)
            self.route_choice.currentIndexChanged.connect(self._route_group_changed)
        self.run_analysis=QPlainTextEdit()
        self.run_analysis.setReadOnly(True)
        self.run_analysis.setMinimumHeight(175)
        detail_layout.addWidget(self.run_analysis)
        detail_layout.addStretch()
        self.tabs.addTab(scroll,"Timing & diagnostics")
        controls=QHBoxLayout()
        if prepared is not None:
            self.save_button=QPushButton("Apply selected ATX group")
            self.save_button.clicked.connect(self.save_group); controls.addWidget(self.save_button)
            self.finish_button=QPushButton("Apply all ATX groups")
            self.finish_button.clicked.connect(self.finish_groups); controls.addWidget(self.finish_button)
        for label,handler in (("Export selected groups CSV",self.export_csv),("Export reusable ATX JSON",self.export_json),("Close",self.reject)):
            b=QPushButton(label); b.clicked.connect(handler); controls.addWidget(b)
        layout.addLayout(controls)
        self.station.currentIndexChanged.connect(self.draw)
        if best is not None: self.station.setCurrentIndex(grid.index(best))
        self.draw()
        # Open the report immediately on its availability graph. Create VTK
        # renderers only when a visible 3D preview is requested.
        self.tabs.setCurrentIndex(0)
        self.sync_window()

    def refresh_timing(self, *, edited=False):
        from core.atx_route_draft import report_metrics
        gid=self.graph.groups.currentData()
        route=next((r for r in self.routes if r["group"]==gid),None)
        if route is None:
            route=next((r["preview_route"] for r in self.failed_groups
                        if r["group"]==gid and r.get("preview_route")),None)
            if route is not None:route=dict(route,preview_only=True)
        grid=self.result["world_x_m"]
        lo,hi=self.window_start.currentData(),self.window_end.currentData()
        start,end=(grid[lo],grid[hi]) if lo is not None and hi is not None else (None,None)
        settings=getattr(self.parent(),"world_robot_settings",{})
        conveyor=settings.get("workspace_conveyor_speed_mm_s",0.)
        if route is None and gid in self._side_groups and gid not in self._excluded_groups:
            # Deferred side groups still have design controls. Display their
            # design length as an estimate, never as a scheduled stroke.
            poses=[p for p in self.result["poses"] if p["group_id"]==gid]
            geometry=self.result.get("_standard_geometry") or {}
            route=dict(poses=poses,source_poses=poses,preview_only=True,
                       _standard_strokes={i:s for i,s in enumerate(geometry.get("strokes",[]))
                                          if int(s["surface_group_id"])==gid})
        m=report_metrics(route,conveyor,start_x=start,end_x=end,edited=edited)
        if not edited and gid not in self._selected_windows and not any(r["group"]==gid for r in self.routes):
            m["status"]="Displayed X range is not confirmed. "+m["status"]
        for key,unit in (("length","mm"),("window","s"),("time","s"),
                         ("speed","mm/s"),("conveyor","mm/s")):
            value=m[key]
            label="—" if value is None else f"{value:.3f} {unit}"
            if key=="speed" and m["speed_range"]:
                a,b=m["speed_range"]
                if abs(a-b)>1e-9:label=f"{a:.3f}–{b:.3f} {unit}"
            self.timing_values[key].setText(label)
        if self.d1:
            for key in ("length","time","speed","window","conveyor"):
                m[key]=self.d1[key]
                unit=dict(length="mm",time="s",speed="mm/s",window="s",conveyor="mm/s")[key]
                self.timing_values[key].setText(f"{m[key]:.3f} {unit}")
            m["status"]=self.d1_button.text()+" · "+m["status"]
        prefix="D1 planned TCP" if self.d1 else "Selected group"
        self.quick_metrics.setText(prefix+"   ·   "+"   ·   ".join(
            title+" "+self.timing_values[key].text() for key,title in
            (("speed","Painting speed (avg)" if self.d1 else "Painting speed"),
             ("length","Trajectory distance"),("time","Painting duration"))))
        self.timing_status.setText(m["status"])
        report=(route or {}).get("conveyor_side_report")
        self.stroke_results.setVisible(bool(report) and not edited)
        if report:
            from core.visible_side_conveyor import stroke_details
            self.stroke_results.setPlainText(stroke_details(report))

    def choose_d1(self):
        if not self.d1:return
        self.window_start.setCurrentIndex(self.d1["lo"])
        self.window_end.setCurrentIndex(self.d1["hi"])
        self.apply_window()

    def window_edited(self,*_):
        if self.d1 and self.sender() is self.window_start:
            k=self.window_start.currentData()
            if k==self.d1["lo"] and self.d1["hi"]<self.window_end.count():
                self.window_end.setCurrentIndex(self.d1["hi"])
            self.station.setCurrentIndex(k)
            self.graph.set_station(k)
        self._window_dirty=True
        if hasattr(self,"c_runs"):self.c_runs.hide()
        self.refresh_timing(edited=True)
        self.window_info.setText("X area changed — click Use selected X area to check every sampled station.")
        for name in ("save_button","finish_button"):
            button=getattr(self,name,None)
            if button is not None:button.setEnabled(False)

    def sync_window(self,*_):
        gid=self.graph.groups.currentData()
        route=next((r for r in self.routes if r["group"]==gid),None)
        grid=self.result["world_x_m"]
        if hasattr(self,"c_runs"):
            self.c_runs.clear()
            options=(route or {}).get("c_options",[])
            for i,(key,label) in enumerate(options):
                self.c_runs.addItem(label)
                if key==route["c_choice"]:self.c_runs.setCurrentIndex(i)
            self.c_runs.setVisible(bool(options))
        if hasattr(self,"run_analysis"):
            reason=(route or {}).get("run_analysis","")
            self.run_analysis.setPlainText(reason)
            self.run_analysis.setVisible(bool(reason))
        deferred=gid in self._side_groups and not self._optimize_side
        excluded=gid in self._excluded_groups
        self.d1=d1_pass(self.result,gid)
        self.d1_button.setVisible(bool(self.d1))
        if self.d1:
            d=self.d1
            fits=d["hi"]<len(grid)
            action="Use D1 start" if fits else "D1 exceeds scan range"
            self.d1_button.setText(f"{action} {d['start']:.6f} m → {d['end']:.6f} m · "
                                   f"{d['missing']} rows without target faces · planning only")
            self.d1_button.setEnabled(fits and not excluded)
        chosen=self._selected_windows.get(gid,(0,len(grid)-1))
        self.window_start.setEnabled(not excluded);self.window_end.setEnabled(not excluded)
        self.window_start.blockSignals(True);self.window_end.blockSignals(True)
        try:
            self.window_start.setCurrentIndex(chosen[0] if gid in self._selected_windows or not route else (route["passage_index"] if route.get("c_partial") else grid.index(route["start_x_m"])))
            self.window_end.setCurrentIndex(chosen[1] if gid in self._selected_windows or not route else min(len(grid)-1,int(np.searchsorted(grid,route["end_x_m"]-1e-9))))
        finally:
            self.window_start.blockSignals(False);self.window_end.blockSignals(False)
        self._window_dirty=False
        if self.d1 and gid in self._selected_windows:
            self.station.setCurrentIndex(chosen[0])
            self.graph.set_station(chosen[0])
        if route:
            self.window_info.setText(
                f"{'Selected' if gid in self._selected_windows else 'Recommended'} area: "
                f"{route['start_x_m']:.6f}–{route['end_x_m']:.6f} m · "
                f"{len(route['covered_pose_ids'])}/{route['total']} available controls." +
                (" PARTIAL: only this verified spray-on segment will be applied." if route.get("c_partial") else "")+
                (f" · {len(route['side_partials'])} painting runs." if route.get("side_partials") else "")+
                (f" PARTIAL: {len(route['uncovered_pose_ids'])} original controls remain pending "
                 f"({len(route['uncovered_reachable_pose_ids'])} reachable); approval required."
                 if route.get("side_partials") and route.get("uncovered_pose_ids") else "")+
                (f" · Planned baseline envelope ±{route['side_baseline']['corridor_mm']:.1f} mm (coverage first)."
                 if route.get("side_baseline",{}).get("fixed_baseline") else ""))
            if route.get("c_partial"):
                origin=route["passage_index"]
                self.station.setCurrentIndex(origin)
                self.graph.set_station(origin)
                self.graph.plot.set_window(grid[origin],grid[origin])
                self.window_info.setText(
                    f"Passage start {grid[origin]:.4f} m · Draft {len(route['poses'])}/{route['total']} controls · "
                    f"arrival X {route['start_x_m']:.5f}–{route['end_x_m']:.5f} m. "
                    "Only this run applies. See Timing & diagnostics for breaks.")
            else:
                self.graph.plot.set_window(route["start_x_m"],route["end_x_m"])
            if hasattr(self,"route_choice"):
                index=next(i for i,r in enumerate(self.routes) if r["group"]==gid)
                self.route_choice.setCurrentIndex(index)
        elif deferred:
            self.window_info.setText("Side surface — X area retained for OPTIMIZE SIDE SURFACE. "
                                     "No connected route has been generated yet.")
            self.graph.plot.set_window(grid[chosen[0]],grid[chosen[1]])
        elif excluded:
            self.window_info.setText("This group is not part of side-surface optimization; its area is unchanged.")
            self.graph.plot.set_window(grid[chosen[0]],grid[chosen[1]])
        else:
            reason=next((r["reason"] for r in self.failed_groups if r["group"]==gid),"No available route for this group.")
            if gid in self._selected_windows:
                self.window_info.setText(f"Selected area: {grid[chosen[0]]:.6f}–{grid[chosen[1]]:.6f} m · NOT AVAILABLE: "+reason)
                self.graph.plot.set_window(grid[chosen[0]],grid[chosen[1]])
            else:
                self.window_info.setText(reason)
                self.graph.plot.set_window(None,None)
        if hasattr(self,"route_choice"):
            idx=next((i for i,r in enumerate(self._preview_routes()) if r["group"]==gid),-1)
            if idx>=0:self.route_choice.setCurrentIndex(idx)
        self.refresh_timing()
        if hasattr(self,"save_button"):self.save_button.setEnabled(bool(route))
        if hasattr(self,"finish_button"):self.finish_button.setEnabled(bool(self.routes))

    def _preview_routes(self):
        return self.routes+[r["preview_route"] for r in self.failed_groups if "preview_route" in r]

    def _choose_c_run(self,index):
        if self._window_dirty or index<0:return
        row=self.route_choice.currentIndex()
        if not 0<=row<len(self.routes):return
        old=self.routes[row]
        if not old.get("c_partial"):return
        from core.atx_cyclic_side import confirmed_run
        gid=old["group"]
        guide=next(g for g in self.result["_standard_geometry"]["special_guides"] if g["group_id"]==gid)
        route=confirmed_run(self.result,guide,self.result["poses"],self._selected_windows.get(gid),
                            choice=old["c_options"][index][0])
        if route is None:
            QMessageBox.warning(self,"ATX","Run no longer available. Regenerate ATX.")
            self.sync_window()
            return
        self.routes[row]=route
        self.route_choice.setItemText(row,f"Group {gid} — X={route['start_x_m']:.6f}–{route['end_x_m']:.6f} m")
        self._route_drawn=None
        self.sync_window()
        self.draw_route()

    def _route_group_changed(self,index):
        previews=self._preview_routes()
        if not 0<=index<len(previews) or self._window_dirty:return
        gid=previews[index]["group"]
        graph_index=self.graph.groups.findData(gid)
        if graph_index>=0 and graph_index!=self.graph.groups.currentIndex():
            self.graph.groups.setCurrentIndex(graph_index)

    def _refresh_route_choices(self):
        if hasattr(self,"route_choice"):
            self.route_choice.blockSignals(True)
            try:
                self.route_choice.clear()
                for route in self._preview_routes():
                    self.route_choice.addItem(f"Group {route['group']} — X={route['start_x_m']:.6f}–{route['end_x_m']:.6f} m"+(" — unscheduled" if route.get("preview_only") else ""))
            finally:
                self.route_choice.blockSignals(False)
        self._route_drawn=None
        self.sync_window()
        self.draw_route()

    def apply_window(self):
        gid=self.graph.groups.currentData()
        if gid is None or gid in self._excluded_groups:return
        windows=dict(self._selected_windows)
        windows[gid]=(self.window_start.currentData(),self.window_end.currentData())
        if gid in self._side_groups and not self._optimize_side:
            lo,hi=windows[gid]
            if lo>=hi:
                QMessageBox.warning(self,"ATX X area","Select two increasing sampled X stations.")
                return
            self._selected_windows=windows
            self.sync_window()
            return
        lo,hi=windows[gid]
        if lo>=hi:
            QMessageBox.warning(self,"ATX X area","Select two increasing sampled X stations.")
            return
        selection=self._select_windows(windows)
        lost={r["group"] for r in self.routes}-{r["group"] for r in selection["groups"]}
        # Keep even an unavailable confirmed interval for catalogue export;
        # do not silently return to the recommended route. Unavailable groups
        # are removed from the applicable routes and explicitly reported.
        self._selected_windows=windows
        self.routes=selection["groups"];self.failed_groups=selection["failed_groups"]
        self._refresh_route_choices()
        if not any(r["group"]==gid for r in self.routes):
            reason=next((r["reason"] for r in self.failed_groups if r["group"]==gid),
                        "Selected X area unavailable.")
            QMessageBox.warning(self,"ATX X area",reason+" The selected area is retained for catalogue export, not motion.")
        elif lost:
            QMessageBox.warning(self,"ATX X area","Selected area retained; unavailable group(s): "+", ".join(map(str,sorted(lost))))

    def reset_window(self):
        gid=self.graph.groups.currentData()
        if gid in self._excluded_groups:return
        windows=dict(self._selected_windows);windows.pop(gid,None)
        if gid in self._side_groups and not self._optimize_side:
            self._selected_windows=windows
            self.sync_window()
            return
        selection=self._select_windows(windows)
        lost={r["group"] for r in self.routes if r["group"]!=gid}-{r["group"] for r in selection["groups"]}
        if lost:
            QMessageBox.warning(self,"ATX X area","Recommended area conflicts with group(s) "+", ".join(map(str,sorted(lost))))
            return
        self._selected_windows=windows
        self.routes=selection["groups"];self.failed_groups=selection["failed_groups"]
        self._refresh_route_choices()

    def _select_windows(self,windows):
        from core.atx_route_draft import select_sampled_groups
        selection=select_sampled_groups(self.result,availability=self._availability,
            selected_windows=windows,optimize_side=self._optimize_side,side_context=self._side_context)
        return {key:[r for r in rows if r["group"] not in self._excluded_groups]
                for key,rows in selection.items()}

    def _draw_visible_tab(self,index):
        if index==1:
            QTimer.singleShot(0,self.draw)
        elif index==2 and hasattr(self,"route_choice"):
            QTimer.singleShot(0,self.draw_route)

    def confirm_partial(self,routes):
        partial=[r["group"] for r in routes if r.get("uncovered_pose_ids") or r.get("uncovered_surface_ids") or r.get("uncovered_guide_edges")]
        if not partial and not self.failed_groups:return True
        detail=("Partial groups: "+", ".join(map(str,partial))+". " if partial else "")
        detail+=("Unavailable groups: "+", ".join(str(r["group"]) for r in self.failed_groups)+". "
                 if self.failed_groups else "")
        return QMessageBox.question(self,"Approve provisional ATX route",detail+
            "Only scheduled controls become motion rows; all omitted side anchors (including unresolved poses) "
            "remain as recovery references. This is not complete painting coverage. Continue?",
            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)==QMessageBox.Yes

    def save_group(self):
        if self._window_dirty:return
        gid=(self._preview_routes()[self.route_choice.currentIndex()]["group"] if hasattr(self,"route_choice") and self.tabs.currentIndex()==2 and self.route_choice.currentIndex()>=0
             else self.graph.groups.currentData())
        routes=[r for r in self.routes if r["group"]==gid]
        if routes and self.confirm_partial(routes):
            self.selected_routes=routes
            self.finish_requested=True
            self.accept()

    def finish_groups(self):
        if not self._window_dirty and self.routes and self.confirm_partial(self.routes):
            self.selected_routes=list(self.routes)
            self.finish_requested=True
            self.accept()

    def _baseline_preview_changed(self,*_):
        self._route_drawn=None
        self.draw_route()

    def draw_route(self,*_):
        previews=self._preview_routes()
        if self._closing or self.tabs.currentIndex()!=2 or not previews:
            return
        index=self.route_choice.currentIndex()
        if index==self._route_drawn or not 0<=index<len(previews):
            return
        route=previews[index]
        cyclic=bool(route.get("_special_guide",{}).get("cyclic_preview"))
        self.side_motion_view.setVisible(cyclic)
        self.side_waypoint_details.setVisible(cyclic)
        baseline=route.get("side_baseline")
        compensated=bool(baseline and hasattr(self,"baseline_preview") and self.baseline_preview.isChecked())
        fixed=bool(baseline and baseline.get("fixed_baseline"))
        virtual=bool(compensated and not fixed and hasattr(self,"virtual_preview") and self.virtual_preview.isChecked())
        if hasattr(self,"baseline_preview"):self.baseline_preview.setVisible(bool(baseline))
        if hasattr(self,"virtual_preview"):self.virtual_preview.setVisible(bool(baseline) and not fixed)
        if self.route_plot is None:
            self.route_plot=QtInteractor(self.route_view,auto_update=False)
            self.route_layout.addWidget(self.route_plot.interactor,1)
        self.route_info.setText(f"{len(route['covered_pose_ids'])}/{route['total']} sparse poses · "
            f"X {route['start_x_m']:.6f}–{route['end_x_m']:.6f} m · "+
            ("Cyclic proposal; not available for Apply.\n" if cyclic else "Painting timing shown above; exact CAD route calculated on Apply.\n")+
            "; ".join(f"Surface {r['surface_id']}: {r['retained']}/{r['total']} poses"
                      for r in route.get("surface_pose_coverage",[])))
        if route.get("side_partials"):
            status=route.get("baseline_first_status")
            single=status in ("FULL_WINDOW_SINGLE_RUN","PARTIAL_WINDOW_SINGLE_RUN")
            strategy=("Fixed vertical baseline: one full-window spray-on run. " if status=="FULL_WINDOW_SINGLE_RUN"
                      else "PARTIAL COVERAGE: one checked full-window spray-on run; remaining targets retained for reanalysis. "
                      if status=="PARTIAL_WINDOW_SINGLE_RUN" else "Not schedulable as one checked spray-on run. Separate trial strokes are preview-only, not exportable. "
                      if status=="CONTINUOUS_ROUTE_UNRESOLVED" else "")
            if route.get("coverage_status")=="PARTIAL_TARGETS_PENDING":
                strategy+=f"{len(route.get('uncovered_pose_ids',[]))} original anchors pending recovery, not paint-complete. "
            if route.get("coverage_recovery"):
                strategy+="Dynamically certified subset selected after full-route numerical failure. "
            if route.get("side_dynamics"):
                from core.atx_side_dynamics import describe
                strategy+=describe(route["side_dynamics"],baseline["conveyor_mm_s"]/1000.)+" "
            if baseline and baseline.get("adaptive_baseline"):
                strategy+=f"Coverage-first baseline: actual planned envelope ±{baseline['corridor_mm']:.1f} mm; no preset width limit. "
            if single and not route["side_partials"][0].get("stationary_start_checked",True):
                strategy+="Some nozzle poses are changed or reachable only later; fresh stationary AT2 and moving AT4 are required. "
            if baseline and baseline.get("fixed_baseline"):
                strategy+=f"Actual max baseline deviation {baseline['max_deviation_mm']:.2f} mm; target-preserving nozzle shift ≤ {baseline['max_tcp_shift_mm']:.2f} mm. "
            self.route_info.setText(self.route_info.text()+"\n"+strategy+f"{len(route['side_partials'])} continuous painting run(s), {route.get('continuous_connection_count',0)} spray-on turn(s) (provisional; AT2/AT4 required). "+
                f"{route.get('dense_waypoint_count',0)} dense guide waypoints; "
                f"{len(route['covered_pose_ids'])}/{route.get('reachable_in_window_count',route['total'])} reachable anchors retained in selected area. "
                f"Available conveyor time {route.get('available_time_s',0):.2f} s. "+
                f"Scheduled paint length {sum(p['length_mm'] for p in route['side_partials']):.1f} mm; "+
                f"paint time {sum(p['painting_time_s'] for p in route['side_partials']):.2f} s; "+
                f"remaining spray-off/idle time {route.get('spray_off_time_s',0.):.3f} s. "+
                f"Area-average required speed {sum(p['length_mm'] for p in route['side_partials'])/route['available_time_s']:.3f} mm/s (before gaps); "+
                (f"One conveyor clock; {route['side_partials'][0].get('deferred_arrival_count',0)} shifted anchor arrivals require fresh IK. " if single
                 else "Each stroke has an independent X slot within checked brackets; spray-off transfers remain unplanned. ")+
                f"Unscheduled guide segments: {route.get('uncovered_guide_edges',0)}.\n"+
                "\n".join(f"Stroke {i+1}: X {p['start_x_m']:.4f}–{p['end_x_m']:.4f} m · "
                    f"{p['length_mm']:.1f} mm · {p['speed_mm_s']:.1f} mm/s · t={p.get('start_time_s',0.):.3f}–{p.get('end_time_s',0.):.3f}s"
                    for i,p in enumerate(route["side_partials"][:12]))+
                ("\nAdditional strokes are shown in the color preview." if len(route["side_partials"])>12 else ""))
        if route.get("cross_face_search") is not None:
            stats=route["cross_face_search"]
            self.route_info.setText(self.route_info.text()+f"\nCross-guide search: {stats['checked_connections']} valid CAD links; {stats['candidate_chains']} candidate vertical chains. "
                "Remaining anchors lack a selected compatible connection/slot in this bounded search.")
        if baseline:
            original_span=baseline.get("original_span_mm")
            comparison=(f"(previous schedule {original_span:.1f} mm). "
                        if original_span is not None else "(new feasible schedule). ")
            self.route_info.setText(self.route_info.text()+"\n"+
                f"{'Fixed' if fixed else 'Virtual'} World X baseline: {baseline['world_x_m']:.6f} m · "
                f"actual compensated X span {baseline['span_mm']:.1f} mm · planned envelope ±{baseline['corridor_mm']:.1f} mm. "
                +comparison+
                ("Virtual strip alignment only — not actual robot motion. " if virtual else
                 "Moving TCP preview; CAD is shown at the selected start X for reference. "
                 if compensated else "Product-local guide preview. ")+
                "Coverage is prioritized; AT2/AT4 still validate motion."+
                (" Search budget reached; best available schedule retained." if baseline.get("search_limited") else ""))
        if self.provisional:
            self.route_info.setText(self.route_info.text()+"\nPROVISIONAL: full robot collision checks required at AT2.")
        if route.get("single_station"):
            self.route_info.setText(self.route_info.text()+
                "\nTerminal single X: configured minimum speed on Finish. "
                "Any forward timing is provisional until AT4 passes; if it does not fit, stationary AT2 only.")
        if route.get("uncovered_surface_ids"):
            self.route_info.setText(self.route_info.text()+ "\nNo retained direct controls on surfaces: "+
                ", ".join(map(str,route["uncovered_surface_ids"])))
        coverage=route.get("standard_geometry_coverage",{})
        if coverage:
            self.route_info.setText(self.route_info.text()+"\nStandard geometry sampled coverage (before IK filtering): "+
                "; ".join(f"Surface {p}: {v:.1f}%" for p,v in sorted(coverage.items(),key=lambda x:int(x[0]))))
        matrix=self.product.copy();matrix[0,3]=route["start_x_m"]
        self.route_plot.clear()
        xyz=preview_world_points(self.vertices,matrix)
        self.route_plot.add_mesh(pv.PolyData(xyz,np.c_[np.full(len(self.faces),3),self.faces].ravel()),
                                 color="#8796a5",opacity=.65,render=False)
        from core.atx_side_surface import unscheduled_anchors
        missed=unscheduled_anchors(route)
        if missed and not cyclic:
            self.route_plot.add_points(preview_world_points([p["nozzle_mm"] for p in missed],matrix),
                color="#ff8c42",point_size=10,render_points_as_spheres=True,render=False)
            self.route_info.setText(self.route_info.text()+f"\n{len(missed)} reachable unscheduled original anchors retained in orange (not motion).")
        pts=preview_world_points([p["nozzle_mm"] for p in route["poses"]],matrix) if route["poses"] else np.empty((0,3))
        if route.get("side_partials"):
            colors=["#39b981","#ffca58","#63a9ff","#e994dc","#ff896b","#7dd3fc"]
            from core.atx_side_surface import compensated_guide_points,virtual_aligned_points,side_part_points
            by_id={p["pose_id"]:p for p in route["poses"]}
            lines=[]
            for i,part in enumerate(route["side_partials"]):
                color=colors[i%len(colors)]
                local,anchor_indices=side_part_points(part,route["_standard_strokes"],by_id)
                line=(compensated_guide_points(local,self.product,part["start_x_m"],
                       baseline["conveyor_mm_s"]/1000.,part["speed_mm_s"],clock=part.get("robot_first_clock_s")) if compensated
                      else preview_world_points(local,matrix))
                if virtual:
                    line=virtual_aligned_points(preview_world_points(local,matrix),baseline["world_x_m"])
                self.route_plot.add_points(line[anchor_indices],color=color,point_size=8,render_points_as_spheres=True,render=False)
                # Draw the actual dense guide in the chosen frame. No fake
                # spray-on links or unvalidated transfers between strokes.
                if len(line)>1:
                    self.route_plot.add_points(line,color=color,point_size=4,render_points_as_spheres=True,render=False)
                    self.route_plot.add_mesh(pv.lines_from_points(line),color=color,line_width=3,render=False)
                    lines.append(line)
            if compensated and lines:
                cloud=np.vstack(lines)
                x=baseline["world_x_m"]*1000.
                y=float(np.median(cloud[:,1]))
                z0,z1=float(cloud[:,2].min()),float(cloud[:,2].max())
                self.route_plot.add_mesh(pv.lines_from_points(np.array([[x,y,z0],[x,y,z1]])),
                    color="#e5e7eb",line_width=2,render=False)
        elif route.get("_special_guide") is not None:
            guide=route["_special_guide"]
            xyz=preview_world_points(guide["nozzle_mm"],matrix)
            if guide.get("cyclic_preview"):
                from core.atx_preview_geometry import side_preview
                display=side_preview(guide,matrix,compensated=self.side_motion_view.isChecked())
                line=display["world_xyz_mm"]
                valid=np.asarray(guide["cad_segment_valid"],bool)
                active=np.asarray(guide["spray_on"],bool)
                cycles=np.asarray(guide["pattern"].get("pass_cycle_index",np.zeros(len(line),int)))
                colors=["#32dce2","#5eaaff","#65d99b","#b28bff","#f0cf72"]
                # Product-relative passes are colored by repeat number; the
                # compensated view shows the identical station cycle.
                for mask,color in [(~valid,"#ff766e"),(valid&~active[1:],"#758596")]+[
                        (valid&active[1:]&(cycles[1:]%len(colors)==j),c) for j,c in enumerate(colors)]:
                    edges=np.flatnonzero(mask)
                    if len(edges):
                        mesh=pv.PolyData(line)
                        mesh.lines=np.c_[np.full(len(edges),2),edges,edges+1].ravel()
                        self.route_plot.add_mesh(mesh,color=color,line_width=2,render=False)
                idx=np.asarray(guide["control_indices"])
                # Keep every scanned pose in the detail table and pass/fail
                # dots; decimate only the arrow glyphs to avoid visual clutter.
                arrow_idx=idx[::max(1,int(np.ceil(len(idx)/160)))]
                if len(arrow_idx):
                    cloud=pv.PolyData(line[arrow_idx])
                    cloud["aim"]=display["nozzle_direction"][arrow_idx]
                    cloud["motion"]=display["motion_direction"][arrow_idx]
                    self.route_plot.add_mesh(cloud.glyph(orient="aim",scale=False,factor=9.,geom=pv.Arrow()),color="#29dbea",render=False)
                    self.route_plot.add_mesh(cloud.glyph(orient="motion",scale=False,factor=5.,geom=pv.Arrow()),color="#ffd05a",render=False)
                by_id={p["pose_id"]:p["special_point_index"] for p in route["source_poses"]}
                unresolved=route.get("unresolved_pose_ids",[])
                unknown=route.get("untested_pose_ids",route["uncovered_pose_ids"])
                for ids,color in ((route["covered_pose_ids"],"#38d87a"),(unresolved,"#efad45"),(unknown,"#9ca3af")):
                    rows=[by_id[i] for i in ids if i in by_id]
                    if rows:self.route_plot.add_points(line[rows],color=color,point_size=5,render_points_as_spheres=True,render=False)
                self.side_waypoint_details.setPlainText(display["details"])
                from core.atx_cyclic_side import metrics
                self.route_info.setText(self.route_info.text()+"\n"+metrics(guide)["status"]+
                    "\nColored lines = sampled spray-on path; grey lines = spray off; red lines = CAD-invalid. Green dots = passed, amber = unresolved, grey = unchecked. Cyan arrows = nozzle aim; amber arrows = motion. "+
                    ("Fixed station; CAD at passage start." if self.side_motion_view.isChecked() else "Product-relative repeated passes."))
            else:
                active=np.asarray(guide["spray_on"],bool)
                for on,color in ((True,"#32dce2"),(False,"#ffbf55")):
                    edges=np.flatnonzero((active[:-1]&active[1:])==on)
                    edges=edges[~np.isin(edges+1,guide.get("break_before",[]))]
                    if len(edges):
                        segments=pv.PolyData(xyz)
                        segments.lines=np.c_[np.full(len(edges),2),edges,edges+1].ravel()
                        self.route_plot.add_mesh(segments,color=color,line_width=2,render=False)
                    idx=np.asarray(guide["control_indices"])[active[guide["control_indices"]]==on]
                    if len(idx):
                        cloud=pv.PolyData(xyz[idx])
                        cloud["direction"]=guide["direction"][idx]@matrix[:3,:3].T
                        self.route_plot.add_mesh(cloud.glyph(orient="direction",scale=False,
                            factor=20.,geom=pv.Arrow()),color=color,render=False)
                if "conveyor_clock_s" in guide:
                    moving=xyz.copy()
                    moving[:,0]+=guide["conveyor_clock_s"]*guide["conveyor_config"]["conveyor_mm_s"]
                    edges=np.arange(len(moving)-1)
                    edges=edges[~np.isin(edges+1,guide.get("break_before",[]))]
                    if len(edges):
                        line=pv.PolyData(moving);line.lines=np.c_[np.full(len(edges),2),edges,edges+1].ravel()
                        self.route_plot.add_mesh(line,color="#e5e7eb",line_width=2,render=False)
                    self.route_info.setText(self.route_info.text()+"\nWhite = conveyor-compensated TCP at its own arrival; CAD is shown at cycle start. No missing transfers are drawn.")
                name={"flange":"Circular Flange","flange_side":"Flange Side Surface","hole":"Hole","visible_side":"Visible Side Surface"}[guide["kind"]]
                if guide["kind"]=="hole":name+=f" · Ø{guide['diameter_mm']:.2f} mm"
                self.route_info.setText(self.route_info.text()+"\nExact "+name+
                    " guide · cyan spray-on / amber spray-off · unchanged nozzle orientations. Independent ATX poses only.")
        elif len(pts):
            self.route_plot.add_points(pts,color="#ffdf65",point_size=10,render_points_as_spheres=True,render=False)
        camera=dict(self.camera)
        delta=np.array([1000*(matrix[0,3]-self.product[0,3]),0,0])
        for k in ("position","focal"):camera[k]=(np.asarray(camera[k])+delta).tolist()
        _apply_camera(self.route_plot,camera)
        self._route_drawn=index

    def done(self,result):
        self._closing=True
        if self.plot is not None:self.plot.close()
        if self.route_plot is not None:self.route_plot.close()
        super().done(result)

    def draw(self,*_):
        if self._closing: return
        i=self.station.currentData()
        if i is None: return
        self.graph.set_station(i)
        if self.tabs.currentIndex()!=1 or i==self._station_drawn: return
        if self.plot is None:
            self.plot=QtInteractor(self.station_view,auto_update=False)
            self.station_layout.addWidget(self.plot.interactor,1)
        x=self.result["world_x_m"][i]
        s=self.stations.get(i,{})
        passed={r["pose_index"] for r in s.get("solutions",[])}
        attempted=set(s.get("checked_ids",[]))
        self.info.setText(f"{len(passed)} {self.pass_label} · {len(attempted-passed)} unresolved · "
            f"{len(self.result['poses'])-len(attempted)} not IK-checked · "
            f"reach upper bound {self.result['reach_bound_counts'][i]}")
        matrix=self.product.copy(); matrix[0,3]=x
        self.plot.clear()
        points=preview_world_points(self.vertices,matrix)
        mesh=pv.PolyData(points,np.c_[np.full(len(self.faces),3),self.faces].ravel())
        self.plot.add_mesh(mesh,color="#8796a5",opacity=.65,render=False)
        nozzle=preview_world_points([p["nozzle_mm"] for p in self.result["poses"]],matrix)
        if any("conveyor_offset_m" in p for p in self.result["poses"]):
            self.info.setText(self.info.text()+" · Product-relative view (each pose aligned with its own CAD arrival). Actual station motion: route preview.")
        for ids,color in ((passed,"#70a5ff" if self.provisional else "#26d97b"),(attempted-passed,"#efad45"),
                          (set(range(len(nozzle)))-attempted,"#9ca3af")):
            if ids:
                self.plot.add_points(nozzle[sorted(ids)],color=color,point_size=10,render_points_as_spheres=True,render=False)
        camera=dict(self.camera)
        delta=np.array([1000*(x-self.product[0,3]),0,0])
        for k in ("position","focal"): camera[k]=(np.asarray(camera[k])+delta).tolist()
        _apply_camera(self.plot,camera)
        self._station_drawn=i

    def export_json(self):
        if self._window_dirty:
            QMessageBox.warning(self,"ATX export","Confirm the edited X area before exporting.")
            return
        path,_=QFileDialog.getSaveFileName(self,"Export independent pose catalogue (full scan + selected X areas)",catalogue_filename(self.result,self._selected_windows),"JSON (*.json)")
        if not path: return
        try:
            if not path.lower().endswith(".json"):path+=".json"
            # The opt-in manual side guides are transient, not a new ATX
            # scan. Export the original manual catalogue for reliable reload.
            source=self.result.get("_manual_side_source",self.result)
            payload={k:v for k,v in source.items() if k not in ("_standard_geometry","_side_schedule")}
            payload["selected_x_windows"]={str(g):list(band) for g,band in self._selected_windows.items()}
            with open(path,"w",encoding="utf-8") as f: json.dump(payload,f,allow_nan=False,indent=2)
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))

    def export_csv(self):
        if self._window_dirty:
            QMessageBox.warning(self,"ATX export","Confirm the edited X area before exporting.")
            return
        # Only checked groups are exported; the highlighted group is checked
        # by default. Historical full catalogues remain available as JSON.
        picker=QDialog(self);picker.setWindowTitle("Export ATX groups")
        layout=QVBoxLayout(picker)
        picker.resize(460,350)
        note=QLabel("Only checked groups are exported. Rows include independently passed poses within the listed X area, or the full scan if no area was selected.")
        note.setWordWrap(True);layout.addWidget(note)
        current=self.graph.groups.currentData()
        groups=sorted({int(p["group_id"]) for p in self.result["poses"]}-self._excluded_groups)
        boxes={}
        windows=export_windows(self.result,self._selected_windows,set(groups),self.routes)
        grid=self.result["world_x_m"]
        scroll=QScrollArea();scroll.setWidgetResizable(True)
        content=QWidget();choices=QVBoxLayout(content)
        for gid in groups:
            band=windows.get(gid)
            scope=f"X {grid[band[0]]:.6f}–{grid[band[1]]:.6f} m" if band else "full sampled scan"
            box=QCheckBox(f"Group {gid} · {scope}");box.setChecked(gid==current)
            boxes[gid]=box;choices.addWidget(box)
        scroll.setWidget(content);layout.addWidget(scroll)
        buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
        buttons.accepted.connect(picker.accept);buttons.rejected.connect(picker.reject)
        layout.addWidget(buttons)
        if picker.exec()!=QDialog.Accepted:return
        chosen={gid for gid,box in boxes.items() if box.isChecked()}
        if not chosen:
            QMessageBox.warning(self,"ATX export","Select at least one group.")
            return
        from itertools import chain
        rows=selected_pose_rows(self.result,self._selected_windows,groups=chosen,routes=self.routes)
        first=next(rows,None)
        if first is None:
            QMessageBox.warning(self,"ATX export","No independently passed poses in the selected groups/X areas.")
            return
        path,_=QFileDialog.getSaveFileName(self,"Export selected groups — independently passed poses",
            catalogue_filename(self.result,self._selected_windows,csv=True,selected_groups=chosen,routes=self.routes),"CSV (*.csv)")
        if not path: return
        try:
            if not path.lower().endswith(".csv"):path+=".csv"
            from core.trajectory_export_naming import unique_export_path
            base_path = path
            while True:
                candidate = unique_export_path(base_path)
                try:
                    with open(candidate,"x",encoding="utf-8",newline="") as f:
                        writer=csv.writer(f)
                        writer.writerow(["catalogue_kind","pose_id","surface_id","group_id","world_x_m",
                            "tcp_product_x_mm","tcp_product_y_mm","tcp_product_z_mm",
                            "tcp_robot_x_m","tcp_robot_y_m","tcp_robot_z_m","qx","qy","qz","qw",
                            *self.result["joint_names"],"special_kind","special_phase","special_point_index","spray_on"])
                        for station,p,row in chain((first,),rows):
                            writer.writerow(["ATX_HOLE_IK_PROVISIONAL_NOT_EXECUTABLE" if self.provisional else "ATX_INDEPENDENT_POSE_NOT_EXECUTABLE",p["pose_id"],p["surface_id"],p["group_id"],
                                    row.get("actual_world_x_m",station["x_m"]),*p["nozzle_mm"],*row["tcp_robot_m"],*row["quaternion_robot_xyzw"],*row["joints_rad"],p.get("special_kind",""),p.get("special_phase",""),p.get("special_point_index",""),p.get("spray_on","")])
                    break
                except FileExistsError:
                    base_path = candidate
            QMessageBox.information(self,"ATX export",f"CSV saved to:\\n{candidate}")
        except Exception as exc: QMessageBox.warning(self,"ATX export",str(exc))

