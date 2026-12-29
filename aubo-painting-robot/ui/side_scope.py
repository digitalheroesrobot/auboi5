"""Read-only automatic side inspection in World millimetres."""
import json
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QLabel,QPushButton,QFileDialog,
                               QMessageBox,QTabWidget,QPlainTextEdit)
from core.standard_waypoints import preview_world_points


def show_regions(parent,ctx,data):
    from core.f6_regions import metrics
    dlg=QDialog(parent)
    dlg.setWindowTitle("F6 · Robot regions")
    dlg.resize(1280,840)
    layout=review_layout(dlg,ctx,data)
    text=QPlainTextEdit(metrics(data))
    text.setReadOnly(True)
    layout.addWidget(text)
    try:
        dlg.exec()
    finally:
        dlg.deleteLater()


def review_layout(dialog,ctx,data):
    from PySide6.QtWidgets import QWidget
    from ui.flange_result_dashboard import FlangeResultDashboard
    root=QVBoxLayout(dialog)
    if "phase2" not in data:
        return root
    tabs=QTabWidget()
    root.addWidget(tabs)
    dashboard=FlangeResultDashboard(ctx,data,tabs)
    tabs.addTab(dashboard,"F6 · Surface progression")
    details=QWidget()
    tabs.addTab(details,"Method details and actions")
    dialog.finished.connect(lambda *_:dashboard.plot.close())
    dialog.resize(1440,940)
    return QVBoxLayout(details)


def region_summary(parent,layout,ctx,data):
    if "phase2" not in data:return
    a=data["phase2"]
    pct=a["coverage_percent"]
    coverage="unchecked" if pct is None else f"{pct:.2f}%"
    button=QPushButton(f"Robot regions · {a['paintability_percent']:.2f}% paintable · AT4 coverage {coverage} · View areas, TCP speeds and failures")
    from core.f6_regions import metrics
    def inspect():
        dlg=QDialog(parent)
        dlg.setWindowTitle("F6 · Coverage and diagnostics")
        dlg.resize(960,600)
        text=QPlainTextEdit(metrics(data))
        text.setReadOnly(True)
        QVBoxLayout(dlg).addWidget(text)
        dlg.exec()
        dlg.deleteLater()
    button.clicked.connect(inspect)
    layout.addWidget(button)


class SideScope(QDialog):
    def __init__(self,ctx,data,parent):
        super().__init__(parent)
        self.setWindowTitle("F6 · Curved Surface · Automatic inspection · Through 6-9")
        self.resize(1120,780)
        layout=review_layout(self,ctx,data)
        self.ctx=ctx
        self.data=data
        region_summary(self,layout,ctx,data)
        self.xyz=preview_world_points(data["points_mm"],ctx["product"])
        auto=data["auto"]
        selected=float(data["weights_mm2"].sum())
        reached=auto["reached"]
        area=auto["area"]
        status="90% met" if auto["passed"] else "Below 90%"
        title=(f"{auto['percent']:.3f}% of target · {status}" if area else "No applicable side area")
        headline=QLabel("Stage 2 · "+title+f"    |    {100*reached/selected:.3f}% of original selection")
        headline.setStyleSheet("font-size: 19px; font-weight: bold")
        layout.addWidget(headline)
        layout.addWidget(QLabel(f"Selected {selected:,.1f} mm²    −    Rear excluded {selected-area:,.1f} mm²"
                                f"    =    Target {area:,.1f} mm²    ·    In range {reached:,.1f} mm²"
                                f"    ·    Unresolved {area-reached:,.1f} mm²"))
        primary=auto["primary"]
        if primary:
            dx,dy,dz=primary["spray"]
            layout.addWidget(QLabel(f"Primary nozzle Y {primary['y_mm']:.3f} mm · World spray ({dx:.3f}, {dy:.3f}, {dz:.3f})"
                                    f" · Primary area {primary['area_mm2']:,.1f} mm² · {len(auto['settings'])} combined settings"))
        vertical=data.get("vertical")
        green=auto["covered"]
        if vertical:
            green=vertical["mask"]
            where=f"TCP World X {vertical['x']:.1f} mm" if vertical["rows"] else "No passing station"
            label=QLabel(f"Stage 3 · {vertical['percent']:.3f}% of target · {where} · "
                         f"{len(vertical['rows'])}/{vertical['total']} independent settings · "
                         f"{vertical['scanned']} X positions screened")
            label.setStyleSheet("font-size: 17px; font-weight: bold")
            layout.addWidget(label)
        elif data.get("vertical_error"):
            message=QLabel("Stage 3 · "+data["vertical_error"])
            message.setWordWrap(True)
            layout.addWidget(message)
        passage=data.get("passage")
        if passage:
            over=passage["status"]=="OVER_BUDGET"
            status="Time deficit" if over else "Schedule still required"
            text=(f"Stage 4 full strokes · {status} · {len(passage['settings'])} settings · {passage['percent']:.3f}% geometric union"
                  f" · {passage['seconds']:.2f} s strokes vs {passage['span_s']:.2f} s axial span")
            msg=QLabel(text)
            msg.setStyleSheet("font-size: 16px; font-weight: bold;"+("color:#ed9447" if over else ""))
            layout.addWidget(msg)
        elif data.get("passage_error"):
            layout.addWidget(QLabel("Stage 4 · "+data["passage_error"]))
        cycle=data.get("cycle")
        timed=bool(cycle and "mask" in cycle)
        path=data.get("trajectory")
        six=data.get("six")
        if path:
            verdict="90% sampled target met" if path["met"] else "Below 90% · partial candidate"
            if path.get("partial_region"):verdict="Partial robot region · remaining area unresolved"
            if path["bad_spray"].any():verdict="REJECTED · missing spray hit or outside 80–150 mm"
            if path["too_far"].any():verdict="REJECTED · CAD beyond 150 mm"
            if path["too_close"].any():
                verdict=f"REJECTED · nearest CAD surface {path['nearest_cad_mm'].min():.2f} mm · magenta <20 mm"
                headline.setStyleSheet("font-size: 17px; font-weight: bold; color:#ff8585")
            headline.setText(f"Stage 5 · {cycle['percent']:.2f}% · {verdict} · {cycle['seconds']:.2f} s · Preview only")
            if "baseline_seconds" in cycle:
                layout.addWidget(QLabel(f"Validated time {cycle['baseline_seconds']:.2f} → {cycle['seconds']:.2f} s"
                    f" · J4–J6 travel {cycle['baseline_wrist_deg']:.1f}° → {cycle['wrist_travel_deg']:.1f}°"))
            if six:
                history=six.get("schedule_history",[])
                if history:
                    from collections import Counter
                    causes=Counter(b["cause"] for h in history for b in h["branches"] if b.get("cause"))
                    at2_count=sum(any(b.get("at2") for b in h["branches"]) for h in history)
                    summary=QLabel(f"Showing schedule {data.get('shown_schedule',history[-1]['schedule'])} "
                                   f"({cycle.get('order_change','original')}) · {len(history)} tried · "
                                   f"{at2_count} reached AT2 pass · collision branches "
                                   +(", ".join(f"{k} {n}" for k,n in causes.most_common()) or "none"))
                    summary.setWordWrap(True)
                    layout.addWidget(summary)
                count=six.get("ik_counts")
                cut=six.get("first_break")
                ik=f"{np.count_nonzero(count)}/{len(count)}" if count is not None else "unavailable"
                peak=six.get("peak_step_deg")
                continuity=(f"connected · peak per-joint step {peak:.3f}° / 15° limit"
                    if six.get("continuous") and peak is not None else
                    "connected · peak step unavailable" if six.get("continuous") else
                    f"break at #{cut+1} ({path['time_s'][cut]:.3f} s)" if cut is not None else "unavailable")
                checks=[f"6-1 · {path['bad_spray'].sum()} invalid rays · CAD min {path['nearest_cad_mm'].min():.2f} mm",
                        f"6-2 · MoveIt {six['scene']}", f"6-3 · IK {ik}",f"6-4 · {continuity}",
                        "6-5 · Joint margin","6-6 · Velocity / acceleration","6-7 · Conveyor"]
                if "margin_deg" in six:
                    checks[4]+=f" {min(six['margin_deg']):.3f}° (required {six['reserve_deg']:.2f}°)"
                    checks[5]+=f" {max(six['velocity_ratio']):.2%} / {max(six['acceleration_ratio']):.2%}"
                if "conveyor_mm_s" in six:checks[6]+=f" {six['conveyor_mm_s']:.3f} mm/s"
                checks.extend(["6-8 · Continuous spray","6-9 · AT4 + RViz import"])
                states={True:"PASS",False:"FAIL",None:"UNCHECKED"}
                checks=[row+" "+states[six["stages"].get(row[:3])] for row in checks]
                banner=QLabel(("6-1 … 6-9 · Sample checks passed · " if six["passed"] else
                               "6-1 … 6-9 · NOT CLEARED · ")+"   |   ".join(checks))
                banner.setWordWrap(True)
                layout.addWidget(banner)
                at2_ok=bool(six.get("at2_passed"))
                at3_ok=bool(six.get("at3_samples"))
                at4_ok="_at4" in six or "at4" in data
                failed=[key for key,value in six.get("stages",{}).items() if value is False]
                reason_map={
                    "6-1":"spray distance / CAD clearance outside the allowed range",
                    "6-2":"MoveIt robot or spray-gun collision",
                    "6-3":"one or more trajectory poses have no IK solution",
                    "6-4":"continuous IK branch or joint-step limit failed",
                    "6-5":"joint position limit / margin failed",
                    "6-6":"joint velocity or acceleration limit failed",
                    "6-7":"conveyor clock / synchronization check failed",
                    "6-8":"continuous spray state contains a gap",
                    "6-9":"AT4 export validation failed",
                }
                at2_reason="; ".join(reason_map[k] for k in failed if k in reason_map and k not in ("6-2","6-9"))
                robot_hits=six.get("robot_collision",[])
                gun_hits=np.flatnonzero(np.asarray(six.get("gun_collision",[]),dtype=bool)).tolist()
                robot_intervals=six.get("robot_intervals",[])
                at3_reason=(six.get("error") or
                    ("MoveIt collision at sample(s): "+", ".join(map(str,robot_hits))
                     if robot_hits else
                     "spray-gun/CAD collision at sample(s): "+", ".join(map(str,gun_hits))
                     if gun_hits else
                     "MoveIt collision at spline midpoint(s): "+", ".join(map(str,robot_intervals))
                     if robot_intervals else six.get("scene","AT3 did not complete")))
                if six.get("early_reject"):
                    at3_reason=(f"{six['collision_cause']} · stopped after "
                                f"{six['checked_samples']}/{six['total_samples']} samples · "+at3_reason)
                at4_reason=six.get("replay_error","AT4 was not reached because AT2/AT3 did not pass")
                rows=[
                    "AT2 · "+("PASS" if at2_ok else "FAIL" if failed else "NOT REACHED")+
                    ("" if at2_ok or not at2_reason else " — "+at2_reason),
                    "AT3 · "+("PASS · "+str(six.get("at3_samples",0))+" moving samples" if at3_ok else "FAIL / BLOCKED — "+str(at3_reason)),
                    "AT4 · "+("PASS · export payload validated" if at4_ok else "FAIL — "+str(at4_reason)),
                    "RViz Replay files · "+("EXPORTED" if getattr(self,"replay_export_paths",None) else
                        "READY TO EXPORT (CSV + joints JSON + analysis CSV)" if at4_ok else "BLOCKED until AT4 passes"),
                ]
                self.replay_stage_label=QLabel("\n".join(rows))
                self.replay_stage_label.setWordWrap(True)
                self.replay_stage_label.setStyleSheet("QLabel { padding: 9px; border: 1px solid #526879; border-radius: 5px; }")
                layout.addWidget(self.replay_stage_label)
                if at4_ok:
                    if data.get("at4",{}).get("paint_summary"):
                        summary=QLabel(data["at4"]["paint_summary"])
                        summary.setWordWrap(True)
                        summary.setStyleSheet("font-weight: bold")
                        layout.addWidget(summary)
                    self.export_button=QPushButton("EXPORT AT4 REPLAY FILES · CSV + JOINTS JSON")
                    self.export_button.setMinimumHeight(38)
                    self.export_button.clicked.connect(self.save_replay)
                    layout.addWidget(self.export_button)
            layout.addWidget(QLabel(f"Yellow = nozzle path relative to product · spray ON throughout · "
                                    f"{len(path['time_s'])} poses · remaining reference time "
                                    f"{cycle['side_budget_s']+cycle['reserve_s']-cycle['seconds']:.2f} s"))
        elif data.get("trajectory_error"):
            layout.addWidget(QLabel("Stage 5 unavailable · "+data["trajectory_error"]))
        if cycle:
            message=f"Single arm · side only · {cycle['status']}"
            if "side_budget_s" in cycle:
                message+=f" · side allowance {cycle['side_budget_s']:.2f} s (primary reach estimate)"
            if timed:
                green=cycle["mask"]
                message+=f" · timed hits {cycle['percent']:.2f}% / 90% in {cycle['seconds']:.2f} s"
            label=QLabel(message)
            label.setWordWrap(True)
            layout.addWidget(label)
        elif passage and data.get("passage_error"):
            layout.addWidget(QLabel("Cycle unavailable · "+data["passage_error"]))
        layout.addWidget(QLabel(("Green = timed ray hit · Red = missed target" if timed else
                               "Green = vertical IK passed · Orange = no passing vertical test at this X" if vertical
                               else "Green = distance and angle met")+
                               (" · Grey = excluded rear" if timed else " · Red = unresolved geometry · Grey = excluded rear")))
        note=QLabel("80–150 mm, incidence ≤60°. Only rear-facing samples beyond the CAD midpoint with no clear same-side "
                    "direction found at 80 mm are excluded. Sampled rays only. No swept-volume, dynamics or coating certification. Execution disabled.")
        note.setWordWrap(True)
        layout.addWidget(note)
        tabs=QTabWidget()
        layout.addWidget(tabs,1)
        self.plot=QtInteractor(self)
        tabs.addTab(self.plot.interactor,"Automatic result")
        if passage:
            summary=QPlainTextEdit()
            summary.setReadOnly(True)
            lines=[f"Stage 4 · {passage['status']} · analysis only",
                   f"Conveyor {passage['speed_mm_s']:.2f} mm/s · global window {vertical['window_s']:.2f} s",
                   f"All settings {len(vertical['rows'])} · {passage['original_s']:.2f} s · axial span {passage['all_span_s']:.2f} s",
                   f"Reduced set {len(passage['settings'])} · {passage['seconds']:.2f} s · axial span {passage['span_s']:.2f} s",
                   f"Geometry only {passage['percent']:.3f}% · 90% search · "+("minimum time within solver tolerance" if passage["optimal"] else "best found")]
            if passage["upper_percent"] is not None:
                lines.append(f"Full-stroke area upper bound within all-settings axial span: {passage['upper_percent']:.3f}%")
            lines.extend(["One full pass per setting. No transitions, spray width, synchronized hits or collision checks.",
                          "The axial span measures first to last axis contact. It is not a controller schedule.",
                          "Setting ID   Stroke (s)   First … last axis contact (s from window start)"])
            for item in sorted(passage["settings"],key=lambda d:d["first_s"]):
                lines.append(f"{item['index']+1:6}       {item['seconds']:.3f}       {item['first_s']:.3f} … {item['last_s']:.3f}")
            if cycle:
                timing=["Single-arm estimate · "+cycle["status"],
                        "Reference uses primary vertical IK at up to 25 mm spacing. Other work reach is unknown.",
                        "Time from conveyor window entry. Transfer time estimated from nominal joints or Cartesian motion.",
                        "Coverage includes sampled spray-on transfers." if cycle.get("timed_transfers") else "Strokes only. Transfers get no coverage credit."]
                if cycle["reference_s"] is not None:
                    lo,hi=cycle["reference_s"]
                    timing.append(f"Reference {lo:.2f} … {hi:.2f} s · duration {hi-lo:.2f} s")
                if timed:
                    for item in cycle["schedule"]:
                        timing.append(f"Transfer {item['transfer_s']:.3f} s · setting {item['index']+1} "
                                      f"{'up' if item['up'] else 'down'} {item['start_s']:.3f} … {item['end_s']:.3f} s")
                lines=timing+["", "Full-stroke baseline"]+lines
            summary.setPlainText("\n".join(lines))
            tabs.addTab(summary,"Stage 4 · Time budget")
        if vertical:
            detail=QPlainTextEdit()
            detail.setReadOnly(True)
            text=[f"Conveyor window {vertical['window_s']:.2f} s. Each row tests a separate stroke. No combined schedule.",
                  "World TCP (mm)     Z range (mm)     Mean mm/s    One way (s)    Peak joint demand    Margin (°)   Area (mm²)"]
            for r in vertical["rows"]:
                text.append(f"X {vertical['x']:.1f} Y {r['y']:.1f}   {r['low']:.1f} … {r['high']:.1f}    "
                            f"{r['mean']:.1f}    {r['seconds']:.3f}    {r['demand']:.1%}    "
                            f"{np.degrees(r['margin']):.1f}    {r['area']:.1f}")
            detail.setPlainText("\n".join(text))
            tabs.addTab(detail,"Stage 3 · Vertical IK")
        report=QPlainTextEdit()
        report.setReadOnly(True)
        lines=["ID    World Y (mm)     Spray unit vector (X, Y, Z)      Additional area (mm²)"]
        for j,item in enumerate(auto["settings"],1):
            dx,dy,dz=item["spray"]
            lines.append(f"{j:4}  {item['y_mm']:12.3f}     ({dx: .4f}, {dy: .4f}, {dz: .4f})     {item['area_mm2']:12.2f}")
        report.setPlainText("\n".join(lines))
        tabs.addTab(report,"Calculated values")
        self.depth_plot=QtInteractor(self)
        tabs.addTab(self.depth_plot.interactor,"Stage 1 · X–Z depth")
        self.plot.set_background("#162330")
        unresolved=~(auto["excluded"]|green)
        colors=[(auto["excluded"],"#8996a6"),(green,"#31da87")]
        if not timed:
            colors.append((auto["covered"] & unresolved,"#ffa332"))
            unresolved &= ~auto["covered"]
        colors.append((unresolved,"#ff5555"))
        for mask,color in colors:
            if mask.any():self.plot.add_points(self.xyz[mask],color=color,point_size=4)
        if path:
            pts=path["display_mm"]
            if six:
                report6=QPlainTextEdit()
                report6.setReadOnly(True)
                rows6=checks+["Sample checks only. No execution. Independent poses do not form a route.",
                              six.get("error",""),"Point   Time s   CAD mm   Spray mm   IK count   Findings"]
                robot_hits=set(six.get("robot_collision",[]))
                intervals={key:set(six.get(key,[])) for key in
                           ("gun_intervals","bad_distance_intervals","robot_intervals")}
                for i,t in enumerate(path["time_s"]):
                    flags=[]
                    for key,indices in intervals.items():
                        if i in indices:flags.append("next midpoint "+key)
                    if path["bad_spray"][i]:flags.append("invalid spray distance")
                    if path["too_close"][i]:flags.append("clearance")
                    if path["too_far"][i]:flags.append("over 150 mm")
                    if six["gun_collision"][i]:flags.append("gun")
                    if i in robot_hits:flags.append("MoveIt invalid")
                    if count is not None and not count[i]:flags.append("no IK found")
                    if cut==i:flags.append("first break")
                    rows6.append(f"{i+1}   {t:.5f}   {path['nearest_cad_mm'][i]:.3f}   {path['spray_mm'][i]:.3f}   "
                                 f"{count[i] if count is not None else '-'}   "+", ".join(flags))
                report6.setPlainText("\n".join(rows6))
                tabs.insertTab(1,report6,"6-1 … 6-9 · Diagnostics")
                if cut is not None:
                    self.plot.add_points(pts[[cut]],color="#00cfff",point_size=16)

            self.plot.add_mesh(pv.lines_from_points(pts),color="#ffdb44",line_width=3)
            if path["too_close"].any():
                self.plot.add_points(pts[path["too_close"]],color="#ff55dc",point_size=6)
            self.plot.add_points(pts[[0,-1]],color="white",point_size=10)
            detail=QPlainTextEdit()
            detail.setReadOnly(True)
            lines=["Stage 5 · World TCP mm · preview only · all samples spray ON",
                   "Time from entry (s)    X    Y    Z    Quaternion (x y z w)    Product X    Motion"]
            for t,pos,q,x,link in zip(path["time_s"],path["world_mm"],path["world_quat_xyzw"],
                                      path["origin_x_mm"],path["transfer"]):
                lines.append(f"{t:.5f}    "+"    ".join(f"{n:.5f}" for n in (*pos,*q,x))+
                             ("    transfer" if link else "    sweep"))
            detail.setPlainText("\n".join(lines))
            tabs.insertTab(1,detail,"Stage 5 · TCP trajectory")
        self.plot.view_xz(negative=bool(data["side_sign"]>0))
        self.plot.enable_parallel_projection()
        self.plot.reset_camera()
        pts=self.xyz[data["visible"]]
        if len(pts):
            self.depth_plot.add_mesh(pv.PolyData(pts*[1,0,1]),scalars=pts[:,1],
                cmap="viridis",point_size=5,scalar_bar_args={"title":"World Y (mm)"})
            self.depth_plot.view_xz(negative=bool(data["side_sign"]>0))
            self.depth_plot.enable_parallel_projection()
            self.depth_plot.reset_camera()
        else:self.depth_plot.add_text("No direct line of sight")
        if data.get("replay_error"):
            layout.addWidget(QLabel(data["replay_error"]))
        save=QPushButton("Save local inspection data · includes CAD (.npz)")
        save.clicked.connect(self.save_inspection)
        layout.addWidget(save)
        button=QPushButton("Close")
        button.clicked.connect(self.reject)
        layout.addWidget(button)

    def save_replay(self):
        from core.trajectory_4 import save_at4_exports
        file,_=QFileDialog.getSaveFileName(self,"AT4 export",getattr(self,"export_name","F_side_AT4.csv"),"CSV (*.csv)")
        if file:
            try:
                if not file.lower().endswith(".csv"):file+=".csv"
                csv_path,joints_path,analysis_path=save_at4_exports(file,self.data["at4"])
                self.replay_export_paths=(csv_path,joints_path,analysis_path)
                if getattr(self,"replay_stage_label",None) is not None:
                    self.replay_stage_label.setText(
                        "AT2 · PASS\nAT3 · PASS\nAT4 · PASS · export payload validated\n"
                        "RViz Replay files · EXPORTED\n"
                        f"CSV: {csv_path}\nJoints: {joints_path}\nAT4 analysis: {analysis_path}")
                QMessageBox.information(self,"AT4 export complete",
                    "Three matched files were written without overwriting existing files:\n\n"
                    f"{csv_path}\n{joints_path}\n{analysis_path}\n\n"
                    "Load the CSV in RViz Replay. Keep the .joints.json beside the CSV.")
            except (OSError,ValueError,RuntimeError) as exc:
                if getattr(self,"replay_stage_label",None) is not None:
                    self.replay_stage_label.setText(
                        "AT2 · PASS\nAT3 · PASS\nAT4 · PASS\n"
                        "RViz Replay files · EXPORT FAILED — "+str(exc))
                QMessageBox.warning(self,"AT4 export failed",str(exc))

    def save_inspection(self):
        path,_=QFileDialog.getSaveFileName(self,"Local CAD and sample inspection","F_side_inspection.npz","NPZ (*.npz)")
        if not path:return
        if not path.lower().endswith(".npz"):path+=".npz"
        try:
            auto=self.data["auto"]
            with open(path,"xb") as out:
                np.savez_compressed(out,vertices_mm=self.ctx["vertices"],faces=self.ctx["faces"],
                    product=self.ctx["product"],owner=np.where(auto["covered"],self.data["multi"]["owner"],-1),
                    phase2_json=json.dumps(self.data.get("phase2"),default=lambda a:a.tolist()),
                    six_json=json.dumps(self.data.get("six"),default=lambda a:a.tolist()),
                    trajectory_json=json.dumps(self.data.get("trajectory"),default=lambda a:a.tolist()),
                    cycle_json=json.dumps(self.data.get("cycle"),default=lambda a:a.tolist()),
                    passage_json=json.dumps(self.data.get("passage"),default=lambda a:a.tolist()),
                    vertical_json=json.dumps(self.data.get("vertical"),default=lambda a:a.tolist()),
                    excluded=auto["excluded"],settings_json=json.dumps(auto["settings"]),side_sign=self.data["side_sign"],
                    **{k:self.data[k] for k in ("points_mm","face_ids","visible","classes","weights_mm2","eligible")})
        except OSError as exc:
            QMessageBox.warning(self,"Inspection save failed",str(exc))

    def done(self,code):
        self.plot.close()
        self.depth_plot.close()
        super().done(code)


class FlangeScope(QDialog):
    """Review a circular guide even when no candidate passed the full simulation."""
    export_name="F_flange_AT4.csv"
    save_replay=SideScope.save_replay

    def __init__(self,ctx,data,parent):
        super().__init__(parent)
        self.ctx,self.data=ctx,data
        self.cavity=data.get("status")=="CAVITY_INSPECTION"
        self.hole=data.get("status")=="HOLE_INSPECTION"
        if self.hole:self.export_name="F_hole_AT4.csv"
        self.setWindowTitle("F6 · Circular Bore · Simulation only" if self.hole else "F6 · Flange · Simulation only")
        if self.cavity:
            self.export_name="F_big_hole_RViz_only.csv" if data.get("mesh_warning") else "F_big_hole_AT4.csv"
            self.setWindowTitle("F6 · Large Opening · Simulation only")
        if (data.get("trajectory") is not None and not self.hole and not self.cavity
                and not data.get("flange_back")):
            self._init_flange_dashboard()
            return
        self.resize(1050,760)
        layout=review_layout(self,ctx,data)
        region_summary(self,layout,ctx,data)
        def label(message):
            widget=QLabel(message)
            widget.setWordWrap(True)
            layout.addWidget(widget)
        if data.get("parts"):
            label("Large Opening · Select connected surfaces to inspect · no motion generated")
        elif self.cavity:
            coverage=(f"Sampled coverage {data['sampled_coverage_percent']:.3f}%"
                      if "visit_count" in data else "Coverage unchecked")
            if data.get("mesh_warning"):
                label(data["mesh_warning"])
            if data.get("open_orbit"):
                label(f"ATX · Large Opening · motion simulation only · minimum sampled TCP clearance {data['minimum_cad_mm']:.2f} mm")
                label("Entrance-guided spray · coating coverage and spray standoff unverified · no hardware approval")
            elif data.get("preview_only"):
                label("Entrance preview only · depth unknown · no collision or coverage approval")
            else:
                label(f"{data['classification']} · {data['depth_mm']:.1f} mm deep · {data['standoff_mm']:.1f} mm standoff"
                      f" · {coverage} · {data.get('excess_samples',0)} high-exposure samples · Film thickness unverified")
            if data.get("entrance_label") is not None and data.get("depth_mm") is not None:
                label(f"Entrance {data['entrance_label']} · auto-selected {len(data['selected_face_ids'])} interior triangles")
            if "contour_insets_mm" in data:
                if "insertion_mm" in data:
                    label(f"20 mm insertion · corner radius {data['corner_radius_mm']:.1f} mm · length {data['orbit_length_mm']:.1f} mm")
                if "opening_size_mm" in data:
                    a,b=data["opening_size_mm"]
                    label(f"Opening {a:.1f} × {b:.1f} mm")
                inset=data["contour_insets_mm"][0]
                label(f"{inset:.1f} mm entrance inset · {len(data['contour_insets_mm'])} passes · continuous spray · up to {data.get('tilt_deg',5.):g}° tilt")
            if "inset_mm" in data:
                label(f"30 mm inward · {len(data['guides'])} strokes · {sum(data['centerlines'])} narrow centerlines"
                      f" · {len(data['missing_guide_faces'])} triangles without direct guides · coverage required")
        elif self.hole:
            label(f"{data['robot_name']} · {len(data['holes'])} bore(s) · 25 mm insertion · 10° orbit"
                  " · Gun clearance checked on guides · Coating coverage not evaluated")
        elif data.get("flange_back"):
            scores=" / ".join(f"{value:.2f}%" for value in data["back_coverage_percent"])
            tilt=str(data["tilt_deg"])
            if data.get("max_tilt_deg",data["tilt_deg"])!=data["tilt_deg"]:
                tilt+=f"–{data['max_tilt_deg']}"
            label(f"{data['robot_name']} · Flange back · {data['rings']} arcs · "
                  f"{tilt}° tilt · {data['yaw_deg']}° yaw · Nominal {data['standoff_mm']} mm"
                  f" · Sampled coverage per face {scores}")
            search=data.get("back_search")
            if search:
                label(f"Motion trials {search['trials']} · Continuous IK {search['continuous']} · "
                      f"Within joint and timing limits {search['certified']}")
        else:
            label(f"{data['robot_name']} · {data['rings']} rings · Standoff {data['standoff_mm']:.2f} mm"
                  f" · Sampled guide coverage {data['sampled_coverage_percent']:.2f}%"
                  f" · {data['represented_area_mm2']:,.1f} / {data['selected_area_mm2']:,.1f} mm²")
        path=data.get("trajectory")
        report=data.get("six") or {}
        stages=report.get("stages",{})
        passed="at4" in data and report.get("passed") and stages.get("6-9")
        def state(value):
            return {True:"PASS",False:"FAIL",None:"NOT CHECKED"}[value]
        at2=report.get("at2_passed") if stages.get("6-3") is not None else None
        label(f"AT2 · {state(at2)}     AT3 · {state(stages.get('6-2'))}     "
              f"AT4 + RViz · {state(stages.get('6-9'))}     Candidates · {len(data['attempts'])}")
        if path:
            t,x=path["time_s"],path["origin_x_mm"]
            label(f"Conveyor {data['motion']['workspace_conveyor_speed_mm_s']:.2f} mm/s"
                  f" · X {x[0]:.1f} → {x[-1]:.1f} mm · Window time {t[0]:.3f} → {t[-1]:.3f} s"
                  f" · {len(t):,} poses · Spray ON throughout")
        if path and data.get("bolt_openings"):
            label(f"Verified bolt openings · {data['bolt_openings']} · "
                  f"{np.count_nonzero(path.get('opening_crossing',[]))} poses over openings "
                  "(flange plane distance, no surface hit)")
        if passed:
            if "timing_after_s" in data:
                before,after=data["timing_before_s"],data["timing_after_s"]
                label(f"Validated time {before:.3f} → {after:.3f} s · {100*(1-after/before):.1f}% shorter")
            label(data["at4"]["paint_summary"])
            if data.get("mesh_warning"):
                label("RViz replay ready · supplied triangles only · no hardware execution")
        else:
            label("Export blocked · "+str(data.get("reason",report.get("scene","No validated path"))))
        label("Each colour identifies one connected selection." if data.get("parts") else
              "Cyan · selected opening     Yellow · proposed nozzle path" if "entrance_ring_mm" in data else
              "Yellow · candidate guide · Red · unverified targets" if self.cavity and "visit_count" not in data else
              "Yellow · product-relative TCP guide · insertion, orbit and withdrawal" if self.hole else
              "Yellow · product-relative TCP guide     Green · sampled coverage     Red · missed surface")
        tabs=QTabWidget()
        layout.addWidget(tabs,1)
        self.plot=QtInteractor(self)
        tabs.addTab(self.plot.interactor,"Cavity trajectory" if self.cavity else "Circular trajectory")
        def world(points):
            return preview_world_points(points,ctx["product"])
        faces=np.asarray(ctx["faces"],int)
        mesh=pv.PolyData(world(ctx["vertices"]),np.c_[np.full(len(faces),3),faces].ravel())
        self.plot.add_mesh(mesh,color="lightgrey",opacity=.32)
        if not self.hole:
            covered=data["coverage_owner_index"]>=0
            for mask,color in ((covered,"#37cc8e"),(~covered,"#fa5252")):
                if mask.any():
                    self.plot.add_points(world(data["coverage_surface_mm"][mask]),color=color,point_size=3)
        def retry(ids):
            self.retry_selection=set(ids)
            self.accept()
        args=ctx.get("cavity_args")
        if data.get("parts"):
            from PySide6.QtWidgets import QComboBox
            choices=QComboBox()
            for n,(indices,ids) in enumerate(zip(data["parts"],data["part_labels"])):
                color=("cyan","violet","lime","pink","yellow")[n%5]
                self.plot.add_mesh(mesh.extract_cells(indices),color=color,opacity=.9)
                choices.addItem(f"{n+1} · {color} · surfaces {ids}",ids)
            layout.addWidget(choices)
            single=QPushButton("Analyse only the chosen component")
            single.setEnabled(bool(args) and all(len(set(ids)&set(other))==0
                for n,ids in enumerate(data["part_labels"]) for other in data["part_labels"][:n]))
            single.clicked.connect(lambda:retry(choices.currentData()))
            layout.addWidget(single)
        if self.cavity and len(data.get("added_faces",[])):
            label(f"Orange · proposed connecting surfaces {str(data['added_patches'])[:110]}")
            if args:
                labels,allowed,selected,_,_,_=args
                extra=data["added_patches"]
                include=QPushButton("Include orange surfaces and rerun F6")
                include.setToolTip(str(extra))
                include.setEnabled(bool(np.all(np.asarray(allowed)[np.isin(labels,extra)])))
                include.clicked.connect(lambda:retry(set(selected).union(extra)))
                layout.addWidget(include)
            self.plot.add_mesh(mesh.extract_cells(np.flatnonzero(np.isin(args[0],extra)) if args else data["added_faces"]),color="orange",opacity=.85)
        if "inset_mm" in data and not path:
            label("Cyan · surface targets   Gold · TCP guide   Violet · narrow centerline TCP")
            for points,tcp,narrow in zip(data["offset_targets"],data["guides"],data["centerlines"]):
                self.plot.add_mesh(pv.lines_from_points(world(points)),color="cyan",line_width=2)
                self.plot.add_mesh(pv.lines_from_points(world(tcp)),color="violet" if narrow else "gold",line_width=3)
        if "entrance_ring_mm" in data:
            ring=data["entrance_ring_mm"]
            self.plot.add_mesh(pv.lines_from_points(world(np.vstack([ring,ring[0]]))),color="cyan",line_width=2)
        for line in ([path["display_mm"]] if path else [] if "inset_mm" in data else map(world,data["guides"])):
            self.plot.add_mesh(pv.lines_from_points(line),color="gold",line_width=3)
        self.plot.reset_camera()
        diagnostics=QPlainTextEdit()
        diagnostics.setReadOnly(True)
        lines=[f"Hole {g['surface_id']} · orbit Ø {g['diameter_mm']:.2f} mm · "
               f"entry {np.round(g['entrance_mm'],2)} mm · inward {np.round(g['axis'],4)}"
               for g in data.get("holes",[])]
        if self.cavity:
            for name,summary in data.get("regions",{}).items():
                lines.append(f"{name} · {summary['total']} samples · {summary['missed']} missed · {summary['high_exposure']} high exposure")
            for p in data["coverage_surface_mm"][data["coverage_owner_index"]<0][:20]:
                lines.append(f"Unconfirmed product XYZ (mm) · {p.round(2)}")
        lines.extend(f"Hole {item['surface_id']} · radius {item['previous_mm']:.3f} → "
                     f"{item['radius_mm']:.3f} mm · gun contact at {item['knots']} knots, "
                     f"{item['intervals']} intervals" for item in data.get("radius_history",[]))
        lines.extend(f"{key} · {state(value)}" for key,value in stages.items())
        for key in ("first_break","peak_step_deg","margin_deg","velocity_ratio","acceleration_ratio",
                    "collision_cause","checked_samples","total_samples","robot_collision","robot_intervals"):
            if key in report:
                lines.append(f"{key} · {report[key]}")
        lines.extend(f"{i} · {entry}" for i,entry in enumerate(data["attempts"],1))
        diagnostics.setPlainText("\n".join(lines))
        tabs.addTab(diagnostics,"IK, collision and timing checks")
        if data.get("region_backs"):
            from ui.flange_region_view import RegionView
            tabs.addTab(RegionView(self,ctx,data),"MoveIt · paintable regions")
        save=QPushButton("Save local inspection data · includes CAD (.npz)")
        save.clicked.connect(self.save_inspection)
        layout.addWidget(save)
        export=QPushButton("Export AT4 Replay · CSV + joints JSON + analysis CSV")
        export.setEnabled(bool(passed))
        if passed and self.cavity and data.get("entry_view",{}).get("atx_open_orbit"):
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0,self.save_replay)
        export.clicked.connect(self.save_replay)
        layout.addWidget(export)
        close=QPushButton("Close")
        close.clicked.connect(self.accept)
        layout.addWidget(close)

    def _init_flange_dashboard(self):
        """Use the dedicated large-format dashboard for generated flange paths only."""
        from PySide6.QtWidgets import QHBoxLayout
        from ui.flange_result_dashboard import FlangeResultDashboard
        self.setWindowTitle("Flange Result")
        screen=self.screen()
        if screen is not None:
            available=screen.availableGeometry()
            width=min(1484,max(900,available.width()-32))
            height=min(1060,max(680,available.height()-48))
        else:
            width,height=1484,1060
        self.setMinimumSize(min(1180,width),min(840,height))
        self.resize(width,height)
        self.setSizeGripEnabled(True)
        self.setStyleSheet("""
            QDialog { background:#07131d; color:#edf5f8; }
            QPushButton#DashboardActionButton {
                background:#102a38; color:#f2fbff; border:1px solid #3a7188;
                border-radius:9px; padding:14px 20px; font-size:18px; font-weight:900;
            }
            QPushButton#DashboardActionButton:hover { background:#174357; border-color:#4dd5e8; }
            QPushButton#DashboardActionButton:disabled { color:#82939d; background:#17242d; border-color:#35434b; }
        """)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(8,8,8,8)
        layout.setSpacing(8)
        region_summary(self,layout,self.ctx,self.data)
        self.dashboard=FlangeResultDashboard(self.ctx,self.data,self)
        self.plot=self.dashboard.plot
        self.replay_stage_label=self.dashboard.replay_stage_label
        layout.addWidget(self.dashboard,1)
        actions=QHBoxLayout()
        actions.setSpacing(9)
        save=QPushButton("SAVE NPZ")
        save.setObjectName("DashboardActionButton")
        save.setMinimumHeight(74)
        save.clicked.connect(self.save_inspection)
        actions.addWidget(save,1)
        export=QPushButton("EXPORT AT4")
        export.setObjectName("DashboardActionButton")
        export.setMinimumHeight(74)
        export.setEnabled(self.dashboard.at4_passed)
        export.clicked.connect(self.save_replay)
        self.export_button=export
        actions.addWidget(export,1)
        close=QPushButton("CLOSE")
        close.setObjectName("DashboardActionButton")
        close.setMinimumHeight(74)
        close.clicked.connect(self.accept)
        actions.addWidget(close,1)
        layout.addLayout(actions)

    def save_inspection(self):
        name="F_big_hole_inspection.npz" if self.cavity else "F_hole_inspection.npz" if self.hole else "F_flange_inspection.npz"
        path,_=QFileDialog.getSaveFileName(self,"Save inspection data",name,"NPZ (*.npz)")
        if not path:return
        if not path.lower().endswith(".npz"):path+=".npz"
        try:
            if self.hole:
                from core.hole_auto import save_inspection
            else:
                from core.flange_auto import save_inspection
            save_inspection(path,self.ctx,self.data)
        except (OSError,TypeError,ValueError) as exc:
            QMessageBox.warning(self,"Inspection save failed",str(exc))

    def done(self,code):
        self.plot.close()
        super().done(code)
