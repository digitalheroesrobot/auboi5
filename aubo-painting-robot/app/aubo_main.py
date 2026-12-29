"""AUBO GUI entry point; legacy seven-axis algorithms remain isolated."""
from pathlib import Path
import os
import shlex
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = PROJECT_ROOT.parent
# The shared TCP definition is pure Python and also works with the GUI venv.
sys.path.insert(0, str(WORKSPACE/"src/auboi5_painting_moveit"))

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QPushButton, QMessageBox, QTabWidget
from app.main_window import MainWindow, MM_PER_UNIT
from ui.hud import load_local_fonts, apply_hud_style
from ui.aubo_robot_dialog import AuboRobotDialog


REASON = "AUBO six-axis ATX–AT5 · planning-only simulation · live validation required."


class AuboWindow(MainWindow):
    aubo_simulation = True
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from core.aubo_workplace import migrate_settings
        from ui.world_robot_settings import save_world_robot_settings
        migrated=migrate_settings(self.world_robot_settings)
        if migrated!=self.world_robot_settings:
            save_world_robot_settings(self.world_robot_settings_path,migrated)
            self.world_robot_settings=migrated
            self._refresh_selected_robot_pose_display()
            self._atx_handoff=None
            self._confirmed_x_export_state=None
            self.status_bar.showMessage("AUBO installation updated. Verify Robot 1 Y before use. Regenerate ATX–AT5 if mounts changed.",20000)
        compare = QPushButton("Compare 3 robots · Auto assign")
        compare.clicked.connect(self._compare_painting_areas)
        self.robot_area_controls.layout().addWidget(compare)
        batch = QPushButton("F6 · Generate 3 tracks")
        batch.clicked.connect(self._generate_cell_f6)
        self.robot_area_controls.layout().addWidget(batch)
        self.product_file_settings = QSettings("DigitalHeroesRobot","AuboI5PaintingRobot")
        # The live simulation profile already applies the requested 5% margin.
        # Migrate the old AUBO defaults once; future explicit user settings
        # remain authoritative. Do not modify any other application's settings.
        motion=QSettings("DigitalHeroesRobot","AuboI5ControlStation")
        if not motion.value("aubo_vendor_limit_profile_v1",False,type=bool):
            motion.setValue("painting_motion/velocity_scale",1.)
            motion.setValue("painting_motion/acceleration_scale",1.)
            motion.setValue("aubo_vendor_limit_profile_v1",True)
        self.setWindowTitle("AUBO i5 PAINTING CONTROL SYSTEM — SIMULATION")
        for index in range(self.viewer.robot_selector.count()):
            self.viewer.robot_selector.setItemText(index,f"AUBO {index+1}")
        self.viewer.robot_selector.setToolTip("Select the logical installation station; preview uses the standard i5 proxy.")
        self.runtime_recovery_requested.connect(self._aubo_recovery_requested)
        self.runtime_retry_button.setText("START / CHECK")
        self.runtime_retry_button.clicked.connect(self.check_moveit)
        self._closing = False
        self._simulation_starting = False
        self._supervisor_ready = False
        self._supervisor_lines = ""
        self._supervisor_tail = ""
        self._check_popup = False
        self._check_tail = ""
        self._supervisor = QProcess(self)
        self._supervisor.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._supervisor.readyReadStandardOutput.connect(self._supervisor_output)
        self._supervisor.finished.connect(self._supervisor_finished)
        self._supervisor.errorOccurred.connect(self._supervisor_error)
        self._check = QProcess(self)
        self._check.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._check.readyReadStandardOutput.connect(self._check_output)
        self._check.finished.connect(self._check_finished)
        self._check.errorOccurred.connect(self._check_error)
        self.runtime_readiness_label.setText("AUBO i5 proxy · MoveIt not checked\n"+REASON)
        self.runtime_readiness_label.setWordWrap(True)
        self._gate()
        QTimer.singleShot(0, self._start_supervisor)

    def _build_left_panel(self):
        panel = super()._build_left_panel()
        self.aubo_tcp_button = QPushButton("AUBO ROBOT / SPRAYER TCP")
        self.aubo_tcp_button.setObjectName("PrimaryButton")
        self.aubo_tcp_button.clicked.connect(self.open_robot_preview)
        panel.layout().insertWidget(panel.layout().indexOf(self.world_robot_settings_button)+1,self.aubo_tcp_button)
        return panel

    def _build_ui(self):
        super()._build_ui()
        from ui.aubo_replay_dialog import AuboReplayPanel
        from ui.aubo_replay_hud import workspace_tab_style
        # Replace only the central viewer slot. All sidebar controls and
        # signals continue to refer to the original ProductViewer instance.
        self.workspace_tabs=QTabWidget(self.centralWidget())
        self.workspace_tabs.setObjectName("AuboWorkspaceTabs")
        self.workspace_tabs.tabBar().setObjectName("AuboWorkspaceTabBar")
        self.workspace_tabs.tabBar().setExpanding(False)
        self.workspace_tabs.setDocumentMode(False)
        self.workspace_tabs.tabBar().setDrawBase(False)
        self.workspace_tabs.setStyleSheet(workspace_tab_style())
        old_item=self.centralWidget().layout().replaceWidget(self.viewer,self.workspace_tabs)
        if old_item is None:
            raise RuntimeError("Unable to locate the central CAD viewer layout")
        del old_item
        self.workspace_tabs.addTab(self.viewer,"CAD / 3D Viewer")
        self.replay_panel=AuboReplayPanel(self._checked_replay_snapshot,self.workspace_tabs)
        self.workspace_tabs.addTab(self.replay_panel,"AUBO i5 – RViz Replay")
        self.workspace_tabs.currentChanged.connect(self._workspace_tab_changed)

    def optimize_cell_installation(self):
        if self._operation_running:return
        from PySide6.QtWidgets import QProgressDialog
        from PySide6.QtCore import Qt
        import copy
        from core.aubo_preview import load_model
        from core.aubo_installation import propose_installation
        from ui.world_robot_settings import save_world_robot_settings
        progress=QProgressDialog("Preparing CAD-aware installation search…","Cancel",0,0,self)
        progress.setWindowModality(Qt.WindowModal);progress.setMinimumDuration(0);progress.show()
        def stop():
            QApplication.processEvents()
            if progress.wasCanceled():raise RuntimeError("Installation search cancelled")
        def update(message):
            progress.setLabelText(message);stop()
        try:
            _,settings,product=self._replay_snapshot()
            if product is None or not settings.get("product_world_configured"):raise ValueError("Load the actual CAD product and confirm its World pose first.")
            model,mesh_path=load_model(WORKSPACE)
            sys.path.insert(0,str(WORKSPACE/"reachability"))
            proposal=propose_installation(model,mesh_path,settings,product,
                float(self.sprayer_profile.get("standoff_mm",150))/1000.,progress=update,stop=stop)
            progress.close()
            lines=[]
            for s,pose in proposal["robots"].items():
                xyz=", ".join(f"{v:.3f}" for v in pose["position"])
                lines.append(f"{s.upper()}: XYZ ({xyz}) m, yaw {pose['rpy_deg'][2]:.0f}° · {proposal['individual_witnesses'][s]}/{proposal['witnesses']} sampled CAD witnesses")
            message="\n".join(lines)+f"\n\nCombined sampled axial IK witnesses: {proposal['combined_witnesses']}/{proposal['witnesses']}\nExpanded search: {'yes' if proposal['expanded'] else 'no'}\nRobot 1 parked envelope wall clearance: {1000*proposal['robot1_wall_clearance_m']:.1f} mm\n\nProposal only; confirm physically mountable. Product world pose remains unchanged. All prior ATX–AT5 exports must be regenerated."
            if QMessageBox.question(self,"Apply candidate installation?",message,QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:return
            updated=copy.deepcopy(settings);updated["robots"]=proposal["robots"]
            save_world_robot_settings(self.world_robot_settings_path,updated)
            self.world_robot_settings=updated
            self.replay_panel.close_session()
            self._atx_handoff=None;self._confirmed_x_export_state=None;self._side_optimization_handoff=None
            self._refresh_selected_robot_pose_display();self._refresh_workflow_ui()
            self.status_bar.showMessage("Installation proposal applied; regenerate ATX–AT5 and run combined RViz preflight.",15000)
        except Exception as exc:
            progress.close()
            QMessageBox.warning(self,"Cell installation optimization",str(exc))
        finally:progress.close()

    def _generate_cell_f6(self):
        import threading
        from PySide6.QtWidgets import QDialog, QFileDialog
        from app.main_window import (FACE_PAINTABLE_CANDIDATE, OperationWorker,
                                     _calculate_spray_footprint)
        from core.aubo_workplace import saved_bases
        from core.f6_cell import distribute, generate
        from core.painting_geometry import assigned_robots
        from core.standard_waypoints import preview_world_camera
        from ui.standard_waypoints_dialog import StandardWaypointDialog, StandardProgressDialog
        from ui.world_robot_settings import workspace_motion_settings

        if not self._painting_area_editable():
            return
        try:
            patches = self._eligible_painting_areas()
            owners = {p: assigned_robots(self.painting_area_assignments.get(p)) for p in patches}
            if not patches or not all(owners.values()) or not self._all_patches_inspected():
                raise ValueError("Finish surface review and assign every painting surface first.")
            if not self.world_robot_settings.get("product_world_configured"):
                raise ValueError("Confirm the product world pose first.")
            bases = saved_bases(WORKSPACE)
            if set(bases) != set().union(*owners.values()):
                raise ValueError("Assign at least one surface to each of the three robots.")
            labels = np.asarray(self.current_stage1_result["patch_labels"], int)
            allowed = np.asarray(self.current_stage2_result["face_status_labels"]) == FACE_PAINTABLE_CANDIDATE
            factor = float(MM_PER_UNIT[self.coordinate_unit])
            vertices = np.asarray(self.current_mesh.vertices, float) * factor
            faces = np.asarray(self.current_mesh.faces, int)
            actor = self.viewer.get_product_transform().copy()
            product = self._product_world_transform_m(actor)
            cam = self.viewer.plotter.camera
            camera = preview_world_camera(dict(position=cam.GetPosition(), focal=cam.GetFocalPoint(),
                up=cam.GetViewUp(), parallel=cam.GetParallelProjection(),
                parallel_scale=cam.GetParallelScale(), angle=cam.GetViewAngle()), actor, factor, product)
            selections = []
            remaining = set(patches)
            while remaining:
                robot = owners[min(remaining)][0]
                dialog = StandardWaypointDialog(vertices, faces, labels,
                    allowed & np.isin(labels, list(remaining)), self, world_product=product,
                    camera=camera, robot_bases=bases, robot=robot,
                    allow_side_surface=True, allow_special_patterns=True)
                dialog.setWindowTitle(f"F6 · 3 robots · Select faces of one type · {len(remaining)} remaining")
                dialog.seed_button.setEnabled(False)
                dialog.region_button.hide()
                try:
                    if dialog.exec() != QDialog.Accepted:
                        return
                    ids = set(dialog.selected()) & remaining
                    if not ids:
                        raise ValueError("No new F6 surfaces selected")
                    kind=dialog.default_method.currentData()
                    if kind=="flange":
                        from core.flange_back import rear_ids
                        rear=rear_ids(vertices,faces,labels,ids)
                        if rear:
                            selections.append(("visible_side",rear,{}))
                        if ids-rear:
                            selections.append(("flange",ids-rear,dialog.f6_options))
                    else:
                        selections.append((kind,ids,dialog.f6_options))
                    remaining -= ids
                finally:
                    dialog.deleteLater()
            jobs = distribute(labels, allowed, owners, selections)
            parent = QFileDialog.getExistingDirectory(self, "Save three F6 simulation tracks in a new folder")
            if not parent:
                return
            profile = dict(self._get_current_spray_parameters()["sprayer_profile"])
            profile["spray_cone_angle_deg"] = float(_calculate_spray_footprint(
                profile, float(profile["standoff_mm"]))["included_angle_deg"])
            vertical = (workspace_motion_settings(self.world_robot_settings),
                        float(self.robot_settings["painting_speed_mm_s"]),
                        float(self.robot_settings["at2_max_paint_speed_mm_s"]))
            ctx = dict(vertices=vertices, faces=faces, product=product, labels=labels,
                       profile=profile, bases=bases, plan=self._f6_plan, vertical_config=vertical,
                       spacing=float(self.robot_settings["waypoint_spacing_mm"]))
            self._standard_cancel_event = threading.Event()
            self._start_operation_ui("F6 · 3 robots")
            self.viewer.setEnabled(False)
            self.stop_standard_waypoints_button.setEnabled(True)
            self.stop_standard_waypoints_button.show()
            self._standard_progress_log = ""
            self._standard_progress_dialog = StandardProgressDialog(self._cancel_standard_waypoints, self)
            self._standard_progress_dialog.setWindowTitle("F6 · 3 robots · Simulation")
            self._standard_progress_dialog.show()
            worker = OperationWorker(generate, ctx, jobs, parent, self._standard_cancel_event,
                                     lambda line: self._worker.progress.emit(line))
            worker.progress.connect(self._standard_progress_dialog.update_progress)
            worker.succeeded.connect(self._cell_f6_completed)
            worker.failed.connect(self._standard_waypoints_failed)
            worker.finished.connect(self._on_worker_thread_finished)
            self._worker = worker
            worker.start()
        except Exception as exc:
            if getattr(self, "_standard_cancel_event", None) is not None:
                self._standard_waypoints_failed(str(exc))
            else:
                QMessageBox.warning(self, "F6 · 3 robots", str(exc))

    def _cell_f6_completed(self, result):
        folder, records = result
        self._finish_standard_progress()
        self.stop_standard_waypoints_button.hide()
        self.viewer.setEnabled(True)
        self._standard_cancel_event = None
        self._finish_operation_ui(True)
        self._f6_history = ([r for r in self._f6_history if r not in records] + records)[-256:]
        self._save_painting_areas()
        QMessageBox.information(self, "F6 · 3 robots",
            f"3 CSV + 3 joint JSON + 3 NPZ saved in {folder}\n"
            "Simulation only. Check coverage, transfers and combined robot collisions in replay.")

    def _compare_painting_areas(self):
        from PySide6.QtWidgets import QDialog, QVBoxLayout
        from app.main_window import FACE_PAINTABLE_CANDIDATE, STAGE_SURFACE_IDENTIFICATION
        from core.aubo_workplace import STATIONS, saved_bases
        from ui.flange_region_view import RegionView
        from ui.world_robot_settings import workspace_motion_settings
        try:
            if not self._painting_area_editable() or self.active_stage != STAGE_SURFACE_IDENTIFICATION:
                raise ValueError("Clear active spray paths before assigning areas.")
            selected = self._eligible_painting_areas()
            if not selected or not self._all_patches_inspected():
                raise ValueError("Finish surface review and approve the surfaces to paint first.")
            if not self.world_robot_settings.get("product_world_configured"):
                raise ValueError("Confirm the product world pose first.")
            labels = np.asarray(self.current_stage1_result["patch_labels"], int)
            allowed = np.asarray(self.current_stage2_result["face_status_labels"]) == FACE_PAINTABLE_CANDIDATE
            ctx = dict(vertices=np.asarray(self.current_mesh.vertices, float)*float(MM_PER_UNIT[self.coordinate_unit]),
                       faces=np.asarray(self.current_mesh.faces, int),
                       product=self._product_world_transform_m(self.viewer.get_product_transform().copy()))
            links = [(int(p["patch_id"]), int(p["attached_to"]))
                     for p in self._effective_geometry_groups().get("patches", [])
                     if p.get("attached_to") is not None]
            data = dict(profile=dict(self._get_current_spray_parameters()["sprayer_profile"]),
                        motion=workspace_motion_settings(self.world_robot_settings), links=links,
                        labels=labels, allowed=allowed, selected=selected)
            from core.cell_plan import context_key, make_plan
            key = context_key(ctx,data["profile"],data["motion"])
            data.update(history=[r for r in self._f6_history if r["context"]==key],
                        requested=float(self.robot_settings["painting_speed_mm_s"]))
            dialog = QDialog(self)
            dialog.setWindowTitle("F6 · Three-robot paintable areas")
            dialog.resize(1200, 800)
            view = RegionView(dialog, ctx, data)
            QVBoxLayout(dialog).addWidget(view)
            try:
                if dialog.exec() != QDialog.Accepted:
                    return
                r = view.report
            finally:
                dialog.deleteLater()
            if r is None:
                return
            bases = saved_bases(WORKSPACE)
            if not np.array_equal(r["bases"], np.stack([bases[s] for s in STATIONS])):
                raise ValueError("Robot placement changed. Repeat the comparison.")
            proposed, plan = make_plan(r,ctx,data["profile"],data["motion"])
            if set(proposed) != selected or not self._painting_area_editable():
                raise ValueError("Incomplete assignment or changed scene")
            if self.painting_area_assignments and QMessageBox.question(
                    self, "Replace assignments", "Replace existing manual and shared assignments with this proposal?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            self._f6_plan = plan if plan["patches"] else None
            self.painting_area_assignments = proposed
            self.stage_completed[STAGE_SURFACE_IDENTIFICATION] = False
            self._atx_handoff = self._confirmed_x_export_state = None
            self._side_optimization_handoff = self._manual_atx_mesh = None
            self._invalidate_replay_assignment()
            self._save_painting_areas()
            self._refresh_patch_progress()
            self._refresh_workflow_ui()
            self._show_surface_identification_summary()
        except Exception as exc:
            QMessageBox.warning(self, "Three-robot assessment", str(exc))

    def _assign_selected_painting_area(self, robot):
        import copy
        previous=copy.deepcopy(self.painting_area_assignments)
        super()._assign_selected_painting_area(robot)
        if previous!=self.painting_area_assignments:
            self._invalidate_replay_assignment()

    def _complete_unassigned_painting_areas(self):
        changed=super()._complete_unassigned_painting_areas()
        if changed:self._invalidate_replay_assignment()
        return changed

    def _invalidate_replay_assignment(self):
        panel=getattr(self,"replay_panel",None)
        if panel is None:return
        panel.close_session()
        panel.attempted=False
        panel.set_status("Surface assignments changed. Regenerate ATX–AT4 and load fresh CSV files.","idle")
        panel.update_controls()

    def _open_world_robot_settings(self):
        import copy
        previous=copy.deepcopy(self.world_robot_settings["robots"])
        super()._open_world_robot_settings()
        if previous!=self.world_robot_settings["robots"]:
            self.replay_panel.close_session()
            self._atx_handoff=None
            self._confirmed_x_export_state=None
            self._side_optimization_handoff=None
            self._refresh_workflow_ui()
            self.status_bar.showMessage("Robot installation changed. Rerun ATX–AT4 before replay.",15000)

    def _checked_replay_snapshot(self):
        from core.aubo_preview import load_model
        from core.aubo_cell_collision import replay_wall_proposal
        from ui.world_robot_settings import save_world_robot_settings
        workspace,settings,product=self._replay_snapshot()
        model,mesh_path=load_model(workspace)
        import copy
        settings=copy.deepcopy(settings)
        proposal=replay_wall_proposal(model,mesh_path,settings,product)
        if proposal is None:
            return workspace,settings,product
        updated,reason,gap=proposal
        old=settings["robots"]["robot1"]["position"][1]
        new=updated["robots"]["robot1"]["position"][1]
        cad="Current CAD pose screened." if product is not None else "No CAD loaded."
        message=(f"Robot 1 {reason}.\n\nSave Robot 1 simulation base Y from {old:.6f} to {new:.6f} m? "
                 f"Parked wall clearance including padding: {gap*1000:.1f} mm. "
                 f"Other robots and conveyor stay fixed. {cad}\n\n"
                 "This changes the shared installation. Confirm the mounting location before use. "
                 "Regenerate ATX–AT5 and CSV files. Motion is unverified.")
        if QMessageBox.question(self,"Robot 1 wall conflict",message,
                                QMessageBox.Yes|QMessageBox.No,QMessageBox.No)!=QMessageBox.Yes:
            raise RuntimeError(f"Robot 1 {reason}. Installation unchanged.")
        if self._operation_running or self.world_robot_settings!=settings:
            raise RuntimeError("Station changed during review. Restart replay.")
        save_world_robot_settings(self.world_robot_settings_path,updated)
        self.world_robot_settings=updated
        self._atx_handoff=None
        self._confirmed_x_export_state=None
        self._side_optimization_handoff=None
        self._refresh_selected_robot_pose_display()
        self._refresh_workflow_ui()
        return workspace,updated,product

    def _replay_snapshot(self):
        if self._operation_running:
            raise RuntimeError("Wait for the current analysis to finish, then start simulation.")
        product=None
        if self.current_mesh is not None and self._source_unit_ready():
            vertices=np.asarray(self.current_mesh.vertices,float)*MM_PER_UNIT[self.coordinate_unit]/1000.
            product=(vertices,np.asarray(self.current_mesh.faces,int).copy(),self._product_world_transform_m())
        return WORKSPACE,self.world_robot_settings,product

    def _workspace_tab_changed(self,index):
        if (self.workspace_tabs.widget(index) is self.replay_panel and
                not self.replay_panel.attempted and not self._operation_running and not getattr(self,"_closing",False)):
            # Start only at first selection, not at application construction.
            QTimer.singleShot(0,self._start_visible_replay)

    def _start_visible_replay(self):
        if (not getattr(self,"_closing",False) and self.workspace_tabs.currentWidget() is self.replay_panel and
                not self.replay_panel.attempted and not self._operation_running):
            self.replay_panel.start()

    def open_csv_simulation(self):
        self.workspace_tabs.setCurrentWidget(self.replay_panel)
        if not self._closing and self.replay_panel.process is None:
            self.replay_panel.start()

    def open_robot_preview(self):
        if self._operation_running:
            return
        try:
            product = None
            if self.current_mesh is not None and self._source_unit_ready():
                vertices=np.asarray(self.current_mesh.vertices,float)*MM_PER_UNIT[self.coordinate_unit]/1000.
                t=self._get_selected_robot_product_transform()
                vertices=vertices@t[:3,:3].T+t[:3,3]
                product=(vertices,np.asarray(self.current_mesh.faces,int).copy())
            dialog=AuboRobotDialog(WORKSPACE,self,product,self.selected_robot)
            dialog.exec()
            from core.aubo_atx import identity
            if getattr(self,"_aubo_atx_model_sha",None) and self._aubo_atx_model_sha!=identity()[1]:
                self._atx_handoff=None
                self._confirmed_x_export_state=None
                self._side_optimization_handoff=None
                self._refresh_workflow_ui()
                self.status_bar.showMessage("AUBO TCP changed. Run ATX again before reusing waypoints.",15000)
            self._trajectory_runtime_ready=False
            self.runtime_readiness_label.setText("AUBO TCP preview closed · recheck after any changes\n"+REASON)
        except Exception as exc:
            QMessageBox.warning(self,"AUBO robot / TCP",str(exc))

    def _gate(self):
        # The original analysis implementations and callbacks remain in place;
        # only this new AUBO window prevents entry into the legacy runtime.
        # The nominal standard waypoint preview and its report are now
        # geometry-only and safe for six-axis AUBO. Leave their enabled state
        # under MainWindow's normal CAD/workflow gate, even during startup.
        button=getattr(self,"standard_waypoints_button",None)
        if button is not None:
            button.setToolTip("Generate all nominal surface targets; no MoveIt or IK required. Run ATX separately for AUBO validation.")
        # Continue blocking the legacy seven-axis analysis runtime.
        button=getattr(self,"analyse_trajectory_button",None)
        if button is not None:
            button.setEnabled(False)
            button.setToolTip(REASON)
        if getattr(self,"_simulation_starting",False):
            for name in ("analyse_trajectory_2_button","analyse_trajectory_3_button",
                         "analyse_trajectory_4_button","analyse_trajectory_5_button","runtime_retry_button"):
                button=getattr(self,name,None)
                if button is not None:
                    button.setEnabled(False)

        # Keep the normal geometry/manual-group ATX gate. Operators may select
        # surfaces during startup; the actual worker is deferred until ready.
        button=getattr(self,"atx_button",None)
        if button is not None:
            button.setToolTip("Select ATX surfaces / groups now. Analysis waits for the verified AUBO MoveIt session.")

    def _refresh_workflow_ui(self):
        super()._refresh_workflow_ui()
        self._gate()

    def _refresh_analysis_buttons(self):
        super()._refresh_analysis_buttons()
        self._gate()

    def _blocked(self,*args,**kwargs):
        QMessageBox.information(self,"AUBO integration",REASON)
        return False

    # Inherit the new geometry-only generator and report. The optional
    # legacy route-candidate worker must never start on AUBO; use ATX instead.
    _start_standard_checked_candidates = _blocked
    def _analyse_interactive_trajectory(self, *, fixed_x=False, **kwargs):
        if not fixed_x:
            return self._blocked()
        from core.confirmed_world_x import FIELD
        records=getattr(self.viewer,"_interactive_spray_records",[])
        if not records or not all(FIELD in r for r in records):
            QMessageBox.warning(self,"AUBO AT2 / AT3","Apply ATX groups and finish the spray path first.")
            return
        try:
            from core.aubo_atx import identity,validate_profile
            validate_profile(self.sprayer_profile)
            if getattr(self,"_aubo_atx_model_sha",None) not in (None,identity()[1]):
                raise ValueError("AUBO model/TCP changed; rerun ATX.")
        except Exception as exc:
            QMessageBox.warning(self,"AUBO AT2 / AT3",str(exc));return
        return super()._analyse_interactive_trajectory(fixed_x=True,**kwargs)

    def _export_confirmed_x_jobs(self, *, offer_revalidation=True):
        # Never reach the legacy controller-ready .plan.json exporter.
        state=getattr(self,"_confirmed_x_export_state",None)
        if state and state["mesh"] is self.current_mesh and state["snapshot"]==self._confirmed_x_snapshot():
            return self._analyse_trajectory_4()
        if offer_revalidation:
            return self._analyse_fixed_x_trajectory(export_after=True)
        return False

    def _aubo_recovery_requested(self,mode):
        # Robot1's legacy GUI queues the ATX worker for its old readiness
        # monitor. Start that exact worker; the AUBO adapter itself performs
        # all real live model, domain and scene checks before any scan.
        if mode=="at5":
            # The exact AUBO worker performs its own graph and model verification.
            return self._at5_runtime_finished({"trajectory_ready":True,"trajectory_reason":"AUBO worker will verify model and scene"})
        if mode in ("fixed_x","fixed_x_export"):
            QMessageBox.information(self,"AUBO simulation","Start the AUBO MoveIt simulation and click CHECK, then retry.")
            return
        if mode != "pose_x":
            self._blocked()
            return
        if self._atx_pending_worker is None:
            return
        if self._trajectory_runtime_ready and self._supervisor_ready and not self._simulation_starting:
            return self._atx_runtime_finished({
                "trajectory_ready":True,
                "trajectory_reason":"App-owned AUBO simulation verified on local domain 85."})
        self._atx_progress.stage.setText("Waiting for dedicated AUBO MoveIt…")
        self._atx_progress.update_progress("[MOVEIT] ATX queued; no analysis starts until the app-owned simulation is verified.")
        if not self._simulation_starting:
            if self._supervisor_ready:
                self._run_moveit_check()
            else:
                self._start_supervisor()

    def _finish_pending_atx(self, ready, reason):
        if getattr(self,"_atx_pending_worker",None) is not None:
            self._atx_runtime_finished({"trajectory_ready":ready,"trajectory_reason":reason})

    def _atx_completed(self,result):
        self._aubo_atx_model_sha=result[0].get("robot_model_sha256")
        return super()._atx_completed(result)

    def _validate_atx_handoff(self,handoff):
        from core.aubo_atx import identity
        if getattr(self,"_aubo_atx_model_sha",None)!=identity()[1]:
            self._atx_handoff=None
            raise ValueError("AUBO TCP or model changed; rerun ATX.")
        return super()._validate_atx_handoff(handoff)

    def _export_analysis_route_csv(self, *args, **kwargs):
        from core.confirmed_world_x import FIELD
        records=getattr(self.viewer,"_interactive_spray_records",[])
        if records and all(FIELD in r for r in records) and not self._operation_running:
            return self._export_confirmed_x_jobs(**kwargs)
        return self._export_current_route_csv("Geometric route only; run ATX–AT4 for compensated export.")

    def _ros_process(self, process, command):
        # Do not leak the GUI virtualenv into ROS. The current source
        # package takes precedence over any stale installed Python copy.
        env=QProcessEnvironment.systemEnvironment()
        for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","CONDA_PREFIX"):
            env.remove(key)
        env.insert("PYTHONNOUSERSITE","1")
        process.setProcessEnvironment(env)
        setup=("source /opt/ros/humble/setup.bash && source "+
               shlex.quote(str(WORKSPACE/"install/setup.bash"))+
               " && export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1"+
               " && export PYTHONPATH="+shlex.quote(str(WORKSPACE/"src/auboi5_painting_moveit"))+
               ':"${PYTHONPATH:-}" && exec ')
        process.start("/bin/bash",["-c",setup+command])

    def _start_supervisor(self):
        if self._closing or self._supervisor.state()!=QProcess.ProcessState.NotRunning:
            return
        self._simulation_starting=True
        self._supervisor_ready=False
        self._supervisor_lines=""
        self._supervisor_tail=""
        self._trajectory_runtime_ready=False
        self.runtime_readiness_label.setText("Starting dedicated AUBO MoveIt automatically…")
        self._refresh_workflow_ui()
        self._ros_process(self._supervisor,shlex.join(
            ["/usr/bin/python3","-u",str(WORKSPACE/"reachability/Aubo_Simulation.py"),
             "--supervise",str(os.getpid())]))

    def _supervisor_output(self):
        output=bytes(self._supervisor.readAllStandardOutput()).decode("utf-8","replace")
        self._supervisor_tail=(self._supervisor_tail+output)[-4000:]
        if output and not self._closing:
            self.runtime_readiness_label.setToolTip(self._supervisor_tail)
        lines=(self._supervisor_lines+output).split("\n")
        self._supervisor_lines=lines.pop()
        for line in lines:
            if (line == "AUBO_SUPERVISOR_READY OWNED" and not self._closing
                    and self._supervisor.state()!=QProcess.ProcessState.NotRunning):
                self._supervisor_ready=True
                self._run_moveit_check()
            elif line.startswith("[AUBO]") and not self._closing:
                if self._simulation_starting:
                    self.status_bar.showMessage(line,10000)
                if getattr(self,"_atx_pending_worker",None) is not None:
                    self._atx_progress.update_progress(line)

    def _supervisor_error(self,_):
        if self._closing:return
        if self._supervisor.state()==QProcess.ProcessState.NotRunning:
            self._supervisor_finished(-1,None)

    def _supervisor_finished(self,code,_):
        self._supervisor_output()
        self._supervisor_ready=False
        self._simulation_starting=False
        self._trajectory_runtime_ready=False
        if self._closing:return
        # Do not leave an old check process running into a new session.
        if self._check.state()!=QProcess.ProcessState.NotRunning:
            self._check.kill()
            self._check.waitForFinished(1000)
        self._refresh_workflow_ui()
        detail=self._supervisor_tail.strip() or f"Exit code {code}"
        self.runtime_readiness_label.setText("AUBO MoveIt stopped or startup failed · START / CHECK")
        self.runtime_readiness_label.setToolTip(detail)
        self.status_bar.showMessage(detail.splitlines()[-1],20000)
        self._finish_pending_atx(False,detail)
        self._check_popup=False

    def check_moveit(self):
        if self._closing or self._operation_running or self._simulation_starting:
            return
        self._check_popup=True
        if not self._supervisor_ready:
            self._start_supervisor()
        else:
            self._run_moveit_check()

    def _run_moveit_check(self):
        if self._closing or not self._supervisor_ready or self._check.state()!=QProcess.ProcessState.NotRunning:
            return
        self._simulation_starting=True
        self._trajectory_runtime_ready=False
        self._check_tail=""
        self.runtime_readiness_label.setText("Checking AUBO MoveIt on local domain 85…")
        self._refresh_workflow_ui()
        # Match the source launch and model; a stale installed checker must
        # not keep the UI waiting after a pull.
        self._ros_process(self._check,shlex.join([
            "timeout","60s","/usr/bin/python3","-u",
            str(WORKSPACE/"src/auboi5_painting_moveit/scripts/check_simulation.py"),
            "--require-sprayer"]))

    def _check_output(self):
        output=bytes(self._check.readAllStandardOutput()).decode("utf-8","replace")
        self._check_tail=(self._check_tail+output)[-4000:]
        if self._closing or not output:
            return
        self.runtime_readiness_label.setToolTip(self._check_tail)
        self.status_bar.showMessage(output.strip().splitlines()[-1] if output.strip() else "Checking AUBO MoveIt…",10000)
        if getattr(self,"_atx_pending_worker",None) is not None:
            self._atx_progress.update_progress(output.strip())

    def _check_error(self,_):
        if self._closing:return
        if self._check.state()==QProcess.ProcessState.NotRunning:
            self._check_finished(-1,None)

    def _check_finished(self,code,_):
        self._check_output()
        result=self._check_tail
        self._simulation_starting=False
        self._trajectory_runtime_ready=(code==0 and self._supervisor_ready)
        if self._closing:return
        self._refresh_workflow_ui()
        self.runtime_readiness_label.setText(
            ("AUBO simulation READY · owned by app" if self._trajectory_runtime_ready else
             "AUBO simulation check FAILED · START / CHECK")+"\n"+REASON)
        self.runtime_readiness_label.setToolTip(result[-4000:])
        if self._trajectory_runtime_ready:
            self.status_bar.showMessage("AUBO MOVEIT READY",10000)
            self._finish_pending_atx(True,"App-owned simulation verified; beginning ATX.")
        else:
            detail=result.strip() or f"MoveIt readiness check exited with code {code}."
            self.status_bar.showMessage(detail.splitlines()[-1],20000)
            self._finish_pending_atx(False,detail)
        if self._check_popup:
            QMessageBox.information(self,"AUBO MoveIt check",result[-4000:] or f"Exit code {code}")
        self._check_popup=False

    def _shutdown_simulation(self):
        self._closing=True
        replay=getattr(self,"replay_panel",None)
        if replay is not None:
            replay.close_session()
        if self._check.state()!=QProcess.ProcessState.NotRunning:
            self._check.terminate()
            if not self._check.waitForFinished(1500):
                self._check.kill()
                self._check.waitForFinished(1000)
        if self._supervisor.state()!=QProcess.ProcessState.NotRunning:
            # The supervisor catches SIGTERM, cleans up its private ROS launch,
            # and exits. Never kill it first, which could orphan MoveIt.
            self._supervisor.terminate()
            self._supervisor.waitForFinished(26000)

    def closeEvent(self,event):
        self._closing=True
        # Existing cancellation and scene-restoration logic must run before
        # shutting down the planner the active worker may still be using.
        stop=getattr(self,"_reachability_stop_event",None)
        if stop is not None:stop.set()
        super().closeEvent(event)
        if event.isAccepted():
            self._shutdown_simulation()
        else:
            self._closing=False


def main():
    os.environ["AUBO_PAINTING_MODE"]="1"
    os.environ["AUBO_MANAGED_SIMULATION"]="1"
    # Both the Humble RViz Qt5 process and this Qt6 host must use X11.
    # On a Wayland desktop with XWayland, DISPLAY allows the xcb backend.
    # An explicitly selected Qt platform is respected and diagnosed in replay.
    if sys.platform.startswith("linux") and os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM","xcb")
    app=QApplication(sys.argv)
    app.setApplicationName("AUBO i5 Painting Control System")
    fonts=load_local_fonts(PROJECT_ROOT)
    apply_hud_style(app,fonts)
    window=AuboWindow(project_root=PROJECT_ROOT,fonts=fonts)
    app.aboutToQuit.connect(window._shutdown_simulation)
    window.show()
    return app.exec()


if __name__=="__main__":
    sys.exit(main())

