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
        area=result["represented_area_mm2"]/max(result["selected_area_mm2"],1e-12)*100.
        samples=result.get("coverage_sample_count",n)
        reduction=100*(1-n/max(1,samples))
        stats=QLabel(f"{samples:,} coverage samples → {n:,} waypoints ({reduction:.1f}% fewer) · "
                     f"{result['represented_face_count']:,}/{result['selected_face_count']:,} selected CAD faces · "
                     f"{area:.2f}% nominal target area represented · 90° incidence\n"
                     f"{result['standoff_mm']:.3f} mm spray distance · Ø{result['footprint_mm']:.2f} mm footprint · "
                     f"{result.get('overlap_percent',0):g}% overlap · {result['pitch_mm']:.2f} mm nominal pitch")
        special=result.get("special_paths",[])
        nominal_holes=any(r.get("geometry_only") for r in special)
        if special:
            if not nominal_holes:
                stats.setText(f"{samples:,} CAD coverage samples · {n:,} sparse controls · "
                              f"{result['sampled_coverage_percent']:.2f}% combined sampled/design coverage\n"
                              f"{result['standoff_mm']:.3f} mm spray distance · Ø{result['footprint_mm']:.2f} mm footprint · "
                              f"{result['overlap_percent']:g}% overlap")
            else:
                stats.setText(f"{n:,} sparse controls · Hole coverage not evaluated\n"
                              f"{result['standoff_mm']:.3f} mm nominal spray distance · Ø{result['footprint_mm']:.2f} mm footprint")
            for route in special:
                coverage=("Full gun CAD clearance checked — coating coverage not evaluated" if route.get("geometry_only") else
                          f"{route['coverage_percent']:.2f}% sampled CAD coverage ({route['uncovered_samples']:,} uncovered)")
                if route["kind"]=="flange":
                    desc=f"Circular Flange {route['surface_id']}: {route['face_passes']} front-face rings"
                elif route["kind"]=="flange_side":
                    desc=f"Flange Side Surface {route['surface_id']}: {route['side_passes']} rim rings"
                elif route["kind"]=="visible_side":
                    from core.visible_side_conveyor import vertical_summary
                    if route.get("reciprocating"):
                        desc=f"Visible Side Surface {route['surface_ids']}: {route.get('vertical_strokes', 0)} alternating up/down CAD passes · continuous surface-following turns · {route.get('sampled_coverage_percent', 0):.2f}% sampled visible-side coverage"
                    else:
                        desc=f"Visible Side Surface {route['surface_ids']}: {route['vertical_strokes']} vertical passes · {len(route['shared_transitions'])} checked dual-surface transitions"
                        desc+=" · "+vertical_summary(route)
                    if route.get("conveyor_config"):
                        desc+=" · "+route["conveyor_status"]
                        if route.get("conveyor_ready"):
                            pitch=route["conveyor_actual_start_spacing_mm"]
                            if len(pitch):desc+=f" · {np.min(pitch):.2f}–{np.max(pitch):.2f} mm conveyor travel between starts"
                            desc+=f" · {route['conveyor_clock_s'][-1]:.2f}s · maximum X drift {np.max(abs(route['conveyor_drift_mm'])):.2f} mm"
                            if not route["conveyor_entry_is_left"]:desc+=" · Conveyor entry is screen-right; left edge retained as alignment reference."
                        elif route.get("conveyor_partial"):desc+=" · Independently timed fragments; no connected motion."
                        else:desc+=" · ATX reference preview only; no moving feasibility."
                    if route.get("preview_only"):desc+=" · "+route["generation_warning"]
                else:
                    desc=f"Hole {route['surface_id']}: selected viewing-side entrance · {route['depth_mm']:g} mm depth, verified orbit Ø{route['diameter_mm']:.2f} mm (radius {route['radius_mm']:.2f} mm), {route['tilt_from_bore_axis_deg']:g}° from bore axis, toward inner wall, 10 mm in / up to 50 mm out"
                if route.get("geometry_only") and route["entrance_depth_available_mm"]<route["depth_mm"]:
                    desc+=" · requested depth exceeds fitted bore length"
                stats.setText(stats.text()+"\n"+desc+" · "+coverage)
        adjusted=int(result.get("gun_standoff_adjusted",result.get("side_standoff_adjusted",0)))
        removed=int(result.get("gun_collision_removed",result.get("side_collision_removed",0)))
        if adjusted or removed:
            stats.setText(stats.text()+f"\nFull sprayer-body clearance: {adjusted:,} waypoints retracted in 10 mm steps (maximum +100 mm); {removed:,} unrecoverable waypoints removed.")
        ray_removed=int(result.get("spray_ray_removed",0))
        if ray_removed:
            stats.setText(stats.text()+f"\nSpray-axis arrow obstruction: {ray_removed:,} waypoints removed because another CAD surface blocked the arrow before its intended target.")
        if result.get("circle_paths"):
            stats.setText(stats.text()+f"\n{len(result['circle_paths'])} circular guide(s) · "
                f"{result['circle_control_count']} sparse circle controls · {result['footprint_control_count']} residual footprint controls")
        connected=result.get("side_connected_path")
        if connected is not None:
            if "nozzle_mm" in connected:
                status = ("continuous preview" if connected["sampled_cad_valid"] else "connections require review")
                if connected["sampled_swept_coverage_percent"]<99.999:status+=" · partial coverage"
                stats.setText(stats.text()+f"\nARSP ({status}): {connected['region_count']} regions · {connected['original_target_count']} original targets → "
                    f"{len(connected['control_rows'])} preview keypoints · {connected['stroke_count']} broad strokes · "
                    f"{connected['path_length_mm']:.1f} mm · {connected['estimated_time_s']:.2f}s nominal · "
                    f"World X drift ≤ {connected['max_world_x_drift_mm']:.1f} mm\n"
                    f"{int((~connected['sample_valid']).sum())} invalid CAD samples · {len(connected['break_before'])} unresolved connections · "
                    f"{len(connected['omitted_strokes'])} withheld strokes · "
                    f"{connected['original_targets_covered']}/{connected['original_target_count']} original targets covered · "
                    f"{connected['sampled_swept_coverage_percent']:.2f}% sampled swept coverage · "
                    + ("nominal stroke spacing within pitch" if connected["nominal_overlap_ok"] else
                       "nominal stroke spacing exceeds pitch"))
            else:
                stats.setText(stats.text()+"\nSide Surface: "+connected["message"])
        pattern=result.get("standard_side_pattern")
        final_pattern=pattern is not None and "nozzle_mm" in pattern
        if final_pattern:
            display_coverage=pattern["sampled_swept_coverage_percent"]
            if not pattern["all_selected_witnesses_covered"]:display_coverage=min(99.99,display_coverage)
            if pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
                cv=pattern.get("relative_dose_cv_percent")
                cv_text=f"{cv:.2f}%" if cv is not None else "unavailable"
                stats.setText(stats.text()+f"\n{'F — AUTO SIDE' if pattern['mode']=='auto_side' else 'E — Circular powder' if pattern['mode']=='powder_sync' else 'D1 — Fixed-pose vertical sweep' if pattern['mode']=='robot_sync' else 'C — Adaptive conveyor-synchronized'}: {pattern['stroke_count']} strokes · "
                    f"{pattern['station_x_span_mm']:.3f} mm station X span · {pattern['pass_time_s']:.2f}s passage · "
                    f"{pattern['peak_tcp_speed_mm_s']:.1f} mm/s peak TCP · {pattern['path_length_mm']:.1f} mm TCP travel\n"
                    f"{display_coverage:.2f}% sampled moving coverage · {pattern['uncovered_witness_count']:,} uncovered · "
                    f"{pattern['spray_time_s']:.2f}s spray-on · relative geometric dose CV {cv_text} (not film thickness).")
            else:
                stats.setText(stats.text()+f"\nStandard {pattern['mode']} cycle: {pattern['stroke_count']} equal strokes · "
                f"{pattern['vertical_extent_mm']:.1f} mm target height · {pattern['station_x_span_mm']:.1f} mm station X span · "
                f"{pattern['cycle_time_s']:.2f}s/repeat · {pattern['painting_speed_mm_s']:.1f} mm/s nozzle · "
                f"{pattern['conveyor_mm_s']:.1f} mm/s conveyor · {pattern['cycle_travel_mm']:.1f} mm conveyor travel/cycle\n"
                f"{display_coverage:.2f}% sampled moving coverage · "
                f"{pattern['uncovered_witness_count']:,} uncovered witnesses · "
                f"{pattern['mechanical_invalid_count']} sampled gun-clearance failures · "
                f"entry phase {pattern['entry_phase_s']:.2f}s (identical phase-locked products only)")
            coverage_text=("ALL sampled witnesses covered" if pattern["all_selected_witnesses_covered"]
                           else "PARTIAL — uncovered selected witnesses remain")
            if pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
                stats.setText(stats.text()+f"\n{coverage_text} · {pattern['selected_pose_field']} · "
                    f"{pattern['pose_candidates_checked']} CAD candidates · {pattern['station_depth_range_mm']:.1f} mm depth movement")
            else:
                stats.setText(stats.text()+f"\n{pattern['pass_time_s']:.2f}s checked passage · "
                    f"{pattern['complete_cycles']} complete + {pattern['partial_cycles']} partial repeats "
                    f"({pattern['cycle_equivalents']:.2f} cycle equivalents) · "
                    f"{pattern['spray_active_cycles']} spray-active cycles · {coverage_text}\n"
                    f"Nozzle field: {pattern['selected_pose_field']} · {pattern['pose_candidates_checked']} checked candidates · "
                    f"{pattern['station_depth_range_mm']:.1f} mm in/out movement")
            distance_range=pattern["spray_distance_range_mm"]
            if distance_range is not None:
                stats.setText(stats.text()+f" · centre-ray distance {distance_range[0]:.1f}–{distance_range[1]:.1f} mm")
            if not pattern["sampled_gun_clearance_passed"]:
                stats.setText(stats.text()+" · CLEARANCE FAILED — do not execute")
            if pattern["nominal_recurrence_ok"] is False:
                stats.setText(stats.text()+(" · actual longitudinal pitch exceeds nominal; inspect coverage" if pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side") else " · nominal recurrence exceeds configured speed bound"))
        elif pattern is not None:
            stats.setText(stats.text()+"\nStandard cycle unavailable: "+pattern["message"])
        stats.setWordWrap(True);layout.addWidget(stats)
        note=QLabel("Every selected surface coverage witness is retained. "
                    "Circular surfaces use ATX-style guides and sparse controls; their coverage is the swept spray footprint along the guide. "
                    "Uncovered regions use individual footprint controls. Sprayer-body clearance and first-hit spray-ray visibility are checked for generated controls; IK and robot-arm feasibility are not checked. This is not an executable route.")
        aubo=bool(getattr(parent,"aubo_simulation",False))
        if special:
            note.setText("Special guides use sampled full-gun CAD collision checks, including non-painting hole motions. "
                         "Coverage is sampled geometry, not a film-thickness or robot safety certificate. Side coverage counts only the frozen camera-visible selected surface area. "
                         "Cyan = painting; amber = spray-off. ATX uses these same exact guides. AT2/AT4 motion validation is separate.")
        if nominal_holes:
            note.setText("Hole guides use full-gun CAD clearance checks along insertion, orbit and withdrawal; coating coverage and robot-arm motion are not certified. "
                         "Other special guides retain their sampled CAD checks. Cyan = painting; amber = spray-off. Not executable.")
        elif not special and aubo:
            note.setText(note.text()+" Close this preview and run Analyse Trajectory X for six-axis AUBO validation.")
        if connected is not None:
            note.setText("Regional Sweep: original surface targets are retained; broad curves replace scattered TCP destinations. "
                         "Cyan = painting; amber = sampled CAD-clear spray-off motion; red = invalid connection; "
                         "gaps = no verified transfer. Green arrows = motion direction; cyan arrows = spray direction. "
                         "Timing and swept coverage are estimates; "
                         "IK, swept-volume safety and joint dynamics are not certified.")
        if final_pattern:
            note.setText("Fixed station pattern: gold = regular proposed strokes; amber = spray-off turns. "
                         "Green arrows show motion; cyan arrows show nozzle aim. Enable Repeated spray passes and Coverage map to inspect the entire product passage. "
                         "IK, walls, other robots, hooks, continuous collision and dynamics still require validation. Not executable.")
        if final_pattern and pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
            note.setText(("F AUTO SIDE: continuous powder spray. Run Analyse Trajectory X with F to validate AT2 and AT4. " if pattern["mode"]=="auto_side" else "D1: fixed XY and tool orientation, continuous spray. Geometry preview only. Full joint branch and sampled collision checks require ATX. " if pattern["mode"] in ("robot_sync","powder_sync","auto_side") else "C: bounded conveyor-axis tracking, local-height smooth strokes and adaptive depth. ")+
                         "Coverage map uses all selected visible CAD witnesses; relative dose is only an uncalibrated geometric proxy. "
                         "Product-frame spray path shows the actual relative path. Non-periodic preview; no robot execution authority.")
        if result["degenerate_face_count"]:
            note.setText(note.text()+f" {result['degenerate_face_count']} zero-area triangles have no defined spray normal.")
        self.powder_map=bool(final_pattern and pattern.get("powder_deposit") is not None)
        if self.powder_map:
            area=pattern["powder_deposit"]["areas"]
            note.setText(f"Estimated relative powder deposition on visible samples · Red: none {area[0]:.1f}% · "
                         f"Orange: below 80% of mean {area[1]:.1f}% · Green: 80–120% {area[2]:.1f}% · "
                         f"Blue: above 120% {area[3]:.1f}%. Gaussian cone, no electric field or thickness calibration. "
                         "ATX moving-scene verification required.")
        if pattern and pattern.get("powder_study"):
            button=QPushButton("E · Vertical reach and powder coverage")
            button.clicked.connect(lambda: self._study(pattern["powder_study"]))
            layout.addWidget(button)
        note.setWordWrap(True);layout.addWidget(note)
        controls=QHBoxLayout()
        self.tcp=QCheckBox("Nozzle waypoints");self.tcp.setChecked(True)
        self.targets=QCheckBox("Surface impact points");self.targets.setChecked(not final_pattern)
        self.rays=QCheckBox("Nozzle direction arrows");self.rays.setChecked(True)
        self.footprints=QCheckBox("Nominal footprint rings");self.footprints.setChecked(False)
        self.witnesses=QCheckBox("Coverage map" if final_pattern else "All coverage samples");self.witnesses.setChecked(False)
        self.repeats=QCheckBox("Product-frame spray path" if final_pattern and pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side") else "Repeated spray passes");self.repeats.setVisible(final_pattern);self.repeats.setChecked(False)
        self.circles=QCheckBox("Trajectory guides");self.circles.setChecked(True)
        self.circles.setVisible(bool(final_pattern or result.get("circle_paths") or special or (connected and "nozzle_mm" in connected)))
        for checkbox in (self.tcp,self.targets,self.rays,self.footprints,self.witnesses,self.circles,self.repeats):controls.addWidget(checkbox)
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
        self.target_valid=np.asarray(result.get("target_valid",np.ones(n,bool)),bool)
        self.original_arrow_mask=np.ones(n,bool)
        display_tcp=self.nozzle
        if final_pattern:
            self.original_arrow_mask[pattern["source_indices"]]=False
            display_tcp=np.vstack((self.nozzle[self.original_arrow_mask],preview_world_points(pattern["nozzle_mm"][pattern["control_rows"]],product)))
        elif connected and "nozzle_mm" in connected:
            self.original_arrow_mask[connected["source_indices"]]=False
            display_tcp=np.vstack((self.nozzle[self.original_arrow_mask],
                preview_world_points(connected["nozzle_mm"][connected["control_rows"]],product)))
        self.actors={
            "tcp":self.plot.add_points(display_tcp,color="#ffda64",point_size=5,render_points_as_spheres=True,render=False) if len(display_tcp) else None,
            "targets":self.plot.add_points(self.impact[self.target_valid],color="#32dce2",point_size=4,render_points_as_spheres=True,render=False) if self.target_valid.any() else None}
        self.actors["uncovered"]=None
        if not final_pattern and connected and "unresolved_source_indices" in connected and len(connected["unresolved_source_indices"]):
            self.actors["uncovered"]=self.plot.add_points(self.impact[connected["unresolved_source_indices"]],
                color="#ff766e",point_size=7,render_points_as_spheres=True,render=False)
        if final_pattern and self.actors["targets"] is not None:self.actors["targets"].SetVisibility(False)
        self.circle_actors=[]
        for route in result.get("circle_paths",[]):
            xyz=preview_world_points(route["nozzle_mm"],product)
            if len(xyz)>=2:
                lines=np.r_[len(xyz),np.arange(len(xyz))]
                self.circle_actors.append(self.plot.add_mesh(pv.PolyData(xyz,lines=lines),
                    color="#24d5ee",line_width=2,render=False))
        for route in special:
            if final_pattern and route["kind"]=="visible_side":continue
            path_mm=route.get("nozzle_mm_reciprocating",route["nozzle_mm"])
            xyz=preview_world_points(path_mm,product)
            # Segment paint state belongs to the current phase: never color
            # the radial return or axial insertion as painting.
            active=np.asarray(route.get("spray_on_reciprocating",route["spray_on"]),bool)
            for painting,color in ((True,"#24d5ee"),(False,"#ffb85c")):
                edges=np.flatnonzero((active[1:]&active[:-1])==painting)
                edges=edges[~np.isin(edges+1,route.get("break_before",[]))]
                if len(edges):
                    lines=np.column_stack((np.full(len(edges),2),edges,edges+1)).ravel()
                    self.circle_actors.append(self.plot.add_mesh(pv.PolyData(xyz,lines=lines),
                        color=color,line_width=2,render=False))
            if route["kind"]=="visible_side" and route.get("continuous") and len(xyz)>2:
                # Distinguish path progression from nozzle-aim direction.
                delta=np.diff(xyz,axis=0)
                lengths=np.linalg.norm(delta,axis=1)
                valid=np.flatnonzero(lengths>1e-8)
                if len(valid):
                    stride=max(1,len(valid)//14)
                    chosen=valid[::stride]
                    centers=(xyz[chosen]+xyz[chosen+1])*.5
                    directions=delta[chosen]/lengths[chosen,None]
                    cloud=pv.PolyData(centers)
                    cloud["direction"]=directions
                    arrow=pv.Arrow(tip_length=.42,tip_radius=.16,shaft_radius=.045,
                                   tip_resolution=12,shaft_resolution=8,scale=1.)
                    glyphs=cloud.glyph(orient="direction",scale=False,factor=min(30.,max(10.,.45*float(result["standoff_mm"])))*.9,geom=arrow)
                    self.circle_actors.append(self.plot.add_mesh(glyphs,color="#f5c96a",
                        lighting=False,render=False))
        if final_pattern:
            xyz=preview_world_points(pattern["nozzle_mm"],product)
            for on,color in ((True,"#ffda64"),(False,"#ffb85c")):
                edges=np.flatnonzero(pattern["spray_on"][1:]==on)
                if len(edges):
                    lines=np.column_stack((np.full(len(edges),2),edges,edges+1)).ravel()
                    self.circle_actors.append(self.plot.add_mesh(pv.PolyData(xyz,lines=lines),color=color,line_width=4,render=False))
            delta=np.diff(xyz,axis=0);lengths=np.linalg.norm(delta,axis=1)
            edges=np.flatnonzero((lengths>1e-6)&pattern["spray_on"][1:])
            edges=edges[::max(1,len(edges)//24)]
            if len(edges):
                cloud=pv.PolyData((xyz[edges]+xyz[edges+1])/2)
                cloud["direction"]=delta[edges]/lengths[edges,None]
                self.circle_actors.append(self.plot.add_mesh(cloud.glyph(orient="direction",scale=False,factor=10.,geom=pv.Arrow()),
                    color="#69e6a6",lighting=False,render=False))
        elif connected and "nozzle_mm" in connected:
            xyz=preview_world_points(connected["nozzle_mm"],product)
            valid=np.asarray(connected["segment_valid"],bool)
            spray=np.asarray(connected["spray_on"],bool)
            painting=spray[1:]&spray[:-1]
            for mask,color in ((valid&painting,"#24d5ee"),(valid&~painting,"#ffb85c"),(~valid,"#ff766e")):
                edges=np.flatnonzero(mask)
                edges=edges[~np.isin(edges+1,connected["break_before"])]
                if len(edges):
                    lines=np.column_stack((np.full(len(edges),2),edges,edges+1)).ravel()
                    self.circle_actors.append(self.plot.add_mesh(pv.PolyData(xyz,lines=lines),
                        color=color,line_width=2,render=False))
            delta=np.diff(xyz,axis=0)
            lengths=np.linalg.norm(delta,axis=1)
            edges=np.flatnonzero((lengths>1e-6)&valid)
            edges=edges[::max(1,len(edges)//40)]
            if len(edges):
                cloud=pv.PolyData((xyz[edges]+xyz[edges+1])/2)
                cloud["direction"]=delta[edges]/lengths[edges,None]
                glyph=cloud.glyph(orient="direction",scale=False,factor=8.,geom=pv.Arrow())
                self.circle_actors.append(self.plot.add_mesh(glyph,color="#69e6a6",lighting=False,render=False))
        self.circles.toggled.connect(self._circles)
        self.ray_actors=[]
        self.spray_on=np.asarray(result.get("spray_on",np.ones(n,bool)),bool)
        self.nozzle_directions=-np.asarray(result["normal"])@np.asarray(product)[:3,:3].T
        self.arrow_length=min(30.,max(10.,.45*float(result["standoff_mm"])))
        self.connected_rays=None
        if final_pattern:
            rows=np.unique(np.r_[pattern["control_rows"],np.flatnonzero(pattern["spray_on"])[::max(1,int(np.sum(pattern["spray_on"]))//30)]])
            self.connected_rays=(preview_world_points(pattern["nozzle_mm"][rows],product),
                pattern["direction"][rows]@np.asarray(product)[:3,:3].T)
        elif connected and "nozzle_mm" in connected:
            # Show actual sweep orientations, not obsolete nominal TCP arrows.
            # Keep display density independent of validation resolution.
            rows=np.flatnonzero(connected["sample_valid"]&connected["spray_on"])
            rows=rows[::max(1,int(np.ceil(len(rows)/80)))]
            self.connected_rays=(preview_world_points(connected["nozzle_mm"][rows],product),
                connected["direction"][rows]@np.asarray(product)[:3,:3].T)
        self.footprint_actor=None
        self.witness_actor=None
        self.witness_points=preview_world_points(result.get("coverage_surface_mm",result["surface_mm"]),product)
        self.pattern_witness_status=None
        self.repeat_actors=[]
        self.repeat_pattern=pattern if final_pattern else None
        self.repeat_product=product
        if final_pattern:
            self.pattern_witness_status=np.full(len(self.witness_points),-1,dtype=np.int8)
            self.pattern_witness_status[pattern["coverage_witness_indices"]]=pattern["coverage_witness_passed"].astype(np.int8)
            self.witnesses.setToolTip("Green: covered side witnesses; red: uncovered side witnesses; grey: other painting methods.")
        if self.powder_map:
            self.witnesses.setText("Powder map")
            self.witnesses.setToolTip("Relative deposition per visible sample, normalized by area-weighted mean")
            self.pattern_witness_status[pattern["coverage_witness_indices"]]=pattern["powder_deposit"]["classes"]
        self.repeats.toggled.connect(self._repeated_passes)
        self.footprint_radius=result["footprint_mm"]/2
        self.footprint_normals=np.asarray(result["normal"])[self.target_valid]@np.asarray(product)[:3,:3].T
        self.footprints.toggled.connect(self._footprints)
        self.witnesses.setEnabled(bool(len(self.witness_points)))
        self.witnesses.toggled.connect(self._witnesses)
        self.tcp.toggled.connect(lambda checked:self._visible("tcp",checked))
        self.targets.toggled.connect(lambda checked:(self._visible("targets",checked),self._visible("uncovered",checked)))
        self.rays.toggled.connect(self._rays)
        self._rays(self.rays.isChecked())
        _apply_camera(self.plot,camera)
        self.plot.render()
        buttons=QHBoxLayout()
        buttons.addStretch()
        close=QPushButton("Close preview");close.clicked.connect(self.reject);buttons.addWidget(close)
        if allow_continue and not aubo and not special and connected is None:
            proceed=QPushButton("Generate checked route candidates")
            proceed.setToolTip("Separate geometry and robot checks may withhold unsafe candidates. The complete nominal preview remains unchanged.")
            proceed.clicked.connect(self.accept);buttons.addWidget(proceed)
        layout.addLayout(buttons)

    def _circles(self,checked):
        for actor in self.circle_actors:actor.SetVisibility(checked)
        self.plot.render()

    def _visible(self,key,checked):
        if self.actors[key] is not None:self.actors[key].SetVisibility(checked)
        self.plot.render()

    def _rays(self,checked):
        if checked and not self.ray_actors:
            # Glyph orientation comes from actual nozzle +Z, not a CAD hit.
            # Consequently even a nominal Hole orbit or a flange void has
            # arrows, without inventing surface impacts.
            arrow=pv.Arrow(tip_length=.30,tip_radius=.105,shaft_radius=.026,
                           tip_resolution=12,shaft_resolution=8,scale=1.)
            for active,color in ((True,"#42e8fa"),(False,"#ffb85c")):
                mask=(self.spray_on==active)&self.original_arrow_mask
                if not mask.any():continue
                cloud=pv.PolyData(self.nozzle[mask])
                cloud["direction"]=self.nozzle_directions[mask]
                glyphs=cloud.glyph(orient="direction",scale=False,factor=self.arrow_length,geom=arrow)
                self.ray_actors.append(self.plot.add_mesh(glyphs,color=color,
                    lighting=False,render=False))
            if self.connected_rays is not None:
                positions,directions=self.connected_rays
                if len(positions):
                    cloud=pv.PolyData(positions)
                    cloud["direction"]=directions
                    glyphs=cloud.glyph(orient="direction",scale=False,factor=.65*self.arrow_length,geom=arrow)
                    self.ray_actors.append(self.plot.add_mesh(glyphs,color="#42e8fa",lighting=False,render=False))
        for actor in self.ray_actors:actor.SetVisibility(checked)
        self.plot.render()

    def _repeated_passes(self,checked):
        if checked and not self.repeat_actors and self.repeat_pattern is not None:
            p=self.repeat_pattern
            xyz=preview_world_points(p["pass_product_local_mm"],self.repeat_product)
            gated=p["pass_spray_on"];index=p["pass_cycle_index"]
            edges=np.flatnonzero(gated[1:]&gated[:-1]&(index[1:]==index[:-1]))
            colors=("#79ecd2","#ffce60","#7eb7ff","#ed9dff","#ff997b","#9ae56a")
            for i in np.unique(index[edges]):
                rows=edges[index[edges]==i]
                lines=np.column_stack((np.full(len(rows),2),rows,rows+1)).ravel()
                self.repeat_actors.append(self.plot.add_mesh(pv.PolyData(xyz,lines=lines),
                    color=colors[int(i)%len(colors)],line_width=2,render=False))
        for actor in self.repeat_actors:actor.SetVisibility(checked)
        self.plot.render()

    def _study(self,study):
        from PySide6.QtWidgets import QTableWidget,QTableWidgetItem,QAbstractItemView
        from PySide6.QtGui import QColor
        dialog=QDialog(self)
        dialog.setWindowTitle("E · Sampled vertical strokes")
        dialog.resize(1080,540)
        layout=QVBoxLayout(dialog)
        layout.addWidget(QLabel("Green: whole IK branch within sampled limits · Red: no passing branch · Grey: untested. "
                                "X is the product start position. Collision checks follow in ATX."))
        table=QTableWidget(0,9)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setHorizontalHeaderLabels(["Setting","Start X m","Height mm","Strokes","Peak mm/s","Joint demand","Coverage","Dose CV","Result"])
        for row in study:
            for x,height,ratio in row["stations"] or [(None,row["stroke_mm"],None)]:
                index=table.rowCount()
                table.insertRow(index)
                values=[row["field"],"—" if x is None else f"{x:.4f}",f"{height:.1f}",str(row["strokes"]),
                        f'{row["peak"]:.1f}',"—" if ratio is None else f"{ratio:.1%}",
                        f'{row["coverage"]:.1f}%' if "coverage" in row else "—",
                        f'{row["cv"]:.1f}%' if "cv" in row else "—",
                        "IK failed" if x is not None and ratio is None and "coverage" in row else row["reason"]]
                for column,value in enumerate(values):
                    cell=QTableWidgetItem(value)
                    if column==5:
                        cell.setBackground(QColor("#777777" if x is None else "#bc4242" if ratio is None else "#237c53"))
                        cell.setForeground(QColor("white"))
                    table.setItem(index,column,cell)
        table.resizeColumnsToContents()
        layout.addWidget(table)
        dialog.exec()

    def _witnesses(self,checked):
        if checked and self.witness_actor is None:
            if self.pattern_witness_status is None:
                self.witness_actor=self.plot.add_points(self.witness_points,color="#79b4c9",point_size=2,render=False)
            else:
                pts=pv.PolyData(self.witness_points)
                pts["coverage_state"]=self.pattern_witness_status
                self.witness_actor=self.plot.add_mesh(pts,scalars="coverage_state",clim=[-1,3 if self.powder_map else 1],
                    cmap=(["#8090a0","#ff4141","#ffa726","#43dc91","#388bfa"] if self.powder_map
                          else ["#8090a0","#ff625e","#43dc91"]),show_scalar_bar=False,point_size=4,render_points_as_spheres=True,render=False)
        if self.witness_actor is not None:self.witness_actor.SetVisibility(checked)
        self.plot.render()

    def _footprints(self,checked):
        if checked and self.footprint_actor is None:
            n=self.footprint_normals
            if not len(n):return
            x=np.cross(n,np.eye(3)[np.argmin(abs(n),axis=1)])
            x/=np.linalg.norm(x,axis=1)[:,None]
            y=np.cross(n,x)
            count=24
            theta=np.arange(count)*2*np.pi/count
            ring=self.impact[self.target_valid,None,:]+self.footprint_radius*(x[:,None,:]*np.cos(theta)[None,:,None]
                    +y[:,None,:]*np.sin(theta)[None,:,None])
            rows=np.arange(len(n)*count).reshape(-1,count)
            lines=np.column_stack((np.full(len(n),count+1),rows,rows[:,0])).ravel()
            self.footprint_actor=self.plot.add_mesh(pv.PolyData(ring.reshape(-1,3),lines=lines),
                color="#31d4b4",opacity=.7,line_width=1,render=False)
        if self.footprint_actor is not None:self.footprint_actor.SetVisibility(checked)
        self.plot.render()

    def done(self,code):
        self.plot.close()
        super().done(code)
