"""Adapter from the shared Standard Waypoint cyclic preview to moving ATX poses.

Never materialize a cyclic preview as a legacy spray-on stroke. AT4 does
not yet support its explicit, time-dependent spray-off intervals.
"""
import numpy as np


def guide_from_preview(result, vertices, faces, labels, side_ids, view, cfg, profile, spacing, stop):
    from core.fast_paint_coverage import VTKSurface
    from core.side_adaptive_nozzle import periodic_quaternions
    pattern = result["standard_side_pattern"]
    patches = sorted(side_ids)
    base = dict(kind="visible_side", surface_id=patches[0], surface_ids=patches,
                cyclic_preview=True, continuous=False, conveyor_ready=False,
                conveyor_config=cfg, pattern=pattern)
    if "pass_clock_s" not in pattern:
        # Retain original nominal targets if the shared solver cannot propose
        # a cycle. They must not be reinterpreted as a legacy moving guide.
        idx = np.flatnonzero(np.isin(result["surface_ids"], patches))
        xyz = result["nozzle_mm"][idx]
        quat = result["quat_xyzw"][idx]
        from scipy.spatial.transform import Rotation
        aim = Rotation.from_quat(quat).as_matrix()[:, :, 2]
        return dict(base, nozzle_mm=xyz, direction=aim, quat_xyzw=quat,
                    impact_mm=result["surface_mm"][idx], impact_faces=result["face_ids"][idx],
                    spray_on=np.ones(len(idx), bool), control_indices=np.arange(len(idx)),
                    conveyor_clock_s=np.zeros(len(idx)), cad_knot_valid=np.zeros(len(idx), bool),
                    cad_segment_valid=np.zeros(max(0,len(idx)-1),bool),
                    phases=["unavailable"]*len(idx), conveyor_status=pattern["message"])
    xyz = pattern["pass_product_local_mm"]
    aim = pattern["pass_direction"]
    times = pattern["pass_clock_s"]
    # ATX stage 1 treats every cyclic waypoint as an active pose. The source
    # spray phases remain available in pattern diagnostics, but do not filter
    # or reorder the waypoint sequence sent to the independent ATX scan.
    pattern_active = np.asarray(pattern["pass_spray_on"], bool)
    # C preserves actual spray gating; all motion samples, including OFF,
    # still enter the independent ATX IK/collision scan. Historical repeating
    # patterns retain their existing report semantics.
    active = pattern_active.copy() if pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side") else np.ones(len(xyz), dtype=bool)
    valid = pattern["pass_mechanical_valid"]
    cycles = pattern["pass_cycle_index"]
    axis = np.asarray(cfg["axis"],float)
    z = np.asarray(view["vertical"],float)
    z = z-axis*(z@axis)
    z /= np.linalg.norm(z)
    # Preserve the exact preview tool roll, including rotation-minimizing
    # regional frames near vertical normals. Recomputing fixed vertical
    # roll here would silently change the C tool orientation.
    quat = (np.asarray(pattern["quat_xyzw"],float).copy() if pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side")
            else periodic_quaternions(aim,z))
    # Stage 1 sends every generated cyclic waypoint to ATX in its original
    # order. Do not thin, resample, or sort this sequence.
    idx = np.arange(len(xyz), dtype=int)
    # Only original spray-active samples are required to carry a verified
    # selected-face impact. Other cyclic samples are still passed to ATX as
    # poses, with no fabricated CAD face ownership; their motion is checked
    # independently of the spray state.
    impact = xyz.copy()
    hit_faces = np.full(len(xyz),-1,int)
    surface = VTKSurface(vertices,faces,profile,1.,solid_gun=True)
    labels = np.asarray(labels)
    visible_faces = set(np.asarray(result["coverage_face_ids"])[pattern["coverage_witness_indices"]])
    verified = pattern.get("pass_verified_hit", pattern_active)
    for i in idx[verified[idx]]:
        stop()
        hit = surface.first_hit(xyz[i],xyz[i]+aim[i]*(float(profile["standoff_mm"])+100.+max(.05,4*surface.tol)))
        if hit is None or int(hit[1]) not in visible_faces or labels[int(hit[1])] not in patches:
            raise ValueError("Cyclic ATX spray witness changed; regenerate.")
        impact[i],hit_faces[i] = hit
    return dict(base, continuous=True, nozzle_mm=xyz, direction=aim, quat_xyzw=quat,
                impact_mm=impact, impact_faces=hit_faces, spray_on=active, control_indices=idx,
                phases=[f"cycle_{int(c)+1}" for c in cycles], conveyor_clock_s=times,
                cad_knot_valid=valid, cad_segment_valid=valid[:-1]&valid[1:],
                conveyor_status="Cyclic ATX preview; independent moving IK/collision only.")


def metrics(guide):
    p = guide["pattern"]
    if "pass_time_s" not in p:
        return dict(length=None,time=None,window=None,speed=None,status=p["message"]+" · No cyclic motion job.")
    ds=np.linalg.norm(np.diff(p["pass_station_mm"],axis=0),axis=1)
    on=p["pass_spray_on"][:-1]&p["pass_spray_on"][1:]
    length=float(ds[on].sum())
    seconds=float(np.diff(p["pass_clock_s"])[on].sum())
    if p.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
        cv=p.get("relative_dose_cv_percent")
        cv_text=f"{cv:.2f}%" if cv is not None else "unavailable"
        return dict(length=length,time=seconds,window=p["pass_time_s"],speed=length/seconds if seconds>0 else None,
            status=(f"{p['mode'][0].upper() if p['mode']=='conveyor_sync' else ('F' if p['mode']=='auto_side' else 'E' if p['mode']=='powder_sync' else 'D')} conveyor-synchronized · {p['stroke_count']} strokes · "
                    f"{p['station_x_span_mm']:.3f} mm station X span · "
                    f"{p['sampled_swept_coverage_percent']:.2f}% sampled selected visible coverage; "
                    f"{p['uncovered_witness_count']:,} uncovered witnesses · "
                    f"relative geometric dose CV {cv_text} · "
                    f"Total TCP travel {ds.sum():.1f} mm; preview only, continuous motion and spray timing not certified."))
    return dict(length=length,time=seconds,window=p["pass_time_s"],speed=length/seconds if seconds>0 else None,
        status=(f"Adaptive {p['mode']} repeating zigzag · {p['complete_cycles']} full + {p['partial_cycles']} partial cycles "
                f"({p['spray_active_cycles']} spray-active) · {p['cycle_time_s']:.3f} s/cycle · "
                f"{p['cycle_travel_mm']:.2f} mm conveyor travel/cycle · "
                f"{p['sampled_swept_coverage_percent']:.2f}% sampled selected visible coverage; "
                f"{p['uncovered_witness_count']:,} uncovered witnesses · "
                f"{p['mechanical_invalid_count']:,} sampled gun-clearance failures. "
                f"Total TCP travel {ds.sum():.1f} mm; spray-off or boundary time {p['pass_time_s']-seconds:.3f} s. "
                "Preview only: AT2/AT4 explicit spray-phase and continuous robot validation still required."))


def select(catalogue,guide,poses,window):
    """Rank independent moving checks but never admit a cyclic motion job."""
    grid=np.asarray(catalogue["world_x_m"],float)
    lo,hi=window if window is not None else (0,len(grid)-1)
    source=[p for p in poses if p["group_id"]==guide["group_id"]]
    indices={i for i,p in enumerate(poses) if p["group_id"]==guide["group_id"]}
    stations={s["index"]:s for s in catalogue["stations"]}
    travel=float(guide["conveyor_clock_s"][-1])*guide["conveyor_config"]["conveyor_mm_s"]/1000.
    eligible=[i for i in (range(lo,hi+1) if window is None else [lo]) if grid[i]+travel<=grid[hi]+1e-9]
    def evidence(i):
        return {poses[r["pose_index"]]["pose_id"] for r in stations.get(i,{}).get("solutions",[])
                if r["pose_index"] in indices and not poses[r["pose_index"]].get("conveyor_unplanned")
                and abs(float(r.get("actual_world_x_m",float("inf")))-grid[i]-
                        poses[r["pose_index"]]["conveyor_offset_m"])<=1e-9}
    i=max(eligible,key=lambda j:(len(evidence(j)),-j)) if eligible else lo
    passed=evidence(i)
    ids={p["pose_id"] for p in source}
    route=dict(group=guide["group_id"],start_x_m=float(grid[i]),end_x_m=float(grid[i]+travel),
        poses=source,source_poses=source,total=len(source),covered_pose_ids=sorted(passed),
        uncovered_pose_ids=sorted(ids-passed),preview_only=True,
        surface_methods={str(p):"visible_side" for p in guide["surface_ids"]},_special_guide=guide,
        surface_pose_coverage=[dict(surface_id=patch,retained=sum(p["surface_id"]==patch and p["pose_id"] in passed for p in source),
                                    total=sum(p["surface_id"]==patch for p in source)) for patch in guide["surface_ids"]])
    station=stations.get(i,{})
    attempted={poses[j]["pose_id"] for j in station.get("checked_ids",[]) if j in indices}
    route["checked_pose_ids"]=sorted(attempted)
    route["unresolved_pose_ids"]=sorted(attempted-passed)
    route["untested_pose_ids"]=sorted(ids-attempted)
    full=bool(ids and passed==ids and eligible)
    route["all_independent_poses_passed"]=full
    reason=metrics(guide)["status"]+f" Moving sparse controls: {len(passed)}/{len(ids)} passed; {len(attempted-passed)} unresolved; {len(ids-attempted)} not checked."
    if full and guide["pattern"].get("mode") in ("robot_sync","powder_sync","auto_side"):
        missing=int(np.sum(guide["impact_faces"]<0))
        reason+=f" D1 preview only. {missing} rows lack a verified surface target. Full draft requirements were not met."
    elif full:reason+=" All independent poses passed; continuous motion not validated."
    pattern=guide["pattern"]
    if pattern.get("mode") in ("conveyor_sync","robot_sync","powder_sync","auto_side"):
        route["side_pattern"]=pattern["mode"]
        if "pass_clock_s" in pattern:
            route.update(all_selected_witnesses_covered=bool(pattern["all_selected_witnesses_covered"]),
                         uncovered_witness_count=int(pattern["uncovered_witness_count"]),
                         sampled_swept_coverage_percent=float(pattern["sampled_swept_coverage_percent"]))
            if not route["all_selected_witnesses_covered"]:
                reason+=" Partial sampled coating coverage — not a complete coating job."
    if not eligible:reason+=" Full product passage does not fit selected X window."
    return dict(group=guide["group_id"],reason=reason,preview_route=route)


def confirmed_run(catalogue,guide,poses,window,*,choice=None):
    """One partial spray-only draft from a single sampled passage, never a cycle."""
    if (guide["pattern"].get("mode") not in ("conveyor_sync","robot_sync","powder_sync","auto_side") or not guide.get("continuous")
            or catalogue.get("status")!="ATX_POSE_FEASIBILITY_ONLY"
            or catalogue.get("executable") is not False):
        return None
    if guide["pattern"]["mode"]=="auto_side":
        from core.side_scope import require_planning
        require_planning()
    label="D" if guide["pattern"]["mode"] in ("robot_sync","powder_sync","auto_side") else "C"
    d1=label=="D"
    if guide["pattern"]["mode"]=="powder_sync":label="E"
    if guide["pattern"]["mode"]=="auto_side":label="F"
    gid=guide["group_id"]
    ids=[j for j,p in enumerate(poses) if p["group_id"]==gid]
    source=[poses[i] for i in ids]
    n=len(source)
    t=np.asarray(guide["conveyor_clock_s"],float)
    if n<4 or len(t)!=n or not np.all(np.diff(t)>0):return None
    cfg=guide["conveyor_config"]
    offset=t*cfg["conveyor_mm_s"]/1000.
    xyz=np.asarray(guide["nozzle_mm"])
    station=xyz+1000*offset[:,None]*np.asarray(cfg["axis"])
    x=station@np.asarray(cfg["axis"])
    active=np.asarray(guide["spray_on"]) & guide["cad_knot_valid"] & (guide["impact_faces"]>=0)
    if d1:
        # A turn can have zero world velocity. Missing target ownership
        # remains preview-only until the downstream surface checks support it.
        if not np.all(active) or np.any(guide["impact_faces"]<0):return None
    for j,p in enumerate(source):
        if (p.get("special_point_index")!=j or not p.get("spray_on") or p.get("conveyor_unplanned")
                or not abs(p.get("conveyor_offset_m",np.inf)-offset[j])<=1e-9):
            active[j]=False
    dt=np.diff(t)
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    speed=ds/dt
    tcp=np.linalg.norm(np.diff(station,axis=0),axis=1)/dt
    edge=(guide["cad_segment_valid"] & (ds>1e-5) & (speed>=cfg["minimum"])
          & (speed<=cfg["maximum"]+1e-9) & (tcp>=cfg["minimum"]) & (tcp<=cfg["maximum"]+1e-9))
    if d1:
        if not np.allclose(guide["quat_xyzw"],guide["quat_xyzw"][0],atol=1e-7,rtol=0):return None
        edge=guide["cad_segment_valid"] & (ds>1e-5) & (speed<=cfg["maximum"]+1e-9) & (tcp<=cfg["maximum"]+1e-9)
        if ds.sum()/t[-1]<cfg["minimum"]-1e-8:return None
    distance=np.r_[0.,np.cumsum(ds)]
    grid=catalogue["world_x_m"]
    lo,hi=window if window is not None else (0,len(grid)-1)
    by_index={k:j for j,k in enumerate(ids)}
    spans=[]
    for s in catalogue["stations"]:
        k=s["index"]
        if not lo<=k<=hi or (window is not None and k!=lo) or len(s["solutions"])<4:continue
        if not abs(s["x_m"]-grid[k])<=1e-9:continue
        checked=set(s["checked_ids"])-set(s.get("unresolved_ids",[]))
        passed=np.zeros(n,bool)
        for sol in s["solutions"]:
            i=sol["pose_index"]
            if i not in checked or i not in by_index:continue
            if d1 and not (0<=sol.get("d1_ratio",np.inf)<=1 and sol.get("d1_margin_rad",0)>0):continue
            j=by_index[i]
            actual=grid[k]+offset[j]
            if active[j] and actual<=grid[hi]+1e-9 and abs(sol.get("actual_world_x_m",np.inf)-actual)<=1e-9:
                passed[j]=True
        if d1:
            if n<=2048 and passed.all() and edge.all() and np.ptp(x)<(8.00001 if label=="F" else 1e-5):
                spans.append((int(k),0,n-1))
            continue
        # All knots must fit the AT2 row cap and the original X corridor.
        # Never splice adjacent stations or bridge OFF / unknown edges.
        a=0
        for b in np.flatnonzero(passed):
            if b==0 or not passed[b-1] or not edge[b-1]:a=b
            a=max(a,b-2047)
            while a<b and np.ptp(x[a:b+1])>cfg["corridor_mm"]:a+=1
            if b-a<3:continue
            # Store maximal spans only. Keep different locations selectable
            # without materializing another copy of the CAD for each span.
            if spans and spans[-1][:2]==(k,a):spans.pop()
            spans.append((int(k),int(a),int(b)))
    if not spans:return None
    spans.sort(key=lambda item:distance[item[2]]-distance[item[1]],reverse=True)
    # Prefer distinct source rows before overlapping alternatives.
    options=[]
    used=np.zeros(n,bool)
    for k,a,b in spans:
        if used[a:b+1].all():continue
        if used[a:b+1].sum()>.5*(b-a+1):continue
        used[a:b+1]=True
        options.append((k,a,b))
    if choice is not None and choice not in options:return None
    k,a,b=options[0] if choice is None else choice
    # Explain the chosen passage independently of the full scan and coating.
    station_record=next(s for s in catalogue["stations"] if s["index"]==k)
    checked=set(station_record["checked_ids"])-set(station_record.get("unresolved_ids",[]))
    verified=np.zeros(n,bool)
    for sol in station_record["solutions"]:
        i=sol["pose_index"]
        if i in checked and i in by_index:
            j=by_index[i]
            verified[j]=abs(sol.get("actual_world_x_m",np.inf)-grid[k]-offset[j])<=1e-9
    reasons={
        "No verified selected-face hit":guide["impact_faces"]<0,
        "Spray off":~np.asarray(guide["spray_on"],bool),
        "Invalid CAD sample":~np.asarray(guide["cad_knot_valid"],bool),
        "Missing pose confirmation":~verified,
        "Outside selected X window":grid[k]+offset>grid[hi]+1e-9,
        "Other control mismatch":~active & (guide["impact_faces"]>=0) & guide["cad_knot_valid"] & guide["spray_on"]}
    edge_reasons={"CAD segment invalid":~np.asarray(guide["cad_segment_valid"],bool),
        "Zero length":ds<=1e-5,
        "Product-relative speed outside bounds":(speed<cfg["minimum"])|(speed>cfg["maximum"]+1e-9),
        "World TCP speed outside bounds":(tcp<cfg["minimum"])|(tcp>cfg["maximum"]+1e-9)}
    lines=[f"{label} · Passage X {grid[k]:.5f} m · {verified.sum()}/{n} independent poses passed",
           f"Selected rows {a+1}–{b+1} · {len(options)} selectable runs · {n-(b-a+1)} controls retained outside draft",
           f"Run limits: 4–2048 rows, {cfg['corridor_mm']:.2f} mm X span, {cfg['minimum']:g}–{cfg['maximum']:g} mm/s in both frames.",
           "Break counts may overlap. Other valid runs remain separate."]
    for kind,checks in (("rows",reasons),("edges",edge_reasons)):
        for name,mask in checks.items():
            if mask.any():lines.append(f"{name}: {mask.sum()} {kind} (first at {np.flatnonzero(mask)[0]+1})")
    if d1:
        peak=max(sol["d1_ratio"] for sol in station_record["solutions"] if sol["pose_index"] in by_index)
        lines=[f"{label} full passage · {n}/{n} sampled poses · X {grid[k]:.5f} m",
               f"Peak sampled joint demand {100*peak:.1f}% of profile limits · {guide['pattern']['sampled_swept_coverage_percent']:.2f}% sampled coverage",
               "Fixed tool pose, continuous spray, one IK branch. AT2/3/4 validation required."]
    part=slice(a,b+1)
    clock=t[part]-t[a]
    start=float(grid[k]+offset[a])
    end=float(grid[k]+offset[b])
    selected=[dict(p,special_point_index=j,conveyor_offset_m=float(offset[a+j]-offset[a]))
              for j,p in enumerate(source[part])]
    kept={p["pose_id"] for p in selected}
    g={key:guide[key][part] for key in ("nozzle_mm","quat_xyzw","direction","impact_mm",
                                        "impact_faces","spray_on","phases","cad_knot_valid")}
    g.update(kind="visible_side",group_id=gid,surface_id=selected[0]["surface_id"],
             surface_ids=guide["surface_ids"],control_indices=np.arange(len(selected)),
             continuous=True,conveyor_config=cfg,conveyor_ready=True,conveyor_clock_s=clock,
             conveyor_speed_mm_s=float(ds[a:b].sum()/clock[-1]),conveyor_actual_start_spacing_mm=[],
             conveyor_drift_mm=x[part]-x[a],cad_segment_valid=guide["cad_segment_valid"][a:b],
             conveyor_status=f"{label} PARTIAL · {len(selected)}/{n} consecutive spray-on controls at passage X={grid[k]:.6f} m. "
                              "Remaining controls excluded. AT2/3/4 validation required; coating coverage not certified.")
    if d1:g["conveyor_status"]=" ".join(lines)
    patches=guide["surface_ids"]
    menu=[(key,f"{label} · rows {i+1}–{j+1} · {distance[j]-distance[i]:.1f} mm · "
               f"{t[j]-t[i]:.3f} s · X {grid[h]+offset[i]:.5f}–{grid[h]+offset[j]:.5f} m")
          for key in options for h,i,j in [key]]
    return dict(group=gid,start_x_m=start,end_x_m=end,passage_index=k,c_partial=not d1,d1_full=d1,side_pattern=guide["pattern"]["mode"],
                c_options=menu,c_choice=(k,a,b),run_analysis="\n".join(lines),
                explicit_window=window is not None,total=n,poses=selected,source_poses=selected,
                remaining_controls=[p for p in source if p["pose_id"] not in kept],
                covered_pose_ids=sorted(kept),uncovered_pose_ids=[p["pose_id"] for p in source if p["pose_id"] not in kept],
                surface_methods={str(p):"visible_side" for p in patches},
                uncovered_surface_ids=sorted(set(patches)-{p["surface_id"] for p in selected}),
                surface_pose_coverage=[dict(surface_id=p,retained=sum(q["surface_id"]==p for q in selected),
                    total=sum(q["surface_id"]==p for q in source)) for p in patches],_special_guide=g)
