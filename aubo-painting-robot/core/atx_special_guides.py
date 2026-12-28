"""ATX adapter for shared Standard Waypoint Flange/Hole and cyclic side designs.

Only the representation changes: sparse controls are independent scan poses;
the original dense path, quaternion order, and spray phases are retained.
"""
import numpy as np


def recommendations(vertices, faces, labels, methods):
    """Identify complete flange fronts and bores using the same CAD fitters."""
    from core.standard_special_patterns import recognize_flange, _mesh_geometry, _coaxial_openings
    from core.internal_bore import detect_bore
    v,f,lab=np.asarray(vertices,float),np.asarray(faces,int),np.asarray(labels,int)
    cross,norms=_mesh_geometry(v,f)
    available=lab>=0
    out=dict(methods)
    for patch,method in methods.items():
        if method in ("flange_side","hole"):
            continue
        if method in ("circular","flange"):
            try:
                fit=recognize_flange(v,f,lab,available,patch,cross,norms)
            except ValueError:
                continue
            out[patch]="flange"
            for rim in fit["side_patches"]:
                if rim in out and out[rim] in ("circular","flange"):out[rim]="flange_side"
        elif method.startswith("internal_"):
            out[patch]="hole"
        elif method=="auto":
            ids=np.flatnonzero((lab==patch)&(norms>0))
            if len(ids)<6:continue
            bore=detect_bore(v,f,ids,cross,norms)
            if not bore or not bore["complete"] or bore.get("interrupted"):
                bore=_coaxial_openings(v,f,ids,cross,norms)
            if bore:out[patch]="hole"
    return out


def generate(vertices,faces,labels,allowed,selected,profile,spacing,groups,methods,views,stop,progress,side_view=None,side_conveyor=None,side_pattern="vertical"):
    from core.standard_target_preview import build_standard_target_preview
    from core.standard_special_patterns import SPECIAL_METHODS
    special=sorted(p for p in selected if methods[p] in SPECIAL_METHODS)
    if not special:return [],[],dict(groups),dict(methods)
    class Cancellation:
        def is_set(self):
            stop()
            return False
    side_ids={p for p in special if methods[p]=="visible_side"}
    if side_ids and (side_view is None or side_conveyor is None or side_pattern not in ("vertical","horizontal","conveyor_sync","robot_sync","powder_sync","auto_side")):
        raise ValueError("ATX Side Surface requires a camera view, conveyor settings and a standard side pattern.")
    result=build_standard_target_preview(vertices,faces,labels,allowed,special,profile,spacing,
        Cancellation(),surface_groups={p:groups[p] for p in special},
        methods={p:methods[p] for p in special},hole_entry_views=views,side_view=side_view,side_conveyor=side_conveyor,progress_callback=progress,
        connect_side_paths=bool(side_ids),standard_side_pattern=side_pattern if side_ids else None)
    groups=dict(groups);methods=dict(methods)
    guides=list(result["special_paths"])
    # A compacted preview cannot be paired positionally with a dense guide.
    # Never silently shift pose ownership across a blocked ray or group.
    if sum(len(g["control_indices"]) for g in guides)!=result["special_control_count"]:
        raise ValueError("ATX guide contains blocked spray rays. Review Standard Waypoints before applying.")
    if side_ids:
        from core.atx_cyclic_side import guide_from_preview
        guides.append(guide_from_preview(result,vertices,faces,labels,side_ids,side_view,side_conveyor,profile,spacing,stop))
    for p in set(special)-set(result["selected_surface_ids"]):
        groups.pop(p,None);methods.pop(p,None)
    # Sampled coating coverage is diagnostic; retain every generated control,
    # including disconnected preview fragments for independent ATX assessment.
    consumed={p for g in guides for p in g["surface_ids"]}
    used={groups[p] for p in selected if p in groups and p not in consumed}
    reserved=set(groups.values())
    poses=[];offset=result["circle_control_count"]
    # Each integrated operation stays whole; unrelated paths sharing its
    # original group are independent jobs, not artificial spray-on connectors.
    for gi,g in enumerate(guides):
        gid=groups[g["surface_id"]]
        if gid in used:
            gid=1
            while gid in reserved:gid+=1
            reserved.add(gid)
        used.add(gid)
        if g.get("cyclic_preview"):
            progress(f"[ATX] Camera-visible side surfaces {g['surface_ids']} share one {side_pattern} side preview (group {gid}).")
        for p in g["surface_ids"]:
            groups[p]=gid;methods[p]=g["kind"]
        g["group_id"]=gid
        d1=g.get("pattern",{}).get("mode") in ("robot_sync","powder_sync","auto_side")
        if d1 and g["pattern"].get("d1_branch") is None:
            raise ValueError(g["pattern"].get("message","D1 requires full AUBO IK before ATX."))
        for i in g["control_indices"]:
            if g.get("cyclic_preview"):
                face=int(g["impact_faces"][i])
                poses.append(dict(pose_id=len(poses)+1,surface_id=int(labels[face]) if face>=0 else g["surface_id"],
                    group_id=gid,face=face,nozzle_mm=g["nozzle_mm"][i].tolist(),
                    surface_mm=g["impact_mm"][i].tolist(),quat_xyzw=g["quat_xyzw"][i].tolist(),
                    special_guide_index=gi,special_point_index=int(i),special_phase=g["phases"][i],
                    special_kind=g["kind"],spray_on=bool(g["spray_on"][i]),
                    conveyor_offset_m=float(g["conveyor_clock_s"][i]*side_conveyor["conveyor_mm_s"]/1000.),
                    conveyor_unplanned=not bool(g["cad_knot_valid"][i])))
                if d1:
                    if g["pattern"]["mode"] in ("powder_sync","auto_side"):
                        poses[-1]["powder_sync"]=True
                        if g["pattern"]["mode"]=="auto_side":
                            poses[-1]["auto_side"]=True
                    poses[-1].update(d1_time_s=float(g["conveyor_clock_s"][i]),
                                     d1_start_m=g["pattern"]["d1_branch"][2])
                continue
            j=offset;offset+=1
            poses.append(dict(pose_id=len(poses)+1,surface_id=int(result["surface_ids"][j]),group_id=gid,
                face=int(result["face_ids"][j]),nozzle_mm=result["nozzle_mm"][j].tolist(),
                surface_mm=result["surface_mm"][j].tolist(),quat_xyzw=result["quat_xyzw"][j].tolist(),
                special_guide_index=gi,special_point_index=int(i),special_phase=g["phases"][i],
                special_kind=g["kind"],spray_on=bool(g["spray_on"][i])))
            if g.get("conveyor_ready") or g.get("conveyor_partial"):
                poses[-1]["conveyor_offset_m"]=float(g["conveyor_clock_s"][i]*g["conveyor_config"]["conveyor_mm_s"]/1000.)
            elif g.get("conveyor_config") is not None:
                poses[-1]["conveyor_unplanned"]=True
    return poses,guides,groups,methods


def views_json(views):
    return {str(p):dict(position_mm=np.asarray(v["position_mm"]).tolist(),
                        direction=np.asarray(v["direction"]).tolist(),parallel=bool(v["parallel"]))
            for p,v in (views or {}).items()}


def guide_length(guide):
    return float(np.linalg.norm(np.diff(guide["nozzle_mm"],axis=0),axis=1).sum())


def materialize(route,rows,vertices,faces,labels,allowed,profile,factor,actor,conveyor,minimum,maximum):
    """Write exactly the cached path, not the generic sparse connector."""
    import math
    from core.confirmed_world_x import confirm_strokes, BATCH
    from core.standard_waypoints import route_records
    from core.atx_route_draft import (SPEED_FIELD,TIMING_FIELDS,CALCULATED_SPEED_FIELD,
                                      SELECTED_START_FIELD,SINGLE_STATION_FIELD)
    guide=route["_special_guide"]
    if guide.get("cyclic_preview"):
        raise ValueError("Repeating cyclic ATX guide is preview-only; explicit spray-phase execution is not supported.")
    spray_states=np.asarray(guide.get("spray_on"),dtype=bool)
    if spray_states.shape!=(len(guide.get("nozzle_mm",[])),) or not spray_states.all():
        raise ValueError(
            f"{guide.get('kind','Special')} method contains an in-method SPRAY-OFF phase. "
            "Every waypoint in one painting method must remain SPRAY ON; regenerate the ATX guide."
        )
    if route.get("preview_only") or len(route["covered_pose_ids"])!=len(route["source_poses"]):
        raise ValueError("Complete special-guide sparse pose scan required before Apply.")
    # Compare every retained control to the exact dense path before expanding.
    for p,i in zip(route["source_poses"],guide["control_indices"],strict=True):
        if (p["special_point_index"]!=i or p["spray_on"]!=guide["spray_on"][i]
            or not np.allclose(p["nozzle_mm"],guide["nozzle_mm"][i],rtol=0,atol=1e-8)
            or abs(np.dot(p["quat_xyzw"],guide["quat_xyzw"][i]))<1-1e-9):
            raise ValueError("Special-guide control changed; regenerate ATX.")
    if guide["kind"]=="visible_side" and not guide.get("continuous"):
        raise ValueError("Disconnected camera-visible side guide; no checked continuous transfer.")
    if guide["kind"]=="visible_side" and not guide.get("vertical_full_range",True):
        raise ValueError("ATX side guide does not retain its original vertical range; regenerate.")
    length=guide_length(guide)
    start=float(route["start_x_m"]);end=float(route["end_x_m"])
    single=route.get("single_station",False)
    moving=guide.get("conveyor_config") is not None
    if moving:
        if not guide.get("conveyor_ready"):raise ValueError("No checked conveyor-aligned trajectory.")
        cfg=guide["conveyor_config"];clock=np.asarray(guide["conveyor_clock_s"])
        if not math.isclose(conveyor,cfg["conveyor_mm_s"]/1000.,abs_tol=1e-10,rel_tol=0):
            raise ValueError("Conveyor speed changed; rerun ATX.")
        seconds=float(clock[-1]);speed=length/seconds
        if speed<minimum-1e-8 or np.any(np.linalg.norm(np.diff(guide["nozzle_mm"],axis=0),axis=1)/np.diff(clock)>maximum+1e-8):
            raise ValueError("Conveyor source clock exceeds current painting speed settings; rerun ATX.")
        if not math.isclose(start+conveyor*seconds,end,abs_tol=1e-9,rel_tol=0):
            raise ValueError("Immutable conveyor cycle changed; rerun ATX.")
    elif single:
        speed=float(minimum);seconds=length/speed;end=start+conveyor*seconds
    else:
        seconds=(end-start)/conveyor
        if seconds<=0:raise ValueError("Invalid ATX conveyor window.")
        speed=length/seconds
    if not math.isfinite(speed) or not 0<speed<=maximum+1e-9:
        raise ValueError(f"Calculated special-guide speed {speed:.3f} mm/s exceeds configured range.")
    points=[]
    surface=None
    if guide["kind"] in ("flange","flange_side"):
        from core.fast_paint_coverage import VTKSurface
        surface=VTKSurface(vertices,faces,profile,1.,solid_gun=True)
    d=float(profile["standoff_mm"])
    if guide["kind"]=="visible_side":
        from core.standard_special_patterns import _mesh_geometry
        cross,norms=_mesh_geometry(np.asarray(vertices),np.asarray(faces))
    for i,(p,a,q) in enumerate(zip(guide["nozzle_mm"],guide["direction"],guide["quat_xyzw"])):
        target=p+d*a;face=-1;patch=guide["surface_id"]
        if guide["kind"]=="visible_side":
            target,face=guide["impact_mm"][i],int(guide["impact_faces"][i])
            if face<0 or not allowed[face] or labels[face] not in guide["surface_ids"]:
                raise ValueError("Visible Side Surface target ownership changed; regenerate.")
            patch=int(labels[face])
        elif surface is not None:
            hit=surface.first_hit(p,p+(d+.5)*a)
            if hit is not None and allowed[int(hit[1])] and labels[int(hit[1])] in guide["surface_ids"]:
                target,face=hit[0],int(hit[1]);patch=int(labels[face])
        else:
            target=p # insertion-plane provenance, not an invented CAD impact
        point=dict(nozzle=p,surface=target,normal=-a,quat=q,face=face,patch_id=patch)
        if guide["kind"]=="visible_side":point["surface_normal"]=cross[face]/norms[face]
        points.append(point)
    stroke=dict(points=points,patch_id=guide["surface_id"],surface_group_id=route["group"],
                recommended_world_x_m=start)
    confirm_strokes([stroke],{str(route["group"]):start})
    dense=route_records([stroke],factor,actor,speed)
    for i,r in enumerate(dense):
        r.update(group_id=rows[0]["group_id"],stroke_id=rows[0]["stroke_id"],
                 spray_on=bool(guide["spray_on"][i]),_atx_special_kind=guide["kind"],
                 _atx_special_phase=guide["phases"][i],_is_control_point=i in guide["control_indices"])
        r[BATCH]=rows[0][BATCH]
        r[SPEED_FIELD]=speed
        if single:r[SINGLE_STATION_FIELD]=True
        else:
            r.update(zip(TIMING_FIELDS,(end,seconds,seconds)))
            r[CALCULATED_SPEED_FIELD]=True
            if route.get("explicit_window"):r[SELECTED_START_FIELD]=start
        if guide["kind"]=="visible_side":r["surface_point_source"]="VISIBLE_SIDE_SURFACE"
        if moving:
            r.update(timestamp=float(clock[i]),t_product_s=float(clock[i]),
                _atx_side_source_group=route["group"],_atx_side_baseline_first=True,_atx_side_fixed_baseline=True,
                _atx_side_baseline_world_x_m=start+float(guide["nozzle_mm"][0]@np.asarray(cfg["axis"]))/1000.,
                _atx_side_corridor_mm=cfg["corridor_mm"],_atx_side_area_start_x_m=start,_atx_side_area_end_x_m=end,
                _atx_side_conveyor_clock=True,_atx_side_source_time_s=float(clock[i]),
                _atx_side_baseline_status="CAMERA_VISIBLE_CONVEYOR_GEOMETRY")
        if guide["kind"]=="hole":
            r.update(_hole_route=True,surface_point_source="HOLE_INSERTION_PLANE")
        r["timestamp"]+=rows[0]["timestamp"];r["t_product_s"]+=rows[0]["t_product_s"]
    return dense
