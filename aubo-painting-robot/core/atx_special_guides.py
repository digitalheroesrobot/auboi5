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


def _method_key(kind):
    if kind in ("flange", "flange_side"):
        return "flange"
    if kind == "hole":
        return "hole"
    return kind


def _merge_method_guides(method, entries, vertices, faces, labels, allowed,
                         profile, spacing, tilt_deg, stop, progress):
    """Join same-method guides into one continuously sprayed, collision-checked path.

    Flange guides may be reordered/reversed by the existing checked connector.
    Bore guides retain their entry/exit direction; they are connected in a
    feasible nearest-next order or rejected. No OFF waypoint or unverified
    connector is introduced.
    """
    if len(entries) == 1:
        old_index, guide = entries[0]
        return dict(guide), {
            (old_index, i): i for i in range(len(guide["nozzle_mm"]))
        }

    from scipy.spatial.transform import Rotation
    from core.atx_group_connection import ConnectionSearch, join_strokes, arc

    patches = sorted({int(p) for _, g in entries for p in g["surface_ids"]})
    search = ConnectionSearch(vertices, faces, labels, allowed, patches,
                              profile, spacing, tilt_deg, stop)

    strokes = []
    for old_index, guide in entries:
        xyz = np.asarray(guide["nozzle_mm"], dtype=float)
        quat = np.asarray(guide["quat_xyzw"], dtype=float)
        states = np.asarray(guide["spray_on"], dtype=bool)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or quat.shape != (len(xyz), 4) or states.shape != (len(xyz),):
            raise ValueError(f"{method.title()} guide has inconsistent waypoint arrays.")
        if len(xyz) < 2 or not states.all():
            raise ValueError(
                f"{method.title()} method must contain at least two waypoints and remain SPRAY ON throughout."
            )
        points = []
        for i, (nozzle, orientation) in enumerate(zip(xyz, quat)):
            token = (old_index, i)
            point = dict(
                nozzle_mm=nozzle.tolist(),
                quat_xyzw=orientation.tolist(),
                surface_id=int(guide["surface_id"]),
                atx_pose_ids=[token],
                _special_phase=str(guide["phases"][i]),
                direction=np.asarray(guide["direction"][i], dtype=float).tolist(),
            )
            if i in (0, len(xyz)-1):
                witness = search.witness(nozzle, orientation)
                if witness is None:
                    raise ValueError(
                        f"{method.title()} guide endpoint is not a valid full-mesh spray witness; "
                        "a continuous ON connection cannot be certified."
                    )
                point.update(witness)
                point["atx_pose_ids"] = [token]
                point["_special_phase"] = str(guide["phases"][i])
                point["direction"] = np.asarray(guide["direction"][i], dtype=float).tolist()
            points.append(point)
        strokes.append(dict(surface=int(guide["surface_id"]), points=points, internal=(method == "hole")))

    if method == "flange":
        joined = join_strokes(strokes, search, stop, progress, allow_partial=False)
        if not joined or joined[0].get("connected_stroke_count") != len(strokes):
            raise ValueError(
                "Flange front/rim guides could not be joined by a complete full-mesh-checked "
                "SPRAY-ON path. No separate OFF group was created."
            )
        joined_points = joined[0]["points"]
    else:
        # Preserve the bore entry/exit direction. A transfer is accepted only
        # when the existing full-mesh connector certifies every intermediate
        # nozzle pose against the selected bore surfaces.
        remaining = list(range(len(strokes)))
        current = remaining.pop(0)
        joined_points = list(strokes[current]["points"])
        while remaining:
            best = None
            for candidate in remaining:
                stop()
                tail = strokes[candidate]["points"]
                bridge = search.connect(joined_points[-1], tail[0])
                if bridge is None:
                    continue
                cost = arc([joined_points[-1], *bridge, tail[0]])
                if best is None or cost < best[0]:
                    best = (cost, candidate, bridge)
            if best is None:
                raise ValueError(
                    "Selected bore guides cannot be connected as one continuous SPRAY-ON hole method "
                    "without leaving the checked bore surfaces. Select a connected bore route."
                )
            _, candidate, bridge = best
            tail = strokes[candidate]["points"]
            if (not bridge
                    and np.linalg.norm(np.asarray(joined_points[-1]["nozzle_mm"]) -
                                       np.asarray(tail[0]["nozzle_mm"])) < 1e-8
                    and abs(float(np.dot(joined_points[-1]["quat_xyzw"], tail[0]["quat_xyzw"]))) > 1.-1e-9):
                shared = dict(joined_points[-1], atx_pose_ids=sorted(
                    set(joined_points[-1].get("atx_pose_ids", []) + tail[0].get("atx_pose_ids", []))))
                joined_points[-1] = shared
                joined_points.extend(tail[1:])
            else:
                joined_points.extend(bridge)
                joined_points.extend(tail)
            remaining.remove(candidate)

    token_to_index = {}
    for index, point in enumerate(joined_points):
        for token in point.get("atx_pose_ids", []):
            token_to_index[tuple(token)] = index

    controls = []
    for old_index, guide in entries:
        for control_index in np.asarray(guide["control_indices"], dtype=int):
            token = (old_index, int(control_index))
            if token not in token_to_index:
                raise ValueError(f"{method.title()} connection lost a source ATX control.")
            controls.append((token_to_index[token], old_index, int(control_index)))
    controls.sort(key=lambda item: (item[0], item[1], item[2]))

    merged = dict(entries[0][1])
    merged.update(
        kind=method,
        surface_id=int(entries[0][1]["surface_id"]),
        surface_ids=patches,
        nozzle_mm=np.asarray([p["nozzle_mm"] for p in joined_points], dtype=float),
        direction=np.asarray([
            p.get("direction", Rotation.from_quat(p["quat_xyzw"]).as_matrix()[:, 2])
            for p in joined_points
        ], dtype=float),
        quat_xyzw=np.asarray([p["quat_xyzw"] for p in joined_points], dtype=float),
        spray_on=np.ones(len(joined_points), dtype=bool),
        control_indices=np.asarray([item[0] for item in controls], dtype=int),
        phases=[p.get("_special_phase", "method_connector") for p in joined_points],
        break_before=[],
        connected=True,
        connector_point_count=sum(not p.get("atx_pose_ids") for p in joined_points),
        connected_stroke_count=len(entries),
    )
    return merged, token_to_index


def generate(vertices,faces,labels,allowed,selected,profile,spacing,groups,methods,views,stop,progress,
             side_view=None,side_conveyor=None,side_pattern="vertical",tilt_deg=45.):
    from core.standard_target_preview import build_standard_target_preview
    from core.standard_special_patterns import SPECIAL_METHODS,FLANGE_METHODS
    special=sorted(p for p in selected if methods[p] in SPECIAL_METHODS)
    if not special:return [],[],dict(groups),dict(methods)
    groups=dict(groups)
    # Normalize all selected Flange front/rim patches BEFORE guide design so
    # an adjacent front and rim can be generated as one exact offset path.
    # Reuse an exclusive existing ID; otherwise allocate a stable fresh ID.
    flange_patches={p for p in special if methods[p] in FLANGE_METHODS}
    if flange_patches:
        candidate_ids={int(groups[p]) for p in flange_patches}
        other_ids={int(g) for p,g in groups.items() if int(p) not in flange_patches}
        candidate=next(iter(candidate_ids)) if len(candidate_ids)==1 else None
        if candidate is not None and candidate not in other_ids:
            flange_group=candidate
        else:
            flange_group=max((int(g) for g in groups.values()),default=0)+1
            while flange_group in other_ids or flange_group in candidate_ids:
                flange_group+=1
        for patch in flange_patches:
            groups[patch]=flange_group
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
    original_guides=list(result["special_paths"])
    if sum(len(g["control_indices"]) for g in original_guides)!=result["special_control_count"]:
        raise ValueError("ATX guide contains blocked spray rays. Review Standard Waypoints before applying.")
    for p in set(special)-set(result["selected_surface_ids"]):
        groups.pop(p,None);methods.pop(p,None)

    side_guide=None
    if side_ids:
        from core.atx_cyclic_side import guide_from_preview
        side_guide=guide_from_preview(result,vertices,faces,labels,side_ids,side_view,side_conveyor,profile,spacing,stop)

    # One method owns one unique group ID. Reuse an already-normalized ID
    # when it is exclusive to that method; this makes catalogue regeneration
    # idempotent. The unfinished side guide keeps its original allocation.
    consumed={p for g in original_guides for p in g["surface_ids"]}
    if side_guide is not None:
        consumed.update(side_guide["surface_ids"])
    used={groups[p] for p in selected if p in groups and p not in consumed}
    reserved=set(groups.values())
    method_entries={}
    for old_index,g in enumerate(original_guides):
        method=_method_key(g["kind"])
        if method in ("hole","flange"):
            method_entries.setdefault(method,[]).append((old_index,g))
    method_patches={p for entries in method_entries.values()
                    for _,g in entries for p in g["surface_ids"]}
    other_group_ids={groups[p] for p in groups if p not in method_patches}
    next_method_group=max(reserved, default=0)+1
    method_group_ids={}
    for method,entries in sorted(method_entries.items()):
        candidate_ids={groups[p] for _,g in entries for p in g["surface_ids"] if p in groups}
        candidate=next(iter(candidate_ids)) if len(candidate_ids)==1 else None
        if (candidate is not None and candidate not in other_group_ids
                and candidate not in method_group_ids.values()):
            gid=candidate
        else:
            while next_method_group in reserved:
                next_method_group+=1
            gid=next_method_group
            reserved.add(gid)
            next_method_group+=1
        method_group_ids[method]=gid
        used.add(gid)

    old_group_ids={}
    for old_index,g in enumerate(original_guides):
        method=_method_key(g["kind"])
        if method in ("hole","flange"):
            gid=method_group_ids[method]
            if not np.asarray(g.get("spray_on"),dtype=bool).all():
                raise ValueError(
                    f"{method.title()} method guide contains an OFF phase. "
                    "Every waypoint in one method must remain SPRAY ON."
                )
        else:
            gid=groups[g["surface_id"]]
            if gid in used:
                gid=1
                while gid in reserved:gid+=1
                reserved.add(gid)
            used.add(gid)
        used.add(gid)
        old_group_ids[old_index]=gid
        g["group_id"]=gid
        for p in g["surface_ids"]:
            groups[p]=gid
            # Preserve the CAD patch's original method (e.g. flange vs rim).
            methods[p]=methods.get(p,g["kind"])

    # Build the original sparse-control records before joining guide geometry;
    # the token map below relocates each control to its new continuous path index.
    original_poses=[]
    offset=result["circle_control_count"]
    for old_index,g in enumerate(original_guides):
        d1=g.get("pattern",{}).get("mode") in ("robot_sync","powder_sync","auto_side")
        if d1 and g["pattern"].get("d1_branch") is None:
            raise ValueError(g["pattern"].get("message","D1 requires full AUBO IK before ATX."))
        for i in g["control_indices"]:
            i=int(i);j=offset;offset+=1
            pose=dict(pose_id=len(original_poses)+1,surface_id=int(result["surface_ids"][j]),
                group_id=old_group_ids[old_index],face=int(result["face_ids"][j]),
                nozzle_mm=result["nozzle_mm"][j].tolist(),surface_mm=result["surface_mm"][j].tolist(),
                quat_xyzw=result["quat_xyzw"][j].tolist(),special_guide_index=old_index,
                special_point_index=i,special_phase=g["phases"][i],special_kind=_method_key(g["kind"]),
                spray_on=True if _method_key(g["kind"]) in ("hole","flange") else bool(g["spray_on"][i]))
            if g.get("conveyor_ready") or g.get("conveyor_partial"):
                pose["conveyor_offset_m"]=float(g["conveyor_clock_s"][i]*g["conveyor_config"]["conveyor_mm_s"]/1000.)
            elif g.get("conveyor_config") is not None:
                pose["conveyor_unplanned"]=True
            if d1:
                if g["pattern"]["mode"] in ("powder_sync","auto_side"):
                    pose["powder_sync"]=True
                    if g["pattern"]["mode"]=="auto_side":
                        pose["auto_side"]=True
                pose.update(d1_time_s=float(g["conveyor_clock_s"][i]),
                            d1_start_m=g["pattern"]["d1_branch"][2])
            original_poses.append(pose)

    # Merge all hole guides and all flange-face/rim guides into one method route.
    # A connector is accepted only after the full-mesh spray witness succeeds.
    method_entries={}
    other_entries=[]
    for old_index,g in enumerate(original_guides):
        method=_method_key(g["kind"])
        if method in ("hole","flange"):
            method_entries.setdefault(method,[]).append((old_index,g))
        else:
            other_entries.append((old_index,g))
    ordered=[]
    for method,entries in method_entries.items():
        ordered.append((entries[0][0],method,entries))
    for old_index,g in other_entries:
        ordered.append((old_index,None,[(old_index,g)]))
    ordered.sort(key=lambda item:item[0])

    guides=[]
    remap={}
    for _,method,entries in ordered:
        new_index=len(guides)
        if method in ("hole","flange"):
            merged,token_map=_merge_method_guides(method,entries,vertices,faces,labels,allowed,
                                                   profile,spacing,tilt_deg,stop,progress)
            merged["group_id"]=old_group_ids[entries[0][0]]
            guides.append(merged)
            for token,new_point_index in token_map.items():
                remap[token]=(new_index,int(new_point_index))
        else:
            old_index,g=entries[0]
            guides.append(g)
            for i in range(len(g["nozzle_mm"])):
                remap[(old_index,i)]=(new_index,i)

    poses=[]
    for p in original_poses:
        old_index=int(p.pop("special_guide_index"))
        old_point=int(p.pop("special_point_index"))
        new_index,new_point=remap[(old_index,old_point)]
        p["special_guide_index"]=new_index
        p["special_point_index"]=new_point
        poses.append(p)
    poses.sort(key=lambda p:(p["special_guide_index"],p["special_point_index"],p["pose_id"]))
    for i,p in enumerate(poses,1):
        p["pose_id"]=i

    # Preserve the unfinished side method's existing preview/group behavior.
    if side_guide is not None:
        gid=groups[side_guide["surface_id"]]
        if gid in used:
            gid=1
            while gid in reserved:gid+=1
            reserved.add(gid)
        used.add(gid)
        for p in side_guide["surface_ids"]:
            groups[p]=gid;methods[p]=side_guide["kind"]
        side_guide["group_id"]=gid
        guides.append(side_guide)
        side_index=len(guides)-1
        d1=side_guide.get("pattern",{}).get("mode") in ("robot_sync","powder_sync","auto_side")
        if d1 and side_guide["pattern"].get("d1_branch") is None:
            raise ValueError(side_guide["pattern"].get("message","D1 requires full AUBO IK before ATX."))
        for i in side_guide["control_indices"]:
            i=int(i);face=int(side_guide["impact_faces"][i])
            poses.append(dict(pose_id=len(poses)+1,surface_id=int(labels[face]) if face>=0 else side_guide["surface_id"],
                group_id=gid,face=face,nozzle_mm=side_guide["nozzle_mm"][i].tolist(),
                surface_mm=side_guide["impact_mm"][i].tolist(),quat_xyzw=side_guide["quat_xyzw"][i].tolist(),
                special_guide_index=side_index,special_point_index=i,special_phase=side_guide["phases"][i],
                special_kind=side_guide["kind"],spray_on=bool(side_guide["spray_on"][i]),
                conveyor_offset_m=float(side_guide["conveyor_clock_s"][i]*side_conveyor["conveyor_mm_s"]/1000.),
                conveyor_unplanned=not bool(side_guide["cad_knot_valid"][i])))
            if d1:
                if side_guide["pattern"]["mode"] in ("powder_sync","auto_side"):
                    poses[-1]["powder_sync"]=True
                    if side_guide["pattern"]["mode"]=="auto_side":
                        poses[-1]["auto_side"]=True
                poses[-1].update(d1_time_s=float(side_guide["conveyor_clock_s"][i]),
                                 d1_start_m=side_guide["pattern"]["d1_branch"][2])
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
    if guide.get("kind") in ("hole","flange","flange_side"):
        from core.painting_modes import painting_method_key
        method_keys={painting_method_key(p) for p in route.get("source_poses",[])}
        expected_group=int(route["group"])
        if (method_keys!={painting_method_key({"_atx_special_kind":guide["kind"]})}
                or any(int(p.get("group_id",-1))!=expected_group
                       for p in route.get("source_poses",[]))):
            raise ValueError(
                "Hole/Flange method controls must share exactly one unique group_id; regenerate ATX."
            )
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
