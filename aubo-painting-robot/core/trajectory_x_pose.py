"""Generate independent CAD controls and run the verified offline ROS scan."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from core.standard_waypoints import generate,generate_standard_geometry
from core.standard_drafts import control_indices
from core.robot1_reachability_runtime import Robot1ReachabilityRuntime


def _legacy_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,*,
                             surface_groups,methods,tilt_deg,stop,progress_callback):
    geometry=generate(vertices,faces,labels,allowed,selected,profile,spacing,
                      methods=methods,geometry_tilt_deg=tilt_deg,independent_poses=True,
                      cancel=stop,progress=progress_callback)
    poses=[]
    seen=set()
    for stroke in geometry["strokes"]:
        patch=int(stroke["patch_id"])
        points=stroke["points"]
        for i in control_indices(points,spacing,geometry["footprint_mm"]):
            p=points[i]
            if p["face"]<0: continue
            key=(patch,tuple(np.round(p["nozzle"],6)),tuple(np.round(p["normal"],8)))
            if key in seen: continue
            seen.add(key)
            poses.append(dict(pose_id=len(poses)+1,surface_id=patch,group_id=int(surface_groups[patch]),
                face=int(p["face"]),nozzle_mm=np.asarray(p["nozzle"]).tolist(),
                surface_mm=np.asarray(p["surface"]).tolist(),quat_xyzw=np.asarray(p["quat"]).tolist()))
    if not poses: raise ValueError("No independently geometry-checked sparse waypoints")
    return poses, geometry["rejected"]


def standard_controls(geometry,surface_groups):
    """Use the same control indices as the standard waypoint draft.

    Void-plane points are not independent CAD hits; retain those only in the
    verified standard guide. Keep original stroke/point identity for Finish.
    """
    poses=[]
    for si,stroke in enumerate(geometry["strokes"]):
        patch=int(stroke["patch_id"]);points=stroke["points"]
        real=[i for i,p in enumerate(points) if p["face"]>=0]
        if not real:continue
        indexes=sorted({real[0],real[-1],*(i for i in stroke["control_indices"] if points[i]["face"]>=0)})
        for i in indexes:
            p=points[i]
            pose=dict(pose_id=len(poses)+1,surface_id=patch,group_id=int(surface_groups[patch]),
                face=int(p["face"]),nozzle_mm=np.asarray(p["nozzle"]).tolist(),
                surface_mm=np.asarray(p["surface"]).tolist(),quat_xyzw=np.asarray(p["quat"]).tolist(),
                standard_stroke_index=si,standard_point_index=i)
            if stroke.get("internal") or str(stroke.get("pattern","")).startswith("internal_"):
                pose["_internal_bore_route"]=True
            poses.append(pose)
    return poses


def generate_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,*,
                             surface_groups,methods,tilt_deg,stop,progress_callback,
                             geometry_callback=lambda _:None,legacy=False,side_vertical=None,hole_entry_views=None,side_view=None,side_conveyor=None,side_pattern="vertical"):
    if side_pattern=="auto_side" and any(m in ("visible_side","side_surface") for m in methods.values()):
        from core.side_scope import require_planning
        require_planning()
    if legacy:
        return _legacy_sparse_controls(vertices,faces,labels,allowed,selected,profile,spacing,
            surface_groups=surface_groups,methods=methods,tilt_deg=tilt_deg,stop=stop,
            progress_callback=progress_callback)
    if side_view is not None:
        methods={p:("visible_side" if m=="side_surface" else m) for p,m in methods.items()}
    from core.atx_special_guides import generate as generate_special
    special_poses,guides,groups,design_methods=generate_special(vertices,faces,labels,allowed,selected,
        profile,spacing,surface_groups,methods,hole_entry_views,stop,progress_callback,side_view=side_view,side_conveyor=side_conveyor,side_pattern=side_pattern,tilt_deg=tilt_deg)
    consumed={p for g in guides for p in g["surface_ids"]}
    regular=[p for p in selected if p in groups and p not in consumed]

    # All Hole/Flange patches in this ATX selection share one method group ID.
    # Special guides already own their merged method ID; standard internal
    # circular-bore patches receive one new ID across all selected patches.
    def method_for_surface(value):
        value=str(value).strip().lower().replace("-","_").replace(" ","_")
        if value in ("hole","bore","internal","internal_bore","internal_circular","hole_method"):
            return "hole"
        if value in ("flange","flange_side","flange_face","flange_method"):
            return "flange"
        return None

    special_method_group_ids={}
    for guide in guides:
        method=method_for_surface(guide["kind"])
        if method in ("hole","flange"):
            gid=int(guide["group_id"])
            if method in special_method_group_ids and special_method_group_ids[method]!=gid:
                raise ValueError(f"ATX {method.title()} guides must share one method group ID.")
            special_method_group_ids[method]=gid
    regular_method_patches={}
    for patch in regular:
        method=method_for_surface(design_methods.get(patch,methods.get(patch,"")))
        if method not in ("hole","flange"):
            continue
        if method in special_method_group_ids:
            raise ValueError(
                f"ATX cannot mix special and standard {method.title()} guides in one method group. "
                "Select one continuous guide representation and regenerate."
            )
        regular_method_patches.setdefault(method,set()).add(patch)

    method_group_ids=dict(special_method_group_ids)
    used_method_ids=set(special_method_group_ids.values())
    regular_method_surfaces={p for patches in regular_method_patches.values() for p in patches}
    other_group_ids={int(groups[p]) for p in groups if p not in regular_method_surfaces}
    next_method_group=max((int(g) for g in groups.values()),default=0)+1
    for method,patches in sorted(regular_method_patches.items()):
        candidates={int(groups[p]) for p in patches if p in groups}
        candidate=next(iter(candidates)) if len(candidates)==1 else None
        if (candidate is not None and candidate not in other_group_ids
                and candidate not in used_method_ids):
            gid=candidate
        else:
            while next_method_group in set(map(int,groups.values())) or next_method_group in used_method_ids:
                next_method_group+=1
            gid=next_method_group
            next_method_group+=1
        method_group_ids[method]=gid
        used_method_ids.add(gid)
        for patch in patches:
            groups[patch]=gid

    geometry={"strokes":[],"rejected":{},"coverage":{"patches":{}}}
    if regular:
        geometry,*_=generate_standard_geometry(vertices,faces,labels,allowed,regular,profile,spacing,
        cancel=stop,progress_callback=progress_callback,methods={p:design_methods[p] for p in regular},
        geometry_tilt_deg=tilt_deg,surface_groups={p:groups[p] for p in regular},side_vertical=side_vertical)

    # Auto-detected internal-bore strokes are also one Hole method. Normalize
    # all their patches to one stable group ID before converting controls.
    internal_patches={int(stroke["patch_id"]) for stroke in geometry.get("strokes",[])
                      if stroke.get("internal")}
    exterior_patches={int(stroke["patch_id"]) for stroke in geometry.get("strokes",[])
                      if not stroke.get("internal")}
    mixed_internal_patches=internal_patches & exterior_patches
    if mixed_internal_patches:
        raise ValueError(
            "ATX selected surfaces mix internal-bore and exterior strokes. "
            "Separate the Hole method from exterior painting before generating the route."
        )
    if internal_patches:
        if "hole" in special_method_group_ids:
            raise ValueError(
                "ATX cannot mix special Hole guides and standard internal-bore strokes "
                "in one method. Select one continuous Hole representation."
            )
        if not internal_patches.issubset(groups):
            raise ValueError("Internal-bore ATX geometry references an unknown surface group.")
        candidates={int(groups[p]) for p in internal_patches}
        candidate=next(iter(candidates)) if len(candidates)==1 else None
        other_group_ids={int(groups[p]) for p in groups if p not in internal_patches}
        used_method_ids=set(special_method_group_ids.values())
        if (candidate is not None and candidate not in other_group_ids
                and candidate not in used_method_ids):
            hole_group=candidate
        else:
            next_method_group=max((int(g) for g in groups.values()),default=0)+1
            while next_method_group in other_group_ids or next_method_group in used_method_ids:
                next_method_group+=1
            hole_group=next_method_group
        for patch in internal_patches:
            groups[patch]=hole_group

    poses=standard_controls(geometry,groups)
    for p in special_poses:
        p["pose_id"]=len(poses)+1
        poses.append(p)
    geometry["effective_surface_groups"]=groups
    geometry["effective_surface_methods"]=design_methods
    if guides:
        geometry["special_guides"]=guides
    if not poses:raise ValueError("Standard waypoint generation produced no checked surface controls.")
    geometry_callback(geometry)
    for patch in selected:
        count=sum(p["surface_id"]==patch for p in poses)
        progress_callback(f"[ATX] Surface {patch}: {count} standard sparse controls.")
    return poses,geometry["rejected"]


def manual_group_records(raw,group_id,to_product):
    """Convert the existing saved mouse controls, without materializing a route."""
    import copy
    rows=[]
    for pose in raw:
        if pose.get("_stroke_break",False):continue
        local=to_product(copy.deepcopy(pose))
        rows.append(dict(group_id=group_id,face_index=int(pose["cell_id"]),
            nozzle_point_product=local["nozzle_point"],
            surface_point_product=local["surface_point"],
            quaternion_product_xyzw=local["quaternion_xyzw"],
            _is_control_point=True,_hole_route=bool(pose.get("_hole_route",False))))
    return rows


def manual_controls(records,factor,vertices,faces,labels,allowed,profile,spacing,tilt,stop):
    """Use existing mouse-drawn controls, in drawing order, with CAD checks."""
    controls=[r for r in records if r.get("_is_control_point",True)]
    if len(controls)<2:
        raise ValueError("Draw and save at least two manual control points.")
    poses=[]
    for r in controls:
        stop()
        face=int(r["face_index"])
        hole=r.get("_hole_route") is True and face==-1
        if not hole and (not 0<=face<len(faces) or not allowed[face]):
            raise ValueError("Manual ATX requires a real paintable CAD hit for every exterior control.")
        if not hole and (r.get("_hole_route") or r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"):
            raise ValueError("Use automatic ATX for explicit internal bore surface routes.")
        poses.append(dict(pose_id=len(poses)+1,surface_id=-1 if hole else int(labels[face]),group_id=int(r["group_id"]),
            face=face,nozzle_mm=(np.asarray(r["nozzle_point_product"],float)*factor).tolist(),
            surface_mm=(np.asarray(r["surface_point_product"],float)*factor).tolist(),
            quat_xyzw=np.asarray(r["quaternion_product_xyzw"],float).tolist(),
            **({"hole_route":True} if hole else {})))
    validate_manual_controls(poses,vertices,faces,labels,allowed,profile,spacing,tilt,stop,normalize=True)
    return poses


MANUAL_RAY_DISTANCE_ALLOWANCE_MM = .5
# Compatibility: the UI uses this only to detect edits to the original
# drawn group after scanning, not to constrain the real CAD hit.
MANUAL_HIT_TOLERANCE_MM = .5

def validate_manual_controls(poses,vertices,faces,labels,allowed,profile,spacing,tilt,stop,*,normalize=False):
    from core.atx_group_connection import ConnectionSearch
    from core.atx_anchor_recovery import exact_anchor
    if len(poses)<2 or len({p["group_id"] for p in poses})!=1:
        raise ValueError("Manual ATX scans one drawn group at a time.")
    if any(p.get("hole_route") is True for p in poses):
        if not all(p.get("hole_route") is True and p["face"]==p["surface_id"]==-1 for p in poses):
            raise ValueError("Save insertion-plane controls as their own group.")
        for p in poses:
            stop()
            n=np.asarray(p["nozzle_mm"],float); h=np.asarray(p["surface_mm"],float)
            q=np.asarray(p["quat_xyzw"],float)
            if (n.shape!=(3,) or h.shape!=(3,) or q.shape!=(4,) or
                    not np.isfinite(np.r_[n,h,q]).all() or abs(np.linalg.norm(q)-1)>1e-5
                    or not np.allclose(n,h,atol=1e-6,rtol=0)):
                raise ValueError("Invalid hole insertion-plane control.")
        return None # No exterior surface projection; ATX still checks IK and scene collision.
    # Raw manual drawings can aim at any currently paintable CAD patch,
    # even when it differs from the mouse-picked patch. Replays remain
    # restricted to the canonical patches recorded during the manual scan.
    eligible=np.asarray(allowed,bool)&(np.asarray(labels)>=0)
    patches=set(np.asarray(labels)[eligible].tolist()) if normalize else {p["surface_id"] for p in poses}
    search=ConnectionSearch(vertices,faces,labels,allowed,patches,
        profile,spacing,tilt,stop)
    # Preserve the existing manual interpolation distance allowance, using
    # the configured cosine before disabling the incidence-angle gate.
    search.maximum=max(search.maximum,search.minimum/max(search.cos,1e-6)+MANUAL_RAY_DISTANCE_ALLOWANCE_MM)
    # The operator supplies the nozzle orientation in manual mode. Do not
    # constrain it to the automatic CAD-normal tilt cone, during capture,
    # saved-catalogue replay, or manual path connection. Actual ray hits,
    # minimum clearance and complete-mesh sprayer collision remain mandatory.
    # This is not a coating-quality or robot-motion certification.
    search.cos=-1.0
    for p in poses:
        stop()
        # Raw manual picks are metadata, not a second geometric constraint.
        # Recast the unchanged TCP/axis on the full CAD; the actual first hit
        # must pass all physical checks and belong to a paintable patch.
        nozzle=np.asarray(p["nozzle_mm"],float)
        quat=np.asarray(p["quat_xyzw"],float)
        target=np.asarray(p["surface_mm"],float)
        prefix=f"Manual ATX control {p['pose_id']}"
        if (nozzle.shape!=(3,) or target.shape!=(3,) or quat.shape!=(4,)
                or not np.isfinite(np.r_[nozzle,target,quat]).all()
                or abs(np.linalg.norm(quat)-1)>1e-5):
            raise ValueError(prefix+": invalid TCP, target or quaternion.")
        face=int(p["face"])
        if not 0<=face<len(search.ok) or not search.ok[face] or search.labels[face]!=p["surface_id"]:
            raise ValueError(prefix+": invalid selected CAD face. Adjust this control and retry.")
        from scipy.spatial.transform import Rotation
        axis=Rotation.from_quat(quat).as_matrix()[:,2]
        # Manual controls may use a longer spray distance than the automatic
        # setting. Search the complete forward CAD extent, not an arbitrary
        # standoff cap. Only expand the connection range to a real hit.
        ray_end=float(np.max((search.v-nozzle)@axis))+1e-3
        hit=search.surface.first_hit(nozzle,nozzle+axis*ray_end) if ray_end>0 else None
        hit_eligible=hit is not None and 0<=hit[1]<len(eligible) and eligible[hit[1]]
        if not hit_eligible:
            # A ray miss or impact on a nonpaintable face can still be
            # scanned for IK and collision, but is not a verified paint target.
            # Recheck saved pose-only markers; never infer them on reload.
            reason="NO_CAD_HIT" if hit is None else "NONPAINTABLE_CAD_HIT"
            if normalize or p.get("manual_pose_only") is True:
                if not normalize and p.get("manual_pose_only_reason","NO_CAD_HIT")!=reason:
                    raise ValueError(prefix+": saved pose-only reason does not match the actual CAD ray. Rerun manual ATX.")
                if (search.surface.closest_point(nozzle)[2]<search.minimum-1e-6
                        or search.clearance.too_close(nozzle,p["surface_id"],search.minimum)):
                    raise ValueError(prefix+": insufficient physical clearance. Adjust this control and retry.")
                if search.surface.collides(nozzle,axis):
                    raise ValueError(prefix+": sprayer body intersects CAD. Adjust this control and retry.")
                p["manual_pose_only"]=True
                p["manual_pose_only_reason"]=reason
                continue
        elif p.get("manual_pose_only") is True:
            raise ValueError(prefix+": saved pose-only marker does not match the actual CAD ray. Rerun manual ATX.")
        else:
            search.maximum=max(search.maximum,float(np.linalg.norm(hit[0]-nozzle)))
        if normalize:
            # No distance/normal-offset limit between the mouse pick and the
            # real spray hit. Preserve the original pick for diagnostics,
            # but use only the checked CAD hit in subsequent planning.
            witness=search.witness(nozzle,quat)
            if witness is not None:
                if (np.linalg.norm(np.asarray(witness["surface_mm"])-target)>1e-4
                        or p["face"]!=witness["face"]):
                    p["manual_pick_mm"]=target.tolist()
                    p["manual_pick_face"]=p["face"]
                    p["manual_pick_surface_id"]=p["surface_id"]
                p["surface_mm"]=witness["surface_mm"]
                p["face"]=witness["face"]
                p["surface_id"]=witness["surface_id"]
                continue
        elif hit_eligible and search.labels[hit[1]]==p["surface_id"] and exact_anchor(p,search) is not None:
            # Saved catalogues and downstream replay stay strict.
            continue
        if hit is None:reason="saved control has no checked CAD impact; rerun manual ATX"
        else:
            point,face=hit
            gap=float(np.linalg.norm(point-nozzle))
            error=float(np.linalg.norm(point-target))
            if not search.ok[face] or (not normalize and search.labels[face]!=p["surface_id"]):
                reason="first CAD hit is outside the recorded paintable patch"
            elif gap<search.minimum-1e-6 or search.surface.closest_point(nozzle)[2]<search.minimum-1e-6:
                reason=f"insufficient physical clearance (ray gap {gap:.3f} mm; minimum {search.minimum:.3f} mm)"
            elif gap>search.maximum+1e-6:
                reason=f"ray gap {gap:.3f} mm exceeds approved standoff {search.maximum:.3f} mm"
            elif search.surface.collides(nozzle,axis):reason="sprayer body intersects CAD"
            elif search.clearance.too_close(nozzle,search.labels[face],search.minimum):reason="adjacent CAD clearance is insufficient"
            else:reason=f"recorded target differs from the checked CAD hit by {error:.3f} mm"
        raise ValueError(prefix+": "+reason+". Adjust this control and retry.")
    return search


def generate_and_scan(vertices,faces,labels,allowed,selected,profile,spacing,product,robot,motion,
                      cancel_event, *, directory,surface_groups,methods,tilt_deg,progress_callback,preview_callback=lambda _:None,manual_records=None,manual_factor=1.,side_speed_bounds=None,robot_name="robot1",hole_entry_views=None,side_view=None,side_pattern="vertical"):
    def stop():
        if cancel_event.is_set(): raise RuntimeError("ATX cancelled")
    if robot_name not in ("robot1","robot2","robot3"): raise ValueError("Unsupported ATX robot")
    if side_pattern=="auto_side" and any(m in ("visible_side","side_surface") for m in methods.values()):
        from core.side_scope import require_planning
        require_planning()
    standard_geometry=[]
    auto_cache={}
    def controls(*args,**kwargs):
        if side_pattern!="auto_side":
            return generate_sparse_controls(*args,**kwargs)
        from core.auto_side import scan_with_cache
        return scan_with_cache(auto_cache,generate_sparse_controls,*args,**kwargs)
    if side_view is not None and manual_records is None:
        methods={p:("visible_side" if m=="side_surface" else m) for p,m in methods.items()}
    side_config=None
    side_conveyor=None
    if manual_records is None and "visible_side" in methods.values():
        from core.visible_side_conveyor import config
        side_conveyor=config(product,motion,side_speed_bounds)
        if side_pattern in ("robot_sync","powder_sync","auto_side"):
            side_conveyor.update(d1_skip=0,robot_base=np.asarray(robot).tolist(),product_frame=np.asarray(product).tolist(),
                                 grid_step_m=float(motion["workspace_x_resolution_mm"])/1000.,workspace=[float(motion["workspace_x_min_m"]),float(motion["workspace_x_max_m"])])
    if manual_records is None and "side_surface" in methods.values():
        from core.atx_side_surface import schedule_config,separate_side_assignments
        side_config=schedule_config(motion,side_speed_bounds)
        separated=separate_side_assignments(surface_groups,methods)
        for patch in sorted(separated):
            if separated[patch]!=surface_groups[patch]:
                progress_callback(f"[ATX] Side surface {patch}: automatically reassigned "
                                  f"Group {surface_groups[patch]} → {separated[patch]}; "
                                  "original Circle, Edge and Hole groups retained.")
        surface_groups=separated
    if manual_records is None:
        poses,rejected=controls(vertices,faces,labels,allowed,selected,profile,spacing,
            surface_groups=surface_groups,methods=methods,tilt_deg=tilt_deg,stop=stop,progress_callback=progress_callback,
            geometry_callback=standard_geometry.append,side_vertical=np.asarray(product)[:3,:3].T@[0.,0.,1.],
            hole_entry_views=hole_entry_views,side_view=side_view,side_conveyor=side_conveyor,side_pattern=side_pattern)
        if standard_geometry and standard_geometry[0].get("special_guides"):
            surface_groups=standard_geometry[0]["effective_surface_groups"]
            methods=standard_geometry[0]["effective_surface_methods"]
            selected=sorted(surface_groups)
    else:
        poses=manual_controls(manual_records,manual_factor,vertices,faces,labels,allowed,profile,spacing,tilt_deg,stop)
        rejected=0
        selected=sorted({p["surface_id"] for p in poses})
        surface_groups={p["surface_id"]:p["group_id"] for p in poses}
        methods={p:"auto" for p in selected}
    stop()
    # Emit exactly the sparse standard CAD poses that will be scanned.  The
    # GUI owns all rendering; this worker never touches Qt or VTK widgets.
    preview_callback(poses)
    pose_only=[p["pose_id"] for p in poses if p.get("manual_pose_only") is True]
    if pose_only:
        progress_callback("[ATX] Manual pose-only controls (no approved paintable CAD impact): "+
            ", ".join(map(str,pose_only))+". IK and collision scan will proceed; these controls are not verified painting targets.")
    reassigned=[p for p in poses if "manual_pick_surface_id" in p and p["manual_pick_surface_id"]!=p["surface_id"]]
    if reassigned:
        progress_callback("[ATX] Manual controls reassigned to actual paintable CAD patches: "+
            ", ".join(f'{p["pose_id"]}: {p["manual_pick_surface_id"]} → {p["surface_id"]}' for p in reassigned))
    progress_callback(f"[ATX] {'Manual' if manual_records is not None else 'Standard'} waypoints prepared ({len(poses)}); automatically starting independent X analysis.")
    stop()
    directory=Path(directory)
    hole_ik_only=manual_records is not None and all(p.get("hole_route") is True for p in poses)
    request=dict(hole_ik_only=hole_ik_only,product=np.asarray(product).tolist(),robot=np.asarray(robot).tolist(),poses=poses,
        lo=float(motion["workspace_x_min_m"]),hi=float(motion["workspace_x_max_m"]),
        step=float(motion["workspace_x_resolution_mm"])/1000.,
        workers=min(8,max(1,int(os.environ.get("AUBO_ATX_WORKERS","4")))),
        budget_s=float(os.environ.get("AUBO_ATX_BUDGET_S","240")))
    if robot_name in ("robot2","robot3"): request["robot_name"]=robot_name
    if not np.isfinite(request["budget_s"]) or request["budget_s"]<=0:
        raise ValueError("ATX budget must be a positive finite number of seconds")
    progress_callback(f"[ATX] {len(poses)} sparse {'hole insertion-plane' if hole_ik_only else 'CAD/design'} controls; no trajectory interpolation")
    aubo_mode=os.environ.get("AUBO_PAINTING_MODE")=="1"
    if aubo_mode:
        from core.aubo_atx import run_scan, validate_profile
        validate_profile(profile)
        request["robot_name"]=robot_name
        from core import compute_backend  # shared reachability import path
        from Electrostatic_Pose import mode,cone_limit
        if mode()=="adaptive":
            cone=float(profile["spray_cone_angle_deg"]);cone_limit(cone)
            request["electrostatic_cone_deg"]=cone
        result=run_scan(request,vertices,faces,directory,cancel_event,progress_callback)
        if side_conveyor is not None and side_pattern in ("robot_sync","powder_sync","auto_side"):
            # Retry a different complete clock/depth only after all sampled
            # placements of the previous candidate failed. Share scan budget.
            auto=side_pattern=="auto_side"
            failure="No complete ATX station"
            for skip in range(1,6 if auto else 3):
                ids={i for i,p in enumerate(poses) if "d1_time_s" in p}
                if not ids or result.get("interruption_reason"):
                    failure=result.get("interruption_reason") or failure
                    break
                if any(
                    ids.issubset({r["pose_index"] for r in station["solutions"] if "d1_ratio" in r})
                    for station in result["stations"]):
                    if not auto:break
                    from core.auto_side import validate_side,Rejected
                    try:
                        result["_auto_side_output"]=validate_side(result,standard_geometry[0],poses,
                            vertices,faces,labels,allowed,profile,spacing,product,robot,motion,
                            tilt_deg,directory,robot_name,cancel_event,progress_callback)
                        stop()
                        progress_callback("[F AUTO] ATX, moving AT2 and painting-only AT4 passed.")
                        break
                    except Rejected as exc:
                        stop()
                        failure=str(exc)
                        progress_callback("[F AUTO] "+failure)
                if auto and (skip>=5 or skip>=len(auto_cache["bank"][0])):break
                request["budget_s"]-=float(result["elapsed_s"])
                if request["budget_s"]<=0:break
                stop()
                progress_callback(f"[{side_pattern}] Trying alternative {skip}.")
                cfg=dict(side_conveyor,d1_skip=skip)
                geometry=[]
                try:
                    trial,loss=controls(vertices,faces,labels,allowed,selected,profile,spacing,
                        surface_groups=surface_groups,methods=methods,tilt_deg=tilt_deg,stop=stop,
                        progress_callback=progress_callback,geometry_callback=geometry.append,
                        side_vertical=np.asarray(product)[:3,:3].T@[0.,0.,1.],hole_entry_views=hole_entry_views,
                        side_view=side_view,side_conveyor=cfg,side_pattern=side_pattern)
                except ValueError as exc:
                    if not str(exc).startswith(("D1: no full vertical passage","E: no complete candidate","F AUTO: no complete candidate")):raise
                    break
                preview_callback(trial)
                request["poses"]=trial
                result=run_scan(request,vertices,faces,directory,cancel_event,progress_callback)
                standard_geometry,poses,rejected,side_conveyor=geometry,trial,loss,cfg
            if auto and "_auto_side_output" not in result:
                raise ValueError("F AUTO: no validated side passage. "+failure)
    else:
        with tempfile.TemporaryDirectory(prefix=robot_name+"_atx_") as tmp:
            root=Path(tmp)
            req=root/"request.json"; mesh=root/"mesh.npz"; output=root/"result.json"; cancel=root/"stop"
            req.write_text(json.dumps(request,allow_nan=False),encoding="utf-8")
            np.savez(mesh,vertices=vertices,faces=faces)
            script=[directory/"ATX_Pose_Feasibility.py",req,mesh,output,cancel]
            if robot_name in ("robot2","robot3"): script.insert(0,directory/f"{robot_name.capitalize()}_Analysis.py")
            from core.robot3_stationary import stationary_environment
            runtime=Robot1ReachabilityRuntime(directory.parent)
            python,env=stationary_environment(runtime,directory,progress_callback,stage="ATX",robot_name=robot_name)
            stop()
            cmd=runtime.sourced_command([python,"-u",*script])
            env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
            with open(root/"log","w",encoding="utf-8") as log, open(root/"log","r",encoding="utf-8",errors="replace") as reader:
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
                tail=[]
                try:
                    while proc.poll() is None:
                        if cancel_event.is_set(): cancel.touch()
                        for line in reader.readlines():
                            tail.append(line); tail=tail[-30:]
                            progress_callback(line.rstrip())
                        time.sleep(.1)
                finally:
                    # Never kill while a temporary collision scene may be active.
                    if proc.poll() is None:
                        cancel.touch(); proc.wait()
                for line in reader.readlines():
                    tail.append(line); progress_callback(line.rstrip())
                stop()
                if proc.returncode or not output.is_file():
                    raise RuntimeError("ATX failed; no feasibility result:\n"+"".join(tail[-20:]))
            result=json.loads(output.read_text(encoding="utf-8"))
    if hole_ik_only and (result.get("status")!="ATX_HOLE_IK_PROVISIONAL" or result.get("collision_validation")!="DEFERRED_TO_AT2"):
        raise RuntimeError("Hole ATX worker did not identify provisional IK results; update both application and reachability scripts.")
    if not aubo_mode and robot_name in ("robot2","robot3"):
        expected=[f"legacy7_{robot_name}_left_joint{i}" for i in range(1,8)]
        if result.get("joint_names")!=expected: raise RuntimeError(f"{robot_name} ATX returned the wrong joint model")
        result["robot_name"]=robot_name
    if side_conveyor is not None:
        result["side_conveyor"]=side_conveyor
        result["side_pattern"]=side_pattern
    result["geometry_rejections"]=rejected
    result["selected_surface_ids"]=list(map(int,selected))
    result["selected_group_ids"]=sorted({int(surface_groups[p]) for p in selected})
    result["surface_groups"]={str(p):int(surface_groups[p]) for p in selected}
    result["surface_methods"]={str(p):methods[p] for p in selected}
    result["product_world_transform"]=request["product"]
    result["robot_world_transform"]=request["robot"]
    result["control_generation"]="Standard geometry and coverage repair; sparse control scan"
    if manual_records is not None:
        result["control_generation"]=("Manual hole insertion-plane controls" if hole_ik_only else
            "Manual mixed CAD and pose-only controls" if pose_only else "Manual CAD controls")
        result["manual_controls"]=True
    if side_config is not None:
        result["_side_schedule"]=side_config
    if standard_geometry:
        if standard_geometry[0].get("special_guides"):
            from core.atx_special_guides import views_json
            result["hole_entry_views"]=views_json(hole_entry_views)
            if side_view is not None:
                result["side_view"]={k:(bool(v) if k=="parallel" else np.asarray(v).tolist()) for k,v in side_view.items()}
            result["control_generation"]="Exact camera-visible side / Flange / Hole and standard sparse control scan"
        result["_standard_geometry"]=standard_geometry[0]
        result["standard_geometry_coverage"]={str(p):100.*v["covered_mm2"]/v["area_mm2"]
            for p,v in standard_geometry[0]["coverage"]["patches"].items() if v["area_mm2"]>0}
    from core.atx_catalogue import context_signature
    result["reuse_context"]=context_signature(vertices,faces,labels,allowed,profile,spacing,tilt_deg)
    return result
