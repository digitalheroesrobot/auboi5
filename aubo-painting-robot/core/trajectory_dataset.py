"""Additive NPZ training schema. Source records remain authoritative for replay."""
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from core.f6_groups import GROUP
from core.trajectory_export_naming import inspection_validation_passed

VERSION = 1
POSE_KEYS = ("time_s", "origin_x_mm", "world_mm", "world_quat_xyzw", "spray_on")


def _mesh_id(vertices, faces):
    digest = hashlib.sha256()
    for array, dtype in ((vertices, "<f8"), (faces, "<i8")):
        a = np.ascontiguousarray(array, dtype=dtype)
        digest.update(np.asarray(a.shape, "<i8").tobytes())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _conditions(ctx, robot, mask, selected, source, views=None):
    # A mesh may have many different poses, robots, routes and re-timings.
    # Use one split key for every copy of that exact ordered mesh.
    count = len(ctx["faces"])
    labels = np.asarray(ctx.get("labels", np.full(count, -1)), np.int64)
    face_method = np.zeros(count, np.uint8)
    targets = []
    for kind, ids in sorted(selected.items(),key=lambda pair:GROUP[pair[0]]):
        ids = sorted(map(int, ids))
        targets.extend((GROUP[kind], i) for i in ids)
        if mask is not None:
            face_method[np.asarray(mask, bool) & np.isin(labels, ids)] = GROUP[kind]
    # Per-target entrance data is available only for view-dependent methods.
    entries = np.zeros((len(targets),10),float)
    known = np.zeros((len(targets),10),bool)
    for row, (_,label) in enumerate(targets):
        view = (views or {}).get(label) or {}
        for offset,key in ((0,"position_mm"),(3,"direction"),(6,"entrance_pick_mm"),(9,"parallel")):
            if view.get(key) is None:
                continue
            value = np.asarray(view[key],float).reshape(-1)
            if value.size==(1 if key=="parallel" else 3) and np.isfinite(value).all():
                entries[row,offset:offset+value.size] = value
                known[row,offset:offset+value.size] = True
    base = ctx.get("robot_base", ctx.get("bases", {}).get(robot))
    config = ctx.get("vertical_config")
    motion, requested, maximum = config or ({}, None, None)
    profile = ctx.get("profile", {})
    values = [motion.get("workspace_conveyor_speed_mm_s"), requested, maximum,
              motion.get("workspace_x_min_m"), motion.get("workspace_x_max_m"),
              profile.get("standoff_mm"), profile.get("spray_cone_angle_deg"),
              profile.get("overlap_percent"), ctx.get("spacing")]
    conditions = np.asarray(values, float)
    return dict(ml_version=VERSION, ml_source=source, ml_robot=str(robot or ""),
                ml_mesh_id=_mesh_id(ctx["vertices"], ctx["faces"]),
                ml_face_label=labels, ml_face_method=face_method,
                ml_entry_view=entries, ml_entry_known=known,
                ml_targets=np.asarray(targets, np.int64).reshape(-1, 2),
                ml_robot_base=np.asarray(base, float) if base is not None else np.empty((0,4)),
                ml_conditions=np.nan_to_num(conditions), ml_condition_known=np.isfinite(conditions),
                ml_condition_names=np.array(["conveyor_mm_s","requested_mm_s","maximum_mm_s",
                    "x_min_m","x_max_m","standoff_mm","cone_deg","overlap_percent","spacing_mm"]),
                ml_method_names=np.array(["transfer", *sorted(GROUP, key=GROUP.get)]),
                ml_profile_json=json.dumps(profile, default=lambda a:np.asarray(a).tolist()))


def _sequence(out, product, path, joints, names, method, phase, passed, reason):
    t, x, xyz, quat, spray = (np.asarray(path[k]) for k in POSE_KEYS)
    n = len(t)
    if (t.shape != (n,) or x.shape != (n,) or xyz.shape != (n,3) or quat.shape != (n,4)
            or spray.shape != (n,) or spray.dtype.kind != "b" or n<2
            or not np.isfinite(np.c_[t,x,xyz,quat]).all() or np.any(np.diff(t)<=0)
            or np.any(np.diff(x)<=0) or not np.allclose(np.linalg.norm(quat,axis=1),1,rtol=0,atol=1e-6)):
        raise ValueError("Invalid trajectory clock, pose or spray samples")
    product = np.asarray(product, float)
    # Product moves along world X. Its Y/Z translation and rotation stay fixed.
    relative = np.asarray(xyz,float) - 1000*product[:3,3]
    relative[:,0] = xyz[:,0] - x
    local = relative @ product[:3,:3]
    rotation = Rotation.from_matrix(product[:3,:3]).inv()*Rotation.from_quat(quat)
    local_q = rotation.as_quat()
    # Unwrap quaternion sign for learning while retaining the exact world witness.
    flips = np.sum(local_q[1:]*local_q[:-1],axis=1)<0
    local_q[1:] *= np.cumprod(np.where(flips,-1.,1.))[:,None]
    q = np.asarray(joints, float)
    has_joints = q.shape==(n,6) and np.isfinite(q).all()
    method = np.broadcast_to(method,(n,)).astype(np.uint8)
    phase = np.broadcast_to(phase,(n,)).astype(np.int32)
    interval = np.r_[phase[:-1]==phase[1:],False]
    out.update(ml_time_s=t.astype(float), ml_origin_x_mm=x.astype(float),
               ml_world_mm=xyz.astype(float), ml_world_quat_xyzw=quat.astype(float),
               ml_product_mm=local, ml_product_quat_xyzw=local_q,
               ml_spray_on=spray, ml_phase=phase, ml_method=method,
               ml_dt_s=np.r_[np.diff(t.astype(float)),0.],
               ml_interval_spray_on=interval & spray,
               ml_joints_rad=q if has_joints else np.empty((0,6)),
               ml_joint_names=np.asarray(names,dtype=str),
               ml_validated=bool(passed), ml_joint_validated=bool(passed and has_joints),
               ml_reason="" if passed else str(reason))
    return out


def inspection_fields(ctx, data, kind):
    report = data.get("six") or {}
    path = data.get("trajectory") or {}
    selected = ctx.get("selected")
    if selected is None:
        selected = data.get("selected_surface_ids", [])
        if kind=="hole":
            selected = [g["surface_id"] for g in data.get("holes", [])]
        elif kind=="large_opening" and data.get("entrance_label") is not None:
            selected = [data["entrance_label"]]
    out = _conditions(ctx, ctx.get("robot"), ctx.get("allowed"), {kind:selected}, "ATX",ctx.get("entry_views"))
    out["ml_kind"] = kind
    if kind=="large_opening" and data.get("selected_face_ids") is not None:
        out["ml_face_method"][np.asarray(data["selected_face_ids"],int)] = GROUP[kind]
    out["ml_robot_model"] = str(report.get("robot_model_sha256",""))
    out["ml_workplace"] = str(report.get("workplace_sha256",""))
    stages = report.get("stages") or {}
    out["ml_stages"] = np.asarray([-1 if stages.get(f"6-{i}") is None else
                                    int(stages[f"6-{i}"]) for i in range(1,10)],np.int8)
    reason = data.get("reason") or report.get("replay_error") or report.get("scene") or "Incomplete F6"
    names = []
    group = {}
    at4 = data.get("at4") or {}
    payload = at4.get("_export_payload")
    if payload:
        try:
            group = json.loads(payload[1])[0]
            if not isinstance(group,dict):group = {}
            names = group.get("joint_names", [])
            out["ml_robot_model"] = str(group.get("robot_model_sha256",out["ml_robot_model"]))
        except (IndexError, KeyError, TypeError, ValueError, AttributeError):
            pass  # Older inspection payloads may omit joint metadata.
    out["ml_motion_validated"] = bool(inspection_validation_passed(data) and path.get("met") is True
                                      and np.all(path.get("spray_on",False)))
    passed = out["ml_motion_validated"]
    if passed and data.get("coverage_verified") is False:
        passed, reason = False, "Unverified opening coverage"
    if kind=="visible_side" and "weights_mm2" in data:
        from core.side_coverage import inspection_masks, accepted
        percent = inspection_masks(data)["percent"]
        out["ml_side_coverage_percent"] = percent
        if passed and not accepted(percent):
            passed, reason = False, "Insufficient original Side coverage"
    out["ml_sample_source"] = "inspection"
    joints = report.get("joints_rad")
    try:
        # AT4 may resample the original F6 proposal. Never borrow joints from
        # another clock, even when both paths happen to have the same length.
        if out["ml_motion_validated"] and at4.get("at4_display") is not None:
            dense = at4["at4_display"]
            x = np.asarray(dense["origin_x_mm"],float)
            xyz = np.array(dense["display_mm"],float,copy=True)
            xyz[:,0] += x - 1000*ctx["product"][0,3]
            path = dict(dense,world_mm=xyz,spray_on=np.ones(len(x),bool))
            out["ml_sample_source"] = "AT4"
            joints = None
            if (group.get("time_s") is not None and group.get("world_x_m") is not None
                    and np.shape(group["time_s"])==x.shape==np.shape(group["world_x_m"])
                    and np.allclose(group["time_s"],path["time_s"],rtol=0,atol=1e-9)
                    and np.allclose(group["world_x_m"],x/1000,rtol=0,atol=2e-9)):
                joints = group.get("joints")
        return _sequence(out,ctx["product"],path,joints,names,
                         GROUP[kind],1,passed,reason)
    except (KeyError,TypeError,ValueError,IndexError) as exc:
        # A failed search can have no usable samples. Always keep its diagnostics.
        out.update(ml_validated=False,ml_joint_validated=False,ml_reason=f"{reason}: {exc}")
        return out


def station_fields(ctx, robot, mask, work, data, *, plan=None, transfers=None, metadata=None):
    views = dict(work.get("hole", (None, {}))[1])
    openings = {}
    if "large_opening" in work:
        ids, geometry = work["large_opening"]
        openings = geometry.get("entrances") or {i:geometry for i in ids}
        views.update(openings)
    out = _conditions(ctx,robot,mask,{k:v[0] for k,v in work.items()},
                      "ATXX" if plan is not None else "F6",views)
    for view in openings.values():
        if "shell_rows" in view:
            out["ml_face_method"][np.asarray(view["shell_rows"],int)] = GROUP["large_opening"]
    out["ml_robot_model"] = str((metadata or {}).get("robot_model_sha256",""))
    out["ml_workplace"] = str((metadata or {}).get("workplace_sha256",""))
    out["ml_sample_source"] = "AT5" if transfers is not None else "AT4"
    base = out["ml_robot_base"]
    if transfers is not None:
        # The legacy top-level arrays contain only AT4 paint groups, even when
        # the final CSV includes AT5 transfers. Use the actual final schedule.
        groups = json.loads(transfers["joints"])
        def joined(key):
            return np.concatenate([g[key] for g in groups])
        t, x, pose, q = map(joined, ("time_s","world_x_m","poses","joints"))
        spray = joined("spray_on").astype(bool)
        phase = np.repeat(np.arange(1,len(groups)+1), [len(g["time_s"]) for g in groups])
        methods = [GROUP[plan[i//2]["method"]] if i%2==0 else 0 for i in range(len(groups))]
        method = np.asarray(methods)[phase-1]
        out["ml_joint_velocity_rad_s"] = joined("joint_velocity_rad_s")
        out["ml_joint_acceleration_rad_s2"] = joined("joint_acceleration_rad_s2")
    else:
        t, x, pose, q = (data[k] for k in ("time_s","world_x_m","tcp_xyz_quat_xyzw","joints_rad"))
        method = data["group_id"]
        phase = np.cumsum(np.r_[True,method[1:]!=method[:-1]])
        spray = np.ones(len(t),bool)
    xyz = 1000*(pose[:,:3] @ base[:3,:3].T + base[:3,3])
    quat = (Rotation.from_matrix(base[:3,:3])*Rotation.from_quat(pose[:,3:])).as_quat()
    path = dict(time_s=t,origin_x_mm=1000*x,world_mm=xyz,world_quat_xyzw=quat,spray_on=spray)
    for candidate in plan or ():
        if "side_coverage_percent" in candidate:
            target="rear_flange" if candidate.get("method")=="rear_flange" else "side"
            out["ml_"+target+"_coverage_percent"] = float(candidate["side_coverage_percent"])
    out["ml_motion_validated"] = True
    verified = all(c.get("coverage_verified",True) and not c.get("unverified_openings")
                   for c in plan or ())
    return _sequence(out,ctx["product"],path,q,data["joint_names"],method,phase,
                     verified,"Unverified opening coverage")


def read_inspection(z, kind):
    """Read both generations. Never promote a training label to replay approval."""
    if "ml_version" in z and z["ml_version"].item()!=VERSION:
        raise ValueError("Unsupported trajectory dataset version")
    if "ml_version" in z and (z["ml_source"].item()!="ATX" or z["ml_kind"].item()!=kind):
        raise ValueError("Select an ATX inspection for the requested surface type")
    raw = json.loads(str(z["trajectory_json"].item()))
    if not isinstance(raw,dict):
        raise ValueError("No inspection trajectory in this archive")
    if "ml_version" in z and z["ml_sample_source"].item()=="inspection" and "ml_time_s" in z:
        for key in POSE_KEYS:
            samples = z["ml_"+key]
            if not np.array_equal(samples,raw[key]):
                raise ValueError(f"Inspection and training arrays disagree on {key}")
            raw[key] = samples
    return raw


def load_example(filename, *, require_joints=False, include_failed=False):
    """Load one variable-length example without pickle. No execution approval."""
    with np.load(filename,allow_pickle=False) as z:
        if "ml_version" not in z or z["ml_version"].item()!=VERSION:
            raise ValueError("Expected a version 1 trajectory training archive")
        if not include_failed and not z["ml_validated"].item():
            raise ValueError("Not a validated demonstration: "+str(z["ml_reason"].item()))
        if require_joints and not z["ml_joint_validated"].item():
            raise ValueError("No validated joint sequence")
        if (z["ml_source"].item()=="ATX" and z["ml_validated"].item()
                and z["ml_sample_source"].item()=="inspection"):
            read_inspection(z,z["ml_kind"].item())
        return {k:z[k] for k in z.files if k.startswith("ml_") or k in ("vertices_mm","faces","product")}


def training_pair(filename, *, joints=False):
    """Separate inference-time conditions from trajectory labels and diagnostics."""
    a = load_example(filename,require_joints=joints)
    inputs = ("vertices_mm","faces","product","ml_face_label","ml_face_method","ml_targets",
              "ml_entry_view","ml_entry_known","ml_robot_base","ml_conditions","ml_condition_known")
    targets = ["ml_time_s","ml_dt_s","ml_origin_x_mm","ml_product_mm","ml_product_quat_xyzw",
               "ml_method","ml_phase","ml_interval_spray_on"]
    if joints:
        targets.append("ml_joints_rad")
    if a["ml_robot_base"].shape!=(4,4) or not np.any(a["ml_face_method"]):
        raise ValueError("Missing robot base or selected mesh triangles")
    if joints and a["ml_joint_names"].shape!=(6,):
        raise ValueError("Missing joint order")
    n = len(a["ml_time_s"])
    if (n<2 or any(len(a[k])!=n or not np.isfinite(a[k]).all() for k in targets)
            or not np.all(np.diff(a["ml_time_s"])>0)
            or not np.allclose(np.diff(a["ml_time_s"]),a["ml_dt_s"][:-1],rtol=0,atol=1e-9)):
        raise ValueError("Inconsistent training sequence")
    metadata = ("ml_mesh_id","ml_robot","ml_robot_model","ml_workplace","ml_profile_json",
                "ml_sample_source","ml_joint_names","ml_condition_names","ml_method_names")
    return ({k:a[k] for k in inputs}, {k:a[k] for k in targets}, {k:a[k] for k in metadata})
