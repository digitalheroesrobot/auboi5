"""Import inspection geometry and clocks, including untrusted joint hints for current validation."""
import json
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from core.side_coverage import accepted, partition

from core.side_motion import conveyor



def _replan_clock(path, x, frame, motion):
    """Reposition original TCP knots. No source joint solution is reused."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline
    x = np.asarray(x, dtype=float)
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    lo = 1000 * float(motion["workspace_x_min_m"])
    hi = 1000 * float(motion["workspace_x_max_m"])
    if (x.shape != path["origin_x_mm"].shape or not np.isfinite(x).all()
            or np.any(np.diff(x) <= 0) or x[0] < lo or x[-1] > hi):
        raise ValueError("Invalid ATXX proposed X clock")
    t = (x-lo)/speed
    xyz, quat = path["display_mm"], path["world_quat_xyzw"]
    steps = np.maximum(1,np.ceil(np.diff(t)/.010000001).astype(int))
    if (steps > 1).any():
        if steps.sum() > max(len(t)*4, 30000):
            raise ValueError("ATXX proposed clock exceeds sample budget")
        dense = np.r_[np.concatenate([np.linspace(a,b,n,endpoint=False)
                      for a,b,n in zip(t,t[1:],steps)]),t[-1]]
        xyz = CubicSpline(t,xyz,bc_type="natural")(dense)
        quat = RotationSpline(t,Rotation.from_quat(quat))(dense).as_quat()
        t, x = dense, lo + speed*dense
    world = xyz.copy()
    world[:,0] += x - 1000*frame[0,3]
    result = dict(path, time_s=t, origin_x_mm=x, display_mm=xyz, world_mm=world,
                  world_quat_xyzw=quat, spray_on=np.ones(len(t),bool), executable=False)
    conveyor(result,frame,motion)
    return result


class SideSelectionChanged(ValueError):
    """A valid inspection for a different set of triangles on this CAD."""


def prepare_side(ctx, mask, work, progress):
    """Resolve side ownership before choosing fixed windows or starting workers."""
    files = ctx.get("atxx_files") or {}
    name = files.get("visible_side")
    if not name or "visible_side" not in work:
        return ctx
    try:
        with np.load(name, allow_pickle=False) as z:
            preview = "side_stroke_proposal_v1" in z and "six_json" not in z
        if preview:
            from core.side_seed import read_seed
            read_seed(name)
            detail = "unverified preview · checking coverage and saved joints before IK"
        else:
            read_path(name, "visible_side", ctx, mask, work["visible_side"][0])
            return ctx
    except SideSelectionChanged as exc:
        detail = str(exc)
    except (KeyError, IndexError, TypeError, ValueError, OSError, AttributeError) as exc:
        raise ValueError(f"ATXX · visible_side NPZ rejected · {Path(name).name} · {exc}") from exc
    progress(f"ATXX · {Path(name).name} · {detail} · recalculating Side F6 for current selection")
    remaining = {k:v for k,v in files.items() if k != "visible_side"}
    return dict(ctx, atxx_files=remaining, atxx_side_seed=str(name) if preview else None)


OPENING_SET = frozenset(("large_opening", "hole", "flange"))


def opening_conflict(files):
    """Suggest placement from saved clocks only. Workers still validate every path."""
    if set(files) != OPENING_SET:
        return ""
    return clock_conflicts(files)


def clock_conflicts(files):
    windows = []
    for kind, filename in files.items():
        with np.load(filename, allow_pickle=False) as z:
            from core.trajectory_dataset import read_inspection
            raw = read_inspection(asset_fields(z,kind),kind)
            x = np.asarray(z["atxx_proposed_x_mm"] if "atxx_proposed_x_mm" in z
                           else raw["origin_x_mm"], dtype=float)
        if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
            raise ValueError(f"Invalid {kind} conveyor clock")
        windows.append((x[0], x[-1], kind))
    windows.sort()
    return ", ".join(f"{a[2]} / {b[2]}" for i, a in enumerate(windows)
                     for b in windows[i+1:] if b[0] <= a[1])


def opening_views(ctx, mask, selected):
    """Reuse only the product-local entrance choice, never a saved robot pose."""
    name = ctx["atxx_files"]["large_opening"]
    # Ownership and geometry are verified during source staging.
    with np.load(name, allow_pickle=False) as z:
        key="asset_large_opening_flange_json" if "asset_large_opening_flange_json" in z else "flange_json"
        info = json.loads(str(z[key]))
    views = info.get("entry_views") or {str(selected[0]): info.get("entry_view")}
    result = {}
    for i in selected:
        raw = views.get(str(i))
        if not raw:
            continue
        view = dict(parallel=bool(raw.get("parallel")))
        for key in ("direction", "position_mm", "entrance_pick_mm"):
            if key == "entrance_pick_mm" and raw.get(key) is None:
                continue
            value = np.asarray(raw.get(key), float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid saved opening {i} {key}")
            view[key] = value
        if np.linalg.norm(view["direction"]) < 1e-6:
            raise ValueError(f"Invalid saved opening {i} direction")
        result[i] = view
    return result


def read_path(filename, kind, ctx, mask, selected, *, recover=False, archive=None, other_targets=()):
    with (np.load(filename, allow_pickle=False) if archive is None else nullcontext(archive)) as z:
        def unpack(key):
            return json.loads(str(z[key].item()))

        if not (np.array_equal(z["faces"], ctx["faces"]) and
                z["vertices_mm"].shape == ctx["vertices"].shape and
                np.allclose(z["vertices_mm"], ctx["vertices"], atol=1e-6, rtol=0) and
                z["product"].shape == (4,4) and
                np.allclose(z["product"], ctx["product"], atol=1e-8, rtol=0)):
            raise ValueError("CAD mesh or product pose differs from this inspection")
        report = (unpack("six_json") if "six_json" in z else None) or {}
        stages = report.get("stages") or {}
        passed = bool(report.get("passed") and stages.get("6-9")
                      and not any(v is False for v in stages.values())
                      and z.get("ml_motion_validated",True))
        if not passed and not recover:
            raise ValueError("Choose a successful AT4 inspection")
        changed = None
        if kind in ("visible_side","rear_flange"):
            cycle = unpack("cycle_json")
            # Older inspectors reported a smaller denominator. Recompute from
            # original quadrature when present, never from the stored percentage.
            if "mask" in cycle and {"weights_mm2","excluded"} <= set(z.keys()):
                part = partition(z["weights_mm2"], cycle["mask"], z["excluded"])
                if not accepted(part["percent"]):
                    changed = "Saved Side coverage below 70% of original selection"
            if not recover and not np.isclose(cycle["cone_deg"], ctx["profile"]["spray_cone_angle_deg"], atol=1e-5):
                raise ValueError("Side spray cone differs from the saved inspection")
            target = mask & np.isin(ctx["labels"], list(selected))
            ids = np.flatnonzero(target)
            tri = ctx["vertices"][ctx["faces"][ids]]
            area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]),axis=1)
            samples = z["face_ids"]
            if (samples.ndim != 1 or samples.dtype.kind not in "iu" or not samples.size
                    or samples.min() < 0 or samples.max() >= len(mask)):
                raise ValueError("Invalid saved side triangles")
            saved = np.unique(samples).astype(np.intp)
            current = ids[area > 0]
            if not np.array_equal(saved, current):
                # Extra triangles alone can simply mean a changed Side selection.
                # Mixed ownership needs evidence from both active target sets.
                extra = np.setdiff1d(saved,current)
                if (recover and len(other_targets) and np.intersect1d(saved,current).size
                        and np.any(mask[extra] & np.isin(ctx["labels"][extra],list(other_targets)))):
                    raise ValueError("Ambiguous combined Side / Rear Flange archive. Supply separate inspections")
                def describe(rows):
                    labels = np.unique(ctx["labels"][rows])
                    return f"{len(rows)} triangles on current surface IDs {labels[:12].tolist()}" + (
                        " ..." if len(labels)>12 else "")
                changed = (f"Side target triangles changed · saved {len(saved)}, current {len(current)} · "
                           f"added {describe(np.setdiff1d(current,saved))} · "
                           f"removed {describe(np.setdiff1d(saved,current))}")
        else:
            info = unpack("hole_json" if kind == "hole" else "flange_json")
            if kind == "hole":
                ids = [g["surface_id"] for g in info["holes"]]
            elif kind == "flange":
                if info.get("open_orbit"):
                    raise ValueError("Opening inspection cannot be used as Flange")
                ids = info["selected_surface_ids"]
            else:
                if not info.get("open_orbit"):
                    raise ValueError("Expected an ATX large opening orbit")
                ids = info.get("entry_views", [info.get("entrance_label")])
            if set(map(int, ids)) != set(selected):
                raise ValueError("Saved surface IDs differ from the selected group")
        from core.trajectory_dataset import read_inspection
        source_kind = kind
        if kind=="rear_flange" and str(z.get("ml_kind",""))=="visible_side":
            source_kind="visible_side"  # Only after exact target triangle comparison.
        raw = read_inspection(z,source_kind)
        path = {k:np.asarray(raw[k],float) for k in
                ("time_s","origin_x_mm","world_mm","display_mm","world_quat_xyzw")}
        spray = np.asarray(raw["spray_on"])
        if (not recover and raw.get("met") is not True) or spray.dtype != bool or spray.shape != path["time_s"].shape or not spray.all():
            raise ValueError("Expected a complete continuous spray-on group")
        path.update(met=True, spray_on=spray, rescheduled=True, executable=False)
        motion = ctx["vertical_config"][0]
        if recover:
            if changed:
                raise SideSelectionChanged(changed)
            return prepare_asset(z,path,report,passed and raw.get("met") is True,ctx,kind,selected,filename)
        # Rebase time zero only. The saved X positions and time intervals stay fixed.
        x = path["origin_x_mm"]
        path["time_s"] = path["time_s"] - path["time_s"][0] + (
            x[0]-1000*motion["workspace_x_min_m"])/motion["workspace_conveyor_speed_mm_s"]
        conveyor(path, ctx["product"], motion)
        if "atxx_proposed_x_mm" in z.files:
            if kind not in ("hole", "flange"):
                raise ValueError("Only hole and flange support a proposed clock")
            return _replan_clock(path,z["atxx_proposed_x_mm"],ctx["product"],motion)
        if changed:
            raise SideSelectionChanged(changed)
        if report.get("joints_rad") is not None:
            path["_side_joints"] = report["joints_rad"]
        return path


def candidate(key, kind, bounds, root):
    from core import f6_station, integrated_f6
    from core.f6_cell import _event
    ctx, robot, mask, work = f6_station._inputs
    name = ctx["atxx_files"][kind]
    try:
        path = read_path(name, kind, ctx, mask, work[kind][0])
    except (KeyError, IndexError, TypeError, ValueError, OSError, AttributeError) as exc:
        raise ValueError(f"{kind} · {Path(name).name} · incompatible inspection: {exc}") from exc
    mean = np.linalg.norm(np.diff(path["display_mm"],axis=0),axis=1).sum()/np.ptp(path["time_s"])
    _event.atxx_path = path
    try:
        item = integrated_f6.candidate(key, kind, bounds, root, saved_mean=mean)
    finally:
        del _event.atxx_path
    if not np.allclose([item["start_mm"],item["end_mm"]], path["origin_x_mm"][[0,-1]], atol=1e-5, rtol=0):
        raise ValueError("AT4 changed the saved interval")
    return dict(item, inspection=Path(name).name)


def validate_side(path, vertices, faces, profile, frame, base, config, robot, event, stop, progress,
                  *, kind="visible_side", ownership=None):
    from core.aubo_preview import load_model
    from core.aubo_workplace import saved_bases
    from core.fast_paint_coverage import VTKSurface
    from core.side_replay import prepare
    from core.side_validation import clearance, validate
    root = Path(__file__).resolve().parents[2]
    padding=0.
    if kind in ("hole","large_opening"):
        from core.standard_special_patterns import HOLE_COLLISION_STEP_MM,HOLE_COLLISION_ANGLE_DEG
        gap=float(profile.get("gun_collision_clearance_mm",2.))
        length=float(profile.get("nozzle_length_mm",25.))+float(profile["gun_body_length_mm"])
        diameter=float(profile["gun_body_diameter_mm"])
        orifice=float(profile.get("nozzle_orifice_mm",1.4))
        if not np.isfinite([gap,length,diameter,orifice]).all() or min(gap,length,diameter,orifice)<0:
            raise ValueError("Invalid gun envelope")
        arm=length+max(diameter/2,orifice)+gap
        padding=gap+HOLE_COLLISION_STEP_MM/2+arm*np.deg2rad(HOLE_COLLISION_ANGLE_DEG)*.51+.05
        path["hole_guide"]=True
    surface = VTKSurface(vertices,faces,profile,1.,solid_gun=True,envelope_padding_mm=padding)
    if kind=="large_opening":
        from core.cavity_motion import closed_mesh
        surface.open_orbit=True
        if not closed_mesh(vertices,faces):
            surface.f6_mesh_warning="Unpaired CAD edges · collision checks cover supplied triangles only"
    elif kind=="flange":
        from core.flange_openings import bolt_openings
        surface.flange_openings=bolt_openings(vertices,faces,*ownership)
        path["flange_standoff_mm"]=float(profile["standoff_mm"])
    progress(f"ATXX · saved {kind} path · checking CAD, saved joints and AT2–AT4")
    clearance(path, frame, surface, stop)
    def finish(report):
        spec, _ = load_model(root)
        return prepare(path, report, spec, robot, base, saved_bases(root), frame, config[0],
                       config[2], vertices, faces, surface, event, stop, progress)
    result = validate(path, frame, base, surface, profile, vertices, faces, robot,
                      event, stop, progress, motion=config[0], finalize=finish)
    if "_at4" not in result:
        if result.get("scene")=="UNAVAILABLE":
            raise RuntimeError("ATXX validation unavailable · "+str(result.get("error","unknown")))
        raise ValueError(result.get("replay_error") or result.get("error") or result["scene"])
    return dict(at4=result.pop("_at4"), six=result, trajectory=path)


def prepare_asset(z,path,report,passed,ctx,kind,selected,filename):
    """Check the source independently of its destination or current robot."""
    motion,requested,maximum=ctx["vertical_config"]
    speed=float(motion["workspace_conveyor_speed_mm_s"])
    x,t=path["origin_x_mm"],path["time_s"]
    if t.ndim!=1 or len(t)<2 or x.shape!=t.shape or np.any(np.diff(t)<=0):
        raise ValueError("Missing ordered TCP clock")
    old_speed=float((x[-1]-x[0])/(t[-1]-t[0]))
    # A different workspace or conveyor must not invalidate product geometry.
    local=dict(motion,workspace_x_min_m=x[0]/1000,workspace_x_max_m=x[-1]/1000,
               workspace_conveyor_speed_mm_s=old_speed)
    conveyor(dict(path,time_s=t-t[0]),ctx["product"],local)
    changes=[]
    scale=1.
    conditions=z.get("ml_conditions")
    if conditions is not None and z["ml_condition_known"][1] and not np.isclose(conditions[1],requested):
        scale=float(conditions[1])/requested
        changes.append("painting speed")
    mean=np.linalg.norm(np.diff(path["display_mm"],axis=0),axis=1).sum()/np.ptp(t)
    if not np.isfinite([mean,scale]).all() or mean<=0 or scale<=0:
        raise ValueError("Invalid inspection painting speed")
    scale=max(scale,mean/maximum)
    if not np.isclose(old_speed,speed,rtol=0,atol=1e-8):
        changes.append("conveyor")
    if "ml_profile_json" in z and json.loads(str(z["ml_profile_json"]))!=json.loads(
            json.dumps(ctx["profile"],default=lambda a:np.asarray(a).tolist())):
        changes.append("tool / spray")
    robot=ctx.get("atxx_robot")
    if "ml_robot_base" in z and robot and not np.allclose(
            z["ml_robot_base"],ctx["bases"][robot],rtol=0,atol=1e-9):
        changes.append("installation")
    signature=report.get("robot_model_sha256") or str(z.get("ml_robot_model",""))
    if signature and ctx.get("atxx_model") and signature!=ctx["atxx_model"]:
        changes.append("robot / TCP")
    if conditions is not None and not np.isclose(conditions[2],maximum):
        changes.append("motion limits")
    reason=""
    if not passed:
        stages=report.get("stages") or {}
        stage=next((k for k,v in stages.items() if v is False),"AT4" if report.get("at2_passed") else "F6")
        if report.get("at2_passed") and not report.get("at3_samples"):
            stage="AT3"
        reason=stage+" · "+str(report.get("replay_error") or report.get("error") or report.get("scene") or "incomplete")[-250:]
    q=report.get("joints_rad")
    if q is None and str(z.get("ml_sample_source",""))=="inspection":
        q=z.get("ml_joints_rad")
    if q is not None:
        try:
            joints=np.asarray(q,float)
            if joints.shape==(len(t),6) and np.isfinite(joints).all():
                path["_side_joints"]=joints
        except (ValueError,TypeError):
            pass
    path.update(source_x=x.copy(),source_time=t.copy(),source_world=path["world_mm"].copy(),
                source_file=str(filename),source_passed=passed,source_reason=reason,
                source_selected=sorted(selected),source_changes=", ".join(changes),
                source_model=signature,source_profile=str(z.get("ml_profile_json","")),
                source_base=z.get("ml_robot_base",np.empty(0)),source_motion=z.get("ml_conditions",np.empty(0)),
                source_report=str(z.get("six_json","{}")))
    for key in ("cycle_json","weights_mm2","excluded","face_ids","ml_validated"):
        if key in z:
            path["source_"+key]=z[key]
    t=(t-t[0])*scale
    if "conveyor" in changes or scale!=1:
        x=x[0]+speed*t
        world=path["display_mm"].copy()
        world[:,0]+=x-1000*ctx["product"][0,3]
        path.update(origin_x_mm=x,world_mm=world)
    path["time_s"]=t+(x[0]-1000*motion["workspace_x_min_m"])/speed
    return path


def stage(ctx,mask,work,root,progress):
    """Snapshot each inspection once. Workers share immutable, pickle-free seeds."""
    sources={}
    files=ctx.get("atxx_files") or {}
    for kind in sorted(files,key=lambda k:k!="visible_side"):
        name=files[kind]
        try:
            with np.load(name,allow_pickle=False) as archive:
                if kind=="visible_side" and "side_stroke_proposal_v1" in archive and "six_json" not in archive:
                    from core.side_seed import read_seed
                    read_seed(name)
                    ctx["atxx_side_seed"]=str(name)
                    raise SideSelectionChanged("unverified Side preview")
                other = {"visible_side":"rear_flange","rear_flange":"visible_side"}.get(kind)
                other_targets = work[other][0] if other in work else ()
                path=read_path(name,kind,ctx,mask,work[kind][0],recover=True,
                               archive=asset_fields(archive,kind),other_targets=other_targets)
                np.savez(root/(kind+".seed.npz"),**path)
        except (KeyError,IndexError,TypeError,ValueError,OSError,AttributeError) as exc:
            detail=f"{kind} · {Path(name).name} · NPZ REJECTED · {exc}"
            if "Ambiguous combined" in str(exc) or "CAD mesh" in str(exc):
                raise ValueError(detail) from exc
            if kind!="visible_side" and not ctx.get("atxx_relocate",True):
                raise ValueError(detail+" · locked position cannot be established") from exc
            progress(detail+" · calculating fresh F6")
            continue
        x=path["origin_x_mm"]
        bounds=tuple(map(float,x[[0,-1]]))
        asset=f"{Path(name).name} · original {path['source_x'][0]:.6f}–{path['source_x'][-1]:.6f} mm"
        status=" · ".join(filter(None,(path["source_reason"],path["source_changes"]))) or "compatible"
        sources[kind]=dict(bounds=bounds,passed=path["source_passed"],asset=asset+" · "+status,
                           joints="_side_joints" in path)
    ctx["atxx_files"]={k:ctx["atxx_files"][k] for k in sources}
    return sources


def save_asset(data,item,ctx,mask,selected,views,root):
    """Embed original validated painting knots, never the AT5 transfer samples."""
    from core.f6_station import _json
    path,report=data["trajectory"],data["six"]
    kind=item["method"]
    item["joint_reuse"]=bool(report.get("saved_side_joints") and not report.get("local_repair"))
    keys=("time_s","origin_x_mm","world_mm","display_mm","world_quat_xyzw","spray_on","met")
    motion,request,maximum=ctx["vertical_config"]
    extra=dict(trajectory_json=_json({k:path[k] for k in keys}),
               six_json=_json({k:report.get(k) for k in ("passed","stages","joints_rad","robot_model_sha256")}),
               ml_profile_json=_json(ctx["profile"]),ml_robot_base=ctx["bases"][item["robot"]],
               ml_conditions=[motion["workspace_conveyor_speed_mm_s"],request,maximum],
               ml_condition_known=[True]*3)
    if kind in ("visible_side","rear_flange"):
        ids=np.flatnonzero(mask & np.isin(ctx["labels"],list(selected)))
        tri=ctx["vertices"][ctx["faces"][ids]]
        extra.update(cycle_json=_json(dict(cone_deg=ctx["profile"]["spray_cone_angle_deg"])),
                     face_ids=ids[np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>0])
    elif kind=="hole":
        extra["hole_json"]=_json(dict(holes=[dict(surface_id=i) for i in selected]))
    elif kind=="large_opening":
        entrances=views["entrances"] if len(selected)>1 else {next(iter(selected)):views}
        extra["flange_json"]=_json(dict(open_orbit=True,entry_views={
            int(i):{k:v for k,v in view.items() if k in ("direction","position_mm","parallel","entrance_pick_mm")}
            for i,view in entrances.items()}))
    else:
        extra["flange_json"]=_json(dict(selected_surface_ids=selected))
    np.savez(root/(item["key"]+".asset.npz"),**extra)


def asset_fields(archive,kind):
    prefix="asset_"+kind+"_"
    if prefix+"trajectory_json" not in archive:
        return archive
    fields={name[len(prefix):]:archive[name] for name in archive.files if name.startswith(prefix)}
    fields.update({k:archive[k] for k in ("vertices_mm","faces","product")})
    return fields


def repair_joints(raw,path,base,model,stop):
    """Try a short IK splice around a corrupt range. Full validation follows."""
    from Compute_Backend import batch_poses_cpu
    from Trajectory_Search import branches
    from core.side_motion import RESERVE_RAD
    from core.side_validation import JUMP,saved_solution
    from scipy.spatial.transform import Rotation
    q=np.asarray(raw,float)
    n=len(path["time_s"])
    if q.shape!=(n,6) or not np.isfinite(q).all() or n<4:
        return None
    xyz=(path["world_mm"]/1000-base[:3,3])@base[:3,:3]
    rot=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    p,r,*_=batch_poses_cpu(model,q,stop)
    bad=(np.linalg.norm(p-xyz,axis=1)>1e-6)|(np.linalg.norm(r-rot,axis=(1,2))>1.5e-6)
    bad|=np.any((q<model.lower+RESERVE_RAD)|(q>model.upper-RESERVE_RAD),axis=1)
    jumps=np.any(np.abs(np.diff(q,axis=0))>JUMP,axis=1)
    bad[:-1]|=jumps
    bad[1:]|=jumps
    ids=np.flatnonzero(bad)
    if not len(ids) or ids[-1]-ids[0]>=min(n//2,128):
        return None
    segment=slice(max(0,ids[0]-2),min(n,ids[-1]+3))
    for candidate in branches(model,xyz[segment],rot[segment],stop):
        stop()
        patched=q.copy()
        patched[segment]=candidate
        try:
            result=saved_solution(patched,path,base,model,stop)
        except ValueError:
            continue
        result["local_repair"]=True
        return result
    return None
