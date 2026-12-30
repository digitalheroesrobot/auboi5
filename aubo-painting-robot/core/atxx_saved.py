"""Import inspection geometry and clocks, never cached validation or joint solutions."""
import json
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
    steps = np.ceil(np.diff(t)/.01).astype(int)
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
            raw = read_inspection(z,kind)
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
    read_path(name, "large_opening", ctx, mask, set(selected))
    with np.load(name, allow_pickle=False) as z:
        info = json.loads(str(z["flange_json"]))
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


def read_path(filename, kind, ctx, mask, selected):
    with np.load(filename, allow_pickle=False) as z:
        def unpack(key):
            return json.loads(str(z[key].item()))

        if not (np.array_equal(z["faces"], ctx["faces"]) and
                z["vertices_mm"].shape == ctx["vertices"].shape and
                np.allclose(z["vertices_mm"], ctx["vertices"], atol=1e-6, rtol=0) and
                z["product"].shape == (4,4) and
                np.allclose(z["product"], ctx["product"], atol=1e-8, rtol=0)):
            raise ValueError("CAD mesh or product pose differs from this inspection")
        report = unpack("six_json")
        if not report or not report.get("passed") or not report["stages"].get("6-9"):
            raise ValueError("Choose a successful AT4 inspection")
        changed = None
        if kind == "visible_side":
            cycle = unpack("cycle_json")
            # Older inspectors reported a smaller denominator. Recompute from
            # original quadrature when present, never from the stored percentage.
            if "mask" in cycle and {"weights_mm2","excluded"} <= set(z.files):
                part = partition(z["weights_mm2"], cycle["mask"], z["excluded"])
                if not accepted(part["percent"]):
                    changed = "Saved Side coverage below 70% of original selection"
            if not np.isclose(cycle["cone_deg"], ctx["profile"]["spray_cone_angle_deg"], atol=1e-5):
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
                ids = info["selected_surface_ids"]
            else:
                if not info.get("open_orbit"):
                    raise ValueError("Expected an ATX large opening orbit")
                ids = info.get("entry_views", [info.get("entrance_label")])
            if set(map(int, ids)) != set(selected):
                raise ValueError("Saved surface IDs differ from the selected group")
        from core.trajectory_dataset import read_inspection
        raw = read_inspection(z,kind)
        path = {k:np.asarray(raw[k],float) for k in
                ("time_s","origin_x_mm","world_mm","display_mm","world_quat_xyzw")}
        spray = np.asarray(raw["spray_on"])
        if raw.get("met") is not True or spray.dtype != bool or spray.shape != path["time_s"].shape or not spray.all():
            raise ValueError("Expected a complete continuous spray-on group")
        path.update(met=True, spray_on=spray, rescheduled=True, executable=False)
        motion = ctx["vertical_config"][0]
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
        if kind == "visible_side" and report.get("joints_rad") is not None:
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


def validate_side(path, vertices, faces, profile, frame, base, config, robot, event, stop, progress):
    from core.aubo_preview import load_model
    from core.aubo_workplace import saved_bases
    from core.fast_paint_coverage import VTKSurface
    from core.side_replay import prepare
    from core.side_validation import clearance, validate
    root = Path(__file__).resolve().parents[2]
    surface = VTKSurface(vertices, faces, profile, 1., solid_gun=True)
    progress("ATXX · saved side path · checking CAD, saved joints and AT2–AT4")
    clearance(path, frame, surface, stop)
    def finish(report):
        spec, _ = load_model(root)
        return prepare(path, report, spec, robot, base, saved_bases(root), frame, config[0],
                       config[2], vertices, faces, surface, event, stop, progress)
    result = validate(path, frame, base, surface, profile, vertices, faces, robot,
                      event, stop, progress, motion=config[0], finalize=finish)
    if "_at4" not in result:
        raise ValueError(result.get("replay_error") or result.get("error") or result["scene"])
    return dict(at4=result.pop("_at4"), six=result, trajectory=path)
