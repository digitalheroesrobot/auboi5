"""Station-specific CAD samples. A passing point never authorizes motion."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import os
import numpy as np

from core.flange_regions import _frame, _pose, visible_axes, category


def directions(normal):
    """Normal incidence, then two cones around the local surface normal."""
    x, y = _frame(normal)[:, :2].T
    yield -normal
    for tilt in np.radians([25., 47.]):
        for azimuth in np.arange(8) * np.pi / 4:
            tangent = np.cos(azimuth)*x + np.sin(azimuth)*y
            yield -np.cos(tilt)*normal + np.sin(tilt)*tangent


def summarize(ids, patches, weights, checks):
    ids, patches, weights = np.asarray(ids), np.asarray(patches), np.asarray(weights, float)
    if (not len(ids) or len(checks) != len(ids) or patches.shape != ids.shape
            or weights.shape != ids.shape or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Incomplete region report")
    for check in checks:
        if check["status"] == "point_pass":
            for key, size in (("q_rad", 6), ("axis", 3), ("nozzle_mm", 3)):
                value = np.asarray(check[key], float)
                if value.shape != (size,) or not np.isfinite(value).all():
                    raise ValueError("Invalid MoveIt witness")
            if not np.isfinite(check["margin_rad"]) or check["margin_rad"] < 0:
                raise ValueError("Invalid joint margin")
        elif check["status"] != "unresolved" or not check["failures"]:
            raise ValueError("Unverified sample")
    groups = np.array([category(c) for c in checks])
    passed = groups == "Passed"
    faces, inverse = np.unique(ids, return_inverse=True)
    area = np.bincount(inverse, weights=weights)
    passed_area = np.bincount(inverse, weights=weights*passed)
    return dict(face_ids=ids, patch_ids=patches, weights_mm2=weights, categories=groups,
                passed=passed, selected_area_mm2=weights.sum(), passed_area_mm2=weights[passed].sum(),
                triangles=faces, triangle_fraction=passed_area/area, executable=False)


def inspect_selection(ctx, data, x_mm, event, progress):
    return inspect_positions(ctx,data,[x_mm],event,progress)[0]


def inspect_positions(ctx, data, positions, event, progress):
    """One immutable product-local CAD calculation per sampling resolution."""
    positions = [float(x) for x in positions]
    if not positions or not np.isfinite(positions).all():
        raise ValueError("Missing or invalid product X")
    from core.fast_paint_coverage import _triangle_samples
    from core.aubo_atx import run_scan, validate_profile

    def stop():
        if event.is_set():
            raise RuntimeError("Inspection cancelled")

    stop()
    profile = data["profile"]
    validate_profile(profile)
    distance = float(profile["standoff_mm"])
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid sprayer standoff")
    v, f = np.asarray(ctx["vertices"], float), np.asarray(ctx["faces"], int)
    labels = np.asarray(data["labels"])
    target = np.asarray(data["allowed"], bool) & np.isin(labels, list(data["selected"]))
    if target.shape != (len(f),) or not target.any():
        raise ValueError("Select allowed surfaces")
    product = _pose(ctx["product"]).copy()
    product[0, 3] = positions[0] / 1000.
    base = _pose(data["robot_base"])
    # This cache is local to one immutable three-station comparison.
    cache = data.get("_geometry_cache")
    if cache:
        points, ids, weights, normals, rows = cache["samples"]
    else:
        progress("Sampling selected surfaces…")
        points, ids, weights, cross, areas = _triangle_samples(
            v, f, target, data["spacing_mm"], event, 24000, adaptive=True)
        if set(labels[ids]) != set(data["selected"]):
            raise ValueError("Selected surface has no eligible positive area")
        normals = cross[ids] / (2*areas[ids, None])
        rows = visibility_rows(v, f, profile, points, normals, distance, stop, progress,
                               stations=getattr(event,"f6_groups",3 if hasattr(event, "cell_scene_lock") else 1))
        if cache is not None:
            cache["samples"] = points, ids, weights, normals, rows
    stop()
    request = dict(product=product.tolist(), robot=base.tolist(), robot_name=data["robot_name"],
                   flange_regions=dict(rows=rows, distance=distance))
    if len(positions)>1:
        request["flange_regions"]["stations_mm"] = positions
    result = run_scan(request, v, f, Path(__file__).resolve().parents[2]/"reachability",
                      event, progress)
    stop()
    stations = (result["stations"] if len(positions)>1 else
                [dict(x_mm=positions[0],checks=result["checks"])])
    if [s["x_mm"] for s in stations] != positions:
        raise RuntimeError("Incomplete or misordered F6 station assessment")
    reports = []
    for station in stations:
        stop()
        pose = product.copy()
        pose[0,3] = station["x_mm"]/1000.
        checks = station["checks"]
        report = summarize(ids, labels[ids], weights, checks)
        report.update(product=pose, robot_base=base, robot_name=data["robot_name"],
                      model_sha256=result["robot_model_sha256"], workplace_sha256=result["workplace_sha256"],
                      joint_names=result["joint_names"], standoff_mm=distance, normals=normals,
                      points_mm=points, passed_points_mm=points[report["passed"]])
        reports.append((pose,points,checks,report))
    return reports


def direction_batch(normals, backend):
    # Construct 17 directions in each local basis with one batched product.
    angles = np.arange(8)*np.pi/4
    basis = [[0.,0.,-1.]]
    for t in np.radians([25.,47.]):
        basis.extend(np.column_stack((np.sin(t)*np.cos(angles), np.sin(t)*np.sin(angles),
                                      np.full(8,-np.cos(t)))))
    basis = np.asarray(basis)
    x = np.cross(normals, np.eye(3)[np.argmin(abs(normals),axis=1)])
    x /= np.linalg.norm(x,axis=1)[:,None]
    frames = np.stack((x,np.cross(normals,x),normals),axis=1)
    def valid(out):
        return (out.shape == (len(normals),17,3) and np.isfinite(out).all()
                and np.allclose(out@frames.transpose(0,2,1), basis, rtol=0, atol=1e-10))
    return backend.run("F6 spray axes", lambda: basis@frames,
                       lambda cp: cp.asarray(basis)@cp.asarray(frames),
                       size=len(normals), threshold=8192, check=valid)


def _surface(v,f,profile):
    from core.fast_paint_coverage import VTKSurface
    return VTKSurface(v, f, profile, 1., solid_gun=True,
                      envelope_padding_mm=float(profile["gun_collision_clearance_mm"]))


def _initialize_surface(v,f,profile,cancel):
    global _worker_surface, _cancel
    _worker_surface = _surface(v,f,profile)
    _cancel = cancel


def _visibility_block(args, surface=None, stop=None):
    if surface is None:
        surface = _worker_surface
        def stop():
            if _cancel.is_set():
                raise RuntimeError("Visibility cancelled")
    points,normals,axes,distance = args
    result = []
    for point,normal,options in zip(points,normals,axes):
        visible, failures = visible_axes(point, options, distance, surface, stop)
        result.append(dict(point=point.tolist(), normal=normal.tolist(), failures=failures,
                           axes=[axis.tolist() for axis in visible]))
    return result


def visibility_rows(v, f, profile, points, normals, distance, stop, progress, *, stations=1):
    from core.compute_backend import get_backend
    # Avoid startup and mesh copies for small scans. Never fork a live Qt/CUDA session.
    from core.f6_parallel import capacity
    workers = max(1,min(4,capacity()//stations,len(points)//512,
                        500000//max(1,len(f))))
    backend = get_backend()
    def blocks():
        for offset in range(0,len(points),16384):
            stop()
            end = min(len(points),offset+16384)
            batch = direction_batch(normals[offset:end],backend)
            for j in range(offset,end,64):
                k = min(j+64,end)
                yield points[j:k],normals[j:k],batch[j-offset:k-offset],distance
    rows = []
    def append(part):
        rows.extend(part)
        progress(f"Visibility {len(rows)}/{len(points)} · {workers} workers")
    if workers>1:
        ctx = multiprocessing.get_context("spawn")
        pool = None
        try:
            cancel = ctx.Event()
            pool = ProcessPoolExecutor(workers, mp_context=ctx,initializer=_initialize_surface,
                                       initargs=(v,f,profile,cancel))
            pending = []
            def collect():
                job = pending.pop(0)
                while True:
                    stop()
                    try:
                        part = job.result(timeout=.1)
                        break
                    except TimeoutError:
                        if job.done():
                            part = job.result()
                            break
                append(part)
            for block in blocks():
                stop()
                pending.append(pool.submit(_visibility_block,block))
                if len(pending)>=2*workers:
                    collect()
            while pending:
                collect()
            return rows
        except (BrokenProcessPool,OSError) as exc:
            stop()
            progress(f"Visibility workers unavailable, restarting serially: {exc}")
            workers = 1
            rows.clear()
        finally:
            if pool is not None:
                cancel.set()
                pool.shutdown(wait=True,cancel_futures=True)
    surface = _surface(v,f,profile)
    for block in blocks():
        append(_visibility_block(block,surface,stop))
    return rows
