"""Station-specific CAD samples. A passing point never authorizes motion."""
from pathlib import Path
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
    from core.fast_paint_coverage import VTKSurface, _triangle_samples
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
    progress("Sampling selected surfaces…")
    points, ids, weights, cross, areas = _triangle_samples(
        v, f, target, data["spacing_mm"], event, 24000, adaptive=True)
    if set(labels[ids]) != set(data["selected"]):
        raise ValueError("Selected surface has no eligible positive area")
    normals = cross[ids] / (2*areas[ids, None])
    surface = VTKSurface(v, f, profile, 1., solid_gun=True,
                         envelope_padding_mm=float(profile["gun_collision_clearance_mm"]))
    rows = []
    for i, (point, normal) in enumerate(zip(points, normals)):
        stop()
        if i % 25 == 0:
            progress(f"Visibility and clearance {i}/{len(points)}")
        axes, failures = visible_axes(point, directions(normal), distance, surface, stop)
        rows.append(dict(point=point.tolist(), normal=normal.tolist(), failures=failures,
                         axes=[a.tolist() for a in axes]))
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
