"""Offline F6 back-face diagnostics. No trajectory edits or execution.

Use one AxialIK (base to nozzle, +Z spray) per station. Supply actual
(world X in m, world_T_product in m) samples, including conveyor motion.
scene_check(world_T_product, q) must check that pose with the robot and CAD.
A positive sample says nothing about the connecting path or timing.
"""
from collections import Counter
import numpy as np


def _pose(value):
    a = np.asarray(value, float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1])
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3))
            or not np.isclose(np.linalg.det(a[:3, :3]), 1)):
        raise ValueError("Expected rigid transform in metres")
    return a


def _frame(z):
    x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def probe(point, normal, directions, distance, surface, product, base,
          ik, seeds, scene_check=None, stop=lambda: None):
    """Probe a product-local point in mm. Directions are unit spray axes."""
    axes, failures = visible_axes(point, directions, distance, surface, stop)
    return solve_point(point, normal, axes, distance, product, base, ik, seeds,
                       scene_check, stop, failures)


def visible_axes(point, directions, distance, surface, stop):
    axes = []
    failures = Counter()
    for axis in directions:
        stop()
        nozzle = point - distance * axis
        hit = surface.first_hit(nozzle, point + axis)
        if hit is None or np.linalg.norm(hit[0] - point) > .1:
            failures["miss_or_occluded"] += 1
            continue
        if surface.closest_point(nozzle)[2] < 20 or surface.collides(nozzle, axis):
            failures["gun_clearance"] += 1
            continue
        axes.append(axis)
    return axes, failures


def solve_point(point, normal, axes, distance, product, base, ik, seeds,
                scene_check, stop, failures):
    local = np.linalg.inv(_pose(base)) @ _pose(product)
    rotation = local[:3, :3]
    target = rotation @ (point / 1000.) + local[:3, 3]
    facing = float(-(rotation @ normal) @ target / max(np.linalg.norm(target), 1e-12))
    result = dict(facing=facing, failures=failures, status="unresolved")
    for axis in axes:
        nozzle = point - distance * axis
        position = rotation @ (nozzle / 1000.) + local[:3, 3]
        orientation = _frame(rotation @ axis)
        for seed in seeds:
            stop()
            solution = ik.solve(position, orientation, seed)
            if solution is None:
                failures["ik"] += 1
                continue
            q = np.asarray(solution[0])
            margin = np.minimum(q - ik.lower, ik.upper - q)
            if not np.isfinite(margin).all() or margin.min() < 0:
                failures["limits"] += 1
                continue
            if scene_check is not None:
                verdict = scene_check(product, q)
                if isinstance(verdict, str) or not verdict:
                    failures[verdict or "scene"] += 1
                    continue
            result.update(status="ik_only" if scene_check is None else "point_pass",
                          q_rad=q.tolist(), margin_rad=float(margin.min()),
                          nozzle_mm=nozzle.tolist(), axis=axis.tolist())
            return result
    return result


def analyze_back_regions(vertices, faces, labels, allowed, selected, profile,
                         robot_name, robot_base, placements, ik, current, event, stop,
                         *, scene_check=None, spacing_mm=30., seed_count=3,
                         angles=((0, 0), (25, 0), (47, 0), (40, 30), (40, -30))):
    """Return weighted CAD samples for each placement, preserving failed samples."""
    from core.flange_back import identify
    from core.fast_paint_coverage import VTKSurface, _triangle_samples

    v, f, labels = map(np.asarray, (vertices, faces, labels))
    backs = identify(v, f, labels, allowed, selected)
    if not backs:
        raise ValueError("Select F6 flange backs")
    distance = float(profile["standoff_mm"])
    poses = [(float(x), _pose(p)) for x, p in placements]
    if (not poses or not angles or seed_count < 2 or distance < 50 or spacing_mm <= 0
            or not np.isfinite([distance, spacing_mm, *[x for x, _ in poses]]).all()):
        raise ValueError("Invalid F6 sampling parameters")
    surface = VTKSurface(v, f, profile, 1., solid_gun=True,
                         envelope_padding_mm=float(profile.get("gun_collision_clearance_mm", 2.)))
    by_patch = {b["patch"]: b for b in backs}
    points, ids, weights, _, _ = _triangle_samples(
        v, f, np.isin(labels, list(by_patch)), spacing_mm, event, 24000, adaptive=True)
    seeds = list(ik.seeds(current, seed_count))
    samples = []
    for point, face, weight in zip(points, ids, weights):
        stop()
        back = by_patch[labels[face]]
        n = back["normal"]
        r = point - back["center"]
        r = r - (r @ n) * n
        r /= np.linalg.norm(r)
        axes = [-np.cos(a)*n - np.sin(a)*(np.cos(b)*r + np.sin(b)*np.cross(n, r))
                for a, b in np.radians(angles)]
        checks = [dict(x_m=x, **probe(point, n, axes, distance, surface, p, robot_base,
                                      ik, seeds, scene_check, stop)) for x, p in poses]
        samples.append(dict(face=int(face), patch=int(labels[face]), point_mm=point.tolist(),
                            area_mm2=float(weight), checks=checks))
    return dict(robot=robot_name, executable=False, samples=samples)


def live_regions(scene, model, robot, product, payload, stop):
    """Called under the ATX scene lock. All samples share one product pose."""
    stop()
    scene.place(np.linalg.inv(robot) @ product)
    seeds = list(model.seeds(scene.arm, 3))

    def check(_, q):
        if not scene.waypoint_wall_clear(q):
            return "wall"
        if scene.valid(q):
            return True
        return scene.collision_cause(q) or "scene"

    checks = []
    for i, row in enumerate(payload["rows"]):
        stop()
        if i % 10 == 0:
            print(f"[F6 regions] MoveIt {i}/{len(payload['rows'])}", flush=True)
        checks.append(solve_point(np.array(row["point"]), np.array(row["normal"]),
                                  np.array(row["axes"]), payload["distance"], product,
                                  robot, model, seeds, check, stop, Counter(row["failures"])))
    scene.verify()
    return dict(executable=False, joint_names=scene.model["joints"], checks=checks)


def inspect_regions(ctx, data, x_mm, event, progress):
    """Use the F6 guide standoff and a bounded subset of each selected face."""
    from pathlib import Path
    from core.fast_paint_coverage import VTKSurface
    from core.aubo_atx import run_scan, validate_profile

    def stop():
        if event.is_set():
            raise RuntimeError("Region inspection cancelled")

    profile = data["profile"]
    validate_profile(profile)
    v, f = ctx["vertices"], ctx["faces"]
    surface = VTKSurface(v, f, profile, 1., solid_gun=True,
                         envelope_padding_mm=float(profile.get("gun_collision_clearance_mm", 2.)))
    distance = float(data["standoff_mm"])
    angles = np.radians([(0, 0), (25, 0), (47, 0), (40, 30), (40, -30),
                         (data["tilt_deg"], data["yaw_deg"])])
    rows = []
    for back in data["region_backs"]:
        n = np.asarray(back["normal"])
        ids = np.flatnonzero(data["region_labels"] == back["patch"])
        if not len(ids):
            raise ValueError("No samples on selected flange")
        for i in ids[np.linspace(0, len(ids)-1, min(len(ids), 120), dtype=int)]:
            stop()
            point = data["coverage_surface_mm"][i]
            r = point - back["center"]
            r = r - (r @ n)*n
            if np.linalg.norm(r) < 1e-9:
                raise ValueError("Undefined flange radial direction")
            r /= np.linalg.norm(r)
            dirs = [-np.cos(a)*n - np.sin(a)*(np.cos(b)*r + np.sin(b)*np.cross(n, r))
                    for a, b in np.unique(angles, axis=0)]
            axes, failures = visible_axes(point, dirs, distance, surface, stop)
            rows.append(dict(point=point.tolist(), normal=n.tolist(), failures=failures,
                             axes=[axis.tolist() for axis in axes]))
    product = np.array(ctx["product"], float, copy=True)
    product[0, 3] = x_mm / 1000.
    request = dict(product=product.tolist(), robot=np.asarray(data["robot_base"]).tolist(),
                   robot_name=data["robot_name"], flange_regions=dict(rows=rows, distance=distance))
    result = run_scan(request, v, f, Path(__file__).resolve().parents[2]/"reachability",
                      event, progress)
    stop()
    if len(result["checks"]) != len(rows):
        raise RuntimeError("Incomplete MoveIt region report")
    return product, np.array([row["point"] for row in rows]), result["checks"]


def category(check):
    if check["status"] == "point_pass":
        return "Passed"
    reasons = set(check["failures"])
    if reasons - {"miss_or_occluded", "gun_clearance", "ik", "limits"}:
        return "Collision"
    if reasons & {"ik", "limits"}:
        return "IK / limits"
    return "Gun" if "gun_clearance" in reasons else "Occluded"
