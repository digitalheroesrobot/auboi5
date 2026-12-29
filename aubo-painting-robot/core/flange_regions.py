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
    local = np.linalg.inv(_pose(base)) @ _pose(product)
    rotation = local[:3, :3]
    target = rotation @ (point / 1000.) + local[:3, 3]
    facing = float(-(rotation @ normal) @ target / max(np.linalg.norm(target), 1e-12))
    failures = Counter()
    result = dict(facing=facing, failures=failures, status="unresolved")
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
            if scene_check is not None and not scene_check(product, q):
                failures["scene"] += 1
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
