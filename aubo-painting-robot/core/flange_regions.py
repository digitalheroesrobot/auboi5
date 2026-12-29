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
    worker = _candidates(point, normal, axes, distance, product, base, ik, seeds,
                         stop, failures, scene_check is not None)
    verdict = None
    while True:
        try:
            q = worker.send(verdict)
        except StopIteration as done:
            return done.value
        verdict = scene_check(product, q)


def _candidates(point, normal, axes, distance, product, base, ik, seeds,
                stop, failures, check=True, proposal=None, local=None):
    """Suspend only at collision checks. Resume each row in its own seed order."""
    if local is None:
        local = np.linalg.inv(_pose(base)) @ _pose(product)
    rotation = local[:3, :3]
    target = rotation @ (point / 1000.) + local[:3, 3]
    facing = float(-(rotation @ normal) @ target / max(np.linalg.norm(target), 1e-12))
    result = dict(facing=facing, failures=failures, status="unresolved")
    for index, axis in enumerate(axes):
        nozzle = point - distance * axis
        position = rotation @ (nozzle / 1000.) + local[:3, 3]
        orientation = _frame(rotation @ axis)
        # Optional additional start. A failed proposal never displaces a
        # baseline seed or changes its diagnostic counts.
        warm = index == 0 and proposal is not None
        for i, seed in enumerate([proposal, *seeds] if warm else seeds):
            extra = warm and i == 0
            stop()
            solution = ik.solve(position, orientation, seed)
            if solution is None:
                if not extra: failures["ik"] += 1
                continue
            q = np.asarray(solution[0])
            margin = np.minimum(q - ik.lower, ik.upper - q)
            if not np.isfinite(margin).all() or margin.min() < 0:
                if not extra: failures["limits"] += 1
                continue
            if check:
                verdict = yield q
                if isinstance(verdict, str) or not verdict:
                    if not extra: failures[verdict or "scene"] += 1
                    continue
            result.update(status="ik_only" if not check else "point_pass",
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


def _warm_starts(rows, distance, local, model, seeds, backend, stop):
    """Try qualified device proposals only. AxialIK.solve still certifies FK on CPU."""
    if backend is None or backend.cp is None or not seeds:
        return {}
    from Compute_Backend import axial_gpu_seed_batch, batch_poses_cpu
    indices = [i for i,row in enumerate(rows) if len(row["axes"])]
    if len(indices) < 8:
        return {}
    rotation = local[:3,:3]
    axes = np.array([rows[i]["axes"][0] for i in indices])
    tips = np.array([rows[i]["point"] for i in indices]) - distance*axes
    goals = (tips/1000.) @ rotation.T + local[:3,3]
    frames = np.array([_frame(rotation @ axis) for axis in axes])
    initial = np.repeat(np.asarray(seeds[:1],float), len(indices), axis=0)
    proposed = axial_gpu_seed_batch(model, goals, frames, initial, backend, stop)
    if not len(proposed):
        return {}
    q = np.asarray(proposed,float)
    if q.shape != initial.shape or not np.isfinite(q).all():
        return {}
    # Discard poor starts before spending a nonlinear CPU solve on them.
    pos, rot = batch_poses_cpu(model, q, stop)
    close = ((np.linalg.norm(pos-goals,axis=1) <= .001) &
             (np.linalg.norm(rot[:,:,2]-frames[:,:,2],axis=1) <= .01))
    return {i:seed for i,seed,ok in zip(indices,q,close) if ok}


def live_regions(scene, model, robot, product, payload, stop, *, batch=None, backend=None):
    """Batch independent rows at one exact, verified CAD placement."""
    from Aubo_Batch import SIZE, check_station
    stop()
    local = np.linalg.inv(_pose(robot)) @ _pose(product)
    scene.place(local)
    seeds = list(model.seeds(scene.arm, 3))
    rows = payload["rows"]
    distance = payload["distance"]
    checks = [None]*len(rows)
    for begin in range(0,len(rows),SIZE):
        stop()
        chunk = rows[begin:begin+SIZE]
        starts = _warm_starts(chunk,distance,local,model,seeds,backend,stop)
        pending = []
        for i,row in enumerate(chunk):
            worker = _candidates(np.array(row["point"]),np.array(row["normal"]),
                                 np.array(row["axes"]),distance,product,robot,model,seeds,
                                 stop,Counter(row["failures"]),proposal=starts.get(i),local=local)
            pending.append((begin+i,worker,None))
        while pending:
            active = []
            joints = []
            for i,worker,verdict in pending:
                stop()
                try:
                    q = worker.send(verdict)
                    while not scene.waypoint_wall_clear(q):
                        stop()
                        q = worker.send("wall")
                except StopIteration as done:
                    checks[i] = done.value
                    continue
                active.append((i,worker))
                joints.append(q)
            pending = []
            if joints:
                flags = check_station(scene,batch,np.asarray(joints),stop)
                for (i,worker),q,ok in zip(active,joints,flags):
                    stop()
                    verdict = True if ok else (scene.collision_cause(q) or "scene")
                    pending.append((i,worker,verdict))
        print(f"[F6 regions] MoveIt {begin+len(chunk)}/{len(rows)} · CUDA starts {len(starts)}",flush=True)
    stop()
    scene.verify()
    return dict(executable=False,joint_names=scene.model["joints"],checks=checks)


def scan_stations(scene,model,robot,product,payload,stop,batch,backend):
    positions = payload.get("stations_mm")
    if positions is None:
        return live_regions(scene,model,robot,product,payload,stop,batch=batch,backend=backend)
    if not positions or not np.isfinite(positions).all():
        raise ValueError("Invalid F6 station positions")
    results = []
    for x in positions:
        stop()
        pose = product.copy()
        pose[0,3] = x/1000.
        print(f"[F6 regions] Assessing X {x:.3f} mm",flush=True)
        report = live_regions(scene,model,robot,pose,payload,stop,batch=batch,backend=backend)
        results.append(dict(x_mm=x,checks=report["checks"]))
    return dict(executable=False,joint_names=scene.model["joints"],stations=results)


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
