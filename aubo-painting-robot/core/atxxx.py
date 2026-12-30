"""Read-only, product-local coverage comparison of three integrated ATXX runs."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.coating_deposition import calculate_cone_deposition_step
from core.coating_process import validate_coating_process
from core.compute_backend import get_backend
from core.fast_paint_coverage import VTKSurface, cone_hit_indices, CoverageCancelled

ROBOTS = ("robot1", "robot2", "robot3")


def _load(path, vertices, faces):
    with np.load(path, allow_pickle=False) as z:
        if str(z.get("ml_source", "")) != "ATXX":
            raise ValueError("Select a final ATXX NPZ with product-local replay data.")
        robot = str(z["robot"])
        if robot not in ROBOTS or str(z["ml_robot"]) != robot:
            raise ValueError("Invalid or inconsistent robot ID")
        if z["ml_motion_validated"].item() is not True:
            raise ValueError("ATXX motion validation did not pass")
        warning = ""
        if z["ml_validated"].item() is not True:
            reason = str(z.get("ml_reason", ""))
            if reason != "Unverified opening coverage":
                raise ValueError(reason or "ATXX result validation did not pass")
            # An orbit-only opening has no verified interior. Simulate the
            # recorded poses on available CAD only, without certifying the run.
            plan = json.loads(str(z["schedule_json"]))
            missing = sorted({int(i) for c in plan if c.get("method") == "large_opening"
                              for i in c.get("unverified_openings", [])})
            if not missing:
                raise ValueError("Missing unverified opening IDs")
            warning = (f"{robot} · Surface {', '.join(map(str, missing))} · Interior coverage "
                       "unverified. Estimates include only available target triangles.")
        v = z["vertices_mm"]
        if (v.shape != vertices.shape or not np.array_equal(z["faces"], faces)
                or not np.allclose(v, vertices, atol=1e-6, rtol=0)):
            raise ValueError("CAD vertices or triangle order differ from the open product")
        profile = json.loads(str(z["ml_profile_json"]))
        cone = float(profile["spray_cone_angle_deg"])
        reach = float(profile["standoff_mm"])
        if not (0 < cone < 179 and np.isfinite(reach) and reach > 0):
            raise ValueError("Invalid spray profile")
        t, xyz, q = (np.asarray(z["ml_"+k],float) for k in
                     ("time_s","product_mm","product_quat_xyzw"))
        spray, active, phase, method = (z["ml_"+k] for k in
                                      ("spray_on","interval_spray_on","phase","method"))
        n = t.size
        if (n < 2 or any(a.shape != (n,) for a in (t,spray,active,phase,method))
                or xyz.shape != (n,3) or q.shape != (n,4)
                or spray.dtype.kind != "b" or active.dtype.kind != "b"
                or not np.isfinite(np.c_[t,xyz,q]).all() or np.any(np.diff(t)<=0)
                or not np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-6,rtol=0)
                or not np.array_equal(active, spray & np.r_[phase[:-1]==phase[1:],False])
                or not active.any() or not np.isin(method[active],[1,2,3,4,5]).all()):
            raise ValueError("Invalid trajectory, spray intervals or clock")
        # Each ON interval contributes its duration once, half at each endpoint.
        # A transfer or phase boundary never connects two unrelated passes.
        dt = np.diff(t) * active[:-1]
        duration = (np.r_[dt,0.] + np.r_[0.,dt]) / 2
        use = duration > 0
        if np.any(method[:-1][active[:-1]] != method[1:][active[:-1]]):
            raise ValueError("Inconsistent spray transition inside a painting phase")
        axes = Rotation.from_quat(q[use]).as_matrix()[:,:,2]
        # Match integrated_f6.coverage, including historical rear-flange passes.
        depths = np.where(np.isin(method[use],[4,5]),150.,reach) + .25
        track = dict(points=xyz[use], axes=axes, time=t[use], on=active[use],
                     method=method[use], depth=depths-.25, cone=cone, segments=[],
                     uncertain=bool(warning))
        return robot, (track, duration[use], depths, profile), warning


def _tiles(triangles, step, stop, limit=150000):
    """Split longest edges in local mm. Paint and render the very same cells."""
    pieces = []
    room = max(limit,len(triangles))-len(triangles)
    while len(triangles):
        stop()
        delta = triangles[:,:,:3] - np.roll(triangles[:,:,:3],-1,axis=1)
        lengths = np.einsum("ijk,ijk->ij",delta,delta)
        edge = lengths.argmax(axis=1)
        largest = lengths.max(axis=1)
        split = np.flatnonzero(largest > step**2)
        if len(split)>room:
            split = split[np.argsort(-largest[split])[:room]]
        if not len(split):
            pieces.append(triangles)
            break
        room -= len(split)
        remaining = np.ones(len(triangles),bool)
        remaining[split] = False
        pieces.append(triangles[remaining])
        a,b,c = (triangles[split,(edge[split]+i)%3] for i in range(3))
        mid = (a+b)*.5
        triangles = np.concatenate((np.stack((a,mid,c),1),np.stack((mid,b,c),1)))
    return np.concatenate(pieces)


def _segments(track):
    """Partition ON edges into roughly 200 ms windows without bridging transfers."""
    clock, on = track["time"], track["on"]
    first = 0
    for j in range(1, len(clock)):
        if not on[j-1]:
            first = j
        elif not on[j] or clock[j]-clock[first] >= .2:
            yield first, j
            first = j


def _classify(tracks, bits, area, support, goal, stop):
    # Reserve each footprint for at most one robot's proposed omissions.
    # This prevents circular assumptions when two robots each supply a full coat.
    reserved = np.zeros(len(bits), np.uint8)
    for i, track in enumerate(tracks):
        bit = 1 << i
        others = None if support is None else support[np.arange(3)!=i].sum(axis=0)
        for segment in track["segments"]:
            stop()
            cells = segment.pop("cells")
            shared = bits[cells] != bit
            segment.update(area=area[cells].sum(), shared=area[cells[shared]].sum())
            if not cells.size:
                status = "No hit"
            elif not shared.any():
                status = "Keep"
            elif (shared.all() and others is not None
                  and not (track["uncertain"] and track["method"][segment["start"]] == 3)
                  and np.all(others[cells] >= goal)
                  and np.all((reserved[cells] == 0) | (reserved[cells] == bit))):
                status = "Candidate"
                reserved[cells] = bit
            else:
                status = "Overlap"
            segment["status"] = status


def analyse(paths, vertices, faces, target, patch_labels, cancel, progress, *, process=None, step=5.):
    """All three paths see every approved target, including unassigned targets."""
    def stop():
        if cancel.is_set():
            raise CoverageCancelled("Analysis cancelled")

    if len(paths)!=3 or not np.isfinite(step) or step<=0:
        raise ValueError("Choose one ATXX result for each of the three robots.")
    vertices, faces = np.asarray(vertices,float), np.asarray(faces,int)
    target, patch_labels = np.asarray(target,bool), np.asarray(patch_labels)
    if (target.shape!=(len(faces),) or patch_labels.shape!=target.shape or not target.any()
            or faces.ndim!=2 or faces.shape[1]!=3 or vertices.ndim!=2 or vertices.shape[1]!=3
            or faces.min()<0 or faces.max()>=len(vertices) or not np.isfinite(vertices).all()):
        raise ValueError("Open a valid product with reviewed Paint surfaces.")
    runs, files, warnings = {}, {}, []
    for path in paths:
        stop()
        progress("Reading " + Path(path).name)
        try:
            robot, run, warning = _load(path,vertices,faces)
            if warning:
                warnings.append(warning)
                progress(warning)
        except Exception as exc:
            raise ValueError(f"{Path(path).name} · {exc}") from exc
        if robot in runs:
            raise ValueError(f"Duplicate {robot} · choose one file per robot")
        runs[robot], files[robot] = run, str(path)
    progress("Sampling all approved surfaces")
    # Keep the CAD surface ID with each subtriangle for local inspection.
    # Subdivide the mesh in one batch, carrying the parent ID as a fourth coordinate.
    source = vertices[faces[target]]
    parent = np.broadcast_to(patch_labels[target,None,None],(*source.shape[:2],1))
    cells = _tiles(np.concatenate((source,parent),axis=2),step,stop)
    cross = np.cross(cells[:,1,:3]-cells[:,0,:3],cells[:,2,:3]-cells[:,0,:3])
    area = np.linalg.norm(cross,axis=1)/2
    valid = area>0
    if not valid.any():
        raise ValueError("No positive-area targets")
    triangles, labels, area = cells[valid,:,:3], cells[valid,0,3].astype(int), area[valid]
    normals = cross[valid]/(2*area[:,None])
    points = triangles.mean(axis=1)
    index = cKDTree(points)
    ids = np.arange(len(points))
    surface = VTKSurface(vertices,faces,runs["robot1"][-1],1.)
    backend = get_backend()
    bits = np.zeros(len(area),np.uint8)
    film = None
    if process is not None:
        cfg = validate_coating_process(process)
        params = {k:cfg[k] for k in ("fluid_flow_ml_min","transfer_efficiency_percent",
                                     "volume_solids_percent","number_of_coats")}
        if min(params.values())<=0 or cfg["target_dry_film_thickness_um"]<=0:
            raise ValueError("Check the coating process settings before estimating thickness")
        film = np.zeros(len(area))
    support = None if film is None else np.zeros((3,len(area)))
    tracks = [runs[robot][0] for robot in ROBOTS]
    goal = None if film is None else cfg["target_dry_film_thickness_um"]
    for i,robot in enumerate(ROBOTS):
        track, dt, depths, _ = runs[robot]
        xyz, axes, cone = track["points"], track["axes"], track["cone"]
        windows = iter(_segments(track))
        window = next(windows)
        footprint = np.zeros(len(area),bool)
        tangent = np.tan(np.deg2rad(cone)/2)
        covered = np.zeros(len(area),bool)
        for j,(p,axis,seconds,depth) in enumerate(zip(xyz,axes,dt,depths)):
            stop()
            if j % max(1,len(dt)//100)==0:
                progress(f"Robot {i+1} / 3 · {j+1:,} of {len(dt):,} spray samples")
            # Boundary knots contribute to both adjacent windows. Always
            # compute their full footprint, even in geometry-only mode.
            if j == window[1]:
                covered.fill(False)
            found = cone_hit_indices(p,axis,points,ids,normals,index,covered,tangent,depth,
                                     depth*np.hypot(1,tangent),surface,stop,backend=backend)
            footprint[found] = True
            bits[found] |= 1<<i
            if j == window[1]:
                track["segments"].append(dict(start=window[0],end=j,
                                              cells=np.flatnonzero(footprint).astype(np.int32)))
                window = next(windows, None)
                footprint.fill(False)
                if window and window[0] == j:
                    footprint[found] = True
            if film is None:
                covered[:] = footprint
            elif found.size:
                # Repeated exposure adds film but never adds a second robot.
                layer = calculate_cone_deposition_step(
                    surface_points_mm=points[found],surface_normals=normals[found],
                    sample_area_mm2=area[found],sample_vertices_mm=triangles[found],
                    nozzle_position_mm=p,spray_direction=axis,cone_angle_deg=cone,
                    duration_s=seconds,**params)
                deposit = layer["deposited_volume_mm3"] * 1000 / area[found]
                film[found] += deposit
                if not (track["uncertain"] and track["method"][j] == 3):
                    support[i,found] += deposit
    progress("Classifying spray segments")
    _classify(tracks, bits, area, support, goal, stop)
    stop()
    return dict(tracks=tracks,triangles=triangles,labels=labels,area=area,bits=bits,film=film,files=files,warnings=warnings,
                by_mask=np.bincount(bits,weights=area,minlength=8),
                target_um=None if film is None else cfg["target_dry_film_thickness_um"])
