"""Read-only, product-local coverage comparison of three integrated ATXX runs."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.coating_deposition import calculate_cone_deposition_step
from core.coating_process import validate_coating_process
from core.compute_backend import get_backend, cone_mask
from core.fast_paint_coverage import VTKSurface, CoverageCancelled

ROBOTS = ("robot1", "robot2", "robot3")


class _Surface(VTKSurface):
    """Batch ray preparation, preserving the full CAD first-hit test."""
    def visible(self, origin, targets):
        delta = targets-origin
        length = np.linalg.norm(delta, axis=1)
        valid = length > self.tol
        extension = 4*self.tol
        ends = targets + delta/np.maximum(length[:,None], self.tol)*extension
        intersect = self.locator.IntersectWithLine
        start = origin.tolist()
        fractions = np.fromiter(
            (float(self.t) if intersect(start, end, self.tol, self.t, self.hit,
                                        self.pcoord, self.sub, self.cell) else -1.
             for end in ends.tolist()), float, count=len(ends))
        return valid & (np.abs(fractions*(length+extension)-length) <= extension)


def _hits(p, axis, tangent, depth, index, normals, covered, surface, stop, backend):
    # The smallest enclosing ball touches the tip and base rim for narrow
    # cones. For half angles above 45 degrees the base ball contains the tip.
    offset = depth*min(1., (1+tangent*tangent)/2)
    radius = np.hypot(depth-offset, depth*tangent)
    ids = np.asarray(index.query_ball_point(p+offset*axis, radius+1e-7), dtype=int)
    if covered is not None:
        ids = ids[~covered[ids]]
    if not ids.size:
        return ids
    ids = ids[cone_mask(index.data[ids]-p, normals[ids], axis, tangent, depth, backend)]
    visible = np.empty(len(ids), bool)
    for start in range(0,len(ids),2048):
        stop()
        batch = slice(start,start+2048)
        visible[batch] = surface.visible(p,index.data[ids[batch]])
    return ids[visible]


def _load(path, vertices, faces, *, compensate=False, optimize_spray=False, balance=False):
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
        if "ml_depth_mm" in z:
            depth=z["ml_depth_mm"]
            if depth.shape!=t.shape or not np.all(np.isfinite(depth[use]) & (depth[use]>0)):
                raise ValueError("Invalid recorded spray reach")
            depths=depth[use]+.25
        track = dict(points=xyz[use], axes=axes, time=t[use], on=active[use],
                     method=method[use], depth=depths-.25, cone=cone, segments=[],
                     uncertain=bool(warning))
        if optimize_spray:
            from core.atxxx_optimization import snapshot
            track["_original"]=snapshot(z,use)
        if compensate or balance:
            # Snapshot the station in the same read as its validated poses.
            track["_station"] = {k:z[k] for k in ("product","ml_robot_base","ml_conditions",
                "ml_condition_names","ml_condition_known","ml_origin_x_mm","ml_robot_model","world_x_m","group_id") if k in z}
            track["_station"]["ml_time_s"] = t
            selected=[]
            # output_csv may already include transfers. Only use the original
            # AT4 painting pairs selected by the final schedule.
            for item in json.loads(str(z.get("schedule_json","[]"))):
                key="candidate_"+str(item.get("key",""))+"_csv"
                if key not in z or key+"_joints_json" not in z:
                    selected=[]
                    break
                selected.append((item["method"],z[key].tobytes(),z[key+"_joints_json"].tobytes()))
            track["_station"]["pairs"]=selected
            if balance:
                for key in ("ml_interval_spray_on","ml_product_mm","ml_product_quat_xyzw",
                            "ml_method","ml_joints_rad","schedule_json","labels","assigned"):
                    track["_station"][key]=z[key]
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
            if "_original" in track:
                segment["_footprint"]=cells
            segment["status"] = status


def _exposure(scene, sample, stop, covered=None):
    index, normals, area, triangles, surface, backend, params = scene
    p, axis, seconds, depth, cone, tangent = sample
    found = _hits(p,axis,tangent,depth,index,normals,covered,surface,stop,backend)
    deposit = None
    if params is not None and found.size:
        layer = calculate_cone_deposition_step(
            surface_points_mm=index.data[found],surface_normals=normals[found],
            sample_area_mm2=area[found],sample_vertices_mm=triangles[found],
            nozzle_position_mm=p,spray_direction=axis,cone_angle_deg=cone,
            duration_s=seconds,**params)
        deposit = layer["deposited_volume_mm3"] * 1000 / area[found]
    return found, deposit


def _init_lane(vertices, faces, profile, triangles, normals, area, params, cancel):
    global _scene, _cancel
    _cancel = cancel
    _scene = (cKDTree(triangles.mean(axis=1)), normals, area, triangles,
              _Surface(vertices,faces,profile,1.), get_backend(), params)


def _batch(samples):
    def stop():
        if _cancel.is_set():
            raise CoverageCancelled("Analysis cancelled")
    results = []
    for sample in samples:
        stop()
        results.append(_exposure(_scene,sample,stop))
    return results


def _ordered(pool, samples, workers, stop):
    """Bound in-flight sparse footprints. Reduce in original clock order."""
    from collections import deque
    from concurrent.futures import wait
    from itertools import islice
    queue = deque()
    while True:
        while len(queue)<2*workers:
            batch = list(islice(samples,8))
            if not batch:
                break
            queue.append(pool.submit(_batch,batch))
        if not queue:
            return
        future = queue.popleft()
        while not future.done():
            stop()
            wait([future],timeout=.1)
        yield from future.result()


def _replay(track, dt, depths, i, scene, bits, film, support, stop, progress, pool, workers):
    cone = track["cone"]
    tangent = np.tan(np.deg2rad(cone)/2)
    samples = ((p,axis,seconds,depth,cone,tangent)
               for p,axis,seconds,depth in zip(track["points"],track["axes"],dt,depths))
    windows = iter(_segments(track))
    window = next(windows)
    footprint = np.zeros(len(bits),bool)
    results = _ordered(pool,samples,workers,stop) if pool else None
    for j in range(len(dt)):
        stop()
        if j % max(1,len(dt)//100)==0:
            progress(f"Robot {i+1} / 3 · {j+1:,} of {len(dt):,} spray samples")
        # Boundary knots contribute to both windows even in geometry mode.
        covered = footprint if film is None and j != window[1] else None
        found, deposit = (next(results) if pool else
                          _exposure(scene,next(samples),stop,covered))
        footprint[found] = True
        bits[found] |= 1<<i
        if j == window[1]:
            track["segments"].append(dict(start=window[0],end=j,
                                          cells=np.flatnonzero(footprint).astype(np.int32)))
            window = next(windows, None)
            footprint.fill(False)
            if window and window[0] == j:
                footprint[found] = True
        if deposit is not None:
            film[found] += deposit
            if support is not None and not (track["uncertain"] and track["method"][j] == 3):
                support[i,found] += deposit


def analyse(paths, vertices, faces, target, patch_labels, cancel, progress, *, process=None, step=5., compensate=False, optimize_spray=False, balance=False, auto_finish=False):
    """All three paths see every approved target, including unassigned targets."""
    def stop():
        if cancel.is_set():
            raise CoverageCancelled("Analysis cancelled")

    if balance and (compensate or optimize_spray or process is not None):
        raise ValueError("Balance uses recorded spray time only")
    if optimize_spray and (process is None or compensate):
        raise ValueError("Optimize recorded spray with dry film enabled and touch-ups disabled")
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
            robot, run, warning = _load(path,vertices,faces,compensate=compensate,optimize_spray=optimize_spray,balance=balance)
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
    surface = _Surface(vertices,faces,runs["robot1"][-1],1.)
    backend = get_backend()
    bits = np.zeros(len(area),np.uint8)
    params = None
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
    scene = index, normals, area, triangles, surface, backend, params
    optimization = None
    pool = None
    workers = 1
    if film is not None and sum(len(r[1]) for r in runs.values()) >= 512:
        from core.f6_parallel import lanes
        workers = lanes(1,max(len(faces),len(area)))
        if workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            ctx = multiprocessing.get_context("spawn")
            event = ctx.Event()
            pool = ProcessPoolExecutor(workers,mp_context=ctx,initializer=_init_lane,
                initargs=(vertices,faces,runs["robot1"][-1],triangles,normals,area,params,event))
            progress(f"Dry film · {workers} parallel workers")
    try:
        for i,robot in enumerate(ROBOTS):
            _replay(*runs[robot][:3],i,scene,bits,film,support,stop,progress,pool,workers)
        if optimize_spray:
            from core.atxxx_optimization import optimize
            _classify(tracks,bits,area,support,goal,stop)
            optimization=optimize(tracks,bits,film,goal,scene,stop,progress,pool,workers)
            optimization["settings"]=dict(params,target_dry_film_thickness_um=goal)
    finally:
        if pool:
            event.set()
            pool.shutdown(wait=True,cancel_futures=True)

    balancing=None
    if balance:
        from core.atxxx_balance import plan
        balancing=plan(runs,vertices,faces,scene,bits,stop,progress,labels if auto_finish else None)
        if balancing["report"]["moves"] or balancing["report"].get("added_passes"):
            _classify(tracks,balancing["before_bits"],area,None,None,stop)
        balancing["original_tracks"]=tracks
        tracks=[runs[r][0] for r in ROBOTS]
    compensation = None
    if compensate and (np.any(bits==0) or (film is not None and np.any(film<goal))):
        from core.atxxx_compensation import preview
        def evaluate(i, track, duration):
            # Keep proposals separate until their replay demonstrates new coverage.
            mask = np.zeros_like(bits)
            extra = None if film is None else np.zeros_like(film)
            _replay(track,duration,track["depth"]+.25,i,scene,mask,extra,None,
                    stop,lambda _:None,None,1)
            return mask, extra
        compensation = preview(vertices, faces, runs, triangles, labels, points,
                               normals, area, bits, film, evaluate, stop, progress, goal)
    if compensation:
        compensation["params"]=params
        compensation["sources"] = {key: (dict(points=run[0]["points"],cone=run[0]["cone"],
            _station=run[0]["_station"]),run[-1]) for key,run in runs.items()}
    for track in tracks:
        track.pop("_station",None)
    if not optimize_spray:
        progress("Classifying spray segments")
        _classify(tracks, bits, area, support, goal, stop)
    overlays = tracks
    if compensation:
        overlays = [dict(t,segments=list(t["segments"])) for t in tracks]
        # Keep the recorded path clocks unchanged. Overlay independent proposals
        # only after omission classification, never using their film as support.
        for proposal in compensation["passes"]:
            track = overlays[ROBOTS.index(proposal["robot"])]
            offset = len(track["points"])
            for key in ("points","axes","time","depth","on"):
                track[key] = np.concatenate((track[key],proposal[key]))
            track["method"] = np.r_[track["method"],np.zeros(len(proposal["time"]),np.uint8)]
            for seg in proposal["segments"]:
                cells = seg.pop("cells")
                shared = bits[cells] != 1<<ROBOTS.index(proposal["robot"])
                track["segments"].append(dict(start=offset+seg["start"],end=offset+seg["end"],
                    status="Touch-up",area=area[cells].sum(),shared=area[cells[shared]].sum(),
                    region=proposal["region"],
                    x_mm=proposal["origin_x_mm"][[seg["start"],seg["end"]]]))
    stop()
    return dict(balance=balancing,optimization=optimization,compensation=compensation,overlays=overlays,tracks=tracks,triangles=triangles,labels=labels,area=area,bits=bits,film=film,files=files,warnings=warnings,
                by_mask=np.bincount(bits,weights=area,minlength=8),
                target_um=None if film is None else cfg["target_dry_film_thickness_um"])
