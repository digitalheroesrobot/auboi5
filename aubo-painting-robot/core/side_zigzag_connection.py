"""Post-process Standard Side Surface targets into one conveyor-aware preview.

All input anchors are retained, positions and spray axes unchanged.  The
connector is deliberately not a robot planner or an ATX materializer.
Coordinates are product-local millimetres; the conveyor axis is World +X
expressed in that frame.  No invalid connection is marked paintable.
"""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

MAX_DENSE_POINTS = 30000


def _cancel(event):
    if event.is_set():
        raise RuntimeError("Side-surface path connection cancelled.")


def _frames(axes, initial):
    """Parallel transport tool roll instead of independently picking roll."""
    z = np.asarray(axes, float)
    x = initial[:, 0] - z[0]*np.dot(initial[:, 0], z[0])
    x /= np.linalg.norm(x)
    frames = [np.column_stack((x, np.cross(z[0], x), z[0]))]
    for a, b in zip(z[:-1], z[1:]):
        cross = np.cross(a, b)
        dot = np.clip(a @ b, -1., 1.)
        length = np.linalg.norm(cross)
        if length > 1e-10:
            x = Rotation.from_rotvec(cross / length * math.atan2(length, dot)).apply(x)
        elif dot < 0:
            # The transported tool X remains perpendicular at a 180° flip.
            pass
        x -= b * (x @ b)
        x /= np.linalg.norm(x)
        frames.append(np.column_stack((x, np.cross(b, x), b)))
    return Rotation.from_matrix(frames)


def _orders(x, z, pitch):
    """Bounded global candidate search; never reverse conveyor progression."""
    seen = set()
    for width in (pitch, .75*pitch, .5*pitch, .33*pitch):
        for offset in (0., .5):
            bins = np.floor((x.max()-x)/width+offset).astype(int)
            for first_up in (True, False):
                pieces = []
                stroke = []
                for k, label in enumerate(np.unique(bins)):
                    ids = np.flatnonzero(bins == label)
                    up = first_up == (k % 2 == 0)
                    # Prefer vertical progress; use the conveyor order to
                    # break ties between equal heights.
                    ids = ids[np.lexsort((-x[ids], z[ids] if up else -z[ids]))]
                    pieces.extend(ids)
                    stroke.extend([k]*len(ids))
                key = tuple(pieces)
                if key not in seen:
                    seen.add(key)
                    yield np.asarray(pieces, int), np.asarray(stroke, int)


def _clock(xyz, axis, speed, preferred, low, high):
    """Choose nominal clock using conveyor drift and preferred relative speed.

    This is a design estimate, not joint or Cartesian dynamic certification.
    """
    ds = np.maximum(np.linalg.norm(np.diff(xyz, axis=0), axis=1), 1e-5)
    s = np.r_[0., np.cumsum(ds)]
    x = xyz @ axis
    # Analytic least-squares pace for zero horizontal drift; compare with
    # preferred and boundary speeds.  Positive time always advances.
    denom = speed * float(s @ s)
    ideal = -float(s @ (x-x[0])) / denom if denom > 0 else 1./preferred
    ideal = float(np.clip(ideal, 1./high, 1./low))
    options = [ideal, 1./preferred, 1./high, 1./low]
    def score(k):
        drift = x + speed*s*k - x[0]
        return float(np.mean(drift**2) + (.15*speed*s[-1]*(k-1./preferred))**2)
    k = min(options, key=score)
    return s*k, x+speed*s*k-x[0]


def _sample_candidate(points, axes, quats, order, stroke, axis, speed, preferred,
                      low, high, spacing, event):
    xyz = points[order]
    rotations = _frames(axes[order], Rotation.from_quat(quats[order[0]]).as_matrix())
    t, _ = _clock(xyz, axis, speed, preferred, low, high)
    # Parameterize by time, then sample position and orientation proportionally.
    # Dense anchors are included exactly; cubic position and rotation splines
    # have continuous first/second derivatives in their interpolation domain.
    spline = CubicSpline(t, xyz, axis=0, bc_type="clamped")
    orientation = RotationSpline(t, rotations)
    chord = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    angular = (rotations[:-1].inv()*rotations[1:]).magnitude()
    count = np.maximum(1, np.ceil(np.maximum(chord/min(spacing, 2.5),
                                        angular/math.radians(2.))).astype(int))
    # Sample also by time to detect excessive curve travel between knots.
    count = np.maximum(count, np.ceil(np.diff(t)*high/min(spacing, 2.5)).astype(int))
    if count.sum()+1 > MAX_DENSE_POINTS:
        raise ValueError("Side-surface connection sample budget exceeded; use a smaller selected area.")
    _cancel(event)
    anchor_rows = np.r_[0, np.cumsum(count)]
    ts = np.concatenate([np.linspace(t[i], t[i+1], n, endpoint=False)
                         for i, n in enumerate(count)] + [t[-1:]])
    p = spline(ts)
    r = orientation(ts)
    aim = r.as_matrix()[:, :, 2]
    p[anchor_rows] = xyz
    aim[anchor_rows] = axes[order]
    slot = np.repeat(np.arange(len(count)), count)
    drift = p@axis+speed*ts-(p[0]@axis)
    return dict(nozzle_mm=p, direction=aim, quat_xyzw=r.as_quat(),
                clock_s=ts, anchor_rows=anchor_rows, stroke=stroke,
                anchor_clock_s=t, anchor_quat_xyzw=rotations.as_quat(),
                segment_anchor=slot, world_x_drift_mm=drift,
                conveyor_offset_mm=speed*ts,
                estimated_relative_speed_mm_s=np.linalg.norm(spline(ts, 1), axis=1))


def _check(route, result, source, vertices, faces, labels, view, surface,
           profile, event):
    from core.visible_side import CameraView
    p, aim = route["nozzle_mm"], route["direction"]
    d = float(profile["standoff_mm"])
    # Use complete CAD as obstacle; only visible selected side faces can
    # receive paint. Re-evaluate their camera visibility at inserted impacts.
    allowed = np.zeros(len(faces), bool)
    allowed[np.asarray(result["coverage_face_ids"], int)] = True
    allowed &= np.isin(labels, result["surface_ids"][source])
    tri = vertices[faces]
    cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    normals = cross / np.maximum(np.linalg.norm(cross, axis=1)[:,None], 1e-20)
    camera = CameraView(view, vertices, surface)
    impacts = np.full(p.shape, np.nan)
    face_ids = np.full(len(p), -1, dtype=int)
    valid = np.zeros(len(p), bool)
    reasons = np.full(len(p), "no_hit", dtype="<U24")
    for i, (q, a) in enumerate(zip(p, aim)):
        if i%32 == 0:
            _cancel(event)
        hit = surface.first_hit(q, q+a*(d+100.+max(.05,4*surface.tol)))
        if hit is None:
            continue
        impact, face = hit
        distance = float(np.linalg.norm(impact-q))
        if not (0 <= face < len(faces) and allowed[face]):
            reasons[i] = "outside_visible_scope"
            continue
        impacts[i], face_ids[i] = impact, face
        # Nominal surface-normal incidence may vary across a rounded corner;
        # never bless back-facing or less than 30° incidence.
        if not d-max(4*surface.tol, 1e-5) <= distance <= d+100.+max(4*surface.tol, 1e-5):
            reasons[i] = "standoff"
        elif -float(a@normals[face]) < .5-1e-8:
            reasons[i] = "incidence"
        elif not camera.point(impact, normals[face], lambda: _cancel(event)):
            reasons[i] = "camera_hidden"
        elif surface.collides(q, a):
            reasons[i] = "gun_collision"
        else:
            reasons[i] = "valid"
            valid[i] = True
    route.update(impact_mm=impacts, impact_faces=face_ids,
                 sample_valid=valid, segment_valid=valid[:-1]&valid[1:],
                 sampled_cad_valid=bool(valid.all()), invalid_reason=reasons)
    return route


def _repair_standoff(route, result, source, vertices, faces, labels, view, surface,
                     profile, axis, speed, event):
    """Refit a C2 curve through projected inserted samples, not the anchors.

    A spline chord across a convex CAD side can cut inside its required
    standoff envelope. Retract only inserted samples along their spray axis.
    Original positions and spray axes remain exact; recheck every sample.
    """
    if route["sampled_cad_valid"]:
        return route
    q = route["nozzle_mm"].copy()
    impact = route["impact_mm"]
    aim = route["direction"]
    d = float(profile["standoff_mm"])
    distances = np.linalg.norm(impact-q, axis=1)
    adjust = (~route["sample_valid"]) & np.isfinite(distances) & (distances < d)
    adjust[route["anchor_rows"]] = False
    if not adjust.any():
        return route
    q[adjust] -= aim[adjust]*(d-distances[adjust]+.05)[:,None]
    t = route["clock_s"]
    repaired = CubicSpline(t, q, axis=0, bc_type="clamped")
    # Include intermediate times between the new spline knots. This catches
    # new undershoot or extreme rotations; the result remains sampled only.
    ts = np.empty(2*len(t)-1)
    ts[::2]=t
    ts[1::2]=(t[:-1]+t[1:])/2
    if len(ts)>MAX_DENSE_POINTS:
        return route
    _cancel(event)
    rr=RotationSpline(route["anchor_clock_s"],Rotation.from_quat(route["anchor_quat_xyzw"]))(ts)
    now = dict(route, nozzle_mm=repaired(ts), direction=rr.as_matrix()[:,:,2],
               quat_xyzw=rr.as_quat(), clock_s=ts,
               anchor_rows=2*route["anchor_rows"],
               segment_anchor=np.repeat(route["segment_anchor"],2),
               world_x_drift_mm=repaired(ts)@axis+speed*ts-(q[0]@axis),
               conveyor_offset_mm=speed*ts,
               estimated_relative_speed_mm_s=np.linalg.norm(repaired(ts,1),axis=1))
    now["nozzle_mm"][now["anchor_rows"]]=q[route["anchor_rows"]]
    now["direction"][now["anchor_rows"]]=aim[route["anchor_rows"]]
    now=_check(now,result,source,vertices,faces,labels,view,surface,profile,event)
    # Compare fractions as the repair has twice the number of samples.
    return now if np.mean(now["sample_valid"])>np.mean(route["sample_valid"]) else route


def _swept_coverage(route, result, side_ids, vertices, faces, labels, surface, profile, event):
    """Diagnostic actual cone hits on frozen visible quadrature; no filtering."""
    from scipy.spatial import cKDTree
    from core.fast_paint_coverage import cone_hit_indices
    ids = np.asarray(result["coverage_face_ids"],int)
    mask = np.isin(labels[ids], list(side_ids))
    p = np.asarray(result["coverage_surface_mm"])[mask]
    weights = np.asarray(result["coverage_weights_mm2"])[mask]
    if not len(p):
        return 0.
    ids = ids[mask]
    tri = vertices[faces]
    cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal = cross / np.maximum(np.linalg.norm(cross,axis=1)[:,None],1e-20)
    tree = cKDTree(p)
    covered = np.zeros(len(p),bool)
    tangent = math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    depth = float(profile["standoff_mm"])+100.
    for q,a,ok in zip(route["nozzle_mm"],route["direction"],route["sample_valid"]):
        _cancel(event)
        if not ok:
            continue
        hit=cone_hit_indices(q,a,p,ids,normal,tree,covered,tangent,depth,
                            depth*math.hypot(1.,tangent),surface,lambda:_cancel(event))
        covered[hit]=True
        if covered.all():
            break
    return 100.*float(weights[covered].sum())/max(float(weights.sum()),1e-12)


def connect(result, vertices, faces, labels, side_ids, view, config, surface,
            profile, spacing, event, progress=lambda _:None):
    """Return one ordered preview, or a diagnostic; never delete input anchors."""
    from core.standard_waypoints import progress_event
    vertices=np.asarray(vertices,float); faces=np.asarray(faces,int); labels=np.asarray(labels,int)
    source = np.flatnonzero(np.isin(result["surface_ids"], list(side_ids)))
    if len(source) < 2:
        return dict(status="INSUFFICIENT_ANCHORS", source_indices=source,
                    message="At least two retained side waypoints are needed.", executable=False)
    _cancel(event)
    points = np.asarray(result["nozzle_mm"])[source]
    quats = np.asarray(result["quat_xyzw"])[source]
    axes = Rotation.from_quat(quats).as_matrix()[:,:,2]
    axis = np.array(config["axis"], float)
    axis /= np.linalg.norm(axis)
    vertical = np.array(view["vertical"], float)
    vertical /= np.linalg.norm(vertical)
    speed = float(config["conveyor_mm_s"])
    low, preferred, high = (float(config[k]) for k in ("minimum", "preferred", "maximum"))
    pitch = float(result["pitch_mm"])
    if not (np.isfinite([speed, low, preferred, high, pitch]).all()
            and speed > 0 and 0 < low <= preferred <= high and pitch > 0):
        raise ValueError("Invalid side-surface conveyor or painting speed.")
    # Strip membership and vertical sequence follow surface impact geometry.
    impacts = np.asarray(result["surface_mm"])[source]
    x,z = impacts@axis, impacts@vertical
    candidates = []
    for order, stroke in _orders(x,z,pitch):
        _cancel(event)
        xyz = points[order]
        t, drift = _clock(xyz, axis, speed, preferred, low, high)
        lengths = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        angle = np.arccos(np.clip(np.sum(axes[order[:-1]]*axes[order[1:]], axis=1),-1,1))
        # Horizontal compensation dominates, then orientation and route length.
        # Penalize sideways travel and too-wide start intervals separately.
        starts = np.r_[0,np.flatnonzero(np.diff(stroke))+1]
        excess = np.maximum(0., speed*np.diff(t[starts])-pitch)
        cost = (4*np.sqrt(np.mean(drift**2))/pitch
                + 2*np.sum(abs(np.diff(drift)))/(len(order)*pitch)
                + np.mean(angle)/math.pi
                + .30*lengths.sum()/(len(order)*pitch)
                + 3*float(excess.sum())/pitch)
        candidates.append((cost, order, stroke))
    progress_event(progress,"geometry",f"Side connector: {len(source)} anchors; {len(candidates)} conveyor-aware zigzag orders.")
    best=None
    # Check alternatives in ranked order. A successful candidate is preferred
    # to every invalid one; if none succeeds, keep the least-invalid preview.
    for cost,order,stroke in sorted(candidates,key=lambda item:item[0])[:6]:
        _cancel(event)
        try:
            route=_sample_candidate(points,axes,quats,order,stroke,axis,speed,preferred,low,high,spacing,event)
        except ValueError as exc:
            if "sample budget exceeded" not in str(exc):
                raise
            continue
        route=_check(route,result,source,vertices,faces,labels,view,surface,profile,event)
        for _ in range(2):
            repaired=_repair_standoff(route,result,source,vertices,faces,labels,view,surface,profile,axis,speed,event)
            if repaired is route:
                break
            route=repaired
        rank = (float(np.mean(~route["sample_valid"])),cost)
        if best is None or rank < best[0]:
            best=(rank,route,order)
        if route["sampled_cad_valid"]:
            break
    if best is None:
        return dict(status="CONNECTION_BUDGET_EXCEEDED", source_indices=source,
                    message="All connector candidates exceeded the sample budget; original anchors retained.",
                    executable=False)
    _,route,order=best
    anchor_rows=route["anchor_rows"]
    starts=np.r_[0,np.flatnonzero(np.diff(route["stroke"]))+1]
    strip_spacing=speed*np.diff(route["clock_s"][anchor_rows[starts]])
    # This is a nominal timing diagnostic, not a swept footprint proof.
    route.update(source_indices=source[order], original_anchor_count=len(source),
        stroke_count=len(starts), strip_start_spacing_mm=strip_spacing,
        max_world_x_drift_mm=float(np.max(np.abs(route["world_x_drift_mm"]))),
        estimated_time_s=float(route["clock_s"][-1]),
        path_length_mm=float(np.linalg.norm(np.diff(route["nozzle_mm"],axis=0),axis=1).sum()),
        nominal_overlap_ok=bool(np.all(strip_spacing<=pitch+1e-7)),
        status="CONNECTED_PREVIEW" if route["sampled_cad_valid"] else "CONNECTIONS_REQUIRE_REVIEW",
        executable=False,
        message="Continuous interpolated geometry; sampled CAD checks only. Robot motion and swept coverage not certified.")
    route["spray_on"] = route["sample_valid"].copy()
    route["sampled_swept_coverage_percent"] = _swept_coverage(
        route,result,side_ids,vertices,faces,labels,surface,profile,event)
    progress_event(progress,"geometry",f"Side connector: {len(source)} retained anchors, {route['stroke_count']} stroke groups, "
                   f"{len(route['nozzle_mm'])} connected samples, {int((~route['sample_valid']).sum())} invalid samples; "
                   f"estimated {route['estimated_time_s']:.2f}s, World X drift {route['max_world_x_drift_mm']:.1f} mm. Not executable.")
    return route
