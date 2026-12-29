"""F6 inclined arcs for body-facing annuli. All geometry is product-local mm."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from core.fast_paint_coverage import VTKSurface, _triangle_samples
from core.standard_spray_patterns import _fit_circle


def identify(vertices, faces, labels, allowed, selected):
    """Use the outer hull because ribs can split the inside boundary into loops."""
    v, f, labels = np.asarray(vertices, float), np.asarray(faces), np.asarray(labels)
    backs = []
    for patch in sorted(selected):
        mask = labels == patch
        if not mask.any() or not np.all(np.asarray(allowed)[mask]):
            raise ValueError(f"Flange {patch} requires a complete robot-owned face.")
        t = v[f[mask]]
        n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]).sum(axis=0)
        if np.linalg.norm(n) < 1e-8:
            continue
        n /= np.linalg.norm(n)
        q = v[np.unique(f[mask])]
        origin = q.mean(axis=0)
        if np.max(abs((q-origin)@n)) > .05:
            continue
        u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(n, u)))
        xy = (q-origin)@basis
        try:
            rim = xy[ConvexHull(xy).vertices]
        except QhullError:
            continue
        fit = _fit_circle(rim)
        if fit is None:
            continue
        offset, radius = fit
        center = origin + basis@offset
        angles = np.sort(np.arctan2(*(rim-offset).T[::-1]))
        if np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) > np.pi/3:
            continue
        inner = np.linalg.norm(xy-offset, axis=1).min()
        # A hub must extend out of the inner boundary on the spray side.
        delta = v-center
        depth = delta@n
        radial = np.linalg.norm(delta@basis, axis=1)
        edge = np.unique(f[mask])
        hub = edge[radial[edge] < inner+.08*radius]
        adjacent = np.unique(f[np.isin(f, hub).any(axis=1)])
        if inner > .05*radius and np.any(depth[adjacent] > .05) and np.any((depth > .1*radius) &
                (abs(radial-inner) < .12*radius)) and np.any(depth < -.01*radius):
            backs.append(dict(patch=patch, center=center, normal=n, inner=inner, radius=radius))
    if backs and len(backs) != len(selected):
        raise ValueError("Select flange backs separately from front faces.")
    return backs


def _valid(surface, point, axis):
    hit = surface.first_hit(point, point+150*axis)
    return (hit is not None and np.linalg.norm(hit[0]-point) >= 80
            and surface.closest_point(point)[2] >= 20 and not surface.collides(point, axis))


def _runs(valid):
    if valid.all():
        yield np.arange(len(valid)+1) % len(valid)
    else:
        for start in np.flatnonzero(valid & ~np.roll(valid, 1)):
            count = np.argmax(~np.roll(valid, -start))
            if count >= 5:
                yield np.arange(start+1, start+count-1) % len(valid)


def _arcs(back, basis, tilt, yaw, distance, fraction, surface, stop, toward=None):
    a, b = np.radians([tilt, yaw])
    theta = np.arange(120)*np.pi/60
    radial = np.stack((np.cos(theta), np.sin(theta)), axis=1)@basis.T
    if toward is not None:
        # Keep the wrist close to the shoulder on the far side. Restore the
        # larger tilt near the transfer for clearance past the opposite rim.
        blend = np.clip((radial@toward-.05)/.6, 0., 1.)
        a = a + (np.radians(47)-a)*(blend**2*(3-2*blend))[:, None]
    normal = back["normal"]
    tangent = np.cross(normal, radial)
    axes = -np.cos(a)*normal - np.sin(a)*(np.cos(b)*radial + np.sin(b)*tangent)
    radius = back["inner"] + fraction*(back["radius"]-back["inner"])
    points = back["center"] + radius*radial - distance*axes
    valid = np.empty(len(points), bool)
    for i, (p, d) in enumerate(zip(points, axes)):
        if i % 16 == 0:
            stop()
        valid[i] = _valid(surface, p, d)
    from core.f6_regions import current
    if current.get() is not None:
        valid &= current.get().hits(surface,points,axes,distance,stop)
    return [np.c_[points[idx], axes[idx]] for idx in _runs(valid)]


def _join(arcs, surface, stop):
    if len(arcs) == 1:
        return arcs[0]
    if len(arcs) != 2:
        return None
    # Try both traversal directions. Trim only the arc ends near the transfer.
    for trim in range(12):
        choices = []
        for a in (arcs[0], arcs[0][::-1]):
            for b in (arcs[1], arcs[1][::-1]):
                if min(len(a), len(b)) <= trim+3:
                    continue
                x, y = a[-1-trim], b[trim]
                choices.append((np.linalg.norm(x[:3]-y[:3]), a[:len(a)-trim], b[trim:]))
        for length, a, b in sorted(choices, key=lambda item:item[0]):
            stop()
            k = np.linspace(0, 1, max(26, int(length/4)+2))[:, None]
            bridge = (1-k)*a[-1]+k*b[0]
            norm = np.linalg.norm(bridge[:, 3:], axis=1)
            if norm.min() < .15:
                continue
            bridge[:, 3:] /= norm[:, None]
            if all(_valid(surface, row[:3], row[3:]) for row in bridge):
                return np.vstack((a, bridge[1:-1], b))
    return None


def _curve(knots, normal):
    # Allocate travel time to wrist rotation even when the TCP hardly moves.
    dp = np.linalg.norm(np.diff(knots[:, :3], axis=0), axis=1)
    da = np.linalg.norm(np.diff(knots[:, 3:], axis=0), axis=1)
    steps = np.maximum(dp, 110*da)
    if np.any(steps < 1e-8):
        raise ValueError("Degenerate flange-back connector.")
    # Gradually decelerate on both sides of a sharp change of direction.
    tangent = np.diff(knots[:, :3], axis=0)/steps[:, None]
    bends = np.flatnonzero(np.linalg.norm(np.diff(tangent, axis=0), axis=1) > .35)
    scale = np.ones_like(steps)
    for bend in bends:
        scale = np.maximum(scale, 1+2*np.exp(-((np.arange(len(steps))-bend-.5)/3)**2))
    s = np.r_[0., np.cumsum(steps*scale)]
    spline = CubicSpline(s, knots)
    # The quadratic derivative lies in the hull of its three Bernstein controls.
    velocity = spline(s, 1)[:, :3]
    middle = velocity[:-1]+np.diff(s)[:, None]*spline(s[:-1], 2)[:, :3]/2
    bound = np.linalg.norm(np.vstack((velocity, middle)), axis=1).max()
    if bound > 1:
        s *= bound
        spline = CubicSpline(s, knots)

    def evaluate(t):
        values = spline(t)
        z = values[..., 3:]
        z /= np.linalg.norm(z, axis=-1, keepdims=True)
        x = np.cross(normal, z)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        return values[..., :3], Rotation.from_matrix(np.stack((x, np.cross(z, x), z), axis=-1))
    return s[-1], evaluate


def _coverage(points, normal, guide, directions, cosine, surface, stop):
    owner = np.full(len(points), -1, int)
    for i, (p, d) in enumerate(zip(guide, directions)):
        if i % 16 == 0:
            stop()
        ids = np.flatnonzero(owner < 0)
        if not len(ids):
            break
        delta = points[ids]-p
        dist = np.linalg.norm(delta, axis=1)
        inside = (dist >= 80) & (dist <= 150) & (delta@d >= cosine*dist) & (-delta@normal >= .5*dist)
        for j in ids[inside]:
            if surface.clear_to_plane(p, points[j]):
                owner[j] = i
    return owner


def candidates(vertices, faces, labels, backs, profile, event, stop, progress, product, base):
    v, f = np.asarray(vertices), np.asarray(faces)
    normal = backs[0]["normal"]
    if len(backs) > 2 or (len(backs) == 2 and normal@backs[1]["normal"] > -.999):
        raise ValueError("Select one flange back or two opposing backs.")
    u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u)))
    surface = VTKSurface(v, f, profile, 1., solid_gun=True,
                         envelope_padding_mm=float(profile.get("gun_collision_clearance_mm", 2.)))
    selected = [b["patch"] for b in backs]
    points, ids, weights, _, _ = _triangle_samples(v, f, np.isin(labels, selected),
                                                  4., event, 24000, adaptive=True)
    from core.f6_regions import current
    if current.get() is not None:
        keep=current.get().contains(points,ids)
        points,ids,weights=points[keep],ids[keep],weights[keep]
        if set(np.asarray(labels)[ids])!=set(selected):
            raise ValueError("No confirmed samples on one selected back")
    cosine = np.cos(np.radians(float(profile["spray_cone_angle_deg"])/2))
    delta = base[:3, 3]-product[:3, 3]-product[:3, :3]@np.mean(
        [b["center"] for b in backs], axis=0)/1000
    delta[0] = 0.  # carriage X is determined later by the moving search
    toward = delta@product[:3, :3]
    toward -= (toward@normal)*normal
    adaptive = []
    if np.linalg.norm(toward) > 1e-8:
        toward /= np.linalg.norm(toward)
        adaptive = [(25, 0, 100, .76)] + [(a, 0, 110, .76) for a in (25, 20, 15, 30)]
    fixed = ((47, 0, 110, .76), (35, 0, 110, .74),
            (45, 0, 120, .30), (40, 30, 115, .72), (40, -30, 115, .72),
            (50, 0, 100, .76), (35, 0, 130, .72))
    fallback = None
    offered = False
    for tilt, yaw, distance, fraction in [*adaptive, *fixed]:
        direction = toward if (tilt, yaw, distance, fraction) in adaptive else None
        stop()
        progress(f"[Flange back] {tilt}° tilt · {yaw}° yaw · {distance} mm")
        groups = [_arcs(back, basis, tilt, yaw, distance, fraction, surface, stop, direction)
                  for back in backs]
        if not all(groups):
            continue
        arcs = [arc for group in groups for arc in group]
        if direction is not None and len(arcs) == 2:
            # Prefer joining the two ends nearest the selected robot.
            for i, arc in enumerate(arcs):
                if (arc[-1, :3]-arc[0, :3])@direction * (1 if i == 0 else -1) < 0:
                    arcs[i] = arc[::-1]
        knots = _join(arcs, surface, stop)
        if knots is None:
            continue
        length, evaluate = _curve(knots, normal)
        guide, rotations = evaluate(np.linspace(0, length, int(np.ceil(length/2))+1))
        directions = rotations.as_matrix()[:, :, 2]
        for i, (p, d) in enumerate(zip(guide, directions)):
            if i % 64 == 0:
                stop()
            if not _valid(surface, p, d):
                break
        else:
            owner = np.full(len(ids), -1, int)
            scores = []
            for back in backs:
                mask = np.asarray(labels)[ids] == back["patch"]
                owner[mask] = _coverage(points[mask], back["normal"], guide[::3],
                                         directions[::3], cosine, surface, stop)
                scores.append(100*weights[mask & (owner >= 0)].sum()/weights[mask].sum())
            owner[owner >= 0] *= 3
            covered = weights[owner >= 0].sum()
            info = dict(flange_back=True, back_coverage_percent=scores, tilt_deg=tilt,
                max_tilt_deg=47 if direction is not None else tilt, yaw_deg=yaw,
                selected_area_mm2=weights.sum(), represented_area_mm2=covered,
                sampled_coverage_percent=100*covered/weights.sum(), coverage_surface_mm=points,
                coverage_owner_index=owner, coverage_face_ids=ids, coverage_weights_mm2=weights,
                selected_surface_ids=selected, standoff_mm=distance)
            route = dict(kind="flange", face_passes=len(arcs), nozzle_mm=guide,
                         planar_orbit=(length, evaluate), spray_on=np.ones(len(guide), bool))
            if min(scores) >= 90:
                offered = True
                yield [route], surface, info
            elif fallback is None or min(scores) > min(fallback[2]["back_coverage_percent"]):
                fallback = [route], surface, info
    if not offered:
        if fallback is None:
            raise ValueError("No continuous flange-back arc within CAD, gun and spray distance limits.")
        yield fallback
