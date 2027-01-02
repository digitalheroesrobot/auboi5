"""Face-first Large Opening guide. The inserted orbit remains an exact suffix."""
import numpy as np
from scipy.interpolate import BPoly, CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from core.cavity_contour import INSERTION, build
from core.standard_special_patterns import MAX_KNOTS


def _radius(loop, directions, stop):
    """First positive ray intersection with a closed planar polygon."""
    edge = np.roll(loop, -1, axis=0) - loop
    result = np.full(len(directions), np.inf)
    for i in range(0, len(directions), 128):
        stop()
        x, y = directions[i:i+128].T[:, :, None]
        den = x*edge[:, 1] - y*edge[:, 0]
        den[abs(den) < 1e-12] = np.nan
        u = (y*loop[:, 0] - x*loop[:, 1])/den
        r = (loop[:, 0]*edge[:, 1] - loop[:, 1]*edge[:, 0])/den
        ok = (u >= -1e-9) & (u <= 1+1e-9) & (r > 0)
        result[i:i+128] = np.min(np.where(ok, r, np.inf), axis=1)
    return result


def _perimeter(points, step):
    """Sample a closed polygon uniformly in millimetres, including long sides."""
    closed = np.vstack((points, points[0]))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if arc[-1] <= 0:
        raise ValueError("Degenerate opening perimeter")
    # Bound fitting work only. The final path still uses the requested spacing.
    count = int(np.clip(np.ceil(arc[-1]/step), 64, MAX_KNOTS))
    s = np.linspace(0., arc[-1], count, endpoint=False)
    return np.column_stack([np.interp(s, arc, column) for column in closed.T]), arc[-1]/count


def _face_curve(mouth, fit, d, step, stop):
    center, basis, spans = fit[:3]
    axis = mouth["axis"]
    # Match the old start tangent (+local X) and finish slightly upstream.
    ring = (mouth["ring"]-center) @ basis.T
    others = [(loop-center) @ basis.T for loop in mouth["loops"] if loop is not mouth["ring"]]
    # Uniform angles undersample the ends of elongated openings. Include
    # every CAD corner as well as samples along the physical rim.
    samples, _ = _perimeter(ring, step)
    x, y = np.vstack([samples, ring, *others]).T
    angle = np.unique(np.r_[0., np.arctan2(x, -y) % (2*np.pi)])
    dirs = np.column_stack((np.sin(angle), -np.cos(angle)))
    inner = _radius(ring, dirs, stop)
    outer = np.minimum.reduce([_radius(loop, dirs, stop) for loop in others])
    if not np.isfinite(outer).all() or not np.all(outer > inner):
        raise ValueError("No continuous face band around the selected opening")
    # Round CAD corners without crossing the selected rim or a bolt hole.
    width = np.min(outer-inner)
    mid, pitch = _perimeter(dirs*((inner+outer)/2)[:, None], min(step, width/6))
    for fraction in (.35, .18, .09, .04):
        sigma = fraction*width/pitch
        xy = gaussian_filter1d(mid, sigma, axis=0, mode="wrap")
        radius = np.linalg.norm(xy, axis=1)
        rays = xy/radius[:, None]
        if (np.all(radius > _radius(ring, rays, stop)) and
                all(np.all(radius < _radius(loop, rays, stop)) for loop in others)):
            break
    else:
        raise ValueError("Cannot fit a smooth pass on the selected opening face")
    seam = np.argmin(np.linalg.norm(xy-[-min(spans[0], .25*d), -inner[0]], axis=1))
    points = center - d*axis + np.roll(xy, -seam, axis=0) @ basis
    points = np.vstack((points, points[0]))
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return arc[-1], CubicSpline(arc, points, bc_type="periodic")


def face_first(mouth, fit, spacing, label, standoff, stop):
    """One closed face pass, tangent insertion and unchanged 10° inner orbit."""
    inside = build(mouth, fit, spacing, {label}, stop, tilt_deg=10.)
    inner_length, orbit = inside["planar_orbit"]
    step = min(2., spacing)
    length, face = _face_curve(mouth, fit, standoff, step, stop)
    axis = mouth["axis"]
    x = fit[1][0]
    front = Rotation.from_matrix(np.column_stack((x, np.cross(axis, x), axis)))
    tilt = (front.inv()*Rotation.from_quat(inside["quat_xyzw"][0])).as_rotvec()
    a, b = face(0.), inside["nozzle_mm"][0]
    # Bezier with collinear endpoint controls. Match both travel
    # tangents and ease tilt independently, without a stop or duplicate knot.
    handle = min(.085*np.linalg.norm(b-a), .45*fit[2][0]+.25*fit[3])
    u = handle*face(0., 1)
    v = handle*x
    # Move radially clear of the rim before descending to the inserted pose.
    over = b - (standoff+INSERTION)*axis
    link = BPoly(np.array([a,a+u,a+2*u,over,over,over-2*v,b-2*v,b-v,b])[:,None,:], [0.,1.])
    t = np.linspace(0., 1., 513)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(link(t), axis=0), axis=1))]
    parameter = CubicSpline(arc, t)
    join = length+arc[-1]

    def evaluate(distance):
        s = np.atleast_1d(distance)
        xyz = np.empty((len(s),3))
        quat = np.empty((len(s),4))
        flat = s < length
        xyz[flat] = face(s[flat])
        quat[flat] = front.as_quat()
        bridge = (s >= length) & (s < join)
        if bridge.any():
            w = parameter(s[bridge]-length)
            xyz[bridge] = link(w)
            blend = w**3*(10+w*(-15+6*w))
            quat[bridge] = (front*Rotation.from_rotvec(blend[:,None]*tilt)).as_quat()
        inner = s >= join
        if inner.any():
            xyz[inner], rotations = orbit(s[inner]-join)
            quat[inner] = rotations.as_quat()
        return xyz, Rotation.from_quat(quat)

    n, m = int(np.ceil(length/step)), int(np.ceil(arc[-1]/step))
    total = n+m+len(inside["nozzle_mm"])
    if total > MAX_KNOTS:
        raise ValueError("Face and opening exceed the F6 sample budget")
    prefix = np.r_[np.linspace(0.,length,n,endpoint=False), np.linspace(length,join,m,endpoint=False)]
    pos, rot = evaluate(prefix)
    return dict(inside, nozzle_mm=np.vstack((pos, inside["nozzle_mm"])),
                direction=np.vstack((rot.as_matrix()[:,:,2], inside["direction"])),
                quat_xyzw=np.vstack((rot.as_quat(), inside["quat_xyzw"])),
                spray_on=np.ones(total,bool), control_indices=np.arange(total),
                phases=["face"]*(n+1)+["insertion"]*(m-1)+inside["phases"],
                face_length_mm=length, interior_start_mm=join,
                planar_orbit=(join+inner_length,evaluate))
