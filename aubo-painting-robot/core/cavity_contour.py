"""One entrance-relative orbit, parameterized by exact travel in product mm."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from core.standard_special_patterns import MAX_KNOTS

INSET = 30.
INSERTION = 20.


def entrance(g):
    if not g["kind"].endswith("blind cavity"):
        raise ValueError("Cavity Contour requires one blind opening")
    rim = np.array([a for a, _, _ in g["rim"]]) - g["center"]
    if np.ptp(rim @ g["axis"]) > 2.:
        raise ValueError("Entrance is not planar within 2 mm")
    if g["depth"] <= INSERTION:
        raise ValueError("Cavity too shallow for 20 mm insertion")
    return fit_rectangle(g,rim)


def fit_rectangle(g,rim,*,preview=False):
    """Fit from the centered entrance ring alone, independent of floor topology."""
    xy = rim @ g["basis"][:2].T
    try:
        hull = ConvexHull(xy)
    except QhullError as exc:
        raise ValueError("Degenerate cavity entrance") from exc
    area = abs(xy[:,0] @ np.roll(xy[:,1], -1) - xy[:,1] @ np.roll(xy[:,0], -1))/2
    if not np.isclose(area, hull.volume, rtol=1e-6):
        raise ValueError("Concave opening cannot use a convex contour")

    # Oriented bounding box, independent of vertex density. Bound the cost
    # on finely tessellated fillets and check containment against every edge.
    ring = xy[hull.vertices]
    edge = np.roll(ring,-1,axis=0)-ring
    angles = np.unique(np.arctan2(edge[:,1],edge[:,0]) % (np.pi/2))
    if len(angles)>256:
        angles = np.r_[angles[np.linspace(0,len(angles)-1,255,dtype=int)],
                       np.arctan2(*edge[np.argmax(np.linalg.norm(edge,axis=1))][::-1])]
    u = np.array([np.cos(angles),np.sin(angles)])
    v = np.array([-u[1],u[0]])
    k = np.argmin(np.ptp(ring@u,axis=0)*np.ptp(ring@v,axis=0))
    axes = np.array([u[:,k],v[:,k]])
    local = ring@axes.T
    center = ((local.min(0)+local.max(0))/2)@axes
    size = np.ptp(local,axis=0)
    normals = hull.equations[:,:2]
    distance = -hull.equations[:,2]-normals@center
    room = min(float(size.min()/2),float(distance.min()))
    if room <= 1e-6:
        raise ValueError("No usable clearance at the entrance center")
    inset = INSET
    if room <= INSET+1e-6:
        if not preview:
            raise ValueError(f"Opening {size[0]:.1f} × {size[1]:.1f} mm cannot retain a 30 mm inset")
        inset = .75*room
    half = size/2-inset
    # Keep straight sections even when a 20 mm fillet would consume them.
    radius = min(40.,max(20.,half.min()*.6),.8*(room-inset))
    available = distance-inset-radius
    spans = half-radius
    scale = min(1.,float(np.min(available/(abs(normals@axes.T)@spans))))
    if scale <= 0:
        raise ValueError("No rounded rectangle fits the entrance clearance")
    return (g["center"]+center@g["basis"][:2],axes@g["basis"][:2],spans*scale,radius,inset,size)


def build(g,geometry,spacing,labels,stop,*,tilt_deg=5.):
    stop()
    center,basis,spans,radius = geometry[:4]
    origin = center+INSERTION*g["axis"]
    normal = np.array([[0.,-1.],[1.,0.],[0.,1.],[-1.,0.]])
    tangent = np.roll(normal,-1,axis=0)
    straight = np.tile(2*spans,2)
    arc = np.pi*radius/2
    ends = np.cumsum(straight+arc)
    length = ends[-1]

    def evaluate(s):
        # Start at the middle of a straight edge and wrap exactly at the seam.
        s = (np.atleast_1d(s)%length+spans[0])%length
        i = np.searchsorted(ends,s,side="right")
        t = s-np.r_[0.,ends[:-1]][i]
        f = np.clip((t-straight[i])/arc,0.,1.)
        n,forward = normal[i],tangent[i]
        base = n*spans+forward*(np.minimum(t,straight[i])-straight[i]/2)[:,None]

        def radial(x):
            a = (np.pi/2*x)[:,None]
            return n*np.cos(a)+forward*np.sin(a)

        xyz = origin+(base+radius*radial(f))@basis
        # Quintic blend makes tilt rate and acceleration zero at each join.
        side = radial(f**3*(10+f*(-15+6*f)))@basis
        tilt = np.deg2rad(tilt_deg)
        z = np.cos(tilt)*g["axis"]+np.sin(tilt)*side
        y = np.cross(z,basis[0])
        y /= np.linalg.norm(y,axis=1)[:,None]
        return xyz,Rotation.from_matrix(np.stack([np.cross(y,z),y,z],axis=2))

    count = max(64,int(np.ceil(length/min(2.,spacing,max(.1,radius/4)))))
    if count >= MAX_KNOTS:
        raise ValueError("Contour sample budget exceeded")
    xyz,rot = evaluate(np.linspace(0,length,count+1))
    return dict(kind="big_hole",surface_id=1,surface_ids=sorted(labels),
                nozzle_mm=xyz,direction=rot.as_matrix()[:,:,2],quat_xyzw=rot.as_quat(),
                spray_on=np.ones(count+1,bool),control_indices=np.arange(count+1),
                phases=["contour"]*(count+1),fixed_roll=True,
                planar_orbit=(length,evaluate))
