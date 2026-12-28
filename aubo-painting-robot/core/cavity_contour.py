"""Entrance-relative F6 guides. All distances are product-local millimetres."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog

from core.standard_special_patterns import Guide

INSET = 30.
MAX_PASSES = 4


def entrance(g):
    if not g["kind"].endswith("blind cavity"):
        raise ValueError("Cavity Contour requires one blind opening")
    rim = np.array([a for a, _, _ in g["rim"]]) - g["center"]
    if np.ptp(rim @ g["axis"]) > 2.:
        raise ValueError("Entrance is not planar within 2 mm")
    xy = rim @ g["basis"][:2].T
    try:
        hull = ConvexHull(xy)
    except QhullError as exc:
        raise ValueError("Degenerate cavity entrance") from exc
    area = abs(xy[:,0] @ np.roll(xy[:,1], -1) - xy[:,1] @ np.roll(xy[:,0], -1))/2
    if not np.isclose(area, hull.volume, rtol=1e-6):
        raise ValueError("Concave opening cannot use a convex contour")
    planes = hull.equations
    fit = linprog([0,0,-1], A_ub=np.c_[planes[:,:2], np.ones(len(planes))],
                  b_ub=-planes[:,2], bounds=(None,None), method="highs")
    if not fit.success or fit.x[2] <= INSET + 1:
        raise ValueError("Insufficient entrance width for a 30 mm inset")
    return planes, fit.x


def loop(g, geometry, inset, spacing):
    planes, fit = geometry
    shifted = planes.copy()
    shifted[:,2] += inset
    try:
        pts = HalfspaceIntersection(shifted, fit[:2]).intersections
        pts = pts[ConvexHull(pts).vertices]
    except QhullError as exc:
        raise ValueError("Collapsed entrance offset") from exc
    # Start on a straight section. Periodic smoothing rounds both position and tilt.
    k = np.argmax(np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1))
    pts = np.roll(pts,-k,axis=0)
    mid = pts[:2].mean(0)
    pts = np.vstack([mid,pts[1:],pts[0],mid])
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    count = max(64,int(np.ceil(arc[-1]/min(2.,spacing))))
    if count > 30000:
        raise ValueError("Contour sample budget exceeded")
    t = np.arange(count)*arc[-1]/count
    xy = np.stack([np.interp(t,arc,x) for x in pts.T],axis=1)
    sigma = min(10.,(fit[2]-inset)/3)*count/arc[-1]
    xy = gaussian_filter1d(xy,sigma,axis=0,mode="wrap")
    tangent = np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0)
    outward = np.c_[tangent[:,1],-tangent[:,0]]
    outward /= np.linalg.norm(outward,axis=1)[:,None]
    basis = g["basis"][:2]
    return g["center"]+xy@basis, outward@basis


def next_inset(g, geometry, result, current, pitch):
    """Only add a ring if uncovered bottom samples extend farther inward."""
    if result["excess_samples"] or pitch < 1.:
        return None
    missed = (result["visit_count"]==0) & g["bottom"][result["coverage_face_ids"]]
    if not missed.any():
        return None
    planes, fit = geometry
    xy = (result["coverage_surface_mm"][missed]-g["center"])@g["basis"][:2].T
    deepest = max(np.min(-block@planes[:,:2].T-planes[:,2],axis=1).max()
                  for block in np.array_split(xy,max(1,len(xy)//256)))
    candidate = min(current+pitch,deepest,fit[2]-2.)
    return candidate if candidate > current+1. else None


def build(g, geometry, surface, d, spacing, insets, labels, stop):
    axis = g["axis"]
    guide = Guide("big_hole",1,labels)
    for index,inset in enumerate(insets):
        points, outward = loop(g,geometry,inset,spacing)
        # Keep the same seam across nested loops and paint the connector.
        if index:
            j = np.argmin(np.linalg.norm(points-guide.xyz[-1],axis=1))
            points,outward = (np.roll(x,-j,axis=0) for x in (points,outward))
        depths = []
        limits = []
        for p,side in zip(points,outward):
            stop()
            hit = surface.first_hit(p-axis, p+(g["depth"]+2)*axis)
            if hit is None or not g["bottom"][hit[1]]:
                raise ValueError("Contour has no visible selected bottom")
            depths.append(hit[0])
            # Reduce the tilt near a slope or a wall that intercepts the centre ray.
            for angle in ([0.] if index else [5.,3.,1.,0.]):
                tilt = np.deg2rad(angle)
                a = axis*np.cos(tilt)+side*np.sin(tilt)
                tcp = hit[0]-d*np.cos(tilt)*axis
                target = surface.first_hit(tcp,tcp+2*d*a)
                if (target is not None and g["bottom"][target[1]]
                        and -a@g["normals"][target[1]] >= .5):
                    limits.append(tilt)
                    break
            else:
                raise ValueError("No admissible tilt within 0–5 degrees")
        # A smooth lower envelope avoids isolated jumps in angular velocity.
        from scipy.ndimage import minimum_filter1d
        tilt = gaussian_filter1d(minimum_filter1d(limits,17,mode="wrap"),2.,mode="wrap")
        directions = np.cos(tilt)[:,None]*axis+np.sin(tilt)[:,None]*outward
        tcp = np.asarray(depths)-d*np.cos(tilt)[:,None]*axis
        for i in range(len(points)+1):
            j = i%len(points)
            guide.add(tcp[j],directions[j],True,"contour",True)
    route = guide.result(locator=surface,distance=d,stop=stop,offset=True,fixed_roll=True)
    # Fixed entrance reference avoids wrist roll drift at the closing seam.
    z = route["direction"]
    y = np.cross(z,g["basis"][0])
    y /= np.linalg.norm(y,axis=1)[:,None]
    route["quat_xyzw"] = Rotation.from_matrix(np.stack([np.cross(y,z),y,z],axis=2)).as_quat()
    return route
