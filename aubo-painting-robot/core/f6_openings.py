"""One ordered, continuous spray-on pass through multiple independent mouths."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def combine(routes, spacing):
    """Retain exact inserted orbits. Retract outside each mouth before traversing."""
    from core.cavity_contour import INSERTION
    from core.side_validation import MIN_MM
    from core.standard_special_patterns import MAX_KNOTS
    if len(routes) == 1:
        return routes[0][0]
    parts = []
    previous = None

    def line(a,b,qa,qb):
        length = max(np.linalg.norm(b-a),100*(qa.inv()*qb).magnitude())
        if length < 1e-8:
            return
        rotate = Slerp([0.,1.],Rotation.concatenate([qa,qb]))
        def at(t):
            return a+t[:,None]*(b-a), rotate(t)
        parts.append((length,at))

    for route,axis in routes:
        length,orbit = route["planar_orbit"]
        p = route["nozzle_mm"][0]
        q = Rotation.from_quat(route["quat_xyzw"][0])
        retract = (INSERTION + MIN_MM + 2.)*axis
        outside = p if "face_length_mm" in route else p-retract
        if previous is not None:
            last,exit_point,last_q = previous
            line(last,exit_point,last_q,last_q)
            line(exit_point,outside,last_q,q)
            line(outside,p,q,q)
        parts.append((length,lambda t,fn=orbit,size=length:fn(t*size)))
        end = route["nozzle_mm"][-1]
        previous = end,end-retract,Rotation.from_quat(route["quat_xyzw"][-1])

    # Quintic easing keeps velocity and acceleration continuous at every join.
    # Scale the clock by the peak slope so that no segment is undersampled.
    ends = np.cumsum([1.875*length for length,_ in parts])
    starts = np.r_[0.,ends[:-1]]
    def evaluate(distance):
        s = np.atleast_1d(distance)
        indices = np.searchsorted(ends,s,side="left").clip(0,len(parts)-1)
        points = np.empty((len(s),3))
        quats = np.empty((len(s),4))
        for i in np.unique(indices):
            mask = indices==i
            t = np.clip((s[mask]-starts[i])/(ends[i]-starts[i]),0.,1.)
            xyz,r = parts[i][1](t**3*(10+t*(-15+6*t)))
            points[mask],quats[mask] = xyz,r.as_quat()
        return points,Rotation.from_quat(quats)
    n = int(np.ceil(ends[-1]/min(spacing,2.)))
    if n >= MAX_KNOTS:
        raise ValueError("Combined opening contour exceeds the F6 sample budget")
    xyz,r = evaluate(np.linspace(0.,ends[-1],n+1))
    return dict(kind="big_hole",fixed_roll=True,nozzle_mm=xyz,quat_xyzw=r.as_quat(),
                spray_on=np.ones(n+1,bool),planar_orbit=(ends[-1],evaluate))


def inspect(v,f,labels,allowed,views,profile,spacing,event,progress,product,base,config,robot,stop):
    from core.cavity_selection import opening
    from core.cavity_contour import fit_rectangle,INSET
    from core.cavity_face import face_first
    from core.cavity_motion import check_open_orbit
    from core.f6_parallel import ordered_map

    def guide(i):
        mouth = opening(v,f,allowed & (labels==i),views[i])
        if mouth is None:
            raise ValueError(f"Surface {i}: expected a planar entrance")
        fit = fit_rectangle(mouth,mouth["ring"]-mouth["center"],preview=True)
        if fit[4]<INSET:
            raise ValueError(f"Surface {i}: insufficient contour inset")
        return face_first(mouth,fit,spacing,i,profile["standoff_mm"],stop),mouth["axis"]

    jobs = list(ordered_map(guide,sorted(views),min(len(views),event.guide_workers),stop))
    # Deterministic nearest endpoint ordering; full CAD checks include connectors.
    ordered = [jobs.pop(0)]
    while jobs:
        p = ordered[-1][0]["nozzle_mm"][-1]
        ordered.append(jobs.pop(min(range(len(jobs)),key=lambda j:
            np.linalg.norm(jobs[j][0]["nozzle_mm"][0]-p))))
    route = combine(ordered,spacing)
    info = dict(status="CAVITY_INSPECTION",attempts=[],executable=False,entry_views=views)
    return check_open_orbit(info,route,v,f,profile,product,base,config,robot,event,stop,progress)
