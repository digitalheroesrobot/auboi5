"""Time the existing view-locked Hole guides for F6 simulation and replay."""
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from core.standard_special_patterns import (design_special_guides, HOLE_DEPTH_MM,
    HOLE_COLLISION_STEP_MM, HOLE_COLLISION_ANGLE_DEG)


def hole_curve(routes):
    """Keep every original knot. Decelerate at changes of stroke direction."""
    parts=[]
    def append(points,quats):
        ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if not len(ds) or np.any(ds<=1e-8):
            raise ValueError("Coincident Hole guide points")
        arc=np.r_[0.,np.cumsum(ds)]
        rotation=Rotation.from_quat(quats)
        angles=(rotation[:-1].inv()*rotation[1:]).magnitude()
        # Account for tool turns as well as TCP travel when allocating time.
        weight=max(arc[-1],100.*angles.sum())
        parts.append((points,arc,rotation,angles,weight))
    previous=None
    for g in routes:
        if (g["kind"]!="hole" or not g["radius_verified"] or not g["gun_checked"]
                or not np.all(g["spray_on"])):
            raise ValueError("Expected a fully checked continuous Hole guide")
        p,q=g["nozzle_mm"],g["quat_xyzw"]
        if previous is not None:
            # Leave the bore before crossing to the next selected entrance.
            last,axis,quat=previous
            a=last-HOLE_DEPTH_MM*axis
            b=p[0]-HOLE_DEPTH_MM*g["axis"]
            append(np.array([last,a]),[quat,quat])
            append(np.array([a,b]),[quat,q[0]])
            append(np.array([b,p[0]]),[q[0],q[0]])
        phases=np.asarray(g["phases"])
        ring=np.flatnonzero(phases=="ring")
        ends=[0,np.flatnonzero(phases=="insert")[-1],ring[0],ring[-1],
              np.flatnonzero(phases=="recenter")[-1],len(p)-1]
        for a,b in zip(ends,ends[1:]):
            append(p[a:b+1],q[a:b+1])
        previous=p[-1],g["axis"],q[-1]
    return sum(part[-1] for part in parts)*np.pi/2,parts


def sample_holes(curve,product,duration):
    length,parts=curve
    times,xyz,frames=[],[],[]
    start=0.
    count=1
    for points,arc,rotation,angles,weight in parts:
        # Inverse of the cosine stroke law, evaluated at each original point.
        knots=np.arccos(np.clip(1-2*arc/arc[-1],-1.,1.))/np.pi
        seconds=duration*weight*np.pi/(2*length)
        subdivisions=np.ceil(np.maximum.reduce([np.diff(knots)*seconds/.01,
            2*np.diff(arc)/HOLE_COLLISION_STEP_MM,
            2*np.degrees(angles)/HOLE_COLLISION_ANGLE_DEG])).astype(int)
        count+=int(sum(subdivisions))
        if count>30000:
            raise ValueError("Hole path exceeds the F6 sample budget")
        u=np.concatenate([np.linspace(a,b,n,endpoint=False)
                          for a,b,n in zip(knots,knots[1:],subdivisions)])
        s=np.clip(arc[-1]*(1-np.cos(np.pi*u))/2,0.,arc[-1])
        times.append(start+u*seconds)
        xyz.append(np.column_stack([np.interp(s,arc,col) for col in points.T]))
        frames.append(Slerp(arc,rotation)(s).as_matrix())
        start+=seconds
    elapsed=np.r_[np.concatenate(times),duration]
    local=np.vstack([*xyz,points[-1]])
    turns=np.concatenate([*frames,rotation[-1:].as_matrix()])
    return elapsed,local@product[:3,:3].T+1000*product[:3,3],product[:3,:3]@turns


def analyse(vertices,faces,labels,allowed,selected,methods,profile,spacing,event,progress,
            *,product,robot_base,vertical_config,robot_name,entry_views):
    from core.flange_auto import _inspect
    def stop():
        if event.is_set():
            raise RuntimeError("Hole analysis cancelled")
    stop()
    if not selected or any(methods.get(i)!="hole" for i in selected):
        raise ValueError("Select Hole surfaces only")
    routes,_,_,_=design_special_guides(np.asarray(vertices),np.asarray(faces),np.asarray(labels),
        np.asarray(allowed,bool),selected,methods,{i:1 for i in selected},profile,spacing,event,
        progress,hole_entry_views=entry_views)
    if {g["surface_id"] for g in routes}!=set(selected):
        raise ValueError("Incomplete Hole guides")
    data=dict(status="HOLE_INSPECTION",executable=False,attempts=[],motion=vertical_config[0],
              robot_base=robot_base,robot_name=robot_name,entry_views=entry_views,
              holes=routes,guides=[g["nozzle_mm"] for g in routes],coverage_evaluated=False)
    try:
        return _inspect(data,routes,vertices,faces,profile,(),product,robot_base,vertical_config,
                        robot_name,event,stop,progress,None)
    except (ValueError,RuntimeError,OSError,ImportError) as exc:
        stop()
        data["reason"]=str(exc)
        return data


def save_inspection(path,ctx,data):
    def encode(x):
        return json.dumps(x,default=lambda a:a.tolist())
    info={k:v for k,v in data.items() if k not in ("at4","six","trajectory","guides")}
    info["paint_summary"]=data.get("at4",{}).get("paint_summary")
    with open(path,"xb") as out:
        np.savez_compressed(out,vertices_mm=ctx["vertices"],faces=ctx["faces"],product=ctx["product"],
            hole_json=encode(info),six_json=encode(data.get("six")),trajectory_json=encode(data.get("trajectory")))
