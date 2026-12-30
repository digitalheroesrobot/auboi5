"""Time the existing view-locked Hole guides for F6 simulation and replay."""
import json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from core.standard_special_patterns import (design_special_guides, HOLE_DEPTH_MM,
    HOLE_COLLISION_STEP_MM, HOLE_COLLISION_ANGLE_DEG, HOLE_RADIUS_REFINE_MM,
    HOLE_RADIUS_SEARCH_STEP_MM, hole_preview_guide, _mesh_geometry)


def hole_curve(routes):
    """Keep every original knot. Decelerate at changes of stroke direction."""
    parts=[]
    def append(points,quats,owner=-1):
        ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
        if not len(ds) or np.any(ds<=1e-8):
            raise ValueError("Coincident Hole guide points")
        arc=np.r_[0.,np.cumsum(ds)]
        rotation=Rotation.from_quat(quats)
        angles=(rotation[:-1].inv()*rotation[1:]).magnitude()
        # Account for tool turns as well as TCP travel when allocating time.
        weight=max(arc[-1],100.*angles.sum())
        parts.append((points,arc,rotation,angles,owner,weight))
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
        for phase,(a,b) in enumerate(zip(ends,ends[1:])):
            # Only the spokes and orbit change with radius.
            append(p[a:b+1],q[a:b+1],int(g["surface_id"]) if phase in (1,2,3) else -1)
        previous=p[-1],g["axis"],q[-1]
    return sum(part[-1] for part in parts)*np.pi/2,parts


def sample_holes(curve,product,duration,*,owners=None):
    length,parts=curve
    times,xyz,frames=[],[],[]
    start=0.
    count=1
    for points,arc,rotation,angles,owner,weight in parts:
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
        if owners is not None:owners.extend([owner]*len(u))
        times.append(start+u*seconds)
        xyz.append(np.column_stack([np.interp(s,arc,col) for col in points.T]))
        frames.append(Slerp(arc,rotation)(s).as_matrix())
        start+=seconds
    if owners is not None:owners.append(-1)
    elapsed=np.r_[np.concatenate(times),duration]
    local=np.vstack([*xyz,points[-1]])
    turns=np.concatenate([*frames,rotation[-1:].as_matrix()])
    return elapsed,local@product[:3,:3].T+1000*product[:3,3],product[:3,:3]@turns


def blocked_orbits(path,report):
    """Never shrink a different bore to resolve an insertion or transfer hit."""
    owner=np.asarray(path["orbit_owner"])
    hits=np.flatnonzero(report.get("gun_collision",[]))
    mid=np.asarray(report.get("gun_intervals",[]),int)
    ids=set(map(int,owner[hits]))
    for i in mid:
        ids.add(int(owner[i]))
    return ids if -1 not in ids else set()


def analyse(vertices,faces,labels,allowed,selected,methods,profile,spacing,event,progress,
            *,product,robot_base,vertical_config,robot_name,entry_views):
    from core.flange_auto import _inspect
    def stop():
        if event.is_set():
            raise RuntimeError("Hole analysis cancelled")
    stop()
    if not selected or any(methods.get(i)!="hole" for i in selected):
        raise ValueError("Select Hole surfaces only")
    # One station worker sees a single immutable mesh/profile/entry snapshot.
    # Retain pristine product-local guides only, never a retimed or reduced orbit.
    from copy import deepcopy
    cache=getattr(event,"station_guides",None)
    key=("hole",tuple(sorted(selected)))
    if cache is not None and key in cache:
        progress("[F6] Reusing checked hole geometry; revalidating motion")
        routes=deepcopy(cache[key])
    else:
        routes,_,_,_=design_special_guides(np.asarray(vertices),np.asarray(faces),np.asarray(labels),
            np.asarray(allowed,bool),selected,methods,{i:1 for i in selected},profile,spacing,event,
            progress,hole_entry_views=entry_views)
        if cache is not None:
            cache[key]=deepcopy(routes)
    if {g["surface_id"] for g in routes}!=set(selected):
        raise ValueError("Incomplete Hole guides")
    data=dict(status="HOLE_INSPECTION",executable=False,attempts=[],motion=vertical_config[0],
              robot_base=robot_base,robot_name=robot_name,entry_views=entry_views,
              holes=routes,guides=[g["nozzle_mm"] for g in routes],coverage_evaluated=False)
    try:
        data["radius_history"]=[]
        retries={}
        while True:
            stop()
            _inspect(data,routes,vertices,faces,profile,(),product,robot_base,vertical_config,
                     robot_name,event,stop,progress,None)
            if getattr(event, "atxx_path", None) is not None or "at4" in data or not data.get("six"):
                return data
            report=data["six"]
            if report["scene"] not in ("BLOCKED_BY_CAD","BLOCKED_BEFORE_AT3"):
                return data
            blocked=blocked_orbits(data["trajectory"],report)
            if not blocked:
                return data
            from core.f6_parallel import ordered_map
            v,f=np.asarray(vertices),np.asarray(faces)
            geometry=_mesh_geometry(v,f)
            caps={}
            for g in routes:
                patch=int(g["surface_id"])
                if patch not in blocked:
                    continue
                retries[patch]=retries.get(patch,0)+1
                step=HOLE_RADIUS_REFINE_MM if retries[patch]<=3 else HOLE_RADIUS_SEARCH_STEP_MM
                cap=g["radius_mm"]-step
                if cap<HOLE_RADIUS_REFINE_MM:
                    return data
                progress(f"[Hole {patch}] Gun contact · retrying radius ≤ {cap:.3f} mm")
                caps[patch]=cap
            if not caps:
                return data
            def retry(patch):
                return hole_preview_guide(v,f,np.asarray(labels),np.asarray(allowed,bool),patch,
                    *geometry,profile,spacing,event,entry_view=entry_views[patch],radius_cap=caps[patch])
            revised_by_id=dict(zip(caps,ordered_map(retry,caps,min(len(caps),getattr(event,"guide_workers",1)),stop)))
            updated=[]
            for g in routes:
                patch=int(g["surface_id"])
                if patch not in revised_by_id:
                    updated.append(g)
                    continue
                revised=revised_by_id[patch]
                data["radius_history"].append(dict(surface_id=patch,previous_mm=g["radius_mm"],
                    radius_mm=revised["radius_mm"],knots=int(np.count_nonzero(report["gun_collision"])),
                    intervals=len(report.get("gun_intervals",[]))))
                updated.append(revised)
            routes=updated
            data.update(holes=routes,guides=[g["nozzle_mm"] for g in routes])
            for key in ("trajectory","six","reason"):
                data.pop(key,None)
    except (ValueError,RuntimeError,OSError,ImportError) as exc:
        stop()
        data["reason"]=str(exc)
        return data


def save_inspection(path,ctx,data):
    from core.trajectory_export_naming import inspection_npz_path, unique_export_path

    base_path = inspection_npz_path(path, data)

    def encode(x):
        return json.dumps(x,default=lambda a:a.tolist())
    info={k:v for k,v in data.items() if k not in ("at4","six","trajectory","guides")}
    info["paint_summary"]=data.get("at4",{}).get("paint_summary")
    while True:
        target = unique_export_path(base_path)
        try:
            with open(target,"xb") as out:
                np.savez_compressed(out,vertices_mm=ctx["vertices"],faces=ctx["faces"],product=ctx["product"],
                    hole_json=encode(info),six_json=encode(data.get("six")),trajectory_json=encode(data.get("trajectory")))
            return target
        except FileExistsError:
            base_path = target
