"""Read-only ATXXX touch-up proposals. No AT4/AT5 or execution credentials."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.atxxx import ROBOTS
from core.fast_paint_coverage import VTKSurface
from core import side_motion


def regions(triangles, labels, bits, area):
    """Vertex-connected missed tiles within a CAD patch, including split edges."""
    missing = np.flatnonzero(bits == 0)
    if not missing.size:
        return []
    vertices = np.round(triangles[missing].reshape(-1,3), 6)
    keys = np.column_stack((np.repeat(labels[missing],3),vertices))
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    # Connect via vertices instead of building a clique at each shared corner.
    n = len(missing)
    graph = coo_matrix((np.ones(3*n,bool),(np.repeat(np.arange(n),3),n+ids.ravel())),
                       shape=(n+ids.max()+1,)*2)
    _, group = connected_components(graph,directed=False)
    order = np.argsort(group[:n])
    parts = np.split(missing[order],np.flatnonzero(np.diff(group[order]))+1)
    return sorted(parts,key=lambda cells:-area[cells].sum())


def _station(track, profile, vertices, faces):
    from core.aubo_workplace import validate_base
    z = track["_station"]
    frame = validate_base(z["product"])
    base = validate_base(z["ml_robot_base"])
    cfg = dict(zip(z["ml_condition_names"],z["ml_conditions"]))
    known = dict(zip(z["ml_condition_names"],z["ml_condition_known"]))
    keys = ("conveyor_mm_s","requested_mm_s","maximum_mm_s","x_min_m","x_max_m")
    if not all(known.get(k) and np.isfinite(cfg[k]) for k in keys):
        raise ValueError("Missing conveyor or spray speed settings")
    speed, requested, maximum, lo, hi = (cfg[k] for k in keys)
    x = z["ml_origin_x_mm"]
    t = z["ml_time_s"]
    if (min(speed,requested,maximum)<=0 or x.shape!=t.shape or
            not np.allclose(x-x[0],speed*(t-t[0]),atol=.01,rtol=0)
            or x[0]<lo*1000-.01 or x[-1]>hi*1000+.01):
        raise ValueError("Inconsistent conveyor clock")
    motion = dict(workspace_x_min_m=lo,workspace_x_max_m=hi,workspace_conveyor_speed_mm_s=speed)
    surface = VTKSurface(vertices,faces,profile,1.,solid_gun=True,
                         envelope_padding_mm=profile.get("gun_collision_clearance_mm",2.))
    # Require the central spray ray to hit a facing CAD face at knots and midpoints.
    tri = vertices[faces]
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    surface.cavity_normals = normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    return dict(identity=str(z.get("ml_robot_model","")),frame=frame,base=base,motion=motion,rate=min(requested,maximum),
                span=[x[0],x[-1]],tree=cKDTree(track["points"]),surface=surface,
                cone=track["cone"],depth=float(np.clip(profile["standoff_mm"],80.,150.)))


def _solve(station, center, normal, tangent, half, tools, stop):
    """Search both ends of the occupied conveyor interval. Reserve transfer space."""
    from Trajectory_Search import branches
    from core.side_validation import clearance, gun_test
    model,spec,wall = tools
    frame,base,motion = (station[k] for k in ("frame","base","motion"))
    speed = motion["workspace_conveyor_speed_mm_s"]
    axis = -normal
    depth = station["depth"]
    origin = center-axis*depth
    distance = station["tree"].query(origin)[0]
    if station["surface"].collides(origin,axis):
        return None
    lo,hi = 1000*motion["workspace_x_min_m"],1000*motion["workspace_x_max_m"]
    for width in (half, min(half*.4,2.)):
        duration = 2*width/station["rate"]
        count = max(3,int(np.ceil(duration/.01))+1)
        if count>1000:
            continue
        local = origin + np.linspace(-width,width,count)[:,None]*tangent
        display = local@frame[:3,:3].T+1000*frame[:3,3]
        rotation = frame[:3,:3]@np.column_stack((tangent,np.cross(axis,tangent),axis))
        path = dict(display_mm=display,met=True,world_quat_xyzw=np.tile(
                    Rotation.from_matrix(rotation).as_quat(),(count,1)))
        surface = station["surface"]
        clearance(path,frame,surface,stop)
        if not path["met"] or gun_test(path,frame,surface,stop).any():
            continue
        for gap in (.5, 2., 5.):
            starts = (station["span"][1]+speed*gap,station["span"][0]-speed*(gap+duration))
            for start in starts:
                stop()
                x = start+speed*np.linspace(0,duration,count)
                if start<lo or x[-1]>hi:
                    continue
                t = (x-lo)/speed
                world = display.copy()
                world[:,0] += x-1000*frame[0,3]
                path.update(time_s=t,origin_x_mm=x,world_mm=world)
                side_motion.conveyor(path,frame,motion)
                xyz = (world/1000-base[:3,3])@base[:3,:3]
                for roll in (0.,np.pi):
                    r = rotation@Rotation.from_rotvec([0.,0.,roll]).as_matrix()
                    rotations = np.broadcast_to(base[:3,:3].T@r,(count,3,3))
                    for q in branches(model,xyz,rotations,stop):
                        curve,report = side_motion.bounds(t,q,model,spec)
                        if not (report["position_ok"] and report["dynamics_ok"]):
                            continue
                        mid = side_motion.midpoints(path,curve,model,base,frame,stop)
                        clearance(mid,frame,surface,stop)
                        if not mid["met"] or gun_test(mid,frame,surface,stop).any():
                            continue
                        if any(wall.conflict(base,row) for row in np.vstack((q,mid["joints_rad"]))):
                            continue
                        return dict(distance=distance,points=local,axes=np.tile(axis,(count,1)),
                            time=t,origin_x_mm=x,joints_rad=q,world_mm=world,
                            world_quat_xyzw=np.tile(Rotation.from_matrix(r).as_quat(),(count,1)),
                            on=np.arange(count)<count-1,depth=np.full(count,depth),
                            cone=station["cone"],segments=[],motion_validated=False)
    return None


def _tools():
    from core.aubo_preview import load_model
    from core.aubo_workplace import WorkplaceGuard
    from Axial_IK import AxialIK
    spec, mesh = load_model(Path(__file__).resolve().parents[2])
    return (AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"]),
            spec,WorkplaceGuard(spec,mesh))


def _stroke(cells, points, normals, area):
    # Start on a real tile even for a concave region or an annulus.
    pts = points[cells]
    mean = np.average(pts,axis=0,weights=area[cells])
    seed = cells[np.argmin(np.linalg.norm(pts-mean,axis=1))]
    center, normal = points[seed], normals[seed]
    delta = pts-center
    plane = delta-np.outer(delta@normal,normal)
    tangent = np.linalg.eigh(plane.T@plane)[1][:,-1]
    tangent -= normal*(normal@tangent)
    if np.linalg.norm(tangent)<1e-8:
        tangent = np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
    tangent /= np.linalg.norm(tangent)
    half = np.clip(np.max(abs(plane@tangent)),1.,35.)
    return center, normal, tangent, half


def preview(vertices, faces, runs, triangles, labels, points, normals, area,
            bits, film, evaluate, stop, progress):
    parts = regions(triangles,labels,bits,area)
    result = dict(before_bits=bits.copy(),before_film=None if film is None else film.copy(),
                  regions=[],passes=[],unavailable={})
    stations = {}
    for i,robot in enumerate(ROBOTS):
        stop()
        try:
            stations[i] = _station(runs[robot][0],runs[robot][-1],vertices,faces)
        except (KeyError,ValueError) as exc:
            result["unavailable"][robot] = str(exc)
    tools = _tools() if stations else None
    if tools:
        from auboi5_painting_moveit.tcp import model_identity
        identity = model_identity(tools[1])
        for i,station in list(stations.items()):
            if station["identity"] and station["identity"]!=identity:
                result["unavailable"][ROBOTS[i]] = "AUBO model differs from archive"
                del stations[i]
    for number,part in enumerate(parts,1):
        stop()
        progress(f"Compensation · region {number} / {len(parts)} · {len(result['passes'])} passes")
        region = dict(cells=part,patch=int(labels[part[0]]),attempts=[])
        result["regions"].append(region)
        remaining = part[bits[part]==0]
        # Re-aim at residual tiles. Bound unsuccessful searches on complex CAD.
        for _ in range(6):
            if not len(remaining) or not stations:
                break
            stroke = _stroke(remaining,points,normals,area)
            options = []
            attempt = dict(accessible=[],selected=None)
            region["attempts"].append(attempt)
            for i,station in stations.items():
                stop()
                track = _solve(station,*stroke,tools,stop)
                if track is not None:
                    options.append((track["distance"],i,track))
                    attempt["accessible"].append(ROBOTS[i])
            for _,i,track in sorted(options):
                dt = np.diff(track["time"])
                mask, extra = evaluate(i,track,(np.r_[dt,0.]+np.r_[0.,dt])/2)
                if not mask[remaining].any():
                    continue
                attempt["selected"] = ROBOTS[i]
                station = stations[i]
                x = track["origin_x_mm"]
                a,b = station["span"]
                station["span"] = [min(x[0],a),max(x[-1],b)]
                bits |= mask
                if film is not None:
                    film += extra
                track.update(robot=ROBOTS[i],region=number)
                result["passes"].append(track)
                break
            else:
                # Avoid repeating the same blocked aim. Keep every missed cell in bits.
                remaining = remaining[np.linalg.norm(points[remaining]-stroke[0],axis=1)>10.]
                continue
            remaining = remaining[bits[remaining]==0]
    for region in result["regions"]:
        cells = region["cells"]
        region["residual_mm2"] = area[cells[bits[cells]==0]].sum()
    return result
