"""F6 proposal search only. Every resulting path needs full independent validation."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d


def probe_scene(scene, robot, frame, request, stop):
    """Independent IK alternatives at repeated product positions, never a track."""
    from Aubo_Batch import check_path
    from core.side_validation import _serial
    q = np.asarray(request["roll_probes"],float)
    x = np.asarray(request["origin_x_mm"],float)
    if (x.ndim!=1 or not 0<len(x)<=30000 or q.shape!=(len(x),6)
            or not np.isfinite(q).all() or not np.isfinite(x).all()
            or np.any(np.diff(x)<0)):
        raise ValueError("Invalid roll probes")
    check = check_path if getattr(scene,"f_batch",None) is not None else _serial
    result = check(scene,robot,frame,q,x,stop,early=False)
    return dict(result,proposal_only=True)


def anchors(path,report):
    n = len(path["time_s"])
    contact = np.r_[np.asarray(report.get("robot_collision",()),int),
                    np.asarray(report.get("robot_intervals",()),int)]
    contact = np.unique(contact)
    if len(contact)>48:
        contact = contact[np.linspace(0,len(contact)-1,48,dtype=int)]
    return np.unique(np.r_[np.linspace(0,n-1,min(n,49),dtype=int),contact])


def probes(model,path,base,idx,stop):
    from Aubo_Full_Pose import solver_frame, _layers
    from Aubo_Axial_Analytic import dimensions
    from core.side_motion import RESERVE_RAD
    from copy import copy
    wrist,tool = solver_frame(model)
    # Avoid enumerating 2**6 equivalent wraps per probe. The dense solver
    # below still sees the original full limits and selects physical wraps.
    wrist = copy(wrist)
    half = np.minimum(np.pi, (model.upper-model.lower)/2-RESERVE_RAD)
    wrist.lower = model.center-half
    wrist.upper = model.center+half
    # Multiple turns of the same joint have identical collision geometry.
    angles = np.deg2rad(np.arange(-180,180,15))
    spins = Rotation.from_euler("z",angles[:,None]).as_matrix()
    xyz = (np.asarray(path["world_mm"])[idx]/1000-base[:3,3]) @ base[:3,:3]
    frames = base[:3,:3].T @ Rotation.from_quat(np.asarray(path["world_quat_xyzw"])[idx]).as_matrix()
    poses = (frames[:,None] @ spins).reshape(-1,3,3)
    q,layer,roll = [],[],[]
    for j,rows in enumerate(_layers(model,wrist,dimensions(wrist),tool,
                                    np.repeat(xyz,len(angles),axis=0),poses,stop)):
        if not len(rows):
            continue
        rows = rows[np.all((rows>=model.lower+RESERVE_RAD)&(rows<=model.upper-RESERVE_RAD),axis=1)]
        if not len(rows):
            continue
        _,unique = np.unique(np.round(np.c_[np.sin(rows),np.cos(rows)],8),axis=0,return_index=True)
        q.extend(rows[unique])
        layer.extend([j//len(angles)]*len(unique))
        roll.extend([angles[j%len(angles)]]*len(unique))
    return np.asarray(q),np.asarray(layer,int),np.asarray(roll)


def choose(q,layer,roll,clear,times,stop):
    """Find a low-motion sequence across clear sparse poses; wraps are proposals only."""
    cost = None
    history = []
    for i,t in enumerate(times):
        stop()
        ids = np.flatnonzero((layer==i)&clear)
        if not len(ids):
            return None
        local = .02*roll[ids]**2
        if cost is None:
            cost = local
            parent = None
        else:
            dt = max(.05,t-times[i-1])
            dq = q[prev,None]-q[ids]
            dq -= 2*np.pi*np.rint(dq/(2*np.pi))
            dr = roll[prev,None]-roll[ids]
            dr -= 2*np.pi*np.rint(dr/(2*np.pi))
            edges = cost[:,None]+(np.einsum("ijk,ijk->ij",dq,dq)+3*dr**2)/dt
            parent = edges.argmin(axis=0)
            cost = edges[parent,np.arange(len(ids))]+local
        history.append((ids,parent))
        prev = ids
    j = cost.argmin()
    selected = []
    for ids,parent in reversed(history):
        selected.append(roll[ids[j]])
        if parent is not None:
            j = parent[j]
    return np.unwrap(selected[::-1])


def profiles(path,idx,spin):
    # Smooth in physical time, even for unevenly spaced conveyor samples.
    t = np.asarray(path["time_s"])
    grid = np.linspace(t[0],t[-1],len(t))
    curve = np.interp(grid,t[idx],spin)
    original = Rotation.from_quat(path["world_quat_xyzw"])
    for width in (.4,.2,.75):
        offset = gaussian_filter1d(curve,width/(grid[1]-grid[0]),mode="nearest")
        quat = (original*Rotation.from_euler("z",np.interp(t,grid,offset)[:,None])).as_quat()
        yield dict(path,world_quat_xyzw=quat,rescheduled=True,roll_search=True)


def recover(path,report,frame,base,workspace,vertices,faces,name,event,stop,progress):
    from core.aubo_atx import run_scan
    from core.aubo_preview import load_model
    from auboi5_painting_moveit.tcp import model_identity
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    from Trajectory_Search import ranked,spline_bounds
    from core.side_motion import RESERVE_RAD
    spec,_ = load_model(workspace)
    model = AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    idx = anchors(path,report)
    q,layer,roll = probes(model,path,base,idx,stop)
    if len(np.unique(layer))!=len(idx):
        progress("[F6] No reserved IK at one or more roll anchors")
        return
    progress(f"[F6] Screening {len(q)} wrist poses at {len(idx)} conveyor positions")
    x = np.asarray(path["origin_x_mm"])[idx[layer]]
    req = dict(product=frame.tolist(),robot=base.tolist(),robot_name=name,
               side_six=dict(roll_probes=q.tolist(),origin_x_mm=x.tolist()))
    result = run_scan(req,vertices,faces,workspace/"reachability",event,progress)
    if (result.get("proposal_only") is not True or result["checked"]!=len(q)
            or result["robot_model_sha256"]!=model_identity(spec)
            or result["workplace_sha256"]!=report["workplace_sha256"]
            or any(type(j)!=int or not 0<=j<len(q) for j in result["blocked"])):
        raise ValueError("Incomplete or stale F6 roll probes")
    clear = np.ones(len(q),bool)
    clear[result["blocked"]] = False
    t = np.asarray(path["time_s"])
    spin = choose(q,layer,roll,clear,t[idx],stop)
    if spin is None:
        progress("[F6] No clear wrist pose at every sampled position on this clock")
        return
    xyz = (path["world_mm"]/1000-base[:3,3]) @ base[:3,:3]
    bounds = limits(spec)
    for proposal in profiles(path,idx,spin):
        stop()
        frames = base[:3,:3].T @ Rotation.from_quat(proposal["world_quat_xyzw"]).as_matrix()
        for joints,_ in ranked(model,xyz,frames,t,bounds,stop):
            _,check = spline_bounds(t,joints,model,bounds,RESERVE_RAD)
            if check["position_ok"] and check["dynamics_ok"]:
                yield proposal
                break
