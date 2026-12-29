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


def choose(q,layer,roll,clear,times,stop,penalty=None):
    """Find a low-motion sequence across clear sparse poses; wraps are proposals only."""
    cost = None
    history = []
    for i,t in enumerate(times):
        stop()
        ids = np.flatnonzero((layer==i)&clear)
        if not len(ids):
            return None
        local = .02*roll[ids]**2
        if penalty is not None:
            local += penalty[ids]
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


def families(model,q,stop):
    """Label the shoulder, elbow and wrist choices of the analytic AUBO solver."""
    from Aubo_Full_Pose import solver_frame
    from Aubo_Axial_Analytic import dimensions
    from Compute_Backend import batch_poses_cpu
    wrist,_ = solver_frame(model)
    xyz,rot,*_ = batch_poses_cpu(wrist,q,stop)
    *_,d5,extension = dimensions(wrist)
    p5 = xyz-(d5+extension)*rot[:,:,2]
    radial = p5[:,0]*np.cos(q[:,0])+p5[:,1]*np.sin(q[:,0])
    return (4*(radial<0)+2*(np.sin(q[:,2])<0)+(np.sin(q[:,4])<0))


def corridors(q,layer,roll,clear,times,labels,stop):
    """Keep each IK family separate. Prefer rolls clear on both sides."""
    for label in np.unique(labels):
        stop()
        good = clear & (labels==label)
        if len(np.unique(layer[good]))!=len(times):
            continue
        bins = np.rint(roll*12/np.pi).astype(int)%24
        safe = np.zeros((len(times),24),bool)
        safe[layer[good],bins[good]]=True
        penalty = (~safe[layer,(bins+1)%24]).astype(float)+(~safe[layer,(bins-1)%24]).astype(float)
        seen = set()
        for weight in (.25,0.):
            spin = choose(q,layer,roll,good,times,stop,weight*penalty)
            if spin is None or spin.tobytes() in seen:
                continue
            seen.add(spin.tobytes())
            yield label,spin,safe


def placements(plan,path,speed):
    """Slide a product-locked pass on its permitted clock, preserving spray geometry."""
    yield plan,path
    if plan.get("relative_speed")!=0 or speed<=0:
        return
    t=np.asarray(path["time_s"])
    lo,hi=plan["reference_s"]
    slack=hi-lo-np.ptp(t)
    if slack<=0:
        return
    seen=[t[0]]
    for fraction in (.5,.85,.15):
        start=lo+fraction*slack
        if min(abs(start-x) for x in seen)*speed<1.:
            continue
        seen.append(start)
        dt=start-t[0]
        xyz=np.array(path["world_mm"],dtype=float,copy=True)
        xyz[:,0]+=dt*speed
        schedule=[dict(row,start_s=row["start_s"]+dt,end_s=row["end_s"]+dt)
                  for row in plan["schedule"]]
        yield dict(plan,schedule=schedule),dict(path,time_s=t+dt,world_mm=xyz,
              origin_x_mm=np.asarray(path["origin_x_mm"])+dt*speed)


def screen_curves(curves,t,x,idx,screen):
    """Probe the smoothed splines at anchors and the distributed AT3 first batch."""
    from Aubo_Batch import SIZE
    clock=np.empty(2*len(t)-1)
    clock[::2]=t
    clock[1::2]=t[:-1]+np.diff(t)/2
    sample=np.linspace(0,len(clock)-1,min(SIZE,len(clock)),dtype=int)
    times=clock[np.union1d(sample,2*idx)]
    states=np.stack([curve(times) for curve in curves],axis=1)
    positions=np.repeat(np.interp(times,t,x),len(curves))
    clear=screen(states.reshape(-1,6),positions)
    return clear.reshape(len(times),len(curves)).all(axis=0)


def complete_families(layer,labels,count):
    """Only same-family anchor chains can enter corridors()."""
    keep=np.zeros(len(layer),bool)
    for label in np.unique(labels):
        group=labels==label
        if len(np.unique(layer[group]))==count:
            keep |= group
    return keep


def constant_profiles(path,safe):
    """Try a constant axial offset when smoothing introduced wrist acceleration."""
    common=np.flatnonzero(safe.all(axis=0))
    if not len(common):
        return
    # Prefer clearance on adjacent bins and small deviations from the source.
    angles=(common+12)%24-12
    margin=(safe[:,(common-1)%24].sum(axis=0)+safe[:,(common+1)%24].sum(axis=0))
    original=Rotation.from_quat(path["world_quat_xyzw"])
    for j in np.lexsort((abs(angles),-margin))[:3]:
        spin=Rotation.from_rotvec([0.,0.,angles[j]*np.pi/12])
        yield dict(path,world_quat_xyzw=(original*spin).as_quat(),
                   rescheduled=True,roll_search=True)


def make_screen(spec,report,frame,base,workspace,vertices,faces,name,event,stop,progress):
    from core.aubo_atx import run_scan
    from auboi5_painting_moveit.tcp import model_identity
    def screen(q,x):
        stop()
        req = dict(product=frame.tolist(),robot=base.tolist(),robot_name=name,
                   side_six=dict(roll_probes=q.tolist(),origin_x_mm=x.tolist()))
        def probe_log(line):
            progress(line.replace("[F AT3","[F6 wrist probe"))
        result = run_scan(req,vertices,faces,workspace/"reachability",event,probe_log)
        if (result.get("proposal_only") is not True or result["checked"]!=len(q)
                or result["robot_model_sha256"]!=model_identity(spec)
                or result["workplace_sha256"]!=report["workplace_sha256"]
                or any(type(j)!=int or not 0<=j<len(q) for j in result["blocked"])):
            raise ValueError("Incomplete or stale F6 roll probes")
        clear = np.ones(len(q),bool)
        clear[result["blocked"]] = False
        return clear
    return screen


def recover(path,report,frame,base,workspace,vertices,faces,name,event,stop,progress):
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    from Trajectory_Search import branches,spline_bounds
    from core.side_motion import RESERVE_RAD
    spec,_ = load_model(workspace)
    model = AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    idx = anchors(path,report)
    q,layer,roll = probes(model,path,base,idx,stop)
    if len(np.unique(layer))!=len(idx):
        progress("[F6] No reserved IK at one or more roll anchors")
        return
    labels = families(model,q,stop)
    keep = complete_families(layer,labels,len(idx))
    if not keep.any():
        progress("[F6 wrist] No single IK family reaches every anchor before collision screening")
        return
    progress(f"[F6 wrist] Screening {keep.sum()}/{len(q)} poses at {len(idx)} positions · proposals only")
    q,layer,roll,labels = q[keep],layer[keep],roll[keep],labels[keep]
    x = np.asarray(path["origin_x_mm"])[idx[layer]]
    screen=make_screen(spec,report,frame,base,workspace,vertices,faces,name,event,stop,progress)
    clear=screen(q,x)
    t = np.asarray(path["time_s"])
    missing=np.flatnonzero(np.bincount(layer[clear],minlength=len(idx))==0)
    if len(missing):
        first=idx[missing[0]]
        progress(f"[F6 wrist] All retained poses blocked at {len(missing)} anchors · "
                 f"first knot {first}, X {path['origin_x_mm'][first]:.2f} mm")
        return
    xyz = (path["world_mm"]/1000-base[:3,3]) @ base[:3,:3]
    bounds = limits(spec)
    original = Rotation.from_quat(path["world_quat_xyzw"][idx])
    options=list(corridors(q,layer,roll,clear,t[idx],labels,stop))
    if not options:
        progress("[F6 wrist] Clear poses exist but no single IK family spans every anchor")
        return
    seen=set()
    for mode in ("smoothed","constant"):
        candidates=[]
        tested=continuous=reserved=0
        best=None
        for label,spin,safe in options:
            trials=profiles(path,idx,spin) if mode=="smoothed" else constant_profiles(path,safe)
            for proposal in trials:
                stop()
                token=(int(label),proposal["world_quat_xyzw"].tobytes())
                if token in seen:
                    continue
                seen.add(token)
                tested+=1
                rotation=Rotation.from_quat(proposal["world_quat_xyzw"])
                relative=(original.inv()*rotation[idx]).as_rotvec()[:,2]
                bins=np.rint(relative*12/np.pi).astype(int)%24
                misses=np.count_nonzero(~safe[np.arange(len(idx)),bins])
                frames=base[:3,:3].T @ rotation.as_matrix()
                for joints in branches(model,xyz,frames,stop):
                    if not np.all(families(model,joints,stop)==label):
                        continue
                    continuous+=1
                    curve,check=spline_bounds(t,joints,model,bounds,RESERVE_RAD)
                    if not check["position_ok"]:
                        continue
                    reserved+=1
                    if check["dynamics_ok"]:
                        candidates.append((misses,max(check["acceleration_ratio"]),curve,
                                           dict(proposal,roll_family=int(label))))
                        break
                    ratios=np.stack([check["velocity_ratio"],check["acceleration_ratio"]])
                    kind,joint=np.unravel_index(ratios.argmax(),ratios.shape)
                    peak=(float(ratios.max()),("velocity","acceleration")[kind],joint+1)
                    if best is None or peak<best:
                        best=peak
        if not tested:
            continue
        detail=(f" · best rejected peak J{best[2]} {best[1]} {best[0]:.4f}x" if best else "")
        progress(f"[F6 wrist] {mode} profiles={tested}, continuous branches={continuous}, "
                 f"within joint reserves={reserved}, dynamics passed={len(candidates)}"+detail)
        if not candidates:
            continue
        candidates.sort(key=lambda row:row[:2])
        passed=screen_curves([row[2] for row in candidates],t,path["origin_x_mm"],idx,screen)
        progress(f"[F6 wrist] {passed.sum()}/{len(passed)} {mode} paths available for full validation")
        for ok,(_,_,_,proposal) in zip(passed,candidates):
            if ok:
                yield proposal
