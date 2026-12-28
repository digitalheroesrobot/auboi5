"""C: adaptive conveyor-synchronised, fixed-X, single-passage preview.

All geometric acceptance uses the existing full-gun and visibility checks.
No trajectory execution, periodic return, or film thickness is certified.
"""
import math
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from core.side_regional_sweep import check, _coverage, unit
from core.side_adaptive_nozzle import periodic_quaternions

MAX_SAMPLES=30000


def robot_clock(xmin,xmax,zmin,zmax,speed,pitch,margin,step,upper,phase,cfg):
    """D1. Exact reversal knots, fixed world X/Y, moving product X."""
    width=xmax-xmin
    if width<=0 or zmax<=zmin:return None
    duration=width/speed
    amplitude=(zmax-zmin)/2-min(margin,.2*(zmax-zmin))
    strokes=max(1,math.ceil(width/pitch))
    peak=math.pi*strokes*amplitude/duration
    relative=math.hypot(peak,speed)
    if relative>upper:return None
    per=max(32,math.ceil(relative*duration/(strokes*step)))
    if strokes*per+1>2048:return None
    t=np.linspace(0.,duration,strokes*per+1)
    z=(zmin+zmax)/2+(-1.)**phase*amplitude*np.cos(np.pi*np.arange(len(t))/per)
    return t,xmax-speed*t,z,strokes,width/strokes


def robot_probe(cfg, *, auto=False):
    """Geometry-only previews lack a base. ATX requires a complete branch."""
    if "robot_base" not in cfg:return None
    from core import compute_backend
    from core.aubo_atx import active
    if not active():raise ValueError("D1 requires the AUBO simulation model")
    from core.aubo_preview import load_model
    from pathlib import Path
    from Axial_IK import AxialIK
    from D1_Vertical import paths,limits
    from ATX_Pose_Feasibility import x_grid
    from scipy.spatial.transform import Rotation
    spec,_=load_model(Path(__file__).resolve().parents[2])
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    from Vertical_Workspace import identity,read,priority
    bounds=limits(spec)
    robot=np.asarray(cfg["robot_base"])
    workspace=read(identity(spec,robot))
    inv=np.linalg.inv(robot)
    product=np.asarray(cfg["product_frame"])
    grid=x_grid(*cfg["workspace"],cfg["grid_step_m"])
    from World_X_Search import hand_reach_bound
    shoulder,radius,tool=hand_reach_bound(model)
    radius+=1e-5+abs(tool)*1e-4
    def search(local,aim,vertical,t,cancel,*,report=None,diagnostics=None):
        offset=cfg["conveyor_mm_s"]*t/1000
        xyz=local@product[:3,:3].T/1000+product[:3,3]
        xyz[:,0]+=offset-product[0,3]
        if np.ptp(xyz[:,0])>(.0080001 if auto else 1e-7):return None
        if np.ptp(xyz[:,1])>(.0500001 if report is not None else 1e-7):return None
        r=inv[:3,:3]@product[:3,:3]@Rotation.from_quat(periodic_quaternions(aim,vertical)).as_matrix()
        valid=grid[grid+offset[-1]<=grid[-1]+1e-9]
        if not len(valid):
            if diagnostics is not None:
                diagnostics["reason"]=f"X travel {offset[-1]*1000:.1f} mm exceeds {(grid[-1]-grid[0])*1000:.1f} mm"
            return None
        center=robot[0,3]-xyz[0,0]
        # Spread the first attempts across the grid, then exhaust remaining X.
        sample=np.unique(np.linspace(0,len(valid)-1,min(13,len(valid)),dtype=int))
        order=sorted(sample,key=lambda i:abs(valid[i]-center))
        # Cached 5-DOF estimates are hints only. A full fixed tool pose and
        # moving-scene verification are still required at every selected knot.
        hints=priority(workspace,xyz,product[:3,:3]@aim[0],valid)
        # Keep the same first tier and deterministic winner when reloading
        # an ATX catalogue after a new workspace study.
        tried=set(order)
        order.sort(key=lambda i:hints.index(i) if i in hints else len(hints))
        remaining=[i for i in range(len(valid)) if i not in tried]
        remaining.sort(key=lambda i:hints.index(i) if i in hints else len(hints))
        best=None
        if report is not None:
            # Intersect the necessary wrist reach intervals for every knot.
            offset0=xyz@inv[:3,:3].T+inv[:3,3]-shoulder-tool*r[:,:,2]
            along=offset0@inv[:3,0]
            lateral=offset0-along[:,None]*inv[:3,0]
            room=radius**2-np.einsum("ij,ij->i",lateral,lateral)
            cap=np.sqrt(np.maximum(room,0.))
            reachable=(room.min()>=0)&(valid>=np.max(-along-cap)-1e-9)&(valid<=np.min(-along+cap)+1e-9)
            if not reachable.any() and diagnostics is not None:
                diagnostics["reason"]="outside wrist reach at every X"
        if auto:
            # Rank within a deterministic coarse grid, then refine both
            # neighbours. The workspace cache cannot change replay results.
            order=[i for i in order if reachable[i]]
            remaining=[i for i in remaining if reachable[i]]
        coarse=None
        for j,i in enumerate(order+remaining):
            cancel()
            if best is not None and j>=len(order):
                if not auto:break
                if j==len(order):
                    coarse=int(np.argmin(abs(valid-best[2])))
                if coarse is not None and abs(i-coarse)>max(1,int(np.ceil(len(valid)/12))):continue
            start=valid[i]
            if report is not None and not reachable[i]:
                report.append((float(start),float(np.ptp(xyz[:,2])*1000),None))
                continue
            points=(xyz+[start,0,0])@inv[:3,:3].T+inv[:3,3]
            if auto:
                from core.auto_side import vertical_choices
                choices=vertical_choices(model,points,r,t,bounds,cancel,diagnostics)
            else:
                choices=paths(model,points,r,t,bounds,cancel,diagnostics=diagnostics)
            if report is not None:
                report.append((float(start),float(np.ptp(xyz[:,2])*1000),
                               float(choices[0][0]) if choices else None))
            if choices:
                ratio,margin=choices[0][:2]
                key=(ratio,-margin,float(start))
                if auto:key+=(choices[0][3],)
                if best is None or key<best:best=key
        return best
    return search


def sweep_clock(xmin,xmax,zmin,zmax,speed,pitch,margin,step,upper,phase=0,*,longitudinal_margin=None):
    longitudinal_margin=margin if longitudinal_margin is None else longitudinal_margin
    left,right=xmin-longitudinal_margin,xmax+longitudinal_margin
    duration=(right-left)/speed
    strokes=max(1,math.ceil((right-left)/pitch))
    amplitude=(zmax-zmin)/2+margin
    if math.pi*amplitude*strokes/duration>upper+1e-9:return None
    n=max(2,math.ceil(duration*(upper+speed)/step)+1)
    if n>MAX_SAMPLES:return None
    t=np.linspace(0.,duration,n)
    x=right-speed*t
    z=(zmin+zmax)/2+(-1 if phase else 1)*amplitude*np.cos(math.pi*strokes*t/duration)
    return t,x,z,strokes,(right-left)/strokes


def adaptive_clock(xmin,xmax,zmin,zmax,speed,pitch,margin,step,upper,phase,
                   projected_x,projected_z,*,longitudinal_margin,tracking_mm=0.):
    """Smooth near-constant-speed strokes with local turn heights.

    Product X is monotone. The station can track the conveyor by at most
    tracking_mm over this one passage. No periodic return is implied.
    """
    if tracking_mm<0 or speed<=0 or pitch<=0 or step<=0 or upper<=0:
        return None
    left,right=xmin-longitudinal_margin,xmax+longitudinal_margin
    width=right-left
    if width<=0:return None
    duration=(width+tracking_mm)/speed
    strokes=max(1,math.ceil(width/pitch))
    ramp=.12
    turns_x=np.linspace(right,left,strokes+1)
    order=np.argsort(projected_x)
    px=np.asarray(projected_x)[order];pz=np.asarray(projected_z)[order]
    # Include the full adjacent stroke footprint at each reversal. Where
    # no selected witness is present, retain the nearest occupied section.
    radius=width/strokes+margin
    turns=[]
    for j,x in enumerate(turns_x):
        lo=np.searchsorted(px,x-radius);hi=np.searchsorted(px,x+radius,side="right")
        if lo==hi:
            k=int(np.clip(np.searchsorted(px,x),0,len(px)-1))
            lo=np.searchsorted(px,px[k]-radius);hi=np.searchsorted(px,px[k]+radius,side="right")
        top=(j+phase)%2==0
        turns.append(float(np.max(pz[lo:hi])+margin if top else np.min(pz[lo:hi])-margin))
    turns=np.asarray(turns)
    # Integrated raised-cosine velocity ramps: zero velocity/acceleration
    # at each reversal; constant velocity through most of each stroke.
    peak_z=np.max(np.abs(np.diff(turns)))*strokes/(duration*(1-ramp))
    if np.hypot(peak_z,tracking_mm/duration)>upper+1e-9:return None
    n=max(2,math.ceil(duration*(upper+speed)/step)+1)
    if n>MAX_SAMPLES:return None
    t=np.linspace(0.,duration,n)
    x=right-width*t/duration
    u=t*strokes/duration
    i=np.minimum(u.astype(int),strokes-1)
    f=np.clip(u-i,0.,1.)
    a=np.minimum(f,1-f)
    edge=.5*(a-ramp/np.pi*np.sin(np.pi*a/ramp))
    blend=np.where(a<ramp,edge,a-ramp/2)/(1-ramp)
    blend=np.where(f>.5,1-blend,blend)
    z=turns[i]+(turns[i+1]-turns[i])*blend
    return t,x,z,strokes,width/strokes


def repair_depth(local,aim,mechanical,outward,mesh_max,d,clearance,dt,surface):
    """Locally retract failed rows; never alter or waive CAD acceptance."""
    depth=local@outward
    # For a tilted cylinder account for the outward projection of its
    # circumscribed radius. A positive correction is spread smoothly.
    axial=aim@outward
    radial=np.sqrt(np.maximum(0.,1-axial*axial))
    front=np.zeros(len(local))
    for height,radius,center in getattr(surface,"gun_sections",()):
        front=np.maximum(front,(-center)*axial+
                         height/2*np.abs(axial)+radius*radial)
    safe=mesh_max+np.maximum(d,front+2*clearance)+clearance
    correction=np.where(mechanical,0.,np.maximum(safe-depth,10.))
    window=max(1,2*int(.06/dt)+1)
    spread=maximum_filter1d(correction,size=window,mode="nearest")
    smooth=gaussian_filter1d(spread,max(1.,.06/dt),mode="nearest")
    return local+np.maximum(correction,smooth)[:,None]*outward


def depth_field(x,z,p,axis,vertical,outward,standoff,dt,*,tree=None,depths=None):
    if tree is None:tree=cKDTree(np.c_[p@axis,p@vertical])
    k=min(8,len(p))
    dist,ids=tree.query(np.c_[x,z],k=k)
    dist,ids=dist.reshape(len(x),k),ids.reshape(len(x),k)
    w=1/np.maximum(dist,5.)**2
    if depths is None:depths=p@outward
    y=np.sum(w*depths[ids],axis=1)/w.sum(axis=1)
    return .75*gaussian_filter1d(y,max(1.,.20/dt),mode="nearest")+.25*np.quantile(depths,.85)+standoff


def guided_pose_field(x,z,p,normals,axis,vertical,outward,depth,dt,tree):
    """Smooth bounded aim toward nearby selected witnesses, not a CAD certificate."""
    k=min(8,len(p))
    dist,ids=tree.query(np.c_[x,z],k=k)
    dist,ids=dist.reshape(len(x),k),ids.reshape(len(x),k)
    w=1/np.maximum(dist,5.)**2
    w/=w.sum(axis=1,keepdims=True)
    targets=np.einsum("ij,ijk->ik",w,p[ids])
    mean_normal=unit(np.einsum("ij,ijk->ik",w,normals[ids]))
    origin=x[:,None]*axis+z[:,None]*vertical+depth[:,None]*outward
    to_target=unit(targets-origin)
    desired=unit(.8*to_target-.2*mean_normal)
    denom=np.maximum(.25,-desired@outward)
    lateral=np.c_[desired@axis,desired@vertical]/denom[:,None]
    bound=math.tan(math.radians(35.))
    lateral*=np.minimum(1.,bound/np.maximum(np.linalg.norm(lateral,axis=1),1e-12))[:,None]
    lateral=gaussian_filter1d(lateral,max(1.,.15/dt),axis=0,mode="nearest")
    return unit(-outward+lateral[:,0,None]*axis+lateral[:,1,None]*vertical)


def ray_depth_field(x,z,axis,vertical,outward,mesh_max,d,clearance,dt,surface,cancel):
    """Sample the full CAD front envelope locally, then smoothly retract.
    This is only a proposal: every returned pose still receives CAD checks.
    """
    n=len(x)
    stride=max(1,int(.04/dt))
    ids=np.unique(np.r_[np.arange(0,n,stride),n-1])
    heights=np.full(len(ids),np.nan)
    front=mesh_max+d+clearance
    # Bound the search by the actual CAD bounding box, not an arbitrary depth.
    bounds=surface.mesh.GetBounds()
    corners=np.array([[a,b,c] for a in bounds[:2] for b in bounds[2:4] for c in bounds[4:6]])
    back=float(np.min(corners@outward))-max(1.,4*surface.tol)
    for j,i in enumerate(ids):
        if j%32==0:cancel()
        q=x[i]*axis+z[i]*vertical
        hit=surface.first_hit(q+front*outward,q+back*outward)
        if hit is not None:heights[j]=hit[0]@outward+d+15.+clearance
    good=np.isfinite(heights)
    if not good.any():return np.full(n,front)
    # Interpolate empty sections; at most the full-CAD retraction.
    depth=np.interp(np.arange(n),ids[good],heights[good])
    depth=gaussian_filter1d(depth,max(1.,.12/dt),mode="nearest")
    # Correct local clearance using exact closest-point queries at sparse
    # anchors, with a smooth nonnegative correction. Final checks remain exact.
    for _ in range(2):
        extra=np.zeros(len(ids))
        for j,i in enumerate(ids):
            if j%32==0:cancel()
            q=x[i]*axis+z[i]*vertical+depth[i]*outward
            gap=surface.closest_point(q)[2]
            extra[j]=max(0.,d+clearance-gap)
        if not np.any(extra>0):break
        correction=np.interp(np.arange(n),ids,extra)
        smooth=gaussian_filter1d(correction,max(1.,.08/dt),mode="nearest")
        depth+=np.maximum(correction,smooth)*1.5
    return depth


def dose_proxy(p,normals,weights,local,aim,t,active,profile,cancel):
    """Bounded area-stratified proxy, with no electrostatics or ray occlusion.
    Full selected-witness coverage is always evaluated separately.
    """
    cumulative=np.cumsum(weights)
    if cumulative[-1]<=0:return float("inf"),0.
    count=min(len(p),512)
    ids=np.clip(np.searchsorted(cumulative,(np.arange(count)+.5)*cumulative[-1]/count),0,len(p)-1)
    targets,n=p[ids],normals[ids]
    dose=np.zeros(count)
    dt=np.diff(t)
    tangent=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    d=float(profile["standoff_mm"])
    beta=max(.1,float(profile.get("deposition_beta",2.)))
    for start in range(0,len(dt),128):
        cancel()
        rows=np.arange(start,min(start+128,len(dt)))
        rows=rows[active[rows]&active[rows+1]]
        if not len(rows):continue
        delta=targets[None,:,:]-(local[rows]+local[rows+1])[:,None,:]/2
        axial=np.einsum("ijk,ik->ij",delta,aim[rows])
        distance=np.linalg.norm(delta,axis=2)
        rho2=np.maximum(0.,distance**2-axial**2)/np.maximum((axial*tangent)**2,1e-12)
        incidence=np.maximum(0.,np.einsum("ijk,jk->ij",-delta,n)/np.maximum(distance,1e-12))
        good=(axial>=d)&(axial<=d+100.)&(rho2<=1.)
        rate=np.where(good,np.maximum(0.,1-rho2)**beta*(d/np.maximum(axial,1.))**2*incidence,0.)
        dose+=np.sum(rate*dt[rows,None],axis=0)
    mean=float(dose.mean())
    return (100.*float(dose.std())/mean if mean>0 else float("inf")),mean


def separated_rows(local,aim,outward,mesh_max,d,surface,profile):
    """Conservative separating plane for the actual fixed-axis gun envelope.
    Only the exact VTKSurface implementation with its known cylinder geometry
    is eligible. All other rows use the full original checks. The final
    winning candidate is rechecked without this shortcut.
    """
    from core.fast_paint_coverage import VTKSurface
    if type(surface) is not VTKSurface or not surface.gun_sections:
        return np.zeros(len(local),dtype=bool)
    # All cylinders point away from CAD. Account for their forwardmost end,
    # including any padding; the full CAD vertex projection bounds triangles.
    front=max(0.,max(float(center+height/2) for height,radius,center in surface.gun_sections))
    tolerance=max(float(profile.get("gun_collision_clearance_mm",2.)),
                  4*surface.tol,1e-4)
    depth=local@outward-mesh_max
    # Strictly parallel, so the cylinder radius contributes no projection.
    parallel=np.all(np.abs(aim+outward)<=1e-14,axis=1)
    return parallel & (depth>=d+max(4*surface.tol,1e-5)) & (depth-front>2*tolerance)


def spray_clock(t,xyz,aim,active,axis,cfg):
    """Propose a smoother clock BEFORE ATX checks, never edit saved arrivals.

    Curvature includes the displacement of a virtual point 320 mm up the
    spray axis. The 150 mm/s² planning allowance is a heuristic, not a
    replacement for joint bounds, AT2 or AT4.
    """
    dt=np.diff(t).copy()
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    on=active[:-1]&active[1:]&(ds>1e-5)
    starts,ends=np.flatnonzero(np.diff(np.r_[False,on,False])).reshape(-1,2).T
    v=float(cfg["conveyor_mm_s"])
    cap=min(float(cfg["preferred"]),float(cfg["maximum"])-v)
    if cap<=cfg["minimum"]:return t
    for i,j in zip(starts,ends):
        if j-i<3:continue
        length=ds[i:j]
        path=np.c_[xyz[i:j+1],320.*aim[i:j+1]]
        tangent=np.diff(path,axis=0)/length[:,None]
        curvature=2*np.linalg.norm(np.diff(tangent,axis=0),axis=1)/(length[1:]+length[:-1])
        # Bound both tangential acceleration and normal acceleration.
        accel=150.
        rate=np.clip(np.sqrt(accel/np.maximum(curvature,1e-10)),cfg["minimum"],cap)
        rate=np.r_[rate[0],rate,rate[-1]]
        s=np.r_[0.,length.cumsum()]
        for _ in range(2):
            rate=np.sqrt(np.minimum.accumulate(rate**2-2*accel*s)+2*accel*s)[::-1]
            s=s[-1]-s[::-1]
        proposed=2*length/(rate[1:]+rate[:-1])
        # Never accelerate past the original proposal or its angular cap.
        dt[i:j]=np.maximum(dt[i:j],proposed)
    return np.r_[0.,dt.cumsum()]


def retime_regional(route,axis,config,step):
    """Retain regional CAD geometry and time it in the moving world frame.

    Only continuous, sampled CAD-valid proposals are eligible. This is
    sampled TCP timing, not a joint-speed/acceleration certificate.
    """
    if not route.get("sampled_cad_valid",False) or len(route.get("break_before",())):
        return None
    p=np.asarray(route["nozzle_mm"],float)
    aim=np.asarray(route["direction"],float)
    active=np.asarray(route["spray_on"],bool)
    starts=np.asarray(route["stroke_starts"],int)
    if (len(p)<2 or len(p)!=len(aim) or len(p)!=len(active) or not len(starts)
            or not np.isfinite(p).all() or not np.isfinite(aim).all()
            or np.any(starts<0) or np.any(starts>=len(p))
            or np.any(abs(np.linalg.norm(aim,axis=1)-1)>1e-6)):
        return None
    v=float(config["conveyor_mm_s"]);upper=float(config["maximum"])
    preferred=float(config["preferred"])
    if not 0<v<upper or not 0<step:return None
    dp=np.diff(p,axis=0);dx=dp@axis
    lengths=np.linalg.norm(dp,axis=1)
    angles=np.arccos(np.clip(np.sum(aim[:-1]*aim[1:],axis=1),-1.,1.))
    # Degenerate opposite-axis interpolation cannot certify a sampled path.
    if np.any(angles>=np.pi-1e-6):return None
    best=None
    for pace in sorted({preferred,(preferred+upper)/2,.95*upper,upper}):
        if not v<pace<=upper:continue
        k=pace*pace-v*v
        root=np.sqrt((v*dx)**2+k*lengths**2)
        # Rationalized form avoids cancellation for conveyor-opposed edges.
        dt=np.divide(lengths**2,root-v*dx,out=np.zeros_like(lengths),
                     where=root-v*dx>1e-15)
        forward=dx>=0
        dt[forward]=(root[forward]+v*dx[forward])/k
        # Conservative proposal sampling for orientation changes. This is
        # not the robot's configured joint or tool angular-speed limit.
        dt=np.maximum.reduce([dt,angles/np.deg2rad(60.),np.full(len(dt),1e-4)])
        t=np.r_[0.,np.cumsum(dt)]
        station=p+(v*t)[:,None]*axis
        ds=np.linalg.norm(np.diff(station,axis=0),axis=1)
        if np.max(ds/dt)>upper+1e-6:continue
        rank=(float(np.ptp(station@axis)),float(t[-1]))
        if best is None or rank<best[0]:best=(rank,t,ds)
    if best is None:return None
    _,t,ds=best
    # Preserve every original vertex and sample interpolated edges at the
    # original resolution in BOTH frames. Recheck all new CAD poses below.
    n=np.maximum(1,np.ceil(np.maximum.reduce([lengths/step,ds/step,
                 angles/np.deg2rad(2.)])).astype(int))
    if int(n.sum())+1>MAX_SAMPLES:return None
    source=np.r_[0,np.cumsum(n)]
    i=np.repeat(np.arange(len(n)),n)
    f=(np.arange(len(i))-source[i])/n[i]
    q=np.vstack((p[i]+f[:,None]*dp[i],p[-1]))
    a=unit(np.vstack(((1-f[:,None])*aim[i]+f[:,None]*aim[i+1],aim[-1])))
    clock=np.r_[t[i]+f*(t[i+1]-t[i]),t[-1]]
    on=np.r_[active[i]&active[i+1],active[-1]]
    on[source]=active
    on[0]=False;on[-1]=False
    return clock,q,a,on,source[starts]


def generate(result,regional,v,f,p,fi,weights,mask,axis,vertical,outward,
             camera,surface,profile,config,center,step,cancel,progress,*,regional_factory=None,mode="conveyor_sync"):
    from core.standard_waypoints import progress_event
    powder=mode in ("powder_sync","auto_side")
    robot_mode=mode=="robot_sync" or powder
    auto=mode=="auto_side"
    if auto:
        from core.side_scope import require_planning
        require_planning()
    study=[]
    deposits={}
    branches={}
    probe=robot_probe(config,auto=auto) if robot_mode else None
    def unavailable(message):
        return dict(status="STANDARD_PATTERN_UNAVAILABLE",executable=False,mode=mode,message=message)
    if auto and probe is None:return unavailable("F requires an AUBO robot base and conveyor workspace.")
    if robot_mode and "product_frame" in config:
        vertical=np.asarray(config["product_frame"])[:3,:3].T[:,2]
        normal=np.cross(axis,vertical)
        outward=normal if normal@outward>=0 else -normal
        if abs(outward@camera.direction)<.1:return unavailable("D1 requires a vertical side view.")
    speed=float(config["conveyor_mm_s"]);upper=float(config["maximum"])
    lower=float(config["minimum"]);pitch=float(result["pitch_mm"])
    d=float(profile["standoff_mm"])
    xmin,xmax=float((p@axis).min()),float((p@axis).max())
    zmin,zmax=float((p@vertical).min()),float((p@vertical).max())
    margin=min(25.,max(10.,d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))))
    clearance=max(.05,4*surface.tol)
    tri=v[f];normals=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    allowed=np.zeros(len(f),bool);allowed[np.unique(fi)]=True
    started=time.perf_counter()
    coverage_tree=cKDTree(p)
    depth_tree=cKDTree(np.c_[p@axis,p@vertical])
    depths=p@outward
    mesh_max=float(np.max(v@outward))
    candidates=[];best=None;tried=0;seen=set();plane_count=0
    checked_count=0;spray_count=0
    stage_seconds=dict(mechanical=0.,spray=0.,coverage=0.,dose=0.,final=0.)
    # Preserve the original search. If coverage is partial, test a bounded
    # recovery bank with enough longitudinal margin for the widest spray cone.
    extended=max(margin,(d+100.)*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2)))
    bank=[(factor,phase,margin,False,"cosine",0.) for factor in (1.,1.5,2.,3.) for phase in (0,1)]
    # Bounded new recovery search. Use the configured corridor as a scale;
    # even the tracking candidate stays within a 60 mm longitudinal span.
    tracking=min(60.,max(0.,3*float(config.get("corridor_mm",20.))))
    bank += [(factor,phase,extended,True,"local",span)
             for factor,span in ((1.,0.),(1.,tracking),(1.5,tracking)) for phase in (0,1)]
    bank += [(factor,phase,extended,True,"cosine",0.) for factor in (1.,1.5,2.) for phase in (0,1)]
    if robot_mode:
        bank=[(factor,phase,0.,False,"robot",0.) for factor in (1.,1.5,2.,3.) for phase in (0,1)]
    if powder:
        from core.side_powder import search_passes,deposition,failure_summary
        bank=[]
        cache=None
        if auto:
            from core.auto_side import auto_passes as search_passes,scan_cache
            cache=scan_cache.get()
            upper=min(350.,upper)
        label="F AUTO" if auto else "E"
        keep=5 if auto else 1+int(config.get("d1_skip",0))
        leading=[]
        face_normals=normals[fi]
        angle=float(profile["spray_cone_angle_deg"])
        progress_event(progress,"geometry",f"{label}: screening circular powder sweeps and overlap.")
        if cache:
            candidates,branches,deposits,study=cache["bank"]
            tried=len(study)
            progress("[F AUTO] Reusing the ranked sweeps from this scan; repeating CAD and scene validation.")
        for t,local,aim,strokes,phase,field in (() if cache else search_passes(
                p,normals[fi],weights,axis,vertical,outward,mesh_max,profile,speed,upper,step,cancel,candidates)):
            cancel()
            tried+=1
            entry=center-float(local[0]@axis)
            station=local+(entry+speed*t)[:,None]*axis
            distances=np.linalg.norm(np.diff(station,axis=0),axis=1)
            rates=distances/np.diff(t)
            extent=float(np.ptp(station@vertical))
            row=dict(field=field,stroke_mm=extent,stations=[],reason="speed",phase=phase,
                     peak=float(rates.max()),strokes=strokes)
            study.append(row)
            progress_event(progress,"geometry",f"{label} {tried}: {field}, {extent:.1f} mm, {strokes} strokes")
            relative=np.linalg.norm(np.diff(local,axis=0),axis=1)
            if relative.sum()/t[-1]<lower:
                row["reason"]="below minimum mean speed"
                continue
            if max(rates.max(),np.max(relative/np.diff(t)))>upper+1e-8:
                row["reason"]="above maximum speed"
                continue
            if auto:
                # Occlusion can only remove contributions. Reject incomplete
                # geometric coverage before doing thousands of VTK queries.
                estimate=deposition(p,face_normals,weights,local,aim,t,angle,cancel,tree=coverage_tree)
                if np.any(estimate["relative"]<=0):
                    row["reason"]="uncoated samples before occlusion"
                    continue
            mechanical,_,_,why=check(local,aim,False,d,surface,camera,allowed,normals,cancel)
            checked_count+=len(t)
            if not mechanical.all():
                row["reason"]=str(why[~mechanical][0])
                continue
            active,hits,_,why=check(local,aim,True,d,surface,camera,allowed,normals,cancel,mechanical_checked=True)
            spray_count+=len(t)
            hit_distance=np.linalg.norm(hits-local,axis=1)
            active &= (hit_distance>=100-1e-5)&(hit_distance<=150+1e-5)
            row["hits"]=int(active.sum())
            row["total"]=len(t)
            if auto and not active.all():
                row["reason"]="incomplete spray hits or outside 100–150 mm"
                continue
            if not active.any():
                why[why=="valid"]="outside 100–150 mm"
                codes,counts=np.unique(why,return_counts=True)
                row["reason"]=str(codes[counts.argmax()])
                continue
            # Visibility can only remove covered witnesses. Retain ties
            # for dose uniformity and the requested number of ATX retries.
            if not auto and len(leading)>=keep:
                cutoff=leading[-1]
                if bool(active.all())<cutoff[0]:
                    row["reason"]="partial hits below cutoff"
                    continue
                if bool(active.all())==cutoff[0]:
                    estimate=deposition(p,face_normals,weights,local,aim,t,angle,cancel,tree=coverage_tree)
                    upper_coverage=100.-float(estimate["areas"][0])
                    if round(upper_coverage,6)<cutoff[1]:
                        row["reason"]=f"coverage at most {upper_coverage:.2f}%"
                        continue
            if probe is not None:
                diagnostics={}
                branch=probe(local,aim,vertical,t,cancel,report=row["stations"],diagnostics=diagnostics)
                if branch is None:
                    row["reason"]=diagnostics.get("reason","station drift")
                    continue
                branches[id(local)]=branch
            stats=deposition(p,face_normals,weights,local,aim,t,angle,cancel,surface,tree=coverage_tree)
            if not stats["mean"]:
                row["reason"]="no visible deposition"
                continue
            deposits[id(local)]=stats
            covered=stats["relative"]>0
            coverage=100.-float(stats["areas"][0])
            row.update(reason="full hits" if active.all() else "preview: missing hits",coverage=coverage,cv=stats["cv"])
            leading=sorted(leading+[(bool(active.all()),round(coverage,6))],reverse=True)[:keep]
            rank0=(bool(active.all()),round(coverage,6),-stats["cv"],float(stats["areas"][2]))
            if auto:
                ratio,neg_margin,_,roll=branch
                row.update(demand=ratio,joint_margin_rad=-neg_margin,roll_rad=roll)
                if not covered.all():
                    deposits.pop(id(local))
                    row["reason"]=f"uncoated witnesses: {int((~covered).sum())}"
                    continue
                # Penalize high dynamics demand above the preferred 80%.
                rank0=(True,round(coverage,6),-stats["cv"]-50*max(0.,ratio-.8),
                       float(stats["areas"][2]),-ratio,-neg_margin)
            candidates.append((rank0,t,local,station,aim,active,covered,coverage,hit_distance,
                               distances,rates,entry,strokes,(xmax-xmin)/strokes,field,phase,mechanical))
            if auto and len(candidates)>keep:
                # Retain exact ranking ties for the final travel tie-breaker.
                candidates.sort(key=lambda option:option[0],reverse=True)
                while candidates[-1][0]<candidates[keep-1][0]:
                    dropped=candidates.pop()
                    deposits.pop(id(dropped[2]))
                    branches.pop(id(dropped[2]))
        if cache is not None and not cache:
            cache["bank"]=candidates,branches,deposits,study
    projected_x,projected_z=p@axis,p@vertical
    for factor,phase,xmargin,recovery,motion,span in bank:
        if recovery and best is not None and best[0]:break
        cancel()
        if motion=="robot":
            proposal=robot_clock(xmin,xmax,zmin,zmax,speed,pitch*factor,margin,step,upper,phase,config)
        elif motion=="local":
            proposal=adaptive_clock(xmin,xmax,zmin,zmax,speed,pitch*factor,margin,step,upper,phase,
                projected_x,projected_z,longitudinal_margin=xmargin,tracking_mm=span)
        else:
            proposal=sweep_clock(xmin,xmax,zmin,zmax,speed,pitch*factor,margin,step,upper,phase,
                                 longitudinal_margin=xmargin)
        if proposal is None:continue
        t,x,z,strokes,actual_pitch=proposal
        key=(strokes,phase,xmargin,recovery,motion,span)
        if key in seen:continue
        seen.add(key)
        entry=center-x[0]-span/2
        fields=("ray-depth guided",) if motion=="local" else (("ray-depth guided","envelope guided") if recovery else ("adaptive","full-CAD envelope"))
        if robot_mode:fields=("fixed 0","fixed 25","fixed 50")
        for field in fields:
            cancel()
            aim=np.broadcast_to(-outward,(len(t),3)).copy()
            if field=="ray-depth guided":
                depth=ray_depth_field(x,z,axis,vertical,outward,mesh_max,d,clearance,float(t[1]-t[0]),surface,cancel)
            elif field=="adaptive":
                depth=depth_field(x,z,p,axis,vertical,outward,d+50.+clearance,float(t[1]-t[0]),
                                  tree=depth_tree,depths=depths)
            else:
                depth=np.full(len(t),mesh_max+d+clearance+(float(field.split()[-1]) if robot_mode else 0.))
            if recovery:
                aim=guided_pose_field(x,z,p,normals[fi],axis,vertical,outward,depth,float(t[1]-t[0]),depth_tree)
            local=x[:,None]*axis+z[:,None]*vertical+depth[:,None]*outward
            station=local+(entry+speed*t)[:,None]*axis
            distances=np.linalg.norm(np.diff(station,axis=0),axis=1)
            rates=distances/np.diff(t)
            if np.max(rates)>upper+1e-8:continue
            tried+=1
            progress_event(progress,"geometry",f"{mode} candidate {tried}: {strokes} strokes, {field}; {len(t):,} samples.")
            begin=time.perf_counter()
            mechanical=separated_rows(local,aim,outward,mesh_max,d,surface,profile)
            plane_count+=int(mechanical.sum())
            rows=np.flatnonzero(~mechanical)
            checked_count+=len(rows)
            if len(rows):
                ok,_,_,_=check(local[rows],aim[rows],False,d,surface,camera,allowed,normals,cancel)
                mechanical[rows]=ok
            if motion=="local" and not mechanical.all():
                for _ in range(2):
                    cancel()
                    local=repair_depth(local,aim,mechanical,outward,mesh_max,d,clearance,float(t[1]-t[0]),surface)
                    station=local+(entry+speed*t)[:,None]*axis
                    distances=np.linalg.norm(np.diff(station,axis=0),axis=1)
                    rates=distances/np.diff(t)
                    if np.max(rates)>upper+1e-8:break
                    # Recheck ALL rows: smoothing can also move prior passes.
                    checked_count+=len(local)
                    mechanical,_,_,_=check(local,aim,False,d,surface,camera,allowed,normals,cancel)
                    if mechanical.all():break
            stage_seconds["mechanical"]+=time.perf_counter()-begin
            if not mechanical.all() or np.max(rates)>upper+1e-8:continue
            fast=np.r_[rates[0],np.minimum(rates[:-1],rates[1:]),rates[-1]]>=lower-1e-8
            eligible=np.arange(len(t)) if robot_mode else np.flatnonzero(fast)
            active=np.zeros(len(t),bool);hit_distance=np.full(len(t),np.nan)
            if len(eligible):
                begin=time.perf_counter()
                spray_count+=len(eligible)
                # Same exact rows already passed the mechanical stage.
                ok,hits,_,_=check(local[eligible],aim[eligible],True,d,surface,camera,allowed,normals,cancel,
                                 mechanical_checked=True)
                rows=eligible[ok];active[rows]=True
                hit_distance[rows]=np.linalg.norm(hits[ok]-local[rows],axis=1)
                stage_seconds["spray"]+=time.perf_counter()-begin
            if not robot_mode:active[0]=False;active[-1]=False
            if not active.any():continue
            if robot_mode and probe is not None:
                # AT2 requires real surface witnesses for every materialized row.
                if np.linalg.norm(np.diff(local,axis=0),axis=1).sum()/t[-1]<lower:continue
            begin=time.perf_counter()
            covered,coverage=_coverage(dict(nozzle_mm=local,direction=aim,spray_on=np.ones_like(active) if robot_mode else active),
                p,fi,weights,normals,surface,profile,cancel,tree=coverage_tree)
            stage_seconds["coverage"]+=time.perf_counter()-begin
            # If exact coverage is already worse, dose cannot change its
            # rank. Retain every viable candidate for fail-closed fallback.
            rank0=(bool(covered.all()),round(coverage,8))
            if robot_mode:rank0=(bool(active.all()),*rank0)
            candidates.append((rank0,t,local,station,aim,active,covered,coverage,hit_distance,
                               distances,rates,entry,strokes,actual_pitch,field+" / "+motion,phase,mechanical))
            if best is None or rank0>best:
                best=rank0
                progress_event(progress,"geometry",f"Conveyor sync: {coverage:.3f}% sampled coverage; "
                    f"{int((~covered).sum())} uncovered; {tried} CAD candidates.")
    # A fixed-station search is only a proposal family, not a hard
    # restriction on paintability. On partial coverage, generate a true
    # regional surface-normal route once, then time it for this conveyor.
    regional_starts_by_clock={}
    regional_options=[]
    stage_seconds["regional"]=0.
    if regional_factory is not None and (best is None or not best[0]):
        cancel()
        progress_event(progress,"geometry","C: partial coverage; testing CAD-regional moving route.")
        begin=time.perf_counter()
        route=regional_factory()
        stage_seconds["regional"]+=time.perf_counter()-begin
        for route in [route,*route.get("conveyor_alternatives",[])]:
            cancel()
            timed=retime_regional(route,axis,config,step)
            if timed is not None:
                t,local,aim,active,regional_starts=timed
                t=spray_clock(t,local,aim,active,axis,config)
                regional_starts_by_clock[id(t)]=regional_starts
                entry=center-float((local[0]@axis))
                station=local+(entry+speed*t)[:,None]*axis
                distances=np.linalg.norm(np.diff(station,axis=0),axis=1)
                rates=distances/np.diff(t)
                if np.max(rates)<=upper+1e-6:
                    tried+=1
                    begin=time.perf_counter()
                    mechanical,_,_,_=check(local,aim,False,d,surface,camera,allowed,normals,cancel)
                    checked_count+=len(local)
                    stage_seconds["mechanical"]+=time.perf_counter()-begin
                    if mechanical.all():
                        fast=np.r_[rates[0],np.minimum(rates[:-1],rates[1:]),rates[-1]]>=lower-1e-8
                        eligible=np.flatnonzero(active&fast)
                        active=np.zeros(len(t),bool);hit_distance=np.full(len(t),np.nan)
                        if len(eligible):
                            begin=time.perf_counter()
                            spray_count+=len(eligible)
                            ok,hits,_,_=check(local[eligible],aim[eligible],True,d,surface,camera,allowed,normals,cancel,
                                             mechanical_checked=True)
                            rows=eligible[ok];active[rows]=True
                            hit_distance[rows]=np.linalg.norm(hits[ok]-local[rows],axis=1)
                            stage_seconds["spray"]+=time.perf_counter()-begin
                        active[0]=False;active[-1]=False
                        if active.any():
                            begin=time.perf_counter()
                            covered,coverage=_coverage(dict(nozzle_mm=local,direction=aim,spray_on=active),
                                p,fi,weights,normals,surface,profile,cancel,tree=coverage_tree)
                            stage_seconds["coverage"]+=time.perf_counter()-begin
                            rank0=(bool(covered.all()),round(coverage,8))
                            strokes=len(regional_starts)
                            actual_pitch=float(np.ptp(local@axis))/max(strokes,1)
                            candidates.append((rank0,t,local,station,aim,active,covered,coverage,hit_distance,
                                distances,rates,entry,strokes,actual_pitch,"CAD regional / conveyor retimed / "+route.get("conveyor_stroke_order","region"),0,mechanical))
                            regional_options.append(dict(order=route.get("conveyor_stroke_order","region"),
                                coverage_percent=float(coverage),station_x_span_mm=float(np.ptp(station@axis)),
                                passage_s=float(t[-1]),tcp_travel_mm=float(distances.sum())))
                            progress_event(progress,"geometry",f"C regional moving candidate ({route.get('conveyor_stroke_order','region')}): {coverage:.3f}% sampled coverage; "
                                f"station X span {np.ptp(station@axis):.1f} mm.")
    # Evaluate dose only for candidates tied at the highest exact coverage.
    # If the final original full-resolution mechanical check rejects all of
    # those, fall back to the next exact-coverage tier, never waive the check.
    winner=None
    branch=None
    skip=int(config.get("d1_skip",0)) if robot_mode else 0
    for tier in sorted({a[0] for a in candidates},reverse=True):
        ranked=[]
        for a in candidates:
            if a[0]!=tier:continue
            _,t,local,station,aim,active,covered,coverage,hit_distance,distances,rates,entry,strokes,actual_pitch,field,phase,mechanical=a
            begin=time.perf_counter()
            if powder:
                cv,mean=deposits[id(local)]["cv"],deposits[id(local)]["mean"]
            else:
                cv,mean=dose_proxy(p,normals[fi],weights,local,aim,t,np.ones_like(active) if robot_mode else active,profile,cancel)
            stage_seconds["dose"]+=time.perf_counter()-begin
            # Ignore floating-point drift in constant-X trajectories.
            # At equal coverage and span, prefer uniform deposition, then
            # smaller RMS standoff error and less nonproductive motion.
            span=round(float(np.ptp(station@axis)),6)
            rms=float(np.sqrt(np.mean((hit_distance[active]-d)**2)))
            rank=(-span,-cv,-rms,-float(distances.sum()))
            ranked.append((rank,a,cv,mean))
        for _,a,cv,mean in sorted(ranked,key=lambda q:q[0],reverse=True):
            _,t,local,station,aim,active,covered,coverage,hit_distance,distances,rates,entry,strokes,actual_pitch,field,phase,mechanical=a
            cancel()
            progress_event(progress,"geometry",f"{mode}: final full-resolution CAD validation.")
            begin=time.perf_counter()
            exact,_,_,_=check(local,aim,False,d,surface,camera,allowed,normals,cancel)
            stage_seconds["final"]+=time.perf_counter()-begin
            checked_count+=len(local)
            if exact.all() and probe is not None:
                branch=branches[id(local)] if powder else probe(local,aim,vertical,t,cancel)
                if branch is None:continue
                if skip:
                    skip-=1
                    continue
            if exact.all():
                mechanical=exact
                winner=True
                break
        if winner:break
    elapsed=time.perf_counter()-started
    progress(f"[{mode} PROFILE] total={elapsed:.3f}s; candidates={tried}; plane_rows={plane_count}; "
             f"full_mechanical_rows={checked_count}; spray_rows={spray_count}; "
             + "; ".join(f"{k}={v:.3f}s" for k,v in stage_seconds.items()))
    if not winner and powder:
        message=failure_summary(study,int(config.get("d1_skip",0)))
        if auto:message=message.replace("E:", "F AUTO:",1)
        progress(message)
        return dict(unavailable(message),powder_study=study)
    if not winner and probe is not None:return unavailable("D1: no full vertical passage passed CAD, IK and joint dynamics checks on the configured X grid.")
    if not winner:return unavailable("No conveyor-synchronised candidate passed sampled gun-clearance, TCP speed and verified spray-interval checks.")
    # D keeps the selected motion and sprays continuously, even off target.
    verified=active
    if robot_mode:
        active=np.ones(len(t),bool)
    duration=float(t[-1])
    regional_winner=field.startswith("CAD regional")
    if regional_winner:
        regional_starts=regional_starts_by_clock[id(t)]
        starts=np.unique(np.r_[regional_starts,len(t)-1])
        stroke_rows=regional_starts
        from core.side_regional_sweep import _frames
        quaternions=_frames(aim)
        for j in range(1,len(quaternions)):
            if quaternions[j]@quaternions[j-1]<0:quaternions[j]*=-1
    else:
        starts=np.unique(np.clip(np.searchsorted(t,np.linspace(0.,duration,strokes+1)),0,len(t)-1))
        stroke_rows=starts[:-1]
        quaternions=periodic_quaternions(aim,vertical)
    if auto:
        from scipy.spatial.transform import Rotation
        quaternions=(Rotation.from_quat(quaternions)*Rotation.from_rotvec([0.,0.,branch[3]])).as_quat()
        field+=f" · roll {math.degrees(branch[3]):.1f}° · demand {branch[0]:.1%}"
        progress(f"[F AUTO] {field}, start X={branch[2]:.5f} m, dose CV {cv:.2f}%")
    on=active[:-1]&active[1:];spray_seconds=float(np.diff(t)[on].sum())
    source=np.asarray(regional["source_indices"] if "source_indices" in regional else
                      np.flatnonzero(np.isin(result["face_ids"],fi)),dtype=int)
    return dict(status="STANDARD_PATTERN_PREVIEW",d1_branch=branch,powder_study=study,
        powder_deposit=deposits.get(id(local)),algorithm="AUTO_SIDE" if auto else "CIRCULAR_POWDER" if powder else "D1_FIXED_VERTICAL" if robot_mode else "ADAPTIVE_CONVEYOR_SYNCHRONIZED_SIDE",
        executable=False,mode=mode,periodic=False,nozzle_mm=station,direction=aim,
        quat_xyzw=quaternions,control_rows=starts,stroke_starts=stroke_rows,
        stroke_count=strokes,spray_on=active,clock_s=t,cycle_time_s=duration,
        cycle_travel_mm=speed*duration,station_x_span_mm=float(np.ptp(station@axis)),
        vertical_extent_mm=zmax-zmin,horizontal_extent_mm=xmax-xmin,
        stroke_extent_mm=float(np.ptp(station@vertical)) if powder else zmax-zmin+2*margin,lane_spacing_mm=actual_pitch,
        path_length_mm=float(distances.sum()),painting_speed_mm_s=float(distances[on].sum()/spray_seconds) if spray_seconds else 0.,
        conveyor_mm_s=speed,nominal_pitch_mm=pitch,required_vertical_speed_mm_s=float(rates.max()),
        required_pattern_speed_mm_s=float(rates.max()),nominal_recurrence_ok=bool(actual_pitch<=pitch+1e-9),
        entry_offset_mm=entry,entry_phase_s=0.,pass_time_s=duration,complete_cycles=1,
        partial_cycles=0,cycles_intersected=1,cycle_equivalents=1.,spray_active_cycles=int(active.any()),
        pass_cycle_index=np.zeros(len(t),dtype=int),selected_pose_field=field+f" / phase {phase}",
        pose_candidates_checked=tried,all_selected_witnesses_covered=bool(covered.all()),
        sampled_gun_clearance_passed=True,spray_distance_range_mm=(
            float(np.min(hit_distance[verified])),float(np.max(hit_distance[verified]))) if verified.any() else None,
        station_depth_range_mm=float(np.ptp(station@outward)),pass_direction=aim,pass_hit_distance_mm=hit_distance,
        pass_clock_s=t,pass_station_mm=station,pass_product_local_mm=local,
        pass_conveyor_offset_mm=entry+speed*t,pass_mechanical_valid=mechanical,pass_spray_on=active,pass_verified_hit=verified,
        moving_sample_count=len(t),mechanical_invalid_count=0,spray_sample_count=int(active.sum()),
        sampled_swept_coverage_percent=coverage,coverage_witness_passed=covered,
        coverage_witness_indices=np.flatnonzero(mask),uncovered_witness_count=int((~covered).sum()),
        source_indices=source,relative_dose_cv_percent=float(cv) if np.isfinite(cv) else None,
        relative_dose_mean=mean,peak_tcp_speed_mm_s=float(rates.max()),spray_time_s=spray_seconds,
        generation_elapsed_s=elapsed,generation_stage_seconds=stage_seconds,
        candidate_plane_rows=plane_count,full_mechanical_rows=checked_count,
        passage_margin_mm=margin,longitudinal_margin_mm=max(0.,(float(np.ptp(local@axis))-(xmax-xmin))/2),
        regional_retimed=regional_winner,regional_candidate_metrics=regional_options,
        message="Product-synchronised preview; not periodic or executable. "
        "Arrival synchronisation, spray timing, robot IK, collisions, dynamics and return-to-start require separate validation.")
