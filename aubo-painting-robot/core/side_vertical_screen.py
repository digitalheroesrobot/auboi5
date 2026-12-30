"""Stage 3: independent vertical IK screens at a common world TCP X. No motion output."""
from pathlib import Path
import numpy as np
from core.side_coverage import MIN_PERCENT, PREFERRED_PERCENT
from scipy.spatial.transform import Rotation


def installed(data,product,base,motion,speed,maximum,stop,progress):
    from core import compute_backend
    from core.aubo_atx import active
    if not active():raise ValueError("Stage 3 requires AUBO simulation mode")
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    spec,_=load_model(Path(__file__).resolve().parents[2])
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    return screen(data,product,base,motion,speed,maximum,model,limits(spec),stop,progress)


def bands(data,product):
    # With product World X set to zero, x gives the offset between the
    # stationary nozzle and the conveyor origin when each sample is hit.
    xyz=data["points_mm"]@product[:3,:3].T+1000.*product[:3,3]
    xyz[:,0]-=1000.*product[0,3]
    owner=data["multi"]["owner"]
    rows=[]
    for i,setting in enumerate(data["multi"]["settings"]):
        if setting["reverse"]:continue
        ids=np.flatnonzero(owner==i)
        if not len(ids):continue
        p=xyz[ids]
        axis=np.asarray(setting["spray"])
        gap=(p[:,1]-setting["y_mm"])/axis[1]
        if not np.all((gap>=80-1e-6)&(gap<=150+1e-6)):
            raise ValueError("Stage 2 distance changed")
        nozzle=p-gap[:,None]*axis
        lo,hi=nozzle[:,2].min(),nozzle[:,2].max()
        # Give even a single isolated witness a nonzero test stroke.
        pad=max(0.,(5.-(hi-lo))/2)
        rows.append(dict(index=i,axis=axis,y=setting["y_mm"],low=float(lo-pad),
                         high=float(hi+pad),xmin=float(nozzle[:,0].min()),
                         xmax=float(nozzle[:,0].max()),area=setting["area_mm2"]))
    return sorted(rows,key=lambda r:-r["area"])


def branch(model,inv,x,row,speed,cap,bounds,stop):
    from core.side_tool import vertical_paths
    from Painting_Timing import validate_bounds,PlanRejected
    from scipy.interpolate import BPoly,CubicSpline
    span=row["high"]-row["low"]
    # Cosine half stroke with <=5 mm vertical increments and zero end speed.
    phase=np.linspace(0,1,max(13,1+int(np.ceil(np.pi*span/10))))
    z=row["low"]+span*(1-np.cos(np.pi*phase))/2
    pos=np.column_stack((np.full_like(z,x),np.full_like(z,row["y"]),z))/1000
    pos=pos@inv[:3,:3].T+inv[:3,3]
    axis=inv[:3,:3]@row["axis"]
    ref=np.eye(3)[np.argmin(abs(axis))]
    u=np.cross(ref,axis)
    u/=np.linalg.norm(u)
    rot=np.column_stack((u,np.cross(axis,u),axis))
    rotations=np.broadcast_to(rot,(len(z),3,3))
    duration=max(span/speed,np.pi*span/(2*cap))
    best=None
    # Slow probe obtains continuous branches; recompute duration from
    # conservative derivative bounds on the full clamped interpolant.
    for _,margin,q,roll in vertical_paths(model,pos,rotations,phase*max(60.,duration),
                                 bounds,stop):
        stop()
        curve=BPoly.from_power_basis(CubicSpline(phase,q,axis=0,bc_type="clamped"))
        v=float(np.max(abs(curve.derivative().c)/bounds[0]))
        a=float(np.max(abs(curve.derivative(2).c)/bounds[1]))
        seconds=max(duration,v/.8,np.sqrt(a/.8))
        try:
            validate_bounds(BPoly(curve.c,phase*seconds),model.lower,model.upper,*bounds,
                            subdivide_derivatives=True)
        except PlanRejected:
            continue
        if not np.isfinite(seconds):continue
        if best is None or (seconds,-margin)<(best["seconds"],-best["margin"]):
            best=dict(ends=q[[0,-1]].tolist(),seconds=float(seconds),margin=margin,mean=span/seconds,
                      demand=max(v/seconds,a/seconds**2),
                      quat=Rotation.from_matrix(rot@Rotation.from_rotvec([0,0,roll]).as_matrix()).as_quat().tolist())
    return best


def screen(data,product,base,motion,speed,maximum,model,bounds,stop,progress):
    from ATX_Pose_Feasibility import x_grid
    from core.side_tool import solver_frame
    solver_frame(model)
    if not np.isfinite([speed,maximum]).all() or min(speed,maximum)<=0:
        raise ValueError("Invalid painting speed")
    rows=bands(data,np.asarray(product))
    if not rows:raise ValueError("No same-side settings")
    inv=np.linalg.inv(base)
    lo=1000.*motion["workspace_x_min_m"]
    hi=1000.*motion["workspace_x_max_m"]
    conveyor=float(motion["workspace_conveyor_speed_mm_s"])
    if not np.isfinite(conveyor) or not 0<conveyor<maximum:
        raise ValueError("Check conveyor and maximum painting speeds")
    cap=np.sqrt(maximum**2-conveyor**2)
    for r in rows:
        r.update(left=lo+r["xmax"],right=hi+r["xmin"])
    main=rows[0]
    grid=x_grid(lo,hi,motion["workspace_x_resolution_mm"])+main["xmax"]
    grid=grid[grid<=main["right"]+1e-7]
    if not len(grid):raise ValueError("Largest region exceeds conveyor X window")
    # Always include the common interval if the configured grid intersects it.
    sample=set(np.linspace(0,len(grid)-1,min(13,len(grid)),dtype=int))
    common=np.flatnonzero((grid>=max(r["left"] for r in rows))&(grid<=min(r["right"] for r in rows)))
    if len(common):sample.update([common[0],common[len(common)//2],common[-1]])
    cache={}
    def test(i,r):
        stop()
        k=(int(i),r["index"])
        if k not in cache:
            solution=None
            if r["left"]-1e-7<=grid[i]<=r["right"]+1e-7:
                solution=branch(model,inv,grid[i],r,speed,cap,bounds,stop)
                if solution and solution["seconds"]*conveyor>hi-lo+1e-7:
                    solution=None
            cache[k]=solution
        return cache[k]
    def rank(i):
        b=test(i,main)
        available=sum(r["area"] for r in rows if r["left"]<=grid[i]<=r["right"])
        return (bool(b),available,-b["seconds"] if b else 0,-b["demand"] if b else 0,
                b["margin"] if b else 0,-abs(grid[i]-1000.*base[0,3]))
    progress("[F 3] Screening vertical joint branches and conveyor windows")
    order=sorted(sample,key=rank,reverse=True)
    if not test(order[0],main):
        order=sorted(range(len(grid)),key=rank,reverse=True)
    else:
        i=order[0]
        order=sorted(sample.union(range(max(0,i-2),min(len(grid),i+3))),key=rank,reverse=True)
    # Prefer distinct locations over testing only neighbours of the winner.
    shortlist=[]
    for i in order:
        if all(abs(grid[i]-grid[h])>=50 for h in shortlist):shortlist.append(i)
        if len(shortlist)==3:break
    shortlist.extend(i for i in order if i not in shortlist and len(shortlist)<3)
    # Keep the fast common-station case. If coverage fails, screen the
    # remaining configured grid, starting near the shortlisted stations.
    best=None
    preferred = min(PREFERRED_PERCENT/100*data["auto"]["area"], sum(r["area"] for r in rows))
    checked=set()
    def stations():
        yield from shortlist
        if best and best[0][0]>=preferred and best[2] and best[2][0]["index"]==main["index"]:
            return
        for i in order:
            if i not in checked:yield i
        for i in range(len(grid)):
            if i not in checked:yield i
    for j,i in enumerate(stations()):
        checked.add(i)
        if test(i,main) is None:continue
        ok=[]
        for k,r in enumerate(rows):
            if k%10==0:progress(f"[F 3] Station {j+1} · X {grid[i]:.1f} mm · {k}/{len(rows)} settings")
            b=test(i,r)
            if b is not None:ok.append(dict(r,**b))
        score=(sum(r["area"] for r in ok),rank(i))
        if best is None or score>best[0]:best=(score,i,ok)
        if len(ok)==len(rows) or (j>=len(shortlist) and score[0]>=preferred):break
    if best is None:raise ValueError("No vertical IK for the primary region in the conveyor window")
    (area,_),i,ok=best
    mask=np.isin(data["multi"]["owner"],[r["index"] for r in ok])
    area = float(data["weights_mm2"][mask].sum())
    reference=None
    if ok and ok[0]["index"]==main["index"] and 100*area/data["auto"]["area"]>=MIN_PERCENT:
        progress("[F 4] Sampling connected primary stroke reach around the selected station")
        # Register product X at the midpoint of the primary band's axial hits.
        offset=(main["xmin"]+main["xmax"])/2
        edges=[]
        for sign in (-1,1):
            here=float(grid[i])
            edge=main["left" if sign<0 else "right"]
            while abs(edge-here)>1e-6:
                stop()
                nxt=here+sign*min(25.,abs(edge-here))
                if not branch(model,inv,nxt,main,speed,cap,bounds,stop):break
                here=nxt
            edges.append(float((here-offset-lo)/conveyor))
        reference=edges
    return dict(base_rotation=base[:3,:3].tolist(),max_speed=float(maximum),reference_s=reference,bounds=np.asarray(bounds).tolist(),x=float(grid[i]) if ok else None,rows=ok,total=len(rows),area=area,
                percent=100*area/data["auto"]["area"],mask=mask,
                scanned=len({k[0] for k in cache}),window_s=(hi-lo)/conveyor)
