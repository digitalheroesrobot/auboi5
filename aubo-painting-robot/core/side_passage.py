"""F stage 4: geometric reassignment and one-arm time budget. No execution."""
import numpy as np
from core.side_coverage import accepted, PREFERRED_PERCENT
from core.side_scope import NEAR_MM,FAR_MM,clear_rays


def passage(data,vertices,faces,frame,surface,stop,progress):
    vertical=data["vertical"]
    rows=vertical["rows"]
    if not rows or not accepted(vertical["percent"]):
        return dict(status="STAGE_3_BELOW_TARGET",executable=False)
    x=vertical["x"]
    w=data["weights_mm2"]
    total=float(w.sum())
    original=np.asarray(vertical["mask"],bool)
    if not np.isclose(w[original].sum(),vertical["area"]) or np.any(original & data["excluded"]):
        raise ValueError("Stage 3 area mismatch")
    # Reconstruct the immutable origin window from stage 3 band endpoints.
    limits=np.array([(r["left"]-r["xmax"],r["right"]-r["xmin"]) for r in rows])
    low,high=limits[0]
    if not np.allclose(limits,limits[0],rtol=0,atol=1e-6) or not high>low:
        raise ValueError("Inconsistent conveyor limits")
    speed=(high-low)/vertical["window_s"]
    if not np.isfinite(speed) or speed<=0:raise ValueError("Invalid conveyor speed")
    p=data["points_mm"]
    rot=frame[:3,:3]
    xyz=p@rot.T+1000*frame[:3,3]
    xyz[:,0]-=1000*frame[0,3]
    tri=vertices[faces]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    n=normals[data["face_ids"]]@rot.T
    groups={}
    for j,r in enumerate(rows):groups.setdefault(tuple(r["axis"]),[]).append(j)
    masks=[None]*len(rows)
    windows=np.zeros((len(rows),2))
    for stage,(key,indices) in enumerate(groups.items(),1):
        stop()
        axis=np.asarray(key)
        progress(f"[F 4] Rechecking direction {stage}/{len(groups)}")
        if abs(axis[1])<1e-8 or not np.isclose(np.linalg.norm(axis),1.):
            raise ValueError("Invalid spray axis")
        eligible=np.flatnonzero(original & ((n@axis)<=-.5+1e-9))
        local=xyz[eligible]
        # Ray validity is shared across planes of the same orientation.
        checked=np.zeros(len(p),bool)
        clear=np.zeros(len(p),bool)
        for j in indices:
            stop()
            r=rows[j]
            gap=(local[:,1]-r["y"])/axis[1]
            z=local[:,2]-gap*axis[2]
            station=x-local[:,0]+gap*axis[0]
            keep=((gap>=NEAR_MM-1e-6)&(gap<=FAR_MM+1e-6)&
                  (z>=r["low"]-1e-6)&(z<=r["high"]+1e-6)&
                  (station>=low-1e-6)&(station<=high+1e-6))
            ids=eligible[keep]
            new=ids[~checked[ids]]
            if len(new):
                clear[new]=clear_rays(surface,p[new],-axis@rot,stop)
                checked[new]=True
            good=clear[ids]
            ids=ids[good]
            if not len(ids):raise ValueError("Stage 3 setting lost all original samples")
            masks[j]=ids
            times=(station[keep][good]-low)/speed
            windows[j]=[times.min(),times.max()]
    stop()
    union=np.zeros(len(w),bool)
    for ids in masks:union[ids]=True
    if not np.array_equal(union,original):raise ValueError("Stage 3 sample replay mismatch")
    return budget(rows,masks,windows,w,total,speed,stop)


def budget(rows,masks,windows,w,total,speed,stop):
    """Try alternative weighted set covers. Each original stroke is indivisible."""
    cost=np.array([r["seconds"] for r in rows])
    if not np.isfinite(cost).all() or np.any(cost<=0):raise ValueError("Invalid stroke duration")
    available=float(windows[:,1].max()-windows[:,0].min())
    # Retain all reachable area if even the full union cannot reach 90%.
    union = np.zeros(len(w),bool)
    for ids in masks:
        union[ids] = True
    goal=min(PREFERRED_PERCENT/100*total, float(w[union].sum()))
    def reduce(power):
        from scipy.sparse import csr_matrix
        membership=csr_matrix((np.ones(sum(map(len,masks))),np.concatenate(masks),
            np.r_[0,np.cumsum(list(map(len,masks)))]),shape=(len(rows),len(w)))
        remaining=w.copy()
        order=[]
        area=0.
        while area<goal:
            stop()
            gain=membership@remaining
            j=int(np.argmax(gain/cost**power))
            if gain[j]<=0:break
            order.append(j)
            area+=gain[j]
            remaining[masks[j]]=0.
        # Drop any redundant setting after later choices cover its samples.
        counts=np.zeros(len(w),int)
        for j in order:counts[masks[j]]+=1
        for j in sorted(order,key=lambda i:-cost[i]):
            ids=masks[j]
            lost=w[ids[counts[ids]==1]].sum()
            if area-lost>=goal:
                counts[ids]-=1
                area-=lost
                order.remove(j)
        return order,counts>0
    choices=[reduce(power) for power in (0.,.5,1.,1.5)]
    order,mask=min(choices,key=lambda c:(cost[c[0]].sum(),len(c[0])))
    stop()
    bound=None
    optimal=False
    try:
        from scipy.optimize import milp
    except ImportError:
        milp=None
    # Aggregate quadrature points with identical covering settings. Guard
    # memory on very large designs, retaining the greedy result as fallback.
    if milp is not None and len(cost)*len(w)<=100_000_000:
        order,mask,bound,optimal=refine(milp,order,mask,cost,w,masks,goal,available,stop)
    duration=float(cost[order].sum())
    # The axial contact span is a diagnostic, not a spray-footprint model.
    span=float(windows[order,1].max()-windows[order,0].min())
    stop()
    area=float(w[mask].sum())
    return dict(status="OVER_BUDGET" if duration>span else "NEEDS_SCHEDULING",
                executable=False,optimal=optimal,
                upper_percent=None if bound is None else min(100.,100*bound/total),
                speed_mm_s=float(speed),all_span_s=available,span_s=span,
                original_s=float(cost.sum()),seconds=duration,area=area,percent=100*area/total,
                mask=mask,settings=[dict(index=rows[j]["index"],seconds=float(cost[j]),
                    first_s=float(windows[j,0]),last_s=float(windows[j,1])) for j in order])


def refine(milp,order,mask,cost,w,masks,goal,available,stop):
    # x: use a complete stroke, z: count a covered sample class once.
    from scipy.sparse import csr_matrix,eye,hstack,vstack
    from scipy.optimize import LinearConstraint,Bounds
    packed=np.zeros((len(w),(len(cost)+7)//8),np.uint8)
    for j,ids in enumerate(masks):packed[ids,j//8]|=1<<(j%8)
    keys,labels=np.unique(packed.view('V'+str(packed.shape[1])).ravel(),return_inverse=True)
    if len(keys)*len(cost)>4_000_000:return order,mask,None,False
    sets=np.unpackbits(keys.view(np.uint8).reshape(len(keys),-1),axis=1,bitorder='little')[:,:len(cost)]
    weights=np.bincount(labels,weights=w)
    stop()
    n,m=sets.shape
    A=vstack([hstack((-csr_matrix(sets,dtype=float),eye(n))),csr_matrix(np.r_[np.zeros(m),-weights])])
    result=milp(np.r_[cost,np.zeros(n)],integrality=np.r_[np.ones(m),np.zeros(n)],
        constraints=LinearConstraint(A,-np.inf,np.r_[np.zeros(n),-goal]),
        bounds=Bounds(0,1),options={'time_limit':3.})
    stop()
    if result.x is not None:
        alt=np.flatnonzero(result.x[:m]>.5)
        am=np.zeros(len(w),bool)
        for j in alt:am[masks[j]]=True
        if w[am].sum()>=goal and cost[alt].sum()<=cost[order].sum():order,mask=alt,am
    optimal=bool(result.success and np.isclose(cost[order].sum(),result.fun))
    bound=None
    if cost[order].sum()>available:
        # Fractional stroke relaxation ignores conflicts and transfers. Its
        # maximum bounds every full-stroke subset under the same time budget.
        from scipy.optimize import linprog
        B=vstack([A.tocsr()[:-1],csr_matrix(np.r_[cost,np.zeros(n)])])
        relax=linprog(np.r_[np.zeros(m),-weights],A_ub=B,b_ub=np.r_[np.zeros(n),available],
                      bounds=(0,1),method="highs",options={"time_limit":2.})
        if relax.success:bound=float(-relax.fun)
    stop()
    return order,mask,bound,optimal
