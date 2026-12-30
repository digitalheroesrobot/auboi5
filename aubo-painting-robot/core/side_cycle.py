"""Single-arm F inspection. Sampled timing candidates only, never motion commands."""
import numpy as np
from core.side_coverage import accepted, PREFERRED_PERCENT

RESERVE = 0.0


def slots(reference, contact):
    """The side pass can use the entire connected reach window."""
    lo, hi = reference
    if not np.isfinite([*reference,*contact]).all() or hi < lo:
        raise ValueError("Invalid reach interval")
    a,b=max(lo,contact[0]),min(hi,contact[1])
    if b>a:
        yield a,b,None


def transfer(a,b,bounds):
    # Monotone rest-to-rest quintic. No modulo wrapping of the robot joints.
    delta = abs(np.asarray(b)-a)
    v,acc = bounds
    return float(max(np.max(1.875*delta/(.8*v)),np.sqrt(np.max(5.774*delta/(.8*acc)))))


def hits(row,up,start,points,normals,x,speed,slope,step,stop):
    """Moving product coordinates. Retain one actual ray witness per point."""
    axis = np.asarray(row["axis"])
    dz = row["high"]-row["low"]
    count = max(8,int(np.ceil((dz*np.pi/2+speed*row["seconds"])/step)))
    # Broadcast small blocks and select the first valid witness in time order.
    # The distance pruning is a necessary condition, never a coverage estimate.
    found=np.zeros(len(points),bool)
    origins=np.zeros_like(points)
    u=np.arange(count+1)/count
    x0=x-speed*(start+row["seconds"]*u)
    z=row["low"]+dz*(1+(-1 if up else 1)*np.cos(np.pi*u))/2
    dx=points[:,0]-np.clip(points[:,0],x0.min(),x0.max())
    dy=points[:,1]-row["y"]
    dz0=points[:,2]-np.clip(points[:,2],row["low"],row["high"])
    ids=np.flatnonzero(dx*dx+dy*dy+dz0*dz0<=22500+1e-6)
    block=max(1,65536//len(u))
    for i in range(0,len(ids),block):
        stop()
        ix=ids[i:i+block]
        a=points[ix,0,None]-x0
        b=dy[ix,None]
        c=points[ix,2,None]-z
        length2=a*a+b*b+c*c
        axial=a*axis[0]+b*axis[1]+c*axis[2]
        incidence=-(a*normals[ix,0,None]+b*normals[ix,1,None]+c*normals[ix,2,None])
        valid=((length2<=22500+1e-6)&(length2>=6400-1e-6)&(axial>=80-1e-6)&
               (length2<=axial**2*(1+slope**2)+1e-6)&(incidence>=.5*np.sqrt(length2)-1e-8))
        ok=valid.any(axis=1)
        first=valid.argmax(axis=1)[ok]
        found[ix[ok]]=True
        origins[ix[ok],0]=x0[first]
        origins[ix[ok],1]=row["y"]
        origins[ix[ok],2]=z[first]
    return found,origins


def clear_segments(surface,origins,targets,stop):
    """Batch the same endpoint extension and tolerance as VTKSurface.clear_to_plane."""
    from core.fast_paint_coverage import VTKSurface
    result=np.empty(len(targets),bool)
    if type(surface) is not VTKSurface:
        for i,(p,q) in enumerate(zip(origins,targets)):
            if i%256==0:stop()
            result[i]=surface.clear_to_plane(p,q)
        return result
    test=surface.locator.IntersectWithLine
    args=(surface.tol,surface.t,surface.hit,surface.pcoord,surface.sub,surface.cell)
    eps=4*surface.tol
    for i in range(0,len(targets),2048):
        stop()
        starts=origins[i:i+2048]
        ends=targets[i:i+2048]
        delta=ends-starts
        lengths=np.linalg.norm(delta,axis=1)
        ends=ends+delta/np.maximum(lengths[:,None],surface.tol)*eps
        for j,(p,q,length) in enumerate(zip(starts,ends,lengths)):
            result[i+j]=length>surface.tol and (not test(p,q,*args) or
                         float(surface.t)*(length+eps)>=length-eps)
    return result


def cycle(data,vertices,faces,frame,surface,cone,stop,progress):
    v,p = data["vertical"],data["passage"]
    rows = list(v["rows"])
    ref = v.get("reference_s")
    result = dict(executable=False,reserve_s=RESERVE,reference_s=ref,cone_deg=cone,
                  full_strokes_plus_reserve_s=p["seconds"]+RESERVE)
    if ref is None or not 0<cone<180:
        return dict(result,status="MISSING_REACH_OR_CONE")
    result["side_budget_s"]=max(0.,ref[1]-ref[0]-RESERVE)
    if not result["side_budget_s"]:return dict(result,status="NO_SIDE_TIME")
    bounds=np.asarray(v["bounds"])
    if bounds.shape!=(2,6) or not np.isfinite(bounds).all() or bounds.min()<=0:
        raise ValueError("Invalid joint limits")
    conveyor=p["speed_mm_s"]
    low=rows[0]["left"]-rows[0]["xmax"]
    x=v["x"]-low
    slope=np.tan(np.deg2rad(cone)/2)
    rot=frame[:3,:3]
    offset=1000.*frame[:3,3].copy()
    offset[0]=0.
    xyz=data["points_mm"]@rot.T+offset
    tri=vertices[faces]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
    normals=n[data["face_ids"]]@rot.T
    target=np.flatnonzero(~data["excluded"])
    w=data["weights_mm2"]
    total=float(w.sum())

    # Area-stratified preview. Final ranking uses all target samples and CAD rays.
    cumulative=np.cumsum(w[target])
    sample=target[np.searchsorted(cumulative,(np.arange(768)+.5)*cumulative[-1]/768)]
    # Broad phase for every pose, including small settings near missed edges.
    # A spray witness must fall inside the permitted nozzle distance sphere.
    delta_y=xyz[sample,1]-np.array([r["y"] for r in rows])[:,None]
    delta_z=xyz[sample,2]-np.clip(xyz[sample,2],np.array([r["low"] for r in rows])[:,None],
                                np.array([r["high"] for r in rows])[:,None])
    possible=delta_y**2+delta_z**2<=150**2+1e-6
    candidates=[]
    seen=set()
    primary=rows[0]
    mid=(primary["xmin"]+primary["xmax"])/2
    fixed=x
    # Keep the original station and compare slower relative product motion.
    # Tracking candidates shift the TCP in +X and require fresh IK in Stage 6.
    for ratio in (1.,.65,.3):
        if conveyor*ratio>=v.get("max_speed",350.):continue
        speed=conveyor*ratio
        center=(fixed-mid)/conveyor if ratio==1. else sum(ref)/2
        x=mid+center*speed
        contact=((x-xyz[target,0].max()-150)/speed,(x-xyz[target,0].min()+150)/speed)
        for a,b,other in slots(ref,contact):
            for start in np.unique(np.clip([a,center-primary["seconds"]*3,center-primary["seconds"]*2],a,b)):
                if (start,b,speed) in seen:continue
                seen.add((start,b,speed))
                progress(f"[F 4] Round spray search · side start {start:.2f} s")
                remaining=np.ones(len(sample),bool)
                schedule=[]
                t=start
                last=None
                for _ in range(40):
                    best=None
                    ids=sample[remaining]
                    if not len(ids):break
                    for j,r in enumerate(rows):
                        if t+r["seconds"]>b or not possible[j,remaining].any():continue
                        for up in (True,False):
                            q0,q1=r["ends"][::1 if up else -1]
                            link=0. if last is None else transfer(last,q0,bounds)
                            if last is not None:
                                prev=rows[schedule[-1]["row"]]
                                z0=prev["high" if schedule[-1]["up"] else "low"]
                                z1=r["low" if up else "high"]
                                cap=np.sqrt(v.get("max_speed",350.)**2-speed**2)
                                link=max(link,1.875*np.hypot(prev["y"]-r["y"],z1-z0)/cap)
                            end=t+link+r["seconds"]
                            if end>b:continue
                            if best is not None and possible[j,remaining].sum()<=best[0]*max(end-t,.25):
                                continue
                            hit,_=hits(r,up,t+link,xyz[ids],normals[ids],x,speed,slope,24.,stop)
                            score=hit.sum()/max(end-t,.25)
                            if score>0 and (best is None or score>best[0]):
                                best=score,hit,q1,end,dict(row=int(j),index=r["index"],up=up,
                                                           transfer_s=link,start_s=t+link,end_s=end)
                    if best is None:break
                    _,hit,last,t,item=best
                    remaining[np.flatnonzero(remaining)[hit]]=False
                    schedule.append(item)
                    if not remaining.any():break
                if schedule:candidates.append((remaining.sum(),t-start,other,schedule,x,speed))
    best=None
    finalists=sorted(candidates,key=lambda c:c[:2])[:2]
    if "base_rotation" in v:
        progress("[F 5] Searching product-tracking vertical sweeps")
        from core.side_rays import LockedRays
        rays=LockedRays(surface,rot,offset,stop,v["base_rotation"])
        tracked=tracking_candidates(rows,sample,xyz,normals,ref,conveyor,low,slope,v["max_speed"],stop,rays=rays)
        finalists+=sorted(tracked,key=lambda c:c[:2])
    best_score=None
    ranked=[]
    evaluated=set()
    witnesses={}
    for _,duration,other,schedule,x,speed in finalists:
        key=(x,speed,tuple((i["row"],i["up"],i["start_s"],i.get("offset_x")) for i in schedule))
        if key in evaluated:continue
        evaluated.add(key)
        progress("[F 4] Checking timed rays against complete CAD")
        mask=np.zeros(len(w),bool)
        partial=None
        for used,item in enumerate(schedule,1):
            # For product-locked sweeps both traversals sample the same poses.
            # Retry blocked first rays from the other end of that same sweep.
            directions=(item["up"],not item["up"]) if speed==0 else (item["up"],)
            for direction in directions:
                ids=target[~mask[target]]
                cache=None
                if speed==0:
                    # Only product-locked strokes have invariant relative rays.
                    key=(item["row"],item["offset_x"],direction)
                    if key in witnesses or len(witnesses)<128:
                        if key not in witnesses:witnesses[key]=np.full(len(w),-1,np.int8)
                        cache=witnesses[key]
                        mask[ids[cache[ids]==1]]=True
                        ids=ids[cache[ids]<0]
                        if not len(ids):continue
                hit,origin=hits(rows[item["row"]],direction,item["start_s"],xyz[ids],
                                normals[ids],item.get("offset_x",x),speed,slope,5.,stop)
                local=(origin[hit]-offset)@rot
                chosen=ids[hit]
                if len(chosen):
                    mask[chosen]=clear_segments(surface,local,data["points_mm"][chosen],stop)
                if cache is not None:cache[ids]=mask[ids]
            percent=100*float(w[mask].sum())/total
            if percent>=PREFERRED_PERCENT:
                schedule=schedule[:used]
                duration=item["end_s"]-schedule[0]["start_s"]
                break
            # Keep a complete-stroke fallback in case the next stroke fails
            # clearance or continuous validation. Never truncate a stroke.
            if used<len(schedule) and accepted(percent) and (partial is None or percent>partial[0]):
                partial=(percent,schedule[:used],item["end_s"]-schedule[0]["start_s"],mask.copy())
        variants=[(percent,schedule,duration,mask)]
        if partial is not None:
            variants.append(partial)
        for percent,schedule,duration,mask in variants:
            if speed==0:
                schedule=[dict(item,section=rows[item["row"]]) for item in schedule]
            candidate=dict(result,relative_speed=speed,world_x0=low+x,status="TIMED_SAMPLE_ONLY",
                           percent=percent,seconds=duration,schedule=schedule,mask=mask,
                           other_start_s=None)
            clear=True
            if "base_rotation" in v:
                from core.side_trajectory import trajectory
                from core.side_validation import clearance
                path=trajectory(v,candidate,conveyor,frame,stop)
                clearance(path,frame,surface,stop)
                clear=not (path["too_close"].any() or path["too_far"].any() or path["bad_spray"].any())
                progress(f"[F 5] Timed rays {percent:.2f}% · {path['status']}")
            score=(clear,rank(percent,duration,schedule))
            if clear and accepted(percent):ranked.append((score,candidate))
            if best_score is None or score>best_score:
                best_score,best=score,candidate
    if ranked:
        best=dict(best,alternatives=[c for _,c in sorted(ranked,key=lambda pair:pair[0],reverse=True) if c is not best])
    return best or dict(result,status="NO_SCHEDULE_FOUND")


def rank(percent,duration,schedule):
    transfers=sum(i["transfer_s"] for i in schedule)
    if percent>=PREFERRED_PERCENT:
        return (1,-duration,-transfers,percent)
    return (0,percent,-duration,-transfers)


def tracking_candidates(rows,sample,xyz,normals,ref,speed,low,slope,maximum,stop,*,rays=None):
    """Product-fixed vertical passes. Reposition X between sweeps.
    Estimate transfer time in Cartesian space. Joint validation is pending.
    """
    from scipy.spatial.transform import Rotation
    probes=[]
    legacy=[]
    points=xyz[sample]
    extra=[]
    for j,r in enumerate(rows):
        stop()
        axis=np.asarray(r["axis"])
        gap=(points[:,1]-r["y"])/axis[1]
        nozzle=points-gap[:,None]*axis
        ok=(gap>=79.99)&(gap<=150.01)&(nozzle[:,2]>=r["low"]-1)&(nozzle[:,2]<=r["high"]+1)
        if not ok.any():continue
        # Keep the original lattice and refine at actual footprint centres.
        locations=nozzle[ok,0]
        grid=np.unique(np.round(locations/30)*30)
        centres=np.quantile(locations,[.15,.5,.85])
        adaptive=[x for x in np.unique(centres) if np.min(abs(grid-x))>2.]
        for x in [*grid,*adaptive]:
            hit,_=hits(r,True,0.,points,normals[sample],x,0.,slope,14.,stop)
            if not hit.any():continue
            if rays is None:
                legacy.append(x in grid)
                probes.append((j,x,hit))
                continue
            for section in rays.sections(r,x):
                hit,origins=hits(section,True,0.,points,normals[sample],x,0.,slope,8.,stop)
                if hit.any():
                    hit[hit]=clear_segments(rays.surface,(origins[hit]-rays.offset)@rays.rotation,
                                            (points[hit]-rays.offset)@rays.rotation,stop)
                if hit.any():
                    legacy.append(x in grid)
                    probes.append((len(rows)+len(extra),x,hit))
                    extra.append(section)
    rows.extend(extra)
    if not probes or maximum<=speed:return
    mask=np.array([p[2] for p in probes])
    index=np.array([p[0] for p in probes])
    xs=np.array([p[1] for p in probes])
    q=Rotation.from_quat([r["quat"] for r in rows]).as_quat()[index]
    cost=np.array([r["seconds"] for r in rows])[index]
    y=np.array([r["y"] for r in rows])[index]
    z=np.array([[r["low"],r["high"]] for r in rows])[index]
    def endpoint(k,h):
        return ((xs[k],y[k],z[k,h]),tuple(q[k]))
    a,b=ref
    for power,original_grid in ((.6,True),(1.,True),(.25,True),(0.,True),(.6,False),(0.,False)):
        if not original_grid and all(legacy):continue
        remaining=np.ones(len(sample),bool)
        t=a+RESERVE
        schedule=[]
        last=None
        for _ in range(50):
            stop()
            gain=np.count_nonzero(mask & remaining,axis=1).astype(float)
            if original_grid:gain[~np.asarray(legacy)]=0
            links=np.zeros_like(z)
            if last is not None:
                k,h=last
                dist=np.sqrt(((xs-xs[k])**2+(y-y[k])**2)[:,None]+(z-z[k,1-h])**2)
                angle=2*np.arccos(np.clip(abs(q@q[k]),0.,1.))
                angle[angle<1e-6]=0.
                # Quintic peak factor, nominal angular speed for preview only.
                links=1.875*np.maximum(dist/min(250.,maximum-speed),angle[:,None]/2.)
            dt=links+cost[:,None]
            scores=np.where(t+dt<=b,gain[:,None]/dt**power,0.)
            # Stable order reproduces repeated argmax, without rescanning
            # every probe for every blocked link.
            for flat in np.argsort(-scores.ravel(),kind="stable"):
                k,h=divmod(int(flat),2)
                if scores[k,h]<=0:break
                if (last is None or rays is None or
                        rays.link(endpoint(last[0],1-last[1]),endpoint(k,h))):break
            else:break
            if scores[k,h]<=0:break
            j=int(index[k])
            schedule.append(dict(row=j,index=rows[j]["index"],up=bool(h==0),
                transfer_s=links[k,h],start_s=t+links[k,h],end_s=t+dt[k,h],offset_x=xs[k]))
            remaining[mask[k]]=False
            t+=dt[k,h]
            last=k,h
        if schedule:
            original=schedule
            revised=reorder(schedule,rows,a+RESERVE,maximum-speed,stop)
            def edge(item,first):
                row=rows[item["row"]]
                height=row["low" if item["up"]==first else "high"]
                return ((item["offset_x"],row["y"],height),tuple(row["quat"]))
            if rays is None or all(rays.link(edge(i,False),edge(j,True)) for i,j in zip(revised,revised[1:])):
                schedule=revised
            # Preserve the original traversal if transfer shortening changes it.
            # Both must independently pass exact coverage, CAD and motion checks.
            for route in (schedule,original) if schedule is not original else (schedule,):
                duration=route[-1]["end_s"]-a-RESERVE
                shift=max(0.,(b-route[-1]["end_s"])/2)
                centred=[dict(i,start_s=i["start_s"]+shift,end_s=i["end_s"]+shift) for i in route]
                yield remaining.sum(),duration,a,centred,0.,0.


def reorder(schedule,rows,start,cap,stop):
    """Reverse subsequences and their sweep directions in product coordinates.
    Every spray witness stays fixed on the moving part. Links get no area credit.
    """
    from scipy.spatial.transform import Rotation
    n=len(schedule)
    points=[]
    turns=[]
    for item in schedule:
        r=rows[item["row"]]
        turns.append(r["quat"])
        for z in (r["low"],r["high"]):
            points.append([item["offset_x"],r["y"],z])
    points=np.asarray(points)
    q=Rotation.from_quat(turns).as_quat()
    angle=2*np.arccos(np.clip(abs(q@q.T),0.,1.))
    angle[angle<1e-6]=0.
    dist=np.linalg.norm(points[:,None]-points,axis=2)
    links=1.875*np.maximum(dist/min(250.,cap),angle.repeat(2,0).repeat(2,1)/2.)
    path=[2*i+int(not item["up"]) for i,item in enumerate(schedule)]
    for _ in range(n*2):
        stop()
        best=1e-8
        change=None
        for i in range(n):
            for j in range(i,n):
                gain=0.
                if i:
                    prev=path[i-1]^1
                    gain+=links[prev,path[i]]-links[prev,path[j]^1]
                if j+1<n:
                    nxt=path[j+1]
                    gain+=links[path[j]^1,nxt]-links[path[i],nxt]
                if gain>best:
                    best=gain
                    change=i,j
        if change is None:break
        i,j=change
        path[i:j+1]=[k^1 for k in reversed(path[i:j+1])]
    result=[]
    for i,k in enumerate(path):
        item=schedule[k//2]
        link=links[path[i-1]^1,k] if i else 0.
        t=start+link
        start=t+rows[item["row"]]["seconds"]
        result.append(dict(item,up=bool(k%2==0),transfer_s=link,start_s=t,end_s=start))
    return result


