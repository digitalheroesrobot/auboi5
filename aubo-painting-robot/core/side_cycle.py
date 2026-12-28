"""Single-arm F inspection. Sampled timing candidates only, never motion commands."""
import numpy as np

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
    found = np.zeros(len(points),bool)
    origins = np.zeros_like(points)
    for i in range(count+1):
        if i%32==0:stop()
        u = i/count
        z = row["low"]+dz*(1+(-1 if up else 1)*np.cos(np.pi*u))/2
        origin = [x-speed*(start+row["seconds"]*u),row["y"],z]
        ids = np.flatnonzero(~found & (abs(points[:,0]-origin[0])<=150.000001))
        if not len(ids):continue
        d = points[ids]-origin
        length2 = np.einsum("ij,ij->i",d,d)
        axial = np.einsum("ij,j->i",d,axis)
        incidence = -np.einsum("ij,ij->i",d,normals[ids])
        good = ids[(length2<=150**2+1e-6)&(length2>=80**2-1e-6)&
                   (axial>=80-1e-6)&(length2<=axial**2*(1+slope**2)+1e-6)&
                   (incidence>=.5*np.sqrt(length2)-1e-8)]
        origins[good]=origin
        found[good]=True
    return found,origins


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
    total=float(w[target].sum())

    # Area-stratified preview. Final ranking uses all target samples and CAD rays.
    cumulative=np.cumsum(w[target])
    sample=target[np.searchsorted(cumulative,(np.arange(768)+.5)*total/768)]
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
    for _,duration,other,schedule,x,speed in finalists:
        key=(x,speed,tuple((i["row"],i["up"],i["start_s"],i.get("offset_x")) for i in schedule))
        if key in evaluated:continue
        evaluated.add(key)
        progress("[F 4] Checking timed rays against complete CAD")
        mask=np.zeros(len(w),bool)
        for used,item in enumerate(schedule,1):
            # For product-locked sweeps both traversals sample the same poses.
            # Retry blocked first rays from the other end of that same sweep.
            directions=(item["up"],not item["up"]) if speed==0 else (item["up"],)
            for direction in directions:
                ids=target[~mask[target]]
                hit,origin=hits(rows[item["row"]],direction,item["start_s"],xyz[ids],
                                normals[ids],item.get("offset_x",x),speed,slope,5.,stop)
                local=(origin[hit]-offset)@rot
                for k,i in enumerate(ids[hit]):
                    if k%256==0:stop()
                    mask[i]=surface.clear_to_plane(local[k],data["points_mm"][i])
            if w[mask].sum()>=.90*total:
                schedule=schedule[:used]
                duration=item["end_s"]-schedule[0]["start_s"]
                break
        percent=100*float(w[mask].sum())/total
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
        if clear and percent>=90:ranked.append((score,candidate))
        if best_score is None or score>best_score:
            best_score,best=score,candidate
    if ranked:
        best=dict(best,alternatives=[c for _,c in sorted(ranked,key=lambda pair:pair[0],reverse=True) if c is not best])
    return best or dict(result,status="NO_SCHEDULE_FOUND")


def rank(percent,duration,schedule):
    transfers=sum(i["transfer_s"] for i in schedule)
    if percent>=90:
        return (1,-duration,-transfers,percent)
    return (0,percent,-duration,-transfers)


def tracking_candidates(rows,sample,xyz,normals,ref,speed,low,slope,maximum,stop,*,rays=None):
    """Product-fixed vertical passes. Reposition X between sweeps.
    Estimate transfer time in Cartesian space. Joint validation is pending.
    """
    from scipy.spatial.transform import Rotation
    probes=[]
    points=xyz[sample]
    extra=[]
    for j,r in enumerate(rows):
        stop()
        axis=np.asarray(r["axis"])
        gap=(points[:,1]-r["y"])/axis[1]
        nozzle=points-gap[:,None]*axis
        ok=(gap>=79.99)&(gap<=150.01)&(nozzle[:,2]>=r["low"]-1)&(nozzle[:,2]<=r["high"]+1)
        if not ok.any():continue
        for x in np.unique(np.round(nozzle[ok,0]/30)*30):
            hit,_=hits(r,True,0.,points,normals[sample],x,0.,slope,14.,stop)
            if not hit.any():continue
            if rays is None:
                probes.append((j,x,hit))
                continue
            for section in rays.sections(r,x):
                hit,origins=hits(section,True,0.,points,normals[sample],x,0.,slope,8.,stop)
                for k in np.flatnonzero(hit):
                    hit[k]=rays.surface.clear_to_plane((origins[k]-rays.offset)@rays.rotation,
                                                       (points[k]-rays.offset)@rays.rotation)
                if hit.any():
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
    for power in (.6,1.,.25,0.):
        remaining=np.ones(len(sample),bool)
        t=a+RESERVE
        schedule=[]
        last=None
        for _ in range(50):
            stop()
            gain=mask@remaining.astype(float)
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
            while scores.max()>0:
                k,h=np.unravel_index(scores.argmax(),scores.shape)
                if (last is None or rays is None or
                        rays.link(endpoint(last[0],1-last[1]),endpoint(k,h))):break
                scores[k,h]=0.
            else:break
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
