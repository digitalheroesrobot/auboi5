"""Single-arm F inspection. Sampled timing candidates only, never motion commands."""
import numpy as np

RESERVE = 10.0


def slots(reference, contact):
    """Keep the entire reserve together, before or after the uninterrupted side block."""
    lo, hi = reference
    if not np.isfinite([*reference,*contact]).all() or hi < lo:
        raise ValueError("Invalid reach interval")
    for start, end, other in ((lo+RESERVE,hi,lo),(lo,hi-RESERVE,hi-RESERVE)):
        a,b = max(start,contact[0]),min(end,contact[1])
        if b>a:
            yield a,b,other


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
    rows = v["rows"]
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
    speed=p["speed_mm_s"]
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
    contact=((x-xyz[target,0].max()-150)/speed,(x-xyz[target,0].min()+150)/speed)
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
    center=(x-(primary["xmin"]+primary["xmax"])/2)/speed
    for a,b,other in slots(ref,contact):
        for start in np.unique(np.clip([a,center-primary["seconds"]*3,center-primary["seconds"]*2],a,b)):
            if (start,b) in seen:continue
            seen.add((start,b))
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
            if schedule:candidates.append((remaining.sum(),t-start,other,schedule))
    best=None
    for _,duration,other,schedule in sorted(candidates,key=lambda c:c[:2])[:2]:
        progress("[F 4] Checking timed rays against complete CAD")
        mask=np.zeros(len(w),bool)
        for item in schedule:
            ids=target[~mask[target]]
            hit,origin=hits(rows[item["row"]],item["up"],item["start_s"],xyz[ids],
                            normals[ids],x,speed,slope,5.,stop)
            local=(origin[hit]-offset)@rot
            for k,i in enumerate(ids[hit]):
                if k%256==0:stop()
                mask[i]=surface.clear_to_plane(local[k],data["points_mm"][i])
        percent=100*float(w[mask].sum())/total
        if best is None or (percent,-duration)>(best["percent"],-best["seconds"]):
            best=dict(result,status="TIMED_SAMPLE_ONLY",percent=percent,seconds=duration,
                      other_start_s=(schedule[0]["start_s"]-RESERVE if other==ref[0] else schedule[-1]["end_s"]),schedule=schedule,mask=mask)
    return best or dict(result,status="NO_SCHEDULE_FOUND")
