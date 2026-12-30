"""Bounded directed stroke ordering. Only product-locked sweeps may change order."""
import numpy as np
from scipy.spatial.transform import Rotation


def optimized(cycle, cap, limits, stop):
    rows = cycle["schedule"]
    n = len(rows)
    if cycle["relative_speed"] != 0 or not 3 <= n <= 50 or cap <= 0:
        return
    sec = [r["section"] for r in rows]
    if any("ends" not in r for r in sec):
        return
    joints = np.asarray([r["ends"] for r in sec],float)
    if joints.shape != (n,2,6) or not np.isfinite(joints).all():
        return
    # Even node = enter low, odd = enter high. Exit is the opposite endpoint.
    xyz = np.array([[row["offset_x"],r["y"],r[k]]
                    for row,r in zip(rows,sec) for k in ("low","high")])
    quat = Rotation.from_quat([r["quat"] for r in sec]).as_quat().repeat(2,0)
    angle = 2*np.arccos(np.clip(abs(quat @ quat.T),0.,1.))
    distance = np.linalg.norm(xyz[:,None]-xyz,axis=2)
    links = 1.875*np.maximum(distance/min(250.,cap),angle/2.)
    # Vertical endpoint IK is only a prior. Moving-clock IK is solved afresh.
    ends = joints.reshape(-1,6)
    delta = np.abs(ends[:,None]-ends)
    joint_time = np.maximum(1.875*delta/limits[0],np.sqrt(5.774*delta/limits[1])).max(axis=2)
    cost = np.maximum(links,joint_time)+.1*(delta[:,:,3:]/limits[0][3:]).sum(axis=2)
    # Keep alternative first strokes; a partial route may only visit each row once.
    beam = [(0.,(j,),1<<(j//2)) for j in range(2*n)]
    for _ in range(1,n):
        stop()
        options = []
        for total,path,mask in beam:
            for j in range(2*n):
                bit = 1<<(j//2)
                if not mask & bit and links[path[-1]^1,j] > 1e-6:
                    options.append((total+cost[path[-1]^1,j],path+(j,),mask|bit))
        if not options:
            return
        beam = sorted(options)[:12]
    path = list(beam[0][1])
    # Symmetric endpoint costs permit 2-opt with reversed sweep directions.
    for _ in range(n):
        stop()
        gain,change = 1e-8,None
        for i in range(n):
            for j in range(i,n):
                diff = 0.
                if i:
                    a = path[i-1]^1
                    if links[a,path[j]^1]<=1e-6: continue
                    diff += cost[a,path[i]]-cost[a,path[j]^1]
                if j+1<n:
                    b = path[j+1]
                    if links[path[i],b]<=1e-6: continue
                    diff += cost[path[j]^1,b]-cost[path[i],b]
                if diff>gain:
                    gain,change = diff,(i,j)
        if change is None: break
        i,j = change
        path[i:j+1] = [node^1 for node in reversed(path[i:j+1])]
    for name,route in (("joint order",path),("joint reverse",[j^1 for j in reversed(path)])):
        items = [dict(rows[j//2],up=j%2==0,transfer_s=float(links[route[i-1]^1,j]) if i else 0.)
                 for i,j in enumerate(route)]
        yield dict(cycle,schedule=items,order_change=name)
