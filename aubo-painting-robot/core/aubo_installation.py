"""Bounded CAD-aware cell installation proposal search (not trajectory certification)."""
import itertools
import numpy as np
from core.aubo_workplace import STATIONS,SIDE_Y,CEILING_Z,station_matrix
from core.aubo_cell_collision import Box,CellGuard,overlap

def _axis_frame(axis):
    z=np.asarray(axis,float);z=z/np.linalg.norm(z)
    ref=np.eye(3)[np.argmin(np.abs(z))];x=np.cross(ref,z);x/=np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))

def propose_installation(model,mesh_path,settings,product,standoff=.15,*,progress=lambda _:None,stop=lambda:None):
    """Rank candidates with actual link envelopes and axial IK CAD witnesses.

    Search is deliberately bounded around existing mounting points; unknown
    room width, pedestal constraints, exact coating plan and multi-arm timing
    cannot be inferred. Applying a proposal invalidates all old certificates.
    """
    from Axial_IK import AxialIK
    from Aubo_Axial_Analytic import dimensions,axial_branches
    vertices,faces,transform=product
    transform=np.asarray(transform,float)
    world=np.asarray(vertices,float)@transform[:3,:3].T+transform[:3,3]
    triangles=world[np.asarray(faces,int)]
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    area=np.linalg.norm(cross,axis=1)
    if not len(area) or area.sum()<=0:raise ValueError("CAD has no valid surface triangles")
    valid=np.flatnonzero(area>1e-12);cdf=np.cumsum(area[valid])
    ids=valid[np.searchsorted(cdf,(np.arange(24)+.5)/24*cdf[-1])]
    points=triangles[ids].mean(axis=1);normal=cross[ids]/area[ids,None]
    targets=points+float(standoff)*normal
    frames=np.array([_axis_frame(-n) for n in normal])
    lo=world.min(axis=0);hi=world.max(axis=0);mat=np.eye(4);mat[:3,3]=(lo+hi)/2
    product_box=Box("CAD bounding envelope",mat,np.maximum(hi-lo,1e-6))
    guard=CellGuard(model,mesh_path)
    nominal=np.array([model["initial"][j] for j in model["joints"]])
    ik=AxialIK(model["urdf"],model["base"],model["tip"],model["joints"]);geom=dimensions(ik)
    if geom is None:raise ValueError("Installation search needs the verified coaxial AUBO six-axis model")
    xmin=float(settings["workspace_x_min_m"]);xmax=float(settings["workspace_x_max_m"])
    pools={}
    for s in STATIONS:
        progress(f"{s.upper()}: screening installation positions and wall clearances")
        original=settings["robots"][s];p0=np.asarray(original["position"],float)
        yaw0=0. if p0[1]>=0 else 180.
        pool=[]
        # ±0.50 m X, ±0.20 m Y, ±0.15 m Z, ±30° yaw; do not cross conveyor.
        for dx,dy,dz,yaw in itertools.product((-.5,-.25,0.,.25,.5),(-.2,-.1,0.,.1,.2),(-.15,0.,.15),(-30.,0.,30.)):
            stop()
            p=p0+[dx,dy,dz]
            if not xmin<=p[0]<=xmax or p[2]<0.15 or p[1]*p0[1]<=0 or abs(p[1])<.25:continue
            pose=dict(position=p.tolist(),rpy_deg=[0.,0.,yaw0+yaw]);base=station_matrix(pose)
            if guard.wall.conflict(base,nominal):continue
            boxes=guard.boxes(base,nominal)
            if any(overlap(box,product_box) for box in boxes):continue
            max_y=max(box.bounds()[1][1] for box in boxes)
            clearance=SIDE_Y-max_y if s=="robot1" else 0.
            if s=="robot1" and clearance<.025:continue
            # Distance to swept nozzle witnesses over conveyor travel.
            relative=targets.copy();relative[:,0]-=transform[0,3]
            best_x=np.clip(p[0]-relative[:,0],xmin,xmax)
            relative[:,0]+=best_x
            distance=np.linalg.norm(relative-p,axis=1)
            rough=np.count_nonzero(distance<.95)-.15*np.mean(distance)
            score=rough+min(.25,clearance)*5-.1*np.linalg.norm(p-p0)-.001*abs(yaw)
            pool.append(dict(pose=pose,base=base,boxes=boxes,clearance=clearance,rough=score))
        # Keep high-ranked but diverse bases, then use actual axial IK and
        # full-link wall checks on representative CAD witnesses at three Xs.
        pool.sort(key=lambda c:c["rough"],reverse=True)
        short=[];seen=set()
        for c in pool:
            key=tuple(np.round(c["pose"]["position"],3))+tuple(c["pose"]["rpy_deg"])
            if key in seen or sum(np.allclose(c["pose"]["position"],x["pose"]["position"]) for x in short)>=2:continue
            short.append(c);seen.add(key)
            if len(short)==12:break
        if not short:raise ValueError(f"{s}: no parked candidate clears walls and current CAD AABB within the search region")
        for i,c in enumerate(short):
            stop();progress(f"{s.upper()}: axial IK candidate {i+1}/{len(short)}")
            b=c["base"];R=b[:3,:3];p=b[:3,3];passed=set()
            for j,(point,frame) in enumerate(zip(targets,frames)):
                stop()
                center=float(np.clip(p[0]-(point[0]-transform[0,3]),xmin,xmax))
                for x in np.unique(np.clip(center+np.array([0.,-.30,.30]),xmin,xmax)):
                    target=point.copy();target[0]+=x-transform[0,3]
                    qlist=axial_branches(ik,R.T@(target-p),R.T@frame,geom,0.)
                    moved=product_box.matrix.copy();moved[0,3]+=x-transform[0,3]
                    moved_box=Box("moving CAD bounding envelope",moved,product_box.size)
                    if any(np.all(q>=ik.lower) and np.all(q<=ik.upper) and not guard.wall.conflict(b,q)
                           and not any(overlap(box,moved_box) for box in guard.boxes(b,q)) for q in qlist):
                        passed.add(j);break
            c["coverage"]=passed;c["score"]=len(passed)+.25*c["rough"]
        pools[s]=sorted(short,key=lambda c:c["score"],reverse=True)
    progress("Ranking compatible three-robot installation combinations")
    compatible={}
    for a,b in itertools.combinations(STATIONS,2):
        for i,u in enumerate(pools[a]):
            for j,v in enumerate(pools[b]):
                stop();compatible[a,i,b,j]=not any(overlap(x,y) for x in u["boxes"] for y in v["boxes"])
    best=None
    for indices in itertools.product(*(range(len(pools[s])) for s in STATIONS)):
        stop()
        if not all(compatible[STATIONS[a],indices[a],STATIONS[b],indices[b]] for a,b in itertools.combinations(range(3),2)):continue
        c=[pools[s][i] for s,i in zip(STATIONS,indices)]
        union=set.union(*(x["coverage"] for x in c))
        score=4*len(union)+sum(x["score"] for x in c)+min(.25,c[0]["clearance"])*10
        if best is None or score>best[0]:best=(score,c,union)
    if best is None or not best[2]:raise ValueError("No compatible three-robot installation with reachable CAD witnesses in the bounded search")
    _,items,union=best
    return dict(robots={s:c["pose"] for s,c in zip(STATIONS,items)},witnesses=len(targets),
                combined_witnesses=len(union),individual_witnesses={s:len(c["coverage"]) for s,c in zip(STATIONS,items)},
                robot1_wall_clearance_m=items[0]["clearance"],
                scope="CAD/axial-IK installation proposal; parked envelope checks only. Regenerate and validate full routes.")
