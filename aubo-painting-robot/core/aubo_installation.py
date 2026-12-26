"""Bounded CAD-aware cell installation proposal search (not trajectory certification)."""
import itertools
import numpy as np
from core.aubo_workplace import STATIONS,SIDE_Y,CEILING_Z,station_matrix
from core.aubo_cell_collision import CellGuard,overlap
from core.aubo_installation_geometry import CADMeshGuard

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
    cad=CADMeshGuard(world,faces)
    if not np.isfinite(standoff) or standoff<=0:raise ValueError("Invalid sprayer standoff")
    if cad.closed:
        # Imported closed meshes sometimes have inverted component winding.
        # Probe both sides near the face, without changing the required
        # spray direction on open or ambiguous geometry.
        eps=max(1e-7,min(1e-4,float(standoff)*.001))
        for i,(p,n) in enumerate(zip(points,normal)):
            stop()
            if cad._inside(p+eps*n) and not cad._inside(p-eps*n):normal[i]=-n
    targets=points+float(standoff)*normal
    frames=np.array([_axis_frame(-n) for n in normal])
    guard=CellGuard(model,mesh_path)
    nominal=np.array([model["initial"][j] for j in model["joints"]])
    ik=AxialIK(model["urdf"],model["base"],model["tip"],model["joints"]);geom=dimensions(ik)
    if geom is None:raise ValueError("Installation search needs the verified coaxial AUBO six-axis model")
    xmin=float(settings["workspace_x_min_m"]);xmax=float(settings["workspace_x_max_m"])
    # The first pass preserves the original neighborhood. If it cannot find
    # an individually useful compatible triple, expand both the location
    # search and conveyor-X sampling. No collision predicate is relaxed.
    diagnostics={s:dict(parked=0,wall=0,cad=0,margin=0,ik=0,ik_limits=0,ik_wall=0,ik_cad=0,evaluated=0) for s in STATIONS}
    candidates={s:{} for s in STATIONS}
    evaluated={s:[] for s in STATIONS}
    pair_cache={}
    best=None;compatible_count=0;pair_counts={}
    for expanded in (False,True):
        offsets=((-0.5,-0.25,0.,.25,.5),(-.2,-.1,0.,.1,.2),(-.15,0.,.15),(-30.,0.,30.)) if not expanded else ((-.75,-.5,-.25,0.,.25,.5,.75),(-.35,-.2,0.,.2,.35),(-.3,-.15,0.,.15,.3),(-60.,0.,60.))
        for s in STATIONS:
            progress(f"{s.upper()}: {'expanded' if expanded else 'initial'} installation grid")
            original=settings["robots"][s];p0=np.asarray(original["position"],float)
            side=np.sign(p0[1]-transform[1,3]) or (1. if s=="robot1" else -1.)
            yaw0=0. if side>0 else 180.
            d=diagnostics[s]
            for dx,dy,dz,yaw in itertools.product(*offsets):
                stop()
                p=p0+[dx,dy,dz]
                if not xmin<=p[0]<=xmax or p[2]<0.15 or (p[1]-transform[1,3])*side<.15:continue
                key=tuple(np.round(p,8))+(yaw0+yaw,)
                if key in candidates[s]:continue
                candidates[s][key]=None
                pose=dict(position=p.tolist(),rpy_deg=[0.,0.,yaw0+yaw]);base=station_matrix(pose)
                if guard.wall.conflict(base,nominal):d["wall"]+=1;continue
                boxes=guard.boxes(base,nominal)
                if any(cad.intersects(box) for box in boxes):d["cad"]+=1;continue
                clearance=SIDE_Y-max(box.bounds()[1][1] for box in boxes) if s=="robot1" else 0.
                if s=="robot1" and clearance<.025:d["margin"]+=1;continue
                relative=targets.copy();relative[:,0]-=transform[0,3]
                relative[:,0]+=np.clip(p[0]-relative[:,0],xmin,xmax)
                distance=np.linalg.norm(relative-p,axis=1)
                rough=np.count_nonzero(distance<.95)-.15*np.mean(distance)
                score=rough+min(.25,clearance)*5-.1*np.linalg.norm(p-p0)-.001*abs(yaw)
                candidates[s][key]=dict(key=key,pose=pose,base=base,boxes=boxes,clearance=clearance,rough=score)
                d["parked"]+=1
            pool=sorted((c for c in candidates[s].values() if c is not None),key=lambda c:c["rough"],reverse=True)
            remaining=[c for c in pool if "coverage" not in c]
            # Spread candidates across X/Y/Z/yaw, rather than choosing a
            # cluster around the single best rough-distance score.
            selected=[]
            for c in remaining:
                xy=tuple(np.round(np.array(c["pose"]["position"][:2])/.22).astype(int))
                if any(tuple(np.round(np.array(other["pose"]["position"][:2])/.22).astype(int))==xy for other in selected):continue
                selected.append(c)
                if len(selected)>=(30 if expanded else 12):break
            for c in remaining:
                if len(selected)>=(60 if expanded else 24):break
                if any(c is x for x in selected):continue
                selected.append(c)
            for i,c in enumerate(selected):
                stop();progress(f"{s.upper()}: {'expanded' if expanded else 'initial'} axial IK {i+1}/{len(selected)}")
                b=c["base"];R=b[:3,:3];p=b[:3,3];passed=set()
                for j,(point,frame) in enumerate(zip(targets,frames)):
                    stop()
                    # Center the wrist reach, not only the nozzle reach.
                    wrist=point-(geom[5]+geom[6])*frame[:,2]
                    center=float(np.clip(p[0]-(wrist[0]-transform[0,3]),xmin,xmax))
                    offsets_x=[0.,-.18,.18,-.36,.36,-.6,.6] if expanded else [0.,-.30,.30]
                    xs=list(dict.fromkeys(np.clip(center+np.asarray(offsets_x),xmin,xmax)))
                    for x in xs:
                        target=point.copy();target[0]+=x-transform[0,3]
                        qlist=axial_branches(ik,R.T@(target-p),R.T@frame,geom,0.)
                        if qlist:d["ik"]+=1
                        accepted=False
                        for q in qlist:
                            if not (np.all(q>=ik.lower) and np.all(q<=ik.upper)):
                                d["ik_limits"]+=1;continue
                            if guard.wall.conflict(b,q):d["ik_wall"]+=1;continue
                            if any(cad.intersects(box,x-transform[0,3]) for box in guard.boxes(b,q)):
                                d["ik_cad"]+=1;continue
                            accepted=True;break
                        if accepted:passed.add(j);break
                c["coverage"]=passed;c["score"]=len(passed)+.25*c["rough"]
                evaluated[s].append(c);d["evaluated"]+=1
        progress("Ranking compatible three-robot installation combinations")
        # Keep only candidates with actual surface witnesses; never report
        # an unreachable station as a successful three-robot solution.
        pools={s:[c for c in evaluated[s] if c["coverage"]] for s in STATIONS}
        if any(not values for values in pools.values()):continue
        pair={}
        for a,b in itertools.combinations(STATIONS,2):
            matrix=np.zeros((len(pools[a]),len(pools[b])),bool)
            for i,u in enumerate(pools[a]):
                for j,v in enumerate(pools[b]):
                    stop();key=(a,u["key"],b,v["key"])
                    if key not in pair_cache:pair_cache[key]=not any(overlap(x,y) for x in u["boxes"] for y in v["boxes"])
                    matrix[i,j]=pair_cache[key]
            pair[a,b]=matrix
            pair_counts[f"{a}/{b}"]=f"{np.count_nonzero(matrix)}/{matrix.size}"
        a,b,c=STATIONS
        compatible_count=0
        for i,j in np.argwhere(pair[a,b]):
            stop()
            for k in np.flatnonzero(pair[a,c][i]&pair[b,c][j]):
                compatible_count+=1
                items=[pools[a][i],pools[b][j],pools[c][k]]
                union=set.union(*(x["coverage"] for x in items))
                score=4*len(union)+sum(x["score"] for x in items)+min(.25,items[0]["clearance"])*10
                if best is None or score>best[0]:best=(score,items,union)
        if best is not None:break
    if best is None:
        details=[]
        for s,d in diagnostics.items():
            count=sum(bool(c["coverage"]) for c in evaluated[s])
            details.append(f"{s.upper()}: {d['parked']} parked candidates; {count}/{d['evaluated']} with reachable CAD witnesses; parked rejects wall={d['wall']}, CAD={d['cad']}, margin={d['margin']}; IK positions with branches={d['ik']}, branch rejects limits={d['ik_limits']}, wall={d['ik_wall']}, CAD={d['ik_cad']}")
        raise ValueError("No compatible three-robot installation after expanded search. Product and mounts unchanged.\n"+"\n".join(details)+"\nCompatible parked pairs: "+str(pair_counts)+"; compatible triples: "+str(compatible_count)+"\nShare these diagnostics and the actual CAD/model if the search remains unresolved.")
    _,items,union=best
    return dict(robots={s:c["pose"] for s,c in zip(STATIONS,items)},witnesses=len(targets),
                combined_witnesses=len(union),individual_witnesses={s:len(c["coverage"]) for s,c in zip(STATIONS,items)},
                robot1_wall_clearance_m=items[0]["clearance"],expanded=expanded,diagnostics=diagnostics,
                scope="CAD/axial-IK installation proposal; individual sampled witnesses and parked envelope checks only. Regenerate and validate full routes.")
