"""Per-worker Phase 1 witnesses and Phase 2 checks, always in product mm."""
from contextvars import ContextVar
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

current = ContextVar("f6_region", default=None)
GROUP = {"flange":1, "hole":2, "large_opening":3, "visible_side":4}


def stations(v, triangles, base, product, motion):
    lo,hi = [1000*motion["workspace_x_"+key+"_m"] for key in ("min","max")]
    if not np.isfinite([lo,hi]).all() or hi<=lo:
        raise ValueError("Invalid Phase 1 conveyor workspace")
    x = v[triangles] @ product[0,:3]
    center = base[0,3]*1000-(x.min()+x.max())/2
    span = max(np.ptp(x)/2, (hi-lo)/20)
    return list(dict.fromkeys(np.clip([center,center-span,center+span],lo,hi)))


def neighbors(v,f,ids):
    owners = defaultdict(list)
    _,idx = np.unique(v[f[ids]].reshape(-1,3),axis=0,return_inverse=True)
    for face,(a,b,c) in zip(ids,idx.reshape(-1,3)):
        for edge in ((a,b),(b,c),(c,a)):
            owners[tuple(sorted(edge))].append(face)
    for faces in owners.values():
        if len(faces)==2:
            yield faces


def merge(scans):
    if not scans:
        raise ValueError("Missing Phase 1 scans")
    first = scans[0]
    for scan in scans:
        result = np.asarray(scan["passed"])
        if result.dtype != bool or result.shape != (len(scan["face_ids"]),):
            raise ValueError("Invalid Phase 1 point mask")
    for other in scans[1:]:
        for key in ("model_sha256","workplace_sha256","robot_name","joint_names",
                    "face_ids","points_mm","weights_mm2","robot_base","patch_ids","standoff_mm"):
            if not np.array_equal(first[key],other[key]):
                raise ValueError("Inconsistent Phase 1 scan: "+key)
    return np.logical_or.reduce([a["passed"] for a in scans])


def assess(ctx,data,positions,event,progress):
    from core.paintable_area import inspect_positions
    def scan(config):
        progress(f"[F6] {config['robot_name']} · Phase 1 at {len(positions)} stations")
        cache=getattr(event,"geometry_samples",None)
        if cache is not None:
            # Only geometry is invariant across conveyor windows. Always rescan IK.
            key=(tuple(sorted(config["selected"])),config["spacing_mm"],
                 np.packbits(config["allowed"]).tobytes())
            if key not in cache and len(cache)>=2:
                cache.pop(next(iter(cache)))
            samples=cache.setdefault(key,{})
            if samples:
                progress("[F6] Reusing CAD visibility samples; checking new X positions")
            config=dict(config,_geometry_cache=samples)
        reports=[entry[3] for entry in inspect_positions(ctx,config,positions,event,progress)]
        return reports[0],merge(reports)
    r,ok=scan(data)
    ids=r["face_ids"]
    good=set(ids[ok])
    bad=set(ids[~ok])
    refine=good & bad
    for a,b in neighbors(ctx["vertices"],ctx["faces"],np.unique(ids)):
        if (a in good)!=(b in good):
            refine.update((a,b))
    if refine:
        progress(f"[F6] Refining {len(refine)} boundary triangles")
        mask=np.isin(np.arange(len(ctx["faces"])),list(refine))
        finer,passed=scan(dict(data,allowed=mask,selected=set(data["labels"][mask]),
                               spacing_mm=data["spacing_mm"]/2))
        if any(r[k]!=finer[k] for k in ("model_sha256","workplace_sha256")):
            raise ValueError("Installation changed during boundary refinement")
        keep=~mask[ids]
        for key in ("face_ids","points_mm","weights_mm2","normals","patch_ids"):
            r[key]=np.concatenate((r[key][keep],finer[key]))
        ok=np.r_[ok[keep],passed]
    if not np.isclose(r["weights_mm2"].sum(),r["selected_area_mm2"],rtol=1e-8):
        raise ValueError("Phase 1 boundary refinement lost surface area")
    return r,ok


class Regions:
    def __init__(self,kind,r,ok,v,f,positions,profile):
        self.kind=kind
        self.r=r
        self.ok=ok
        self.points=r["points_mm"]
        self.faces=r["face_ids"]
        self.tree=cKDTree(self.points)
        self.index={}
        self.spatial={}
        order=np.argsort(self.faces)
        ids,start=np.unique(self.faces[order],return_index=True)
        # Uniform triangles need a direct lookup, only mixed ones need a tree.
        self.uniform=np.zeros(len(f),bool)
        self.mixed=np.zeros(len(f),bool)
        if len(ids):
            flags=ok[order]
            self.uniform[ids]=np.logical_and.reduceat(flags,start)
            self.mixed[ids]=np.logical_or.reduceat(flags,start) & ~self.uniform[ids]
            ends=np.r_[start[1:],len(order)]
            self.index={ids[i]:order[start[i]:ends[i]] for i in np.flatnonzero(self.mixed[ids])}
        self.positions=positions
        self.tangent=np.tan(np.radians(profile["spray_cone_angle_deg"]/2))
        self.reject=None
        self.requested=None
        self.normals=np.zeros((len(f),3))
        self.normals[self.faces]=r["normals"]
        self.components=[]
        graph=defaultdict(set)
        unseen=set(self.faces[ok])
        for a,b in neighbors(v,f,np.array(sorted(unseen),int)):
            graph[a].add(b)
            graph[b].add(a)
        while unseen:
            chunk=[unseen.pop()]
            for a in chunk:
                for b in graph[a]&unseen:
                    unseen.remove(b)
                    chunk.append(b)
            self.components.append(chunk)

    def contains(self,points,faces):
        # Restrict nearest quadrature classification to the SAME CAD triangle.
        faces=np.asarray(faces,int)
        points=np.asarray(points,float)
        out=np.zeros(len(points),bool)
        valid=np.flatnonzero((faces>=0)&(faces<len(self.uniform)))
        out[valid]=self.uniform[faces[valid]]
        mixed=valid[self.mixed[faces[valid]]]
        order=mixed[np.argsort(faces[mixed])]
        unique,starts=np.unique(faces[order],return_index=True)
        for face,where in zip(unique,np.split(order,starts[1:])):
            rows=self.index[face]
            if face not in self.spatial:
                self.spatial[face]=cKDTree(self.points[rows])
            out[where]=self.ok[rows[self.spatial[face].query(points[where])[1]]]
        if getattr(self,"partition",None) is not None:
            out &= self.partition.contains(points,faces)
        return out

    def hits(self,surface,xyz,axes,distance,stop):
        ids=np.full(len(xyz),-1,int)
        points=np.zeros_like(xyz)
        for j,(p,a) in enumerate(zip(xyz,axes)):
            if j%128==0:stop()
            hit=surface.first_hit(p,p+a*(distance+.251))
            if hit is not None:
                points[j],ids[j]=hit
        return self.contains(points,ids)

    def check(self,path,frame,surface,stop,*,dense=False):
        if not dense and "time_s" in path:
            self.preview_context=(frame,surface,stop)
        from core.fast_paint_coverage import cone_hit_indices
        p=(path["display_mm"]-1000*frame[:3,3])@frame[:3,:3]
        a=Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()[:,:,2]@frame[:3,:3]
        through=path.get("hole_guide",False)
        reach=float(path.get("flange_standoff_mm",150.))
        if through:
            reach=self.r["standoff_mm"]
        covered=~self.ok.copy()
        valid=np.ones(len(p),bool)
        if not len(p) or not np.isfinite(p).all():
            raise ValueError("Invalid region path")
        if not through:
            valid=self.hits(surface,p,a,reach,stop)
            valid |= path.get("opening_crossing",False)
        if through or dense:
            for j,(origin,axis) in enumerate(zip(p,a)):
                if j%64==0:stop()
                # An axial bore may have no centre-ray hit. Require a visible
                # approved target in its footprint even on insertion/transfers.
                if through:
                    covered[:]=~self.ok
                hits=cone_hit_indices(origin,axis,self.points,self.faces,self.normals,
                    self.tree,covered,self.tangent,reach+.25,(reach+.25)*np.hypot(1,self.tangent),surface,stop)
                if through:
                    valid[j]=bool(len(hits))
                    if j==0:union=np.zeros(len(covered),bool)
                    union[hits]=True
                else:
                    covered[hits]=True
        if not valid.all():
            k=int(np.flatnonzero(~valid)[0])
            self.reject=f"Outside assessed region at sample {k}, product XYZ {p[k].round(2)} mm"
            raise ValueError(self.reject)
        if dense:
            return union if through else covered & self.ok

    def summary(self,result):
        w=self.r["weights_mm2"]
        total=w.sum()
        passed=w[self.ok].sum()
        at4=result.get("at4")
        verified=None
        if at4 is not None:
            verified=float(w[at4["region_hits"] & self.ok].sum())
        preview=None
        path=result.get("trajectory")
        if path is not None and hasattr(self,"preview_context"):
            previous=self.reject
            try:
                preview=self.check(path,*self.preview_context,dense=True)
            except ValueError:
                # A rejected candidate has no verified footprint.
                pass
            finally:
                self.reject=previous
        # An entrance patch can be much smaller than its evaluated walls and floor.
        # All fractions must use the same domain as the quadrature weights.
        return dict(weights_mm2=w,candidate_hits=preview,**getattr(self,"selection",{}),
                    method=self.kind,group=GROUP[self.kind],stations_mm=self.positions,
                    assessed_mm2=w.sum(),selected_mm2=total,paintable_mm2=passed,unresolved_mm2=total-passed,
                    paintability_percent=100*passed/total,verified_mm2=verified,
                    remaining_mm2=None if verified is None else total-verified,
                    coverage_percent=None if verified is None else 100*verified/total,
                    regions=len(self.components),points_mm=self.points,passed=self.ok,
                    last_rejection=self.reject)


def run(analyser,kind,view,vertices,faces,labels,allowed,selected,methods,profile,
        spacing,event,progress,*,product,robot_base,vertical_config,robot_name,cell_plan=None):
    from core.cavity_selection import interior
    v,f,labels,allowed=map(np.asarray,(vertices,faces,labels,allowed))
    def stop():
        if event.is_set():raise RuntimeError("F6 cancelled")
    stop()
    target=allowed.astype(bool)&np.isin(labels,list(selected))
    if set(labels[target])!=set(selected) or not target.any():
        raise ValueError("F6 needs approved surfaces")
    original=np.flatnonzero(target)
    tri=v[f[original]]
    area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()
    progress(f"[F6] {robot_name} · selected {area:,.1f} mm²")
    if kind=="large_opening":
        entrances=view.get("entrances") if isinstance(view,dict) else None
        if entrances:
            if set(entrances)!=set(selected):
                raise ValueError("Opening assignment changed")
            target=np.zeros(len(f),bool)
            for entrance in entrances.values():
                rows=entrance["shell_rows"]
                if not len(rows) or target[rows].any() or not allowed[rows].all():
                    raise ValueError("Overlapping or unassigned opening interior")
                target[rows]=True
        else:
            target=interior(v,f,target,allowed,view,stop)
        if target is None or not target.any():
            raise ValueError("No unambiguous approved opening interior for Phase 1")
    ctx=dict(vertices=v,faces=f,product=product)
    data=dict(profile=profile,robot_base=robot_base,robot_name=robot_name,labels=labels,
              allowed=target,selected=set(labels[target]),spacing_mm=float(spacing or 5.))
    xs=stations(v,f[target],robot_base,product,vertical_config[0])
    report,ok=assess(ctx,data,xs,event,progress)
    if getattr(event,"require_full_station_coverage",False) and not np.all(ok):
        missed = report["weights_mm2"][~ok].sum()
        raise ValueError(f"{kind}: {missed:.3f} mm² unresolved in this F6 window")

    from core.cell_plan import Partition, context_key
    key = context_key(ctx,profile,vertical_config[0])
    partition = None
    if cell_plan and cell_plan["patches"]:
        partition = Partition(cell_plan, labels, robot_name, report, key)
        if kind=="large_opening" and partition.split[original].any() and not partition.split[target].any():
            raise ValueError("Split entrance cannot authorize unsampled interior walls. Assess the interior first.")
        ok = ok & partition.contains(report["points_mm"], report["face_ids"])
        progress(f"[F6] {int(ok.sum())} passing samples inside assigned subregions")
    region=Regions(kind,report,ok,v,f,xs,profile)
    region.partition=partition
    progress(f"[F6] {ok.sum()}/{len(ok)} passing samples · {len(region.components)} connected face regions")
    region.selection=dict(original_faces=original,original_mm2=float(area),robot=robot_name,
                          conveyor=vertical_config[0]["workspace_conveyor_speed_mm_s"])
    progress(f"[F6] Robot point checks · {report['weights_mm2'][ok].sum():,.1f} mm² of {report['selected_area_mm2']:,.1f} mm² assessed")
    region.requested=float(vertical_config[1])
    region.selection.update(context=key,model=report["model_sha256"],signature=report["workplace_sha256"],
                            target_patches=sorted(map(int,selected)),requested=region.requested)
    token=current.set(region)
    try:
        if not ok.any():
            raise ValueError("No passing Phase 1 witnesses at the sampled stations")
        if kind=="large_opening":
            # Preserve the existing rounded entrance pass and its gun envelope.
            # A closed shell also admits wall and floor offsets when that pass
            # alone cannot cover all the assessed samples.
            from core.big_hole import analyse
            orbit=None
            try:
                if entrances:
                    from core.f6_openings import inspect
                    orbit=inspect(v,f,labels,allowed,entrances,profile,spacing,event,progress,
                                  product,robot_base,vertical_config,robot_name,stop)
                else:
                    orbit=analyse(v,f,labels,allowed,selected,methods,profile,spacing,event,progress,
                                  product=product,robot_base=robot_base,vertical_config=vertical_config,
                                  robot_name=robot_name,cavity_contour=True,view=dict(view,atx_open_orbit=True))
            except ValueError as exc:
                progress(f"[F6] Entrance contour unavailable · {exc}")
            stop()
            if orbit is not None and ("at4" in orbit or (orbit.get("six") or {}).get("scene")=="UNAVAILABLE"):
                orbit["phase2"]=region.summary(orbit)
                return orbit
            from functools import partial
            offset_view=entrances[min(entrances)] if entrances else view
            analyser=partial(analyse,view=offset_view,surface_offset=True)
            # Isolate the approved shell without merging unrelated faces with identical labels.
            labels=np.where(target,labels,int(labels.min())-1)
            selected=set(labels[target])
            allowed=target
        else:
            # Retain the original CAD as collision geometry. Skip only whole
            # patches with no passing witness; mixed patches are clipped below.
            selected=set(report["patch_ids"][ok])
        result=analyser(v,f,labels,allowed,selected,methods,profile,spacing,event,progress,
                        product=product,robot_base=robot_base,vertical_config=vertical_config,robot_name=robot_name)
        if kind=="large_opening" and orbit is not None:
            result["attempts"].insert(0,dict(entrance=orbit.get("reason","No validated entrance pass")))
        if result.get("status")=="FLANGE_INSPECTION":
            hits=result.get("at4",{}).get("region_hits",np.zeros(len(ok),bool))
            result.update(selected_area_mm2=report["selected_area_mm2"],
                represented_area_mm2=float(report["weights_mm2"][hits].sum()),
                coverage_surface_mm=report["points_mm"],coverage_weights_mm2=report["weights_mm2"],
                coverage_face_ids=report["face_ids"],coverage_owner_index=np.where(hits,0,-1),
                region_labels=report["patch_ids"])
            result["sampled_coverage_percent"]=100*result["represented_area_mm2"]/result["selected_area_mm2"]
        if result.get("status")=="F_SIDE_SCOPE_ONLY" and "auto" not in result:
            raise ValueError(result.get("distance_error","No side trajectory"))
        result["phase2"]=region.summary(result)
        return result
    except ValueError as exc:
        stop()
        return dict(status="F6_REGIONS_ONLY",reason=str(exc),executable=False,
                    phase2=region.summary({}))
    finally:
        current.reset(token)


def runs(mask):
    """Maximal ordered stroke fragments. No bridging across a failed witness."""
    for start,end in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2):
        if end-start>=2:
            yield slice(start,end)


def front_arcs(routes,surface,distance,stop):
    region=current.get()
    if region is None:return routes
    chunks=[]
    for route in routes:
        if not np.all(route["spray_on"]):
            raise ValueError("F6 requires continuous spray")
        points=route["nozzle_mm"]
        axes=Rotation.from_quat(route["quat_xyzw"]).as_matrix()[:,:,2]
        keep=region.hits(surface,points,axes,distance,stop)
        if keep.all():
            chunks.append(route)
            continue
        for sl in runs(keep):
            part=dict(route,face_passes=1)
            for key in ("nozzle_mm","quat_xyzw","direction","phases","spray_on"):
                if key in route:part[key]=route[key][sl]
            part.pop("planar_orbit",None)
            part["control_indices"]=np.arange(len(part["nozzle_mm"]))
            chunks.append(part)
    if not chunks:raise ValueError("No continuous flange arc inside assessed regions")
    # Minimize transfer distance and nozzle change without skipping an arc.
    ordered=[chunks.pop(0)]
    while chunks:
        stop()
        prev=ordered[-1]
        p=prev["nozzle_mm"][-1]
        n=Rotation.from_quat(prev["quat_xyzw"][-1]).as_matrix()[:,2]
        def cost(pair):
            i,j=pair
            a=Rotation.from_quat(chunks[i]["quat_xyzw"][j]).as_matrix()[:,2]
            return np.linalg.norm(p-chunks[i]["nozzle_mm"][j])+distance*np.arccos(np.clip(n@a,-1,1))
        i,j=min(((i,j) for i in range(len(chunks)) for j in (0,-1)),key=cost)
        g=chunks.pop(i)
        if j:
            g=dict(g)
            for key in ("nozzle_mm","direction","quat_xyzw","phases","spray_on"):
                if key in g:g[key]=g[key][::-1]
            g["control_indices"]=np.arange(len(g["nozzle_mm"]))
        ordered.append(g)
    return ordered


def nonsingular(model,q,stop):
    """Full geometric Jacobian including roll, unlike the axial aim Jacobian."""
    for start in range(0,len(q),1024):
        stop()
        rows=q[start:start+1024]
        p=np.zeros((len(rows),3))
        r=np.broadcast_to(np.eye(3),(len(rows),3,3))
        origins=np.zeros((len(rows),6,3))
        axes=np.zeros_like(origins)
        for xyz,rotation,index,axis in model.chain:
            p=p+(r@xyz)
            r=r@rotation
            if index is not None:
                origins[:,index]=p
                axes[:,index]=r@axis
                r=r@Rotation.from_rotvec(rows[:,index,None]*axis).as_matrix()
        jac=np.concatenate((np.cross(axes,p[:,None]-origins),axes),axis=2)
        sign,logdet=np.linalg.slogdet(jac)
        if not np.isfinite(logdet).all() or np.any(sign!=sign[0]) or (start and sign[0]!=previous):
            return False
        previous=sign[-1]
        if np.any(np.linalg.svd(jac,compute_uv=False)[:,-1]<1e-6):
            return False
    return len(q)>0


def metrics(data):
    a=data["phase2"]
    area=lambda n: "unchecked" if n is None else f"{n:,.1f} mm²"
    verified=a["verified_mm2"]
    report=data.get("six") or {}
    path=data.get("trajectory")
    lines=[f"Group {a['group']} · {a['regions']} connected face regions · sampled X (mm) {np.round(a['stations_mm'],1)}",
           f"Assessed {area(a['selected_mm2'])}   ·   Paintable {area(a['paintable_mm2'])} ({a['paintability_percent']:.2f}%)",
           f"Unreachable or unresolved in search {area(a['unresolved_mm2'])}",
           f"AT4 sampled footprint {area(verified)}   ·   Remaining assessed {area(a['remaining_mm2'])}",
           "Coating thickness and physical painting remain unverified."]
    if a.get("method") == "large_opening" and "original_mm2" in a:
        lines.insert(1, f"Original entrance selection {area(a['original_mm2'])}")
    if verified is not None and a["paintable_mm2"] > 0:
        lines.append(f"Coverage of assessed area {a['coverage_percent']:.2f}% · of paintable {100*verified/a['paintable_mm2']:.2f}%")
    lines.append("   ·   ".join(name+(" passed" if ok else " not cleared") for name,ok in
                 (("AT2",report.get("at2_passed")),("AT3",report.get("at3_samples")),("AT4",verified is not None))))
    if path is not None:
        t=path["time_s"]
        xyz=path["world_mm"]
        x=path["origin_x_mm"]
        lines.append(f"Product X {x[0]:.2f} → {x[-1]:.2f} mm")
        if verified is not None:
            t,xyz=data["at4"]["region_world"]
        ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        if len(ds) and np.all(np.diff(t)>0):
            speed=ds/np.diff(t)
            stage="AT4" if verified is not None else "Candidate"
            lines.append(f"{stage} world TCP min / average / max {speed.min():.2f} / {ds.sum()/np.ptp(t):.2f} / {speed.max():.2f} mm/s")
        for key in ("robot_collision","robot_intervals","gun_collision","gun_intervals"):
            idx=report.get(key,[])
            if key=="gun_collision":idx=np.flatnonzero(idx)
            for j in idx[:10]:
                if j<0 or j>=len(path["world_mm"])-int(key.endswith("intervals")):continue
                p=path["world_mm"][j]
                if key.endswith("intervals"):
                    p=(p+path["world_mm"][j+1])/2
                lines.append(f"{key} #{j} · world mm {np.round(p,2)}")
    for message in (data.get("reason"),data.get("trajectory_error"),report.get("scene"),
                    report.get("collision_cause"),report.get("error"),report.get("replay_error"),
                    a.get("last_rejection")):
        if message:lines.append(str(message))
    return "\n".join(lines)


def reverse_bores(routes):
    result=[]
    for g in reversed(routes):
        ring=np.flatnonzero(np.asarray(g["phases"])=="ring")
        alt=dict(g)
        for name in ("nozzle_mm","quat_xyzw","direction"):
            alt[name]=np.array(g[name],copy=True)
            alt[name][ring]=alt[name][ring[::-1]]
        result.append(alt)
    return result
