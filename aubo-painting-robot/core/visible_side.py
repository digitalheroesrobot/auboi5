"""Camera-scoped side painting: CAD sections, alternating passes and checked turns.

All coordinates are product-local millimetres. This is a geometry proposal,
not robot motion authority; exact guide controls continue through ATX/AT2/AT4.
"""
import math
from collections import defaultdict
import numpy as np


class CameraView:
    def __init__(self, view, vertices, surface):
        if view is None:
            raise ValueError("Side Surface requires the current camera view. Regenerate from the surface selection dialog.")
        self.eye=np.asarray(view["position_mm"],float)
        self.direction=np.array(view["direction"],float)
        self.vertical=np.array(view["vertical"],float)
        self.planes=np.asarray(view.get("planes",[]),float).reshape(-1,4)
        if any(a.shape!=(3,) or not np.isfinite(a).all() for a in (self.eye,self.direction,self.vertical)) or not np.isfinite(self.planes).all():
            raise ValueError("Invalid side-surface camera view.")
        for a in (self.direction,self.vertical):
            if np.linalg.norm(a)<1e-9:raise ValueError("Invalid side-surface camera direction.")
            a/=np.linalg.norm(a)
        self.horizontal=np.cross(self.direction,self.vertical)
        if np.linalg.norm(self.horizontal)<.1:
            raise ValueError("Side Surface: rotate the camera to a side view rather than looking along World Z.")
        self.horizontal/=np.linalg.norm(self.horizontal)
        self.depth=np.cross(self.vertical,self.horizontal)
        self.parallel=bool(view["parallel"])
        self.ray_length=float(np.linalg.norm(np.ptp(vertices,axis=0)))+1.
        self.surface=surface

    def mask(self, points, normals, cancel):
        p=np.asarray(points,float);n=np.asarray(normals,float)
        if not len(p):return np.zeros(0,bool)
        toward=np.broadcast_to(-self.direction,p.shape) if self.parallel else self.eye-p
        dot=np.einsum("ij,ij->i",toward,n)
        valid=(dot>1e-7*np.linalg.norm(toward,axis=1))
        if not self.parallel:valid&=((p-self.eye)@self.direction>0)
        if len(self.planes):valid&=np.all(p@self.planes[:,:3].T+self.planes[:,3]>=-1e-6,axis=1)
        for k,i in enumerate(np.flatnonzero(valid)):
            if k%128==0:cancel()
            origin=p[i]-self.ray_length*self.direction if self.parallel else self.eye
            valid[i]=self.surface.clear_to_plane(origin,p[i])
        return valid

    def point(self,p,n,cancel):
        return bool(self.mask(np.asarray(p)[None],np.asarray(n)[None],cancel)[0])


def _sections(tri,ids,axis,level,tol,cancel):
    """Intersect real CAD triangles with a plane; keep exact shared vertices."""
    from core.standard_waypoints import _chains
    values=tri[ids]@axis-level
    segments=[]
    for j in np.flatnonzero((values.min(axis=1)<=tol)&(values.max(axis=1)>=-tol)):
        cancel()
        face=int(ids[j]); t=tri[face]; q=values[j]; hits=[]
        if np.max(abs(q))<=tol:continue # coplanar triangles do not define a line
        for k in range(3):
            l=(k+1)%3
            if abs(q[k])<=tol:hits.append(t[k])
            if q[k]*q[l]<-tol**2:hits.append(t[k]+q[k]/(q[k]-q[l])*(t[l]-t[k]))
        unique=[]
        for p in hits:
            if not any(np.linalg.norm(p-r)<=tol for r in unique):unique.append(p)
        if len(unique)==2:segments.append((*unique,face))
    return list(_chains(segments,8*tol))


def _sample(chain,step):
    nodes=[]
    for a,b,face in chain:
        count=max(1,int(math.ceil(np.linalg.norm(b-a)/step)))
        for k in range(count+1):nodes.append((a+(b-a)*k/count,face))
    return nodes


def _runs(nodes,view,normals,cancel):
    if not nodes:return []
    pts=np.asarray([p for p,i in nodes]); fi=np.asarray([i for p,i in nodes])
    mask=view.mask(pts,normals[fi],cancel)
    runs=[];cur=[]
    for node,ok in zip(nodes,mask):
        if ok:cur.append(node)
        else:
            if len(cur)>1 and np.linalg.norm(cur[-1][0]-cur[0][0])>1e-6:runs.append(cur)
            cur=[]
    if len(cur)>1 and np.linalg.norm(cur[-1][0]-cur[0][0])>1e-6:runs.append(cur)
    return runs


def _between(chain,a,b,tol):
    """Extract the exact chain between two points on a mesh section."""
    lengths=np.array([np.linalg.norm(y-x) for x,y,_ in chain])
    cum=np.r_[0.,np.cumsum(lengths)]
    def locate(p):
        best=None
        for i,(x,y,face) in enumerate(chain):
            if lengths[i]<tol:continue
            t=np.clip((p-x)@(y-x)/lengths[i]**2,0,1)
            err=np.linalg.norm(x+t*(y-x)-p)
            if best is None or err<best[0]:best=(err,cum[i]+t*lengths[i])
        return best
    aa,bb=locate(a),locate(b)
    if aa is None or bb is None or max(aa[0],bb[0])>tol:return None
    lo,hi=sorted((aa[1],bb[1]))
    out=[]
    for i,(x,y,face) in enumerate(chain):
        l=max(lo,cum[i]);r=min(hi,cum[i+1])
        if r-l<=1e-9 or lengths[i]<1e-12:continue
        out.append((x+(y-x)*(l-cum[i])/lengths[i],x+(y-x)*(r-cum[i])/lengths[i],face))
    if aa[1]>bb[1]:out=[(y,x,f) for x,y,f in reversed(out)]
    if out:
        out[0]=(a,out[0][1],out[0][2]);out[-1]=(out[-1][0],b,out[-1][2])
    return out


def _turn(a,b,tri,ids,view,normals,step,tol,cancel):
    """A turn follows a real CAD section, never a shortcut through free space."""
    if np.linalg.norm(a[0]-b[0])<=tol:return [a,b]
    axis=np.cross(b[0]-a[0],view.depth)
    if np.linalg.norm(axis)<tol:return None
    axis/=np.linalg.norm(axis)
    candidates=[]
    for chain in _sections(tri,ids,axis,float(a[0]@axis),tol,cancel):
        cut=_between(chain,a[0],b[0],max(1e-4,20*tol))
        if not cut:continue
        nodes=[a,*_sample(cut,step),b]
        if len(_runs(nodes,view,normals,cancel))==1 and all(view.mask(
                np.asarray([p for p,_ in nodes]),normals[[f for _,f in nodes]],cancel)):
            candidates.append((sum(np.linalg.norm(y-x) for x,y,_ in cut),nodes))
    return min(candidates,key=lambda x:x[0])[1] if candidates else None


class SurfaceLinks:
    """Fallback CAD graph for concave outlines/holes where a planar turn fails."""
    def __init__(self,tri,ids,view,normals,tol,cancel):
        self.tri,self.view,self.normals,self.cancel=tri,view,normals,cancel
        self.adj=defaultdict(list);edges=defaultdict(list)
        for i in ids:
            cancel()
            for a,b in ((0,1),(1,2),(2,0)):
                x,y=tri[i,a],tri[i,b]
                key=tuple(sorted((tuple(np.rint(x/(tol*8)).astype(np.int64)),tuple(np.rint(y/(tol*8)).astype(np.int64)))))
                edges[key].append((int(i),x,y))
        for cells in edges.values():
            if len(cells)!=2:continue
            (a,x,y),(b,_,_)=cells
            for t in (.5,.25,.75):
                q=x+(y-x)*t
                if view.point(q,normals[a],cancel) and view.point(q,normals[b],cancel):
                    self.adj[a].append((b,q));self.adj[b].append((a,q));break

    def connect(self,a,b,step):
        import heapq
        start,end=int(a[1]),int(b[1]);target=b[0]
        # Dijkstra over actual shared edges. The additional cost on deviation
        # in World Z favors a short turn around, not another full paint pass.
        queue=[(0.,start)];dist={start:0.};prev={};entry={start:a[0]}
        expanded=0
        while queue:
            self.cancel()
            expanded+=1
            if expanded>1500:return None
            cost,i=heapq.heappop(queue)
            if cost!=dist[i]:continue
            if i==end:break
            for j,q in self.adj[i]:
                x=entry[i]
                nodes=_sample([(x,q,i)],step)
                if not all(self.view.mask(np.asarray([p for p,_ in nodes]),
                         self.normals[[f for _,f in nodes]],self.cancel)):continue
                value=cost+np.linalg.norm(q-x)+.3*abs((q-x)@self.view.vertical)
                if value<dist.get(j,float("inf")):
                    dist[j]=value;entry[j]=q;prev[j]=i;heapq.heappush(queue,(value,j))
        if end not in dist:return None
        cells=[end]
        while cells[-1]!=start:cells.append(prev[cells[-1]])
        cells.reverse()
        sections=[]
        for i,j in zip(cells,cells[1:]):sections.append((entry[i],entry[j],i))
        sections.append((entry[end],target,end))
        nodes=[a,*_sample(sections,step),b]
        if all(self.view.mask(np.asarray([p for p,_ in nodes]),self.normals[[i for _,i in nodes]],self.cancel)):
            return nodes
        return None


def _preview_fragments(tracks,tri,labels,normals,component,view,surface,profile,step,cancel):
    """Retain only checked vertical pieces for diagnosis; never join unchecked gaps."""
    parts=[];d=float(profile["standoff_mm"])
    def check(nodes,depth=0):
        if len(nodes)<2 or np.linalg.norm(nodes[-1][0]-nodes[0][0])<1e-5:return
        g,_=_guide(nodes,["stroke_1"]*len(nodes),tri,labels,normals,component,view,surface,profile,step,cancel)
        if g is not None:parts.append(g);return
        if len(nodes)>3 and depth<8:
            mid=len(nodes)//2;check(nodes[:mid+1],depth+1);check(nodes[mid:],depth+1)
    for i,track in enumerate(tracks):
        run=[]
        for p,face in track if i%2==0 else track[::-1]:
            cancel();n=normals[face];nozzle=p+(d+.05)*n
            _,_,gap=surface.closest_point(nozzle)
            if gap>=d-1e-6 and not surface.collides(nozzle,-n) and surface.visible(nozzle,p[None])[0]:
                run.append((p,face))
            else:
                check(run);run=[]
        check(run)
    if not parts:return None
    route=dict(parts[0]);offset=0;indices=[];breaks=[];phases=[]
    keys=("nozzle_mm","direction","quat_xyzw","spray_on","impact_mm","impact_faces")
    for i,g in enumerate(parts):
        breaks.append(offset);indices.extend((g["control_indices"]+offset).tolist())
        phases.extend([f"stroke_{i+1}"]*len(g["nozzle_mm"]));offset+=len(g["nozzle_mm"])
    for key in keys:route[key]=np.concatenate([g[key] for g in parts])
    route.update(control_indices=np.asarray(indices,int),break_before=np.asarray(breaks,int),phases=phases,
                 vertical_strokes=len(parts),shared_transitions=[],gun_samples=sum(g["gun_samples"] for g in parts),
                 continuous=False,preview_only=True)
    return route


def _guide(nodes,phases,tri,labels,normals,selected,view,surface,profile,step,cancel):
    """Offset exact surface points, including bisector arcs at real shared edges."""
    from core.standard_special_patterns import Guide,_interpolate_checks
    d=float(profile["standoff_mm"])
    # Small offset protects the nominal minimum against chord interpolation.
    offset=d+.05
    cone=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    g=Guide("visible_side",min(selected),selected)
    impact=[];face_ids=[];shared=[];last=None;dist=0.
    def append(p,face,n,phase,control=False):
        nonlocal dist
        cancel()
        nozzle=p+offset*n
        if g.xyz and np.linalg.norm(nozzle-g.xyz[-1])<1e-8 and n@(-g.directions[-1])>1-1e-10:
            if control:g.controls.append(len(g.xyz)-1)
            return True
        if not view.point(p,normals[face],cancel):return False
        _,_,gap=surface.closest_point(nozzle)
        if gap<d-1e-6 or surface.collides(nozzle,-n) or not surface.visible(nozzle,np.asarray([p]))[0]:return False
        if g.xyz:dist+=np.linalg.norm(nozzle-g.xyz[-1])
        control=control or not g.xyz or dist>=max(15.,3*step)
        if control:dist=0.
        g.add(nozzle,-n,True,phase,control)
        impact.append(np.asarray(p,float));face_ids.append(int(face))
        return True
    def dual(p,fa,fb,n):
        nozzle=p+offset*n
        for f in (fa,fb):
            # Aim a small distance inside each adjacent real triangle, not at
            # the abstract shared edge alone. Both must be visible and in cone.
            toward=tri[f].mean(axis=0)-p
            length=np.linalg.norm(toward)
            if length<1e-8:return False
            q=p+toward*min(.4, min(5.,d*.1)/length)
            delta=q-nozzle;axial=float(delta@(-n))
            if axial<=0 or np.linalg.norm(delta+axial*n)>axial*cone+1e-8:return False
            if not view.point(q,normals[f],cancel) or not surface.visible(nozzle,np.asarray([q]))[0]:return False
        return True
    for (p,face),phase in zip(nodes,phases):
        n=normals[face]
        if last is not None:
            old,of=last; prev=normals[of]
            angle=math.acos(float(np.clip(prev@n,-1,1)))
            if angle>math.radians(.1):
                # Only a common geometric point permits an orientation-only
                # corner turn. Never interpolate blindly between disjoint faces.
                if np.linalg.norm(p-old)>1e-4:return None,"non-shared surface transition"
                if angle>=math.pi-1e-6:return None,"opposing surface directions"
                count=max(2,int(math.ceil(offset*angle/min(step,2.))),int(math.ceil(math.degrees(angle)/2.)))
                if count%2:count+=1
                for k in range(1,count+1):
                    t=k/count
                    q=(math.sin((1-t)*angle)*prev+math.sin(t*angle)*n)/math.sin(angle)
                    cross_patch=labels[of]!=labels[face]
                    if k==count//2 and cross_patch and angle>math.radians(5):
                        if not dual(p,of,face,q):return None,"shared edge lacks dual visible spray footprint"
                        shared.append(dict(point_mm=p.tolist(),surface_ids=[int(labels[of]),int(labels[face])],
                                           tilt_deg=math.degrees(angle)/2))
                    if not append(p,face,q,"shared" if cross_patch else phase,k==count//2 or k==count):
                        return None,"corner gun/standoff/visibility"
            elif not append(p,face,n,phase,labels[of]!=labels[face]):
                return None,"gun/standoff/visibility"
        elif not append(p,face,n,phase,True):return None,"gun/standoff/visibility"
        last=p,face
    if len(g.xyz)<2:return None,"fewer than two checked waypoints"
    route=g.result(impact_mm=np.asarray(impact),impact_faces=np.asarray(face_ids),shared_transitions=shared,
                   continuous=True,vertical_strokes=sum(phase.startswith("stroke") and (i==0 or phases[i-1]!=phase)
                                        for i,phase in enumerate(phases)),gun_checked=True)
    # Validate between every knot. A nozzle ray must still reach a selected,
    # camera-visible surface at the configured distance; no hidden connector.
    def check(p,a):
        _,_,gap=surface.closest_point(p)
        if gap<d-1e-6:return False
        hit=surface.first_hit(p,p+(offset+.15)*a)
        return (hit is not None and view.target_faces[int(hit[1])] and int(labels[int(hit[1])]) in selected
                and view.point(hit[0],normals[int(hit[1])],cancel))
    ok,num=_interpolate_checks(route,surface,type("Cancel",(),{"is_set":lambda self:(cancel() or False)})(),
                               spatial=min(step,1.),angle_deg=1.,spray_check=check)
    if not ok:return None,"interpolated gun/standoff/visible target"
    route["gun_samples"]=num
    return route,None


def design(vertices,faces,labels,allowed,selected,groups,profile,spacing,view_config,surface,event,progress):
    """Return exact guides for connected selected *visible* side regions only."""
    from core.fast_paint_coverage import _triangle_samples
    from core.standard_waypoints import progress_event
    v=np.asarray(vertices,float);f=np.asarray(faces,int);labels=np.asarray(labels,int)
    tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norms=np.linalg.norm(cross,axis=1);normals=cross/np.maximum(norms[:,None],1e-20)
    def cancel():
        if event.is_set():raise RuntimeError("Side surface generation cancelled.")
    view=CameraView(view_config,v,surface)
    d=float(profile["standoff_mm"]);pitch=2*d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))*(1-float(profile["overlap_percent"])/100)
    step=min(float(spacing),2.5);tol=max(np.linalg.norm(np.ptp(v,axis=0))*1e-9,1e-7)
    original=allowed&np.isin(labels,list(selected))&(norms>0)
    view.target_faces=original
    p,fi,w,*_=_triangle_samples(v,f,original,min(spacing,min(d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2)),pitch/math.sqrt(3.))/2),event,1_000_000)
    visible=view.mask(p,normals[fi],cancel)
    if not visible.any():raise ValueError("Side Surface: no selected CAD surface is visible in the current camera view.")
    vis_faces=np.unique(fi[visible]);visible_patches=set(map(int,labels[vis_faces]))
    # Only link patches at real shared *visible* edges. Never expand selected
    # scope to a neighbor just because the mesh topology is connected.
    _,inverse=np.unique(v,axis=0,return_inverse=True);weld=inverse.reshape(-1)[f]
    edges=defaultdict(list)
    for i in vis_faces:
        for a,b in ((0,1),(1,2),(2,0)):edges[tuple(sorted((weld[i,a],weld[i,b])))].append(int(i))
    adjacency=defaultdict(set)
    for cells in edges.values():
        if len(cells)!=2:continue
        a,b=cells;pa,pb=int(labels[a]),int(labels[b])
        if pa==pb:continue
        common=np.intersect1d(weld[a],weld[b])
        q=v[f[a][np.isin(weld[a],common)]].mean(axis=0)
        if view.point(q,normals[a],cancel) and view.point(q,normals[b],cancel):
            adjacency[pa].add(pb);adjacency[pb].add(pa)
    components=[];remaining=set(visible_patches)
    while remaining:
        root=min(remaining);todo=[root];component={root};remaining.remove(root)
        while todo:
            for q in adjacency[todo.pop()]&remaining:
                component.add(q);remaining.remove(q);todo.append(q)
        components.append(component)
    routes=[]
    for component in components:
        ids=vis_faces[np.isin(labels[vis_faces],list(component))]
        samples=p[visible&np.isin(labels[fi],list(component))]
        lo,hi=float((samples@view.horizontal).min()),float((samples@view.horizontal).max())
        if hi-lo<tol:raise ValueError("Visible side region has no horizontal extent.")
        best=None;last_reason="no visible vertical strokes";fallback_tracks=[];links=None
        # Try progressively finer pass spacing. At a curved silhouette the
        # projected span compresses, so use dense outer alternatives.
        for scale in (1.,.65,.4):
            count=max(1,int(math.ceil((hi-lo)/(pitch*scale))))
            if count>1000:raise ValueError("Visible side pass budget exceeded.")
            levels=lo+(np.arange(count)+.5)*(hi-lo)/count
            tracks=[]
            for x in levels:
                cancel()
                runs=[]
                for chain in _sections(tri,ids,view.horizontal,float(x),tol,cancel):
                    for run in _runs(_sample(chain,step),view,normals,cancel):
                        if run[-1][0]@view.vertical<run[0][0]@view.vertical:run=run[::-1]
                        if np.ptp(np.asarray([q for q,_ in run])@view.vertical)>tol:runs.append(run)
                # Do not bridge hidden gaps in a vertical slice.
                runs.sort(key=lambda r:float(r[0][0]@view.vertical))
                tracks.extend(runs)
            if not tracks:continue
            fallback_tracks=tracks
            # Alternate direction in a single continuous serpentine. Try
            # both starting ends and horizontal order, retain only exact CAD turns.
            for order in (tracks,tracks[::-1]):
                for start_up in (True,False):
                    nodes=[];phases=[];failed=False
                    for i,track in enumerate(order):
                        run=track if (i%2==0)==start_up else track[::-1]
                        if nodes:
                            turn=_turn(nodes[-1],run[0],tri,ids,view,normals,step,tol,cancel)
                            if turn is None:
                                if links is None:links=SurfaceLinks(tri,ids,view,normals,tol,cancel)
                                turn=links.connect(nodes[-1],run[0],step)
                            if turn is None:failed=True;last_reason="no camera-visible CAD turn between vertical strokes";break
                            nodes.extend(turn);phases.extend(["turn"]*len(turn))
                        nodes.extend(run);phases.extend([f"stroke_{i+1}"]*len(run))
                    if failed:continue
                    route,reason=_guide(nodes,phases,tri,labels,normals,component,view,surface,profile,step,cancel)
                    if route is None:last_reason=reason;continue
                    from scipy.spatial import cKDTree
                    from core.fast_paint_coverage import cone_hit_indices
                    # Measure coverage on exactly the same camera-visible
                    # surface quadrature; never credit the occluded back side.
                    mask=visible&np.isin(labels[fi],list(component));pts=p[mask];fids=fi[mask]
                    covered=np.zeros(len(pts),bool);tree=cKDTree(pts)
                    tangent=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
                    axial=d*math.sqrt(1+tangent*tangent)*1.15
                    for nozzle,axis in zip(route["nozzle_mm"],route["direction"]):
                        hit=cone_hit_indices(nozzle,axis,pts,fids,normals,tree,covered,tangent,axial,
                            axial*math.sqrt(1+tangent*tangent),surface,cancel)
                        covered[hit]=True
                        if covered.all():break
                    score=float(w[mask][covered].sum())
                    if best is None or score>best[0]+1e-9:best=(score,route)
                    if covered.all():break
                if best is not None and best[0]>=float(w[visible&np.isin(labels[fi],list(component))].sum())-1e-8:break
            if best is not None and best[0]>=float(w[visible&np.isin(labels[fi],list(component))].sum())-1e-8:break
        if best is None:
            route=_preview_fragments(fallback_tracks,tri,labels,normals,component,view,surface,profile,step,cancel)
            if route is None:raise ValueError(f"Visible Side Surface {sorted(component)}: {last_reason}; no feasible vertical guide. Change view or select a smaller visible region.")
            route["generation_warning"]=last_reason+"; disconnected checked fragments only, no executable path."
        else:route=best[1]
        route["visible_face_ids"]=vis_faces[np.isin(labels[vis_faces],list(component))]
        scope=visible&np.isin(labels[fi],list(component))
        route["_visible_witnesses"]=(p[scope],fi[scope],w[scope])
        route["camera_scope"]=True
        gid=groups[min(component)]
        for q in component:groups[q]=gid
        routes.append(route)
        progress_event(progress,"geometry",f"Visible Side Surface {sorted(component)}: {route['vertical_strokes']} vertical passes, {len(route['shared_transitions'])} checked shared-edge transitions.")
    return routes,visible_patches,view
