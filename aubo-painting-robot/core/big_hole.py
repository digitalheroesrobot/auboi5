"""One selected, connected cavity interior in product millimetres."""
from collections import defaultdict
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from core.standard_waypoints import _chains
from core.standard_special_patterns import Guide, _mesh_geometry
from core.fast_paint_coverage import VTKSurface, _triangle_samples


def unit(a):
    length=np.linalg.norm(a,axis=-1,keepdims=True)
    if not np.isfinite(length).all() or np.any(length<1e-10):
        raise ValueError("Ambiguous cavity direction")
    return a/length


def review_gap(v,f,selected,allowed,labels,pairs,initial,stop,reason):
    """Suggest whole selectable CAD patches. A suggestion is never a motion job."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    parts=[np.flatnonzero(selected & (initial==k)) for k in np.unique(initial[selected])]
    groups=[np.unique(labels[ids]).tolist() for ids in parts]
    info=dict(parts=parts,part_labels=groups,reason=reason,added_faces=np.array([],int),added_patches=[])
    # A UI selection always includes every triangle carrying that surface ID.
    excluded=np.unique(labels[~allowed])
    eligible=(labels>=0)&~np.isin(labels,excluded)
    a,b=pairs.T
    keep=eligible[a]&eligible[b]
    a,b=a[keep],b[keep]
    centers=v[f].mean(1)
    weights=np.maximum(1e-9,np.linalg.norm(centers[a]-centers[b],axis=1))
    graph=coo_matrix((weights,(a,b)),shape=(len(f),len(f))).tocsr()
    reached=np.zeros(len(f),bool)
    reached[parts[0]]=True
    while np.any(selected & ~reached):
        stop()
        dist,prev,_=dijkstra(graph,directed=False,indices=np.flatnonzero(reached),
                             min_only=True,return_predecessors=True)
        targets=np.flatnonzero(selected & ~reached)
        end=targets[np.argmin(dist[targets])]
        if not np.isfinite(dist[end]):
            return info
        part=initial[end]
        while not reached[end]:
            reached[end]=True
            end=prev[end]
            if end<0:raise ValueError("Invalid CAD predecessor")
        reached[initial==part]=True
    extra=np.unique(labels[reached & ~selected])
    if len(extra):
        info.update(added_faces=np.flatnonzero(np.isin(labels,extra)),added_patches=extra.tolist(),
                    reason="Review the orange connector surfaces. No change has been applied.")
    return info


def connect_selection(v,f,selected,allowed,labels,stop,*,review=None):
    """Find enclosed CAD bands between selected patches. Never stitch across air."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _,index=np.unique(v[f].reshape(-1,3),axis=0,return_inverse=True)
    edges=defaultdict(list)
    for i,row in enumerate(index.reshape(-1,3)):
        if i%2048==0:stop()
        for a,b in zip(row,(row[1],row[2],row[0])):
            edges[min(a,b),max(a,b)].append(i)
    pairs=np.array([faces for faces in edges.values() if len(faces)==2],int).reshape(-1,2)
    a,b=pairs.T
    def components(mask):
        keep=mask[a]==mask[b]
        matrix=coo_matrix((np.ones(keep.sum()),(a[keep],b[keep])),shape=(len(f),len(f)))
        return connected_components(matrix,directed=False,return_labels=True)[1]
    mask=selected.copy()
    initial=components(mask)
    if len(np.unique(initial[mask]))==1:return mask
    def unresolved(message):
        if review is None:raise ValueError(message)
        review.update(review_gap(v,f,selected,allowed,labels,pairs,initial,stop,message))
        return selected
    exposed={initial[i] for uses in edges.values() if len(uses)!=2 for i in uses}
    neighbours=defaultdict(set)
    for i,j in pairs[mask[a]!=mask[b]]:
        if mask[i]:i,j=j,i
        neighbours[initial[i]].add(initial[j])
    points=v[f[mask]].reshape(-1,3)
    center=points.mean(0)
    _,_,basis=np.linalg.svd(points-center,full_matrices=False)
    limits=(points-center)@basis.T
    span=np.ptp(limits,axis=0)
    # Exclude the exterior shell and unrelated islands. Ambiguous alternatives
    # are never chosen by size or proximity alone.
    bands=[]
    missing=set()
    for part,adjacent in neighbours.items():
        if len(adjacent)<2 or part in exposed:continue
        band=initial==part
        xyz=(v[f[band]].reshape(-1,3)-center)@basis.T
        if np.any(xyz<limits.min(0)-.05*span-1e-6) or np.any(xyz>limits.max(0)+.05*span+1e-6):
            continue
        if not allowed[band].all():
            missing.update(labels[band & ~allowed].tolist())
            continue
        bands.append((band,adjacent))
    for band,adjacent in bands:
        if any(len(adjacent & other)>1 for _,other in bands if other is not adjacent):
            return unresolved("Ambiguous cavity gap. Select the connecting surfaces explicitly.")
        mask|=band
    if len(np.unique(components(mask)[mask]))!=1:
        detail=f" Unapproved gap patches {sorted(missing)[:20]}." if missing else ""
        return unresolved(f"{len(np.unique(initial[selected]))} separate patches. Select the throat between the front rim and inner walls, or deselect the exterior rim."+detail)
    return mask


def inspect(v,f,mask,view,profile):
    """Weld STL seams and consistently wind the selected interior toward its mouth."""
    ids=np.flatnonzero(mask)
    if not len(ids):raise ValueError("Select the cavity walls and bottom")
    vertices,index=np.unique(v[f[ids]].reshape(-1,3),axis=0,return_inverse=True)
    edges=defaultdict(list)
    for i,row in zip(ids,index.reshape(-1,3)):
        for a,b in zip(row,np.roll(row,-1)):
            edges[min(a,b),max(a,b)].append((i,1 if a<b else -1))
    boundary=[]
    adj=defaultdict(list)
    for (a,b),uses in edges.items():
        if len(uses)==1:
            boundary.append((vertices[a],vertices[b],uses[0][0]))
        elif len(uses)==2:
            (i,s),(j,t)=uses
            adj[i].append((j,-s*t))
            adj[j].append((i,-s*t))
        else:raise ValueError("Non-manifold cavity edge")
    sign=np.zeros(len(f))
    sign[ids[0]]=1
    stack=[ids[0]]
    while stack:
        i=stack.pop()
        for j,k in adj[i]:
            if not sign[j]:
                sign[j]=sign[i]*k
                stack.append(j)
            elif sign[j]!=sign[i]*k:raise ValueError("Inconsistent cavity topology")
    if not sign[ids].all():raise ValueError("Cavity patches have no shared CAD edge after throat inspection")
    loops=list(_chains(boundary,1e-6))
    if not loops or any(np.linalg.norm(c[0][0]-c[-1][1])>1e-6 for c in loops):
        raise ValueError("No closed cavity entrance")
    rim=min(loops,key=lambda c:np.mean([a@view["direction"] for a,b,_ in c]))
    ring=np.array([a for a,b,i in rim])
    center=ring.mean(0)
    _,_,basis=np.linalg.svd(ring-center,full_matrices=False)
    axis=basis[-1].copy()
    if axis@view["direction"]<0:axis=-axis
    depth=(vertices-center)@axis
    width=float(np.ptp(ring@basis[:2].T,axis=0).min())
    cross,n=_mesh_geometry(v,f)
    if np.any(n[ids]<1e-10):raise ValueError("Degenerate cavity triangle")
    normals=sign[:,None]*cross/np.maximum(n[:,None],1e-12)
    if (normals[ids].T@n[ids])@axis>0:normals*=-1
    alignment=-normals@axis
    bottom=mask & (alignment>.65) & (((v[f].mean(1)-center)@axis)>depth.max()*.2)
    wall=mask & ~bottom
    radius=np.linalg.norm((ring-center)@basis[:2].T,axis=1)
    bends=[1-normals[i]@normals[j] for i in ids for j,_ in adj[i] if wall[i] and wall[j]]
    clearance=width-float(profile["gun_body_diameter_mm"])
    conventional=("deep hole" if np.ptp(depth)>width else "small hole")
    ported=(len(loops)>1 and wall.any() and (bottom.any() or np.std(radius)>.03*radius.mean())
            and depth.max()>0 and depth.min()>=-.15*depth.max()
            and all(np.mean([(a-center)@axis for a,b,i in loop])>.1*depth.max()
                    for loop in loops if loop is not rim))
    if ported and clearance>0 and np.ptp(depth)>1e-6:
        kind="ported cavity"
    elif len(loops)!=1 or not bottom.any() or clearance<2*profile["standoff_mm"]:
        kind=conventional if len(loops)<=2 and np.std(radius)<.1*radius.mean() else "unsupported opening"
    elif (depth.min() < -.15*depth.max() or not wall.any() or
          np.average(alignment[wall],weights=n[wall])>.6):
        kind="unsupported opening"
    else:
        varied=(np.ptp(radius)>.08*radius.mean() or np.ptp((v[f[bottom]].mean(1)-center)@axis)>.1*depth.max() or np.std(alignment[wall])>.1
                or np.min(alignment[bottom])<.99 or max(bends,default=0)>.15)
        kind="irregular blind cavity" if varied else "large blind cavity"
    seam=np.array([vertices[node] for (a,b),uses in edges.items()
                   if len(uses)==2 and bottom[uses[0][0]]!=bottom[uses[1][0]]
                   for node in (a,b)])
    return dict(seam=seam,kind=kind,rim=rim,axis=axis,center=center,basis=basis,normals=normals,
                wall=wall,bottom=bottom,depth=float(depth.max()),clearance_mm=clearance)


def sections(v,f,mask,axis,pitch,stop,*,rim=False,field=None):
    ids=np.flatnonzero(mask)
    tri=v[f[ids]]
    z=tri@axis if field is None else field[f[ids]]
    # Tighten spacing where a slice projects obliquely onto the mesh.
    normals=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    scale=np.sqrt(np.maximum(0.,1-(normals@axis)**2))
    count=max(1,int(np.ceil(np.ptp(z)/(pitch*max(.2,scale.min())))))
    if count>30000:raise ValueError("Cavity exceeds F6 sampling budget")
    for row in range(count):
        stop()
        level=z.min()+(row+1 if rim else row+.5)*np.ptp(z)/(count+.5 if rim else count)
        lines=[]
        for k in np.flatnonzero((z.min(1)<=level)&(z.max(1)>level)):
            p=tri[k]
            d=z[k]-level
            hits=[p[i]+d[i]/(d[i]-d[j])*(p[j]-p[i]) for i,j in ((0,1),(1,2),(2,0))
                  if (d[i]>0)!=(d[j]>0)]
            if len(hits)==2:lines.append((*hits,ids[k]))
        yield list(_chains(lines,1e-6))


def surface_linker(v,f,mask):
    """Route transfers along shared edges of actual selected triangles around ports."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    ids=np.flatnonzero(mask)
    vertices,index=np.unique(v[f[ids]].reshape(-1,3),axis=0,return_inverse=True)
    centers=v[f].mean(1)
    owner={}
    crossings={}
    for i,row in zip(ids,index.reshape(-1,3)):
        for a,b in zip(row,np.roll(row,1)):
            edge=min(a,b),max(a,b)
            if edge in owner:
                j=owner[edge]
                crossings[i,j]=crossings[j,i]=(vertices[a]+vertices[b])/2
            owner[edge]=i
    a,b=np.array(list(crossings)).T
    cost=np.linalg.norm(centers[a]-centers[b],axis=1)
    graph=coo_matrix((cost,(a,b)),shape=(len(f),len(f))).tocsr()
    def link(start,end):
        if start==end:return []
        _,pred=dijkstra(graph,indices=start,return_predecessors=True)
        path=[]
        while end!=start:
            prev=pred[end]
            if prev<0:raise ValueError("No mesh route around cavity port")
            path.append((crossings[prev,end],prev))
            end=prev
        return path[::-1]
    return link


def guide(v,f,g,surface,d,pitch,spacing,stop,tilt=1.25):
    """Depth contours (including open patches) then a bottom raster."""
    if not g["kind"].endswith("cavity"):
        raise ValueError(g["kind"]+" · use Hole for conventional bores or select one complete blind interior")
    axis=g["axis"]
    step=min(spacing,pitch/4,2.)
    points=[]
    def append(chain,trim=0.):
        begin=len(points)
        for a,b,i in chain:
            count=max(1,int(np.ceil(np.linalg.norm(b-a)/step)))
            if count+len(points)>30000:raise ValueError("Cavity exceeds F6 guide budget")
            points.extend((p,i) for p in np.linspace(a,b,count,endpoint=False))
        points.append((b,i))
        if trim:
            # Leave room for the spray-on U-turn inside the bottom boundary.
            a=points[begin][0]
            b=points[-1][0]
            if np.linalg.norm(b-a)>3*trim:
                inner=[pair for pair in points[begin:] if min(np.linalg.norm(pair[0]-a),np.linalg.norm(pair[0]-b))>=trim]
                if len(inner)>1:points[begin:]=inner
    rim=g["rim"]
    # Start on a straight section, away from corners with multiple exposures.
    k=min(range(len(rim)),key=lambda i:np.linalg.norm(g["normals"][rim[i-1][2]]-g["normals"][rim[(i+1)%len(rim)][2]]))
    append(rim[k:]+rim[:k])
    start=g["center"]-points[0][0]
    across=unit(start-axis*(axis@start))
    along=np.cross(across,axis)
    # At nonuniform depth, cut constant fractions of the distance to
    # the local wall-floor seam so the final contour stays connected.
    seam=np.unique(g["seam"],axis=0)
    if not len(seam) and g["kind"]=="ported cavity":seam=v[f[g["wall"]]].reshape(-1,3)
    if not len(seam):raise ValueError("Missing wall/bottom junction")
    plane=g["basis"][:2].T
    edge_tree=cKDTree(seam@plane)
    _,nearest=edge_tree.query(v@plane)
    local_depth=(seam[nearest]-g["center"])@axis
    field=((v-g["center"])@axis)*local_depth.max()/np.maximum(local_depth,.1*g["depth"])
    for mask,normal in ((g["wall"],axis),(g["bottom"],across)):
        if not mask.any():continue
        contour=mask is g["wall"]
        depth_field=field if contour and g["kind"]!="ported cavity" else None
        for row,chains in enumerate(sections(v,f,mask,normal,pitch,stop,rim=contour,field=depth_field)):
            while chains:
                last=points[-1][0]
                def proximity(c):
                    return min(np.linalg.norm(last-c[0][0]),np.linalg.norm(last-c[-1][1]))
                chain=chains.pop(min(range(len(chains)),key=lambda i:proximity(chains[i])))
                if np.linalg.norm(chain[0][0]-chain[-1][1])<1e-6:
                    k=np.argmin([np.linalg.norm(a-last) for a,b,i in chain])
                    chain=chain[k:]+chain[:k]
                elif (chain[-1][1]-chain[0][0])@along*(-1)**row<0:
                    chain=[(b,a,i) for a,b,i in reversed(chain)]
                append(chain,.30*pitch if mask is g["bottom"] else 0.)
    # Interpolate every connector, including wall-to-bottom. Reproject onto
    # the actual interior and smooth aim before applying the TCP offset.
    targets=[]
    link=surface_linker(v,f,g["wall"]|g["bottom"]) if g["kind"]=="ported cavity" else None
    for p,i in points:
        if targets:
            a=targets[-1][0]
            gap=np.linalg.norm(p-a)
            if gap<1e-7:continue
            if gap>step*1.01:
                if gap/step+len(targets)>30000:raise ValueError("Excessive cavity transfer")
                if link is not None:
                    stop()
                    for end,face in link(targets[-1][1],i)+[(p,i)]:
                        count=int(np.ceil(np.linalg.norm(end-a)/step))
                        if count+len(targets)>30000:raise ValueError("Cavity connector exceeds F6 budget")
                        targets.extend((q,face) for q in np.linspace(a,end,count+1)[1:])
                        a=end
                    targets[-1]=(p,i)
                    continue
                for q in np.linspace(a,p,int(np.ceil(gap/step))+1)[1:-1]:
                    out=unit(g["normals"][targets[-1][1]]+g["normals"][i]-axis)
                    hit=surface.first_hit(q+d*out,q-d*out)
                    if hit is None:raise ValueError("No visible cavity connector")
                    pos,j=hit
                    if not (g["wall"][j] or g["bottom"][j]):raise ValueError("Connector leaves cavity")
                    targets.append((pos,j))
        targets.append((p,i))
    # Resolve projection discontinuities across sharp wall/floor edges.
    refined=[]
    for p,i in targets:
        if refined:
            a,j=refined[-1]
            if np.linalg.norm(a-p)>1.1*step:
                shared=np.unique(v[f[i]],axis=0)
                shared=np.array([q for q in shared if np.any(np.linalg.norm(v[f[j]]-q,axis=1)<1e-6)])
                if len(shared)==2:
                    b,c=shared
                    corner=b+(c-b)*np.clip(((a+p)/2-b)@(c-b)/((c-b)@(c-b)),0.,1.)
                    for x,y,face in ((a,corner,j),(corner,p,i)):
                        refined.extend((q,face) for q in np.linspace(x,y,int(np.ceil(np.linalg.norm(x-y)/step))+1)[1:-1])
                        if face==j:refined.append((corner,j))
        refined.append((p,i))
    targets=refined
    # Keep edge rays just inside the entrance and steer bottom poses away from walls.
    wall_pts=seam
    tree=cKDTree(wall_pts)
    wall_ids=np.flatnonzero(g["wall"])
    wall_tree=cKDTree(v[f[wall_ids]].mean(1))
    floor_ids=np.flatnonzero(g["bottom"])
    floor_tree=cKDTree(v[f[floor_ids]].mean(1))
    directions=[]
    for k,(p,i) in enumerate(targets):
        normal=g["normals"][i]
        if g["bottom"][i]:
            gap,j=tree.query(p)
            inward=wall_pts[j]-p
            inward-=axis*(axis@inward)
            normal=normal-axis-2.0*max(0,1-gap/(1.2*d))*inward/max(1.,np.linalg.norm(inward))
        else:
            if abs((p-g["center"])@axis)<.01 and abs(normal@axis)<.65:
                edge=p+axis*min(.08*pitch,.03*g["depth"])
                hit=surface.first_hit(edge+normal*d,edge-normal*d)
                if hit is None or not g["wall"][hit[1]]:raise ValueError("Rim ray outside cavity")
                p,i=hit
                normal=g["normals"][i]
            targets[k]=(p,i)
            normal=normal-tilt*axis
            if unit(normal)@g["normals"][i]<.62:
                normal=normal+.4*g["normals"][i]
        if len(floor_ids) and tree.query(p)[0]<.45*d:
            # Aim into the corner along the local wall/floor bisector.
            wall=g["normals"][wall_ids[wall_tree.query(p)[1]]]
            floor=g["normals"][floor_ids[floor_tree.query(p)[1]]]
            normal=unit(normal)*.15+unit(wall+floor)*.85
        directions.append(normal)
    aim=unit(gaussian_filter1d(unit(np.array(directions)),max(1.,d*.1/step),axis=0,mode="nearest"))
    route=Guide("big_hole",1,[1])
    for k,((p,i),out) in enumerate(zip(targets,aim)):
        if k%128==0:stop()
        p=p+1e-4*(v[f[i]].mean(0)-p)
        tcp=p+d*out
        hit=surface.first_hit(tcp,tcp-2*d*out)
        if hit is None or not (g["wall"][hit[1]] or g["bottom"][hit[1]]):
            # Try directions toward the aperture without relaxing incidence,
            # full-mesh visibility or subsequent gun and spline checks.
            normal=g["normals"][i]
            for direction in (unit(g["center"]-p),-axis,normal):
                for fraction in (.25,.5,.75,1.):
                    candidate=(1-fraction)*out+fraction*direction
                    if np.linalg.norm(candidate)<1e-9:continue
                    candidate=unit(candidate)
                    if candidate@normal<.5:continue
                    test=surface.first_hit(p+d*candidate,p-.01*candidate)
                    if test is not None and np.linalg.norm(test[0]-p)<1e-5 and candidate@g["normals"][test[1]]>=.5:
                        hit,out=test,candidate
                        break
                else:continue
                break
            else:
                obstruction="no hit" if hit is None else f"blocked by CAD triangle {hit[1]}"
                raise ValueError(f"Cannot aim at cavity XYZ {p.round(2)} mm · {obstruction}. Check the lip or entry view.")
        tcp=hit[0]+d*out
        if route.xyz and np.linalg.norm(tcp-route.xyz[-1])<1e-8:continue
        route.add(tcp,-out,True,"bottom" if g["bottom"][i] else "wall",True)
    return route.result(locator=surface,distance=d,stop=stop)


def projected_curve(arc,position,orientation,route):
    # Reproject the interpolant too. Rebuild the arc clock for the new TCP.
    from scipy.interpolate import interp1d
    surface=route["locator"]
    d=route["distance"]
    def project(s):
        xyz=position(s)
        for i,(p,a) in enumerate(zip(xyz,orientation(s).as_matrix()[:,:,2])):
            if i%128==0:route["stop"]()
            hit=surface.first_hit(p,p+2*d*a)
            if hit is None or -a@surface.cavity_normals[hit[1]]<.5:
                raise ValueError(f"Cavity ray missed or exceeded 60° incidence at TCP {p.round(2)} mm")
            xyz[i]=hit[0]-d*a
        return xyz
    if arc[-1]>59996:raise ValueError("Cavity exceeds dense F6 sample budget")
    grid=np.unique(np.r_[arc,np.linspace(0,arc[-1],int(np.ceil(arc[-1]))+1)])
    lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(project(grid),axis=0),axis=1))]
    if route.get("offset") and np.any(np.diff(lengths)>2.):
        raise ValueError("Discontinuous Surface Offset projection between selected surfaces")
    keep=np.r_[True,np.diff(lengths)>1e-10]
    clock=interp1d(lengths[keep],grid[keep],bounds_error=True)
    cached={}
    def evaluate(t):
        key=np.asarray(t).tobytes()
        if key not in cached:
            cached.clear()
            cached[key]=project(clock(t))
        return cached[key].copy()
    return lengths[-1],evaluate,lambda t:orientation(clock(t))


def verify_coverage(result,g,surface,profile,xyz,axes,stop):
    """Count separate visits, not adjacent samples during a single pass."""
    points=result["coverage_surface_mm"]
    ids=result["coverage_face_ids"]
    weights=result["coverage_weights_mm2"]
    tree=cKDTree(points)
    tangent=np.tan(np.deg2rad(profile["spray_cone_angle_deg"]/2))
    d=profile["standoff_mm"]
    axial=d*np.hypot(1,tangent)*1.15
    from core.compute_backend import cone_mask,get_backend
    backend=get_backend()
    visits=np.zeros(len(ids),int)
    last=np.full(len(ids),-2)
    seen=np.zeros(len(ids),bool)
    # Conservative exposure proxy: integrate incidence-weighted travel, including
    # occluded portions for the upper bound only. Grazing a cone boundary
    # for a single sample is not equivalent to a complete extra stroke.
    exposure=np.zeros(len(ids))
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    for i,(p,a) in enumerate(zip(xyz,axes)):
        stop()
        candidates=np.asarray(tree.query_ball_point(p,axial*np.hypot(1,tangent)),int)
        if not len(candidates):continue
        delta=points[candidates]-p
        normals=g["normals"][ids[candidates]]
        hit=candidates[cone_mask(delta,normals,a,tangent,axial,backend)
                       & ((normals*delta).sum(1)<=-.5*np.linalg.norm(delta,axis=1))]
        # A new visit needs a new clear ray. Once visible in this contiguous
        # cone interval, no more rays can add a separate visit until it exits.
        incidence=np.sum(unit(p-points[hit])*g["normals"][ids[hit]],axis=1)
        exposure[hit]+=incidence*((ds[i-1] if i else 0)+(ds[i] if i<len(ds) else 0))/2
        seen[hit[last[hit]<i-1]]=False
        last[hit]=i
        pending=hit[~seen[hit]]
        if len(pending):
            visible=pending[surface.visible(p,points[pending])]
            seen[visible]=True
            visits[visible]+=1
    covered=visits>0
    limit=int(np.ceil(1/(1-profile["overlap_percent"]/100)))+2
    excess=exposure>limit*2*d*tangent
    result.update(exposure_mm=exposure,coverage_owner_index=np.where(covered,0,-1),visit_count=visits,
                  sampled_coverage_percent=100*weights[covered].sum()/weights.sum(),
                  excess_samples=int(excess.sum()))
    result["regions"]={}
    for name,region in (("Rim",np.isin(ids,[face for _,_,face in g.get("rim",[])])),
                        ("Wall",g.get("wall",np.zeros(len(g["normals"]),bool))[ids]),
                        ("Bottom",g.get("bottom",np.zeros(len(g["normals"]),bool))[ids]),
                        ("Junction",result.get("junction",np.zeros(len(ids),bool)))):
        if region.any():
            result["regions"][name]=dict(total=int(region.sum()),missed=int((region&~covered).sum()),
                                         high_exposure=int((region&excess).sum()))
    if not covered.all() or result["excess_samples"]:
        raise ValueError(f"Sampled coverage {result['sampled_coverage_percent']:.3f}% · "
                         f"{(~covered).sum()} missed · {result['excess_samples']} high-exposure samples")


def analyse(vertices,faces,labels,allowed,selected,methods,profile,spacing,event,progress,
            *,product,robot_base,vertical_config,robot_name,view,surface_offset=False,cavity_contour=False):
    from core.flange_auto import _inspect,guide_curve,sample
    from core.side_validation import gun_test
    from core.aubo_atx import validate_profile
    def stop():
        if event.is_set():raise RuntimeError("Cavity analysis cancelled")
    stop()
    validate_profile(profile)
    d=float(profile["standoff_mm"])
    angle=float(profile["spray_cone_angle_deg"])
    overlap=float(profile["overlap_percent"])
    requested=vertical_config[1]
    if not (50<=d and 0<angle<180 and 0<=overlap<100 and spacing>0
            and 0<requested<=min(350,vertical_config[2]) and np.isfinite([d,spacing,requested]).all()):
        raise ValueError("Invalid cavity standoff, footprint, overlap or requested speed")
    pitch=2*d*np.tan(np.deg2rad(angle/2))*(1-overlap/100)
    mask=np.isin(labels,list(selected))
    if set(np.unique(labels[mask]))!=set(selected) or not mask.any() or not np.all(allowed[mask]):raise ValueError("Select complete approved interior patches")
    if cavity_contour:
        from core import cavity_contour as contour
        if surface_offset:
            raise ValueError("Choose one Big Hole strategy")
        added=[]
        entrance_label=None
        if len(selected)==1:
            from core.cavity_selection import opening,interior,IncompleteShell
            mouth=opening(vertices,faces,mask,view)
            detected=None
            if mouth is not None:
                entrance_label=int(next(iter(selected)))
                def preview(reason,geometry):
                    route=contour.build(mouth,geometry,spacing,{entrance_label},stop)
                    progress(f"[F6] {reason} · showing entrance guide only")
                    return dict(status="CAVITY_INSPECTION",classification="Entrance preview",
                                preview_only=True,executable=False,attempts=[],motion=vertical_config[0],
                                robot_base=robot_base,robot_name=robot_name,entry_view=view,profile=profile,
                                entrance_label=entrance_label,entrance_center_mm=geometry[0],
                                entrance_ring_mm=mouth["ring"],corner_radius_mm=geometry[3],
                                insertion_mm=contour.INSERTION,contour_insets_mm=[geometry[4]],opening_size_mm=geometry[5],
                                orbit_length_mm=route["planar_orbit"][0],guides=[route["nozzle_mm"]],
                                guide_axes=route["direction"],standoff_mm=d,depth_mm=None,
                                selected_face_ids=np.empty(0,int),coverage_surface_mm=np.empty((0,3)),
                                coverage_face_ids=np.empty(0,int),coverage_weights_mm2=np.empty(0),
                                coverage_owner_index=np.empty(0,int),
                                reason=f"{reason} · interior coverage, clearance and motion unverified")
                try:
                    detected=interior(vertices,faces,mask,allowed,view,stop,mouth=mouth)
                except IncompleteShell as exc:
                    return preview(str(exc),contour.fit_rectangle(mouth,mouth["ring"]-mouth["center"],preview=True))
            if detected is not None:
                mask=detected
                selected=set(np.unique(np.asarray(labels)[mask]).tolist())
                progress(f"[F6] Entrance {entrance_label} · detected {mask.sum()} interior triangles")
        g=inspect(vertices,faces,mask,view,profile)
        if entrance_label is not None and not g["kind"].endswith("blind cavity"):
            fit=contour.fit_rectangle(mouth,mouth["ring"]-mouth["center"],preview=True)
            if fit[4]<contour.INSET:
                return preview("Reduced inset for visualization only",fit)
            if fit[5].min()<=100.:
                return preview("Opening outside Big Hole validation limits",fit)
        geometry=contour.entrance(g)
    elif surface_offset:
        from core.surface_offset import strokes,assemble
        added=[]
        g=dict(kind="Surface Offset",depth=float(np.ptp(vertices[faces[mask]]@unit(np.asarray(view["direction"],float)))))
    else:
        original=mask
        review={}
        mask=connect_selection(vertices,faces,mask,np.asarray(allowed,bool),np.asarray(labels),stop,review=review)
        if review:
            return dict(status="CAVITY_INSPECTION",executable=False,attempts=[],motion=vertical_config[0],
                        robot_base=robot_base,robot_name=robot_name,classification="Selection review",
                        standoff_mm=d,coverage_surface_mm=np.empty((0,3)),coverage_face_ids=np.empty(0,int),
                        coverage_weights_mm2=np.empty(0),coverage_owner_index=np.empty(0,int),guides=[],**review)
        added=np.flatnonzero(mask & ~original)
        if len(added):progress(f"[Big Hole] Included {len(added)} approved throat triangles for inspection")
        g=inspect(vertices,faces,mask,view,profile)
        progress(f"[Big Hole] {g['kind']} · depth {g['depth']:.2f} mm")
        if not g["kind"].endswith("cavity"):
            raise ValueError(g["kind"]+" · use Hole for conventional bores or select all interior walls and bottom")
    surface=VTKSurface(vertices,faces,profile,1.,solid_gun=True)
    if not surface_offset:surface.cavity_normals=g["normals"]
    points,ids,w,_,_=_triangle_samples(vertices,faces,mask,min(5.,pitch/5),event,500000)
    result=dict(status="CAVITY_INSPECTION",executable=False,attempts=[],motion=vertical_config[0],
                robot_base=robot_base,robot_name=robot_name,classification=g["kind"],depth_mm=g["depth"],
                standoff_mm=d,coverage_surface_mm=points,coverage_face_ids=ids,coverage_weights_mm2=w,
                coverage_owner_index=np.full(len(ids),-1),sampled_coverage_percent=0.,guides=[])
    result.update(added_faces=added,added_patches=np.unique(np.asarray(labels)[added]).tolist() if len(added) else [])
    if surface_offset:
        progress("[F6 Surface Offset] Computing 30 mm inward guides on selected surfaces")
        records,missing=strokes(vertices,faces,labels,mask,surface,pitch,spacing,stop)
        g.update(normals=surface.cavity_normals,seam=[])
        result.update(inset_mm=30.,offset_targets=[p for _,p,_,_ in records],
                      offset_labels=[label for label,_,_,_ in records],
                      centerlines=[narrow for _,_,_,narrow in records],
                      guides=[p+d*out for _,p,out,_ in records],
                      missing_guide_faces=sorted(set(missing)),
                      selected_face_ids=np.flatnonzero(mask),selected_face_labels=labels[mask],
                      entry_view=view,profile=profile,requested_speed_mm_s=requested)
        progress(f"[F6 Surface Offset] {len(records)} strokes, {sum(result['centerlines'])} narrow centerlines")
        if not records:
            result["reason"]="No offset or centerline could be projected onto the selected surfaces"
            return result
    result["junction"]=(cKDTree(g["seam"]).query(points)[0]<=pitch/2 if len(g["seam"]) else np.zeros(len(ids),bool))
    def coverage(xyz,axes):
        verify_coverage(result,g,surface,profile,xyz,axes,stop)
    surface.cavity_coverage=coverage
    options=((0,1.),(1,1.)) if surface_offset else ((1.25,1.),(.85,1.),(1.45,.85))
    if cavity_contour:
        options=[(5.,1.)]
        result.update(classification="Cavity Contour",entrance_label=entrance_label,selected_face_ids=np.flatnonzero(mask),
                      selected_face_labels=labels[mask],entry_view=view,profile=profile,
                      requested_speed_mm_s=requested)
    for attempt,(tilt,factor) in enumerate(options):
        stop()
        try:
            if cavity_contour:
                progress("[F6 Cavity Contour] One rounded rectangle at 20 mm insertion")
                route=contour.build(g,geometry,spacing,selected,stop)
                result.update(guides=[route["nozzle_mm"]],contour_insets_mm=[geometry[4]],opening_size_mm=geometry[5],
                              insertion_mm=contour.INSERTION,entrance_center_mm=geometry[0],
                              corner_radius_mm=geometry[3],orbit_length_mm=route["planar_orbit"][0])
            elif surface_offset:
                route=assemble(records,surface,d,stop,reverse=bool(attempt))
            else:
                route=guide(vertices,faces,g,surface,d,pitch*factor,spacing,stop,tilt)
                result["guides"]=[route["nozzle_mm"]]
            result.pop("regions",None)
            result.update(coverage_owner_index=np.full(len(ids),-1),
                          sampled_coverage_percent=0.,excess_samples=0)
            for key in ("exposure_mm","visit_count","reason"):result.pop(key,None)
            curve=guide_curve([route],kind="big_hole")
            _,xyz,frames=sample(curve,np.eye(4),curve[0]/requested)
            candidate=dict(display_mm=xyz,world_quat_xyzw=Rotation.from_matrix(frames).as_quat(),met=True,
                           flange_standoff_mm=d)
            from core.side_validation import clearance
            clearance(candidate,np.eye(4),surface,stop)
            if cavity_contour:
                result["guides"]=[xyz]
                if candidate["too_close"].any() or gun_test(candidate,np.eye(4),surface,stop).any():
                    raise ValueError("20 mm orbit violates gun or CAD clearance")
                if not candidate["met"]:
                    result["distance_or_incidence_failed"]=True
                    try:
                        coverage(xyz,frames[:,:,2])
                    except ValueError as exc:
                        raise ValueError(f"Fixed 20 mm orbit failed standoff or incidence checks · {exc}") from exc
                    raise ValueError("Fixed 20 mm orbit failed standoff or incidence checks")
            else:
                if not candidate["met"]:raise ValueError("Cavity connector failed CAD distance or incidence")
                if gun_test(candidate,np.eye(4),surface,stop).any():raise ValueError("Cavity guide intersects gun")
            coverage(xyz,frames[:,:,2])
            progress("[Big Hole] All sampled targets covered · checking F6 motion")
            if len(added):
                result["reason"]="Confirm the highlighted throat patches by selecting them and rerunning Big Hole."
                return result
            _inspect(result,[route],vertices,faces,profile,(),product,robot_base,vertical_config,
                            robot_name,event,stop,progress,d,cavity_surface=surface)
            if "at4" in result or (result.get("six") or {}).get("scene")=="UNAVAILABLE":
                return result
            if cavity_contour or attempt==len(options)-1:return result
            result["attempts"].append(dict(reason=result.get("reason"),tilt=tilt))
            result.pop("six",None)
            result.pop("trajectory",None)
        except (ValueError,RuntimeError,OSError,ImportError) as exc:
            stop()
            result["reason"]=str(exc)
            result["attempts"].append(dict(tilt=tilt,pitch_mm=pitch*factor,reason=str(exc)))
            progress("[Big Hole] "+str(exc))
            if cavity_contour:return result
    return result
