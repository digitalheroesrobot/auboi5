"""Coverage-driven regional sweeps for Standard Side Surface only.

The initial targets are immutable coverage evidence, not interpolation knots.
All lengths are product-local mm.  Only sampled CAD checks are performed;
no result is an executable robot trajectory or an ATX materialization.
"""
import math
from collections import defaultdict
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from core.visible_side import CameraView, _sections, _sample, _runs

MAX_SAMPLES = 30000
MAX_STROKES = 512


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def regions(vertices, faces, ids, witnesses, witness_faces, normals, labels, cancel):
    """Connected visible facets, split at sharp changes in surface direction.

    Shared CAD edges (not Euclidean nearest points) define neighborhood.
    Large gently curved regions are kept together, even across patch labels.
    """
    scale=max(float(np.linalg.norm(np.ptp(vertices,axis=0))),1.)
    _,weld=np.unique(np.round(vertices/(scale*1e-8)).astype(np.int64),axis=0,return_inverse=True)
    weld=weld.reshape(-1)
    edges=defaultdict(list)
    for i in ids:
        cancel()
        a,b,c=weld[faces[i]]
        for edge in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted(edge))].append(int(i))
    adjacent=defaultdict(set)
    for cells in edges.values():
        if len(cells)!=2:continue
        a,b=cells
        if normals[a]@normals[b]>=math.cos(math.radians(50.)):
            adjacent[a].add(b);adjacent[b].add(a)
    out=[];remaining=set(map(int,ids))
    while remaining:
        root=min(remaining);remaining.remove(root)
        stack=[root];comp=[root]
        while stack:
            cancel()
            for j in adjacent[stack.pop()]&remaining:
                remaining.remove(j);stack.append(j);comp.append(j)
        fi=np.array(sorted(comp),int)
        scope=np.isin(witness_faces,fi)
        out.append(dict(faces=fi,witness_indices=np.flatnonzero(scope),
                        points=witnesses[scope],surface_ids=sorted(set(map(int,labels[fi])))))
    return out


def sections(region, tri, normals, camera, axis, vertical, pitch, step, tol, cancel):
    """Generate broad actual mesh sections, not lines through target points."""
    ids=region["faces"];w=region["points"]
    mean=unit(normals[ids].sum(axis=0))
    # When a shoulder faces the conveyor, fixed X has almost no available
    # width. Use its local transverse tangent only for that region.
    lateral=axis.copy()
    local=False
    if np.linalg.norm(np.cross(mean,axis))<.35:
        tangent=np.cross(vertical,mean)
        if np.linalg.norm(tangent)<.1:tangent=camera.horizontal
        lateral=unit(tangent);local=True
        if lateral@axis<0:lateral=-lateral
    lo,hi=float((w@lateral).min()),float((w@lateral).max())
    width=hi-lo
    if width<tol:return [],local
    count=max(1,int(math.ceil(width/pitch)))
    if count>MAX_STROKES:raise ValueError("Regional sweep stroke budget exceeded.")
    levels=(lo+(np.arange(count)+.5)*width/count)[::-1]
    tracks=[]
    for level in levels:
        cancel()
        runs=[]
        for chain in _sections(tri,ids,lateral,level,tol,cancel):
            runs.extend(_runs(_sample(chain,step),camera,normals,cancel))
        # Distinct visible sections at one plane remain distinct strokes.
        for run in sorted(runs,key=lambda r:float(np.mean([p@vertical for p,_ in r]))):
            pts=np.asarray([p for p,_ in run])
            if np.ptp(pts@vertical)<max(tol,step*.5):
                continue
            if (pts[-1]-pts[0])@vertical<0:run=run[::-1]
            tracks.append(run)
    return tracks,local


def _dedup(run,normals):
    pts=[];ns=[]
    for p,i in run:
        if pts and np.linalg.norm(p-pts[-1])<1e-7:
            ns[-1]=unit(ns[-1]+normals[i])
        else:pts.append(np.asarray(p));ns.append(normals[i].copy())
    return np.asarray(pts),np.asarray(ns)


def _interpolation_samples(s, xyz, normals, step, control_spacing):
    # Low-dimensional shape controls; dense sampling is a validation detail.
    control=np.unique(np.r_[0,np.searchsorted(s,np.arange(control_spacing,s[-1],control_spacing)),len(s)-1])
    nodes=s[control]
    if len(nodes)<2:return None
    q=CubicSpline(nodes,xyz[control],axis=0,bc_type="natural")
    n=CubicSpline(nodes,normals[control],axis=0,bc_type="natural")
    count=max(2,int(math.ceil(s[-1]/step))+1)
    if count>MAX_SAMPLES:raise ValueError("Regional sweep sample budget exceeded.")
    t=np.unique(np.r_[np.linspace(0,s[-1],count),nodes])
    return q(t),unit(n(t)),np.searchsorted(t,nodes)


def _shape_controls(points,aim,position_tol=1.,angle_tol_deg=8.):
    """Simplify display/shape controls without decimating validation samples."""
    keep={0,len(points)-1};stack=[(0,len(points)-1)]
    angle_tol=math.radians(angle_tol_deg)
    while stack:
        i,j=stack.pop()
        if j<=i+1:continue
        q=points[i+1:j];delta=points[j]-points[i]
        u=np.clip((q-points[i])@delta/max(float(delta@delta),1e-20),0.,1.)
        error=np.linalg.norm(q-(points[i]+u[:,None]*delta),axis=1)/position_tol
        n=unit((1-u[:,None])*aim[i]+u[:,None]*aim[j])
        angular=np.arccos(np.clip(np.sum(n*aim[i+1:j],axis=1),-1,1))/angle_tol
        score=np.maximum(error,angular);k=int(np.argmax(score))+i+1
        if score[k-i-1]>1.:
            keep.add(k);stack.extend(((i,k),(k,j)))
    return np.asarray(sorted(keep),int)


def _stroke(run,normals,step,pitch,d,surface,camera,allowed,cancel):
    impact,n=_dedup(run,normals)
    if len(impact)<2:return None
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(impact,axis=0),axis=1))]
    if s[-1]<step*.25:return None
    # Smooth the CAD normal field over a local arc-length window so mesh
    # facets do not create wrist twitches. Retraction is only for clearance.
    smooth=[]
    for i,x in enumerate(s):
        left=np.searchsorted(s,x-max(5.,pitch*.15))
        right=np.searchsorted(s,x+max(5.,pitch*.15),side="right")
        smooth.append(unit(n[left:right].sum(axis=0)))
    smooth=np.asarray(smooth)
    shape_spacing=max(8.,min(20.,pitch*.45))
    best=None
    # First retain surface-normal shape, then try a more uniform clearance
    # envelope or a modest camera-facing tilt on difficult shoulder geometry.
    modes=((shape_spacing,0.,False),(shape_spacing,0.,True),
           (max(4.,shape_spacing*.65),.25,False))
    for shape,blend,uniform in modes:
        cancel()
        outward=unit((1-blend)*smooth-blend*camera.direction)
        offset=(d+.12)/np.maximum(np.sum(outward*n,axis=1),.5)
        q=impact+offset[:,None]*outward
        samples=_interpolation_samples(s,q,outward,step,shape)
        if samples is None:continue
        p,normal,control=samples;aim=-normal
        # Find the required physical clearance by actual CAD queries.
        # A one-step correction based on nearest-point distance is insufficient
        # near concave shoulders, since the nearest surface may be oblique.
        required=np.zeros(len(p))
        for j in range(len(p)):
            cancel()
            hit=surface.first_hit(p[j],p[j]+aim[j]*(d+100.1))
            gap=surface.closest_point(p[j])[2]
            if gap>=d+.02 and not surface.collides(p[j],aim[j]):
                continue
            delta=max(.15,d+.15-gap)
            for retreat in sorted(set([min(100.,delta),*range(5,101,5)])):
                candidate=p[j]-aim[j]*retreat
                if surface.closest_point(candidate)[2]>=d+.12 and not surface.collides(candidate,aim[j]):
                    required[j]=retreat;break
            else:required[j]=100.
        if np.any(required):
            if uniform:
                envelope=np.full(len(p),required.max())
            else:
                # Broad clearance envelope: no isolated step-like retracts.
                # Dilation prevents the smoothing from erasing local clearance.
                from scipy.ndimage import maximum_filter1d,gaussian_filter1d
                window=max(3,int(math.ceil(max(10.,pitch*.5)/step))*2+1)
                wide=maximum_filter1d(required,size=window,mode="nearest")
                envelope=np.maximum(required,gaussian_filter1d(wide,max(1.,window/4),mode="nearest"))
            p-=aim*np.minimum(100.,envelope+.15*(envelope>0))[:,None]
        # Respline the corrected geometry and check intermediate samples.
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        keep=np.r_[True,np.diff(arc)>1e-7]
        arc=arc[keep];p=p[keep];aim=aim[keep]
        if len(p)<2:continue
        count=max(2,int(math.ceil(arc[-1]/step))+1)
        if count+2*len(arc)>MAX_SAMPLES:raise ValueError("Regional sweep sample budget exceeded.")
        ts=np.unique(np.r_[arc,np.linspace(0,arc[-1],count),(arc[:-1]+arc[1:])/2])
        pp=CubicSpline(arc,p,axis=0,bc_type="natural")(ts)
        aa=unit(CubicSpline(arc,aim,axis=0,bc_type="natural")(ts))
        valid,hit,face,reason=check(pp,aa,True,d,surface,camera,allowed,normals,cancel)
        active=valid.copy()
        # Coverage-driven paths may traverse a silhouette with spray disabled.
        # This is NOT a bypass of mechanical clearance. Recheck the physical
        # pose, keep it as non-painting only if all spray-off checks pass.
        optical=np.flatnonzero(~valid & np.isin(reason,
            ["no_hit","outside_visible_scope","camera_hidden","incidence","spray_range"]))
        if len(optical):
            safe,_,_,_=check(pp[optical],aa[optical],False,d,surface,camera,allowed,normals,cancel)
            rows=optical[safe]
            valid[rows]=True;reason[rows]="valid_spray_off"
            hit[rows]=np.nan;face[rows]=-1
        shape_rows=_shape_controls(pp,aa)
        candidate=dict(nozzle_mm=pp,direction=aa,sample_valid=valid,impact_mm=hit,
                       impact_faces=face,invalid_reason=reason,spray_on=active,
                       control_count=len(shape_rows),control_rows=shape_rows)
        if valid.all() and np.mean(active)>=.98:return candidate
        rank=(bool(valid.all()),float(np.mean(valid)),float(np.mean(active)))
        if best is None or rank>best[0]:best=(rank,candidate)
    return best[1] if best is not None else None


def check(p,aim,painting,d,surface,camera,allowed,normals,cancel,*,mechanical_checked=False):
    """Full gun and gap, then spray axis. Only exact previously checked rows
    from this same immutable CAD/pose/aim may set mechanical_checked=True.
    """
    valid=np.zeros(len(p),bool);hits=np.full(p.shape,np.nan)
    face=np.full(len(p),-1,int);reason=np.full(len(p),"no_hit",dtype="<U24")
    for j,(q,a) in enumerate(zip(p,aim)):
        if j%32==0:cancel()
        if not np.isfinite(q).all() or not np.isfinite(a).all() or np.linalg.norm(a)<.99:
            reason[j]="invalid_pose";continue
        if not mechanical_checked:
            if surface.closest_point(q)[2]<d-max(4*surface.tol,1e-5):
                reason[j]="standoff";continue
            if surface.collides(q,a):reason[j]="gun_collision";continue
        if painting:
            h=surface.first_hit(q,q+a*(d+100.+max(.05,4*surface.tol)))
            if h is None:continue
            impact,i=h
            if not 0<=i<len(allowed) or not allowed[i]:
                reason[j]="outside_visible_scope";continue
            hits[j]=impact;face[j]=i
            dist=np.linalg.norm(impact-q)
            if not d-max(4*surface.tol,1e-5)<=dist<=d+100.+1e-5:
                reason[j]="spray_range";continue
            if -float(a@normals[i])<.5-1e-8:
                reason[j]="incidence";continue
            if not camera.point(impact,normals[i],cancel):
                reason[j]="camera_hidden";continue
        valid[j]=True;reason[j]="valid"
    return valid,hits,face,reason


def _reverse(stroke):
    n=len(stroke["nozzle_mm"])
    return {k:(n-1-v[::-1] if k=="control_rows" else v[::-1] if isinstance(v,np.ndarray) and len(v)==n else v)
            for k,v in stroke.items()}


def _turn(a,b,d,pitch,step,surface,camera,allowed,normals,cancel):
    """Tangent-matched broad Bezier reversals; spray-off if not paintable.

    Try a bounded retreat away from CAD if the first curve intersects it.
    Never connect a failed transfer by a straight synthetic red line.
    """
    p0,p1=a["nozzle_mm"][-1],b["nozzle_mm"][0]
    a0,a1=a["direction"][-1],b["direction"][0]
    t0=unit(p0-a["nozzle_mm"][-2]);t1=unit(b["nozzle_mm"][1]-p1)
    dist=float(np.linalg.norm(p1-p0))
    if dist<1e-6 and a0@a1>1-1e-8:return None,True
    outward=unit(-a0-a1)
    if np.linalg.norm(outward)<.1:outward=-a0
    # Cubic position with endpoint tangent match. A smooth bump adds
    # extra clearance without changing either endpoint or tangent.
    for scale,retreat in ((.65,0.),(.4,0.),(.85,0.),(.65,10.),(.65,25.),(.65,50.),(.65,100.)):
        cancel()
        length=max(2.,min(pitch,max(dist,2.)*scale))
        c0=p0+t0*length;c1=p1-t1*length
        estimate=np.linalg.norm(c0-p0)+np.linalg.norm(c1-c0)+np.linalg.norm(p1-c1)+2*retreat
        angular=math.acos(float(np.clip(a0@a1,-1,1)))
        count=max(3,int(math.ceil(estimate/step))+1,int(math.ceil(math.degrees(angular)/2))+1)
        u=np.linspace(0,1,count);v=1-u
        p=(v**3)[:,None]*p0+(3*v*v*u)[:,None]*c0+(3*v*u*u)[:,None]*c1+(u**3)[:,None]*p1
        p+=(16*u*u*v*v*retreat)[:,None]*outward
        if angular>math.pi-1e-5:continue
        blend=u*u*(3-2*u)
        if angular<1e-8:aim=np.repeat(a0[None],count,axis=0)
        else:aim=unit(np.sin((1-blend)*angular)[:,None]*a0+np.sin(blend*angular)[:,None]*a1)
        valid,hit,face,reason=check(p,aim,False,d,surface,camera,allowed,normals,cancel)
        if not valid.all():continue
        paint,impact,fi,_=check(p,aim,True,d,surface,camera,allowed,normals,cancel,mechanical_checked=True)
        # A whole turn is either painting or a known spray-off transfer.
        active=bool(paint.all())
        return dict(nozzle_mm=p,direction=aim,sample_valid=valid,impact_mm=impact if active else hit,
                    impact_faces=fi if active else face,invalid_reason=reason,
                    spray_on=np.full(count,active,bool)),True
    return None,False


def _frames(aim):
    """Rotation-minimizing tool roll along the proposed path."""
    z=unit(aim);x=np.eye(3)[np.argmin(abs(z[0]))]
    x=unit(x-z[0]*(x@z[0]));frames=[]
    for i,b in enumerate(z):
        if i:
            a=z[i-1];cross=np.cross(a,b);r=np.linalg.norm(cross)
            if r>1e-10:x=Rotation.from_rotvec(cross/r*math.atan2(r,float(np.clip(a@b,-1,1)))).apply(x)
            x=unit(x-b*(x@b))
        frames.append(np.column_stack((x,np.cross(b,x),b)))
    return Rotation.from_matrix(frames).as_quat()


def conveyor_stroke_order(strokes,axis):
    """Interleave regions by descending product-local conveyor coordinate."""
    def key(item):
        rid,stroke=item
        x=np.asarray(stroke["nozzle_mm"])@axis
        return (-float(np.median(x)), -float(np.max(x)), rid)
    return sorted(strokes,key=key)


def _assemble(strokes,first_up,d,pitch,step,surface,camera,allowed,normals,cancel,strict=False,*,conveyor_order=False,turn_cache=None):
    def transition(a,b):
        if turn_cache is None:
            return _turn(a,b,d,pitch,step,surface,camera,allowed,normals,cancel)
        # One pitch pass, one immutable CAD. Include both endpoint tangents
        # and aims, including reversal, exactly as consumed by _turn.
        key=(a["nozzle_mm"][-2:].tobytes(),b["nozzle_mm"][:2].tobytes(),
             a["direction"][-1].tobytes(),b["direction"][0].tobytes())
        if key not in turn_cache:
            turn_cache[key]=_turn(a,b,d,pitch,step,surface,camera,allowed,normals,cancel)
        return turn_cache[key]
    rows=defaultdict(list);breaks=[];stroke_starts=[];controls=[];previous=None;n=0;transfers=0;omitted=[]
    def add(s,active,kind,region_id):
        nonlocal n
        m=len(s["nozzle_mm"])
        if n+m>MAX_SAMPLES:raise ValueError("Regional sweep sample budget exceeded.")
        for key in ("nozzle_mm","direction","sample_valid","impact_mm","impact_faces","invalid_reason"):
            rows[key].append(s[key])
        rows["spray_on"].append(np.asarray(active,bool)&s["sample_valid"])
        rows["phase"].append(np.full(m,kind,dtype="<U16"))
        rows["region_id"].append(np.full(m,region_id,int))
        n+=m
    previous_region=None;up=first_up
    for i,(rid,stroke) in enumerate(strokes):
        cancel()
        if strict and not stroke["sample_valid"].all():
            omitted.append(i);continue
        if previous is not None and (conveyor_order or rid!=previous_region):
            # Keep the alternating pattern inside every region, but choose
            # the neighboring region's entry endpoint to avoid a needless
            # full-height diagonal transfer.
            def entry_cost(j):
                delta=stroke["nozzle_mm"][j]-previous["nozzle_mm"][-1]
                angle=math.acos(float(np.clip(stroke["direction"][j]@previous["direction"][-1],-1,1)))
                return np.linalg.norm(delta)+pitch*angle
            up=entry_cost(0)<=entry_cost(-1)
        s=stroke if up else _reverse(stroke)
        if previous is not None:
            turn,ok=transition(previous,s)
            if not ok and strict:
                # Try opposite entry before withholding the stroke from this
                # continuous candidate. All source witnesses stay in coverage.
                other=_reverse(s)
                turn,ok=transition(previous,other)
                if not ok:
                    omitted.append(i);continue
                s=other;up=not up
            if turn is not None:
                # Endpoints are already represented in the strokes, avoiding
                # zero-duration duplicate samples and orientation jumps.
                turn={k:v[1:-1] for k,v in turn.items()}
                if len(turn["nozzle_mm"]):
                    add(turn,turn["spray_on"],"turn",rid);transfers+=1
            elif not ok:breaks.append(n)
        up=not up;previous_region=rid
        stroke_starts.append(n);controls.extend(n+s["control_rows"])
        add(s,s["spray_on"],"stroke",rid);previous=s
    if not n:return None
    out={k:np.concatenate(v) for k,v in rows.items()}
    valid=out["sample_valid"]
    edges=valid[:-1]&valid[1:]
    edges[np.asarray(breaks,int)-1]=False
    out.update(segment_valid=edges,break_before=np.asarray(breaks,int),
               stroke_starts=np.asarray(stroke_starts,int),control_rows=np.asarray(controls,int),
               stroke_count=len(stroke_starts),transfer_count=transfers,
               omitted_strokes=np.asarray(omitted,int),
               continuous=not breaks,sampled_cad_valid=bool(valid.all() and not breaks),
               quat_xyzw=_frames(out["direction"]))
    return out


def _timing(route,axis,config,pitch):
    p=route["nozzle_mm"];x=p@axis;v=float(config["conveyor_mm_s"])
    low,preferred,high=[float(config[k]) for k in ("minimum","preferred","maximum")]
    ds=np.maximum(np.linalg.norm(np.diff(p,axis=0),axis=1),1e-5)
    # An unconnected jump is not an actual traveled segment; time across it
    # is undefined. Nominal time is still an estimate for the drawn fragments.
    ds[np.asarray(route["break_before"],int)-1]=1e-5
    s=np.r_[0.,np.cumsum(ds)]
    k=np.clip(-float(s@(x-x[0]))/max(v*float(s@s),1e-20),1/high,1/low)
    def cost(k):
        drift=x+v*s*k-x[0]
        return float(np.mean(drift**2)+(.15*v*s[-1]*(k-1/preferred))**2)
    k=min([k,1/preferred,1/high,1/low],key=cost)
    t=s*k
    # Optimize one pace per broad stroke/turn cycle, without altering the
    # geometry. This is a bounded timing estimate, not a drive trajectory.
    starts=route["stroke_starts"]
    if len(starts)>1 and not len(route["break_before"]):
        from scipy.optimize import lsq_linear
        knots=np.r_[starts,len(s)-1]
        knots=np.unique(knots)
        lengths=np.diff(s[knots])
        if len(lengths) and np.all(lengths>1e-8):
            # Match absolute conveyor compensation at cycle boundaries and
            # penalize large changes in nominal speed between cycles.
            mat=np.tril(np.broadcast_to(lengths,(len(lengths),len(lengths))))*v
            desired=x[0]-x[knots[1:]]
            reg=np.diag(.35*v*lengths)
            diff=np.diff(np.eye(len(lengths)),axis=0)*(.7*v*np.mean(lengths))
            fit=lsq_linear(np.vstack((mat,reg,diff)),np.r_[desired,reg@np.full(len(lengths),k),np.zeros(len(diff))],
                           bounds=(1/high,1/low),lsmr_tol="auto")
            pace=fit.x
            clocks=np.r_[0.,np.cumsum(lengths*pace)]
            alt=np.interp(s,s[knots],clocks)
            if np.mean((x+v*alt-x[0])**2)<np.mean((x+v*t-x[0])**2):
                t=alt
    drift=x+v*t-x[0]
    # Stroke spacing in product coordinates is a geometric diagnostic; the
    # conveyor displacement between stroke starts is reported separately.
    advance=v*np.diff(t[route["stroke_starts"]])
    route.update(clock_s=t,conveyor_offset_mm=v*t,world_x_drift_mm=drift,
        estimated_time_s=float(t[-1]),estimated_speed_mm_s=float(s[-1]/max(t[-1],1e-9)),
        max_world_x_drift_mm=float(np.max(abs(drift))),path_length_mm=float(s[-1]),
        strip_start_spacing_mm=advance,nominal_overlap_ok=bool(np.all(advance<=pitch+1e-7)))


def _coverage(route,p,fi,weights,normals,surface,profile,cancel,*,tree=None):
    from core.fast_paint_coverage import cone_hit_indices
    if tree is None:tree=cKDTree(p)
    covered=np.zeros(len(p),bool)
    tangent=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    depth=float(profile["standoff_mm"])+100.
    # Coverage is a union. Visit spaced poses first, then fill every gap
    # until all witnesses pass. Never approximate or discard a witness.
    rows=np.flatnonzero(route["spray_on"])
    remaining=len(p)
    indices=None
    points,faces,seen=p,fi,covered
    radius=depth*math.hypot(1.,tangent)
    for stride in (16,8,4,2,1):
        batch=rows[::stride] if stride==16 else rows[stride::2*stride]
        for j in batch:
            cancel()
            if len(points)>=128 and remaining*2<len(points):
                indices=np.flatnonzero(~covered)
                points,faces=p[indices],fi[indices]
                tree=cKDTree(points)
                seen=np.zeros(len(points),bool)
            hit=cone_hit_indices(route["nozzle_mm"][j],route["direction"][j],
                                 points,faces,normals,tree,seen,tangent,depth,radius,surface,cancel)
            seen[hit]=True
            if indices is not None:covered[indices[hit]]=True
            remaining-=len(hit)
            if not remaining:break
        if not remaining:break
    return covered,100.*float(weights[covered].sum())/max(float(weights.sum()),1e-12)


def connect(result,vertices,faces,labels,side_ids,view,config,surface,profile,spacing,event,progress=lambda _:None,*,conveyor_order=False):
    from core.standard_waypoints import progress_event
    def cancel():
        if event.is_set():raise RuntimeError("Regional side sweep cancelled.")
    v=np.asarray(vertices,float);f=np.asarray(faces,int);labels=np.asarray(labels,int)
    source=np.flatnonzero(np.isin(result["surface_ids"],list(side_ids)))
    fi=np.asarray(result["coverage_face_ids"],int)
    mask=np.isin(labels[fi],list(side_ids));fi=fi[mask]
    p=np.asarray(result["coverage_surface_mm"])[mask]
    w=np.asarray(result["coverage_weights_mm2"])[mask]
    def failure(message):
        return dict(status="REGIONAL_SWEEP_UNAVAILABLE",source_indices=source,executable=False,message=message)
    if not len(p):return failure("No camera-visible side coverage targets.")
    tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals=unit(cross)
    camera=CameraView(view,v,surface);vertical=camera.vertical
    axis=unit(np.asarray(config["axis"],float))
    if not np.isfinite(axis).all() or np.linalg.norm(axis)<.99:return failure("Invalid conveyor axis.")
    if not (0<float(config["minimum"])<=float(config["preferred"])<=float(config["maximum"])
            and float(config["conveyor_mm_s"])>0):return failure("Invalid conveyor speed settings.")
    d=float(profile["standoff_mm"]);pitch=float(result["pitch_mm"]);step=min(float(spacing),2.5)
    allowed=np.zeros(len(f),bool);allowed[np.unique(fi)]=True
    reg=regions(v,f,np.unique(fi),p,fi,normals,labels,cancel)
    reg.sort(key=lambda r:-float(np.mean(r["points"]@axis)))
    progress_event(progress,"geometry",f"ARSP: {len(reg)} visible CAD regions; {len(source)} original target points retained as evidence.")
    tol=max(float(np.linalg.norm(np.ptp(v,axis=0)))*1e-9,1e-7)
    best=None
    order_bests={}
    # Small local regions may already receive paint from an adjacent broad
    # stroke. Defer their own strokes until a swept-footprint test shows that
    # they really need one. Keep their full witness area in the denominator.
    area=np.array([w[r["witness_indices"]].sum() for r in reg])
    primary=area>=.12*math.pi*(float(result["footprint_mm"])/2)**2
    primary[np.argmax(area)]=True
    # Bounded pitch refinement only when needed; no point-connector fallback.
    witness_tree=cKDTree(p)
    for factor in (1.,.72):
        strokes=[];unresolved=[];local_count=0
        try:
            for rid,r in enumerate(reg):
                cancel()
                if not primary[rid] and (factor==1. or (best is not None and
                        best[1]["region_coverage_percent"][rid]>=99.999)):
                    unresolved.append(rid);continue
                tracks,local=sections(r,tri,normals,camera,axis,vertical,pitch*factor,step,tol,cancel)
                local_count+=int(local)
                n0=len(strokes)
                for track in tracks:
                    s=_stroke(track,normals,step,pitch,d,surface,camera,allowed,cancel)
                    if s is not None:strokes.append((rid,s))
                if n0==len(strokes):unresolved.append(rid)
                if len(strokes)>MAX_STROKES:raise ValueError("Regional sweep stroke budget exceeded.")
            if not strokes:continue
            progress_event(progress,"geometry",f"ARSP: {len(strokes)} broad sweeps prepared at {factor:.0%} nominal pitch; testing rounded transitions.")
            orders=[(False,strokes)]
            if conveyor_order:
                ordered=conveyor_stroke_order(strokes,axis)
                # Don't repeat identical orderings.
                if any(a[1] is not b[1] for a,b in zip(strokes,ordered)):
                    orders.append((True,ordered))
            turn_cache={}
            for global_order,ordered in orders:
                for first in (True,False):
                    full=_assemble(ordered,first,d,pitch,step,surface,camera,allowed,normals,cancel,conveyor_order=global_order,turn_cache=turn_cache)
                    routes=[full]
                    if full is not None and not full["sampled_cad_valid"]:
                        # A clean continuous partial proposal is preferable to
                        # an artificial connector across unsafe gaps. Also retain
                        # the full candidate for diagnosis if no safe route exists.
                        routes.append(_assemble(ordered,first,d,pitch,step,surface,camera,allowed,normals,cancel,strict=True,conveyor_order=global_order,turn_cache=turn_cache))
                    for route in routes:
                        if route is None:continue
                        _timing(route,axis,config,pitch)
                        covered,coverage=_coverage(route,p,fi,w,normals,surface,profile,cancel,tree=witness_tree)
                        fractions=np.array([
                            100.*float(w[r["witness_indices"]][covered[r["witness_indices"]]].sum())/
                            max(float(w[r["witness_indices"]].sum()),1e-12) for r in reg])
                        missing=[rid for rid in range(len(reg)) if fractions[rid]<99.999]
                        route.update(sampled_swept_coverage_percent=coverage,coverage_witness_passed=covered,
                            unresolved_region_ids=np.asarray(missing,int),region_count=len(reg),
                            local_transverse_regions=local_count,region_coverage_percent=fractions,
                            regions_covered_without_strokes=sum(fractions[rid]>=99.999 for rid in unresolved))
                        # Continuity is a hard preference, never traded for a few
                        # extra points. All coverage remains reported, including
                        # withheld stroke targets and unresolved regions.
                        rank=(bool(route["sampled_cad_valid"]),round(coverage,5),
                              -len(route["break_before"]),-float(np.mean(~route["sample_valid"])),
                              -route["max_world_x_drift_mm"],-route["path_length_mm"])
                        route["conveyor_stroke_order"]="global-x" if global_order else "region"
                        if best is None or rank>best[0]:best=(rank,route)
                        previous=order_bests.get(global_order)
                        if previous is None or rank>previous[0]:order_bests[global_order]=(rank,route)
            if best is not None and best[0][0] and best[0][1]>=99.999:break
        except ValueError as exc:
            if "budget exceeded" not in str(exc):raise
            if best is None:return failure(str(exc)+" Original targets retained.")
            break
    if best is None:return failure("No vertical CAD sweep could be generated; original targets retained.")
    route=best[1]
    if conveyor_order:
        # Return only a bounded set of independent, CAD-checked alternatives.
        # C rechecks their actual moving speed, spray gates and coverage.
        route["conveyor_alternatives"]=[item[1] for item in order_bests.values()
            if item[1] is not route and item[1]["sampled_cad_valid"]]
    # Every original generated point comes from the frozen witness set.
    # Report point coverage as well as area coverage; retain unresolved IDs.
    original=np.asarray(result["surface_mm"])[source]
    distances,nearest=witness_tree.query(original) if len(source) else (np.empty(0),np.empty(0,int))
    point_covered=(distances<=max(8*tol,1e-5)) & route["coverage_witness_passed"][nearest]
    route.update(original_target_covered=point_covered,
        original_targets_covered=int(point_covered.sum()),
        unresolved_source_indices=source[~point_covered])
    good=route["sampled_cad_valid"]
    route.update(source_indices=source,original_anchor_count=len(source),original_target_count=len(source),
        status=("CONNECTED_PREVIEW" if route["sampled_swept_coverage_percent"]>=99.999 else "CONNECTED_PARTIAL_COVERAGE") if good else "CONNECTIONS_REQUIRE_REVIEW",
        executable=False,algorithm="ADAPTIVE_REGIONAL_SWEEP",
        message="Region-based sweep; original target evidence preserved. Sampled CAD checks only, not robot motion certification.")
    progress_event(progress,"geometry",f"ARSP: {route['region_count']} regions, {route['stroke_count']} broad sweeps, "
        f"{route['sampled_swept_coverage_percent']:.2f}% sampled coverage, {len(route['break_before'])} unresolved connections; {len(route['omitted_strokes'])} withheld strokes; not executable.")
    return route
