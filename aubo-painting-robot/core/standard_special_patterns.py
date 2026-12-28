"""Independent Flange Face, Flange Side and fixed-depth Hole design. Preview only, never robot authority.

All lengths are product-local millimetres. The CAD mesh is never filled or
modified: a full circular guide may cross a real opening, but only assigned
real CAD cells receive coverage credit. All retained special routes undergo
sampled full-gun collision checks, including spray-off connectors.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from core.standard_spray_patterns import circular_pattern, circular_pass_levels
from core.internal_bore import detect_bore

SPECIAL_METHODS = frozenset(("flange", "flange_side", "hole", "visible_side"))
FLANGE_METHODS = frozenset(("flange", "flange_side"))
HOLE_DEPTH_MM = 25.
HOLE_PREVIEW_TILT_FROM_AXIS_DEG = 5.
# Search the radius with the complete configured gun envelope.
HOLE_RADIUS_SEARCH_STEP_MM = .5
HOLE_RADIUS_REFINE_MM = .05
HOLE_COLLISION_STEP_MM = 1.
HOLE_COLLISION_ANGLE_DEG = .25
HOLE_IN_STEP_MM = 10.
HOLE_OUT_STEP_MM = 50.
MAX_KNOTS = 30000


def _check(event):
    if event.is_set():
        raise RuntimeError("Standard waypoint generation cancelled.")


def _steps(end, step):
    return np.r_[np.arange(0., end, step), end]


def _mesh_geometry(v, f):
    tri = v[f]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    return cross, np.linalg.norm(cross, axis=1)


def _whole_patch(labels, allowed, patch):
    mask = labels == patch
    if not mask.any() or not allowed[mask].all():
        raise ValueError(f"Surface {patch}: complete robot-owned surface required for an uninterrupted circular operation.")
    return np.flatnonzero(mask)


def recognize_flange(v, f, labels, allowed, patch, cross, norms):
    """Fit a complete planar outer circle and its connected outward cylinder.

    Do not accidentally adopt bolt-hole/bore walls, rear faces, or walls
    belonging to another robot. Multiple split cylindrical patches allowed.
    """
    from core.painting_geometry import geometry_patch_neighbors
    ids = _whole_patch(labels, allowed, patch)
    ids = ids[norms[ids] > 0]
    fit = circular_pattern(v, f, ids, cross, norms)
    if fit is None or fit["kind"] != "planar_circle":
        raise ValueError(f"Flange {patch}: select the complete planar circular FRONT face.")
    center, axis, basis = fit["plane_origin"], fit["normal"], fit["basis"]
    R = float(fit["hi"].max())
    lo = float(fit["lo"].min())
    tol = max(.05, R*.006)
    neighbors = geometry_patch_neighbors(v, f, labels)
    candidates = set(neighbors.get(patch, ()))
    sides = set()
    depths = []
    # Follow only cylindrical patches at the same outer radius, through
    # shared CAD edges. An internal or smaller-radius wall is never linked.
    while candidates:
        q = min(candidates); candidates.remove(q)
        if q == patch or q in sides:
            continue
        j = np.flatnonzero((labels == q) & (norms > 0))
        if not len(j):
            continue
        xyz = v[np.unique(f[j])] - center
        z = xyz @ axis
        r = np.linalg.norm(xyz @ basis, axis=1)
        if np.max(abs(r-R)) > tol or z.max() > tol or z.min() >= -tol:
            continue
        radial = ((v[f[j]].mean(axis=1)-center)@basis)@basis.T
        radial /= np.maximum(np.linalg.norm(radial, axis=1)[:, None], 1e-12)
        if np.min(np.sum(radial*cross[j]/norms[j, None], axis=1)) < .95:
            continue
        _whole_patch(labels, allowed, q)
        sides.add(q); depths.extend(z)
        candidates.update(neighbors.get(q, ()))
    if not sides:
        raise ValueError(f"Flange {patch}: no connected approved outer rim at the same radius.")
    thick = -float(min(depths))
    if thick <= tol:
        raise ValueError("Flange side has no measurable thickness.")
    # Probe real triangle intersections, not just angular extrema: this also
    # rejects partial or interrupted side walls.
    # The caller checks full rim rays using the real mesh; retain coordinates.
    return dict(center=center, axis=axis, basis=basis, radius=R, inner=lo,
                thickness=thick, patches={patch, *sides}, side_patches=sides)


def recognize_flange_face(v,f,labels,allowed,patch,cross,norms):
    """Fit only the selected circular front, independent of rim ownership."""
    ids=_whole_patch(labels,allowed,patch)
    ids=ids[norms[ids]>0]
    fit=circular_pattern(v,f,ids,cross,norms)
    if fit is None or fit["kind"]!="planar_circle":
        raise ValueError(f"Circular Flange {patch}: select a planar circular front face.")
    return dict(center=fit["plane_origin"],axis=fit["normal"],basis=fit["basis"],
                radius=float(fit["hi"].max()),inner=float(fit["lo"].min()),
                thickness=0.,patches={patch},side_patches=set())


def recognize_flange_side(v,f,labels,allowed,patch,cross,norms):
    """Recognize a selected outward cylindrical rim without selecting its front."""
    from core.painting_geometry import geometry_patch_neighbors
    ids=_whole_patch(labels,allowed,patch)
    ids=ids[norms[ids]>0]
    # Prefer the original shared-rim fit when the front is identifiable.
    # The front is a geometric reference only and may belong to another robot.
    neighbors=geometry_patch_neighbors(v,f,labels)
    for front in sorted(neighbors.get(patch,())):
        try:
            fit=recognize_flange(v,f,labels,labels>=0,front,cross,norms)
        except ValueError:
            continue
        if patch not in fit["side_patches"]:continue
        for q in fit["side_patches"]:_whole_patch(labels,allowed,q)
        return dict(fit,patches=set(fit["side_patches"]))
    # A standalone complete outer cylinder also works without a front face.
    fit=circular_pattern(v,f,ids,cross,norms)
    if fit is None or fit["kind"]!="cylindrical_circle":
        raise ValueError(f"Flange Side Surface {patch}: select a complete outward circular rim.")
    axis,basis,origin=fit["normal"],fit["basis"],fit["plane_origin"]
    xyz=v[np.unique(f[ids])]-origin
    radii=np.linalg.norm(xyz@basis,axis=1)
    radius=float(radii.mean())
    radial=((v[f[ids]].mean(axis=1)-origin)@basis)@basis.T
    radial/=np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-12)
    if np.min(np.sum(radial*cross[ids]/norms[ids,None],axis=1))<.95:
        raise ValueError(f"Flange Side Surface {patch}: inward or noncylindrical wall.")
    if np.max(abs(radii-radius))>max(.05,.006*radius):
        raise ValueError(f"Flange Side Surface {patch}: inconsistent radius.")
    z=xyz@axis
    thickness=float(np.ptp(z))
    if thickness<=1e-6:raise ValueError("Flange side has no measurable thickness.")
    return dict(center=origin+float(z.max())*axis,axis=axis,basis=basis,
                radius=radius,inner=radius,thickness=thickness,patches={patch},side_patches={patch})


class Guide:
    def __init__(self, kind, patch, patches):
        self.kind, self.patch, self.patches = kind, patch, set(patches)
        self.xyz, self.directions, self.paint, self.controls, self.phases = [], [], [], [], []

    def add(self, p, direction, paint, phase, control=False):
        if len(self.xyz) >= MAX_KNOTS:
            raise ValueError("Special circular guide exceeds waypoint budget.")
        p, direction = np.asarray(p,float), np.asarray(direction,float)
        direction = direction/np.linalg.norm(direction)
        if control:
            self.controls.append(len(self.xyz))
        self.xyz.append(p); self.directions.append(direction)
        self.paint.append(bool(paint)); self.phases.append(phase)

    def result(self, **extra):
        from core.standard_waypoints import _axis
        frames=[];previous=None
        for direction in self.directions:
            frame=_axis(-direction,previous)
            previous=frame[:,0]
            frames.append(frame)
        quats=Rotation.from_matrix(frames).as_quat()
        for i in range(1,len(quats)):
            if quats[i-1]@quats[i]<0:quats[i]*=-1
        return dict(kind=self.kind, surface_id=self.patch, surface_ids=sorted(self.patches),
            nozzle_mm=np.asarray(self.xyz), direction=np.asarray(self.directions),quat_xyzw=quats,
            spray_on=np.asarray(self.paint,bool), control_indices=np.asarray(sorted(set(self.controls+[len(self.xyz)-1])),int),
            phases=list(self.phases), **extra)


def flange_guide(fit, patch, d, footprint, pitch, spacing, event, *, side_tilt_deg=90., seam_phase=0., kind="flange", include_side=False):
    """Complete concentric rings joined by rotating, smooth offset transitions.

    A combined Flange method may include both the front and outer rim in one
    continuously sprayed path. Its front-to-rim transition is generated here
    from the shared fitted flange geometry, not guessed between two guides.
    """
    center, n, basis = fit["center"], fit["axis"], fit["basis"]
    R, low, thick = fit["radius"], fit["inner"], fit["thickness"]
    # Reserve a small fraction of the radius for conservative edge coverage.
    if max(R-low,thick)/pitch>MAX_KNOTS:raise ValueError("Flange pass budget exceeded.")
    if kind not in FLANGE_METHODS:raise ValueError("Invalid flange guide kind.")
    levels = circular_pass_levels(low, R, .9*footprint, pitch) if kind=="flange" else []
    side_levels = circular_pass_levels(0., thick, .9*footprint, pitch) if kind=="flange_side" or include_side else []
    g = Guide(kind, patch, fit["patches"])
    theta = float(seam_phase)
    previous = None
    side_angle=math.radians(side_tilt_deg)
    # Parameter tuple: target radius, axial depth (positive into flange),
    # nozzle tilt from face normal toward outward radial normal.
    def one_ring(state, phase, paint_ring=True):
        nonlocal theta, previous
        if previous is not None and not np.allclose(previous,state):
            a=np.asarray(previous); b=np.asarray(state)
            # Continue turning during transition (no stop-and-rotate). Smooth
            # interpolation gives zero endpoint derivatives in r/depth/tilt.
            steps=max(16,int(math.ceil((R+d)*math.pi/2/min(2.5,spacing))),int(math.ceil(abs(a[2]-b[2])/math.radians(2.5))))
            for k in range(1,steps+1):
                _check(event); t=k/steps; s=t*t*(3-2*t)
                append(a+(b-a)*s,theta+t*math.pi/2,"transition",k==steps or k%max(1,steps//8)==0)
            theta+=math.pi/2
        if not paint_ring:
            previous=state
            return
        r,z,a=state
        orbit=max(r+d*math.sin(a),1.)
        steps=max(144,int(math.ceil(2*math.pi*orbit/min(2.5,spacing))))
        sparse=max(12,int(math.ceil(2*math.pi*orbit/max(20.,6*spacing,footprint))))
        indices=set(np.linspace(0,steps,sparse+1).round().astype(int))
        for k in range(steps+1):
            if g.xyz and k==0:
                continue
            _check(event)
            append(state,theta+2*math.pi*k/steps,phase,k in indices)
        theta+=2*math.pi
        previous=state

    def append(state, t, phase, control):
        r,z,a=state
        radial=basis@np.array([math.cos(t),math.sin(t)])
        normal=n*math.cos(a)+radial*math.sin(a)
        target=center+r*radial-z*n
        g.add(target+d*normal,-normal,True,phase,control)

    for r in levels:
        one_ring((float(r),0.,0.),"face")
    for z in side_levels:
        one_ring((R,float(z),side_angle),"side")
    return g.result(face_passes=len(levels),side_passes=len(side_levels),
                    radius_mm=R,axis=n,center_mm=center,side_tilt_deg=float(side_tilt_deg),seam_phase=float(seam_phase))


def _interpolate_checks(route, surface, event, *, spatial=2.5, angle_deg=2.5,
                        spray_check=None, spray_check_phases=None):
    """Sample every route segment; optionally validate active spray by phase."""
    xyz=route["nozzle_mm"]; axes=route["direction"]
    checked=0
    for i in range(len(xyz)):
        _check(event)
        if i==0:
            count=1; p0=xyz[0]; a0=axes[0]
        else:
            p0=xyz[i-1]; a0=axes[i-1]
            delta=math.acos(float(np.clip(a0@axes[i],-1.,1.)))
            if delta>math.pi-1e-7:
                return False,checked
            count=max(1,int(math.ceil(np.linalg.norm(xyz[i]-p0)/spatial)),int(math.ceil(math.degrees(delta)/angle_deg)))
        for k in range(1,count+1):
            _check(event)
            t=k/count
            p=p0+(xyz[i]-p0)*t
            a=(1-t)*a0+t*axes[i]; a/=np.linalg.norm(a)
            checked+=1
            if checked>150000:
                raise ValueError("Collision sampling budget exceeded.")
            if surface.collides(p,a):
                return False,checked
            # All points in a selected method remain spray-on. Some legacy
            # hole insertion/withdrawal phases have no wall-impact certificate;
            # validate their gun collision continuously and retain the exact
            # CAD spray-ray check on the verified circumferential wall pass.
            active=bool(route["spray_on"][i]) and (k==count or i==0 or bool(route["spray_on"][i-1]))
            phases=route.get("phases")
            phase=phases[i] if phases is not None else None
            phase_allowed=(spray_check_phases is None or phase in spray_check_phases)
            if active and phase_allowed and spray_check is not None and not spray_check(p,a):
                return False,checked
    return True,checked


def make_spray_check(v,f,labels,allowed,patches,profile,surface,kind):
    from core.standard_clearance import AdjacentStandoff,internal_neighbor_standoff
    d=float(profile["standoff_mm"])
    patches=set(patches)
    representative=min(patches)
    # Treat only the selected operation’s patches as a process target, but
    # retain every other CAD surface as a physical clearance constraint.
    remapped=np.where(np.isin(labels,list(patches)),representative,labels)
    clearance=AdjacentStandoff(v,f,remapped)
    neighbor=internal_neighbor_standoff(profile) if kind=="hole" else d
    def ok(p,a):
        if clearance.too_close(p,representative,neighbor):
            return False
        hit=surface.first_hit(p,p+(d+.25)*a)
        if hit is None:
            return kind in FLANGE_METHODS  # real opening or polygonal rim plane
        gap=np.linalg.norm(hit[0]-p)
        if gap<d-.25:
            return False
        return 0<=int(hit[1])<len(labels) and allowed[int(hit[1])] and labels[int(hit[1])] in patches
    return ok


def _coaxial_openings(v,f,ids,cross,norms):
    """Recognize a real through-hole from two fitted coaxial entrance rims.

    Unlike constant-radius cylinder fitting, this also handles a connected
    casting with an expanded or blended internal cavity. The entrance axis
    must still be independently verified; a noncircular opening is rejected.
    """
    from core.standard_spray_patterns import _basis,_boundary_loops,_fit_circle
    rings=[]
    for loop in _boundary_loops(f[ids]):
        xyz=v[loop]; center=xyz.mean(axis=0)
        _,ev=np.linalg.eigh((xyz-center).T@(xyz-center))
        axis=ev[:,0]; basis=_basis(axis)
        fit=_fit_circle((xyz-center)@basis)
        if fit is None:continue
        offset,R=fit; tol=max(.05,.005*R)
        if np.max(abs((xyz-center)@axis))>tol:continue
        center=center+basis@offset
        touching=ids[np.any(np.isin(f[ids],loop),axis=1)]
        radial=v[f[touching]].mean(axis=1)-center
        radial-=np.outer(radial@axis,axis)
        radial/=np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-12)
        if np.median(np.sum(radial*cross[touching]/norms[touching,None],axis=1))>-.6:continue
        rings.append((center,axis,R))
    pairs=[]
    for i,(a,na,ra) in enumerate(rings):
        for b,nb,rb in rings[i+1:]:
            delta=b-a; dist=np.linalg.norm(delta)
            if dist<1e-6:continue
            axis=delta/dist
            if abs(na@axis)<.9999 or abs(nb@axis)<.9999:continue
            if abs(ra-rb)>max(.1,.01*max(ra,rb)):continue
            pairs.append((a,b,axis,ra,rb,dist))
    if len(pairs)!=1:return None
    a,b,axis,ra,rb,length=pairs[0]
    if axis[np.argmax(abs(axis))]<0:a,b,axis=b,a,-axis
    center=(a+b)/2
    return dict(origin=center,axis=axis,basis=_basis(axis),radius=(ra+rb)/2,
                lo=-length/2,hi=length/2,complete=True,interrupted=False,irregular=True)


def hole_guide(v, f, labels, allowed, patch, cross, norms, profile, spacing, surface, event):
    """Exact 25 mm depth, axial insertion 10 mm, withdrawal 50 mm.

    Search radius descending at <=1 mm increments under existing 50 mm
    standoff and <=45° internal tilt policy. Never shorten depth or retain
    a partial ring after a collision.
    """
    ids=_whole_patch(labels,allowed,patch)
    ids=ids[norms[ids]>0]
    bore=detect_bore(v,f,ids,cross,norms)
    if not bore or not bore["complete"] or bore.get("interrupted"):
        bore=_coaxial_openings(v,f,ids,cross,norms)
    if not bore:
        raise ValueError(f"Hole {patch}: complete inward bore with verified coaxial circular entrance rims required.")
    if bore["hi"]-bore["lo"] < HOLE_DEPTH_MM-1e-6:
        raise ValueError(f"Hole {patch}: bore is shallower than {HOLE_DEPTH_MM:g} mm; depth not shortened.")
    d=float(profile["standoff_mm"]); R=bore["radius"]
    if not bore.get("irregular") and R<=d*math.cos(math.pi/4):
        raise ValueError(f"Hole {patch}: insufficient bore radius at configured spray distance.")
    origin,axis,basis=bore["origin"],bore["axis"],bore["basis"]
    # Both ends may be open; deterministic order, choose largest tested
    # radius over both. Exact rim center, not bounding box or world axis.
    ends=[]
    extent=(v-origin)@axis
    for sign, rim in ((1,bore["lo"]),(-1,bore["hi"])):
        entry=origin+rim*axis; inward=sign*axis
        outer=origin+(float(extent.min())-1 if sign==1 else float(extent.max())+1)*axis
        if surface.first_hit(entry+inward*.1,outer) is None:
            ends.append((entry,inward))
    if not ends:
        raise ValueError(f"Hole {patch}: no unobstructed axial entrance.")
    high=R-d*math.cos(math.pi/4)
    low=max(.01,R-d-.25)
    irregular=bool(bore.get("irregular"))
    if irregular:
        # The actual 25 mm section, not the entrance radius, bounds the
        # orbit. Use full-mesh first hits at every sampled angular ray.
        bounds=[]
        for entry,inward in ends:
            center=entry+HOLE_DEPTH_MM*inward
            gaps=[]
            for t in np.linspace(0,2*math.pi,145)[:-1]:
                _check(event)
                u=basis@np.array([math.cos(t),math.sin(t)])
                hit=surface.first_hit(center,center+np.linalg.norm(np.ptp(v,axis=0))*u)
                if hit is None or labels[int(hit[1])]!=patch or not allowed[int(hit[1])]:break
                gaps.append(float(np.linalg.norm(hit[0]-center)))
            if len(gaps)==144:
                bounds.append((entry,inward,min(gaps)))
        if not bounds:
            raise ValueError(f"Hole {patch}: no complete selected CAD wall at exactly 25 mm depth.")
        high=max(b[2] for b in bounds)-max(2.,float(profile.get("gun_collision_clearance_mm",2.)))
        low=.01
        ends=[(a,b) for a,b,_ in bounds]
    if high<low:raise ValueError(f"Hole {patch}: no positive ring radius.")
    radii=np.unique(np.r_[np.arange(high,low,-1.),low])[::-1]
    if len(radii)>1000:
        raise ValueError("Hole radius search exceeds budget.")
    n=max(144,int(math.ceil(2*math.pi*high/min(2.5,spacing))))
    if n+20>MAX_KNOTS:raise ValueError("Hole circle exceeds waypoint budget.")
    theta=np.linspace(0,2*math.pi,n+1)
    radial=np.column_stack((np.cos(theta),np.sin(theta)))@basis.T
    examined=0
    spray_check=make_spray_check(v,f,labels,allowed,{patch},profile,surface,"hole")
    for r in radii:
        for entry,inward in ends:
            _check(event)
            center=entry+HOLE_DEPTH_MM*inward
            # At fixed TCP plane, determine direction from actual radial
            # wall intersection and requested ray gap. Tilt toward the
            # interior so the assembly trails toward the opening.
            dirs=[]
            for u in radial:
                _check(event)
                reach=float(np.linalg.norm(np.ptp(v,axis=0))) if irregular else R+max(1.,.02*R)
                hit=surface.first_hit(center,center+reach*u)
                if hit is None or labels[int(hit[1])]!=patch or not allowed[int(hit[1])]:
                    break
                gap=float((hit[0]-center)@u)-r
                p=center+r*u
                if irregular:
                    # Solve against the real changing wall along the axial
                    # tilt, rather than assume a cylindrical radial gap.
                    if gap<=0:break
                    def query(a):
                        direction=math.cos(a)*u+math.sin(a)*inward
                        h=surface.first_hit(p,p+(d+reach)*direction)
                        if h is None or labels[int(h[1])]!=patch or not allowed[int(h[1])]:return direction,h,float("nan")
                        return direction,h,float(np.linalg.norm(h[0]-p)-d)
                    actual=None;prev=None
                    for tilt in np.linspace(0.,math.pi/4,10):
                        direction,h,res=query(tilt)
                        if abs(res)<=.15:
                            actual=h;break
                        if prev is not None and np.isfinite(res) and prev[1]*res<0:
                            a,b=prev[0],tilt;fa=prev[1]
                            for _ in range(12):
                                m=(a+b)/2;direction,h,fm=query(m)
                                if not np.isfinite(fm):break
                                if abs(fm)<=.05:actual=h;break
                                if fa*fm<=0:b=m
                                else:a=m;fa=fm
                            if actual is not None:break
                        prev=(tilt,res) if np.isfinite(res) else None
                    if actual is None:break
                else:
                    if not d*math.cos(math.pi/4)-1e-6<=gap<=d+1e-6:
                        break
                    dz=math.sqrt(max(0.,d*d-gap*gap))
                    direction=(gap*u+dz*inward)/d
                    actual=surface.first_hit(p,p+(d+.25)*direction)
                    if (actual is None or labels[int(actual[1])]!=patch or not allowed[int(actual[1])]
                            or abs(np.linalg.norm(actual[0]-p)-d)>.25):
                        break
                dirs.append(direction)
            if len(dirs)!=len(radial):
                continue
            if np.min(np.sum(np.asarray(dirs[1:])*np.asarray(dirs[:-1]),axis=1))<math.cos(math.radians(8.)):
                continue
            g=Guide("hole",patch,{patch})
            for z in _steps(HOLE_DEPTH_MM,HOLE_IN_STEP_MM):
                g.add(entry+z*inward,inward,True,"insert",True)
            # The complete hole-method trajectory is spray-on, including
            # insertion, orientation and radial extension before the orbit.
            g.add(center,dirs[0],True,"orient",True)
            g.add(center+r*radial[0],dirs[0],True,"extend",True)
            sparse=max(12,int(math.ceil(2*math.pi*r/max(20.,6*spacing))))
            controls=set(np.linspace(0,n,sparse+1).round().astype(int))
            for k,(u,a) in enumerate(zip(radial,dirs)):
                g.add(center+r*u,a,True,"ring",k in controls)
            g.add(center,dirs[-1],True,"recenter",True)
            g.add(center,inward,True,"orient",True)
            for z in HOLE_DEPTH_MM-_steps(HOLE_DEPTH_MM,HOLE_OUT_STEP_MM):
                if z==HOLE_DEPTH_MM:continue
                g.add(entry+z*inward,inward,True,"withdraw",True)
            route=g.result(radius_mm=float(r),axis=inward,center_mm=center,
                entrance_mm=entry,depth_mm=HOLE_DEPTH_MM,radius_search_step_mm=1.)
            examined+=1
            ok,num=_interpolate_checks(route,surface,event,spatial=min(spacing,2.5),
                                       spray_check=spray_check,spray_check_phases={"ring"})
            if ok:
                route.update(gun_samples=num,radius_candidates_checked=examined)
                return route
    raise ValueError(f"Hole {patch}: no complete collision-checked 25 mm insertion, ring and withdrawal at the configured spray distance. No partial route retained.")


def selected_hole_entrance(bore, view, patch):
    """Resolve the CAD rim on the viewing side, never a fitted-axis default.

    Perspective views use the eye relative to the bore midpoint; parallel
    views use the viewing ray (camera position is arbitrary in that mode).
    All coordinates are product-local, so installation yaw cannot flip results.
    """
    message=(f"Hole {patch}: entry side is ambiguous. Look into the intended "
             "entrance and select the surface again, or use Set Hole entry from view.")
    if view is None:
        raise ValueError(message)
    axis=np.asarray(bore["axis"],float)
    origin=np.asarray(bore["origin"],float)
    midpoint=origin+.5*(bore["lo"]+bore["hi"])*axis
    toward_eye=(-np.asarray(view["direction"],float) if view["parallel"] else
                np.asarray(view["position_mm"],float)-midpoint)
    length=np.linalg.norm(toward_eye)
    if toward_eye.shape!=(3,) or not np.isfinite(length) or length<1e-9:
        raise ValueError(message)
    alignment=float(toward_eye@axis/length)
    # Near-side-on views do not express a reliable choice of entrance.
    if abs(alignment)<.05:
        raise ValueError(message)
    high=alignment>0
    return origin+(bore["hi"] if high else bore["lo"])*axis, -axis if high else axis


def _hole_orbit(patch, entry, inward, basis, r, spacing, event, available_depth):
    """Original exact insertion, 5° orbit, recenter and withdrawal."""
    center=entry+HOLE_DEPTH_MM*inward
    tilt=math.radians(HOLE_PREVIEW_TILT_FROM_AXIS_DEG)
    n=max(144,int(math.ceil(2*math.pi*r/min(2.5,spacing))))
    if n+20>MAX_KNOTS:raise ValueError("Hole preview exceeds waypoint budget.")
    theta=np.linspace(0,2*math.pi,n+1)
    radial=np.column_stack((np.cos(theta),np.sin(theta)))@basis.T
    # Almost axial spray; the small radial component points toward the
    # cylindrical inner wall, not back toward the orbit center.
    dirs=math.cos(tilt)*inward+math.sin(tilt)*radial
    g=Guide("hole",patch,{patch})
    for z in _steps(HOLE_DEPTH_MM,HOLE_IN_STEP_MM):
        g.add(entry+z*inward,inward,True,"insert",True)
    g.add(center,dirs[0],True,"orient",True)
    g.add(center+r*radial[0],dirs[0],True,"extend",True)
    sparse=max(12,int(math.ceil(2*math.pi*r/max(20.,6*spacing))))
    controls=set(np.linspace(0,n,sparse+1).round().astype(int))
    for k,(u,a) in enumerate(zip(radial,dirs)):
        _check(event)
        g.add(center+r*u,a,True,"ring",k in controls)
    g.add(center,dirs[-1],True,"recenter",True)
    g.add(center,inward,True,"orient",True)
    for z in HOLE_DEPTH_MM-_steps(HOLE_DEPTH_MM,HOLE_OUT_STEP_MM):
        if z!=HOLE_DEPTH_MM:g.add(entry+z*inward,inward,True,"withdraw",True)
    return g.result(radius_mm=float(r),axis=inward,center_mm=center,
        entrance_mm=entry,depth_mm=HOLE_DEPTH_MM,tilt_from_orbit_plane_deg=90.-HOLE_PREVIEW_TILT_FROM_AXIS_DEG,
        tilt_from_bore_axis_deg=HOLE_PREVIEW_TILT_FROM_AXIS_DEG,geometry_only=True,
        coverage_evaluated=False,gun_checked=False,radius_verified=False,
        entrance_selection="selected_view",entrance_depth_available_mm=available_depth)



def hole_preview_guide(v,f,labels,allowed,patch,cross,norms,profile,spacing,event,entry_view=None):
    """Maximize the fixed-depth circular route using the whole CAD and gun.

    Radius is the largest verified candidate on a descending 0.5 mm grid,
    refined locally to 0.05 mm. Expanded gun cylinders include the configured
    clearance and an interpolation margin, not the spray standoff. No spray
    ray or coating coverage claim is made for the nearly axial orientation.
    """
    from core.fast_paint_coverage import VTKSurface
    _check(event)
    ids=_whole_patch(labels,allowed,patch)
    ids=ids[norms[ids]>0]
    bore=detect_bore(v,f,ids,cross,norms)
    if not bore or not bore["complete"] or bore.get("interrupted"):
        bore=_coaxial_openings(v,f,ids,cross,norms)
    if not bore:
        raise ValueError(f"Hole {patch}: select an inner bore with identifiable circular entrance rims to determine its axis.")
    entry,inward=selected_hole_entrance(bore,entry_view,patch)
    center=entry+HOLE_DEPTH_MM*inward
    tilt=math.radians(HOLE_PREVIEW_TILT_FROM_AXIS_DEG)
    clearance=float(profile.get("gun_collision_clearance_mm",2.))
    length=float(profile.get("nozzle_length_mm",25.))+float(profile.get("gun_body_length_mm",220.))
    diameter=float(profile.get("gun_body_diameter_mm",45.))
    orifice=float(profile.get("nozzle_orifice_mm",1.4))
    if not np.isfinite([clearance,length,diameter,orifice]).all() or min(clearance,length,diameter,orifice)<0:
        raise ValueError("Invalid hole spray-gun dimensions or clearance.")
    # For normalized linear axis interpolation the angular speed over a
    # segment of at most 5° is bounded by 2*tan(delta/2). Add a small factor
    # to the half-sample angle and a chord-sag margin for the circular path.
    arm=length+max(diameter/2,orifice)+clearance
    margin=HOLE_COLLISION_STEP_MM/2+arm*math.radians(HOLE_COLLISION_ANGLE_DEG)*.51+.05
    surface=VTKSurface(v,f,profile,1.,solid_gun=True,envelope_padding_mm=clearance+margin)
    # Any feasible radial extension must keep the gun centerline inside
    # the entry rim when it crosses that plane. For a short gun wholly
    # inside the cavity, bound by the selected bore's actual radial extent.
    R=float(bore["radius"])
    available_depth=float(bore["hi"]-bore["lo"])
    if length>=HOLE_DEPTH_MM/math.cos(tilt):
        upper=R+HOLE_DEPTH_MM*math.tan(tilt)+max(.05,.005*R)
    else:
        vertices=v[np.unique(f[ids])]-center
        upper=max(R,float(np.linalg.norm(vertices@bore["basis"],axis=1).max()))
    if not math.isfinite(upper) or upper<=0:
        raise ValueError(f"Hole {patch}: invalid radius bound.")
    # The centerline phases are invariant. Check those first so an obstructed
    # entrance cannot be reported as a successful smaller-radius orbit.
    def check(route):
        return _interpolate_checks(route,surface,event,spatial=HOLE_COLLISION_STEP_MM,
                                   angle_deg=HOLE_COLLISION_ANGLE_DEG)
    center_route=_hole_orbit(patch,entry,inward,bore["basis"],0.,spacing,event,available_depth)
    keep=np.asarray(center_route["phases"])!="ring"
    center_route={**center_route,**{k:np.asarray(center_route[k])[keep] for k in ("nozzle_mm","direction","spray_on")}}
    ok,_=check(center_route)
    if not ok:
        raise ValueError(f"Hole {patch}: gun assembly or clearance blocked even on the centered 25 mm insertion path.")
    evaluated=0
    def test(r):
        nonlocal evaluated
        _check(event)
        evaluated+=1
        radial=bore["basis"][:,0]
        direction=math.cos(tilt)*inward+math.sin(tilt)*radial
        # Reject an impossible seam before constructing the dense guide.
        if surface.collides(center+r*radial,direction):return None
        route=_hole_orbit(patch,entry,inward,bore["basis"],r,spacing,event,available_depth)
        ok,num=check(route)
        if not ok:return None
        route["gun_samples"]=num
        return route
    previous=upper
    best=None
    # Descend across all candidate radii rather than assuming arbitrary
    # casting geometry has a globally monotonic feasibility predicate.
    for r in sorted(set(np.r_[np.arange(upper,0.,-HOLE_RADIUS_SEARCH_STEP_MM),min(upper,HOLE_RADIUS_REFINE_MM)]),reverse=True):
        if r<=0:continue
        candidate=test(float(r))
        if candidate is not None:
            best=candidate
            # Inspect the preceding coarse interval at a fine grid, high
            # to low. No global binary-search assumption.
            for fine in np.arange(previous-HOLE_RADIUS_REFINE_MM,r+1e-9,-HOLE_RADIUS_REFINE_MM):
                if fine<=r:break
                refined=test(float(fine))
                if refined is not None:
                    best=refined
                    break
            break
        previous=float(r)
    if best is None:
        raise ValueError(f"Hole {patch}: no positive complete collision-checked orbit at the selected 25 mm depth.")
    best.update(gun_checked=True,radius_verified=True,diameter_mm=2*best["radius_mm"],
        radius_candidates_checked=evaluated,radius_search_step_mm=HOLE_RADIUS_SEARCH_STEP_MM,
        radius_refine_mm=HOLE_RADIUS_REFINE_MM,radius_upper_bound_mm=float(upper),
        gun_clearance_mm=clearance,interpolation_margin_mm=margin)
    return best


def design_special_guides(v,f,labels,allowed,selected,methods,groups,profile,spacing,event,progress,*,hole_entry_views=None,side_view=None,side_conveyor=None,side_preview_only=False):
    """Generate checked Hole guides and independent or combined Flange methods."""
    from core.fast_paint_coverage import VTKSurface
    from core.standard_waypoints import progress_event
    cross,norms=_mesh_geometry(v,f)
    surface=VTKSurface(v,f,profile,1.,solid_gun=True) if any(methods.get(q) in FLANGE_METHODS or methods.get(q)=="visible_side" for q in selected) else None
    d=float(profile["standoff_mm"])
    footprint=2*d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    pitch=footprint*(1-float(profile["overlap_percent"])/100)
    if not np.isfinite([d,footprint,pitch,spacing]).all() or d<50 or pitch<=0 or spacing<=0:
        raise ValueError("Invalid special-pattern spray settings.")
    routes=[]; consumed=set(); groups=dict(groups)
    sides={p for p in selected if methods.get(p)=="visible_side"}
    if sides:
        if side_preview_only:
            from core.visible_side_preview import generate_reciprocating_preview
            side_routes,visible=generate_reciprocating_preview(v,f,labels,allowed,sides,groups,profile,spacing,side_view,surface,event)
        else:
            # Production/ATX retains its existing conveyor-synchronous generator.
            from core.visible_side_conveyor import generate
            side_routes,visible=generate(v,f,labels,allowed,sides,groups,profile,spacing,side_view,
                surface,event,progress,side_conveyor)
        for g in side_routes:g.pop("_visible_witnesses",None)
        routes.extend(side_routes);consumed.update(sides)
        for p in sides-visible:groups.pop(p,None)
        progress_event(progress,"geometry",f"Camera scope: {len(visible)} visible selected side patches; {len(sides-visible)} hidden patches excluded.")
    for patch in sorted(selected):
        if patch in consumed:continue
        kind=methods.get(patch)
        if kind not in SPECIAL_METHODS:continue
        _check(event)
        if kind=="hole":
            progress_event(progress,"geometry",f"Hole {patch}: maximizing complete-gun collision-free 25 mm orbit.")
            route=hole_preview_guide(v,f,labels,allowed,patch,cross,norms,profile,spacing,event,
                entry_view=(hole_entry_views or {}).get(patch))
            progress_event(progress,"geometry",f"Hole {patch}: verified orbit diameter {route['diameter_mm']:.2f} mm; {route['radius_candidates_checked']} radius candidates.")
        else:
            paired_rims=set()
            if kind=="flange":
                # If the selected outer rim belongs to this selected front and
                # shares its normalized Flange group, design both surfaces as
                # one rounded-offset path. Do not ask a generic endpoint
                # connector to invent the 90-degree front/rim transition.
                try:
                    whole_fit=recognize_flange(v,f,labels,allowed,patch,cross,norms)
                except ValueError:
                    whole_fit=None
                if whole_fit is not None:
                    paired_rims={q for q in whole_fit["side_patches"]
                        if q in selected and methods.get(q)=="flange_side"
                        and int(groups.get(q,-1))==int(groups[patch])}
                if paired_rims:
                    fit=dict(whole_fit,patches={patch,*paired_rims},side_patches=set(paired_rims))
                else:
                    fit=recognize_flange_face(v,f,labels,allowed,patch,cross,norms)
            else:
                fit=recognize_flange_side(v,f,labels,allowed,patch,cross,norms)
            if consumed & fit["patches"]:raise ValueError("Overlapping flange-side selections.")
            allowed_methods={"flange","flange_side"} if paired_rims else {kind}
            for q in fit["patches"]:
                if q in methods and methods[q] not in allowed_methods:
                    raise ValueError(f"Flange rim {q} has a conflicting explicit painting method.")
                groups[q]=groups[patch]
            if kind=="flange_side" or paired_rims:
                # Full angular and axial side occupancy; no fabricated rim.
                for z in np.linspace(.05,.95,5)*fit["thickness"]:
                    center=fit["center"]-z*fit["axis"]
                    for t in np.linspace(0,2*math.pi,145)[:-1]:
                        _check(event)
                        u=fit["basis"]@np.array([math.cos(t),math.sin(t)])
                        hit=surface.first_hit(center+u*(fit["radius"]+1),center+u*(fit["radius"]*.95))
                        if hit is None or labels[int(hit[1])] not in fit["side_patches"]:
                            raise ValueError(f"Flange Side Surface {patch}: outer rim is not continuous at sampled depth.")
            spray_check=make_spray_check(v,f,labels,allowed,fit["patches"],profile,surface,"flange" if paired_rims else kind)
            route=None
            tilts=((90.,85.,80.,75.,65.,55.,45.) if kind=="flange_side" or paired_rims else (90.,))
            for tilt in tilts:
                candidate=flange_guide(fit,patch,d,footprint,pitch,spacing,event,
                    side_tilt_deg=tilt,kind=kind,include_side=bool(paired_rims))
                ok,num=_interpolate_checks(candidate,surface,event,spatial=min(spacing,2.5),spray_check=spray_check)
                if ok:
                    route=candidate
                    break
            if route is None:
                raise ValueError(f"{kind} {patch}: no complete guide passes sampled gun collision and spray clearance checks.")
            route["gun_samples"]=num
            route["_flange_fit"]=fit
            if paired_rims:
                route["connected_stroke_count"]=1+len(paired_rims)
                progress_event(progress,"geometry",
                    f"Flange {patch}: one continuous front/rim guide, {route['face_passes']} face and {route['side_passes']} rim passes.")
            else:
                progress_event(progress,"geometry",
                    f"{kind} {patch}: independent guide, {route['face_passes']} face and {route['side_passes']} side passes.")
        routes.append(route)
        consumed.update(route["surface_ids"])
    return routes,consumed,groups,surface


def sample_special_coverage(route, surface, points, ids, cross, norms, labels,
                            profile, event, backend):
    """Evaluate the full swept guide using existing CAD cone/visibility logic.

    No credit to another patch or through an occluder. Only active spray
    phases contribute. This is sampled geometric coverage, not measured film.
    """
    from core.fast_paint_coverage import cone_hit_indices
    eligible=np.flatnonzero(np.isin(labels[ids],route["surface_ids"]))
    hit_mask=np.zeros(len(eligible),bool)
    if not len(eligible):
        return eligible
    p=points[eligible]; face_ids=ids[eligible]; tree=cKDTree(p)
    d=float(profile["standoff_mm"])
    tangent=math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    axial=d*math.sqrt(1+tangent*tangent)*1.15
    normals=cross/np.maximum(norms[:,None],1e-30)
    def cancel(): _check(event)
    for nozzle,axis,active in zip(route["nozzle_mm"],route["direction"],route["spray_on"]):
        cancel()
        if not active:continue
        hit=cone_hit_indices(nozzle,axis,p,face_ids,normals,tree,hit_mask,tangent,axial,
                             axial*math.sqrt(1+tangent*tangent),surface,cancel,backend=backend)
        hit_mask[hit]=True
        if hit_mask.all():break
    return eligible[hit_mask]
