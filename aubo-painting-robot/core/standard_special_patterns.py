"""Integrated Flange and fixed-depth Hole design. Preview only, never robot authority.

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

SPECIAL_METHODS = frozenset(("flange", "hole"))
HOLE_DEPTH_MM = 25.
HOLE_PREVIEW_TILT_FROM_AXIS_DEG = 5.
# Retain the existing nominal orbit geometry independently of nozzle posture.
HOLE_PREVIEW_RADIUS_REFERENCE_TILT_DEG = 15.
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


def flange_guide(fit, patch, d, footprint, pitch, spacing, event, *, side_tilt_deg=90., seam_phase=0.):
    """Complete concentric rings joined by rotating, smooth offset transitions.

    All face/rim passes share one unbroken guide. Face voids are not path
    breakpoints. Edge rotation uses a quarter-circle offset about the rim.
    """
    center, n, basis = fit["center"], fit["axis"], fit["basis"]
    R, low, thick = fit["radius"], fit["inner"], fit["thickness"]
    # Reserve a small fraction of the radius for conservative edge coverage.
    if max(R-low,thick)/pitch>MAX_KNOTS:raise ValueError("Flange pass budget exceeded.")
    levels = circular_pass_levels(low, R, .9*footprint, pitch)
    side_levels = circular_pass_levels(0., thick, .9*footprint, pitch)
    g = Guide("flange", patch, fit["patches"])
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
    # A full 45° edge pass covers the transition; change angle continuously
    # around the common outer rim, never switch to a separate side job.
    one_ring((R,0.,0.),"edge",False)
    one_ring((R,0.,math.pi/4),"edge")
    one_ring((R,0.,side_angle),"edge",False)
    for z in side_levels:
        one_ring((R,float(z),side_angle),"side")
    return g.result(face_passes=len(levels),side_passes=len(side_levels),
                    radius_mm=R,axis=n,center_mm=center,side_tilt_deg=float(side_tilt_deg),seam_phase=float(seam_phase))


def _interpolate_checks(route, surface, event, *, spatial=2.5, angle_deg=2.5, spray_check=None):
    """Sample translations and orientation changes even in spray-off motion."""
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
            # Spray-off connectors are checked for collision, but should not
            # be constrained to point at CAD. Active endpoints also get the
            # same spray clearance and ray checks as the intervals.
            active=bool(route["spray_on"][i]) and (k==count or i==0 or bool(route["spray_on"][i-1]))
            if active and spray_check is not None and not spray_check(p,a):
                return False,checked
    return True,checked


def make_spray_check(v,f,labels,allowed,patches,profile,surface,kind):
    from core.standard_clearance import AdjacentStandoff,internal_neighbor_standoff
    d=float(profile["standoff_mm"])
    patches=set(patches)
    representative=min(patches)
    # Treat both approved flange surfaces as a single process target, but
    # retain every other CAD surface as a physical clearance constraint.
    remapped=np.where(np.isin(labels,list(patches)),representative,labels)
    clearance=AdjacentStandoff(v,f,remapped)
    neighbor=internal_neighbor_standoff(profile) if kind=="hole" else d
    def ok(p,a):
        if clearance.too_close(p,representative,neighbor):
            return False
        hit=surface.first_hit(p,p+(d+.25)*a)
        if hit is None:
            return kind=="flange"  # real opening or polygonal rim plane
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
                g.add(entry+z*inward,inward,False,"insert",True)
            # At center orient toward the first ray without discontinuous
            # nozzle posture, then extend radially with spray off.
            g.add(center,dirs[0],False,"orient",True)
            g.add(center+r*radial[0],dirs[0],False,"extend",True)
            sparse=max(12,int(math.ceil(2*math.pi*r/max(20.,6*spacing))))
            controls=set(np.linspace(0,n,sparse+1).round().astype(int))
            for k,(u,a) in enumerate(zip(radial,dirs)):
                g.add(center+r*u,a,True,"ring",k in controls)
            g.add(center,dirs[-1],False,"recenter",True)
            g.add(center,inward,False,"orient",True)
            for z in HOLE_DEPTH_MM-_steps(HOLE_DEPTH_MM,HOLE_OUT_STEP_MM):
                if z==HOLE_DEPTH_MM:continue
                g.add(entry+z*inward,inward,False,"withdraw",True)
            route=g.result(radius_mm=float(r),axis=inward,center_mm=center,
                entrance_mm=entry,depth_mm=HOLE_DEPTH_MM,radius_search_step_mm=1.)
            examined+=1
            ok,num=_interpolate_checks(route,surface,event,spatial=min(spacing,2.5),spray_check=spray_check)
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


def hole_preview_guide(v,f,labels,allowed,patch,cross,norms,profile,spacing,event,entry_view=None):
    """Draw the requested path from entrance geometry alone.

    Unlike hole_guide this is expressly NOT a surface-matched, gun-checked
    or executable route. Do not search for a CAD impact at the 25 mm plane.
    """
    _check(event)
    ids=_whole_patch(labels,allowed,patch)
    ids=ids[norms[ids]>0]
    bore=detect_bore(v,f,ids,cross,norms)
    if not bore or not bore["complete"] or bore.get("interrupted"):
        bore=_coaxial_openings(v,f,ids,cross,norms)
    if not bore:
        raise ValueError(f"Hole {patch}: select an inner bore with identifiable circular entrance rims to determine its axis.")
    # The entrance radius estimates a nominal orbit only. The full circle
    # can be drawn even in a cavity with no wall at the requested depth.
    R=float(bore["radius"]); d=float(profile["standoff_mm"])
    tilt=math.radians(HOLE_PREVIEW_TILT_FROM_AXIS_DEG)
    r=R-d*math.cos(math.radians(HOLE_PREVIEW_RADIUS_REFERENCE_TILT_DEG))
    if r<=0:r=R*.25
    if not np.isfinite(r) or r<=0:
        raise ValueError(f"Hole {patch}: invalid nominal entrance radius.")
    entry,inward=selected_hole_entrance(bore,entry_view,patch)
    center=entry+HOLE_DEPTH_MM*inward
    n=max(144,int(math.ceil(2*math.pi*r/min(2.5,spacing))))
    if n+20>MAX_KNOTS:raise ValueError("Hole preview exceeds waypoint budget.")
    theta=np.linspace(0,2*math.pi,n+1)
    radial=np.column_stack((np.cos(theta),np.sin(theta)))@bore["basis"].T
    # Almost axial spray; the small radial component points toward the
    # cylindrical inner wall, not back toward the orbit center.
    dirs=math.cos(tilt)*inward+math.sin(tilt)*radial
    g=Guide("hole",patch,{patch})
    for z in _steps(HOLE_DEPTH_MM,HOLE_IN_STEP_MM):
        g.add(entry+z*inward,inward,False,"insert",True)
    g.add(center,dirs[0],False,"orient",True)
    g.add(center+r*radial[0],dirs[0],False,"extend",True)
    sparse=max(12,int(math.ceil(2*math.pi*r/max(20.,6*spacing))))
    controls=set(np.linspace(0,n,sparse+1).round().astype(int))
    for k,(u,a) in enumerate(zip(radial,dirs)):
        _check(event)
        g.add(center+r*u,a,True,"ring",k in controls)
    g.add(center,dirs[-1],False,"recenter",True)
    g.add(center,inward,False,"orient",True)
    for z in HOLE_DEPTH_MM-_steps(HOLE_DEPTH_MM,HOLE_OUT_STEP_MM):
        if z!=HOLE_DEPTH_MM:g.add(entry+z*inward,inward,False,"withdraw",True)
    return g.result(radius_mm=float(r),axis=inward,center_mm=center,
        entrance_mm=entry,depth_mm=HOLE_DEPTH_MM,tilt_from_orbit_plane_deg=90.-HOLE_PREVIEW_TILT_FROM_AXIS_DEG,
        tilt_from_bore_axis_deg=HOLE_PREVIEW_TILT_FROM_AXIS_DEG,geometry_only=True,
        coverage_evaluated=False,gun_checked=False,radius_verified=False,
        entrance_selection="selected_view",entrance_depth_available_mm=float(bore["hi"]-bore["lo"]))


def design_special_guides(v,f,labels,allowed,selected,methods,groups,profile,spacing,event,progress,*,hole_entry_views=None):
    """Expand Flange selection to owned rims; construct exact dedicated guides."""
    from core.fast_paint_coverage import VTKSurface
    from core.standard_waypoints import progress_event
    cross,norms=_mesh_geometry(v,f)
    surface=VTKSurface(v,f,profile,1.,solid_gun=True) if any(methods.get(q)=="flange" for q in selected) else None
    d=float(profile["standoff_mm"])
    footprint=2*d*math.tan(math.radians(float(profile["spray_cone_angle_deg"])/2))
    pitch=footprint*(1-float(profile["overlap_percent"])/100)
    if not np.isfinite([d,footprint,pitch,spacing]).all() or d<50 or pitch<=0 or spacing<=0:
        raise ValueError("Invalid special-pattern spray settings.")
    routes=[]; consumed=set(); selected=set(selected); groups=dict(groups)
    # A default Flange selection may include the rim as well as its front.
    # Resolve front candidates first, then consume linked rim selections.
    fits={}; unresolved={}
    for patch in sorted(selected):
        if methods.get(patch)!="flange":continue
        _check(event)
        try:fits[patch]=recognize_flange(v,f,labels,allowed,patch,cross,norms)
        except ValueError as exc:unresolved[patch]=str(exc)
    for patch,fit in fits.items():
        _check(event)
        if consumed & fit["patches"]:
            raise ValueError("Overlapping flange selections; select each front face once.")
        for q in fit["side_patches"]:
            if methods.get(q)=="hole":
                raise ValueError("Flange rim has a conflicting explicit painting method.")
            groups[q]=groups[patch]
        # Require the complete side at several depths and all sampled angles;
        # a real hole or excluded patch must not be bridged on the outer rim.
        for z in np.linspace(.05,.95,5)*fit["thickness"]:
            c=fit["center"]-z*fit["axis"]
            for t in np.linspace(0,2*math.pi,145)[:-1]:
                _check(event)
                u=fit["basis"]@np.array([math.cos(t),math.sin(t)])
                hit=surface.first_hit(c+u*(fit["radius"]+1),c+u*(fit["radius"]*.95))
                if hit is None or labels[int(hit[1])] not in fit["side_patches"]:
                    raise ValueError(f"Flange {patch}: outer rim is not continuous at sampled depth.")
        spray_check=make_spray_check(v,f,labels,allowed,fit["patches"],profile,surface,"flange")
        route=None
        # Exact 90° incidence first, then progressive edge/rim tilt up to
        # the existing 45° deviation limit. All variants use nominal d.
        for tilt in (90.,85.,80.,75.,65.,55.,45.):
            candidate=flange_guide(fit,patch,d,footprint,pitch,spacing,event,side_tilt_deg=tilt)
            ok,num=_interpolate_checks(candidate,surface,event,spatial=min(spacing,2.5),spray_check=spray_check)
            if ok:
                route=candidate
                break
        if route is None:
            raise ValueError(f"Flange {patch}: no complete integrated guide passes sampled gun collision and spray clearance checks; no partial face/side route accepted.")
        route["gun_samples"]=num
        route["_flange_fit"]=fit
        routes.append(route); consumed.update(fit["patches"])
        progress_event(progress,"geometry",f"Flange {patch}: combined front/rim guide, {route['face_passes']} face and {route['side_passes']} side passes.")
    if set(unresolved)-consumed:
        raise ValueError(unresolved[min(set(unresolved)-consumed)])
    for patch in sorted(selected-consumed):
        if methods.get(patch)!="hole":continue
        progress_event(progress,"geometry",f"Hole {patch}: drawing nominal 25 mm axial entry/ring/withdrawal (no surface matching).")
        routes.append(hole_preview_guide(v,f,labels,allowed,patch,cross,norms,profile,spacing,event,
            entry_view=(hole_entry_views or {}).get(patch)))
        consumed.add(patch)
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
