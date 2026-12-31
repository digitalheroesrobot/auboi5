"""Read-only ATXXX touch-up proposals. No AT4/AT5 or execution credentials."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.atxxx import ROBOTS
from core.fast_paint_coverage import VTKSurface
from core import side_motion


def regions(triangles, labels, bits, area):
    """Vertex-connected missed tiles within a CAD patch, including split edges."""
    missing = np.flatnonzero(bits == 0)
    if not missing.size:
        return []
    vertices = np.round(triangles[missing].reshape(-1,3), 6)
    keys = np.column_stack((np.repeat(labels[missing],3),vertices))
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    # Connect via vertices instead of building a clique at each shared corner.
    n = len(missing)
    graph = coo_matrix((np.ones(3*n,bool),(np.repeat(np.arange(n),3),n+ids.ravel())),
                       shape=(n+ids.max()+1,)*2)
    _, group = connected_components(graph,directed=False)
    order = np.argsort(group[:n])
    parts = np.split(missing[order],np.flatnonzero(np.diff(group[order]))+1)
    return sorted(parts,key=lambda cells:-area[cells].sum())


def _station(track, profile, vertices, faces):
    from core.aubo_workplace import validate_base
    z = track["_station"]
    frame = validate_base(z["product"])
    base = validate_base(z["ml_robot_base"])
    cfg = dict(zip(z["ml_condition_names"],z["ml_conditions"]))
    known = dict(zip(z["ml_condition_names"],z["ml_condition_known"]))
    keys = ("conveyor_mm_s","requested_mm_s","maximum_mm_s","x_min_m","x_max_m")
    if not all(known.get(k) and np.isfinite(cfg[k]) for k in keys):
        raise ValueError("Missing conveyor or spray speed settings")
    speed, requested, maximum, lo, hi = (cfg[k] for k in keys)
    x = z["ml_origin_x_mm"]
    t = z["ml_time_s"]
    if (min(speed,requested,maximum)<=0 or x.shape!=t.shape or
            not np.allclose(x-x[0],speed*(t-t[0]),atol=.01,rtol=0)
            or x[0]<lo*1000-.01 or x[-1]>hi*1000+.01):
        raise ValueError("Inconsistent conveyor clock")
    motion = dict(workspace_x_min_m=lo,workspace_x_max_m=hi,workspace_conveyor_speed_mm_s=speed)
    surface = VTKSurface(vertices,faces,profile,1.,solid_gun=True,
                         envelope_padding_mm=profile.get("gun_collision_clearance_mm",2.))
    # Require the central spray ray to hit a facing CAD face at knots and midpoints.
    tri = vertices[faces]
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    surface.cavity_normals = normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    # Reserve paint groups only. AT5 must rebuild both transfers around an insertion.
    windows = [(x[0],x[-1])]
    if "world_x_m" in z and "group_id" in z:
        ids = z["group_id"]
        gx = z["world_x_m"]*1000
        if gx.shape != ids.shape or not len(gx) or not np.all(np.diff(gx)>0):
            raise ValueError("Invalid AT4 group clock")
        windows = [(a[0],a[-1]) for a in np.split(gx,np.flatnonzero(np.diff(ids))+1)]
        if not np.allclose([windows[0][0],windows[-1][1]],x[[0,-1]],atol=.01,rtol=0):
            raise ValueError("AT4 and replay clocks differ")
    nominal = float(profile["standoff_mm"])
    return dict(windows=windows, maximum=maximum, profile=profile, identity=str(z.get("ml_robot_model","")),frame=frame,base=base,motion=motion,rate=min(requested,maximum),
                span=[x[0],x[-1]],tree=cKDTree(track["points"]),surface=surface,
                cone=track["cone"],depth=nominal if 50 <= nominal <= 150 else 80.)


def _starts(windows, lo, hi, speed, duration):
    """Interleave edge, internal and progressively more distant placements."""
    ordered = sorted(windows)
    gaps = [(ordered[-1][1],hi),(lo,ordered[0][0])]
    gaps += [(a[1],b[0]) for a,b in zip(ordered,ordered[1:])]
    spans = [(a+(0 if i==1 else .5*speed), b-speed*duration-(0 if i==0 else .5*speed))
             for i,(a,b) in enumerate(gaps)]
    seen=set()
    for fraction in (0.,1.,.5,.25,.75,.125,.875,.375,.625):
        for i,(a,b) in enumerate(spans):
            if b<a:
                continue
            start = b-fraction*(b-a) if i==1 else a+fraction*(b-a)
            if round(start,6) not in seen:
                seen.add(round(start,6))
                yield start


def _raster(cells, points, normals, area, pitch, reverse=False):
    """Fit a local tangent patch. Clip each row at gaps and leave folds for re-aiming."""
    center,normal,tangent = _stroke(cells,points,normals,area)
    across = np.cross(normal,tangent)
    delta = points[cells]-center
    good = (normals[cells]@normal>.94) & (abs(delta@normal)<max(2.,pitch*.12))
    uv = delta[good] @ np.column_stack((tangent,across))
    v = uv[:,1]
    count = max(1,int(np.ceil(np.ptp(v)/pitch)))
    labels = np.minimum(count-1,((v-v.min())/max(np.ptp(v),1e-9)*count).astype(int))
    rows=[]
    for row in np.unique(labels):
        band = uv[labels==row]
        ordered = band[band[:,0].argsort()]
        parts=np.split(ordered,np.flatnonzero(np.diff(ordered[:,0])>pitch)+1)
        backwards=bool(len(rows)%2)^reverse
        for part in parts[::-1] if backwards else parts:
            a,b=part[0,0],part[-1,0]
            origin=center+tangent*((a+b)/2)+across*np.mean(part[:,1])
            rows.append((origin,normal,-tangent if backwards else tangent,max(1.,(b-a)/2)))
    # Align neighbouring ends to the shorter row, leaving unsupported
    # protrusions for a later pass instead of crossing outside the patch.
    for k in range(1,len(rows)):
        a,na,da,ha=rows[k-1]
        b,nb,db,hb=rows[k]
        delta=(b-hb*db)-(a+ha*da)
        trim=float(delta@da)
        gap=np.linalg.norm(delta-trim*da)
        if (da@db>-.999 or gap>pitch*1.5 or gap<6 or
                abs(trim)>min(ha,hb,pitch)):
            break
        if trim<0:
            rows[k-1]=(a+da*trim/2,na,da,ha+trim/2)
        else:
            rows[k]=(b+db*trim/2,nb,db,hb-trim/2)
    return rows


def _sweep(rows,rate):
    """Join adjacent parallel strokes with tangent semicircles at constant arc speed."""
    center,_,direction,half=rows[0]
    start=center-half*direction
    end=center+half*direction
    pieces=[(2*half,start,direction,None)]
    for center,_,axis,width in rows[1:]:
        next_start=center-width*axis
        delta=next_start-end
        radius=np.linalg.norm(delta)/2
        if (axis@direction>-.999 or radius<3 or abs(delta@direction)>1e-5
                or len(pieces)>=15):
            break
        pieces.extend([(np.pi*radius,end,direction,delta/2),(2*width,next_start,axis,None)])
        direction,end=axis,center+width*axis
    length=sum(p[0] for p in pieces)
    duration=length/rate
    count=max(3,int(np.ceil(duration/.01))+1)
    if count>30000:
        return None
    t=np.linspace(0,duration,count)
    out=np.empty((count,3))
    offset=0.
    for k,(size,start,direction,radial) in enumerate(pieces):
        mask=(t*rate>=offset)&((t*rate<offset+size) if k<len(pieces)-1 else True)
        d=(t[mask]*rate-offset)[:,None]
        if radial is None:
            out[mask]=start+d*direction
        else:
            theta=d*np.pi/size
            out[mask]=start+(1-np.cos(theta))*radial+np.sin(theta)*direction*size/np.pi
        offset+=size
    return out,duration


def _tcp_peak(track, station, model, stop):
    """Sample the same natural joint spline and product-relative speed as AT4."""
    from AT4_Planner import sample_times
    from Compute_Backend import batch_fk_cpu
    from Painting_Timing import PlanRejected
    from scipy.interpolate import BPoly, CubicSpline

    clock=track["time"]-track["time"][0]
    joints=track["joints_rad"]
    spline=BPoly.from_power_basis(CubicSpline(clock,joints,bc_type="natural"))
    conveyor=station["motion"]["workspace_conveyor_speed_mm_s"]/1000.
    velocity=station["base"][0,:3]*conveyor
    length=np.linalg.norm(np.diff(track["points"],axis=0),axis=1).sum()
    plan=dict(times=clock,positions=joints,spline=spline,duration=clock[-1],paint=True,
              cruise_speed=length/clock[-1]/1000.,_at4_source_times=clock)
    try:
        samples=sample_times(plan,conveyor)
    except PlanRejected:
        # A slower clock cannot fix an exhausted dense sample budget.
        return np.inf
    peak=0.
    for offset in range(0,len(samples),512):
        stop()
        t=samples[offset:offset+512]
        _,_,jac,_=batch_fk_cpu(model,spline(t),stop)
        relative=np.einsum("ijk,ik->ij",jac,spline(t,1))-velocity
        speeds=np.linalg.norm(relative,axis=1)
        if not np.isfinite(speeds).all():
            return np.inf
        peak=max(peak,float(speeds.max()))
    return 1000.*peak


def _solve(station, rows, tools, stop, admit=None, progress=None):
    """Retime only this proposed pass. Leave all reserved windows immutable."""
    from Painting_Timing import SIDE_MAX_SPEED_M_S
    cap=min(station["maximum"],1000.*SIDE_MAX_SPEED_M_S)
    start=.99*cap
    requested=min(station["rate"],start)
    rate=start if admit is not None else requested
    for trial in range(5):
        stop()
        # Rebuild the sweep, X windows, moving IK, spline and clearance checks.
        track=_solve_at_rate(dict(station,rate=rate),rows,tools,stop,admit)
        if track is None:
            if rate<=requested:
                return None
            rate=requested
            continue
        peak=_tcp_peak(track,station,tools[0],stop)
        if not np.isfinite(peak):
            return None
        if peak<=cap:
            track.update(planned_rate_mm_s=rate,peak_tcp_mm_s=peak)
            return track
        if trial==4:
            return None
        rate*=start/peak
        if progress:
            progress(f"Touch-up TCP {peak:.3f} > {cap:.3f} mm/s · retry at {rate:.3f} mm/s")
    return None


def _solve_at_rate(station, rows, tools, stop, admit):
    from Trajectory_Search import branches
    from core.side_validation import clearance, gun_test
    model,spec,wall = tools
    frame,base,motion = (station[k] for k in ("frame","base","motion"))
    speed = motion["workspace_conveyor_speed_mm_s"]
    center,normal,tangent,half=rows[0]
    depth=station["depth"]
    surface=station["surface"]
    lo,hi = 1000*motion["workspace_x_min_m"],1000*motion["workspace_x_max_m"]
    choices=[rows]
    if len(rows)>1:
        choices.append(rows[:1])
    if half>2:
        choices.append([(center,normal,tangent,max(2.,half*.35))])
    for strokes in choices:
        sweep=_sweep(strokes,station["rate"])
        if sweep is None:
            continue
        targets,duration=sweep
        count=len(targets)
        starts=list(_starts(station["windows"],lo,hi,speed,duration))
        if not starts:
            continue
        for tilt in (0.,15.,-15.,30.,-30.):
            stop()
            axis=Rotation.from_rotvec(tangent*np.deg2rad(tilt)).apply(-normal)
            local=targets-axis*depth
            display=local@frame[:3,:3].T+1000*frame[:3,3]
            rotation=frame[:3,:3]@np.column_stack((tangent,np.cross(axis,tangent),axis))
            path=dict(display_mm=display,met=True,world_quat_xyzw=np.tile(
                Rotation.from_matrix(rotation).as_quat(),(count,1)))
            if depth<80:
                # Use the existing fixed-distance CAD ray check, no virtual openings.
                path["flange_standoff_mm"]=depth
            clearance(path,frame,surface,stop)
            if not path["met"] or gun_test(path,frame,surface,stop).any():
                continue
            distance=float(np.mean(station["tree"].query(local[::max(1,count//12)])[0]))
            for start in (sorted(starts) if admit else starts):
                stop()
                x = start+speed*np.linspace(0,duration,count)
                if start<lo or x[-1]>hi:
                    continue
                t = (x-lo)/speed
                world = display.copy()
                world[:,0] += x-1000*frame[0,3]
                path.update(time_s=t,origin_x_mm=x,world_mm=world)
                side_motion.conveyor(path,frame,motion)
                xyz = (world/1000-base[:3,3])@base[:3,:3]
                for roll in (0.,np.pi):
                    r = rotation@Rotation.from_rotvec([0.,0.,roll]).as_matrix()
                    rotations = np.broadcast_to(base[:3,:3].T@r,(count,3,3))
                    for q in branches(model,xyz,rotations,stop):
                        curve,report = side_motion.bounds(t,q,model,spec)
                        if not (report["position_ok"] and report["dynamics_ok"]):
                            continue
                        mid = side_motion.midpoints(path,curve,model,base,frame,stop)
                        if depth<80:
                            mid["flange_standoff_mm"]=depth
                        clearance(mid,frame,surface,stop)
                        if not mid["met"] or gun_test(mid,frame,surface,stop).any():
                            continue
                        if any(wall.conflict(base,row) for row in np.vstack((q,mid["joints_rad"]))):
                            continue
                        candidate=dict(distance=distance,points=local,axes=np.tile(axis,(count,1)),
                            time=t,origin_x_mm=x,joints_rad=q,world_mm=world,
                            world_quat_xyzw=np.tile(Rotation.from_matrix(r).as_quat(),(count,1)),
                            on=np.arange(count)<count-1,depth=np.full(count,depth),
                            cone=station["cone"],segments=[],motion_validated=False)
                        if admit is None or admit(candidate):
                            return candidate
    return None


def _tools():
    from core.aubo_preview import load_model
    from core.aubo_workplace import WorkplaceGuard
    from Axial_IK import AxialIK
    spec, mesh = load_model(Path(__file__).resolve().parents[2])
    return (AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"]),
            spec,WorkplaceGuard(spec,mesh))


def _stroke(cells, points, normals, area):
    # Start on a real tile even for a concave region or an annulus.
    pts = points[cells]
    mean = np.average(pts,axis=0,weights=area[cells])
    seed = cells[np.argmin(np.linalg.norm(pts-mean,axis=1))]
    center, normal = points[seed], normals[seed]
    delta = pts-center
    plane = delta-np.outer(delta@normal,normal)
    tangent = np.linalg.eigh(plane.T@plane)[1][:,-1]
    tangent -= normal*(normal@tangent)
    if np.linalg.norm(tangent)<1e-8:
        tangent = np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
    tangent /= np.linalg.norm(tangent)
    return center, normal, tangent


def preview(vertices, faces, runs, triangles, labels, points, normals, area,
            bits, film, evaluate, stop, progress, goal=None, *, planned=None, admit=None, commit=None):
    def deficient():
        return (bits==0) if goal is None else ((bits==0)|(film < goal))
    before = deficient()
    parts = regions(triangles,labels,~before,area)
    result = dict(before_deficit=area[before].sum(),before_bits=bits.copy(),before_film=None if film is None else film.copy(),
                  regions=[],passes=[],unavailable={})
    stations = {}
    for i,robot in enumerate(ROBOTS):
        stop()
        try:
            stations[i] = planned[robot] if planned else _station(runs[robot][0],runs[robot][-1],vertices,faces)
        except (KeyError,ValueError) as exc:
            result["unavailable"][robot] = str(exc)
    tools = _tools() if stations else None
    if tools:
        from auboi5_painting_moveit.tcp import model_identity
        identity = model_identity(tools[1])
        for i,station in list(stations.items()):
            if station["identity"] and station["identity"]!=identity:
                result["unavailable"][ROBOTS[i]] = "AUBO model differs from archive"
                del stations[i]
    # Address empty areas before adding film to already painted surfaces.
    parts.sort(key=lambda p: (-area[p[bits[p]==0]].sum(),-area[p].sum()))
    for number,part in enumerate(parts,1):
        stop()
        progress(f"Compensation · region {number} / {len(parts)} · {len(result['passes'])} passes")
        region = dict(cells=part,patch=int(labels[part[0]]),attempts=[])
        result["regions"].append(region)
        initial = float(area[part].sum())
        pitch = min((max(4.,s["depth"]*np.tan(np.deg2rad(s["cone"]/2))*1.4)
                     for s in stations.values()),default=20.)
        # Area-scaled work limit and local dead ends prevent infinite retries.
        span=float(np.linalg.norm(np.ptp(points[part],axis=0)))
        budget = min(len(part)*3, 4+int(np.ceil(3*initial/(pitch*pitch)+span/pitch)))
        blocked=np.zeros(len(part),bool)
        for turn in range(budget):
            stop()
            remaining=part[deficient()[part]&~blocked]
            missed=remaining[bits[remaining]==0]
            if missed.size:
                remaining=missed
            if not len(remaining) or not stations:
                break
            progress(f"Region {number}/{len(parts)} · pass {turn+1} · {area[remaining].sum():,.1f} mm² left")
            rows=_raster(remaining,points,normals,area,pitch,bool(turn%2))
            attempt=dict(accessible=[],selected=None)
            region["attempts"].append(attempt)
            options=[]
            for i,station in stations.items():
                stop()
                if planned:
                    track=_solve(station,rows,tools,stop,
                                 lambda tr: admit(ROBOTS[i],region["patch"],tr),progress)
                else:
                    track=_solve(station,rows,tools,stop,progress=progress)
                if track is None:
                    continue
                attempt["accessible"].append(ROBOTS[i])
                dt=np.diff(track["time"])
                mask,extra=evaluate(i,track,(np.r_[dt,0.]+np.r_[0.,dt])/2)
                hit=mask!=0
                if not hit[remaining].any():
                    continue
                fresh=float(area[hit&(bits==0)].sum())
                shared=float(area[hit&((bits & (7^(1<<i)))!=0)].sum())
                if goal is None:
                    gain=fresh
                    excess=shared
                else:
                    deficit=np.maximum(goal-film,0.)
                    gain=float(np.sum(area*np.minimum(deficit,extra))/goal)
                    excess=float(np.sum(area*np.minimum(1.,np.maximum(extra-deficit,0.)/goal)))
                    if not np.any(extra[remaining]>1e-8):
                        continue
                if gain<=1e-8:
                    continue
                score=(gain+.25*fresh)/(1.+(.55*shared+excess)/gain+track["distance"]/500.)
                if planned:
                    # Prefer newly painted area per second, including any extension
                    # of the shared conveyor schedule.
                    end=max(b for st in stations.values() for _,b in st["windows"])
                    delay=max(0.,track["origin_x_mm"][-1]-end)/station["motion"]["workspace_conveyor_speed_mm_s"]
                    score=fresh/(dt.sum()+delay)
                track.update(gain_mm2=gain,overlap_mm2=shared,score=score)
                options.append((-score,track["distance"],i,track,mask,extra))
            if not options:
                distances=np.linalg.norm(points[remaining]-rows[0][0],axis=1)
                blocked[np.isin(part,remaining[distances<=max(distances.min(),pitch*.35)])]=True
                continue
            _,_,i,track,mask,extra=min(options,key=lambda item:item[:3])
            attempt["selected"]=ROBOTS[i]
            x=track["origin_x_mm"]
            if commit:
                commit(ROBOTS[i],region["patch"],track)
            stations[i]["windows"].append((x[0],x[-1]))
            bits |= mask
            if film is not None:
                film += extra
            track.update(robot=ROBOTS[i],region=number)
            result["passes"].append(track)
    after=deficient()
    result["after_deficit"]=area[after].sum()
    for region in result["regions"]:
        cells=region["cells"]
        region["residual_mm2"]=area[cells[after[cells]]].sum()
    return result
