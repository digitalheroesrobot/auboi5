"""Single-arm circular powder spray. Relative deposition, mm and seconds."""
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d


def proposals(width, height, speed, upper, step, angle, minimum):
    """Generate complementary sweeps and small aim corrections at fixed XY."""
    tangent = math.tan(math.radians(angle/2))
    if not 0 < angle < 180 or not 0 < speed < upper:
        return
    duration = width/speed
    for distance in range(100,151,10):
        if distance < minimum:
            continue
        radius = distance*tangent
        for trim in (.35,.75):
            amplitude = height/2-min(trim*radius, .3*height)
            capacity = math.floor(math.sqrt(upper**2-speed**2)*duration/(math.pi*amplitude))
            if capacity < 1:
                continue
            target = max(1,math.ceil(width/radius))
            # Vary overlap and travel independently. Include a slower recovery.
            for strokes in sorted({min(capacity,target),min(capacity,max(1,target//2))}):
                peak = math.hypot(speed,math.pi*strokes*amplitude/duration)
                per = max(32,math.ceil(peak*duration/(strokes*step)))
                if strokes*per+1 > 2048:
                    continue
                t = np.linspace(0.,duration,strokes*per+1)
                z = amplitude*np.cos(np.arange(len(t))*math.pi/per)
                for phase in (0,1):
                    yield distance,phase,t,z*(-1)**phase,strokes


def field(x,z,axis,vertical,outward,front,distance,horizontal,tilt):
    # Aim through the chosen line on the front plane even when tilted.
    direction = (-outward + math.tan(math.radians(horizontal))*axis
                 + math.tan(math.radians(tilt))*vertical)
    direction /= np.linalg.norm(direction)
    aim = np.tile(direction,(len(x),1))
    local = x[:,None]*axis+z[:,None]*vertical+front*outward-distance*aim
    return local,aim


def visible_batch(surface,origin,targets,cancel):
    """Batch endpoint arithmetic; keep VTK first-hit and tolerance tests."""
    from core.fast_paint_coverage import VTKSurface
    if type(surface) is not VTKSurface:
        return surface.visible(origin,targets)
    out=np.zeros(len(targets),bool)
    extra=4*surface.tol
    intersect=surface.locator.IntersectWithLine
    args=(surface.tol,surface.t,surface.hit,surface.pcoord,surface.sub,surface.cell)
    for start in range(0,len(targets),2048):
        cancel()
        block=targets[start:start+2048]
        delta=block-origin
        length=np.linalg.norm(delta,axis=1)
        ends=block+delta/np.maximum(length[:,None],surface.tol)*extra
        for i,end in enumerate(ends):
            if length[i]>surface.tol and intersect(origin,end,*args):
                out[start+i]=abs(float(surface.t)*(length[i]+extra)-length[i])<=extra
    return out


def deposition(points,normals,weights,local,aim,t,angle,cancel,surface=None,*,tree=None):
    """Trapezoidal time integration. A cone radius represents two sigma."""
    tangent = math.tan(math.radians(angle/2))
    if tree is None:tree = cKDTree(points)
    dose = np.zeros(len(points))
    dt = np.diff(t)
    dwell = np.r_[dt[0],dt[:-1]+dt[1:],dt[-1]]/2
    for i,(origin,direction) in enumerate(zip(local,aim)):
        if i%16==0:
            cancel()
        ids = np.asarray(tree.query_ball_point(origin+125*direction,math.hypot(25,150*tangent)+1e-6),int)
        if not len(ids):
            continue
        ray = points[ids]-origin
        depth = ray@direction
        cosine = -normals[ids]@direction
        radial2 = np.maximum(0.,np.einsum("ij,ij->i",ray,ray)-depth**2)
        radius2 = (depth*tangent)**2
        valid = (depth>=100-1e-6)&(depth<=150+1e-6)&(cosine>=.5)&(radial2<=radius2)
        if surface is not None and valid.any():
            valid[valid] = visible_batch(surface,origin,points[ids[valid]],cancel)
        if valid.any():
            r2 = radius2[valid]
            dose[ids[valid]] += dwell[i]*cosine[valid]*np.exp(-2*radial2[valid]/r2)/r2
    mean = float(np.average(dose,weights=weights))
    relative = dose/mean if mean>0 else dose
    cv = float(100*np.sqrt(np.average((relative-1)**2,weights=weights))) if mean else np.inf
    classes = np.select([dose==0,relative<.8,relative<=1.2],[0,1,2],default=3)
    areas = np.bincount(classes,weights=weights,minlength=4)*100/weights.sum()
    return dict(relative=relative,classes=classes,areas=areas,cv=cv,mean=mean)


def shortlist(p,normals,weights,axis,vertical,outward,front,profile,speed,upper,step,cancel,*,recovery=False):
    """Rank cheap estimates first. Exact CAD rays follow for finalists."""
    xmin,xmax = (p@axis).min(),(p@axis).max()
    zmin,zmax = (p@vertical).min(),(p@vertical).max()
    angle = float(profile["spray_cone_angle_deg"])
    sample = np.linspace(0,len(p)-1,min(512,len(p)),dtype=int)
    ranked = []
    def assess(item,yaw,tilt):
        distance,phase,t,z,strokes = item
        local,aim = field(xmax-speed*t,z+(zmin+zmax)/2,axis,vertical,outward,front,distance,yaw,tilt)
        idx = np.linspace(0,len(t)-1,min(len(t),max(64,strokes*12)),dtype=int)
        stats = deposition(p[sample],normals[sample],weights[sample],local[idx],aim[idx],t[idx],angle,cancel)
        score = stats["areas"][0],stats["cv"],-stats["areas"][2]
        ranked.append((score,item,yaw,tilt))
    for item in proposals(xmax-xmin,zmax-zmin,speed,upper,step,angle,float(profile["standoff_mm"])):
        assess(item,0,0)
    ranked.sort(key=lambda r:r[0])
    for _,item,_,_ in ranked[:4]:
        for yaw,tilt in ((10,0),(-10,0),(0,10),(0,-10)):
            assess(item,yaw,tilt)
    ranked.sort(key=lambda r:r[0])
    # For irregular sections, also test a smooth, bounded inward motion.
    projected = cKDTree(np.c_[p@axis,p@vertical])
    recess = np.clip(front-p@outward,0.,50.)
    seen = set()
    for score,item,yaw,tilt in ranked:
        distance,phase,t,z,strokes = item
        key = (distance,yaw,tilt,phase if not yaw and not tilt else 0)
        if recovery:
            key = (distance,yaw,tilt,phase,strokes,round(float(np.ptp(z)),8))
        if key in seen:
            continue
        seen.add(key)
        local,aim = field(xmax-speed*t,z+(zmin+zmax)/2,axis,vertical,outward,front,distance,yaw,tilt)
        name = f"{distance} mm · yaw {yaw}° · tilt {tilt}°"
        yield t,local,aim,strokes,phase,name
        if recess.max()>1. and distance>=110 and not yaw and not tilt:
            _,nearest = projected.query(np.c_[local@axis,local@vertical])
            correction = gaussian_filter1d(recess[nearest],max(1.,.08/(t[1]-t[0])))
            correction = np.clip(correction,0.,min(50.,distance-100.))
            if correction.max()>1.:
                yield t,local-correction[:,None]*outward,aim,strokes,phase,name+" · depth tracking"

def search_passes(points,normals,weights,axis,vertical,outward,front,profile,speed,upper,step,cancel,candidates):
    """Expand to all stroke counts/heights if the fast screen has no full hit path."""
    selected_front=float(np.max(points@outward))
    seen=set()
    for plane,recovery in ((front,False),(selected_front,True),(front,True)):
        if any(candidate[5].all() for candidate in candidates):
            break
        for item in shortlist(points,normals,weights,axis,vertical,outward,plane,
                              profile,speed,upper,step,cancel,recovery=recovery):
            t,local,aim,strokes,phase,name=item
            key=(plane,name,phase,strokes,round(float(np.ptp(local@vertical)),8))
            if key in seen:
                continue
            seen.add(key)
            yield t,local,aim,strokes,phase,name+(" · selected plane" if plane<front-1e-6 else "")
        if recovery and abs(selected_front-front)<1e-6:
            break


def failure_summary(study,skip):
    from collections import Counter
    reasons=Counter(row["reason"] for row in study)
    details=", ".join(f"{name}: {count}" for name,count in reasons.most_common())
    if not study:
        details="no stroke fits speed, distance or 2048-point limit"
    if skip:
        details+=f". Already attempted {skip} alternative(s)"
    return f"E: no complete candidate among {len(study)} settings. {details}"
