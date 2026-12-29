"""Conservative full-link collision envelopes for the three-station cell.

Every OBB encloses the installed URDF collision geometry. Separating-axis
disjointness proves separation of those shapes at a sampled state; overlap
is deliberately rejected rather than guessed clear. MoveIt still checks
the real active arm, CAD mesh, walls, self collisions and joint limits.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from core.aubo_workplace import STATIONS, validate_base, WorkplaceGuard, SIDE_Y, CEILING_Z

# Numerical padding only, not a certified physical stopping distance.
PAD=.002

@dataclass(frozen=True)
class Box:
    link: str
    matrix: np.ndarray
    size: np.ndarray

    def bounds(self):
        radius=np.abs(self.matrix[:3,:3])@(self.size/2)
        return self.matrix[:3,3]-radius,self.matrix[:3,3]+radius

def overlap(a,b):
    """Full 15-axis oriented box SAT, touching counts as collision."""
    alo,ahi=a.bounds();blo,bhi=b.bounds()
    if np.any(ahi<blo) or np.any(bhi<alo):return False
    R=a.matrix[:3,:3].T@b.matrix[:3,:3]
    T=a.matrix[:3,:3].T@(b.matrix[:3,3]-a.matrix[:3,3])
    A=a.size/2;B=b.size/2;absR=np.abs(R)+1e-12
    if np.any(np.abs(T)>A+absR@B):return False
    if np.any(np.abs(T@R)>B+absR.T@A):return False
    for i in range(3):
        j=(i+1)%3;k=(i+2)%3
        for l in range(3):
            m=(l+1)%3;n=(l+2)%3
            if abs(T[k]*R[j,l]-T[j]*R[k,l]) > A[j]*absR[k,l]+A[k]*absR[j,l]+B[m]*absR[i,n]+B[n]*absR[i,m]:
                return False
    return True

class CellGuard:
    def __init__(self,model,mesh_path):
        self.wall=WorkplaceGuard(model,mesh_path)
        self.model=model;self.local=[];self._cache={}
        for i,(link,origin,kind,data) in enumerate(self.wall.geometry):
            if kind=="vertices":lo=data.min(axis=0);hi=data.max(axis=0)
            elif kind=="cylinder":
                radius,half=data;hi=np.array([radius,radius,half]);lo=-hi
            else:hi=np.full(3,data);lo=-hi
            local=origin.copy();local[:3,3]+=origin[:3,:3]@((lo+hi)/2)
            self.local.append((f"{link}_{i}",link,local,np.maximum(hi-lo,1e-6)+2*PAD))

    def boxes(self,base,q):
        from core.aubo_preview import link_transforms
        b=validate_base(base);q=np.asarray(q,float);key=b.tobytes()+q.tobytes()
        if key in self._cache:return self._cache[key]
        frames=link_transforms(self.model,q)
        boxes=tuple(Box(name,b@frames[link]@local,size) for name,link,local,size in self.local)
        if len(self._cache)>=128:self._cache.clear()
        self._cache[key]=boxes
        return boxes

    def peer_boxes(self,station,bases,held):
        return {f"{s}_{box.link}":(box.matrix,box.size)
                for s in STATIONS if s!=station
                for box in self.boxes(bases[s],held[s])}

    def conflict(self,bases,joints):
        all_boxes={}
        for s in STATIONS:
            why=self.wall.conflict(bases[s],joints[s])
            if why:return f"{s}: {why}"
            all_boxes[s]=self.boxes(bases[s],joints[s])
        for a,b in combinations(STATIONS,2):
            for u in all_boxes[a]:
                for v in all_boxes[b]:
                    if overlap(u,v):return f"{a}/{u.link} overlaps {b}/{v.link} (conservative collision envelopes)"
        return None

def synchronized_samples(tracks,starts,origin,duration,speed,*,max_samples=30000):
    """Union of original knots and a dense common world-X/angle clock.

    Reject unplanned discontinuities rather than jumping across a gap.
    AT5 Hermite tracks supply their own polynomial derivative bound.
    """
    from core.aubo_rviz import replay_pose
    if not np.isfinite([origin,duration,speed]).all() or duration<=0 or speed<=0:
        raise ValueError("Invalid synchronized clock")
    if not tracks or set(starts) != set(STATIONS) or not set(tracks).issubset(STATIONS):
        raise ValueError("Incomplete three-robot clock context")
    for q in starts.values():
        if np.shape(q) != (6,) or not np.isfinite(q).all():
            raise ValueError("Invalid held station joints")
    events=[0.,duration]
    for name, track in tracks.items():
        if (name != track.station or not track.groups or not np.isfinite(track.speed)
                or abs(track.speed-speed)>1e-12):
            raise ValueError("Station or conveyor speed mismatch")
        # Clipping the validation clock must never discard part of a paint group.
        if track.start < origin-1e-9 or track.end > origin+duration*speed+1e-9:
            raise ValueError("Incomplete conveyor clock for "+name)
        for group in track.groups:
            if (not np.isfinite(group.world_x).all() or np.any(np.diff(group.world_x)<=0)
                    or np.shape(group.joints)!=(len(group.world_x),6)
                    or not np.isfinite(group.joints).all()):
                raise ValueError("Invalid synchronized samples for "+name)
        for a,b in zip(track.groups,track.groups[1:]):
            if not hasattr(track,"spline") and not np.allclose(a.joints[-1],b.joints[0],atol=1e-9,rtol=0):
                raise ValueError(f"{track.station}: unplanned AT4 transfer; generate AT5 before simultaneous replay")
        for group in track.groups:events.extend(((group.world_x-origin)/speed).tolist())
    events=np.unique(np.clip(events,0.,duration))
    def joint_set(t):
        x=origin+t*speed
        return {s:np.asarray(replay_pose(tracks[s],x,starts[s])[0] if s in tracks else starts[s],float) for s in STATIONS}
    count=0
    for a,b in zip(events[:-1],events[1:]):
        qa=joint_set(a);qb=joint_set(b)
        dt=b-a
        # For Hermite, the derivative hull over each original interval is
        # checked in the loader and retained as a per-segment upper bound.
        change=max(float(np.max(np.abs(qb[s]-qa[s]))) for s in STATIONS)
        for track in tracks.values():
            if hasattr(track,"spline"):
                change=max(change,track.speed_bound(origin+(a+b)*.5*speed)*dt)
        n=max(1,int(np.ceil(dt/.01)),int(np.ceil(change/np.deg2rad(.25))))
        count+=n
        if count>max_samples:raise ValueError("Combined collision sample budget exceeded; split the conveyor schedule")
        for i in range(n):
            t=a+dt*i/n
            yield float(t),joint_set(t)
    yield float(duration),joint_set(duration)

def track_digest(track):
    """Bind the planner's reloaded data to the exact GUI-imported witnesses."""
    import hashlib
    digest=hashlib.sha256()
    for group in track.groups:
        digest.update(group.name.encode());digest.update(bytes([int(group.paint)]))
        for field in (group.time,group.world_x,group.joints,group.target_xyz,group.target_quat):
            if field is not None:
                a=np.ascontiguousarray(field,dtype="<f8");digest.update(str(a.shape).encode());digest.update(a.tobytes())
    if hasattr(track,"spline"):
        digest.update(np.ascontiguousarray(track.spline.v,dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(track.spline.a,dtype="<f8").tobytes())
    return digest.hexdigest()


def replay_wall_proposal(model, mesh_path, settings, product):
    """Suggest a simulation-only Y correction for a blocked parked Robot 1."""
    from copy import deepcopy
    from core.aubo_workplace import station_matrix
    from core.aubo_installation_geometry import CADMeshGuard
    bases = {s: station_matrix(settings["robots"][s]) for s in STATIONS}
    parked = {s: [model["initial"][j] for j in model["joints"]] for s in STATIONS}
    guard = CellGuard(model, mesh_path)
    old = bases["robot1"]
    reason = guard.wall.conflict(old, parked["robot1"])
    if not reason or "intersects +Y wall" not in reason:
        return None
    cad = None
    if product is not None:
        vertices, faces, pose = product
        pose = np.asarray(pose, float)
        cad = CADMeshGuard(vertices @ pose[:3,:3].T + pose[:3,3], faces)
    # Try small inward moves only. Require 10 mm beyond padded parked boxes.
    for mm in range(5, 101, 5):
        candidate = old.copy()
        candidate[1,3] -= mm/1000.
        if candidate[1,3] <= 0:
            break
        trial = dict(bases, robot1=candidate)
        if guard.conflict(trial, parked):
            continue
        clearance = SIDE_Y-max(box.bounds()[1][1] for box in guard.boxes(candidate, parked["robot1"]))
        if clearance < .010:
            continue
        if cad is not None and any(cad.intersects(box) for s in STATIONS
                                   for box in guard.boxes(trial[s], parked[s])):
            continue
        updated = deepcopy(settings)
        updated["robots"]["robot1"]["position"][1] = float(candidate[1,3])
        return updated, reason, clearance
    raise ValueError(f"Robot 1: {reason}. No parked solution within 100 mm inward. "
                     "Review World Robot Settings, other arms and CAD placement.")
