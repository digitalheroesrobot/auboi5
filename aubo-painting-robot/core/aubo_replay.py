"""Offline, three-station AT4 sample playback; never sends robot commands."""
from dataclasses import dataclass
import csv
import hashlib
import xml.etree.ElementTree as ET
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from auboi5_painting_moveit.tcp import model_identity
from core.aubo_preview import joint_bounds, origin_matrix
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS

STATIONS = ("robot1", "robot2", "robot3")
CLOCK_TOL = 3e-9


@dataclass(frozen=True)
class PaintGroup:
    name: str
    time: np.ndarray
    world_x: np.ndarray
    joints: np.ndarray
    target_xyz: np.ndarray | None = None
    target_quat: np.ndarray | None = None
    paint: bool = True


@dataclass(frozen=True)
class Track:
    station: str
    path: Path
    groups: tuple
    speed: float

    @property
    def start(self):
        return float(self.groups[0].world_x[0])

    @property
    def end(self):
        return float(self.groups[-1].world_x[-1])

    def group_at(self,x):
        return next((g for g in self.groups if g.world_x[0]-1e-12 <= x <= g.world_x[-1]+1e-12),None)

    def sample(self, x):
        """Return a display pose and state. Never animate an unknown transfer."""
        group=self.group_at(x)
        if group is not None:
            q = np.array([np.interp(x, group.world_x, col) for col in group.joints.T])
            return q, "PAINT / " + group.name, x < group.world_x[-1]-1e-12
        if x < self.start:
            return None, "Waiting / no approach", False
        if x > self.end:
            return None, "Finished / no departure", False
        return None, "Transfer not validated", False


def _finite(value, shape, field):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid {field}: expected finite shape {shape}")
    return a


def _chain(model):
    """Same base-to-TCP chain and signature as the AT4 worker."""
    by_child = {j.find("child").get("link"): j for j in ET.fromstring(model["urdf"]).findall("joint")}
    names = list(model["joints"])
    chain = []
    link = model["tip"]
    while link != model["base"]:
        j = by_child[link]
        mat = origin_matrix(j.find("origin"))
        index = axis = None
        if j.get("type") == "revolute":
            index = names.index(j.get("name"))
            a = j.find("axis")
            axis = np.array([float(v) for v in (a.get("xyz", "1 0 0") if a is not None else "1 0 0").split()])
            axis /= np.linalg.norm(axis)
        elif j.get("type") != "fixed":
            raise ValueError("Unsupported TCP chain")
        chain.append((mat[:3,3], mat[:3,:3], index, axis))
        link = j.find("parent").get("link")
    chain.reverse()
    bounds = np.asarray(joint_bounds(model))
    payload = dict(names=names, lower=bounds[:,0].tolist(), upper=bounds[:,1].tolist(),
                   chain=[[p.tolist(), r.tolist(), i, None if a is None else a.tolist()] for p,r,i,a in chain])
    return chain, hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _fk_batch(chain, q):
    p = np.zeros((len(q),3))
    r = np.broadcast_to(np.eye(3),(len(q),3,3)).copy()
    for xyz, rot, i, axis in chain:
        p += r @ xyz
        r = r @ rot
        if i is not None:
            r = r @ Rotation.from_rotvec(q[:,i,None]*axis).as_matrix()
    return p, r


def check_footprint_export(group,ts,xs,poses,base,product):
    """Audit the captured optical witnesses; do not replan or repeat AT4 collisions."""
    if "electrostatic_footprint" not in group:return
    from core import compute_backend  # shared reachability import path
    from Electrostatic_Pose import footprint_ok,cone_limit
    trace=group["electrostatic_footprint"];cone_limit(trace["cone_deg"])
    w=_finite(trace["witnesses"],(len(ts),9),"adaptive footprint witnesses")
    t=_finite(trace["sample_times_s"],(len(ts),),"adaptive footprint clock")
    if product is None or not np.allclose(t,ts-ts[0],atol=1e-8,rtol=0):
        raise ValueError("Adaptive replay requires the original product/conveyor pose and footprint clock")
    product=np.asarray(product,float);base=np.asarray(base,float)
    world=poses[:,:3]@base[:3,:3].T+base[:3,3]
    pos=product[:3,3]+np.outer(xs-product[0,3],[1.,0.,0.])
    local=(world-pos)@product[:3,:3]
    axes=Rotation.from_quat(poses[:,3:]).as_matrix()[:,:,2]@base[:3,:3].T@product[:3,:3]
    if any(np.linalg.norm(p-v[:3])>.0005 or not footprint_ok(p,a,v[3:6],v[6:9],trace["cone_deg"])
           for p,a,v in zip(local,axes,w)):
        raise ValueError("Adaptive replay TCP/axis does not match captured footprint")

def load_track(path, station, model, conveyor_mm_s, base, bases=None, *, product=None):
    """Check both files against installed model/TCP and every exported sample."""
    if station not in STATIONS:
        raise ValueError("Unknown robot station")
    speed = float(conveyor_mm_s)/1000
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Set a positive conveyor speed in Robot Settings.")
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Select the compensated AT4 or AT5 CSV.")
    with path.open(encoding="utf-8-sig",newline="") as f:
        header=tuple(next(csv.reader(f),[]))
    if header==AT4_WAYPOINT_COLUMNS+("spray_on",):
        return load_at5_track(path,station,model,speed,base,bases,product=product)
    companion = Path(str(path)+".joints.json")
    if not companion.is_file():
        raise ValueError(f"Missing {companion.name}. Keep the matching AT4 joint JSON beside the CSV.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != AT4_WAYPOINT_COLUMNS:
            raise ValueError("Expected compensated AT4 CSV, not the analysis CSV or AT5 CSV.")
        rows = list(reader)
    groups = json.loads(companion.read_text(encoding="utf-8"))
    if not rows or not isinstance(groups, list) or not groups:
        raise ValueError("Empty AT4 export.")
    batches = {}
    previous = None
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("Malformed CSV row.")
        name = row["group_id"]
        if not name or (name != previous and name in batches):
            raise ValueError("Invalid or repeated group order.")
        batches.setdefault(name, []).append(row)
        previous = name
    if any(not isinstance(g, dict) for g in groups) or list(batches) != [str(g.get("group_id")) for g in groups]:
        raise ValueError("CSV and JSON group order mismatch.")
    expected_digest = model_identity(model)
    bounds = np.asarray(joint_bounds(model))
    result = []
    origin = None
    prev_t = prev_x = -np.inf
    chain, signature = _chain(model)
    from core.aubo_workplace import require_signature
    for (name, batch), group in zip(batches.items(), groups):
        require_signature(group,station,base,bases)
        n = len(batch)
        if (group.get("robot_name") != station or group.get("joint_names") != list(model["joints"])
                or group.get("robot_family") != "aubo_i5_proxy"
                or group.get("robot_model_sha256") != expected_digest):
            raise ValueError(f"Group {name}: wrong station or AUBO model/TCP; rerun AT4 if TCP changed.")
        if (group.get("validation_scope") != "PAINT_ONLY_SIMULATION"
                or group.get("execution_preflight_required") is not True
                or group.get("executable") is not False
                or group.get("model_signature") != signature):
            raise ValueError(f"Group {name}: invalid AT4 validation metadata.")
        velocity = float(group["velocity"])
        if not 0 < velocity <= .35 or n < 2:
            raise ValueError(f"Group {name}: invalid painting speed or sample count.")
        data = _finite([[r[k] for k in AT4_WAYPOINT_COLUMNS[:-1]] for r in batch], (n,9), "CSV samples")
        ts, xs, poses = data[:,0], data[:,1], data[:,2:]
        q = _finite(group.get("joints"), (n,6), "six-axis joints")
        jt = _finite(group.get("time_s"), (n,), "joint times")
        jx = _finite(group.get("world_x_m"), (n,), "joint World X")
        if origin is None:
            origin = xs[0]-speed*ts[0]
        if (ts[0] < 0 or ts[0] <= prev_t or xs[0] <= prev_x
                or np.any(np.diff(ts) <= 0) or np.any(np.diff(xs) <= 0)
                or not np.allclose(xs-speed*ts, origin, atol=CLOCK_TOL, rtol=0)
                or not np.allclose(ts, jt, atol=1e-9, rtol=0)
                or not np.allclose(xs, jx, atol=2e-9, rtol=0)):
            raise ValueError(f"Group {name}: timing mismatch, overlapping windows, or incorrect conveyor speed.")
        if (np.any(q < bounds[:,0]-1e-9) or np.any(q > bounds[:,1]+1e-9)
                or not np.allclose(np.linalg.norm(poses[:,3:],axis=1),1,atol=1e-7,rtol=0)):
            raise ValueError(f"Group {name}: joint limits or quaternion invalid.")
        for start in range(0, n, 8192):
            stop = start+8192
            p, r = _fk_batch(chain, q[start:stop])
            pose = poses[start:stop]
            angle = (Rotation.from_matrix(r).inv()*Rotation.from_quat(pose[:,3:])).magnitude()
            bad = np.flatnonzero((np.linalg.norm(p-pose[:,:3],axis=1)>1e-6) | (angle>1e-6))
            if len(bad):
                raise ValueError(f"Group {name}, sample {start+bad[0]+1}: CSV TCP disagrees with joint FK.")
        check_footprint_export(group,ts,xs,poses,base,product)
        target=poses[:,:3].copy()
        quat=poses[:,3:].copy()
        for a in (ts, xs, q,target,quat):
            a.setflags(write=False)
        result.append(PaintGroup(name, ts, xs, q,target,quat))
        prev_t, prev_x = ts[-1], xs[-1]
    if any("integrated_f6_phases" in g for g in groups):
        # Legacy paint-only CSV. Validate the embedded phase list
        # against its exact source samples before reconstructing the AT5 spline.
        from core.trajectory_5 import load_at5_groups, build_at5_payload
        from core.f6_groups import GROUP
        if (len(groups)<2 or not set(batches).issubset(map(str,GROUP.values()))
                or any("integrated_f6_phases" in g for g in groups[1:])):
            raise ValueError("Invalid Integrated F6 group layout")
        phases=groups[0].get("integrated_f6_phases")
        source=load_at5_groups([path],speed*1000,station)
        full=build_at5_payload(phases,station,source)
        if full["painting_live_limit_failures"] or full["transfer_live_limit_failures"]:
            raise ValueError("Integrated F6 live dynamics failed")
        import io
        expanded=list(csv.DictReader(io.StringIO(full["csv"].decode())))
        track=_checked_schedule(path,station,model,speed,base,bases,product,expanded,json.loads(full["joints"]))
        from dataclasses import replace
        named=tuple(replace(g,name=result[i//2].name) if g.paint else replace(g,name=str(phases[i]["group_id"]))
                    for i,g in enumerate(track.groups))
        return replace(track,groups=named)
    return Track(station, path, tuple(result), speed)


@dataclass(frozen=True)
class ScheduledTrack(Track):
    spline: object
    x0: float

    def sample(self,x):
        if x<self.start:return None,"Waiting / holding first sample",False
        if x>self.end:return None,"Finished / holding final sample",False
        t=np.clip((x-self.x0)/self.speed,self.spline.x[0],self.spline.x[-1])
        group=self.group_at(x)
        paint=group is not None and group.paint and x<group.world_x[-1]-1e-12
        return np.asarray(self.spline(t),float),("PAINT / "+group.name if paint else "AT5 transfer / spray off"),paint

    def speed_bound(self,x):
        if x<self.start or x>self.end:return 0.
        t=(x-self.x0)/self.speed
        i=int(np.clip(np.searchsorted(self.spline.x,t,side="right")-1,0,len(self.spline.x)-2))
        return float(np.abs(self.spline.derivative(1).c[:,i]).max())

def load_at5_track(path,station,model,speed,base,bases, *, product=None):
    """Import the exact exported quintic Q/V/A schedule, including transfers."""
    from core.aubo_workplace import require_signature
    from AT5_Paint_Spline import PaintHermite
    with path.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    companion=Path(str(path)+".joints.json")
    if not companion.is_file():raise ValueError("Missing matching AT5 joint JSON")
    data=json.loads(companion.read_text())
    return _checked_schedule(path,station,model,speed,base,bases,product,rows,data)


def _checked_schedule(path,station,model,speed,base,bases,product,rows,data):
    from core.aubo_workplace import require_signature
    from AT5_Paint_Spline import PaintHermite
    if not isinstance(data,list) or not data or len(data)%2!=1:raise ValueError("Invalid AT5 phase list")
    chain,model_sig=_chain(model);digest=model_identity(model);bounds=np.asarray(joint_bounds(model))
    groups=[];ts=[];qs=[];vs=[];acc=[];index=0;x0=None;names=set()
    for i,g in enumerate(data):
        require_signature(g,station,base,bases)
        paint=i%2==0;name=str(g["group_id"])
        if (name in names or g.get("robot_name")!=station or g.get("robot_family")!="aubo_i5_proxy"
                or g.get("robot_model_sha256")!=digest or g.get("model_signature")!=model_sig
                or g.get("joint_names")!=list(model["joints"]) or g.get("robot_base_frame")!=model["base"]
                or g.get("phase")!=("PAINT" if paint else "TRANSFER") or g.get("validation_scope")!="PAINT_AND_TRANSFER_SIMULATION"
                or g.get("interpolation")!="QUINTIC_HERMITE_Q_V_A" or g.get("spray_state_semantics")!="FOLLOWING_INTERVAL"
                or g.get("live_dynamics_passed") is not True or g.get("executable") is not False
                or g.get("execution_preflight_required") is not True or g.get("sampled_collision_validation_only") is not True
                or not np.isclose(float(g["conveyor_mm_s"])/1000,speed,atol=1e-12,rtol=0)):
            raise ValueError(f"Invalid AT5 phase {name}; regenerate AT5 for this station/cell")
        names.add(name);n=len(g["time_s"])
        if n<(2 if paint else 1) or index+n>len(rows):raise ValueError("Incomplete AT5 samples")
        t=_finite(g["time_s"],(n,),"AT5 time");x=_finite(g["world_x_m"],(n,),"AT5 conveyor")
        q=_finite(g["joints"],(n,6),"AT5 joints");v=_finite(g["joint_velocity_rad_s"],(n,6),"AT5 velocity")
        a=_finite(g["joint_acceleration_rad_s2"],(n,6),"AT5 acceleration");pose=_finite(g["poses"],(n,7),"AT5 poses")
        if x0 is None:x0=x[0]-speed*t[0]
        expected_spray=[int(paint and j<n-1) for j in range(n)]
        if (g["spray_on"]!=expected_spray or not np.allclose(x-speed*t,x0,atol=CLOCK_TOL,rtol=0)
                or np.any(q<bounds[:,0]-1e-9) or np.any(q>bounds[:,1]+1e-9)
                or not np.allclose(np.linalg.norm(pose[:,3:],axis=1),1,atol=1e-7,rtol=0)):
            raise ValueError("AT5 conveyor, joint or spray mismatch")
        for j,row in enumerate(rows[index:index+n]):
            if row["group_id"]!=name or int(row["spray_on"])!=expected_spray[j] or not np.allclose(
                    [float(row[k]) for k in AT4_WAYPOINT_COLUMNS[:-1]],np.r_[t[j],x[j],pose[j]],atol=1e-9,rtol=0):
                raise ValueError("AT5 CSV/JSON sample mismatch")
        p,r=_fk_batch(chain,q)
        if np.any(np.linalg.norm(p-pose[:,:3],axis=1)>1e-6) or np.any((Rotation.from_matrix(r).inv()*Rotation.from_quat(pose[:,3:])).magnitude()>1e-6):
            raise ValueError("AT5 FK witness mismatch")
        if paint:check_footprint_export(g,t,x,pose,base,product)
        elif "electrostatic_footprint" in g:raise ValueError("Spray-off transfer cannot carry painting witnesses")
        if not paint:
            if g.get("before_group_id")!=data[i-1]["group_id"] or g.get("after_group_id")!=data[i+1]["group_id"]:
                raise ValueError("AT5 transfer boundary mismatch")
        groups.append(PaintGroup(name,t,x,q,pose[:,:3],pose[:,3:],paint));ts.extend(t);qs.extend(q);vs.extend(v);acc.extend(a);index+=n
    if index!=len(rows) or np.any(np.diff(ts)<=0) or ts[0]<0:raise ValueError("AT5 clock or group mismatch")
    spline=PaintHermite(ts,qs,vs,acc)
    vlim=np.array([model["limits"][j]["max_velocity"] for j in model["joints"]])
    alim=np.array([model["limits"][j]["max_acceleration"] for j in model["joints"]])
    if (np.any(spline.c<bounds[:,0]-1e-9) or np.any(spline.c>bounds[:,1]+1e-9)
            or np.any(np.abs(spline.derivative(1).c)>vlim+1e-8) or np.any(np.abs(spline.derivative(2).c)>alim+1e-8)):
        raise ValueError("AT5 reconstructed dynamic hull exceeds verified limits")
    return ScheduledTrack(station,path,tuple(groups),speed,spline,x0)

def clock(tracks):
    """Use absolute conveyor X to align exports with different local t=0."""
    tracks = tuple(tracks)
    if not tracks:
        return 0., 0., 0.
    if len({t.station for t in tracks}) != len(tracks) or any(abs(t.speed-tracks[0].speed)>1e-12 for t in tracks):
        raise ValueError("Tracks must use distinct stations and a common conveyor speed.")
    start, end = min(t.start for t in tracks), max(t.end for t in tracks)
    return start, (end-start)/tracks[0].speed, tracks[0].speed


def preview_clock(tracks, product_x=None):
    """Start the display conveyor at its configured X without skipping paint.

    If the CAD is already beyond the earliest painting position, rewind the
    display to that first position rather than omit earlier CSV samples.
    No collision or approach certification is inferred from this clock.
    """
    tracks=tuple(tracks)
    start,duration,speed=clock(tracks)
    if not tracks:return (float(product_x) if product_x is not None else 0.,0.,0.)
    if product_x is None:return start,duration,speed
    x=float(product_x)
    if not np.isfinite(x):raise ValueError("Invalid preview product X")
    origin=min(start,x)
    return origin,(max(t.end for t in tracks)-origin)/speed,speed


def preview_boundaries(tracks,origin,duration,speed):
    """Display exact spray starts/ends even if a rendering frame is late."""
    if speed<=0.:return np.array([0.])
    return np.unique(np.clip([0.,duration,*[(float(x)-origin)/speed
        for track in tracks for group in track.groups
        for x in (group.world_x[0],group.world_x[-1])]],0.,duration))


def preview_time(previous,requested,boundaries):
    """Do not jump over the next spray boundary during ordinary playback.

    Scrubbing is intentionally separate and may jump to arbitrary time.
    """
    i=int(np.searchsorted(boundaries,previous,side="right"))
    return float(min(requested,boundaries[i])) if i<len(boundaries) else float(requested)
