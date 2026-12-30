"""Persisted, product-local F6 ownership. Recheck every target on the current model."""
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree
from core.aubo_workplace import STATIONS


def context_key(ctx, profile, motion):
    h = hashlib.sha256()
    for k, dtype in (("vertices","<f8"), ("faces","<i8"), ("product","<f8")):
        a = np.ascontiguousarray(ctx[k], dtype=dtype)
        h.update(str(a.shape).encode())
        h.update(a)
    keys = ("standoff_mm","gun_body_length_mm","gun_body_diameter_mm",
            "gun_collision_clearance_mm","nozzle_length_mm","nozzle_orifice_mm")
    h.update(json.dumps([motion, {k:profile.get(k) for k in keys}],
                        sort_keys=True, allow_nan=False).encode())
    return h.hexdigest()


def make_plan(report, ctx, profile, motion):
    owner = np.asarray(report["draft_owner_index"], int)
    patches = np.asarray(report["patch_ids"], int)
    valid = np.flatnonzero(owner>=0)
    if (not len(owner) or owner.shape != patches.shape or np.any(owner < -1)
            or set(patches[valid]) != set(patches) or np.any(owner >= 3)
            or not report["passed"][owner[valid],valid].all()):
        raise ValueError("Unresolved surface points. Review the assignment before applying.")
    members = {}
    for i, name in enumerate(STATIONS):
        for p in np.unique(patches[owner==i]):
            members.setdefault(int(p), []).append(name)
    unresolved = set(patches[owner < 0])
    split = [k for k,names in members.items() if len(names)>1 or k in unresolved]
    rows = np.isin(patches, split)
    plan = dict(context=context_key(ctx,profile,motion), model=report["model_sha256"],
                signatures=report["workplace_sha256"].tolist(), patches=split,
                labels=patches[rows].tolist(), faces=report["face_ids"][rows].tolist(), points=report["points_mm"][rows].tolist(),
                owner=owner[rows].tolist())
    return {k:tuple(v) for k,v in members.items()}, plan


class Partition:
    """Nearest original witness on the same CAD triangle, with stable tie order."""
    def __init__(self, plan, labels, robot, report, key):
        self.robot = STATIONS.index(robot)
        if (key != plan["context"] or report["model_sha256"] != plan["model"]
                or report["workplace_sha256"] != plan["signatures"][self.robot]):
            raise ValueError("F6 assignment context changed. Repeat Compare 3 robots.")
        self.split = np.isin(labels,plan["patches"])
        self.owner = np.asarray(plan["owner"],int)
        self.points = np.asarray(plan["points"],float)
        faces = np.asarray(plan["faces"],int)
        if (not len(faces) or faces.shape != self.owner.shape or self.points.shape != (len(faces),3)
                or not np.isfinite(self.points).all() or np.any((self.owner< -1)|(self.owner>2))
                or np.any((faces<0)|(faces>=len(labels))) or not self.split[faces].all() or not np.array_equal(np.asarray(labels)[faces],plan["labels"])):
            raise ValueError("Invalid partial surface assignment")
        order = np.argsort(faces,kind="stable")
        ids, starts = np.unique(faces[order],return_index=True)
        self.state = np.full(len(labels),-1,int)
        low = np.minimum.reduceat(self.owner[order],starts)
        high = np.maximum.reduceat(self.owner[order],starts)
        self.state[ids] = np.where(low==high,low,-2)
        ends = np.r_[starts[1:],len(order)]
        self.rows = {ids[i]:order[starts[i]:ends[i]] for i in np.flatnonzero(low!=high)}
        self.trees = {}

    def contains(self, points, faces):
        faces = np.asarray(faces,int)
        points = np.asarray(points,float)
        mask = (faces>=0) & (faces<len(self.split))
        idx = np.flatnonzero(mask)
        idx = idx[self.split[faces[idx]]]
        if not len(idx):
            return mask
        mask[idx] = self.state[faces[idx]] == self.robot
        idx = idx[self.state[faces[idx]] == -2]
        if not len(idx):
            return mask
        order = idx[np.argsort(faces[idx])]
        for group in np.split(order,np.flatnonzero(np.diff(faces[order]))+1):
            face = faces[group[0]]
            rows = self.rows[face]
            if face not in self.trees:
                self.trees[face] = cKDTree(self.points[rows])
            near = self.trees[face].query(points[group])[1]
            mask[group] = self.owner[rows[near]]==self.robot
        return mask


def measurement(result):
    """Measure the re-imported AT4 clock without a second robot-reachability pass."""
    at4 = result.get("at4") or {}
    clock = at4.get("track_clock")
    if isinstance(clock, dict):
        t = np.asarray(clock.get("time_s", []), float)
        x = np.asarray(clock.get("origin_x_mm", []), float)
        speed = float(clock.get("conveyor_mm_s", 0.))
        robot = clock.get("robot")
        method = clock.get("method")
        patches = sorted(set(map(int, clock.get("patches", []))))
        group_id = clock.get("group_id")
        if (not robot or method not in ("flange", "hole", "large_opening", "visible_side", "rear_flange")
                or not patches or t.ndim != 1 or len(t) < 2 or x.shape != t.shape
                or not np.isfinite(np.r_[t, x, speed]).all() or speed <= 0
                or np.any(np.diff(t) <= 0)
                or not np.allclose(x-x[0], (t-t[0])*speed, atol=.01, rtol=1e-6)
                or type(group_id) is not int):
            return None
        if not at4.get("_export_payload"):
            return None
        return dict(robot=robot, method=method, patches=patches, group_id=group_id,
                    seconds=float(np.ptp(t)), start_mm=float(x[0]), end_mm=float(x[-1]),
                    speed=speed)

    # Read historical F6 records so saved station-rate history remains compatible.
    phase = result.get("phase2") or {}
    replay = at4.get("region_display")
    if not replay or not phase.get("verified_mm2") or not phase.get("robot"):
        return None
    t = np.asarray(replay["time_s"],float)
    x = np.asarray(replay["origin_x_mm"],float)
    speed = float(phase["conveyor"])
    if (t.ndim!=1 or len(t)<2 or t.shape!=x.shape or not np.isfinite([t,x]).all()
            or np.any(np.diff(t)<=0) or not np.isfinite(speed) or speed<=0
            or not np.allclose(x-x[0], (t-t[0])*speed, atol=.01, rtol=1e-6)):
        return None
    return dict(context=phase["context"], robot=phase["robot"], method=phase["method"],
                seconds=float(np.ptp(t)), start_mm=float(x[0]), end_mm=float(x[-1]),
                area=float(phase["verified_mm2"]), speed=speed, model=phase["model"],
                signature=phase["signature"], patches=phase["target_patches"],
                requested=phase["requested"])


def workload(records, report, motion, requested):
    """Estimate seconds/mm² from accepted F6 jobs for this product and installation."""
    rates = np.full(3,np.nan)
    for i,name in enumerate(STATIONS):
        jobs = [r for r in records if r.get("robot")==name
                and r.get("model")==report["model_sha256"]
                and r.get("signature")==report["workplace_sha256"][i]
                and r.get("speed")==motion["workspace_conveyor_speed_mm_s"]
                and r.get("requested")==requested and r.get("area",0)>0 and r.get("seconds",0)>0]
        if jobs:
            rates[i] = sum(r["seconds"] for r in jobs)/sum(r["area"] for r in jobs)
    return rates


def manual_override(plan, changed):
    keep = ~np.isin(plan["labels"],list(changed))
    if not keep.any():
        return None
    result = dict(plan, patches=sorted(set(plan["patches"])-set(changed)))
    for key in ("labels","faces","owner","points"):
        result[key] = np.asarray(plan[key])[keep].tolist()
    return result


def forecast(owner, weights, timing):
    """Earliest completion estimate on a single conveyor clock, excluding transfers."""
    rates, release, horizon = timing
    active, finish = np.zeros(3), np.zeros(3)
    for i in range(3):
        idx = np.flatnonzero(owner==i)
        if not len(idx):
            continue
        idx = idx[np.argsort(release[i,idx],kind="stable")]
        remaining = np.cumsum(weights[idx[::-1]]*rates[i])[::-1]
        active[i] = remaining[0]
        finish[i] = np.max(release[i,idx]+remaining)
    return dict(active_s=active, finish_s=finish, idle_s=finish-active,
                overrun_s=np.maximum(finish-horizon,0.), utilization=active/horizon)


def objective(clock):
    return (clock["overrun_s"].max(), clock["active_s"].max(),
            clock["finish_s"].max(), clock["active_s"].sum())
