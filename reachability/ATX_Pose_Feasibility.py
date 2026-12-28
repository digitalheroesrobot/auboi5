"""Robot 1 independent pose feasibility; no paths, timing or execution authority."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
from Axial_IK import AxialIK
from Compute_Backend import get_backend, axial_gpu_seed_batch
from World_X_Search import hand_reach_bound

JOINTS = [f"legacy7_left_joint{i}" for i in range(1, 8)]
_MODEL = None


def _init(model):
    global _MODEL
    _MODEL = model


def _checked(model, q, position, rotation):
    q = np.asarray(q, float)
    if (q.shape != model.center.shape or not np.isfinite(q).all()
            or np.any(q < model.lower) or np.any(q > model.upper)):
        return None
    p, r, *_ = model.fk(q)
    if (not np.isfinite(p).all() or not np.isfinite(r).all()
            or np.linalg.norm(p-position) > 1e-5
            or np.linalg.norm(r[:, 2]-rotation[:, 2]) > 1e-4):
        return None
    return dict(joints_rad=q.tolist(), tcp_robot_m=p.tolist(),
                quaternion_robot_xyzw=Rotation.from_matrix(r).as_quat().tolist())


def _solve(model, task):
    position, rotation, seeds = task
    candidates = []
    for seed in seeds:
        first = _checked(model, seed, position, rotation)
        if first is None:
            result = model.solve(position, rotation, seed)
            first = None if result is None else _checked(model, result[0], position, rotation)
        if first is not None and not any(np.linalg.norm(np.asarray(first["joints_rad"])-c["joints_rad"]) < 1e-4 for c in candidates):
            candidates.append(first)
    return candidates


def _job(task):
    return _solve(_MODEL, task)


class _DeferredPlacement:
    """Do not relocate a CAD object until an actual validity query is needed."""
    def __init__(self,scene,ensure):
        self.scene=scene
        self.ensure=ensure

    def __getattr__(self,name):
        return getattr(self.scene,name)

    def valid(self,q):
        self.ensure()
        return self.scene.valid(q)

    def valid_many(self,qs):
        self.ensure()
        many=getattr(self.scene,"valid_many",None)
        return many(qs) if many is not None else [self.scene.valid(q) for q in qs]


def _wall_clear(scene,q):
    check=getattr(scene,"waypoint_wall_clear",None)
    return check is None or check(q)


def _analytic_fast_pass(model,tasks,scene,stop,*,hole_ik_only=False,trace=None,geometry=None):
    """Use exact finite AUBO axial branches before iterative multi-start IK.

    Try wall-clear branches nearest the seed first. Retry only rejected poses.
    Calibrated non-coaxial guns require an exact wrist target for each pose.
    Unsuccessful or colliding proposals keep the original numerical fallback.
    """
    from Compute_Backend import _native_chain
    from Aubo_Axial_Analytic import dimensions, axial_branches, TURN
    accepted=[None]*len(tasks)
    if trace is None:trace=[[0] for _ in tasks]
    if not _native_chain(model) or len(model.lower)!=6:return accepted
    geom=geometry if geometry is not None else dimensions(model)
    from Aubo_Full_Pose import solver_frame, wrist_pose, solutions
    if geom is None:
        try:wrist,tool=solver_frame(model)
        except ValueError:return accepted
        wrist_geometry=dimensions(wrist)
    pending={}
    for i,(p,r,seeds) in enumerate(tasks):
        stop()
        if not len(seeds):continue
        ref=np.asarray(seeds[0],float)
        if ref.shape!=(6,) or not np.isfinite(ref).all():continue
        if geom is None:
            wp,wr=wrist_pose(p,r,tool)
            choices=solutions(wrist,wrist_geometry,wp,wr,stop,expand=False)
        else:
            choices=axial_branches(model,p,r,geom,float(np.clip(ref[5],model.lower[5],model.upper[5])))
        ranked=[]
        for q in choices:
            lo=np.ceil((model.lower-q)/TURN);hi=np.floor((model.upper-q)/TURN)
            if np.any(lo>hi):continue
            q=q+TURN*np.clip(np.rint((ref-q)/TURN),lo,hi)
            ranked.append((float(np.linalg.norm(q-ref)),q))
        if ranked:
            pending[i]=sorted(ranked,key=lambda item:item[0],reverse=True)
    while pending:
        indices=[];verified=[]
        for i in list(pending):
            stop()
            p,r,_=tasks[i]
            while pending[i]:
                _,q=pending[i].pop()
                value=_checked(model,q,p,r)
                if value is None:continue
                trace[i][0]=max(trace[i][0],1)
                if not _wall_clear(scene,q):continue
                indices.append(i);verified.append(value);break
            if not pending[i]:del pending[i]
        if not verified:break
        joints=[v["joints_rad"] for v in verified]
        many=getattr(scene,"valid_many",None)
        valid=([True]*len(joints) if hole_ik_only and not getattr(scene,"workplace_id",None) else
               many(joints) if many is not None else [scene.valid(q) for q in joints])
        if len(valid)!=len(verified):raise RuntimeError("Incomplete ATX collision batch")
        for i,value,ok in zip(indices,verified,valid):
            stop()
            if not (hole_ik_only and not getattr(scene,"workplace_id",None)):
                trace[i][0]=max(trace[i][0],2)
            if ok:
                accepted[i]=value
                pending.pop(i,None)
    return accepted


def _fast_batch(model, tasks, scene, pool, workers, stop, *, hole_ik_only=False, initial_accepted=None, trace=None):
    """Same ordered seeds/admission as V1, but stop solving a pose upon PASS.

    Each pose is independent; a round may solve/check multiple poses against
    the SAME verified station. Never cache a collision reply or skip CPU FK.
    """
    count=len(tasks)
    if trace is None:trace=[[0] for _ in tasks]
    accepted=(initial_accepted.copy() if initial_accepted is not None else
              _analytic_fast_pass(model,tasks,scene,stop,hole_ik_only=hole_ik_only,trace=trace))
    pending=[i for i,v in enumerate(accepted) if v is None]
    # V1 deduplicates within the fallback seed list (not against the first).
    seen=[[] for _ in tasks]
    max_seeds=max((len(t[2]) for t in tasks),default=0)
    fallback=None
    # A native moving-side pose already missed the analytic fast pass.
    # Start all its independent numerical seeds together on idle workers.
    parallel_seeds=(count==1 and pool is not None and max_seeds>=3 and
                    isinstance(scene,_DeferredPlacement) and type(model) is AxialIK)
    for seed_index in range(max_seeds):
        stop()
        active=[i for i in pending if seed_index<len(tasks[i][2])]
        if not active:break
        work=[(tasks[i][0],tasks[i][1],tasks[i][2][seed_index:seed_index+1]) for i in active]
        # Moving poses usually occupy a station alone.
        # Consume in original seed order; ROS stays in the parent.
        if parallel_seeds:
            if fallback is None:
                p,r,seeds=tasks[0]
                fallback=iter(pool.map(_job,[(p,r,[seed]) for seed in seeds],chunksize=1))
            values=[next(fallback)]
        else:
            values=(pool.map(_job,work,chunksize=max(1,len(work)//(workers*4)))
                    if pool else (_solve(model,t) for t in work))
        verified=[]; indices=[]
        for i,candidates in zip(active,values):
            stop()
            for candidate in candidates:
                q=np.asarray(candidate["joints_rad"])
                if seed_index>0:
                    if any(np.linalg.norm(q-a)<1e-4 for a in seen[i]):continue
                    seen[i].append(q)
                value=_checked(model,q,tasks[i][0],tasks[i][1])
                if value is not None:
                    trace[i][0]=max(trace[i][0],1)
                    if _wall_clear(scene,q):
                        indices.append(i);verified.append(value)
        if verified:
            joints=[v["joints_rad"] for v in verified]
            if hole_ik_only and not getattr(scene,"workplace_id",None):
                # Exact CPU FK and joint bounds already checked above.
                # These candidates are provisional, not collision PASS.
                valid=[True]*len(joints)
            else:
                valid_many=getattr(scene,"valid_many",None)
                valid=valid_many(joints) if valid_many is not None else [scene.valid(q) for q in joints]
            if len(valid)!=len(verified):raise RuntimeError("Incomplete ATX collision batch")
            for i,value,ok in zip(indices,verified,valid):
                stop()
                if not (hole_ik_only and not getattr(scene,"workplace_id",None)):
                    trace[i][0]=max(trace[i][0],2)
                if ok:accepted[i]=value
        pending=[i for i in pending if accepted[i] is None]
        if not pending:break
    return accepted


def _check_atx_initial_product(session):
    from AT3_Scene import check_analysis_initial_product
    check_analysis_initial_product(session, "ATX")


def _legacy_scene_class():
    from AT3_Scene import Session
    class LegacyATXScene(Session):
        check_initial_product=_check_atx_initial_product
    return LegacyATXScene


def _fast_scene_class():
    """Reuse the tested pose-only MOVE path, but keep ATX's original
    service timeouts, runtime checks, full fingerprint and cleanup semantics.
    AT2/AT3/AT4 use their own scene classes.
    """
    from AT3_Scene import Session
    from AT4_Scene import MovingScene, AnalysisBudget
    class FastATXScene(MovingScene):
        call=Session.call
        verify_fake=Session.verify_fake
        fingerprint=staticmethod(Session.fingerprint)
        check_initial_product=_check_atx_initial_product
        def __init__(self,node,vertices,faces,base):
            super().__init__(node,vertices,faces,base,AnalysisBudget(float("inf")))
    return FastATXScene


class CollisionServiceInterrupted(RuntimeError):
    """No verified reply. Stop this scan without interpreting it as collision."""


def collision_requests(node,session,client,make_request,joints,stop,*,progress=print):
    """Bound ROS backlog and drain each window before retrying or moving X.

    GPU/CPU IK batching stays unchanged. A late reply is accepted only while
    the same station is held and verified; no duplicate outstanding requests.
    """
    import rclpy
    out=[]
    offset=0
    width=getattr(session,"_atx_collision_window",4)
    def wait_ready():
        for attempt in range(2):
            stop()
            if client.wait_for_service(timeout_sec=6.):return
            progress(f"[ATX COLLISION] {client.srv_name} unavailable (attempt {attempt+1}/2)")
        raise CollisionServiceInterrupted(f"Service unavailable: {client.srv_name}")
    while offset<len(joints):
        stop()
        wait_ready()
        batch=joints[offset:offset+width]
        futures=[client.call_async(make_request(q)) for q in batch]
        # One bounded deadline per window, not per request. Leave placement
        # unchanged while draining outstanding read-only requests.
        deadline=time.monotonic()+15.
        for future in futures:
            if not future.done():
                rclpy.spin_until_future_complete(node,future,timeout_sec=max(0.,deadline-time.monotonic()))
        if any(not f.done() for f in futures):
            progress(f"[ATX COLLISION] slow reply at fixed X; draining {sum(not f.done() for f in futures)} outstanding requests; switching to single-request checks")
            width=1
            if session is not None:session._atx_collision_window=1
            deadline=time.monotonic()+15.
            for future in futures:
                if not future.done():
                    rclpy.spin_until_future_complete(node,future,timeout_sec=max(0.,deadline-time.monotonic()))
            if any(not f.done() for f in futures):
                raise CollisionServiceInterrupted(f"Service timeout: {client.srv_name}; outstanding replies did not drain")
            if session is not None:session.verify()
        # All previous calls have finished. A missing/errored reply can be
        # retried once at the same station, with one request in flight.
        for q,future in zip(batch,futures):
            try:response=future.result()
            except Exception:response=None
            if response is None:
                stop()
                width=1
                if session is not None:
                    session._atx_collision_window=1
                    session.verify()
                progress(f"[ATX COLLISION] missing reply; retrying one request at unchanged X")
                wait_ready()
                retry=client.call_async(make_request(q))
                rclpy.spin_until_future_complete(node,retry,timeout_sec=15.)
                if not retry.done():
                    raise CollisionServiceInterrupted(f"Service timeout: {client.srv_name}; single-request retry did not drain")
                try:response=retry.result()
                except Exception:response=None
                if response is None:
                    raise CollisionServiceInterrupted(f"Service returned no result: {client.srv_name}")
            out.append(bool(response.valid))
        offset+=len(batch)
        stop()
    return out


def x_grid(lo, hi, step):
    if not np.isfinite([lo, hi, step]).all() or hi < lo or step <= 0:
        raise ValueError("Invalid configured World X range")
    n = int(np.floor((hi-lo)/step+1e-9))
    if n > 10000:
        raise ValueError("ATX World X grid exceeds 10001 samples; increase X resolution")
    x = lo+step*np.arange(n+1)
    if hi-x[-1] > 1e-9:
        x = np.r_[x, hi]
    x[-1] = hi
    return x


def intervals(grid, passed):
    """Sampled contiguous runs only; unknown/failed samples break the run."""
    out = []
    for i in sorted(passed):
        if out and i == out[-1][-1]+1:
            out[-1].append(i)
        else:
            out.append([i])
    return [[float(grid[run[0]]), float(grid[run[-1]])] for run in out]


def validate_hole_ik_only(poses):
    """The opt-in is exclusive to explicitly marked manual insertion planes."""
    if not poses or len({p.get("group_id") for p in poses})!=1:
        raise ValueError("Provisional Hole ATX requires one explicit insertion-plane group")
    for p in poses:
        n=np.asarray(p.get("nozzle_mm"),float)
        h=np.asarray(p.get("surface_mm"),float)
        q=np.asarray(p.get("quat_xyzw"),float)
        if (p.get("hole_route") is not True or p.get("face")!=-1 or p.get("surface_id")!=-1
                or n.shape!=(3,) or h.shape!=(3,) or q.shape!=(4,)
                or not np.isfinite(np.r_[n,h,q]).all()
                or not np.allclose(n,h,atol=1e-6,rtol=0)
                or abs(np.linalg.norm(q)-1)>1e-5):
            raise ValueError("Provisional Hole ATX cannot include ordinary CAD poses")


def _side_detail_ids(ids,poses,solutions):
    """Spend the next bounded visit near a verified spray point, in path order."""
    passed={s["pose_index"] for s in solutions}
    anchors=[i for i in passed if poses[i].get("special_kind")=="visible_side"
             and poses[i].get("spray_on") and "special_point_index" in poses[i]]
    if not anchors:
        return ids[np.linspace(0,len(ids)-1,128,dtype=int)]
    # Use the longest untested spray block touching a passed knot. Previously
    # tested rows stay excluded. No other rows are removed from future visits.
    candidates=np.asarray([i for i in ids if poses[i].get("special_kind")=="visible_side"
                           and poses[i].get("spray_on")],int)
    if not len(candidates):return ids[:128]
    spans=np.split(candidates,np.flatnonzero(np.diff(candidates)!=1)+1)
    def score(span):
        return (int(span[0]-1 in passed or span[-1]+1 in passed),len(span))
    span=max(spans,key=score)
    chosen=span[-128:] if span[-1]+1 in passed else span[:128]
    if len(chosen)==128:return chosen
    other=ids[~np.isin(ids,chosen)]
    return np.sort(np.r_[chosen,other[:128-len(chosen)]])


def scan(model, poses, product, robot, lo, hi, step, scene, *,
         workers=4, backend=None, stop=lambda: None, progress=print,
         budget_s=240., envelope=True, engine="v2", hole_ik_only=False, joint_names=None, electrostatic=None):
    """Rank full grid by conservative reach support; exact IK + scene for samples.
    
    Search best envelope stations first, then every other potentially reachable
    station in both directions. A time budget never declares untested poses bad.
    """
    if engine not in ("v1","v2"):raise ValueError("Unknown ATX engine")
    if hole_ik_only:validate_hole_ik_only(poses)
    start = time.monotonic()
    grid = x_grid(lo, hi, step)
    if not poses:
        raise ValueError("No verified sparse geometry poses")
    product, robot = np.asarray(product,float), np.asarray(robot,float)
    inv = np.linalg.inv(robot)
    local = np.asarray([p["nozzle_mm"] for p in poses],float)/1000.
    rotations = inv[:3,:3] @ product[:3,:3] @ Rotation.from_quat([p["quat_xyzw"] for p in poses]).as_matrix()
    origin = local @ (inv[:3,:3]@product[:3,:3]).T + inv[:3,:3]@product[:3,3]+inv[:3,3]
    axis = inv[:3,0]
    offsets=np.asarray([p.get("conveyor_offset_m",0.) for p in poses],float)
    if not np.isfinite(offsets).all() or np.any(offsets<0):raise ValueError("Invalid conveyor pose offsets")
    moving=np.array(["conveyor_offset_m" in p for p in poses],bool)
    moving_side=engine=="v2" and not hole_ik_only and any(
        moving[i] and p.get("special_kind")=="visible_side" for i,p in enumerate(poses))
    adaptive_rotations={}
    if electrostatic is not None and len(model.lower)==6 and not hole_ik_only:
        from Electrostatic_Pose import options
        mesh,cone=electrostatic
        frame=inv[:3,:3]@product[:3,:3]
        for i,p in enumerate(poses):
            stop()
            if p.get("manual_pose_only") or p.get("hole_route") or p.get("special_kind"):continue
            adaptive_rotations[i]=[frame@r for r in options(mesh,local[i],
                np.asarray(p["surface_mm"])*.001,int(p["face"]),
                Rotation.from_quat(p["quat_xyzw"]).as_matrix(),cone)]
        progress("[ATX] Adaptive electrostatic: bounded CAD-visible footprint orientation recovery")
    adaptive_reach=np.array([any(np.linalg.norm(r[:,2]-rotations[i,:,2])>1e-10
        for r in adaptive_rotations.get(i,())) for i in range(len(poses))],dtype=bool)
    preferred_x=float(product[0,3])
    if envelope:
        center, radius, axial = hand_reach_bound(model)
        radius+=1e-5+abs(axial)*1e-4
        radii=np.full(len(poses),radius)
        radii[adaptive_reach]+=2*abs(axial)
        relative = origin-axial*rotations[:,:,2]-center
        along = relative@axis
        if moving_side:
            # Wrist-centre projection, including actual conveyor offsets.
            preferred_x=float(product[0,3]-np.median(along+offsets))
        perp = np.sum((relative-along[:,None]*axis)**2,axis=1)
        cap = np.sqrt(np.maximum(0.,radii**2-perp))
        lower = product[0,3]-along-cap
        upper = product[0,3]-along+cap
        eligible = (perp<=radii**2+1e-9)
    else:
        lower=np.full(len(poses),lo); upper=np.full(len(poses),hi); eligible=np.ones(len(poses),bool)
    lower=lower-offsets;upper=np.where(moving,np.minimum(upper-offsets,hi-offsets),upper)
    eligible &= np.array([not p.get("conveyor_unplanned") for p in poses],bool)
    def mask(x):
        return eligible & (x>=lower-1e-8) & (x<=upper+1e-8)
    scores = [int(mask(x).sum()) for x in grid]
    eligible_stations=[i for i,score in enumerate(scores) if score]
    # Scan widely spaced stations first, then refine around measured successes.
    # The conservative range still covers the full configured X grid.
    coarse=set(eligible_stations[j] for j in np.linspace(
        0,len(eligible_stations)-1,min(13,len(eligible_stations)),dtype=int)) if eligible_stations else set()
    reference=int(np.argmin(abs(grid-preferred_x))) if moving_side else len(grid)/2
    if moving_side and eligible_stations:
        coarse.add(max(eligible_stations,key=lambda i:(scores[i],-abs(i-reference),-i)))
    coarse_order=sorted(coarse,key=lambda i:(-scores[i],abs(i-reference),i))
    remaining=set(eligible_stations)
    ranked={}
    d1=np.array([i for i,p in enumerate(poses) if "d1_time_s" in p],dtype=int)
    if len(d1):
        from D1_Vertical import check_scene
        times=np.array([poses[i]["d1_time_s"] for i in d1])
        preferred=float(poses[d1[0]]["d1_start_m"])
        world=local[d1]@product[:3,:3].T+offsets[d1,None]*[1,0,0]
        powder=all(poses[i].get("powder_sync") is True for i in d1)
        auto=powder and all(poses[i].get("auto_side") is True for i in d1)
        if (hole_ik_only or len(d1)<3 or not np.isfinite(times).all() or times[0]!=0
                or np.any(np.diff(times)<=0) or np.ptp(world[:,0])>(.0080001 if auto else 1e-7)
                or np.ptp(world[:,1])>(.0500001 if powder else 1e-7)
                or not all(poses[i].get("spray_on") for i in d1)):
            raise ValueError("D1 requires a complete fixed XY continuous spray passage")
    def station_order():
        if len(d1):
            for i in sorted(eligible_stations,key=lambda j:(abs(grid[j]-preferred),j)):
                yield i,False
            return
        if moving_side:
            # Every coarse location gets a bounded probe first. Then alternate
            # filling unsampled gaps with bounded refinement of measured hits.
            # No candidate is discarded because a probe failed.
            for i in coarse_order:yield i,True
            while True:
                pending=[i for i in eligible_stations
                    if len(records.get(i,{}).get("checked_ids",()))<scores[i]]
                if not pending:return
                unknown=[i for i in pending if i not in ranked]
                promising=[i for i in pending if i in ranked and scores[i]==len(poses)
                    and records[i]["checked_ids"] and len(records[i]["solutions"])==len(records[i]["checked_ids"])]
                if promising:
                    focus=max(promising,key=lambda i:(len(records[i]["checked_ids"]),-abs(i-reference),-i))
                    # Finish promising positions in bounded chunks, while still
                    # returning to gap exploration each round.
                    for _ in range(4):
                        if len(records[focus]["checked_ids"])>=scores[focus] or records[focus]["unresolved_ids"]:break
                        yield focus,False
                if unknown:
                    known=np.array(sorted(ranked),dtype=int)
                    if len(known):
                        v=np.array(unknown,dtype=int)
                        right=np.clip(np.searchsorted(known,v),0,len(known)-1)
                        left=np.maximum(right-1,0)
                        distance=np.minimum(abs(v-known[left]),abs(v-known[right]))
                        i=max(zip(unknown,distance),key=lambda pair:
                            (pair[1],scores[pair[0]],-abs(pair[0]-reference),-pair[0]))[0]
                    else:
                        i=max(unknown,key=lambda i:(scores[i],-abs(i-reference),-i))
                    yield i,True
                candidates=[i for i in pending if i in ranked
                    and len(records[i]["checked_ids"])<scores[i]
                    and (ranked[i]>0 or not unknown)]
                if candidates:
                    i=max(candidates,key=lambda i:(ranked[i],len(records[i]["checked_ids"]),
                        -abs(i-reference),-i))
                    yield i,False
            return
        for i in coarse_order: yield i,True
        while remaining:
            if ranked:
                known=np.array(sorted(ranked))
                pending=np.array(sorted(remaining))
                right=np.clip(np.searchsorted(known,pending),0,len(known)-1)
                left=np.maximum(right-1,0)
                near=np.where(abs(known[left]-pending)<=abs(known[right]-pending),known[left],known[right])
                i=int(max(zip(pending,near),key=lambda pair:(ranked[int(pair[1])],scores[pair[0]],-abs(pair[1]-pair[0]),-pair[0]))[0])
            else:
                i=max(remaining,key=lambda i:(scores[i],-abs(i-len(grid)/2)))
            remaining.remove(i)
            yield i,False

    backend = backend or get_backend()
    workers = max(1,min(int(workers),8,os.cpu_count() or 1))
    progress(f"[ATX {engine.upper()}] {len(poses)} sparse poses; {len(grid)} configured X samples; {workers} CPU IK workers; {backend.name} optional seeds")
    if hole_ik_only:progress("[ATX HOLE] Provisional IK and fixed workplace checks; CAD collision validation required at AT2." if getattr(scene,"workplace_id",None) else "[ATX HOLE] Provisional IK only; no collision service or X scene placement. Full collision validation required at AT2.")
    records = {i:dict(index=i,x_m=float(grid[i]),reach_bound_count=0,checked_ids=[],solutions=[],unresolved_ids=[])
               for i,score in enumerate(scores) if not score}
    passed = [[] for _ in poses]
    hints = {}
    # Request-local IK candidate cache for camera-visible side poses only.
    # Cached joints still pass exact CPU FK, wall clearance and current-station
    # collision validation before they can be admitted.
    side_pose_ids = {i for i,p in enumerate(poses) if p.get("special_kind") == "visible_side"}
    side_ik_cache = {}
    # The URDF chain is immutable for one scan. Validate its analytic
    # dimensions once, never reuse an IK or collision verdict.
    analytic_geometry=None
    if moving_side and type(model) is AxialIK and len(model.lower)==6:
        from Aubo_Axial_Analytic import dimensions
        analytic_geometry=dimensions(model)
    last_update=time.monotonic()
    placements=0
    # Read-only diagnostics for camera-visible side poses. Keep the production
    # transform and admission path unchanged; report both coordinate frames.
    if side_pose_ids:
        sample_ids=sorted(side_pose_ids)[:5]
        world_nozzles=(local @ product[:3,:3].T)+product[:3,3]
        robot_nozzles=(world_nozzles @ inv[:3,:3].T)+inv[:3,3]
        progress("[ATX SIDE DIAGNOSTIC] Product->World->Robot-base transform (metres):")
        progress("[ATX SIDE DIAGNOSTIC] product translation XYZ="+
                 np.array2string(product[:3,3],precision=5)+
                 "; robot-base translation XYZ="+np.array2string(robot[:3,3],precision=5))
        progress("[ATX SIDE DIAGNOSTIC] robot-base conveyor X axis="+
                 np.array2string(axis,precision=6)+
                 "; configured World-X scan=[%.5f, %.5f] m"%(float(grid[0]),float(grid[-1])))
        for i in sample_ids:
            progress("[ATX SIDE DIAGNOSTIC] pose=%d offset=%.5f m product-local=%s world=%s robot-base=%s envelope=%s"%
                     (i,offsets[i],np.array2string(local[i],precision=5),
                      np.array2string(world_nozzles[i],precision=5),
                      np.array2string(robot_nozzles[i],precision=5),
                      "ELIGIBLE" if eligible[i] else "OUTSIDE/UNPLANNED"))
        progress("[ATX SIDE DIAGNOSTIC] visible-side poses=%d; envelope-eligible=%d; excluded=%d"%
                 (len(side_pose_ids),sum(bool(eligible[i]) for i in side_pose_ids),
                  sum(not bool(eligible[i]) for i in side_pose_ids)))
    pool = ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init,initargs=(model,)) if workers>1 else None
    interrupted=None
    prior_entry=None
    diagnostics={}
    prior_diagnostic=None
    outcome_keys=("ik_unresolved_poses","wall_blocked_poses","collision_blocked_poses","passed_poses")
    try:
        for idx,probe in station_order():
            stop()
            if time.monotonic()-start >= budget_s:
                break
            x = float(grid[idx])
            ids = np.flatnonzero(mask(x))
            # Station updates only append rows. Snapshot list boundaries
            # without recursively copying every previously verified joint.
            previous=records.get(idx)
            prior_entry=({k:v.copy() if isinstance(v,list) else v for k,v in previous.items()}
                         if previous is not None else None)
            prior_diagnostic=copy.deepcopy(diagnostics.get(idx))
            counts=diagnostics.setdefault(idx,dict.fromkeys(outcome_keys,0))
            entry = records.setdefault(idx,dict(index=idx,x_m=x,reach_bound_count=len(ids),
                checked_ids=[],solutions=[],unresolved_ids=[]))
            if len(d1):
                part=np.intersect1d(ids,d1)
                ids=np.setdiff1d(ids,d1)
                rows=[]
                if len(part)==len(d1):
                    starts=x+offsets[d1]
                    points=origin[d1]+(starts-product[0,3])[:,None]*axis
                    def bounded_stop():
                        stop()
                        if time.monotonic()-start>=budget_s:raise TimeoutError("D1 scan budget")
                    try:
                        rows=check_scene(model,scene,points,rotations[d1],times,product,inv,
                                         starts,bounded_stop,_checked,_wall_clear)
                    except TimeoutError as exc:
                        if str(exc)!="D1 scan budget":raise
                        scene.verify()
                        interrupted=str(exc)
                        break
                    entry["checked_ids"].extend(part.tolist())
                    if rows:
                        entry["solutions"].extend(dict(row,pose_index=int(i)) for i,row in zip(d1,rows))
                        counts["passed_poses"]+=len(rows)
                        progress(f"[D1] X={x:.6f} m: all {len(rows)} fixed-pose knots passed on one joint branch.")
                    else:
                        entry["unresolved_ids"].extend(part.tolist())
                if not len(ids):
                    if rows:break
                    continue
            if probe and len(ids)>16:
                ids=ids[np.linspace(0,len(ids)-1,16,dtype=int)]
            already=set(entry["checked_ids"])
            ids=np.array([i for i in ids if int(i) not in already],dtype=int)
            if not len(d1) and moving_side and not probe and len(ids)>128:
                ids=_side_detail_ids(ids,poses,entry["solutions"])
            if not len(ids): continue
            # Work in bounded chunks: CPU workers never access ROS; all scene
            # checks happen in the parent under the same verified placement.
            chunk_size=(128 if backend.cp is not None else max(16,workers*4)) if engine=="v2" else max(8,workers*2)
            # Group the exact product stations, never round a moving pose to
            # a nearby sampled X. Ordinary poses retain their original batch.
            chunks=[]
            ordered=ids[np.argsort(offsets[ids],kind="stable")]
            boundaries=np.r_[0,np.flatnonzero(np.diff(offsets[ordered])!=0)+1,len(ordered)]
            for begin,end in zip(boundaries[:-1],boundaries[1:]):
                same=ordered[begin:end]
                chunks.extend((float(offsets[same[0]]),same[j:j+chunk_size])
                              for j in range(0,len(same),chunk_size))
            # IK proposals are independent of the scene: group different exact
            # conveyor offsets on the GPU, but never group their collision replies.
            gpu_cache={};gpu_done=set()
            block_for={int(i):j//128 for j,i in enumerate(ids)} if moving_side else {}
            placed=None
            for displacement,chunk in chunks:
                stop()
                if time.monotonic()-start >= budget_s: break
                now=time.monotonic()
                if moving_side and now-last_update>=5.:
                    progress(f"[ATX SIDE] X={x:.6f} m; checked {len(entry['checked_ids'])}/{scores[idx]}; "
                             f"passed {len(entry['solutions'])}; CAD placements {placements}; "
                             f"scan {now-start:.1f}/{budget_s:.1f}s")
                    last_update=now
                actual_x=x+displacement
                def ensure_placement():
                    nonlocal placed,placements
                    if placed!=actual_x and not hole_ik_only:
                        if placed is not None and not getattr(scene,"place_verifies_previous",False):
                            scene.verify()
                        transform=product.copy();transform[0,3]=actual_x
                        scene.place(inv@transform);placed=actual_x;placements+=1
                if moving_side and getattr(scene,"atx_deferred_placement",False):
                    check_scene=_DeferredPlacement(scene,ensure_placement)
                else:
                    ensure_placement()
                    check_scene=scene
                positions=origin[chunk]+(actual_x-product[0,3])*axis
                rs=rotations[chunk]
                seeds=[hints.get(int(i),scene.arm) for i in chunk]
                analytical=[None]*len(chunk)
                trace=[[0] for _ in chunk]
                cached_indices=[]
                if engine=="v2" and side_pose_ids and not hole_ik_only:
                    for j,pose_index in enumerate(chunk):
                        pose_index=int(pose_index)
                        if pose_index not in side_pose_ids:continue
                        key=(np.asarray(positions[j],dtype=np.float64).tobytes()+
                             np.asarray(rs[j],dtype=np.float64).tobytes())
                        candidate=side_ik_cache.get(key)
                        if candidate is None:continue
                        # Do not reuse a previous collision reply or skip FK.
                        verified=_checked(model,candidate,positions[j],rs[j])
                        if verified is not None:
                            trace[j][0]=max(trace[j][0],1)
                            if _wall_clear(check_scene,verified["joints_rad"]):
                                cached_indices.append((j,verified))
                if cached_indices:
                    cached_joints=[value["joints_rad"] for _,value in cached_indices]
                    valid_many=getattr(check_scene,"valid_many",None)
                    cached_valid=(valid_many(cached_joints) if valid_many is not None else
                                  [check_scene.valid(q) for q in cached_joints])
                    if len(cached_valid)!=len(cached_indices):
                        raise RuntimeError("Incomplete ATX cached-side collision batch")
                    for (j,value),ok in zip(cached_indices,cached_valid):
                        trace[j][0]=max(trace[j][0],2)
                        if ok:analytical[j]=value
                uncached=[j for j,value in enumerate(analytical) if value is None]
                if engine=="v2" and uncached:
                    proposals=_analytic_fast_pass(model,
                        [(positions[j],rs[j],[seeds[j]]) for j in uncached],
                        check_scene,stop,hole_ik_only=hole_ik_only,trace=[trace[j] for j in uncached],geometry=analytic_geometry)
                    for j,value in zip(uncached,proposals):analytical[j]=value
                pending=[i for i,v in enumerate(analytical) if v is None]
                gpu={}
                if pending and moving_side and backend.cp is not None:
                    for block in sorted({block_for[int(chunk[j])] for j in pending}):
                        if block in gpu_done:continue
                        gpu_done.add(block)
                        batch=ids[128*block:128*(block+1)]
                        goals=origin[batch]+(x+offsets[batch]-product[0,3])[:,None]*axis
                        proposed=axial_gpu_seed_batch(model,goals,rotations[batch],
                            [hints.get(int(i),scene.arm) for i in batch],backend,stop)
                        if len(proposed)==len(batch):
                            gpu_cache.update(zip(map(int,batch),proposed))
                    gpu={j:gpu_cache[int(chunk[j])] for j in pending if int(chunk[j]) in gpu_cache}
                elif pending:
                    proposed=axial_gpu_seed_batch(model,positions[pending],rs[pending],
                        [seeds[i] for i in pending],backend,stop)
                    if len(proposed)==len(pending):gpu=dict(zip(pending,proposed))
                tasks=[]
                for j,(p,r,seed) in enumerate(zip(positions,rs,seeds)):
                    proposals=([] if analytical[j] is not None else
                               ([gpu[j]] if j in gpu else [])+list(model.seeds(seed,4)))
                    tasks.append((p,r,proposals))
                if engine=="v2":
                    # A large GPU launch need not make CPU cancellation and
                    # the existing scan budget wait for 128 difficult IK poses.
                    cpu_chunks=max(16,workers*4)
                    for begin in range(0,len(chunk),cpu_chunks):
                        stop()
                        if time.monotonic()-start >= budget_s:break
                        part=chunk[begin:begin+cpu_chunks]
                        values=_fast_batch(model,tasks[begin:begin+cpu_chunks],check_scene,pool,workers,stop,
                            hole_ik_only=hole_ik_only,initial_accepted=analytical[begin:begin+cpu_chunks],
                            trace=trace[begin:begin+cpu_chunks])
                        for j,(i,value) in enumerate(zip(part,values)):
                            i=int(i)
                            if value is None and i in adaptive_rotations and time.monotonic()-start<budget_s:
                                from Electrostatic_Pose import solve_options
                                rs_alt=adaptive_rotations[i]
                                p=positions[begin+j];seed=seeds[begin+j]
                                candidates=solve_options(model,p,rs_alt,seed,backend,stop)
                                for q,r,k in sorted(candidates,key=lambda v:(v[2],np.linalg.norm(v[0]-seed))):
                                    stop()
                                    if time.monotonic()-start>=budget_s:break
                                    checked=_checked(model,q,p,rs_alt[k])
                                    if checked is not None:
                                        trace[begin+j][0]=max(trace[begin+j][0],1)
                                        if _wall_clear(check_scene,q):
                                            trace[begin+j][0]=max(trace[begin+j][0],2)
                                            if check_scene.valid(q):
                                                value=dict(checked,electrostatic_footprint_proposal=True);break
                            entry["checked_ids"].append(i)
                            counts[outcome_keys[3 if value is not None else trace[begin+j][0]]]+=1
                            if value is None:
                                entry["unresolved_ids"].append(i)
                            else:
                                entry["solutions"].append(dict(pose_index=i,**value,**({"actual_world_x_m":actual_x} if moving[i] else {})))
                                passed[i].append(idx)
                                hints[i]=np.asarray(value["joints_rad"])
                                if i in side_pose_ids:
                                    key=(np.asarray(positions[begin+j],dtype=np.float64).tobytes()+
                                         np.asarray(rs[begin+j],dtype=np.float64).tobytes())
                                    side_ik_cache[key]=np.asarray(value["joints_rad"],dtype=np.float64).copy()
                    continue
                # First try the existing exact joint hint/GPU seed; expensive
                # alternate branches are only needed for failed or colliding poses.
                fast=[(p,r,seeds[:1]) for p,r,seeds in tasks]
                values=pool.map(_job,fast) if pool else (_solve(model,t) for t in fast)
                retry=[]
                def admit(i,candidates,p,r):
                    for candidate in candidates:
                        verified=_checked(model,candidate["joints_rad"],p,r)
                        if verified is not None and _wall_clear(scene,verified["joints_rad"]) and ((hole_ik_only and not getattr(scene,"workplace_id",None)) or scene.valid(verified["joints_rad"])):
                            entry["solutions"].append(dict(pose_index=i,**verified,**({"actual_world_x_m":actual_x} if moving[i] else {})))
                            passed[i].append(idx); hints[i]=np.asarray(verified["joints_rad"])
                            return True
                    return False
                for j,(i,candidates,p,r) in enumerate(zip(chunk,values,positions,rs)):
                    stop()
                    if admit(int(i),candidates,p,r):
                        entry["checked_ids"].append(int(i))
                    else: retry.append(j)
                fallback=[(tasks[j][0],tasks[j][1],tasks[j][2][1:]) for j in retry]
                values=pool.map(_job,fallback) if pool else (_solve(model,t) for t in fallback)
                for j,candidates in zip(retry,values):
                    stop()
                    i=int(chunk[j]); entry["checked_ids"].append(i)
                    if not admit(i,candidates,positions[j],rs[j]):
                        entry["unresolved_ids"].append(i)
            if not hole_ik_only or getattr(scene,"workplace_id",None):scene.verify()
            ranked[idx]=len(entry["solutions"])*entry["reach_bound_count"]/max(1,len(entry["checked_ids"]))
            progress(f"[ATX] {'Coarse probe' if probe else 'Detailed scan'} X={x:.6f} m: "
                     f"{len(entry['solutions'])}/{len(entry['checked_ids'])} checked poses "+
                     ("IK-provisional; " if hole_ik_only else "passed; ")+
                     f"{len(records)}/{len(grid)} stations screened; {time.monotonic()-start:.1f}s")
    except CollisionServiceInterrupted as exc:
        # No placement change after an unconfirmed collision batch. Preserve
        # previously verified stations only, including an earlier probe of this
        # station, never partially admitted results from this visit.
        if prior_entry is None:records.pop(idx,None)
        else:records[idx]=prior_entry
        if prior_diagnostic is None:diagnostics.pop(idx,None)
        else:diagnostics[idx]=prior_diagnostic
        interrupted=str(exc)
        progress(f"[ATX COLLISION] {interrupted}; scan stopped with verified partial results only. Unchecked poses remain unknown.")
    finally:
        if pool: pool.shutdown(wait=True,cancel_futures=True)
    # Rebuild intervals from retained, verified entries (including rollback).
    passed=[[] for _ in poses]
    for i,entry in records.items():
        for solution in entry["solutions"]:passed[solution["pose_index"]].append(i)
    stations=sorted(records.values(),key=lambda s:s["index"])
    best=max(stations,key=lambda s:len(s["solutions"]),default=None)
    complete=(len(stations)==len(grid) and all(len(s["checked_ids"])==s["reach_bound_count"] for s in stations))
    # Only fully examined stations contribute to the best-zone interval;
    # a gap in sampling is not evidence of a continuous feasible interval.
    complete_stations=[s for s in stations if len(s["checked_ids"])==s["reach_bound_count"]]
    max_pass=max((len(s["solutions"]) for s in complete_stations),default=0)
    zone=intervals(grid,[s["index"] for s in complete_stations if max_pass and len(s["solutions"])>=.8*max_pass])
    if side_pose_ids:
        side_checked=sum(sum(i in side_pose_ids for i in entry["checked_ids"]) for entry in stations)
        side_unresolved=sum(sum(i in side_pose_ids for i in entry["unresolved_ids"]) for entry in stations)
        side_passed=sum(sum(sol["pose_index"] in side_pose_ids for sol in entry["solutions"]) for entry in stations)
        progress("[ATX SIDE DIAGNOSTIC] scan totals: checked=%d passed=%d unresolved=%d; per-pose passed-stations min/median/max=%s"%
                 (side_checked,side_passed,side_unresolved,
                  np.array2string(np.array([np.min([len(passed[i]) for i in side_pose_ids]),
                      np.median([len(passed[i]) for i in side_pose_ids]),
                      np.max([len(passed[i]) for i in side_pose_ids])]))))
    return dict(status="ATX_HOLE_IK_PROVISIONAL" if hole_ik_only else "ATX_POSE_FEASIBILITY_ONLY",
        **({"collision_validation":"DEFERRED_TO_AT2"} if hole_ik_only else {}),executable=False,best_zone_sampled_m=zone,
        poses=poses,world_x_m=grid.tolist(),reach_bound_counts=scores,stations=stations,
        reach_bound_x_m=[[float(a-1e-8),float(b+1e-8)] if ok else None
                         for a,b,ok in zip(lower,upper,eligible)],
        complete=complete and interrupted is None,**({"interruption_reason":interrupted} if interrupted else {}),best_x_m=best["x_m"] if best and best["solutions"] else None,
        best_pass_count=len(best["solutions"]) if best else 0,
        sampled_intervals=[intervals(grid,p) for p in passed],
        **(dict(diagnostic_totals={key:sum(c[key] for c in diagnostics.values()) for key in outcome_keys},
                station_diagnostics=[dict(index=i,x_m=float(grid[i]),**c) for i,c in sorted(diagnostics.items())],
                search_progress=dict(eligible_stations=len(eligible_stations),
                    probed_stations=sum(bool(s["checked_ids"]) for s in stations),
                    fully_checked_eligible_stations=sum(s["reach_bound_count"]>0 for s in complete_stations),
                    remaining_pose_station_checks=sum(scores)-sum(len(s["checked_ids"]) for s in stations)))
            if engine=="v2" else {}),
        backend=backend.name,gpu_batches=backend.gpu_calls,workers=workers,
        pose_mode="adaptive" if electrostatic is not None else "precision",
        elapsed_s=time.monotonic()-start,joint_names=JOINTS if joint_names is None else list(joint_names),
        note=(("Provisional independent axial IK, joint bounds and fixed workplace checks; CAD collision validation deferred to AT2. " if getattr(scene,"workplace_id",None) else "Provisional independent axial IK and joint bounds only; collision validation deferred to AT2. ")
              if hole_ik_only else "Independent axial pose and collision checks only; conveyor offsets use exact moving product stations. ")+
             "Unresolved is not proof of infeasibility. No motion or coating coverage certified.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("request",type=Path); parser.add_argument("mesh",type=Path)
    parser.add_argument("output",type=Path); parser.add_argument("stop",type=Path)
    args=parser.parse_args()
    request=json.loads(args.request.read_text())
    hole_ik_only=request.get("hole_ik_only",False)
    if type(hole_ik_only) is not bool:raise ValueError("Invalid Hole ATX mode")
    if hole_ik_only:validate_hole_ik_only(request["poses"])
    engine=os.environ.get("AUBO_ATX_ENGINE","v2").lower()
    if engine not in ("v1","v2"):raise ValueError("AUBO_ATX_ENGINE must be v1 or v2")
    name=request.get("robot_name","robot1")
    if name not in ("robot1","robot2","robot3"): raise ValueError("Unsupported ATX robot")
    if name=="robot1" and os.environ.get("LEGACY7_ANALYSIS_ROBOT") not in (None,"","robot1"):
        raise RuntimeError("Robot 1 ATX cannot use another robot runtime")
    base,tip,joints,ns="legacy7_body_link0","legacy7_left_hand_tcp",JOINTS,""
    if name in ("robot2","robot3"):
        if os.environ.get("LEGACY7_ANALYSIS_ROBOT")!=name or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
            raise RuntimeError("ATX request does not match isolated robot")
        if name=="robot2":
            from Robot2_Analysis import BASE,TIP,JOINTS as scoped_joints,NAMESPACE
            from Robot2_ATX_Scene import Robot2Scene as ScopedScene
        else:
            from Robot3_Analysis import BASE,TIP,JOINTS as scoped_joints,NAMESPACE
            from Robot3_ATX_Scene import Robot3Scene as ScopedScene
        base,tip,joints,ns=BASE,TIP,scoped_joints,NAMESPACE
    import rclpy
    from moveit_msgs.srv import GetStateValidity
    rclpy.init()
    node=rclpy.create_node(name+"_atx_pose_feasibility")
    session=None
    def stop():
        if args.stop.exists(): raise RuntimeError("ATX cancelled")
    try:
        product=np.asarray(request["product"]); robot=np.asarray(request["robot"])
        scene_type=ScopedScene if name in ("robot2","robot3") else (_fast_scene_class() if engine=="v2" else _legacy_scene_class())
        with np.load(args.mesh,allow_pickle=False) as mesh:
            session=scene_type(node,mesh["vertices"]/1000.,mesh["faces"],np.linalg.inv(robot)@product)
        model=AxialIK(session.read_description("move_group"),base,tip,joints)
        if not hole_ik_only:
            client=node.create_client(GetStateValidity,ns+"/check_state_validity")
            def make_request(q):
                req=GetStateValidity.Request()
                req.robot_state=copy.deepcopy(session.original.robot_state)
                req.robot_state.is_diff=False
                js=req.robot_state.joint_state
                positions=list(js.position)
                for name,value in zip(joints,q): positions[list(js.name).index(name)]=float(value)
                js.position=positions
                req.group_name=""
                return req
            def valid(q):
                return bool(session.call(client,make_request(q)).valid)
            session.valid=valid
            if engine=="v2":
                session.valid_many=lambda qs:collision_requests(node,session,client,make_request,qs,stop,progress=lambda s:print(s,flush=True))
        result=scan(model,request["poses"],product,robot,request["lo"],request["hi"],request["step"],
                    session,workers=request["workers"],stop=stop,progress=lambda s:print(s,flush=True),
                    budget_s=request.get("budget_s",240.),engine=engine,hole_ik_only=hole_ik_only,joint_names=joints)
        if hole_ik_only:session.verify_fake()
    finally:
        try:
            if session is not None: session.restore()
        finally:
            node.destroy_node(); rclpy.shutdown()
    stop()
    args.output.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
