"""One-station, bounded Integrated F6 search. No controller output."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from itertools import permutations
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from uuid import uuid4
from math import factorial
import json
import multiprocessing
import numpy as np
from core.side_coverage import accepted, preference
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

from core import f6_station as station
from core.f6_parallel import capacity
from core.f6_groups import GROUP as IDS

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"flange":"Flange", "hole":"Hole", "visible_side":"Side", "large_opening":"Large Opening"}
emit = station._progress_event


def setup(*args):
    global geometry
    station._init(*args)
    geometry = {}


def coverage(ctx, mask, kind, patches, xyz, quat, cancel, *, metrics=None):
    """Weighted, first-hit cone estimates against the entire collision mesh."""
    from core.fast_paint_coverage import VTKSurface, _triangle_samples, cone_hit_indices
    from core.compute_backend import get_backend
    xyz, quat = np.asarray(xyz, float), np.asarray(quat, float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
            or quat.shape != (len(xyz),4) or not np.isfinite(xyz).all()
            or not np.isfinite(quat).all()):
        raise ValueError("Expected one finite position and orientation per spray sample")
    v, f, profile = ctx["vertices"], ctx["faces"], ctx["profile"]
    if kind not in geometry:
        target = mask & np.isin(ctx["labels"], patches)
        points, ids, weights, cross, areas = _triangle_samples(
            v, f, target, ctx["spacing"], cancel, 24000, adaptive=True)
        if set(ctx["labels"][ids]) != set(patches):
            raise ValueError("Missing coverage samples on assigned surfaces")
        normals = np.zeros_like(cross)
        normals[ids] = cross[ids] / (2*areas[ids,None])
        if "cad" not in geometry:
            geometry["cad"] = VTKSurface(v,f,profile,1.,solid_gun=True)
        geometry[kind] = points, ids, weights, normals, cKDTree(points)
    points, ids, weights, normals, tree = geometry[kind]
    hits = np.zeros(len(ids),bool)
    tangent = np.tan(np.deg2rad(profile["spray_cone_angle_deg"])/2)
    reach = 150. if kind in ("visible_side","rear_flange") else float(profile["standoff_mm"])
    if not 0 < tangent < np.inf or not 0 < reach < np.inf:
        raise ValueError("Invalid footprint settings")
    radius = (reach+.25)*np.hypot(1,tangent)
    backend = get_backend()
    def stop():
        if cancel.is_set():
            raise RuntimeError("Integrated F6 cancelled")
    for p,axis in zip(xyz,Rotation.from_quat(quat).as_matrix()[:,:,2]):
        stop()
        if hits.all():
            break
        found = cone_hit_indices(p,axis,points,ids,normals,tree,hits,tangent,
                                 reach+.25,radius,geometry["cad"],stop,backend=backend)
        hits[found] = True
    # Accumulate in compact bins even for sparse, nonconsecutive CAD IDs.
    labels, bins = np.unique(ctx["labels"][ids], return_inverse=True)
    if set(labels) != set(patches) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Inconsistent coverage samples for assigned surfaces")
    totals = np.bincount(bins, weights)
    painted = np.bincount(bins[hits], weights[hits], minlength=len(labels))
    if not len(totals) or not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Missing positive sampled area on an assigned surface")
    ratios = dict(zip(labels, painted / totals))
    scores = {str(patch):float(ratios[patch]) for patch in patches}
    if kind in ("visible_side","rear_flange"):
        # The selected Side is one weighted target, even if an entire patch
        # remains unresolved. Preserve zero patch scores for reassignment.
        percent = 100.*float(weights[hits].sum())/float(weights.sum())
        if not accepted(percent):
            raise ValueError(f"Side replay covers {percent:.4f}% of selection (minimum 70%)")
        if metrics is not None:
            metrics["side_coverage_percent"] = percent
    elif not all(0 < x <= 1 for x in scores.values()):
        raise ValueError(f"No sampled spray coverage on an assigned surface: {scores}")
    return scores


def replay(ctx,robot,path):
    from core.aubo_preview import load_model
    from core.aubo_workplace import saved_bases
    from core.aubo_replay import load_track
    model,_ = load_model(ROOT)
    return load_track(path,robot,model,ctx["vertical_config"][0]["workspace_conveyor_speed_mm_s"],
                      ctx["bases"][robot],saved_bases(ROOT),product=ctx["product"])


def opening_method(ctx,robot,mask,kind,selected,views,event,progress):
    from core.f6_cell import analyse_method
    if len(selected)==1 or getattr(event,"atxx_path",None) is not None:
        # A plain entrance selection otherwise returns an inspection guide only.
        return analyse_method(ctx,robot,mask,kind,selected,dict(views,atx_open_orbit=True),event,progress)
    from core.f6_groups import run_method
    from core.f6_openings import inspect
    from core.aubo_atx import validate_profile
    validate_profile(ctx["profile"])
    def stop():
        if event.is_set():
            raise RuntimeError("Integrated F6 cancelled")
    return run_method(kind,selected,inspect,ctx["vertices"],ctx["faces"],ctx["labels"],
                      mask,views["entrances"],ctx["profile"],ctx["spacing"],event,progress,
                      ctx["product"],ctx["bases"][robot],ctx["vertical_config"],robot,stop)


def opening_candidate(ctx,robot,job,root,event,progress,*,capture=None):
    import hashlib
    key,kind,(lo,hi),mask,(selected,views)=job
    motion,requested,maximum=ctx["vertical_config"]
    motion=dict(motion,workspace_x_min_m=lo/1000,workspace_x_max_m=hi/1000)
    local=dict(ctx,vertical_config=(motion,requested,maximum))
    def report(line):
        emit(progress,kind,"log",str(line),candidate=key,group_status="running")
    report("Checking opening trajectory and conveyor window")
    data=opening_method(local,robot,mask,kind,selected,views,event,report)
    record=station.complete(data,selected,robot,kind)
    csv,joints,analysis=data["at4"]["_export_payload"]
    groups=json.loads(joints)
    if (len(groups)!=1 or str(groups[0]["group_id"])!=str(IDS[kind])
            or groups[0].get("side_coverage_status")=="PARTIAL_TARGETS_PENDING"):
        raise ValueError("Incomplete opening group")
    xs=np.asarray(groups[0]["world_x_m"],float)*1000
    if (xs.ndim!=1 or len(xs)<2 or not np.isfinite(xs).all() or np.any(np.diff(xs)<=0)
            or xs[0]<lo-1e-5 or xs[-1]>hi+1e-5):
        raise ValueError("Opening track outside requested interval")
    for suffix,content in ((".csv",csv),(".csv.joints.json",joints),(".analysis",analysis)):
        (root/(key+suffix)).write_bytes(content)
    (root/(key+".summary")).write_text(station._json(record))
    item = dict(record,key=key,start_mm=float(xs[0]),end_mm=float(xs[-1]),
                payload_id=hashlib.sha256(csv+joints).hexdigest())
    if ctx.get("atxx_robot"):
        from core.atxx_saved import save_asset
        save_asset(data,item,ctx,mask,selected,views,root)
    return item if capture is None else (item, capture(data))


def candidate(key, kind, bounds, root, *, saved_mean=None, record=None):
    from core.f6_cell import _event
    ctx,robot,mask,work = station._inputs
    unscored = []
    if kind=="large_opening":
        from core.f6_cell import _worker
        job = (key,kind,bounds,mask,work[kind])
        if record is None:
            record = _worker(opening_candidate,ctx,robot,job,root)
        # Score the resolved interior of each mouth, not the entrance rim.
        selected,views = work[kind]
        mouths = views["entrances"] if len(selected)>1 else {next(iter(selected)):views}
        shell = np.full(len(mask),-1,dtype=int)
        for label,view in mouths.items():
            if view.get("orbit_only"):
                unscored.append(label)
            else:
                shell[view["shell_rows"]] = label
        if unscored:
            record = dict(record, unverified_openings=unscored, coverage_verified=False)
        ctx = dict(ctx,labels=shell)
    elif record is None:
        record = station._compute(key,kind,bounds,root)
    group, = replay(ctx,robot,root/(key+".csv")).groups
    base, product = ctx["bases"][robot], ctx["product"]
    xyz = group.target_xyz @ base[:3,:3].T + base[:3,3]
    xyz[:,0] += product[0,3]-group.world_x
    local = 1000*(xyz-product[:3,3]) @ product[:3,:3]
    rot = Rotation.from_matrix(product[:3,:3].T @ base[:3,:3])
    quat = (rot*Rotation.from_quat(group.target_quat)).as_quat()
    mean = float(np.linalg.norm(np.diff(local,axis=0),axis=1).sum()/np.ptp(group.time))
    requested = ctx["vertical_config"][1] if saved_mean is None else saved_mean
    if not np.isclose(mean,requested,rtol=.001,atol=1e-5):
        raise ValueError(f"{kind} product-relative mean {mean:.4f} vs requested {requested:.4f} mm/s")
    targets = [p for p in record["patches"] if p not in unscored]
    record = dict(record)
    scores = coverage(ctx,mask,kind,targets,local,quat,_event,metrics=record) if targets else {}
    curve = CubicSpline(group.time,group.joints,axis=0)
    ends = group.time[[0,-1]]
    return dict(record,source_group_id=record["group_id"],window_mm=bounds,mean_mm_s=mean,coverage=scores,
                endpoints=np.c_[group.target_xyz,group.target_quat][[0,-1]],
                q=group.joints[[0,-1]],dq=curve(ends,1),ddq=curve(ends,2),
                validation=["AT2","AT3","AT4","RViz import"])


def ranked(bank, speed, vmax, tried, edges):
    """Exact ranking on the sampled bank. Each edge uses a necessary velocity bound."""
    if not bank or not all(bank.values()):
        return []
    options = {}
    for kind,items in bank.items():
        # Different valid Side paths can miss different faces. Keep every
        # fallback for the transfer and full-clock checks.
        # Legacy records without an area score still need per-face ranking.
        if kind == "visible_side" and all("side_coverage_percent" in c for c in items):
            options[kind] = items
            continue
        # Preserve the best per-face result even when a faster option exists.
        best = {k:max(c["coverage"][k] for c in items) for k in items[0]["coverage"]}
        options[kind] = [c for c in items if all(c["coverage"][k]>=v-1e-12 for k,v in best.items())]
    result = []
    def extend(order,path,gap,travel):
        if not order:
            keys = tuple(c["payload_id"] for c in path)
            if keys not in tried:
                result.append(((gap,(path[-1]["end_mm"]-path[0]["start_mm"])/speed,travel,keys),path))
            return
        for c in options[order[0]]:
            dt = length = 0.
            if path:
                prev = path[-1]
                key = (prev["payload_id"],c["payload_id"])
                if key not in edges:
                    dt = (c["start_mm"]-prev["end_mm"])/speed
                    delta = np.abs(c["q"][0]-prev["q"][-1])
                    edges[key] = (dt,float(np.linalg.norm(delta)),dt>0 and np.all(delta<=dt*vmax+1e-9))
                dt,length,possible = edges[key]
                if not possible:
                    continue
            extend(order[1:],path+[c],gap+dt,travel+length)
    for order in permutations(bank):
        extend(order,[],0.,0.)
    return sorted(result,key=lambda pair:(preference(pair[1]),pair[0]))


def windows(bank,lo,hi):
    """Broad overlapping early/middle/late windows, followed by targeted gap repairs."""
    yield dict.fromkeys(bank,(lo,hi))
    for offset in (0.,.25,.5):
        batch = {}
        for kind,items in bank.items():
            width = max((hi-lo)*.5,1.1*min((c["end_mm"]-c["start_mm"] for c in items),default=0))
            if width>=hi-lo:
                continue
            a = lo+2*offset*(hi-lo-width)
            b = a+width
            if not any(a<=c["start_mm"] and c["end_mm"]<=b for c in items):
                batch[kind]=(a,b)
        # The fourth wave is the scheduling barrier even if its window is cached.
        yield batch
    if len(bank)==1:
        return
    for kind in bank:
        rest={k:v for k,v in bank.items() if k!=kind}
        if not all(rest.values()):
            continue
        gaps=[]
        for scheduled in station.schedules(rest,set()):
            starts = [lo]+[c["end_mm"] for c in scheduled]
            ends = [c["start_mm"] for c in scheduled]+[hi]
            for a,b in zip(starts,ends):
                if b>a and not any(a<=c["start_mm"] and c["end_mm"]<=b for c in bank[kind]):
                    gaps.append((b-a,a,b))
        for span,a,b in sorted(set(gaps),reverse=True)[:2]:
            yield {kind:(a+.1*span,b-.1*span)}


def package(ctx,robot,mask,work,bank,failures,plan,pair,transfers,root,folder):
    """Publish the checked AT5 samples in both files. Keep the AT4 source in the archive."""
    import csv
    from core.trajectory_4 import AT4_WAYPOINT_COLUMNS
    target = folder/(robot+".csv")
    expected = [str(IDS[c["method"]]) for c in plan]
    if list(pair["by_group"]) != expected or (transfers is None) != (len(plan)==1):
        raise ValueError("Validated groups or transfer schedule missing")
    companion = Path(str(target)+".joints.json")
    if transfers is not None:
        target.write_bytes(transfers["csv"])
        companion.write_bytes(transfers["joints"])
    else:
        # No AT5 transfer exists for a single method. Preserve its AT4 format.
        with target.open("w", newline="") as stream:
            writer=csv.DictWriter(stream, fieldnames=AT4_WAYPOINT_COLUMNS)
            writer.writeheader()
            writer.writerows(dict(r,group_id="1") for r in pair["rows"])
        companion.write_text(json.dumps([dict(pair["groups"][0],group_id="1")],allow_nan=False))
    track=replay(ctx,robot,target)
    if ([g.paint for g in track.groups] != [True,False]*(len(plan)-1)+[True]
            or [g.name for g in track.groups] != [str(i+1) for i in range(2*len(plan)-1)]):
        raise ValueError("Unified replay did not recover the validated method sequence")
    station.archive(ctx,robot,mask,work,bank,failures,plan,pair,transfers,root,folder)


def generate(ctx,robot,mask,parent,cancel,progress):
    from core.aubo_preview import load_model
    def stop():
        if cancel.is_set():
            raise RuntimeError("Integrated F6 cancelled")
    stop()
    from core.aubo_motion import enabled
    if not enabled():
        raise ValueError("Integrated F6 requires AUBO simulation mode")
    work=station.tasks(ctx,robot,mask,stop)
    if not work or not set(work).issubset(IDS):
        raise ValueError("Assign at least one supported F6 method to the selected robot.")
    if set((ctx.get("plan") or {}).get("patches", ())).intersection(ctx["labels"][mask]):
        raise ValueError("Integrated F6 requires whole assigned surfaces. Shared subregions need separate validation.")
    motion,requested,maximum=ctx["vertical_config"]
    lo,hi=[1000*float(motion["workspace_x_"+k+"_m"]) for k in ("min","max")]
    speed=float(motion["workspace_conveyor_speed_mm_s"])
    if not np.isfinite([lo,hi,speed,requested,maximum]).all() or hi<=lo or speed<=0 or not 0<requested<=maximum:
        raise ValueError("Invalid workspace, conveyor or requested paint speed")
    model,_=load_model(ROOT)
    vmax=np.array([model["limits"][j]["max_velocity"] for j in model["joints"]])
    if vmax.shape!=(6,) or not np.isfinite(vmax).all() or np.any(vmax<=0):
        raise ValueError("Missing installed joint velocity limits")
    bank={kind:[] for kind in work}
    attempts=dict.fromkeys(work,0)
    seen,tried,edges,errors=set(),set(),{},[]
    for kind in work:
        emit(progress,kind,"group_queued","Queued",group_status="queued",target_ids=sorted(map(int,work[kind][0])))
    mp=multiprocessing.get_context("spawn")
    messages,event=mp.Queue(),mp.Event()
    workers=min(len(work),capacity())
    def drain():
        while True:
            try:
                progress(messages.get_nowait())
            except Empty:
                return

    with TemporaryDirectory(dir=parent,prefix=".integrated-") as tmp:
        root=Path(tmp)
        folder=root/"result"
        folder.mkdir()
        pool=ProcessPoolExecutor(workers,mp_context=mp,initializer=setup,
                initargs=(ctx,robot,mask,work,event,messages,mp.Lock(),workers))
        pending={}
        try:
            for wave,batch in enumerate(windows(bank,lo,hi)):
                stop()
                pending={}
                for kind,bounds in batch.items():
                    token=(kind,*bounds)
                    if token in seen:
                        continue
                    seen.add(token)
                    attempts[kind]+=1
                    key=f"{kind}_{attempts[kind]}"
                    emit(progress,kind,"candidate_queued",f"{key} · X {bounds[0]:.1f}–{bounds[1]:.1f} mm",
                         group_status="queued",candidate=key,attempt=attempts[kind])
                    pending[pool.submit(candidate,key,kind,bounds,root)]=kind
                while pending:
                    stop()
                    done,_=wait(pending,timeout=.1,return_when=FIRST_COMPLETED)
                    drain()
                    for future in done:
                        kind=pending.pop(future)
                        try:
                            item=future.result()
                        except (ValueError,RuntimeError) as exc:
                            stop()
                            errors.append(f"{kind}: {exc}")
                            emit(progress,kind,"candidate_rejected",str(exc),group_status="retrying",
                                 candidate_count=len(bank[kind]))
                            continue
                        if all(c["payload_id"]!=item["payload_id"] for c in bank[kind]):
                            bank[kind].append(item)
                        emit(progress,kind,"candidate_ready",f"AT2–AT4 passed · {item['mean_mm_s']:.2f} mm/s · "
                            f"lowest sampled face coverage {100*min(item['coverage'].values()):.2f}%",
                            group_status="candidate_ready",candidate_count=len(bank[kind]))
                if wave<3 and len(work)>1:
                    continue
                ranked_plans=ranked(bank,speed,vmax,tried,edges)
                progress(f"{factorial(len(work))} execution order(s) evaluated · {len(ranked_plans)} untested combinations after pruning")
                for (gap,span,_,keys),plan in ranked_plans:
                    stop()
                    tried.add(keys)
                    order=" → ".join(NAMES[c["method"]] for c in plan)
                    progress(f"{order} · {gap:.3f} s transfers · {span:.3f} s total · checking full clock")
                    try:
                        pair,transfers=station.validate(ctx,robot,plan,root,folder,cancel,progress)
                        stop()
                        package(ctx,robot,mask,work,bank,errors,plan,pair,transfers,root,folder)
                    except (ValueError,RuntimeError) as exc:
                        stop()
                        errors.append(f"{order}: {exc}")
                        progress(errors[-1])
                        continue
                    stop()
                    output=Path(parent)/("Integrated_F6_"+robot+"_"+uuid4().hex[:12])
                    folder.rename(output)
                    for c in plan:
                        emit(progress,c["method"],"group_complete",f"Validated · {c['seconds']:.3f} s",
                             group_status="complete",candidate_count=len(bank[c["method"]]))
                    progress(f"Selected {order} · {span:.3f} s including {gap:.3f} s transfers")
                    return output,plan
            for kind in work:
                ready=bool(bank[kind])
                emit(progress,kind,"final","No compatible schedule" if ready else "No validated candidate",
                     group_status="candidate_ready" if ready else "failed",candidate_count=len(bank[kind]))
            raise ValueError("No validated Integrated F6 schedule in searched windows. No export.\n"+"\n".join(errors[-6:]))
        finally:
            event.set()
            for future in pending: future.cancel()
            # Drain progress while workers terminate to avoid blocking queue feeder threads.
            while any(not f.done() for f in pending):
                wait([f for f in pending if not f.done()],timeout=.1)
                drain()
            drain()
            pool.shutdown(wait=True,cancel_futures=True)
            messages.close()
