"""ATXX: parallel method solves and a single serial conveyor schedule."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing
import os
import time
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from core import f6_station as station
from core import integrated_f6 as checks
from core.f6_parallel import capacity
from core.side_coverage import preference


def schedules(bank, speed, vmax, tried, *, side_last=False, added=None, stop=lambda:None):
    """Enumerate chronological paths in the candidate DAG, one node per method."""
    if not bank or not all(bank.values()):
        return []
    nodes = sorted((c for choices in bank.values() for c in choices),
                   key=lambda c: (c["start_mm"], c["payload_id"]))
    # After a fully exhausted wave every untried plan must contain a new
    # payload. Keep the public exhaustive mode for independent callers.
    fresh = [added is None or c["payload_id"] in added for c in nodes]
    successors = [[] for _ in nodes]
    if len(bank)>1:
        # Batch the same endpoint velocity lower bound over eligible edges.
        starts = np.array([c["start_mm"] for c in nodes])
        ends = np.array([c["end_mm"] for c in nodes])
        methods = np.array([c["method"] for c in nodes])
        q0 = np.array([c["q"][0] for c in nodes])
        q1 = np.array([c["q"][-1] for c in nodes])
        # Bound allocation for large banks while comparing all legal edges.
        for first in range(0, len(nodes), 128):
            stop()
            rows = slice(first,first+128)
            dt = (starts[None,:]-ends[rows,None])/speed
            possible = (dt>0) & (methods[rows,None]!=methods[None,:])
            if side_last:
                possible &= methods[rows,None]!="visible_side"
            i,j = np.nonzero(possible)
            need = np.max(np.abs(q0[j]-q1[first+i])/vmax,axis=1)
            times = dt[i,j]
            ok = need <= times+1e-9
            for a,b,t,r in zip((first+i[ok]).tolist(),j[ok].tolist(),
                               times[ok].tolist(),(need[ok]/times[ok]).tolist()):
                successors[a].append((b,t,r))

    results = []
    # Edges point forward in conveyor X. Prune prefixes that cannot
    # reach a fresh payload before allocating and scoring complete plans.
    reaches_new = fresh.copy()
    for i in reversed(range(len(nodes))):
        reaches_new[i] |= any(reaches_new[j] for j,_,_ in successors[i])

    def visit(path, used, gap, load, changed):
        i = path[-1]
        changed = changed or fresh[i]
        if not changed and (len(used)==len(bank) or not reaches_new[i]):
            return
        if len(used)<len(bank):
            stop()
        if len(used) == len(bank):
            plan = [nodes[i] for i in path]
            ids = tuple(c["payload_id"] for c in plan)
            if ids not in tried:
                scores = [v for c in plan for v in c["coverage"].values()]
                # Prefer coverage, then allow headroom for AT5 acceleration ramps.
                rank = (-min(scores, default=0.), -sum(scores), max(0., load - .65), gap, ids)
                results.append((rank, plan))
            return
        for j, dt, ratio in successors[path[-1]]:
            kind = nodes[j]["method"]
            if kind not in used:
                visit(path + [j], used | {kind}, gap + dt, max(load, ratio), changed)

    for i, c in enumerate(nodes):
        visit([i], {c["method"]}, 0., 0., False)
    results.sort(key=lambda entry: (preference(entry[1]), entry[0]))
    return results


def windows(bank, lo, hi):
    """Re-solve in real X bounds. Never shift an already certified joint path."""
    yield dict.fromkeys(bank, (lo, hi))
    span = hi - lo
    for fraction in (0., 1., .5, .25, .75, .125, .875, .375, .625):
        batch = {}
        for kind, choices in bank.items():
            width = min((c["end_mm"] - c["start_mm"] for c in choices),
                        default=span * .45)
            size = min(span, width + max(.04 * span, .08 * width))
            start = lo + fraction * (span - size)
            batch[kind] = (start, min(hi, start + size))
        yield batch
    # Retry both sides of feasible neighbors, reserving different transfer margins.
    for margin in (.02, .08):
        repairs = {}
        for kind in bank:
            bounds = set()
            width = min((c["end_mm"] - c["start_mm"] for c in bank[kind]), default=0.)
            others = [c for k in bank if k != kind for c in bank[k]]
            for c in others:
                left, right = c["start_mm"] - margin * span, c["end_mm"] + margin * span
                if left - lo > width:
                    bounds.add((lo, left))
                if hi - right > width:
                    bounds.add((right, hi))
                for d in others:
                    end = d["start_mm"] - margin * span
                    if d["method"] != c["method"] and end - right > width:
                        bounds.add((right, end))
            repairs[kind] = sorted(bounds, key=lambda ab: (ab[1]-ab[0], ab))[:6]
        for i in range(6):
            yield {k: v[i] for k, v in repairs.items() if i < len(v)}


def _gaps(lo, hi, occupied):
    """Return vacant intervals in descending X order."""
    right = hi
    for c in sorted(occupied, key=lambda c:c["end_mm"], reverse=True):
        if c["end_mm"] <= lo:
            break
        if c["start_mm"] >= right:
            continue
        if c["end_mm"] < right:
            yield c["end_mm"], right
        right = max(lo, c["start_mm"])
        if right <= lo:
            return
    if lo < right:
        yield lo, right


def before_side(bank, fixed, lo, hi, speed):
    """Lock the side, probe both circular groups, then refine residual gaps."""
    if not set(fixed) <= bank.keys():
        raise ValueError("NPZ supplied for an unselected or absorbed group")
    if fixed:
        yield {k:(lo,hi) for k in fixed}
    locked = sorted((bank[k][0] for k in fixed), key=lambda c:c["start_mm"])
    if any(a["end_mm"] >= b["start_mm"] for a,b in zip(locked,locked[1:])):
        raise ValueError("Fixed NPZ groups overlap or touch. Clear one inspection.")
    lower = max(0.,lo)
    circles = ("hole","flange")
    for k in circles:
        if k in fixed and bank[k][0]["start_mm"] < lower:
            raise ValueError(f"Fixed {k} starts below the ATXX lower X bound")
    if "visible_side" not in fixed:
        minimum = max([lower]+[bank[k][0]["end_mm"] for k in circles if k in fixed])
        if minimum >= hi:
            raise ValueError("No room for the side after the fixed circular groups")
        for batch in windows({"visible_side":bank["visible_side"]}, minimum, hi):
            yield batch
            if bank["visible_side"]:
                break
    if not bank["visible_side"]:
        return
    side = bank["visible_side"][0]
    upper = side["start_mm"]
    if any(bank[k][0]["end_mm"] >= upper for k in circles if k in fixed):
        raise ValueError("Fixed hole and flange must finish before the side starts")
    missing = [k for k in (*circles,"large_opening") if k in bank and k not in fixed]
    if lower >= upper and any(k in circles for k in missing):
        raise ValueError("No available X range between zero and the side start")

    def place(index, occupied):
        if index == len(missing):
            return
        kind = missing[index]
        start, end = (lower,upper) if kind in circles else (lo,hi)
        gaps = list(_gaps(start,end,occupied))
        # The first half-second is a search preference only. Also try tight
        # windows and larger transfer allowances. AT5 certifies actual motion.
        for step in range(12):
            for a,b in gaps:
                width = b-a
                offset = min(.5*speed, .05*width)
                if step == 11:
                    left,right = a,b
                else:
                    left = a + (offset if a > start else 0.)
                    right = b - offset - step*(width-2*offset)/11
                if right <= left:
                    continue
                if bank[kind] and right-left < min(c["end_mm"]-c["start_mm"] for c in bank[kind])-1e-5:
                    continue
                prior = len(bank[kind])
                batch = {kind:(left,right)}
                # Probe independently until one flange is available. Only
                # schedules() and AT5 may accept a pair for serial execution.
                if index == 0 and missing[:2] == ["hole","flange"] and not bank["flange"]:
                    batch["flange"] = (left,right)
                yield batch
                for choice in bank[kind][prior:]:
                    if index == 0 and missing[:2] == ["hole","flange"] and len(missing)>2:
                        for flange in bank["flange"]:
                            if flange["end_mm"] < choice["start_mm"] or choice["end_mm"] < flange["start_mm"]:
                                yield from place(2, occupied+[choice,flange])
                    yield from place(index+1, occupied+[choice])

    yield from place(0, locked if "visible_side" in fixed else locked+[side])


def free_windows(bank, fixed, lo, hi, speed=30.):
    """Validate fixed groups once. Interleave searches over disjoint free gaps."""
    if "visible_side" in bank and ("hole" in bank or "flange" in bank):
        yield from before_side(bank, fixed, lo, hi, speed)
        return
    if not fixed:
        yield from windows(bank, lo, hi)
        return
    if not set(fixed) <= bank.keys():
        raise ValueError("NPZ supplied for an unselected or absorbed group")
    yield {k:(lo,hi) for k in fixed}
    locked = sorted((bank[k][0] for k in fixed), key=lambda c:c["start_mm"])
    gaps = []
    cursor = lo
    for c in locked:
        if c["start_mm"] < cursor or (cursor != lo and c["start_mm"] == cursor):
            raise ValueError("Fixed NPZ groups overlap or leave no transfer time. Clear one NPZ.")
        if cursor < c["start_mm"]:
            gaps.append((cursor,c["start_mm"]))
        cursor = c["end_mm"]
    if cursor < hi:
        gaps.append((cursor,hi))
    remaining = [k for k in bank if k not in fixed]
    if not remaining:
        return
    if not gaps:
        raise ValueError("No X interval remains for the other groups")
    streams = []
    for a,b in gaps:
        local = {k:[] for k in remaining}
        streams.append((a,b,local,windows(local,a,b)))
    while streams:
        for entry in streams.copy():
            a,b,local,stream = entry
            for kind in remaining:
                local[kind] = [c for c in bank[kind] if a <= c["start_mm"] and c["end_mm"] <= b]
            batch = next(stream, None)
            if batch is None:
                streams.remove(entry)
            elif batch:
                yield batch


def dashboard(ctx, track, plan):
    base = ctx["bases"][plan[0]["robot"]]
    product = ctx["product"]
    from scipy.spatial.transform import Rotation
    world_from_base = Rotation.from_matrix(base[:3, :3])
    orientations = []
    points, positions, painting, phases = [], [], [], []
    for g in track.groups:
        xyz = g.target_xyz @ base[:3, :3].T + base[:3, 3]
        xyz[:, 0] += product[0, 3] - g.world_x
        points.append(xyz * 1000)
        orientations.append((world_from_base * Rotation.from_quat(g.target_quat)).as_quat())
        positions.append(g.world_x * 1000)
        painting.extend([g.paint] * len(xyz))
        phases.extend([g.name] * len(xyz))
    x = np.concatenate(positions)
    path = dict(display_mm=np.vstack(points), origin_x_mm=x,
                time_s=(x-x[0])/plan[0]["speed"], paint=np.array(painting),
                phase=np.array(phases), world_quat_xyzw=np.vstack(orientations))
    tri = ctx["vertices"][ctx["faces"]]
    area = .5 * np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)
    total = covered = 0.
    for c in plan:
        for patch, score in c["coverage"].items():
            weight = area[ctx["labels"] == int(patch)].sum()
            total += weight
            covered += weight * score
    return dict(trajectory=path, atxx=plan, standoff_mm=ctx.get("profile",{}).get("standoff_mm",50.), selected_area_mm2=total, represented_area_mm2=covered)


def final_directory(robot):
    if robot not in ("robot1", "robot2", "robot3"):
        raise ValueError("Unknown ATXX robot")
    return Path(__file__).resolve().parents[1] / "trajectories" / robot / "final"


def _publish_final(folder, destination, robot):
    """Publish the validated set on the same filesystem, with CSV visible last."""
    from core.trajectory_export_naming import unique_export_path

    def companions(csv):
        return csv.with_suffix(".npz"), csv.with_suffix(".csv.joints.json")

    source = folder / (robot + ".csv")
    while True:
        csv = unique_export_path(destination / source.name, related_paths=companions)
        created = []
        try:
            for src, dst in zip((*companions(source), source), (*companions(csv), csv)):
                os.link(src, dst)
                created.append(dst)
            return csv.stem
        except OSError as exc:
            for dst in created:
                dst.unlink(missing_ok=True)
            if not isinstance(exc, FileExistsError):
                raise


def generate(ctx, robot, mask, parent, cancel, progress):
    """Use robot-specific autosave when the caller supplies no custom parent."""
    from core.aubo_preview import load_model
    from core.aubo_motion import enabled

    def stop():
        if cancel.is_set():
            raise RuntimeError("ATXX cancelled")

    stop()
    if not enabled():
        raise ValueError("ATXX requires AUBO simulation mode")
    motion, requested, maximum = ctx["vertical_config"]
    lo, hi = (1000 * float(motion["workspace_x_"+k+"_m"]) for k in ("min", "max"))
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    if not np.isfinite([lo, hi, speed, requested, maximum]).all() or not (
            lo < hi and speed > 0 and 0 < requested <= maximum):
        raise ValueError("Invalid workspace or speed settings")
    started=time.monotonic()
    work = station.tasks(ctx, robot, mask, stop, allow_open_orbit=True)
    from core import atxx_saved
    ctx=dict(ctx,atxx_robot=robot)
    stop()
    files = ctx.get("atxx_files") or {}
    if not files.keys() <= work.keys():
        raise ValueError("NPZ supplied for an unselected or absorbed group")
    automatic = ctx.get("atxx_relocate", True)
    if not automatic and len(files)>1 and set(files)==atxx_saved.OPENING_SET:
        conflict=atxx_saved.opening_conflict(files)
        if conflict:
            raise ValueError(f"Fixed NPZ windows overlap or touch ({conflict}). Enable automatic repositioning.")
    if "hole" in work:
        selected, views = work["hole"]
        views.update({p:v for p,v in (ctx.get("bore_views") or {}).items() if p in selected})
    model, _ = load_model(checks.ROOT)
    vmax = np.array([model["limits"][j]["max_velocity"] for j in model["joints"]])
    if vmax.shape != (6,) or not np.isfinite(vmax).all() or np.any(vmax <= 0):
        raise ValueError("Invalid robot velocity limits")
    if files:
        from auboi5_painting_moveit.tcp import model_identity
        ctx["atxx_model"]=model_identity(model)
    bank = {k: [] for k in work}
    for kind, (selected, _) in work.items():
        station._progress_event(progress, kind, "group_queued", "ATXX",
                                group_status="queued", target_ids=sorted(map(int, selected)))
    seen, tried, errors = set(), set(), []
    mp = multiprocessing.get_context("spawn")
    event, messages = mp.Event(), mp.Queue()
    workers = min(capacity(), len(work))

    totals=dict(ik=0,f6=0)
    def drain():
        while True:
            try:
                line = messages.get_nowait()
            except Empty:
                return
            progress(line)

    autosave = parent is None
    if autosave:
        parent = final_directory(robot)
        parent.mkdir(parents=True, exist_ok=True)
    from contextlib import ExitStack
    with TemporaryDirectory(dir=parent, prefix=".atxx-") as tmp, ExitStack() as stack:
        root=Path(tmp)
        sources=atxx_saved.stage(ctx,mask,work,root,progress)
        for kind in work:
            asset=sources.get(kind,{}).get("asset","New F6")
            status="WAITING FOR SIDE" if "visible_side" in work and kind!="visible_side" else "Preparing"
            station._progress_event(progress,kind,"source",status+" · "+asset,asset=asset,group_status="queued")
        pool=stack.enter_context(ProcessPoolExecutor(
            workers, mp_context=mp, initializer=checks.setup,
            initargs=(ctx, robot, mask, work, event, messages, mp.Lock(), workers)))
        root = Path(tmp)
        pending = {}
        try:
            from core import atxx_auto
            attempts = dict.fromkeys(bank,0)
            side = atxx_auto.SIDE
            locked = set() if automatic else set(sources)-{side}
            move_side = ctx.get("atxx_move_side",False)
            margin = max(1e-5, speed*.01)
            def report_failure(kind,reason):
                station._progress_event(progress,kind,"group_failed","FAILED · "+reason,group_status="failed")
                raise ValueError(f"ATXX · {kind} · {reason}. No export. " + " | ".join(errors[-3:]))

            def trials():
                frozen={k:sources[k]["bounds"] for k in locked}
                ordered=sorted((x,y,k) for k,(x,y) in frozen.items())
                for (_,y,k),(x,_,other) in zip(ordered,ordered[1:]):
                    if x-y<margin:
                        report_failure(k,f"Locked interval conflicts with {other} at {y:.6f} / {x:.6f} mm")
                gaps=list(atxx_auto.intervals(lo,hi,frozen.values(),margin))
                if side in bank:
                    if side in sources:
                        bounds=sources[side]["bounds"]
                        if any(a<=bounds[0] and bounds[1]<=b for a,b in gaps):
                            yield atxx_auto.imported,{side:bounds}
                        else:
                            errors.append(f"Side {bounds} conflicts with locked intervals {frozen} or workspace")
                        if not bank[side] and (move_side or not sources[side]["passed"]):
                            for slot in atxx_auto.nearby(bounds,gaps):
                                yield atxx_auto.relocated,{side:slot}
                                if bank[side]:
                                    break
                    if not bank[side] and (side not in sources or not sources[side]["passed"]):
                        if side in sources:
                            progress("Side recovery exhausted · F6 RECALCULATED")
                            sources.pop(side)
                        estimates=[np.ptp(sources[k]["bounds"]) if k in sources else
                                   (hi-lo)/max(4,2*len(work)) for k in work if k!=side and k not in locked]
                        for slot in atxx_auto.anchor_windows(gaps,estimates):
                            yield atxx_auto.original,{side:slot}
                            if bank[side]:
                                break
                    if not bank[side]:
                        report_failure(side,"Unable to establish Curved Surface anchor")
                    anchor=bank[side][0]
                    frozen[side]=(anchor["start_mm"],anchor["end_mm"])
                    locked.add(side)
                    station._progress_event(progress,side,"anchor",f"ANCHOR LOCKED · {frozen[side]} mm",
                                            group_status="candidate_ready")
                if len(locked)==len(bank) and len(bank)==1 and side in bank:
                    return
                gaps=sorted(atxx_auto.intervals(lo,hi,frozen.values(),margin),key=lambda g:g[0]-g[1])
                remaining=set(bank)-{side}
                initial={}
                for k in sorted(remaining):
                    if k in sources:
                        x,y=sources[k]["bounds"]
                        if lo<=x<y<=hi and (k in locked or any(a<=x and y<=b for a,b in gaps)):
                            initial[k]=(x,y)
                        elif k in locked:
                            report_failure(k,f"Locked interval {x,y} does not fit")
                        else:
                            progress(f"ATXX · {k} original X {x,y} blocked · skipping IK")
                    elif gaps:
                        initial[k]=gaps[0]
                if not gaps and remaining-locked:
                    errors.append(f"No free interval between {frozen}")
                yield atxx_auto.original,initial
                for k in locked:
                    if not bank[k]:
                        report_failure(k,f"Failed validation at locked interval {frozen[k]}")
                # Try the other side of the reservation only for missing geometry.
                for gap in gaps[1:]:
                    missing={k:gap for k in remaining if k not in sources and not bank[k]
                             and not (root/(k+".seed.npz")).exists()}
                    if missing:
                        yield atxx_auto.original,missing
                probes={k:atxx_auto.nearby(sources[k]["bounds"],gaps)
                        for k in remaining-locked if k in sources}
                while probes:
                    batch={k:next(it,None) for k,it in probes.items() if not bank[k]}
                    batch={k:v for k,v in batch.items() if v is not None}
                    if not batch:
                        break
                    yield atxx_auto.relocated,batch
                def placements():
                    for batch in atxx_auto.mixed_batches(root,bank,lo,hi,speed,requested,vmax,locked=locked):
                        yield atxx_auto.relocated,batch
                yield from placements()
                # Geometry replacement is a last resort for a rejected path only.
                retry={k for k in remaining-locked if not bank[k] and k in sources
                       and any(b-a>=np.ptp(sources[k]["bounds"]) for a,b in gaps)}
                for k in retry:
                    progress(f"{k} · NPZ recovery exhausted · F6 RECALCULATED")
                    sources.pop(k)
                if retry:
                    for k in retry:
                        (root/(k+".seed.npz")).unlink(missing_ok=True)
                    yield atxx_auto.original,dict.fromkeys(retry,gaps[0])
                    yield from placements()
                fresh={k:bank[k] for k in remaining-locked if k not in sources and
                       not (root/(k+".seed.npz")).exists()}
                if fresh:
                    for a,b in gaps:
                        for batch in windows(fresh,a,b):
                            yield atxx_auto.original,batch
                if move_side and side in bank and len(bank)>1:
                    progress("ATXX · transfer and placement alternatives exhausted · releasing Side by permission")
                    locked.remove(side)
                    yield from placements()
            for wave,(method,batch) in enumerate(trials()):
                stop()
                added = set()
                interrupted = None
                for kind, bounds in batch.items():
                    if kind in locked and bank[kind]:
                        continue
                    solver=atxx_auto.imported if method is atxx_auto.original and kind in sources else method
                    placement=solver in (atxx_auto.imported,atxx_auto.relocated)
                    revision="asset" if kind in sources else "fresh"
                    token = ("placement" if placement else "F6",kind,revision,*np.round(bounds,7))
                    if placement and (bounds[0]<lo or bounds[1]>hi or bounds[0]>=bounds[1]):
                        continue
                    if placement and any(k!=kind and bank[k] and not
                            (bounds[1]+margin<=bank[k][0]["start_mm"] or bounds[0]>=bank[k][0]["end_mm"]+margin)
                            for k in locked):
                        continue
                    if token in seen:
                        continue
                    seen.add(token)
                    key = f"{kind}_{wave}"
                    attempts[kind]+=1
                    station._progress_event(progress, kind, "candidate_queued",
                        f"ATXX {key} · {bounds[0]:.2f}–{bounds[1]:.2f} mm",
                        group_status="queued", candidate=key, attempt=attempts[kind], remaining_s=None)
                    pending[pool.submit(solver, key, kind, bounds, root)] = kind
                while pending:
                    stop()
                    done, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                    drain()
                    for future in done:
                        kind = pending.pop(future)
                        counter=root/(f"{kind}_{wave}.counts")
                        if counter.exists():
                            for metric,count in json.loads(counter.read_text()).items():
                                totals[metric]+=count
                        try:
                            c = future.result()
                            if c is None:
                                station._progress_event(progress,kind,"candidate_retime",
                                    "Source path cached · scheduling a new conveyor clock",group_status="retrying")
                                continue
                        except (ValueError, RuntimeError) as exc:
                            stop()
                            if "AT3 worker interrupted twice" in str(exc):
                                # Finish this wave and try any new combinations with previously
                                # validated paths. Never schedule the interrupted candidate.
                                interrupted=(kind,str(exc))
                                progress(f"ATXX · {kind} incomplete · retaining {len(bank[kind])} verified candidates")
                            elif "validation unavailable" in str(exc).lower():
                                report_failure(kind,str(exc))
                            errors.append(f"{kind} {batch[kind]}: {exc}")
                            station._progress_event(progress, kind, "candidate_rejected",
                                                    str(exc), group_status="retrying", remaining_s=None)
                            continue
                        src=sources.get(kind)
                        moved=bool(src and not np.allclose([c["start_mm"],c["end_mm"]],src["bounds"],atol=1e-5,rtol=0))
                        c.update(tcp_reused=bool(src),repositioned=moved,repaired=bool(src and not src["passed"]))
                        status=("F6 CALCULATED" if not src else "NPZ REPAIRED" if c["repaired"] else
                                "NPZ REPOSITIONED" if moved else "NPZ REUSED" if c.get("joint_reuse") else
                                "NPZ REUSED WITH IK REVALIDATION")
                        c["reuse_status"]=status
                        c["asset"]=f"{src['asset'] if src else ''} · {status} · X {c['start_mm']:.6f}–{c['end_mm']:.6f} mm"
                        ops=c.get("operations",{})
                        c["asset"]+=f" · joints {'reused' if c.get('joint_reuse') else 'calculated'}"
                        c["asset"]+=f" · IK {ops.get('ik',0)} · F6 {ops.get('f6',0)}"
                        if all(old["payload_id"] != c["payload_id"] for old in bank[kind]):
                            bank[kind].append(c)
                            added.add(c["payload_id"])
                        station._progress_event(progress, kind, "candidate_ready",
                            c["asset"],asset=c["asset"],
                            group_status="candidate_ready", candidate_count=len(bank[kind]))
                if not added:
                    if interrupted:
                        report_failure(*interrupted)
                    continue
                options = schedules(bank, speed, vmax, tried, added=added, stop=stop)
                counts = ", ".join(f"{k} {len(v)}" for k,v in bank.items())
                progress(f"ATXX · saved candidates: {counts} · {len(options)} new complete schedules · {len(tried)} tested")
                for rank, plan in options:
                    stop()
                    tried.add(rank[-1])
                    order = " → ".join(c["method"] for c in plan)
                    progress(f"ATXX · VALIDATING TRANSFERS · {order} · OFF {rank[-2]:.3f} s")
                    with TemporaryDirectory(dir=root) as attempt:
                        folder = Path(attempt) / "result"
                        folder.mkdir()
                        try:
                            pair, transfers = station.validate(ctx, robot, plan, root, folder, cancel, progress)
                            stop()
                            checks.package(ctx, robot, mask, work, bank, errors, plan, pair,
                                           transfers, root, folder)
                            track = checks.replay(ctx, robot, folder / (robot+".csv"))
                            data = dashboard(ctx, track, plan)
                        except (RuntimeError, ValueError) as exc:
                            stop()
                            errors.append(f"{order}: {exc}")
                            progress(errors[-1])
                            continue
                        stop()
                        output = Path(parent) / f"ATXX_{robot}_{uuid4().hex[:12]}"
                        for c in plan:
                            station._progress_event(progress, c["method"], "group_complete",
                                f"VALIDATED · {c['seconds']:.3f} s",asset=c["asset"],group_status="complete")
                        stop()
                        drain()
                        summary=dict(totals,schedules=len(tried),elapsed_s=round(time.monotonic()-started,2))
                        for metric in ("tcp_reused","joint_reuse","repositioned","repaired"):
                            summary[metric]=sum(bool(c.get(metric)) for c in plan)
                        if isinstance(data,dict):
                            data["atxx_metrics"]=summary
                        progress(f"ATXX · VALIDATED · {summary}")
                        if autosave:
                            data["export_stem"] = _publish_final(folder, parent, robot)
                            return parent, plan, ctx, data
                        folder.rename(output)
                        return output, plan, ctx, data
                if interrupted:
                    report_failure(*interrupted)
            counts = {k: len(v) for k, v in bank.items()}
            errors.append("Workspace %.3f–%.3f mm · locked %s · missing %s" % (
                lo,hi,{k:(bank[k][0]["start_mm"],bank[k][0]["end_mm"]) for k in locked if bank[k]},
                [k for k in bank if not bank[k]]))
            progress(f"ATXX · FAILED · {time.monotonic()-started:.2f} s · {totals} · {len(tried)} schedules")
            for k in bank:
                station._progress_event(progress,k,"group_failed","FAILED · "+str(errors[-2:] or counts),
                                        group_status="failed")
            raise ValueError(f"ATXX · no validated schedule in sampled windows. No export. "
                             f"Candidates {counts}, schedules tested {len(tried)}\n" + "\n".join(errors[-5:]))
        finally:
            event.set()
            for future in pending:
                future.cancel()
            while any(not f.done() for f in pending):
                wait(pending, timeout=.1)
                drain()
            drain()
