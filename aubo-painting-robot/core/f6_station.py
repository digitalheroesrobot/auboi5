"""Schedule the manually assigned methods of ONE station, for simulation only."""
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
import hashlib
import multiprocessing
from core.f6_parallel import capacity, lanes, ordered_map

import numpy as np


def _progress_event(progress, group, stage, message, **fields):
    """Emit structured F6 progress, optionally scoped to one painting group."""
    from core.standard_waypoints import PROGRESS_PREFIX
    payload = dict(stage=stage, message=str(message))
    if group is not None:
        payload["group"] = group
    payload.update(fields)
    progress(PROGRESS_PREFIX + json.dumps(payload, allow_nan=False))


def classified(ctx, mask):
    from core.flange_back import rear_ids
    labels = ctx["labels"]
    kinds = {int(i):ctx["methods"].get(str(i)) for i in np.unique(labels[mask])}
    # Previously exported Rear Flange labels also belong to Curved Surface.
    for i, kind in kinds.items():
        if kind == "rear_flange":
            kinds[i] = "visible_side"
    fronts = [i for i,k in kinds.items() if k=="flange"]
    for i in rear_ids(ctx["vertices"],ctx["faces"],labels,fronts):
        kinds[i] = "visible_side"
    return kinds


def tasks(ctx, robot, mask, stop, *, allow_open_orbit=False):
    """Keep one continuous ON group per method. Resolve the cavity before grouping."""
    from core.f6_groups import GROUP
    from core.cavity_selection import interior, IncompleteShell
    labels, faces, vertices = (ctx[k] for k in ("labels", "faces", "vertices"))
    product = ctx["product"]
    eye = (ctx["bases"][robot][:3, 3] - product[:3, 3]) @ product[:3, :3] * 1000
    ids = set(map(int, np.unique(labels[mask])))
    if not ids:
        raise ValueError(f"{robot}: no assigned paintable surfaces")
    kinds = classified(ctx, mask)
    invalid = [i for i in ids if kinds[i] not in GROUP]
    if invalid:
        raise ValueError(f"Missing F6 surface types: {invalid}")

    def view(i):
        points = vertices[np.unique(faces[mask & (labels == i)])]
        d = points.mean(axis=0) - eye
        length = np.linalg.norm(d)
        if not np.isfinite(length) or length < 1e-6:
            raise ValueError(f"Surface {i}: ambiguous robot-side entrance")
        return dict(position_mm=eye, parallel=True, direction=d / length)

    work = {}
    openings = sorted(i for i in ids if kinds[i] == "large_opening")

    picked = ctx.get("opening_views", {}) if allow_open_orbit else {}
    if openings and allow_open_orbit and (ctx.get("atxx_files") or {}).get("large_opening"):
        from core.atxx_saved import opening_views
        picked = opening_views(ctx, mask, openings)

    def resolve(i):
        entrance = dict(picked[i] if i in picked else view(i), surface_offset=False)
        try:
            # Resolve topology before testing ownership. A broken shell may
            # reach unrelated triangles before the first unpaired edge.
            domain = np.ones_like(mask) if allow_open_orbit else mask
            shell = interior(vertices, faces, mask & (labels == i), domain, entrance, stop)
        except IncompleteShell:
            if not allow_open_orbit:
                raise
            # An ATX entrance orbit claims no wall triangles. The contour,
            # full CAD gun envelope and replay still have to pass downstream.
            return i, dict(entrance, orbit_only=True), np.empty(0, dtype=int)
        if shell is None or not shell.any():
            raise ValueError(f"Surface {i}: unresolved opening interior")
        if np.any(shell & ~mask):
            raise ValueError("Cavity contains unapproved faces")
        return i, entrance, np.flatnonzero(shell)

    if openings:
        entrances = {}
        claimed = np.zeros(len(faces),bool)
        for i, entrance, rows in ordered_map(resolve, openings,
                min(len(openings), lanes(1,len(faces))), stop):
            if claimed[rows].any():
                raise ValueError(f"Surface {i}: overlapping cavity interiors")
            claimed[rows] = True
            entrances[i] = dict(entrance, shell_rows=rows)
        for j in set(map(int, labels[claimed])):
            if kinds[j] != "visible_side" or np.any(mask & (labels == j) & ~claimed):
                raise ValueError(f"Surface {j}: conflicting or partial cavity ownership")
            ids.remove(j)
        views = entrances[openings[0]] if len(openings)==1 else dict(entrances=entrances)
        work["large_opening"] = (set(openings), views)
        ids.difference_update(openings)
    for kind in GROUP:
        selected = {i for i in ids if kinds[i] == kind}
        if selected:
            views = {i: view(i) for i in selected} if kind == "hole" else {}
            work[kind] = (selected, views)
    return work


def schedules(bank, tried):
    """Enumerate at most four method groups, pruning overlaps before AT5."""
    order = sorted(bank, key=lambda k: (len(bank[k]), k))

    def visit(index, chosen):
        if index == len(order):
            plan = sorted(chosen, key=lambda c: c["start_mm"])
            if tuple(c["key"] for c in plan) not in tried:
                yield plan
            return
        for c in bank[order[index]]:
            if all(c["start_mm"] > b["end_mm"] or b["start_mm"] > c["end_mm"]
                   for b in chosen):
                yield from visit(index + 1, chosen + [c])

    def rank(plan):
        gaps = [b["start_mm"] - a["end_mm"] for a, b in zip(plan, plan[1:])]
        return (-min(gaps, default=0), plan[-1]["end_mm"] - plan[0]["start_mm"])

    return sorted(visit(0, []), key=rank)


def windows(bank, lo, hi):
    """Use measured travel for proportional slots, then explore early and late placements."""
    # Try moving only one conflicting group before recomputing all groups.
    repairs = {}
    for k, choices in bank.items():
        others = {name:items for name,items in bank.items() if name != k}
        if not others:
            continue
        need = min((c["end_mm"]-c["start_mm"] for c in choices), default=0)
        for plan in schedules(others,set()):
            left = [lo]+[c["end_mm"] for c in plan]
            right = [c["start_mm"] for c in plan]+[hi]
            for a,b in sorted(zip(left,right), key=lambda p:p[0]-p[1]):
                if b-a <= need:
                    continue
                margin = (b-a-need)/4
                bounds = (a+margin,b-margin)
                if not any(bounds[0]<=c["start_mm"] and c["end_mm"]<=bounds[1] for c in choices):
                    repairs[k] = bounds
                    break
            if k in repairs:
                break
    if repairs and len(repairs)<len(bank):
        yield repairs
    order = sorted(bank, key=lambda k: (bank[k][0]["start_mm"] if bank[k] else hi, k))
    widths = [min((c["end_mm"] - c["start_mm"] for c in bank[k]),
                  default=(hi-lo)/len(bank)) for k in order]
    total = sum(widths)
    slack = max(0., hi-lo-total) / len(order)
    x = lo
    slots = {}
    for k, width in zip(order, widths):
        end = min(hi, x + width + slack)
        if end > x and total <= hi-lo:
            slots[k] = (x+slack/4, end-slack/4)
        x = end
    if slots:
        yield slots
    for early in (True, False):
        batch = {}
        for k, width in zip(order, widths):
            span = min(hi-lo, max(width*1.1, (hi-lo)*.55))
            batch[k] = (lo, lo+span) if early else (hi-span, hi)
        yield batch


def complete(result, selected, robot, kind):
    from core.cell_plan import measurement
    record = measurement(result)
    if not record or record["robot"] != robot or record["method"] != kind:
        raise ValueError(result.get("reason") or "No verified AT4 replay")
    if set(record["patches"]) != set(selected):
        raise ValueError("AT4 target set changed")
    return record


def _json(value):
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        if isinstance(x, set):
            return sorted(x)
        raise TypeError(type(x).__name__)
    return json.dumps(value, default=convert, separators=(",", ":"))


def _init(ctx, robot, mask, work, event, messages, lock, groups):
    from core.f6_cell import _init_worker
    global _inputs
    _init_worker(event, messages, lock)
    event.station_guides = {}
    event.f6_groups = groups
    event.guide_workers = lanes(groups,len(ctx["faces"]))
    _inputs = ctx, robot, mask, work


def _compute(key, kind, bounds, root):
    from core.f6_cell import _worker
    ctx, robot, mask, work = _inputs
    return _worker(_candidate, ctx, robot, (key, kind, bounds, mask, work[kind]), root)


def _candidate(ctx, robot, job, root, event, progress, *, capture=None):
    from core.f6_cell import analyse_method
    from core.f6_groups import GROUP
    from core.standard_waypoints import PROGRESS_PREFIX
    key, kind, (lo, hi), mask, (selected, views) = job
    motion, requested, maximum = ctx["vertical_config"]
    motion = dict(motion, workspace_x_min_m=lo/1000, workspace_x_max_m=hi/1000)
    if ctx.get("atxx_descending") and kind in ("hole","flange"):
        motion["atxx_descending"] = True
    local = dict(ctx, vertical_config=(motion, requested, maximum))

    def report(line):
        if line.startswith(PROGRESS_PREFIX):
            try:
                payload = json.loads(line[len(PROGRESS_PREFIX):])
            except (ValueError, TypeError):
                payload = dict(stage="log", message=line)
        else:
            payload = dict(stage="log", message=str(line))
        payload["group"] = kind
        payload["candidate"] = key
        progress(PROGRESS_PREFIX + json.dumps(payload, allow_nan=False))

    _progress_event(report, kind, "candidate_start",
        f"{key} · surfaces {sorted(map(int, selected))} · X {lo:.1f}–{hi:.1f} mm",
        group_status="running", candidate=key, target_ids=sorted(map(int, selected)),
        bounds_mm=[float(lo), float(hi)])
    data = analyse_method(local, robot, mask, kind, selected, views, event, report)
    record = complete(data, selected, robot, kind)
    csv, joints, analysis = data["at4"]["_export_payload"]
    groups = json.loads(joints)
    if (len(groups) != 1 or str(groups[0]["group_id"]) != str(GROUP[kind])
            or groups[0].get("side_coverage_status") == "PARTIAL_TARGETS_PENDING"):
        raise ValueError("Incomplete or unexpected AT4 method")
    xs = np.asarray(groups[0]["world_x_m"], float)*1000
    if (not np.isfinite(xs).all() or len(xs)<2 or np.any(np.diff(xs)<=0)
            or xs[0]<lo-1e-5 or xs[-1]>hi+1e-5):
        raise ValueError("AT4 track outside requested interval")
    (root / (key+".csv")).write_bytes(csv)
    (root / (key+".csv.joints.json")).write_bytes(joints)
    (root / (key+".analysis")).write_bytes(analysis)
    (root / (key+".summary")).write_text(_json(record))
    digest = hashlib.sha256(csv)
    digest.update(joints)
    item = dict(record, key=key, start_mm=float(xs[0]), end_mm=float(xs[-1]),
                payload_id=digest.hexdigest())
    if ctx.get("atxx_robot"):
        from core.atxx_saved import save_asset
        save_asset(data,item,ctx,mask,selected,views,root)
    return item if capture is None else (item, capture(data))


def validate(ctx, robot, plan, root, folder, cancel, progress):
    from core.at4_merge import merge_at4_pairs, _read_pair, _number
    from core.trajectory_5 import run_at5
    from core.f6_groups import GROUP
    motion = ctx["vertical_config"][0]
    speed = motion["workspace_conveyor_speed_mm_s"]
    paths = [root / (c["key"]+".csv") for c in plan]
    if len(paths)>1:
        payload = merge_at4_pairs(paths, speed, robot, preserve_ids=True)
        csv, joints = payload["csv"], payload["joints"]
    else:
        csv = paths[0].read_bytes()
        joints = paths[0].with_suffix(".csv.joints.json").read_bytes()
    target = folder / (robot+".csv")
    target.write_bytes(csv)
    target.with_suffix(".csv.joints.json").write_bytes(joints)
    pair = _read_pair(target, _number(speed, "conveyor")/1000, robot)
    if (list(pair["by_group"]) != [str(GROUP[c["method"]]) for c in plan]
            or any(len(g["joint_names"]) != 6 for g in pair["groups"])):
        raise ValueError("Unexpected method groups or joint order")
    if len(paths)==1:
        return pair, None
    base = ctx["bases"][robot]
    settings = dict(conveyor=speed/1000, current_x=float(ctx["product"][0,3]),
                    axis=base[0,:3].tolist(), x_min=motion["workspace_x_min_m"],
                    x_max=motion["workspace_x_max_m"])
    transfers = run_at5([target], ctx["vertices"]*.001, ctx["faces"],
        np.linalg.inv(base) @ ctx["product"], settings, Path(__file__).resolve().parents[2]/"reachability",
        robot_name=robot, stop_event=cancel, progress_callback=progress)
    if transfers["painting_live_limit_failures"] or transfers["transfer_live_limit_failures"]:
        raise ValueError("AT5 live dynamics failed")
    return pair, transfers


def archive(ctx, robot, mask, work, bank, errors, plan, pair, transfers, root, folder):
    groups = pair["groups"]
    data = dict(version=1, robot=robot, executable=False, vertices_mm=ctx["vertices"],
        faces=ctx["faces"], labels=ctx["labels"], assigned=mask, product=ctx["product"],
        robot_base=ctx["bases"][robot], joint_names=groups[0]["joint_names"],
        joints_rad=np.concatenate([g["joints"] for g in groups]).astype(float),
        time_s=np.asarray(pair["times"],float), world_x_m=np.asarray(pair["positions"],float),
        group_id=np.array([r["group_id"] for r in pair["rows"]],int),
        tcp_xyz_quat_xyzw=np.array([[r[k] for k in ("x","y","z","qx","qy","qz","qw")]
                                    for r in pair["rows"]],float),
        settings_json=_json({k:v for k,v in ctx.items() if k not in ("vertices","faces","labels")}),
        work_json=_json(work), candidates_json=_json(bank), failures_json=_json(errors),
        schedule_json=_json(plan), transfer_checked=transfers is not None,
        group_summary_json=_json({c["method"]:json.loads((root/(c["key"]+".summary")).read_text())
                                  for c in plan}))
    for suffix in ("csv","csv.joints.json"):
        data["output_"+suffix.replace(".","_")] = np.frombuffer((folder/(robot+"."+suffix)).read_bytes(),np.uint8)
    for c in plan:
        data[c["method"]+"_analysis_csv"] = np.frombuffer((root/(c["key"]+".analysis")).read_bytes(),np.uint8)
        if ctx.get("atxx_robot"):
            with np.load(root/(c["key"]+".asset.npz"),allow_pickle=False) as saved:
                data.update({"asset_"+c["method"]+"_"+k:saved[k] for k in saved.files})
    for choices in bank.values():
        for c in choices:
            for suffix in ("csv","csv.joints.json"):
                path = root/(c["key"]+"."+suffix)
                data["candidate_"+path.name.replace(".","_")] = np.frombuffer(path.read_bytes(),np.uint8)
    if transfers:
        data["at5_joints_json"] = transfers["joints"].decode()
        data["at5_csv"] = np.frombuffer(transfers["csv"],np.uint8)
        # AT5 numbers phases chronologically, AT4 preserves method IDs.
        data["at5_method_ids"] = np.asarray(list(pair["by_group"]),int)
    from core.trajectory_dataset import station_fields
    data.update(station_fields(ctx,robot,mask,work,data,plan=plan,transfers=transfers,metadata=groups[0]))
    np.savez_compressed(folder/(robot+".npz"), **data)


def generate(ctx, robot, mask, parent, cancel, progress):
    """One immutable input snapshot per spawned worker. Publish the trio together."""
    def stop():
        if cancel.is_set():
            raise RuntimeError("F6 cancelled")

    stop()
    work = tasks(ctx, robot, mask, stop)
    for kind, (selected, _) in work.items():
        _progress_event(progress, kind, "group_queued",
            f"{len(selected)} selected surface(s) queued",
            group_status="queued", target_ids=sorted(map(int, selected)),
            candidate_count=0, attempts=0)
    motion = ctx["vertical_config"][0]
    lo, hi = (1000*motion["workspace_x_"+k+"_m"] for k in ("min","max"))
    if not np.isfinite([lo,hi]).all() or lo>=hi:
        raise ValueError("Invalid conveyor workspace")
    bank = {k:[] for k in work}
    seen, tried, errors = set(), set(), []
    mp = multiprocessing.get_context("spawn")
    event, messages = mp.Event(), mp.Queue()
    workers = min(len(work), max(1,capacity()//2))
    attempts = dict.fromkeys(work, 0)
    last_errors = dict.fromkeys(work, "")
    _progress_event(progress, None, "parallel_setup",
        f"{robot.upper()} · {len(work)} continuous groups · {workers} group workers · "
        f"up to {lanes(workers,len(ctx['faces']))} geometry workers per group",
        assigned_groups=list(work), group_workers=workers)

    def drain():
        while True:
            try:
                progress(messages.get_nowait())
            except Empty:
                return

    def batches():
        yield dict.fromkeys(work,(lo,hi))
        if not (ctx.get("plan") or {}).get("patches"):
            yield from windows(bank,lo,hi)

    with TemporaryDirectory(dir=parent, prefix=".station-") as tmp:
        root = Path(tmp)
        folder = root/"tracks"
        folder.mkdir()
        winner = None
        try:
            with ProcessPoolExecutor(workers, mp_context=mp, initializer=_init,
                    initargs=(ctx,robot,mask,work,event,messages,mp.Lock(),workers)) as pool:
                for batch in batches():
                    stop()
                    pending = {}
                    for kind, bounds in batch.items():
                        token = (kind, *np.round(bounds,6))
                        if token in seen:
                            continue
                        seen.add(token)
                        key = f"{kind}_{len(seen)}"
                        attempts[kind] += 1
                        _progress_event(progress, kind, "candidate_queued",
                            f"Candidate {attempts[kind]} queued · X {bounds[0]:.1f}–{bounds[1]:.1f} mm",
                            group_status="queued", candidate=key, attempt=attempts[kind],
                            candidate_count=len(bank[kind]), bounds_mm=[float(bounds[0]),float(bounds[1])])
                        pending[pool.submit(_compute,key,kind,bounds,root)] = kind
                    while pending:
                        if cancel.is_set():
                            event.set()
                        done,_ = wait(pending,timeout=.1)
                        drain()
                        for future in done:
                            kind = pending.pop(future)
                            try:
                                c = future.result()
                            except (ValueError,RuntimeError) as exc:
                                errors.append(f"{kind} {batch[kind]}: {exc}")
                                last_errors[kind] = str(exc)
                                _progress_event(progress, kind, "candidate_rejected",
                                    f"Candidate {attempts[kind]} rejected: {exc}",
                                    group_status="retrying", attempt=attempts[kind],
                                    candidate_count=len(bank[kind]), error=str(exc))
                                progress(errors[-1])
                                continue
                            if any(old["payload_id"]==c["payload_id"] for old in bank[kind]):
                                _progress_event(progress, kind, "candidate_duplicate",
                                    f"{c['key']} duplicates an existing candidate; continuing search",
                                    group_status="retrying", attempt=attempts[kind],
                                    candidate_count=len(bank[kind]), candidate=c["key"])
                                continue
                            bank[kind].append(c)
                            last_errors[kind] = ""
                            _progress_event(progress, kind, "candidate_ready",
                                f"{c['key']} passed AT4 · X {c['start_mm']:.2f}–{c['end_mm']:.2f} mm · "
                                f"painting {c['seconds']:.3f} s",
                                group_status="candidate_ready", candidate=c["key"],
                                candidate_count=len(bank[kind]), attempt=attempts[kind],
                                start_mm=float(c["start_mm"]), end_mm=float(c["end_mm"]),
                                painting_seconds=float(c["seconds"]))
                    drain()
                    stop()
                    for plan in schedules(bank,tried):
                        stop()
                        keys = tuple(c["key"] for c in plan)
                        tried.add(keys)
                        _progress_event(progress, None, "schedule_check",
                            "Checking combined schedule: " + " → ".join(keys),
                            candidate_keys=list(keys))
                        for kind in work:
                            _progress_event(progress, kind, "schedule_check",
                                "Candidate ready · checking combined conveyor schedule",
                                group_status="checking", candidate_count=len(bank[kind]))
                        try:
                            pair, transfers = validate(ctx,robot,plan,root,folder,cancel,progress)
                        except (ValueError,RuntimeError) as exc:
                            stop()
                            errors.append(f"{keys}: {exc}")
                            _progress_event(progress, None, "schedule_retry",
                                f"Combined schedule rejected; searching alternative placements: {exc}")
                            for kind in work:
                                _progress_event(progress, kind, "schedule_retry",
                                    "Candidate retained · searching another placement",
                                    group_status="candidate_ready", candidate_count=len(bank[kind]))
                            progress(errors[-1])
                            continue
                        winner = plan
                        break
                    if winner:
                        break
        finally:
            messages.close()
        stop()
        if not winner:
            counts = {k:len(v) for k,v in bank.items()}
            for kind in work:
                if counts[kind] == 0:
                    detail = "No valid AT4 candidate was generated"
                    if last_errors[kind]:
                        detail += f" · last rejection: {last_errors[kind]}"
                    _progress_event(progress, kind, "group_failed", detail,
                        group_status="failed", candidate_count=0, attempts=attempts[kind])
                else:
                    detail = (f"{counts[kind]} valid AT4 candidate(s) generated; "
                              "no compatible combined schedule was accepted")
                    _progress_event(progress, kind, "group_candidate_ready", detail,
                        group_status="candidate_ready", candidate_count=counts[kind],
                        attempts=attempts[kind])
            _progress_event(progress, None, "schedule_failed",
                f"No complete schedule in sampled windows · AT4 candidates {counts} · "
                f"AT5 attempts {len(tried)} · no export")
            raise ValueError(f"No complete schedule in sampled windows. AT4 candidates {counts}. "
                             f"AT5 attempts {len(tried)}. No export.\n"+"\n".join(errors[-6:]))
        _progress_event(progress, None, "saving", "Saving verified simulation tracks")
        archive(ctx,robot,mask,work,bank,errors,winner,pair,transfers,root,folder)
        stop()
        output = Path(parent)/("F6_"+robot+"_"+uuid4().hex[:12])
        folder.rename(output)
        for candidate in winner:
            kind = candidate["method"]
            _progress_event(progress, kind, "group_complete",
                f"Final schedule accepted · X {candidate['start_mm']:.2f}–"
                f"{candidate['end_mm']:.2f} mm · painting {candidate['seconds']:.3f} s",
                group_status="complete", candidate=candidate["key"],
                candidate_count=len(bank[kind]), attempts=attempts[kind],
                start_mm=float(candidate["start_mm"]), end_mm=float(candidate["end_mm"]),
                painting_seconds=float(candidate["seconds"]))
        return output, winner
