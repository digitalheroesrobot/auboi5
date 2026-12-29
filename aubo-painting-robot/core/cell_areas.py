"""Three-station F6 feasibility and whole-patch proposals. Never motion approval."""
from pathlib import Path
import numpy as np

from core.aubo_workplace import STATIONS, saved_bases, signature
from core.f6_regions import merge, stations
from core.paintable_area import inspect_positions


def allocate(patches, weights, passed, links, timing=None):
    """Keep attached surfaces together. Never hide a required split or a gap."""
    patches = np.asarray(patches, int)
    weights = np.asarray(weights, float)
    passed = np.asarray(passed)
    if (patches.ndim != 1 or not len(patches) or weights.shape != patches.shape
            or passed.shape != (3, len(patches)) or passed.dtype != bool
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Invalid cell samples")
    groups = {int(p): set() for p in np.unique(patches)}
    for child, parent in links:
        if child in groups and parent in groups:
            groups[child].add(parent)
            groups[parent].add(child)
    order = np.argsort(patches)
    ids, starts = np.unique(patches[order], return_index=True)
    rows = dict(zip(ids, np.split(order, starts[1:])))
    tasks = []
    remaining = set(groups)
    for root in sorted(groups):
        if root not in remaining:
            continue
        remaining.remove(root)
        group = [root]
        for patch in group:
            for other in sorted(groups[patch] & remaining):
                remaining.remove(other)
                group.append(other)
        idx = np.concatenate([rows[p] for p in group])
        options = np.flatnonzero(passed[:, idx].all(axis=1))
        tasks.append((len(options), -float(weights[idx].sum()), root, idx, options))
    # Process constrained and large groups first. Area is a load proxy, not time.
    owner = np.full(len(patches), -1, int)
    loads = np.zeros(3)
    if timing is not None:
        rates, release, horizon = timing
        active = np.zeros(3)
        finish = np.zeros(3)
        jobs = []
        for n, neg_area, root, idx, options in tasks:
            if n:
                start = np.min(release[:,idx],axis=1)
                jobs.append((n,neg_area,root,idx,options,start))
        # First reserve mandatory work, then assign flexible groups by forecast
        # overrun, peak active time and completion on the shared conveyor clock.
        for _, neg_area, _, idx, options, start in sorted(jobs):
            def score(i):
                seconds = -neg_area*rates[i]
                end = max(start[i],finish[i])+seconds
                return (max(0.,end-horizon), max(active.max(),active[i]+seconds),
                        max(finish.max(),end), active[i]+seconds, i)
            i = min(options,key=score)
            owner[idx] = i
            loads[i] -= neg_area
            active[i] -= neg_area*rates[i]
            finish[i] = max(start[i],finish[i])-neg_area*rates[i]
        return owner, loads
    for _, neg_area, _, idx, options in sorted(tasks):
        if len(options):
            choice = options[np.argmin(loads[options])]
            owner[idx] = choice
            loads[choice] -= neg_area
    # Revisit flexible groups once constrained jobs have set the actual loads.
    # A move must strictly reduce the sum of squared loads.
    for _, neg_area, _, idx, options in sorted(tasks, key=lambda task: -task[1]):
        if len(options) < 2:
            continue
        source = owner[idx[0]]
        target = options[np.argmin(loads[options])]
        if loads[source] - loads[target] > -neg_area + 1e-9:
            loads[source] += neg_area
            loads[target] -= neg_area
            owner[idx] = target
    return owner, loads


def split_preview(patches, weights, passed, owner, loads, timing=None):
    """Keep each patch's identical candidate sets together in the draft."""
    draft, area = owner.copy(), loads.copy()
    code = np.array([1, 2, 4]) @ passed
    eligible = np.flatnonzero((owner < 0) & (code > 0))
    if not len(eligible):
        return draft, area
    keys = np.column_stack((patches[eligible], code[eligible]))
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inverse)
    groups = np.split(eligible[order], np.flatnonzero(np.diff(inverse[order]))+1)
    for rows in sorted(groups, key=lambda i: (passed[:, i[0]].sum(), -weights[i].sum())):
        options = np.flatnonzero(passed[:, rows[0]])
        if timing is None:
            robot = options[np.argmin(area[options])]
        else:
            rates, release, horizon = timing
            demand = (area[options]+weights[rows].sum())*rates[options]
            end = release[np.ix_(options,rows)].min(axis=1)+demand
            robot = options[np.lexsort((end,demand,np.maximum(end-horizon,0.)))[0]]
        draft[rows] = robot
        area[robot] += weights[rows].sum()
    return draft, area


def compare(ctx, data, _x, event, progress):
    root = Path(__file__).resolve().parents[2]
    bases = saved_bases(root)
    v, f = np.asarray(ctx["vertices"]), np.asarray(ctx["faces"])
    mask = np.asarray(data["allowed"], bool) & np.isin(data["labels"], list(data["selected"]))
    if not mask.any():
        raise ValueError("No approved surfaces")
    cache = {}
    reference = None
    masks, signatures, traces = [], [], {}
    for name in STATIONS:
        if event.is_set():
            raise RuntimeError("Cell analysis cancelled")
        xs = stations(v, f[mask], bases[name], ctx["product"], data["motion"])
        progress(f"{name} · product X (mm) {np.round(xs, 2)}")
        config = dict(data, _geometry_cache=cache, robot_name=name, robot_base=bases[name])
        scans = [item[3] for item in inspect_positions(ctx, config, xs, event,
                 lambda line: progress(f"{name} · {line}"))]
        if len(scans) != len(xs):
            raise ValueError("Incomplete station scan")
        for scan, x in zip(scans, xs):
            expected = np.array(ctx["product"], float, copy=True)
            expected[0, 3] = x/1000
            if (scan["robot_name"] != name or scan["executable"] is not False
                    or not np.array_equal(scan["product"], expected)
                    or not np.array_equal(scan["robot_base"], bases[name])
                    or scan["workplace_sha256"] != signature(name, bases[name], bases)):
                raise ValueError("Cell pose or installation changed")
        masks.append(merge(scans))
        r = scans[0]
        if reference is None:
            reference = r
        for key in ("face_ids", "patch_ids", "points_mm", "normals", "weights_mm2",
                    "model_sha256", "joint_names", "standoff_mm"):
            if not np.array_equal(reference[key], r[key]):
                raise ValueError("Incompatible cell samples: " + key)
        signatures.append(r["workplace_sha256"])
        traces[name+"_x_mm"] = np.asarray(xs)
        traces[name+"_passes"] = np.stack([s["passed"] for s in scans])
    if event.is_set():
        raise RuntimeError("Cell analysis cancelled")
    passed = np.stack(masks)
    w = reference["weights_mm2"]
    from core.cell_plan import workload, forecast, objective
    motion = data["motion"]
    rates = workload(data.get("history",[]),dict(model_sha256=reference["model_sha256"],
                    workplace_sha256=signatures), motion, data.get("requested"))
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    timing = None
    if speed>0 and np.isfinite(rates).all() and (rates>0).all():
        lo = 1000*motion["workspace_x_min_m"]
        horizon = (1000*motion["workspace_x_max_m"]-lo)/speed
        first = np.stack([np.where(traces[name+"_passes"],traces[name+"_x_mm"][:,None],
                                   np.inf).min(axis=0) for name in STATIONS])
        timing = rates, (first-lo)/speed, horizon
    owner, loads = allocate(reference["patch_ids"], w, passed, data["links"],timing)
    draft, draft_loads = split_preview(reference["patch_ids"], w, passed, owner, loads,timing)
    traces["seconds_per_mm2"] = rates
    if timing is not None:
        # Do not trade a good area plan for a slower time-based candidate.
        base, base_area = allocate(reference["patch_ids"],w,passed,data["links"])
        base_draft, base_draft_area = split_preview(reference["patch_ids"],w,passed,base,base_area)
        before = forecast(base_draft,w,timing)
        after = forecast(draft,w,timing)
        if objective(before) < objective(after):
            owner, loads, draft, draft_loads = base, base_area, base_draft, base_draft_area
            after = before
        traces.update({"baseline_"+k:v for k,v in before.items()})
        traces.update({"estimated_"+k:v for k,v in after.items()})
        traces["conveyor_window_s"] = horizon
    count = passed.sum(axis=0)
    report = dict(traces, draft_owner_index=draft, draft_load_mm2=draft_loads, stations=np.array(STATIONS), bases=np.stack([bases[s] for s in STATIONS]),
                  workplace_sha256=np.array(signatures), passed=passed, owner_index=owner,
                  load_mm2=loads, union_mm2=w[count>0].sum(), overlap_mm2=w[count>1].sum(),
                  missing_mm2=w[count==0].sum(), pending_mm2=w[owner<0].sum(), executable=False,
                  product_reference=ctx["product"], conveyor_mm_s=data["motion"]["workspace_conveyor_speed_mm_s"])
    for key in ("face_ids","patch_ids","points_mm","normals","weights_mm2","model_sha256",
                "joint_names","standoff_mm","selected_area_mm2"):
        report[key] = reference[key]
    return ctx["product"], report["points_mm"], None, report
