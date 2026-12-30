"""Three independent F6 station plans. Publish only a complete simulation batch."""
from concurrent.futures import ProcessPoolExecutor, wait
from functools import partial
import json
import multiprocessing
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from core.aubo_workplace import STATIONS
from core.at4_merge import merge_at4_pairs, _read_pair, _number
from core.cell_plan import measurement
from core.f6_groups import run_method, GROUP
from core.painting_geometry import robot_painting_mask


def distribute(labels, allowed, owners, selections):
    """Keep one continuous pass per method, retaining per-bore camera inputs."""
    jobs = {}
    for robot in STATIONS:
        mask = robot_painting_mask(labels, allowed, owners, robot)
        remaining = set(labels[mask])
        methods = {}
        for kind, patches, options in selections:
            ids = remaining.intersection(patches)
            if not ids:
                continue
            remaining -= ids
            if kind == "large_opening" and (kind in methods or len(ids) != 1):
                raise ValueError(f"{robot}: F6 supports one entrance per continuous opening pass")
            selected, views = methods.setdefault(kind, (set(), {}))
            selected.update(ids)
            if kind == "hole":
                views.update({i: options["hole_views"][i] for i in ids})
            elif kind == "large_opening":
                views.update(options["cavity_view"])
        if remaining or not methods:
            raise ValueError(f"{robot}: assign and classify all targets before running F6")
        jobs[robot] = mask, methods
    return jobs


def analyse_method(ctx, robot, mask, kind, selected, views, event, progress):
    if getattr(event,"atxx_path",None) is not None:
        from core.atxx_saved import validate_side
        def stop():
            if event.is_set():
                raise RuntimeError("ATXX cancelled")
        validate = partial(validate_side, kind=kind, ownership=(ctx["labels"],mask,selected))
        return run_method(kind,selected,validate,event.atxx_path,ctx["vertices"],ctx["faces"],
                          ctx["profile"],ctx["product"],ctx["bases"][robot],ctx["vertical_config"],
                          robot,event,stop,progress)
    if kind == "hole":
        from core.hole_auto import analyse
        analyse = partial(analyse, entry_views=views)
    elif kind == "large_opening":
        from core.big_hole import analyse
        analyse = partial(analyse, view=views, cavity_contour=True)
    elif kind == "flange":
        from core.flange_auto import analyse
    elif kind in ("visible_side","rear_flange"):
        from core.side_scope import analyse
        if kind=="visible_side" and ctx.get("atxx_side_seed"):
            analyse = partial(analyse, side_seed=ctx["atxx_side_seed"])
    else:
        raise ValueError(f"Unknown F6 surface {kind}")
    return run_method(kind, selected, analyse,
               ctx["vertices"], ctx["faces"], ctx["labels"], mask, selected,
               dict.fromkeys(selected, "visible_side" if kind=="rear_flange" else kind), ctx["profile"],
               None if kind in ("visible_side","rear_flange") else ctx["spacing"], event, progress,
               product=ctx["product"], robot_base=ctx["bases"][robot],
               vertical_config=ctx["vertical_config"], robot_name=robot)


def station(ctx, robot, job, folder, event, progress):
    mask, methods = job
    speed = ctx["vertical_config"][0]["workspace_conveyor_speed_mm_s"]
    paths, records = [], []
    with TemporaryDirectory(dir=folder) as tmp:
        for kind, (selected, views) in methods.items():
            if event.is_set():
                raise RuntimeError("F6 cancelled")
            progress(f"{kind} · {sorted(map(int, selected))}")
            result = analyse_method(ctx, robot, mask, kind, selected, views, event, progress)
            record = measurement(result)
            if not record or record["robot"] != robot or record["method"] != kind:
                reason = result.get("reason") or (result.get("six") or {}).get("error") or (result.get("six") or {}).get("scene")
                raise ValueError(f"{kind}: {reason or 'No verified AT4 replay'}")
            records.append(record)
            csv, joints, _ = result["at4"]["_export_payload"]
            path = Path(tmp) / (kind + ".csv")
            path.write_bytes(csv)
            path.with_suffix(".csv.joints.json").write_bytes(joints)
            paths.append(path)
            del result
        if len(paths) > 1:
            merged = merge_at4_pairs(paths, speed, robot, preserve_ids=True)
            csv, joints = merged["csv"], merged["joints"]
        target = folder / (robot + ".csv")
        target.write_bytes(csv)
        target.with_suffix(".csv.joints.json").write_bytes(joints)
    pair = _read_pair(target, _number(speed, "conveyor") / 1000, robot)
    groups = pair["groups"]
    names = groups[0]["joint_names"]
    if len(names) != 6 or set(pair["by_group"]) != {str(GROUP[k]) for k in methods}:
        raise ValueError("Unexpected F6 joint order or method groups")
    rows = pair["rows"]
    from core.trajectory_dataset import station_fields
    data = dict(robot=robot, executable=False,
        vertices_mm=ctx["vertices"], faces=ctx["faces"], product=ctx["product"],
        robot_base=ctx["bases"][robot], joint_names=names,
        joints_rad=np.concatenate([g["joints"] for g in groups]).astype(float),
        time_s=np.asarray(pair["times"], float), world_x_m=np.asarray(pair["positions"], float),
        group_id=np.array([r["group_id"] for r in rows], int),
        tcp_xyz_quat_xyzw=np.array([[r[k] for k in ("x","y","z","qx","qy","qz","qw")]
                                    for r in rows], float),
        group_summary_json=json.dumps(records, default=lambda a: a.tolist()))
    data.update(station_fields(ctx,robot,mask,methods,data,metadata=groups[0]))
    np.savez_compressed(folder / (robot + ".npz"), **data)
    return records


def _init_worker(event, messages, scene_lock):
    global _event, _messages
    event.cell_scene_lock = scene_lock
    _event, _messages = event, messages


def _worker(fn, ctx, robot, job, folder):
    from core.standard_waypoints import PROGRESS_PREFIX

    def progress(line):
        if line.startswith(PROGRESS_PREFIX):
            data = json.loads(line[len(PROGRESS_PREFIX):])
            data["message"] = f"[{robot}] {data['message']}"
            _messages.put(PROGRESS_PREFIX + json.dumps(data))
        else:
            _messages.put(f"[{robot}] {line}")

    return fn(ctx, robot, job, folder, _event, progress)


def generate(ctx, jobs, parent, cancel, progress, *, worker=station):
    if cancel.is_set():
        raise RuntimeError("F6 cancelled")
    mp = multiprocessing.get_context("spawn")
    event, messages = mp.Event(), mp.Queue()
    records = {}
    def drain():
        while True:
            try:
                progress(messages.get_nowait())
            except Empty:
                return

    with TemporaryDirectory(dir=parent, prefix=".f6-") as tmp:
        folder = Path(tmp) / "tracks"
        folder.mkdir()
        try:
            with ProcessPoolExecutor(len(STATIONS), mp_context=mp, initializer=_init_worker,
                                     initargs=(event, messages, mp.Lock())) as pool:
                pending = {pool.submit(_worker, worker, ctx, r, jobs[r], folder): r for r in STATIONS}
                errors = []
                while pending:
                    if cancel.is_set():
                        event.set()
                    done, _ = wait(pending, timeout=.1)
                    drain()
                    for future in done:
                        robot = pending.pop(future)
                        try:
                            records[robot] = future.result()
                        except Exception as exc:
                            errors.append(f"{robot}: {exc}")
                drain()
        finally:
            messages.close()
        if cancel.is_set():
            raise RuntimeError("F6 cancelled")
        if errors:
            raise ValueError("\n".join(errors))
        output = Path(parent) / ("F6_" + uuid4().hex[:12])
        folder.rename(output)
        return output, [item for r in STATIONS for item in records[r]]
