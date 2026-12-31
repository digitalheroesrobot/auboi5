"""Simulation-only spray interval overrides on immutable ATXX sample clocks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def snapshot(z, use):
    keys = ("time_s", "joints_rad", "joint_names", "phase", "method", "origin_x_mm",
            "world_mm", "world_quat_xyzw", "product_mm", "product_quat_xyzw",
            "spray_on", "interval_spray_on", "robot_model", "robot_base", "workplace",
            "joint_velocity_rad_s", "joint_acceleration_rad_s2", "profile_json", "mesh_id")
    saved = {k:z["ml_"+k] for k in keys if "ml_"+k in z}
    q = saved.get("joints_rad")
    if q is None or q.shape != (len(use),6) or not np.isfinite(q).all():
        raise ValueError("Spray optimization requires all six recorded joints")
    return saved, np.flatnonzero(use)


def _recalculate(tracks, masks, scene, stop, progress, pool, workers):
    from core.atxxx import _replay
    bits = np.zeros(len(scene[2]),np.uint8)
    film = np.zeros(len(bits))
    for i,(track,on) in enumerate(zip(tracks,masks)):
        stop()
        # Eliminate the time contribution of each OFF edge, retaining the
        # other half of shared endpoint exposures. Never join disjoint phases.
        dt = np.diff(track["time"])*on[:-1]
        duration = (np.r_[0.,dt]+np.r_[dt,0.])/2
        use = duration>0
        if not use.any():
            continue
        view = {k:track[k][use] for k in ("points","axes","time")}
        view.update(on=on[use],cone=track["cone"],segments=[])
        _replay(view,duration[use],track["depth"][use]+.25,i,scene,bits,film,None,
                stop,progress,pool,workers)
    if not np.isfinite(film).all():
        raise ValueError("Non-finite optimized film estimate")
    return bits,film


def optimize(tracks,bits,film,goal,scene,stop,progress,pool,workers):
    if not np.isfinite(film).all():
        raise ValueError("Non-finite baseline film estimate")
    masks = [t["on"].copy() for t in tracks]
    attempts = []
    for i,track in enumerate(tracks):
        for seg in track["segments"]:
            if seg["status"]=="Candidate":
                masks[i][seg["start"]:seg["end"]]=False
                attempts.append((i,seg))
    result = dict(before_bits=bits.copy(),before_film=film.copy(),plans=[],
                  candidates=len(attempts),restored=0)
    active=attempts.copy()
    while active:
        stop()
        progress(f"Rechecking coverage with {len(active)} spray segments OFF")
        after,layer = _recalculate(tracks,masks,scene,stop,progress,pool,workers)
        # Guard individual tiles. Existing under-target tiles may not lose film.
        bad = ((bits!=0)&(after==0)) | (layer<np.minimum(goal,film))
        if not bad.any():
            bits[:]=after
            film[:]=layer
            break
        restore=[(i,s) for i,s in active if bad[s["_footprint"]].any()]
        if not restore:
            restore=active
        for i,seg in restore:
            masks[i][seg["start"]:seg["end"]]=True
            seg["status"]="Restored"
        result["restored"]+=len(restore)
        active=[(i,s) for i,s in active if s["status"]!="Restored"]
    for i,seg in attempts:
        if seg["status"]=="Candidate":
            seg["status"]="Spray OFF"
    for i,(track,on) in enumerate(zip(tracks,masks)):
        for seg in track["segments"]:
            ids=seg.pop("_footprint")
            seg["before_shared"]=seg["shared"]
            if seg["status"]=="Spray OFF":
                seg["shared"]=0.
            else:
                shared=(bits[ids] & (7^(1<<i)))!=0
                seg["shared"]=scene[2][ids[shared]].sum()
                if seg["status"]=="Overlap" and not shared.any():
                    seg["status"]="Keep"
        saved,indices=track.pop("_original")
        disabled=np.zeros(len(saved["time_s"]),bool)
        disabled[indices]=track["on"] & ~on
        original=saved["interval_spray_on"]
        seconds=float(np.sum(np.diff(saved["time_s"])[disabled[:-1]]))
        result["plans"].append(dict(saved,original_interval_spray_on=original,
            original_spray_on=saved["spray_on"],interval_spray_on=original & ~disabled,
            spray_on=saved["spray_on"] & ~disabled,disabled=disabled,saved_s=seconds))
        track["on"]=on
    result["saved_s"]=sum(p["saved_s"] for p in result["plans"])
    return result


def save_plans(data,parent):
    """Write separate simulation files. AT4/AT5 execution payloads are untouched."""
    from core.atxxx import ROBOTS
    result=data["optimization"]
    dest=Path(parent)/("ATXXX_spray_"+uuid4().hex[:12])
    with TemporaryDirectory(dir=parent,prefix=".spray-") as tmp:
        out=Path(tmp)/"plans"
        out.mkdir()
        report=dict(executable=False,settings=result["settings"],warnings=data["warnings"],
                    saved_s=result["saved_s"],restored=result["restored"],robots={})
        for robot,plan in zip(ROBOTS,result["plans"]):
            np.savez_compressed(out/(robot+"_spray.npz"),format="ATXXX_SPRAY_V1",
                                robot=robot,executable=False,**plan)
            report["robots"][robot]=dict(source=Path(data["files"][robot]).name,
                saved_s=plan["saved_s"],disabled_intervals=int(plan["disabled"].sum()))
        np.savez_compressed(out/"coverage.npz",triangles=data["triangles"],labels=data["labels"],
                            area_mm2=data["area"],bits=data["bits"],film_um=data["film"],
                            before_bits=result["before_bits"],before_film_um=result["before_film"])
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        out.rename(dest)
    return dest
