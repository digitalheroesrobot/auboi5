"""Validate proposed passes against the saved job and publish simulation pairs atomically."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def _pair(path, csv_bytes, joints):
    path.write_bytes(csv_bytes)
    path.with_suffix(".csv.joints.json").write_bytes(joints)
    return path


def _original_groups(folder, station, speed, robot):
    from core.at4_merge import _number, _read_pair
    groups=station["pairs"]
    if not groups:
        raise ValueError(f"{robot} · original AT4 pairs missing from NPZ")
    paths=[]
    for i,(_,csv_bytes,joints) in enumerate(groups):
        path=_pair(folder/f"group_{i}.csv",csv_bytes,joints)
        pair=_read_pair(path,_number(speed,"conveyor")/1000,robot)
        if len(pair["groups"])!=1:
            raise ValueError("Expected one group per selected AT4 pair")
        paths.append(path)
    return paths


def _validate_pass(track, station, robot, vertices, faces, cancel, stop, progress):
    from core.atxx_saved import validate_side
    frame = station["frame"]
    path = dict(display_mm=track["points"]@frame[:3,:3].T+1000*frame[:3,3],
                world_mm=track["world_mm"],world_quat_xyzw=track["world_quat_xyzw"],
                time_s=track["time"],origin_x_mm=track["origin_x_mm"],
                spray_on=np.ones(len(track["time"]),bool),met=True,rescheduled=True,
                executable=False,_side_joints=track["joints_rad"])
    if station["depth"]<80:
        path["flange_standoff_mm"]=station["depth"]
    config = station["motion"],station["rate"],station["maximum"]
    result = validate_side(path,vertices,faces,station["profile"],frame,station["base"],
                           config,robot,cancel,stop,progress)
    if not result["six"].get("passed"):
        raise ValueError(f"{robot} · AT2–AT4 rejected a touch-up")
    return result["at4"]["_export_payload"][:2]


def _merge_station(folder, robot, source, profile, passes, vertices, faces, cancel, stop, progress):
    from core.atxxx_compensation import _station
    from core.at4_merge import merge_at4_pairs
    from core.trajectory_5 import run_at5
    from core.aubo_workplace import saved_bases
    root = Path(__file__).resolve().parents[2]
    station = _station(source,profile,vertices,faces)
    base,frame,motion = station["base"],station["frame"],station["motion"]
    if not np.allclose(base,saved_bases(root)[robot],rtol=0,atol=1e-9):
        raise ValueError(f"{robot} · current installation differs from NPZ")
    speed = float(motion["workspace_conveyor_speed_mm_s"])
    paths = _original_groups(folder,source["_station"],speed,robot)
    for i,track in enumerate(passes):
        stop()
        progress(f"{robot} · AT2–AT4 · {i+1}/{len(passes)}")
        payload = _validate_pass(track,station,robot,vertices,faces,cancel,stop,progress)
        paths.append(_pair(folder/f"touch_{i}.csv",*payload))
    merged = merge_at4_pairs(paths,speed,robot)
    path = _pair(folder/"merged.csv",merged["csv"],merged["joints"])
    settings = dict(conveyor=speed/1000,current_x=float(frame[0,3]),axis=base[0,:3].tolist(),
                    x_min=float(motion["workspace_x_min_m"]),x_max=float(motion["workspace_x_max_m"]))
    stop()
    progress(f"{robot} · AT5 · validating transfers")
    result = run_at5([path],vertices*.001,faces,np.linalg.inv(base)@frame,settings,
                     root/"reachability",robot_name=robot,stop_event=cancel,progress_callback=progress)
    if result["painting_live_limit_failures"] or result["transfer_live_limit_failures"]:
        raise ValueError(f"{robot} · AT5 live dynamics failed")
    from core.integrated_f6 import replay
    final=_pair(folder/"final.csv",result["csv"],result["joints"])
    ctx=dict(bases={robot:base},product=frame,vertical_config=(motion,station["rate"],station["maximum"]))
    groups=replay(ctx,robot,final).groups
    if [g.paint for g in groups]!=[True,False]*(len(paths)-1)+[True]:
        raise ValueError("Merged AT5 playback differs from scheduled groups")
    original=source["_station"]["pairs"]
    windows=station["windows"]
    if len(original)!=len(windows):
        raise ValueError("Original paint group count differs from archive")
    scheduled=[(a,b,150. if pair[0] in ("visible_side","rear_flange") else float(profile["standoff_mm"]))
               for (a,b),pair in zip(windows,original)]
    scheduled.extend((p["origin_x_mm"][0],p["origin_x_mm"][-1],p["depth"][0]) for p in passes)
    result["replayed"]=[]
    for g,(a,b,depth) in zip(groups[::2],sorted(scheduled)):
        if not np.allclose(g.world_x[[0,-1]]*1000,[a,b],rtol=0,atol=.01):
            raise ValueError("AT5 changed the painting window")
        result["replayed"].append(_local_track(g,base,frame,station["cone"],depth))
    return result


def _local_track(group,base,frame,cone,depth):
    from scipy.spatial.transform import Rotation
    xyz=group.target_xyz@base[:3,:3].T+base[:3,3]
    xyz[:,0]+=frame[0,3]-group.world_x
    axes=Rotation.from_quat(group.target_quat).as_matrix()[:,:,2]
    return dict(points=1000*(xyz-frame[:3,3])@frame[:3,:3],
                axes=axes@base[:3,:3].T@frame[:3,:3],cone=cone,time=group.time,
                depth=np.full(len(xyz),depth),on=np.arange(len(xyz))<len(xyz)-1)


def _coverage(data,vertices,faces,replayed,out,stop,progress):
    from core.atxxx import ROBOTS,_Surface,_replay,get_backend
    from scipy.spatial import cKDTree
    tri,area=data["triangles"],data["area"]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/(2*area[:,None])
    preview=data["compensation"]
    profile=preview["sources"]["robot1"][1]
    scene=(cKDTree(tri.mean(axis=1)),normals,area,tri,_Surface(vertices,faces,profile,1.),
           get_backend(),preview["params"])
    bits=np.zeros(len(area),np.uint8)
    film=None if data["film"] is None else np.zeros(len(area))
    for i,robot in enumerate(ROBOTS):
        for track in replayed.get(robot,[data["tracks"][i]]):
            stop()
            dt=np.diff(track["time"])*track["on"][:-1]
            duration=(np.r_[dt,0.]+np.r_[0.,dt])/2
            _replay(dict(track,segments=[]),duration,track["depth"]+.25,i,scene,bits,film,
                    None,stop,progress,None,1)
    fields=dict(bits=bits,triangles=tri,labels=data["labels"],area_mm2=area,executable=False)
    stats=dict(missed_mm2=float(area[bits==0].sum()),
               overlap_mm2=float(area[np.isin(bits,[3,5,6,7])].sum()))
    if film is not None:
        fields.update(dry_film_um=film,target_um=data["target_um"])
        stats["below_target_mm2"]=float(area[film<data["target_um"]].sum())
    np.savez_compressed(out/"combined_coverage.npz",**fields)
    return stats


def publish(data, vertices, faces, parent, cancel, progress):
    from core.aubo_motion import enabled
    if not enabled():
        raise ValueError("AT2–AT5 requires AUBO simulation mode")
    preview = data["compensation"]
    if not preview or not preview["passes"]:
        raise ValueError("No passes to merge")

    def stop():
        if cancel.is_set():
            raise RuntimeError("Validation cancelled")

    dest = Path(parent)/("ATXXX_simulation_"+uuid4().hex[:12])
    with TemporaryDirectory(dir=parent,prefix=".atxxx-") as tmp:
        out=Path(tmp)/"published"
        out.mkdir()
        report=dict(executable=False,scope="Per-station AT5 simulation only. No simultaneous robot validation.",
                    warnings=data["warnings"],stations={})
        replayed={}
        for robot,(source,profile) in preview["sources"].items():
            stop()
            passes = [p for p in preview["passes"] if p["robot"]==robot]
            if not passes:
                continue
            folder=Path(tmp)/robot
            folder.mkdir()
            result=_merge_station(folder,robot,source,profile,passes,vertices,faces,cancel,stop,progress)
            replayed[robot]=result["replayed"]
            _pair(out/(robot+".csv"),result["csv"],result["joints"])
            report["stations"][robot]=dict(added=len(passes),transfers=result["transfers"],
                                           duration_s=result["duration_s"])
        if not report["stations"]:
            raise ValueError("Missing original station records")
        progress("Replaying merged spray coverage")
        report["coverage"]=_coverage(data,vertices,faces,replayed,out,stop,progress)
        (out/"simulation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        stop()
        out.rename(dest)
    return dest
