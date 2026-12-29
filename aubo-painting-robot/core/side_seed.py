"""Reuse product-locked stroke geometry only. Never restore a validation result."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from core.side_cycle import hits
from core.side_trajectory import trajectory


def snapshot(result, frame):
    plan=result["cycle"]
    if plan.get("relative_speed")!=0 or "at4" not in result:
        return None
    return (np.array(frame), {k:v for k,v in plan.items() if k!="mask"},
            np.array(result["trajectory"]["world_quat_xyzw"]))


def read_seed(filename):
    with np.load(filename,allow_pickle=False) as archive:
        report=json.loads(str(archive["six_json"]))
        if not report.get("passed") or not report["stages"].get("6-9"):
            raise ValueError("Choose a successful side inspection with AT4 replay")
        return (archive["product"],json.loads(str(archive["cycle_json"])),
                np.asarray(json.loads(str(archive["trajectory_json"]))["world_quat_xyzw"],float))


def reassess(seed,data,vertices,faces,frame,surface,cone,stop):
    old,source,quat=read_seed(seed) if isinstance(seed,str) else seed
    if old.shape!=(4,4) or not np.isfinite(old).all() or source["relative_speed"]!=0 or not np.allclose(old[:3,:3],frame[:3,:3],atol=1e-7):
        raise ValueError("Expected product tracking and matching product rotation")
    vertical=data["vertical"]
    speed=data["passage"]["speed_mm_s"]
    rot=frame[:3,:3]
    offset=1000*frame[:3,3].copy()
    offset[0]=0.
    shift=offset-1000*old[:3,3]
    items=[]
    for item in source.get("seed_schedule",source["schedule"]):
        r=item["section"]
        if not np.isfinite(float(item["offset_x"])) or not isinstance(item["index"],int) or not isinstance(item["up"],bool):
            raise ValueError("Invalid stroke index or direction")
        section=dict(r,y=r["y"]+shift[1],low=r["low"]+shift[2],high=r["high"]+shift[2])
        if not 0<r["seconds"]<=300 or not 0<=r["high"]-r["low"]<=10000 or not 0<=item["transfer_s"]<=300:
            raise ValueError("Invalid stroke geometry or timing")
        items.append(dict(item,section=section))
    lo,hi=vertical["reference_s"]
    duration=items[-1]["end_s"]-items[0]["start_s"]
    if not 0<duration<=min(hi-lo,300) or len(items)>1000 or not 0<cone<180:
        raise ValueError("Previous strokes do not fit current window")
    delta=np.clip(items[0]["start_s"],lo,hi-duration)-items[0]["start_s"]
    for item in items:
        item["start_s"]+=delta
        item["end_s"]+=delta
    plan=dict(schedule=items,reference_s=[lo,hi],seconds=duration,side_budget_s=hi-lo,
              world_x0=vertical["rows"][0]["left"]-vertical["rows"][0]["xmax"],
              adaptive_links=bool(source.get("adaptive_links")),relative_speed=0.,reserve_s=0.,
              turn_strength=float(source.get("turn_strength",0)),original_links=source.get("original_links",[]),
              status="TIMED_SAMPLE_ONLY",roll_offset_deg=source.get("roll_offset_deg"),
              cone_deg=cone,executable=False,percent=0.,order_change="previous",other_start_s=None)
    if not 0<=plan["turn_strength"]<=.5:raise ValueError("Invalid turn strength")
    path=trajectory(vertical,plan,speed,frame,stop)
    if len(path["time_s"])>30000:
        raise ValueError("Previous schedule exceeds sample budget")
    # Preserve the old axial roll only when its complete direction trace matches.
    q=path["world_quat_xyzw"]
    if q.shape==quat.shape and np.allclose(Rotation.from_quat(q).as_matrix()[:,:,2],
                                          Rotation.from_quat(quat).as_matrix()[:,:,2],atol=1e-7):
        path["world_quat_xyzw"]=Rotation.from_quat(quat).as_quat()
    path["rescheduled"]=True
    points=data["points_mm"]
    xyz=points@rot.T+offset
    tri=vertices[faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-15)
    normals=normal[data["face_ids"]]@rot.T
    target=~np.asarray(data["excluded"],bool)
    w=data["weights_mm2"]
    mask=np.zeros(len(w),bool)
    slope=np.tan(np.deg2rad(cone)/2)
    for item in items:
        for up in (item["up"],not item["up"]):
            ids=np.flatnonzero(target & ~mask)
            hit,origins=hits(item["section"],up,item["start_s"],xyz[ids],normals[ids],
                             item["offset_x"],0.,slope,5.,stop)
            for k,(i,p) in enumerate(zip(ids[hit],(origins[hit]-offset)@rot)):
                if k%256==0:stop()
                mask[i]=surface.clear_to_plane(p,points[i])
    total=w[target].sum()
    percent=float(100*w[mask].sum()/total) if total>0 else 0.
    if not 90<=percent<=100.000001:
        raise ValueError(f"Previous strokes cover {percent:.4f}% of current samples")
    plan.update(mask=mask,percent=percent)
    path["met"]=True
    return plan,path
