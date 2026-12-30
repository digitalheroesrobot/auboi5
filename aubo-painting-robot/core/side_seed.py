"""Reuse product-locked geometry and proposed joints, never a certificate."""
import json
import numpy as np
from core.side_coverage import accepted
from scipy.spatial.transform import Rotation
from core.side_cycle import hits, clear_segments
from core.side_trajectory import trajectory


def snapshot(result, frame):
    plan=result["cycle"]
    if plan.get("relative_speed")!=0 or "at4" not in result:
        return None
    return (np.array(frame), {k:v for k,v in plan.items() if k!="mask"},
            np.array(result["trajectory"]["world_quat_xyzw"]))


def read_seed(filename):
    with np.load(filename,allow_pickle=False) as archive:
        # Rebuild on the active clock. Joint hints only survive a matching preview.
        if "side_stroke_proposal_v1" in archive:
            source=json.loads(str(archive["side_stroke_proposal_v1"]))
            if not isinstance(source,dict) or not isinstance(source.get("schedule"),list) or not source["schedule"]:
                raise ValueError("Invalid side stroke proposal")
            source.pop("_preview",None)
            if "display_mm" in archive:
                source["_preview"]={k:archive[k] for k in
                    ("time_s","origin_x_mm","world_mm","display_mm","world_quat_xyzw","transfer","spray_on")}
                if "joints_rad" in archive:
                    try:
                        source["_preview"]["_side_joints"]=archive["joints_rad"]
                    except ValueError:
                        pass  # Unreadable optional hint. Keep the ordinary IK route.
            return archive["product"],source,np.empty((0,4))
        report=json.loads(str(archive["six_json"]))
        if not report.get("passed") or not report["stages"].get("6-9"):
            raise ValueError("Choose a successful side inspection with AT4 replay")
        cycle=json.loads(str(archive["cycle_json"]))
        cycle.pop("_preview",None)
        from core.trajectory_dataset import read_inspection
        raw=read_inspection(archive,"visible_side")
        keys=("time_s","origin_x_mm","world_mm","display_mm","world_quat_xyzw","transfer","spray_on")
        if report.get("joints_rad") is not None and all(k in raw for k in keys):
            cycle["_preview"]={k:np.asarray(raw[k]) for k in keys}
            cycle["_preview"]["_side_joints"]=report["joints_rad"]
        return archive["product"],cycle,np.asarray(raw["world_quat_xyzw"],float)


def _matching_preview(raw,path,frame,speed,world_x0):
    """Keep a refined clock only for the same strokes and conveyor."""
    from core.side_motion import conveyor
    t=raw["time_s"]
    ref=path["time_s"]
    if (t.ndim!=1 or not 2<=len(t)<=30000 or not np.allclose(t[[0,-1]],ref[[0,-1]],rtol=0,atol=1e-7)
            or any(raw[k].shape!=t.shape or raw[k].dtype!=bool for k in ("spray_on","transfer"))
            or not raw["spray_on"].all()):
        raise ValueError("Invalid side proposal timing or spray state")
    conveyor(raw,frame,dict(workspace_x_min_m=world_x0/1000,
                           workspace_x_max_m=path["origin_x_mm"][-1]/1000,
                           workspace_conveyor_speed_mm_s=speed))
    def deviation(a,b):
        interpolated=np.column_stack([np.interp(t,ref,col) for col in b.T])
        return np.linalg.norm(a-interpolated,axis=1).max()
    def axis(p):
        return Rotation.from_quat(p["world_quat_xyzw"]).as_matrix()[:,:,2]
    # This is a seed similarity filter only. All CAD and motion gates still run.
    if deviation(raw["display_mm"],path["display_mm"])>3 or deviation(axis(raw),axis(path))>.03:
        raise ValueError("Side proposal differs from rebuilt strokes")
    return dict(path,**raw)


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
    matching=isinstance(seed,str) and "_preview" in source and np.allclose(old,frame,rtol=0,atol=1e-8)
    rows=source["schedule"] if matching else source.get("seed_schedule",source["schedule"])
    for item in rows:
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
    if matching:
        try:
            path=_matching_preview(source["_preview"],path,frame,speed,plan["world_x0"])
        except (ValueError,TypeError,IndexError):
            pass  # Different clock or geometry. Keep the freshly rebuilt strokes.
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
            chosen=ids[hit]
            if len(chosen):
                mask[chosen]=clear_segments(surface,(origins[hit]-offset)@rot,points[chosen],stop)
    total=w.sum()
    percent=float(100*w[mask].sum()/total) if total>0 else 0.
    if not accepted(percent):
        raise ValueError(f"Previous strokes cover {percent:.4f}% of current samples")
    plan.update(mask=mask,percent=percent)
    path["met"]=True
    return plan,path


def clear_runs(plan,path,report):
    """Split at recorded gun contacts, preserving whole strokes and internal links."""
    if plan.get("relative_speed")!=0 or not plan.get("schedule"):
        return
    t=np.asarray(path["time_s"])
    blocked=np.asarray(report["gun_collision"],bool)
    if blocked.shape!=t.shape or not blocked.any():
        return
    contacts=t[blocked]
    items=plan["schedule"]
    runs=[]
    first=0
    for i,item in enumerate(items):
        a,b=item["start_s"],item["end_s"]
        on_stroke=np.any((contacts>=a-1e-8)&(contacts<=b+1e-8))
        on_link=i and np.any((contacts>items[i-1]["end_s"])&(contacts<a))
        if on_stroke or on_link:
            if i>first:runs.append(items[first:i])
            first=i+int(on_stroke)
    if first<len(items):runs.append(items[first:])
    for run in sorted(runs,key=lambda rows:rows[-1]["end_s"]-rows[0]["start_s"],reverse=True):
        if len(run)==len(items) or any("section" not in row for row in run):
            continue
        # No inherited hit mask, witnesses, saved IK or time-dependent blending.
        yield dict(relative_speed=0.,schedule=[dict(run[0],transfer_s=0.),*run[1:]])


def repair_contacts(plan,path,report,data,vertices,faces,frame,surface,cone,stop,progress):
    """Offer a re-scored continuous alternative to the normal F6 validator."""
    for source in clear_runs(plan,path,report):
        stop()
        try:
            repaired,candidate=reassess((frame,source,np.empty((0,4))),data,vertices,
                                        faces,frame,surface,cone,stop)
        except ValueError as exc:
            progress(f"[F6 CAD] Skipping stroke run · {exc}")
            continue
        repaired.update(order_change="CAD-clear stroke run",contact_retry=True)
        progress(f"[F6 CAD] Rechecking {len(source['schedule'])}/{len(plan['schedule'])} "
                 f"whole strokes · {repaired['percent']:.3f}% of original area")
        yield repaired,candidate
        return
