"""Hand the moving F trajectory from AT2 and AT3 to AT4 and RViz."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from core.aubo_replay import _chain,load_track
from core.aubo_workplace import require_signature
from core.side_motion import conveyor
from core.trajectory_4 import run_at4
from auboi5_painting_moveit.tcp import model_identity


def job(path,report,spec,station,base,bases,product,motion,maximum):
    require_signature(report,station,base,bases)
    speed=conveyor(path,product,motion)
    t=np.asarray(path["time_s"],float)
    t=t-t[0]
    x=path["origin_x_mm"]/1000.
    spray=np.asarray(path["spray_on"])
    if (not report["passed"] or report["scene"]!="CLEAR_AT_SAMPLES"
            or report.get("at2_passed") is not True or report.get("at3_samples")!=2*len(t)-1
            or not all(report["stages"].get(f"6-{i}") is True for i in range(1,9))
            or report["robot_model_sha256"]!=model_identity(spec)
            or speed!=report["conveyor_mm_s"] or not path["met"]
            or spray.shape!=t.shape or spray.dtype!=bool or not spray.all()):
        raise ValueError("F requires AT2 and AT3 clearance for one continuous spray-on trajectory")
    local=(path["display_mm"]-1000*product[:3,3])@product[:3,:3]
    quat=(Rotation.from_matrix(product[:3,:3]).inv()*
          Rotation.from_quat(path["world_quat_xyzw"])).as_quat()
    mean=np.linalg.norm(np.diff(local,axis=0),axis=1).sum()/t[-1]
    rows=[dict(nozzle_point_product=p,quaternion_product_xyzw=r,spray_on=True,
               _atx_target_speed_mm_s=mean,_atx_end_x_m=x[-1],_atx_window_s=t[-1],
               _atx_painting_time_s=t[-1],_atx_calculated_speed=True)
          for p,r in zip(local,quat)]
    transform=np.linalg.inv(base)@product
    axis=base[0,:3].copy()
    current_x=product[0,3]
    start=transform.copy()
    start[:3,3]+=axis*(x[0]-current_x)
    hole=path.get("hole_guide") is True
    distance_key="nearest_cad_mm" if hole else "spray_mm"
    plan=dict(status="F6_HOLE_SPLINE" if hole else "F6_CHECKED_SPLINE",robot=station,world_x_m=x[0],frame=spec["base"],
              joint_names=list(spec["joints"]),model_signature=_chain(spec)[1],
              robot_model_sha256=report["robot_model_sha256"],workplace_sha256=report["workplace_sha256"],
              f_preflight=dict(at2_passed=True,at3_samples=report["at3_samples"]),
              sections=[dict(time_s=t,joints_rad=report["joints_rad"],**{distance_key:path[distance_key]})])
    from core.f6_groups import current_method
    method_context=current_method()
    group_id=method_context["group_id"] if method_context else 1
    group=dict(group_id=group_id,selected_x_m=x[0],validated_job=dict(source_records=rows,
               plan=plan,approved_tilt_deg=0.,robot_product_transform=start))
    settings=dict(conveyor=speed/1000.,axis=axis,current_x=current_x,
                  x_min=motion["workspace_x_min_m"],x_max=motion["workspace_x_max_m"],
                  paint_speed=min(350.,maximum)/1000.,nominal_mm=float(np.median(path[distance_key])),
                  scale=.001,velocity_scale=1.,acceleration_scale=1.)
    if "flange_standoff_mm" in path:
        settings["nominal_mm"]=float(path["flange_standoff_mm"])
        plan["flange_standoff_mm"]=settings["nominal_mm"]
        if "opening_crossing" in path:
            plan["sections"][0]["opening_crossing"]=path["opening_crossing"]
    return group,transform,settings


def prepare(path,report,spec,station,base,bases,product,motion,maximum,vertices,faces,
            surface,event,stop,progress):
    from core.side_validation import clearance,gun_test
    group,transform,settings=job(path,report,spec,station,base,bases,product,motion,maximum)
    directory=Path(__file__).resolve().parents[2]/"reachability"
    output=run_at4([group],np.asarray(vertices)*.001,faces,transform,settings,directory,
                   stop_event=event,progress_callback=progress,robot_name=station)
    stop()
    csv,joints,analysis=output["_export_payload"]
    warning=getattr(surface,"f6_mesh_warning",None)
    if warning:
        import json
        groups=json.loads(joints)
        if len(groups)!=1 or groups[0].get("executable") is not False or groups[0].get("execution_preflight_required") is not True:
            raise ValueError("F6 requires a single simulation-only replay group")
        groups[0]["f6_mesh_warning"]=warning
        joints=json.dumps(groups,allow_nan=False,indent=2).encode("utf-8")
        # Re-import exactly the bytes that the save dialog will publish.
        output["_export_payload"]=(csv,joints,analysis)
    with TemporaryDirectory() as tmp:
        file=Path(tmp)/"side.csv"
        file.write_bytes(csv)
        Path(str(file)+".joints.json").write_bytes(joints)
        track=load_track(file,station,spec,report["conveyor_mm_s"],base,bases,product=product)
    if len(track.groups)!=1 or not track.groups[0].paint:
        raise ValueError("Expected a single continuous AT4 painting group")
    g=track.groups[0]
    world=g.target_xyz@base[:3,:3].T+base[:3,3]
    world[:,0]+=product[0,3]-g.world_x
    turns=Rotation.from_matrix(base[:3,:3])*Rotation.from_quat(g.target_quat.copy())
    checked=dict(display_mm=1000*world,world_quat_xyzw=turns.as_quat(),met=True)
    if "flange_standoff_mm" in path:
        checked["flange_standoff_mm"]=path["flange_standoff_mm"]
    if path.get("hole_guide"):checked["hole_guide"]=True
    clearance(checked,product,surface,stop)
    if not checked["met"] or gun_test(checked,product,surface,stop).any():
        raise ValueError("AT4 dense samples failed F spray or gun clearance")
    stop()
    if hasattr(surface,"cavity_coverage"):
        surface.cavity_coverage((checked["display_mm"]-1000*product[:3,3])@product[:3,:3],
                                turns.as_matrix()[:,:,2]@product[:3,:3])
    from core.f6_groups import current_method
    method_context = current_method()
    at4_display = dict(
        display_mm=checked["display_mm"],
        world_quat_xyzw=checked["world_quat_xyzw"],
        time_s=np.asarray(g.time, float),
        origin_x_mm=1000*np.asarray(g.world_x, float))
    spray_distance = checked.get("spray_mm", path.get("spray_mm"))
    if spray_distance is not None:
        at4_display["spray_mm"] = spray_distance
    if "flange_standoff_mm" in path:
        at4_display["flange_standoff_mm"] = path["flange_standoff_mm"]
    if path.get("hole_guide"):
        at4_display["hole_guide"] = True
    output["at4_display"] = at4_display
    output["track_clock"] = dict(
        time_s=np.asarray(g.time, float),
        origin_x_mm=1000*np.asarray(g.world_x, float),
        conveyor_mm_s=float(report["conveyor_mm_s"]),
        robot=station,
        method=method_context["method"] if method_context else None,
        patches=list(method_context["patches"]) if method_context else [],
        group_id=int(group["group_id"]),
        model=report["robot_model_sha256"],
        signature=report["workplace_sha256"])

    output["paint_summary"]=paint_summary(g.time,world)
    return output


def paint_summary(times,product_xyz_m):
    """First and last interval averages on the re-imported, compensated CSV."""
    t=np.asarray(times,float)
    xyz=np.asarray(product_xyz_m,float)
    if (t.ndim!=1 or len(t)<2 or xyz.shape!=(len(t),3) or
            not np.isfinite(np.c_[t,xyz]).all() or np.any(np.diff(t)<=0)):
        raise ValueError("Invalid final AT4 painting clock or TCP positions")
    speed=1000*np.linalg.norm(np.diff(xyz,axis=0),axis=1)/np.diff(t)
    return (f"Start {t[0]:.3f} s · {speed[0]:.2f} mm/s    |    "
            f"End {t[-1]:.3f} s · {speed[-1]:.2f} mm/s    |    Duration {t[-1]-t[0]:.3f} s"
            "\nCSV time · Product-relative TCP speed, first and last interval averages")
