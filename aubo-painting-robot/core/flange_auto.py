"""Circular front and inclined rear guides on the moving F6 simulation clock."""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from core.side_validation import clearance, validate
from core.standard_target_preview import build_standard_target_preview
from core.fast_paint_coverage import VTKSurface
from Trajectory_Search import aimed_frames, ranked, spline_bounds
from core.side_motion import RESERVE_RAD
from core.f6_envelope import balanced_shift, burden, priority
from core.f_search_progress import SearchProgress

OFFSETS=(0.,-100.,100.,-200.,200.,-300.,300.)
ROLLS=(180,160,200,170,190,140,220,120,240,0)


def circular_routes(vertices,faces,labels,allowed,selected,methods,profile,spacing,event,progress,*,inspection=None):
    # Use the final preview, including any additional concentric coverage passes.
    preview=build_standard_target_preview(vertices,faces,labels,allowed,selected,profile,spacing,
        event,surface_groups={i:1 for i in selected},methods=methods,progress_callback=progress)
    routes=preview["special_paths"]
    if {i for route in routes for i in route["surface_ids"]} != set(selected):
        raise ValueError("Incomplete circular flange guides.")
    if inspection is not None:
        inspection.update({k:preview[k] for k in ("selected_area_mm2","represented_area_mm2",
            "sampled_coverage_percent","coverage_surface_mm","coverage_owner_index",
            "coverage_face_ids","coverage_weights_mm2","selected_surface_ids","standoff_mm")})
    return routes


def guide_curve(routes,*,kind="flange"):
    """Retain all original knots, including ring closures and rotating transitions."""
    if not routes or any(g["kind"]!=kind or not np.all(g["spray_on"]) for g in routes):
        raise ValueError("Select circular flange faces only.")
    if kind in ("big_hole","flange") and len(routes)==1 and "planar_orbit" in routes[0]:
        # Never project a fixed insertion orbit back onto the floor.
        length,evaluate=routes[0]["planar_orbit"]
        cached={}
        def at(s):
            key=np.asarray(s,dtype=float).tobytes()
            if key not in cached:
                cached.clear()
                cached[key]=evaluate(s)
            return cached[key]
        return length,lambda s:at(s)[0].copy(),lambda s:at(s)[1]
    points=np.vstack([g["nozzle_mm"] for g in routes])
    turns=np.vstack([g["quat_xyzw"] for g in routes])
    ds=np.linalg.norm(np.diff(points,axis=0),axis=1)
    if not len(ds) or np.any(ds<1e-9):
        raise ValueError("Degenerate flange guide or coincident connector endpoints.")
    arc=np.r_[0.,np.cumsum(ds)]
    position=CubicSpline(arc,points)
    orientation=Slerp(arc,Rotation.from_quat(turns))
    if kind=="big_hole":
        from core.big_hole import projected_curve
        return projected_curve(arc,position,orientation,routes[0])
    return arc[-1],position,orientation


def sample(curve,product,duration):
    length,position,orientation=curve
    count=max(2,int(np.ceil(duration/.01)),int(np.ceil(length/2.)))
    if count>=30000:
        raise ValueError("Circular flange exceeds the F6 sampling budget.")
    elapsed=np.linspace(0.,duration,count+1)
    distance=np.linspace(0.,length,count+1)
    display=position(distance)@product[:3,:3].T+1000*product[:3,3]
    frames=product[:3,:3]@orientation(distance).as_matrix()
    return elapsed,display,frames


def schedules(curve,product,base,config,model,limits,stop,progress,meter=None,*,hole=False,cavity=False,fixed_roll=False,open_orbit=False):
    sampler=sample
    name="Big Hole" if cavity else "Flange"
    if hole:
        from core.hole_auto import sample_holes as sampler
        name="Hole"
    motion,requested,maximum=config
    speed=float(motion["workspace_conveyor_speed_mm_s"])
    lo,hi=[1000*motion["workspace_x_"+k+"_m"] for k in ("min","max")]
    nominal=min(requested,maximum,350.)
    if not np.isfinite([speed,lo,hi,nominal]).all() or speed<=0 or nominal<=0 or hi<=lo:
        raise ValueError("Invalid painting speed or conveyor window.")
    strict_hole = hole and motion.get("atxx_descending", False)
    # Hole curve[0] includes turn weights and cosine easing. Keep those
    # phase proportions, but set total time from product-relative TCP travel.
    travel = sum(part[1][-1] for part in curve[1]) if strict_hole else curve[0]
    duration=travel/nominal
    if duration*speed>hi-lo:
        raise ValueError("Circular painting time exceeds the conveyor window.")
    # Centre the actual TCP envelope on the shoulder, then try nearby stations.
    nominal_owners=[]
    samples=sampler(curve,product,duration,**({"owners":nominal_owners} if hole else {}))
    elapsed,display,_=samples
    centre=1000*(base[0,3]+product[0,3])-(display[:,0].max()+display[:,0].min())/2
    descending = motion.get("atxx_descending", False)
    if descending:
        # Include the leftmost feasible start even for very short windows.
        span = max(0., hi-lo-duration*speed)
        offsets = tuple(dict.fromkeys(-min(span,d) for d in (0.,25.,50.,100.,150.,225.,span)))
    else:
        # Include the conveyor motion during the pass and actual Y/Z reach.
        world=display.copy()
        world[:,0]+=speed*elapsed-product[0,3]*1000
        start=balanced_shift(world,base,model,lo,hi-speed*duration)
        optimum=start+speed*duration/2-centre
        offsets=OFFSETS if abs(optimum)<.01 else (0.,optimum,*OFFSETS[1:])
    # Probe the opposite roll sector only after the usual families fail.
    passes=[(offset,ROLLS) for offset in offsets]
    passes.extend((offset,(90,270,60,300,30,330)) for offset in offsets)
    if meter:
        meter.total=sum(len(angles) for _,angles in passes)
    seen=set()
    for offset,angles in passes:
        stop()
        neutral=None
        for roll in (meter.rolls(angles) if meter else angles):
            if meter:meter.begin(f"{name} X offset {offset:.0f} mm · roll {roll}°")
            dt=duration
            for _ in range(5):
                stop()
                if dt*speed>hi-lo or dt>299.99:
                    break
                start=(max(lo,hi-speed*dt+offset) if descending else
                       np.clip(centre+offset-speed*dt/2,lo,hi-speed*dt))
                key=(float(start),dt,roll)
                if key in seen:
                    break
                seen.add(key)
                if dt==duration:
                    elapsed,display,frames=samples
                    owners=nominal_owners
                else:
                    owners=[]
                    elapsed,display,frames=sampler(curve,product,dt,**({"owners":owners} if hole else {}))
                x=start+speed*elapsed
                world=display.copy()
                world[:,0]+=x-product[0,3]*1000
                points=(world/1000-base[:3,3])@base[:3,:3]
                if dt==duration and neutral is not None:
                    axes=neutral
                else:
                    local=base[:3,:3].T@frames
                    axes=local if hole or fixed_roll else aimed_frames(model,points,local,0.)
                    if dt==duration:
                        neutral=axes
                target=axes@Rotation.from_euler("z",roll,degrees=True).as_matrix()
                stretch=np.inf
                winner=None
                for joints,load in ranked(model,points,target,elapsed,limits,stop):
                    _,report=spline_bounds(elapsed,joints,model,limits,RESERVE_RAD)
                    if not report["position_ok"]:
                        continue
                    if report["dynamics_ok"]:
                        score=priority(report,joints) if joints is not None else ()
                        if winner is None or score<winner[0]:
                            winner=score,joints
                    else:
                        stretch=min(stretch,max(float(max(load)),burden(report)))
                if winner is not None:
                    progress(f"[{name}] X {start:.1f} mm · roll {roll}° · {dt:.3f} s")
                    candidate=dict(time_s=(x-lo)/speed,origin_x_mm=x,display_mm=display,
                        world_mm=world,world_quat_xyzw=Rotation.from_matrix(base[:3,:3]@target).as_quat(),
                        spray_on=np.ones(len(x),bool),met=True,rescheduled=True,executable=False,
                        _atx_joints=winner[1])
                    if hole:candidate["orbit_owner"]=np.asarray(owners,int)
                    yield candidate
                if strict_hole or (cavity and not open_orbit) or not np.isfinite(stretch):
                    break
                dt*=1.025*stretch


def analyse(vertices,faces,labels,allowed,selected,methods,profile,spacing,event,progress,
            *,product,robot_base,vertical_config,robot_name):
    def stop():
        if event.is_set():
            raise RuntimeError("Circular flange cancelled")
    stop()
    if not selected or any(methods.get(i)!="flange" for i in selected):
        raise ValueError("Select circular flange faces only.")
    distance=float(profile["standoff_mm"])
    if not np.isfinite(distance) or distance<50:
        raise ValueError(f"Flange standoff {distance:g} mm · set at least 50 mm in Sprayer Settings")
    result=dict(status="FLANGE_INSPECTION",executable=False,attempts=[],motion=vertical_config[0],
                robot_base=robot_base,robot_name=robot_name)
    from core.flange_back import identify
    if identify(vertices,faces,labels,allowed,selected):
        raise ValueError("Use Curved Surface for rear flange faces.")
    routes=circular_routes(vertices,faces,labels,allowed,selected,methods,profile,spacing,event,progress,
                           inspection=result)
    from core.flange_openings import bolt_openings
    openings=bolt_openings(vertices,faces,labels,allowed,selected)
    result.update(rings=sum(g["face_passes"] for g in routes),
                  guides=[g["nozzle_mm"] for g in routes])
    result["bolt_openings"]=len(openings)
    try:
        return _inspect(result,routes,vertices,faces,profile,openings,product,robot_base,vertical_config,
                        robot_name,event,stop,progress,distance)
    except (ValueError,RuntimeError,OSError,ImportError) as exc:
        stop()
        result["reason"]=str(exc)
        return result


def _inspect(result,routes,vertices,faces,profile,openings,product,robot_base,vertical_config,
             robot_name,event,stop,progress,distance,*,cavity_surface=None):
    from core.aubo_preview import load_model
    from core.aubo_workplace import saved_bases
    from core.side_replay import prepare
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    hole=result["status"]=="HOLE_INSPECTION"
    padding=max(g["gun_clearance_mm"]+g["interpolation_margin_mm"] for g in routes) if hole else 0.
    surface=cavity_surface
    if surface is None:
        surface=VTKSurface(np.asarray(vertices),np.asarray(faces),profile,1.,solid_gun=True,
                       envelope_padding_mm=padding)
    surface.flange_openings=openings
    if hole:
        from core.hole_auto import hole_curve
        curve=hole_curve(routes)
    else:
        curve=guide_curve(routes,kind="big_hole") if cavity_surface is not None else guide_curve(routes)
    workspace=Path(__file__).resolve().parents[2]
    spec,_=load_model(workspace)
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    motion,_,maximum=vertical_config
    reason="No continuous IK route within joint limits and conveyor window"
    meter=SearchProgress(progress,len(OFFSETS)*len(ROLLS))
    open_orbit=bool(cavity_surface is not None and getattr(surface,"open_orbit",False))
    options=dict(cavity=True,fixed_roll=bool(routes[0].get("fixed_roll"))) if cavity_surface is not None else {}
    if open_orbit:
        options["open_orbit"]=True
    paths=schedules(curve,product,robot_base,vertical_config,model,limits(spec),stop,progress,meter,hole=hole,**options)

    saved = getattr(event, "atxx_path", None)
    if saved is not None:
        progress("ATXX · rechecking fixed inspection path")
        paths = (saved,)
    for path in paths:
        if not meter.unique(path):continue
        if hole or open_orbit:
            path["hole_guide"]=True
        else:
            path["flange_standoff_mm"]=distance
        result.update(trajectory=path,six=None)
        clearance(path,product,surface,stop)
        if not path["met"]:
            reason=path["status"]
            result["attempts"].append(dict(scene=reason))
            continue
        def finish(report,source=path):
            return prepare(source,report,spec,robot_name,robot_base,saved_bases(workspace),
                           product,motion,maximum,vertices,faces,surface,event,stop,progress)
        report=validate(path,product,robot_base,surface,profile,vertices,faces,robot_name,
                        event,stop,progress,motion=motion,finalize=finish)
        stop()
        result["six"]=report
        result["attempts"].append(dict(scene=report["scene"],branches=report.get("branch_history",[]),
            start_s=float(path["time_s"][0]),end_s=float(path["time_s"][-1])))
        if report.get("passed") and report["stages"].get("6-9") and "_at4" in report:
            result["at4"]=report.pop("_at4")
            if (saved is None and (hole or open_orbit or cavity_surface is None)
                    and not (hole and motion.get("atxx_descending"))):
                from core.f6_retime import optimize
                def check(candidate):
                    clearance(candidate,product,surface,stop)
                    if not candidate["met"]:return None
                    return validate(candidate,product,robot_base,surface,profile,vertices,faces,robot_name,
                                    event,stop,progress,motion=motion,finalize=lambda r:finish(r,candidate))
                optimize(result,product,robot_base,model,limits(spec),motion,maximum,stop,progress,check)
            return result
        meter.cause=report.get("collision_cause")
        reason=report.get("error") or report.get("replay_error") or report["scene"]
        if hole and (np.any(report.get("gun_collision",[])) or len(report.get("gun_intervals",[]))):
            # Moving the conveyor or rolling about the nozzle cannot repair a
            # product-relative gun contact. Return to the bore radius search.
            break
        if report["scene"]=="UNAVAILABLE":
            break
    result["reason"]=reason
    return result


def save_inspection(path,ctx,data):
    import json
    import os
    from tempfile import NamedTemporaryFile
    from core.trajectory_export_naming import inspection_npz_path, unique_export_path

    base_target = Path(inspection_npz_path(path, data))

    def json_value(value):
        # AT4 keeps its CSV and joint JSON exports as UTF-8 bytes.
        if isinstance(value, bytes):
            return value.decode("utf-8")
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(f"Unsupported inspection value: {type(value).__name__}")

    def encode(value):
        return json.dumps(value, default=json_value)

    summary={k:v for k,v in data.items() if k not in ("at4","six","trajectory","coverage_surface_mm",
             "coverage_owner_index","coverage_face_ids","coverage_weights_mm2")}
    summary["paint_summary"]=data.get("at4",{}).get("paint_summary")
    # Compress to a temporary file first; hard-link publication is exclusive.
    temporary = NamedTemporaryFile(dir=base_target.parent, delete=False)
    try:
        with temporary as out:
            np.savez_compressed(out,vertices_mm=ctx["vertices"],faces=ctx["faces"],product=ctx["product"],
                points_mm=data["coverage_surface_mm"],face_ids=data["coverage_face_ids"],
                weights_mm2=data["coverage_weights_mm2"],owner=data["coverage_owner_index"],
                six_json=encode(data.get("six")),trajectory_json=encode(data.get("trajectory")),
                at4_json=encode(data.get("at4")),flange_json=encode(summary))
        while True:
            target = unique_export_path(base_target)
            try:
                os.link(temporary.name, target)
                return target
            except FileExistsError:
                # A simultaneous save claimed the candidate after the check.
                base_target = target
    finally:
        Path(temporary.name).unlink(missing_ok=True)
