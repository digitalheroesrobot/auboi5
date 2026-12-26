"""CAD adapter for robot-first side planning; no path is admitted by a score.

The numerical trajectory proposes nozzle positions/orientations. The original
required CAD targets, original anchor records, and all existing gun/segment
checks survive. New guide rows receive their own real CAD witnesses; original
physical rows cannot be converted into virtual connectors.
"""
import copy
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation

from core.atx_side_continuous import _arc,verify_chain


def _same_source(a,b):
    return (a.get("atx_pose_ids",[])==b.get("atx_pose_ids",[])
            and a.get("face")==b.get("face") and a.get("surface_id")==b.get("surface_id")
            and bool(a.get("side_gap_connector"))==bool(b.get("side_gap_connector"))
            and bool(a.get("connector_only"))==bool(b.get("connector_only"))
            and all(np.allclose(a[k],b[k],rtol=0,atol=1e-6)
                    for k in ("nozzle_mm","surface_mm","quat_xyzw")))


def audit(part,points,search,profile,product,conveyor,stop=lambda:None):
    from core.atx_side_fixed_baseline import target_covered
    meta=part["fixed_baseline"];refs=part["fixed_baseline_source_points"]
    required=part["robot_first_required_points"];indices=part["robot_first_required_indices"]
    coverage=part["robot_first_required_coverage"]
    if (len(refs)!=len(points) or len(indices)!=len(required) or len(coverage)!=len(required) or len(required)<4
            or not indices or indices[0]!=0 or indices[-1]!=len(points)-1
            or any(not isinstance(i,int) or not 0<=i<len(points) for i in indices)
            or any(a>=b for a,b in zip(indices,indices[1:]))):
        raise ValueError("Robot-first source rows missing, reordered or duplicated")
    if any(not _same_source(refs[i],r) for i,r in zip(indices,required)):
        raise ValueError("Robot-first original CAD target or anchor changed")
    if [i for p in required for i in p.get("atx_pose_ids",[])]!=part["pose_ids"]:
        raise ValueError("Robot-first original anchor coverage changed")
    required_indices={i:j for j,i in enumerate(indices)}
    rotation=np.asarray(product,float)[:3,:3]
    if not np.allclose(rotation,meta["product_rotation"],rtol=0,atol=1e-8):
        raise ValueError("Robot-first product orientation changed")
    for index,(p,ref) in enumerate(zip(points,refs)):
        stop()
        if p.get("atx_pose_ids",[])!=ref.get("atx_pose_ids",[]):
            raise ValueError("Robot-first anchor identity changed")
        if index not in required_indices and (ref.get("atx_pose_ids") or not ref.get("connector_only")):
            raise ValueError("Invalid robot-first inserted guide provenance")
        gap=ref.get("side_gap_connector") is True
        if gap!=bool(p.get("side_gap_connector")) or (gap and (not ref.get("connector_only") or ref.get("atx_pose_ids"))):
            raise ValueError("Robot-first physical target cannot become a virtual connector")
        if not gap and not ref.get("connector_only"):
            original=search.witness(ref["nozzle_mm"],ref["quat_xyzw"])
            if (original is None or np.linalg.norm(np.asarray(original["surface_mm"])-ref["surface_mm"])>1e-4):
                raise ValueError("Original robot-first CAD target changed")
        witness=(search.gap_witness(p["nozzle_mm"],p["quat_xyzw"]) if gap
                 else search.witness(p["nozzle_mm"],p["quat_xyzw"]))
        if (witness is None or np.linalg.norm(np.asarray(witness["surface_mm"])-p["surface_mm"])>1e-4
                or (not gap and not ref.get("connector_only") and
                    not target_covered(ref,p["nozzle_mm"],witness,search,profile,quat=p["quat_xyzw"]))):
            raise ValueError("Robot-first waypoint lost visible CAD spray coverage")
        if index in required_indices and not gap:
            target=coverage[required_indices[index]]
            old=search.witness(target["nozzle_mm"],target["quat_xyzw"])
            if (old is None or np.linalg.norm(np.asarray(old["surface_mm"])-target["surface_mm"])>1e-4
                    or not target_covered(target,p["nozzle_mm"],witness,search,profile,quat=p["quat_xyzw"])):
                raise ValueError("Robot-first original physical witness lost coverage")
    for i,(a,b) in enumerate(zip(points,points[1:])):
        stop()
        if search.segment(a,b) is None:raise ValueError(f"Robot-first CAD connection blocked at edge {i+1}")
    arc=_arc(points);clock=np.asarray(part["robot_first_clock_s"],float)
    duration=(part["end_x_m"]-part["start_x_m"])/conveyor
    cap=float(part["robot_first_max_speed_mm_s"])
    if (clock.shape!=(len(points),) or not np.isfinite(clock).all() or clock[0]!=0.
            or abs(clock[-1]-duration)>1e-8 or np.any(np.diff(clock)<=0.)
            or np.any(np.diff(arc)<=1e-8) or not 0<cap<=350.
            or np.any(np.diff(arc)/np.diff(clock)>cap+1e-6)
            or not math.isclose(arc[-1]/part["speed_mm_s"],duration,abs_tol=1e-7)):
        raise ValueError("Robot-first fixed-window clock or speed constraint changed")
    xyz=np.asarray([p["nozzle_mm"] for p in points],float)
    world=xyz@rotation[0]+1000.*(part["start_x_m"]+conveyor*clock)
    half=float(meta["half_width_mm"])
    if not 0<half<=500 or np.max(np.abs(world-1000.*meta["world_x_m"]))>half+1e-6:
        raise ValueError("Robot-first trajectory leaves the original baseline corridor")
    verify_chain(part,points,conveyor)
    return world


def _rows(points,refs,clock):
    return [dict(nozzle_point_product=np.asarray(p["nozzle_mm"],float)/1000.,
        surface_point_product=np.asarray(p["surface_mm"],float)/1000.,
        quaternion_product_xyzw=p["quat_xyzw"],
        surface_point_source="SIDE_SPRAY_ON_CONNECTOR" if ref.get("side_gap_connector") else "PICKED_SURFACE",
        _atx_side_gap_connector=bool(ref.get("side_gap_connector")),_atx_side_source_group=1,
        _atx_side_robot_first=True,_atx_side_source_time_s=float(t)) for p,ref,t in zip(points,refs,clock)]


def _materialize(dynamics,part,rows,transform,corridor,proposal,clock,indices,stop,feedback=None):
    from core.atx_side_fixed_baseline import target_covered
    from ATX_Robot_First import batch_fk
    from Compute_Backend import get_backend
    search=dynamics.search;profile=dynamics.profile
    rotation=transform[:3,:3];translation=transform[:3,3]
    velocity=dynamics.axis*dynamics.conveyor
    q=proposal.curve(clock)
    p,r,*_=batch_fk(dynamics.model,q,get_backend(),stop)
    local=(p-clock[:,None]*velocity-translation)@rotation*1000.
    quat=Rotation.from_matrix(rotation.T@r).as_quat()
    required=part["fixed_baseline_source_points"]
    source_idx={int(i):j for j,i in enumerate(indices)}
    points=[];refs=[];failed=False
    for i,(pos,orientation) in enumerate(zip(local,quat)):
        stop()
        j=source_idx.get(i)
        if j is None:
            a=int(np.clip(np.searchsorted(proposal.clock,clock[i])-1,0,len(required)-2))
            gap=bool(required[a].get("side_gap_connector") or required[a+1].get("side_gap_connector"))
            ref=None
        else:
            ref=required[j];gap=bool(ref.get("side_gap_connector"))
        w=search.gap_witness(pos,orientation) if gap else search.witness(pos,orientation)
        invalid=w is None
        if not invalid and not gap:
            invalid=((ref is not None and not ref.get("connector_only")
                      and not target_covered(ref,pos,w,search,profile,quat=orientation))
                     or (j is not None and not target_covered(part["connected_points"][j],pos,w,search,profile,quat=orientation)))
        if invalid:
            if feedback is None:return None
            feedback.append((float(clock[i]),pos,orientation,j,gap))
            failed=True;continue
        if ref is None:ref=dict(w,connector_only=True,atx_pose_ids=[])
        points.append(dict(w,atx_pose_ids=list(ref.get("atx_pose_ids",[]))))
        refs.append(copy.deepcopy(ref))
    if failed:return None
    arc=_arc(points);duration=clock[-1]
    if np.any(np.diff(arc)<=1e-8) or np.any(np.diff(arc)/np.diff(clock)>min(350.,dynamics.maximum*1000.)+1e-6):
        return None
    trial=copy.deepcopy(part)
    trial.update(robot_first=True,robot_first_clock_s=clock.tolist(),
        robot_first_required_points=copy.deepcopy(required),robot_first_required_indices=indices.tolist(),
        robot_first_required_coverage=copy.deepcopy(part["connected_points"]),
        robot_first_joint_seed_rad=q.tolist(),
        robot_first_max_speed_mm_s=min(350.,dynamics.maximum*1000.),
        connected_points=points,fixed_baseline_source_points=refs,stationary_start_checked=False,
        length_mm=float(arc[-1]),speed_mm_s=float(arc[-1]/duration),painting_time_s=float(duration))
    # Keep the existing selected center and half-width. Recompute the
    # measured deviation (not the allowed envelope) using the actual clock.
    world=local@dynamics.product[:3,:3][0]+1000.*(part["start_x_m"]+dynamics.conveyor*clock)
    oldmeta=part["fixed_baseline"]
    allowed=min(500.,max(1.,float(np.ceil(oldmeta["max_deviation_mm"]+1.))))
    deviation=float(np.max(abs(world-oldmeta["world_x_m"]*1000.)))
    if deviation>allowed+1e-6:return None
    trial["fixed_baseline"].update(max_deviation_mm=deviation,half_width_mm=allowed,
        max_tcp_shift_mm=float(np.max(np.linalg.norm(local[indices]-np.asarray([r["nozzle_mm"] for r in required]),axis=1))))
    # Reindex every old anchor and span. An old ATX bracket can be deferred
    # ONLY under its existing moved-pose provenance rule; unchanged anchors
    # and all other spans still have to match their checked windows.
    for w in trial.get("continuous_anchor_windows",[]):
        old=w["index"];w["index"]=int(indices[old])
        x=part["start_x_m"]+dynamics.conveyor*clock[w["index"]]
        lo,hi=w["bracket_x_m"]
        w["arrival_deferred"]=not lo-1e-9<=x<=hi+1e-9
    trial["deferred_arrival_count"]=sum(w.get("arrival_deferred",False) for w in trial.get("continuous_anchor_windows",[]))
    for span in trial.get("continuous_subpaths",[]):
        span["indices"]=[int(indices[i]) for i in span["indices"]]
    return trial,q


def solve(dynamics,part,rows,transform,corridor,window,budget,stop):
    from ATX_Robot_First import optimize,guide_clock,certify,refinement_edges,refit_with_cad
    from AT2_Moving_Side import source_clock
    from Painting_Timing import PlanRejected
    from Compute_Backend import get_backend
    rot=transform[:3,:3];trans=transform[:3,3]
    poses=np.c_[np.asarray([r["nozzle_point_product"] for r in rows])@rot.T+trans,
        Rotation.from_matrix(rot@Rotation.from_quat([r["quaternion_product_xyzw"] for r in rows]).as_matrix()).as_quat()]
    hits=np.asarray([r["surface_point_product"] for r in rows])@rot.T+trans
    gaps=np.asarray([r["_atx_side_gap_connector"] for r in rows],bool)
    velocity=dynamics.axis*dynamics.conveyor
    cap=min(.350,dynamics.maximum)
    search_min=dynamics.search.minimum/1000.;search_max=dynamics.search.maximum/1000.
    clock=source_clock(poses,window,part["speed_mm_s"]/1000.)
    deadline=time.monotonic()+budget
    def bounded():
        stop()
        if time.monotonic()>=deadline:raise TimeoutError("Robot-first CAD/dynamics search budget")
    backend=get_backend();before=backend.gpu_calls;cpu_before=backend.cpu_calls
    # Actual CAD normals guide the search away from surface-clearance and
    # incidence boundaries before a candidate reaches the exact witness gate.
    normals=np.asarray([p.get("surface_normal",[0.,0.,0.]) for p in part["connected_points"]],float)@rot.T
    # Reserve time for feedback and independent admission, not just fitting.
    proposals=optimize(dynamics.model,poses,hits,gaps,clock,velocity,corridor,dynamics.limits,
        dynamics.initial,dynamics.search.minimum/1000.,dynamics.search.maximum/1000.,
        dynamics.tilt,cap,bounded,budget=max(.1,budget*(.43 if budget>=8. else .52)),backend=backend,
        max_proposals=8 if budget>=18 else 2,surface_normals=normals)
    best=proposals[0] if proposals else None
    report=dict(status="NOT_CERTIFIED",reason="No robot-first proposal passed unchanged CAD and dynamics gates.",
                robot_first_proposals=len(proposals),robot_first_backend=backend.name,
                robot_first_gpu_calls=backend.gpu_calls-before,robot_first_cpu_calls=backend.cpu_calls-cpu_before,
                window_s=window,robot_first_required_rows=len(rows),
                robot_first_cad_feedback_rounds=0,robot_first_cad_rejected_rows=0)
    if best is not None:report.update(robot_first_proposed_ratio=best.ratio,robot_first_ray_miss_mm=best.aim_mm)
    queue=[(p,0,None) for p in proposals]
    def feed_back(proposal,failures,round_id,prior_guards):
        if not failures:return
        report["robot_first_cad_rejected_rows"]+=len(failures)
        report["reason"]=f"CAD rejected {len(failures)} source/guide evaluations; original coverage unchanged."
        if round_id>=3 or budget<8. or time.monotonic()>=deadline-.8:return
        from core.atx_side_manifold import projected_guards
        guards=projected_guards(dynamics,part,proposal,failures,transform,bounded)
        if guards is None:return
        if prior_guards is not None:
            merged=[np.concatenate((a,b),axis=0) for a,b in zip(prior_guards,guards)]
            # Latest checked guard for each exact time.
            _,idx=np.unique(merged[0][::-1],return_index=True)
            idx=len(merged[0])-1-idx
            guards=tuple(x[idx] for x in merged)
        report["robot_first_cad_feedback_rounds"]+=1
        revised=refit_with_cad(dynamics.model,poses,hits,gaps,proposal,velocity,corridor,
            dynamics.limits,search_min,search_max,dynamics.tilt,cap,backend,bounded,guards,normals)
        if revised.ratio<report.get("robot_first_proposed_ratio",float("inf")):
            report.update(robot_first_proposed_ratio=revised.ratio,robot_first_ray_miss_mm=revised.aim_mm)
        if revised.ratio<=1.01:
            queue.insert(0,(revised,round_id+1,guards))
        elif revised.ratio<=1.10:
            queue.append((revised,round_id+1,guards))
    try:
        # Repair a promising candidate against real CAD, then try other
        # branches. Every proposal still faces the same independent gates.
        while queue:
            bounded()
            proposal,round_id,prior_guards=queue.pop(0)
            if proposal.ratio>(1.10 if round_id else 1.01) or proposal.chord_speed>cap+1e-6:continue
            try:clock,indices=guide_clock(proposal,2)
            except PlanRejected:continue
            for _ in range(5):
                bounded()
                failures=[]
                made=_materialize(dynamics,part,rows,transform,corridor,proposal,clock,indices,bounded,failures)
                if made is None:
                    feed_back(proposal,failures,round_id,prior_guards)
                    break
                trial,q=made
                rr=_rows(trial["connected_points"],trial["fixed_baseline_source_points"],clock)
                try:
                    add=refinement_edges(dynamics.model,rr,transform,clock,proposal.curve,velocity,dynamics.nominal,dynamics.tilt,bounded)
                except PlanRejected as exc:
                    report["reason"]=str(exc);break
                if len(add):
                    if len(clock)+len(add)>2048:break
                    clock=np.sort(np.r_[clock,add]);indices=np.searchsorted(clock,proposal.clock);continue
                try:
                    audit(trial,trial["connected_points"],dynamics.search,dynamics.profile,dynamics.product,dynamics.conveyor,bounded)
                    result=certify(dynamics.model,rr,transform,clock,q,velocity,corridor,dynamics.limits,
                        dynamics.nominal,dynamics.tilt,cap,bounded,wall_check=getattr(dynamics,"wall_check",None))
                except (ValueError,PlanRejected) as exc:
                    report["reason"]=str(exc)
                    import re
                    blocked=re.search(r"CAD connection blocked at edge (\d+)",str(exc))
                    if blocked:
                        i=int(blocked.group(1))-1
                        t=float((clock[i]+clock[i+1])/2.)
                        p,r,*_=dynamics.model.fk(proposal.curve(t))
                        pos=(p-t*velocity-trans)@rot*1000.
                        quat=Rotation.from_matrix(rot.T@r).as_quat()
                        gap=bool(trial["connected_points"][i].get("side_gap_connector") or
                                 trial["connected_points"][i+1].get("side_gap_connector"))
                        feed_back(proposal,[(t,pos,quat,None,gap)],round_id,prior_guards)
                    break
                if result["status"]=="NUMERICAL_PAINT_PASS_ONLY":
                    report.update(robot_first_gpu_calls=backend.gpu_calls-before,
                                  robot_first_cpu_calls=backend.cpu_calls-cpu_before)
                    result.update({k:v for k,v in report.items() if k.startswith("robot_first_")})
                    result.update(robot_first=True,robot_first_added_guides=len(clock)-len(rows))
                    trial["side_dynamics"]=result
                    return trial,result
                report["reason"]=result["reason"]
                # Full dense validation can find a quarter-edge error not
                # visible to the midpoint precheck. Refine that exact edge.
                import re
                match=re.search(r"(?:source surface on edge|source segment) (\d+)",result["reason"])
                if match and len(clock)<2048:
                    i=int(match.group(1))-1
                    if 0<=i<len(clock)-1 and clock[i+1]-clock[i]>2e-5:
                        clock=np.sort(np.r_[clock,.5*(clock[i]+clock[i+1])])
                        indices=np.searchsorted(clock,proposal.clock)
                        continue
                break
    except TimeoutError:
        report["reason"]="Robot-first bounded optimization or CAD audit exhausted; no proposal admitted."
    report.update(robot_first_gpu_calls=backend.gpu_calls-before,
                  robot_first_cpu_calls=backend.cpu_calls-cpu_before)
    return None,report
