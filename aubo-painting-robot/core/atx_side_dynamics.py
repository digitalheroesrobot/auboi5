"""Local six-axis side-route candidate screening, never a motion plan."""
import hashlib
from pathlib import Path
import sys
import time
import numpy as np

PASS="NUMERICAL_PAINT_PASS_ONLY"


def shape_risk(points,duration):
    """Cheap task-space smoothness heuristic used only to shortlist CAD routes."""
    from scipy.spatial.transform import Rotation
    xyz=np.asarray([p["nozzle_mm"] for p in points],float)/1000.
    axes=Rotation.from_quat([p["quat_xyzw"] for p in points]).as_matrix()[:,:,2]
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    if len(ds)<2 or np.any(ds<=1e-11) or duration<=0:return float("inf")
    dt=duration*ds/ds.sum()
    rate=np.diff(axes,axis=0)/dt[:,None]
    linear=np.diff(xyz,axis=0)/dt[:,None]
    middle=(dt[:-1]+dt[1:])*.5
    angular_accel=np.diff(rate,axis=0)/middle[:,None]
    tcp_accel=np.diff(linear,axis=0)/middle[:,None]
    # Scale task-space acceleration by a fixed reference length, NOT by
    # joint limits. This is a ranking heuristic; full six-joint IK and
    # the independent numerical preflight decide candidate readiness.
    return max(float(np.max(np.linalg.norm(rate,axis=1))),
               float(np.sqrt(np.max(np.linalg.norm(angular_accel,axis=1)))),
               float(np.sqrt(np.max(np.linalg.norm(tcp_accel,axis=1))/.10)))


def rank(part):
    report=part.get("side_dynamics") or {}
    tier=0 if report.get("status")==PASS else (1 if report.get("ratio") is not None else 2)
    ratio=float(report.get("ratio",float("inf")))
    geometry=float(report.get("geometry_error",float("inf")))
    return tier,max(ratio,np.sqrt(geometry)),ratio,geometry


def passed(part):
    return (part.get("side_dynamics") or {}).get("status")==PASS


def describe(report,conveyor):
    status=report.get("status","UNRESOLVED")
    if status==PASS:
        if report.get("robot_first"):
            return (f"Robot-first {report.get('robot_first_backend','CPU')} spline: "
                    f"{report.get('robot_first_required_rows',0)} required rows retained, "
                    f"{report.get('robot_first_added_guides',0)} added CAD guides; "
                    f"dynamic hull ratio {report['ratio']:.3f}. Numerical moving-paint checks passed; "
                    "live IK, collision and transfer checks still required.")
        return "Numerical moving paint preflight passed; live IK, collision and transfer checks still required."
    if status=="UNSUPPORTED":
        return "Upstream numerical screen unavailable: "+report.get("reason","")+" Existing AT2/AT4 validation required."
    text="No numerical moving paint candidate certified in the selected window. "+report.get("reason","")
    if report.get("robot_first_proposed_ratio") is not None:
        text+=f" Robot-first {report.get('robot_first_backend','CPU')} proposed hull ratio {report['robot_first_proposed_ratio']:.3f}, not CAD-certified."
    if report.get("robot_first_cad_rejected_rows",0):
        text+=(f" CAD feedback: {report['robot_first_cad_rejected_rows']} rejected source/guide evaluations, "
               f"{report.get('robot_first_cad_feedback_rounds',0)} whole-spline refits.")
    if report.get("ratio") is not None:
        text+=f" Selected candidate dynamic hull ratio {report['ratio']:.3f} (target ≤1; not a feasibility proof)."
    if report.get("estimated_duration_s",0)>report.get("window_s",0)>0:
        seconds=report["estimated_duration_s"]
        speed=conveyor*1000.*report["window_s"]/seconds
        text+=f" Frozen-path timing estimate {seconds:.2f}s; try conveyor speed ≤{speed:.1f} mm/s or a different X area and reoptimize."
    return text+" Original controls retained for reanalysis; no motion job."


class SideDynamics:
    """One bounded search/cache per group; the local model must match ATX."""
    def __init__(self,catalogue,profile,tilt,conveyor,maximum,stop,*,model_data=None,
                 total_budget=45.,max_candidates=18,refine_budget=65.):
        self.stop=stop;self.conveyor=conveyor;self.maximum=maximum/1000.
        self.profile=profile;self.search=None;self.optimized={}
        self.cache={};self.max_candidates=max_candidates;self.wall_check=None
        self.deadline=None;self.total_budget=total_budget;self.refine_budget=refine_budget;self.error=None
        try:
            self.nominal=float(profile["standoff_mm"]);self.tilt=float(tilt)
            from core.aubo_preview import load_model
            from auboi5_painting_moveit.tcp import model_identity
            workspace=Path(__file__).resolve().parents[2]
            if model_data is None:
                model_data,mesh_path=load_model(workspace)
                from core.aubo_workplace import WorkplaceGuard
                guard=WorkplaceGuard(model_data,mesh_path)
                base=np.asarray(catalogue["robot_world_transform"],float)
                self.wall_check=lambda q:guard.conflict(base,q)
            if (model_data["joints"]!=catalogue["joint_names"] or
                    model_identity(model_data)!=catalogue.get("robot_model_sha256")):
                raise ValueError("ATX catalogue and current AUBO model/TCP differ; rerun ATX.")
            directory=str(workspace/"reachability")
            if directory not in sys.path:sys.path.insert(0,directory)
            from Axial_IK import AxialIK
            self.model=AxialIK(model_data["urdf"],model_data["base"],model_data["tip"],model_data["joints"])
            self.limits=tuple(np.asarray([model_data["limits"][j][key] for j in self.model.names],float)
                              for key in ("max_velocity","max_acceleration"))+(np.full(6,np.inf),)
            if any(not np.isfinite(a).all() or np.any(a<=0) for a in self.limits[:2]):
                raise ValueError("Invalid current AUBO planning limits.")
            self.initial=np.asarray([model_data["initial"][j] for j in self.model.names],float)
            self.product=np.asarray(catalogue["product_world_transform"],float)
            self.robot_inverse=np.linalg.inv(np.asarray(catalogue["robot_world_transform"],float))
            self.axis=self.robot_inverse[:3,:3]@[1.,0.,0.]
        except (ImportError,OSError,KeyError,TypeError,ValueError,np.linalg.LinAlgError) as exc:
            self.error=str(exc)

    def _inputs(self,part):
        points=part["connected_points"]
        transform=self.product.copy();transform[0,3]=part["start_x_m"]
        transform=self.robot_inverse@transform
        meta=part["fixed_baseline"]
        # Exact final corridor calculation from select_side_groups.
        half=(meta["half_width_mm"] if part.get("robot_first") else min(500.,max(1.,float(np.ceil(meta["max_deviation_mm"]+1.)))))/1000.
        corridor=(float(meta["world_x_m"]-part["start_x_m"]+self.axis@transform[:3,3]),half)
        references=part["fixed_baseline_source_points"]
        if len(references)!=len(points):raise ValueError("Side geometry/source count differs.")
        rows=[dict(nozzle_point_product=np.asarray(p["nozzle_mm"],float)/1000.,
                   surface_point_product=np.asarray(p["surface_mm"],float)/1000.,
                   quaternion_product_xyzw=p["quat_xyzw"],
                   surface_point_source="SIDE_SPRAY_ON_CONNECTOR" if ref.get("side_gap_connector") else "PICKED_SURFACE",
                   _atx_side_gap_connector=bool(ref.get("side_gap_connector")),
                   _atx_side_source_group=1)
              for p,ref in zip(points,references)]
        if len(rows)!=len(points):raise ValueError("Side geometry/source count differs.")
        window=(part["end_x_m"]-part["start_x_m"])/self.conveyor
        digest=hashlib.sha256()
        for data in (transform,np.array(corridor),np.array([window,part["speed_mm_s"]]),
                     np.asarray([np.r_[r["nozzle_point_product"],r["surface_point_product"],
                                      r["quaternion_product_xyzw"],r["_atx_side_gap_connector"]] for r in rows])):
            digest.update(np.ascontiguousarray(data,dtype="<f8").tobytes())
        return digest.hexdigest(),rows,transform,corridor,window

    def assess(self,part,*,refine=False):
        self.stop()
        if part.get("robot_first") and passed(part):
            # Already materialized and independently checked in this bounded
            # search. Finish re-audits CAD; AT2/AT4 independently validate.
            return part
        if self.error:
            part["side_dynamics"]=dict(status="UNRESOLVED",reason=self.error)
            return part
        try:
            from ATX_Side_Dynamics import screen,quality
            from Painting_Timing import PlanRejected
            key,rows,transform,corridor,window=self._inputs(part)
        except (ImportError,ValueError,KeyError,TypeError) as exc:
            part["side_dynamics"]=dict(status="UNRESOLVED",reason=str(exc))
            return part
        if key in self.optimized:
            import copy
            part.update(copy.deepcopy(self.optimized[key]))
            return part
        prior=self.cache.get(key)
        if prior is not None and (not refine or prior.get("status") in (PASS,"UNSUPPORTED")):
            part["side_dynamics"]=prior
            return part
        if self.deadline is None:self.deadline=time.monotonic()+self.total_budget
        remaining=self.deadline-time.monotonic()
        if not refine and (remaining<=0 or len(self.cache)>=self.max_candidates):
            report=dict(status="UNRESOLVED",reason="Bounded route-candidate screening budget reached.")
        else:
            # Reserve a separate, bounded final refinement for the best
            # coverage-preserving geometry; never alter its selected area.
            robot_report={}
            started=time.monotonic()
            budget=self.refine_budget if refine else min(6.,remaining)
            # The primary optimizer changes the entire joint-space spline,
            # nozzle geometry, and local arrival clock. It may propose, but
            # never admit, a new route without actual CAD and dense checks.
            if self.search is not None and hasattr(self.search,"maximum"):
                try:
                    from core.atx_robot_first import solve
                    trial,robot_report=solve(self,part,rows,transform,corridor,window,
                        budget*.90 if refine else budget*.75,self.stop)
                    if trial is not None:
                        import copy
                        self.optimized[key]=copy.deepcopy(trial)
                        self.cache[key]=robot_report
                        part.update(trial)
                        return part
                except (ValueError,PlanRejected,TimeoutError,np.linalg.LinAlgError) as exc:
                    robot_report=dict(robot_first_reason=str(exc))
            # Preserve the previous exact numerical search independently;
            # never use an unverified robot-first proposal as a fallback job.
            try:
                report=screen(self.model,rows,transform,self.axis,self.conveyor,window,
                    part["speed_mm_s"]/1000.,self.maximum,corridor,self.nominal,self.tilt,
                    self.limits,self.initial,self.stop,budget=max(.2,budget-(time.monotonic()-started)),
                    refine=refine,wall_check=self.wall_check)
            except (ValueError,PlanRejected,TimeoutError) as exc:
                report=dict(status="NOT_CERTIFIED",reason=str(exc),window_s=window)
            report.update({k:v for k,v in robot_report.items() if k.startswith("robot_first_")})
            if prior is None or quality(report)<quality(prior):self.cache[key]=report
            else:report=prior
        part["side_dynamics"]=report
        return part
