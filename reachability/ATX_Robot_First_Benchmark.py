"""Offline diagnostic replay of a local AT4 failure archive.

No CAD mesh or live planning scene exists in these archives. New rays are
*virtual numerical hypotheses* only. This command never creates a trajectory,
CSV, job file, or an execution/collision certificate; it prints aggregate
metrics. Do not commit archives or their proprietary source rows.
"""
import argparse
import json
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from ATX_Robot_First import optimize,guide_clock,certify
from AT4_Planner import side_corridor
from Aubo_Axial_Analytic import dimensions
from Axial_IK import AxialIK
from Compute_Backend import get_backend
from Painting_Timing import PlanRejected


def replay(path,budget,mode,current,ray_normal_hypothesis=False):
    with zipfile.ZipFile(path) as archive:
        # Read only the two expected JSON entries; never extract anything.
        for key in ("request.json","kinematic_model.json"):
            if archive.getinfo(key).file_size>20_000_000:raise ValueError("Oversize diagnostic")
        request=json.loads(archive.read("request.json"));m=json.loads(archive.read("kinematic_model.json"))
    group=request["groups"][0];job=group["validated_job"];s=request["settings"]
    section=job["plan"]["sections"][0];rows=job["source_records"]
    poses=np.asarray(section["poses"],float);clock=np.asarray(section["moving_source_times_s"],float)
    transform=np.asarray(job["robot_product_transform"],float)
    R=transform[:3,:3];b=transform[:3,3]
    hits=np.asarray([x["surface_point_product"] for x in rows])*s["scale"]@R.T+b
    gaps=np.asarray([x["surface_point_source"]=="SIDE_SPRAY_ON_CONNECTOR" for x in rows])
    velocity=np.asarray(s["axis"])*s["conveyor"]
    corridor=side_corridor(rows,transform,group["selected_x_m"],s["axis"])
    model=AxialIK(m["robot_description"],m["frame"],m["tcp_link"],m["joint_names"])
    limits=(np.asarray(m["velocity"],float),np.asarray(m["acceleration"],float),
            np.array([np.inf if x is None else x for x in m["jerk"]]))
    if current:
        # Offline experiment with the current named simulation profile only.
        # This does not verify the user's live MoveIt parameters or hardware.
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/auboi5_painting_moveit"))
        from auboi5_painting_moveit.model import I5_VENDOR_DYNAMICS,I5_SIM_MARGIN
        root=ET.fromstring(m["robot_description"])
        if root.get("name")!="aubo_i5" or dimensions(model) is None:
            raise ValueError("Current i5 profile requires the standard six-axis i5 chain")
        urdf={j.get("name"):float(j.find("limit").get("velocity")) for j in root.findall("joint") if j.get("type")=="revolute"}
        limits=(np.array([I5_SIM_MARGIN*min(urdf[j],I5_VENDOR_DYNAMICS[j][0]) for j in model.names]),
            np.array([I5_SIM_MARGIN*I5_VENDOR_DYNAMICS[j][1] for j in model.names]),limits[2])
    nominal=float(s["nominal_mm"])/1000.
    # Exact original ray distances are recorded. With no CAD, only this
    # observed numerical range (not a guessed physical coating model) is used.
    maximum=float(np.max(np.linalg.norm(hits-poses[:,:3],axis=1)))
    minimum=max(.05,nominal);maximum=max(minimum,maximum)
    cap=min(.350,float(s["paint_speed"]))
    backend=get_backend(mode);began=time.monotonic()
    normals=None
    if ray_normal_hypothesis:
        # Archive has no true CAD normals. This explicitly tests only the
        # numerical manifold objective under the archived nozzle-axis hypothesis.
        normals=-Rotation.from_quat(poses[:,3:]).as_matrix()[:,:,2]
        normals[gaps]=0.
    proposals=optimize(model,poses,hits,gaps,clock,velocity,corridor,limits,
        np.asarray(m["initial_joints"]),minimum,maximum,job["approved_tilt_deg"],cap,
        budget=budget,backend=backend,max_proposals=12,surface_normals=normals)
    summary=dict(status="NOT_CERTIFIED",profile="CURRENT_I5_SIMULATION" if current else "ARCHIVED",
        original_rows=len(rows),physical_rows=int((~gaps).sum()),virtual_connector_rows=int(gaps.sum()),
        window_s=float(clock[-1]),proposals=len(proposals),backend=backend.name,gpu_batches=backend.gpu_calls,
        cpu_batches=backend.cpu_calls,CAD_mesh_present=False,live_collision_checked=False,
        surface_normals="RAY_AXIS_HYPOTHESIS_ONLY" if ray_normal_hypothesis else "NOT_AVAILABLE")
    for proposal in proposals:
        if not proposal.ratio<=1.01:continue
        for subdivisions in (2,3,4):
            try:t,indices=guide_clock(proposal,subdivisions)
            except (ValueError,PlanRejected):continue
            q=proposal.curve(t)
            fk=[model.fk(j) for j in q];p=np.asarray([f[0] for f in fk]);rot=np.asarray([f[1] for f in fk])
            relative=p-t[:,None]*velocity
            source=np.clip(np.searchsorted(proposal.clock,t,side="right")-1,0,len(gaps)-1)
            gap=gaps[source]|gaps[np.minimum(source+1,len(gaps)-1)];gap[indices]=gaps
            target=np.column_stack([np.interp(t,proposal.clock,hits[:,i]) for i in range(3)])
            d=np.clip(np.sum((target-relative)*rot[:,:,2],axis=1),minimum,maximum);d[gap]=minimum
            hit=relative+d[:,None]*rot[:,:,2]
            rr=[dict(nozzle_point_product=(p-b)@R,surface_point_product=(h-b)@R,
                quaternion_product_xyzw=Rotation.from_matrix(R.T@a).as_quat(),
                surface_point_source="SIDE_SPRAY_ON_CONNECTOR" if g else "PICKED_SURFACE",
                _atx_side_gap_connector=bool(g),_atx_side_source_group=1)
                for p,h,a,g in zip(relative,hit,rot,gap)]
            result=certify(model,rr,transform,t,q,velocity,corridor,limits,s["nominal_mm"],
                job["approved_tilt_deg"],cap,lambda:None)
            if result["status"]=="NUMERICAL_PAINT_PASS_ONLY":
                summary.update(status="VIRTUAL_WITNESS_NUMERICAL_PASS",
                    dynamic_hull_ratio=result["ratio"],original_target_ray_miss_mm=proposal.aim_mm,
                    added_guides=len(t)-len(indices),dense_samples=result["samples"],
                    peak_original_chord_speed_mm_s=proposal.chord_speed*1000.,
                    max_axis_change_deg=proposal.axis_deg,elapsed_s=time.monotonic()-began)
                return summary
    if proposals:
        summary.update(best_proposed_hull_ratio=proposals[0].ratio,
                       best_proposed_ray_miss_mm=proposals[0].aim_mm)
    summary["elapsed_s"]=time.monotonic()-began
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--budget",type=float,default=45.)
    parser.add_argument("--backend",choices=("auto","cpu","gpu"),default="auto")
    parser.add_argument("--current-i5-profile",action="store_true")
    parser.add_argument("--ray-normal-hypothesis",action="store_true",
                        help="Numerical experiment only: archive axes are not real CAD normals")
    args=parser.parse_args()
    print(json.dumps(replay(args.archive,args.budget,args.backend,args.current_i5_profile,
                            args.ray_normal_hypothesis),indent=2,allow_nan=False))


if __name__=="__main__":main()
