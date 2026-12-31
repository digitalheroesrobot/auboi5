"""Build a reusable station archive from the final replay and its AT4 inputs."""
import json

import numpy as np

from core.f6_groups import GROUP
from core.trajectory_dataset import station_fields


def write_station(job, robot, vertices, faces, paths, final, track):
    from core.atxxx import _load
    from core.atxxx_balance import _blocks
    st=job["stations"][robot]
    blocks=job["bank"][robot]
    groups=track.groups[::2]
    if not len(paths)==len(groups)==len(blocks):
        raise ValueError("Incomplete painting schedule")
    labels=job["sources"][robot]["labels"]
    mask=np.zeros(len(faces),bool)
    ctx=dict(vertices=vertices,faces=faces,labels=labels,product=st["frame"],
             bases={robot:st["base"]},profile=st["profile"],
             vertical_config=(st["motion"],st["rate"],st["maximum"]))
    csv=final.read_bytes()
    joints=final.with_suffix(".csv.joints.json").read_bytes()
    metadata=json.loads(joints)[0]
    data=dict(version=1,robot=robot,executable=False,vertices_mm=vertices,faces=faces,
              labels=labels,product=st["frame"],robot_base=st["base"],
              joint_names=metadata["joint_names"],transfer_checked=len(paths)>1,
              output_csv=np.frombuffer(csv,np.uint8),output_csv_joints_json=np.frombuffer(joints,np.uint8),
              time_s=np.concatenate([g.time for g in groups]),
              world_x_m=np.concatenate([g.world_x for g in groups]),
              tcp_xyz_quat_xyzw=np.vstack([np.c_[g.target_xyz,g.target_quat] for g in groups]),
              joints_rad=np.vstack([g.joints for g in groups]))
    plan,work,bank=[],{},{}
    speed=job["report"]["speed_mm_s"]
    for i,(path,b,g) in enumerate(zip(paths,blocks,groups)):
        source=job["sources"][b.source]
        if not np.array_equal(labels,source["labels"]):
            raise ValueError("Surface labels differ between stations")
        method="visible_side" if b.method=="rear_flange" else b.method
        key=f"balanced_{i+1}"
        item=dict(key=key,robot=robot,method=method,patches=list(b.patches),
                  group_id=GROUP[method],source_robot=b.source,start_mm=float(g.world_x[0]*1000),
                  end_mm=float(g.world_x[-1]*1000),seconds=float(np.ptp(g.time)),speed=speed,
                  depth_mm=float(b.depth),touchup=b.touchup)
        if b.locked:
            old=json.loads(str(source["schedule_json"]))[b.index]
            item.update(coverage_verified=False,unverified_openings=old.get("unverified_openings",[]))
        plan.append(item)
        bank.setdefault(method,[]).append(item)
        work.setdefault(method,([],{}))[0].extend(b.patches)
        selected=np.isin(labels,b.patches)
        mask |= selected if b.touchup else selected & source["assigned"]
        data[f"candidate_{key}_csv"]=np.frombuffer(path.read_bytes(),np.uint8)
        data[f"candidate_{key}_csv_joints_json"]=np.frombuffer(path.with_suffix(".csv.joints.json").read_bytes(),np.uint8)
    # Consecutive AT4 passes can share a method. Preserve independent windows.
    methods=[p["group_id"] for p in plan]
    ids=methods if len(set(methods))==len(paths) else list(range(1,len(paths)+1))
    def encode(value):
        return json.dumps(value,default=lambda a:np.asarray(a).tolist(),allow_nan=False)
    data.update(assigned=mask,group_id=np.repeat(ids,[len(g.time) for g in groups]),
                settings_json=encode({k:v for k,v in ctx.items() if k not in ("vertices","faces","labels")}),
                schedule_json=encode(plan),work_json=encode(work),candidates_json=encode(bank),
                failures_json="{}",group_summary_json="{}")
    transfers=None
    if len(paths)>1:
        transfers=dict(csv=csv,joints=joints)
        data.update(at5_csv=data["output_csv"],at5_joints_json=joints.decode(),at5_method_ids=np.array(methods))
    data.update(station_fields(ctx,robot,mask,work,data,plan=plan,transfers=transfers,metadata=metadata))
    data["ml_depth_mm"]=np.concatenate([np.full(len(g.time),blocks[i//2].depth if g.paint else 0.)
                                         for i,g in enumerate(track.groups)])
    path=final.with_suffix(".npz")
    np.savez_compressed(path,**data)
    name,run,_=_load(path,vertices,faces,balance=True)
    snapshot=run[0]["_station"]
    _blocks(robot,st | {"windows":[(b.x[0],b.x[-1]) for b in blocks]},snapshot,speed)
    if (name!=robot or not np.allclose(snapshot["ml_joints_rad"],np.vstack([g.joints for g in track.groups]),
                                       atol=1e-8,rtol=0)):
        raise ValueError(f"{robot} · Archive replay differs from final joints")
