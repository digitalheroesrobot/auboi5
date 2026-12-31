"""Redistribute spray-on time in a shared moving workcell. Simulation only."""
from dataclasses import dataclass, replace
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from core.atxxx import ROBOTS
from core.atxxx_compensation import _station, _starts
from core import side_motion

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("transfer","flange","hole","large_opening","visible_side","rear_flange")


@dataclass(eq=False)
class Block:
    source: str
    index: int
    method: str
    patches: tuple
    x: np.ndarray
    points: np.ndarray
    quat: np.ndarray
    q: np.ndarray
    depth: float
    changed: bool = False
    locked: bool = False
    touchup: bool = False

    def part(self, sl):
        return replace(self, x=self.x[sl], points=self.points[sl], quat=self.quat[sl],
                       q=self.q[sl], changed=True)

    def seconds(self, speed):
        return float((self.x[-1]-self.x[0])/speed)


def _margin(q,model):
    return np.rad2deg(np.minimum(q-model.lower,model.upper-q).min(axis=0))


def _blocks(robot, station, z, speed):
    t,x,on,q=(z[k] for k in ("ml_time_s","ml_origin_x_mm","ml_interval_spray_on","ml_joints_rad"))
    if q.shape!=(len(t),6) or not np.isfinite(q).all():
        raise ValueError(f"{robot} · Missing joint history")
    starts=np.flatnonzero(on & ~np.r_[False,on[:-1]])
    ends=np.flatnonzero(~on & np.r_[False,on[:-1]])
    plan=json.loads(str(z["schedule_json"]))
    if not len(starts)==len(ends)==len(plan)==len(station["windows"])==len(z["pairs"]):
        raise ValueError(f"{robot} · Expected one continuous spray pass per AT4 group")
    blocks=[]
    for i,(a,b) in enumerate(zip(starts,ends)):
        sl=slice(a,b+1)
        method=plan[i]["method"]
        if (method!=z["pairs"][i][0] or not np.all(z["ml_method"][sl]==METHODS.index(method))
                or not np.allclose(x[[a,b]],station["windows"][i],atol=.01,rtol=0)):
            raise ValueError(f"{robot} · AT4 and replay paint intervals differ")
        depth=150. if method in ("visible_side","rear_flange") else station["profile"]["standoff_mm"]
        blocks.append(Block(robot,i,method,tuple(plan[i]["patches"]),x[sl],z["ml_product_mm"][sl],
                            z["ml_product_quat_xyzw"][sl],q[sl],float(plan[i].get("depth_mm",depth)),touchup=plan[i].get("touchup",False),
                            locked=bool(plan[i].get("unverified_openings") or
                                        not plan[i].get("coverage_verified",True))))
    measured=float(np.diff(t)[on[:-1]].sum())
    if abs(measured-sum(b.seconds(speed) for b in blocks))>.001:
        raise ValueError(f"{robot} · Conveyor and spray clocks differ")
    return blocks,measured


def _loads(bank,speed):
    return np.array([sum(b.seconds(speed) for b in bank[r]) for r in ROBOTS])


def _choices(bank,speed):
    loads=_loads(bank,speed)
    for i,donor in enumerate(ROBOTS):
        for j,receiver in enumerate(ROBOTS):
            diff=loads[i]-loads[j]
            if diff<=.1:
                continue
            for block in bank[donor]:
                if block.changed or block.locked:
                    continue
                cuts=[]
                if len(bank[donor])>1:
                    cuts.append((block,None))
                # Split only at recorded samples. The handoff knot belongs to
                # both pieces, but each original spray interval occurs once.
                for fraction in (.5,.25):
                    size=min(diff*fraction,block.seconds(speed)*.75)*speed
                    for edge in (0,-1):
                        goal=block.x[edge]+(size if edge==0 else -size)
                        k=int(np.argmin(abs(block.x-goal)))
                        if k<2 or k>=len(block.x)-2:
                            continue
                        left,right=block.part(slice(None,k+1)),block.part(slice(k,None))
                        cuts.append((left,right) if edge==0 else (right,left))
                seen=set()
                for piece,kept in cuts:
                    duration=piece.seconds(speed)
                    key=(piece.x[0],piece.x[-1])
                    if key in seen or duration<.05 or duration>=diff-1e-6:
                        continue
                    seen.add(key)
                    new=loads.copy()
                    new[i]-=duration
                    new[j]+=duration
                    if new.max()>loads.max()+1e-8 or np.var(new)>=np.var(loads)-1e-8:
                        continue
                    yield (new.max(),np.var(new),kept is not None),donor,receiver,block,piece,kept


def _world(block,station,x):
    frame=station["frame"]
    xyz=block.points@frame[:3,:3].T+1000*frame[:3,3]
    xyz[:,0]+=x-1000*frame[0,3]
    rotation=Rotation.from_matrix(frame[:3,:3])*Rotation.from_quat(block.quat)
    return xyz,rotation


def _screen(guard,bases,bank,owner,block,stop):
    # Preview only. The final check uses all rebuilt AT5 transfer splines.
    for k in np.unique(np.r_[np.arange(0,len(block.x),10),len(block.x)-1]):
        stop()
        x=block.x[k]
        if guard.wall.conflict(bases[owner],block.q[k]):
            return False
        own=guard.boxes(bases[owner],block.q[k])
        for robot,passes in bank.items():
            if robot==owner:
                continue
            for peer in passes:
                if peer.x[0]<=x<=peer.x[-1]:
                    from core.aubo_cell_collision import overlap
                    q=np.array([np.interp(x,peer.x,col) for col in peer.q.T])
                    boxes=guard.boxes(bases[robot],q)
                    if any(overlap(a,b) for a in own for b in boxes):
                        return False
    return True


def _transfer_possible(blocks,x,q,speed,vmax):
    previous=[b for b in blocks if b.x[-1]<x[0]]
    following=[b for b in blocks if b.x[0]>x[-1]]
    if len(previous)+len(following)!=len(blocks):
        return False
    if previous:
        b=max(previous,key=lambda b:b.x[-1])
        if np.any(abs(q[0]-b.q[-1])>vmax*(x[0]-b.x[-1])/speed):
            return False
    if following:
        b=min(following,key=lambda b:b.x[0])
        if np.any(abs(b.q[0]-q[-1])>vmax*(b.x[0]-x[-1])/speed):
            return False
    return True


def _place(piece,receiver,bank,stations,model,spec,guard,bases,stop,early=False):
    from Trajectory_Search import branches
    st=stations[receiver]
    motion=st["motion"]
    speed=motion["workspace_conveyor_speed_mm_s"]
    lo,hi=[1000*motion[f"workspace_x_{side}_m"] for side in ("min","max")]
    base=st["base"]
    windows=[(b.x[0],b.x[-1]) for b in bank[receiver]]
    duration=piece.seconds(speed)
    mean=np.linalg.norm(np.diff(piece.points,axis=0),axis=1).sum()/duration
    if mean>st["maximum"]+1e-5:
        return None
    vmax=np.array([spec["limits"][name]["max_velocity"] for name in spec["joints"]])
    preferred=piece.x[0]+1000*(base[0,3]-bases[piece.source][0,3])
    starts=list(_starts(windows,lo,hi,speed,duration))
    # Try preserving relative reach first when the two mounts are translated.
    for offset in (0.,-speed,speed,-2*speed,2*speed,-5*speed,5*speed):
        start=preferred+offset
        if lo<=start and start+speed*duration<=hi and all(
                start+speed*(duration+.5)<=a or start>=b+.5*speed for a,b in windows):
            starts.append(start)
    def penalty(start):
        gap=min(min(abs(start-b),abs(start+speed*duration-a)) for a,b in windows)/speed
        return abs(preferred-start)/speed+max(0.,2.-gap)*3
    best=None
    for start in sorted(set(starts),key=None if early else penalty):
        stop()
        x=start+(piece.x-piece.x[0])
        t=(x-lo)/speed
        world,rot=_world(piece,st,x)
        local=(world/1000-base[:3,3])@base[:3,:3]
        rotations=base[:3,:3].T@rot.as_matrix()
        for q in branches(model,local,rotations,stop):
            _,check=side_motion.bounds(t,q,model,spec)
            if not check["position_ok"] or not check["dynamics_ok"]:
                continue
            margin=float(min(check["margin_deg"]))
            if best and margin<=best[0]:
                continue
            # A joint cannot traverse even its net displacement faster than
            # its speed limit. AT5 subsequently validates the complete transfer.
            if not _transfer_possible(bank[receiver],x,q,speed,vmax):
                continue
            moved=replace(piece,x=x,q=q,changed=True)
            if _screen(guard,bases,bank,receiver,moved,stop):
                best=(margin,moved)
        if best and (early or best[0]>=10.):
            break
    return best


def _finish(bank):
    return max(b.x[-1] for passes in bank.values() for b in passes)


def distribute(bank, speed, place, stop, progress, early=False):
    moves=[]
    examined={r:0 for r in ROBOTS}
    feasible={r:0 for r in ROBOTS}
    for _ in range(3):
        options=[]
        for rank,donor,receiver,block,piece,kept in sorted(_choices(bank,speed),key=lambda c:c[0]):
            stop()
            if not early and options and rank[0]>options[0][0][0]+1e-6:
                break
            examined[receiver]+=1
            progress(f"{donor} → {receiver} · {piece.seconds(speed):.3f} s · checking reach and joint reserve")
            candidate={r:list(v) for r,v in bank.items()}
            candidate[donor].remove(block)
            if kept is not None:
                candidate[donor].append(kept)
            result=place(piece,receiver,candidate)
            if result is None:
                continue
            margin,moved=result
            feasible[receiver]+=1
            candidate[receiver].append(moved)
            for passes in candidate.values():
                passes.sort(key=lambda b:b.x[0])
            move=dict(donor=donor,receiver=receiver,method=block.method,patches=block.patches,
                      seconds=piece.seconds(speed),source_mm=piece.x[[0,-1]].tolist(),
                      destination_mm=moved.x[[0,-1]].tolist(),margin_deg=margin)
            if early:
                finish=_finish(candidate)
                if finish>_finish(bank)+1e-6:
                    continue
                rank=(finish,*rank)
            options.append(((*rank,-margin),candidate,move))
        if not options:
            break
        _,bank,move=min(options,key=lambda item:item[0])
        moves.append(move)
    return bank,moves,examined,feasible


def _track(passes,station,speed):
    order=sorted(passes,key=lambda b:b.x[0])
    x=np.concatenate([b.x for b in order])
    if np.any(np.diff(x)<=0):
        raise ValueError("Overlapping spray intervals")
    return dict(points=np.vstack([b.points for b in order]),
                axes=Rotation.from_quat(np.vstack([b.quat for b in order])).as_matrix()[:,:,2],
                on=np.concatenate([np.arange(len(b.x))<len(b.x)-1 for b in order]),
                time=(x-x[0])/speed,cone=station["cone"],segments=[],
                depth=np.concatenate([np.full(len(b.x),b.depth) for b in order]))


def _fill(bank,stations,runs,vertices,faces,scene,labels,bits,speed,spec,guard,bases,stop,progress):
    from scipy.spatial import cKDTree
    from core.atxxx_compensation import preview
    from core.atxxx import _replay
    index,normals,area,triangles,*_=scene
    planned={r:dict(stations[r],windows=[(b.x[0],b.x[-1]) for b in blocks],
                    tree=cKDTree(np.vstack([b.points for b in blocks]))) for r,blocks in bank.items()}
    vmax=np.array([spec["limits"][name]["max_velocity"] for name in spec["joints"]])
    def block(r,patch,tr):
        frame=Rotation.from_matrix(stations[r]["frame"][:3,:3])
        local=frame.inv()*Rotation.from_quat(tr["world_quat_xyzw"])
        return Block(r,-1,"visible_side",(patch,),tr["origin_x_mm"],tr["points"],local.as_quat(),
                     tr["joints_rad"],float(tr["depth"][0]),changed=True,touchup=True)
    def admit(r,patch,tr):
        b=block(r,patch,tr)
        return (_transfer_possible(bank[r],b.x,b.q,speed,vmax)
                and _screen(guard,bases,bank,r,b,stop))
    def commit(r,patch,tr):
        bank[r].append(block(r,patch,tr))
        bank[r].sort(key=lambda b:b.x[0])
    def evaluate(i,tr,dt):
        mask=np.zeros_like(bits)
        _replay(tr,dt,tr["depth"]+.25,i,scene,mask,None,None,stop,lambda _:None,None,1)
        return mask,None
    result=preview(vertices,faces,runs,triangles,labels,index.data,normals,area,bits.copy(),
                   None,evaluate,stop,progress,planned=planned,admit=admit,commit=commit)
    return len(result["passes"]),float(result["after_deficit"])


def plan(runs,vertices,faces,scene,bits,stop,progress,labels=None):
    from core.aubo_preview import load_model
    from core.aubo_cell_collision import CellGuard
    from auboi5_painting_moveit.tcp import model_identity
    from Axial_IK import AxialIK
    from core.atxxx import _replay
    spec,mesh=load_model(ROOT)
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    guard=CellGuard(spec,mesh)
    stations={}
    bank={}
    before={}
    spans={}
    margins={}
    sources={}
    for robot in ROBOTS:
        track,_,_,profile=runs[robot]
        z=track["_station"]
        st=stations[robot]=_station(track,profile,vertices,faces)
        sources[robot]=z
        ref=stations["robot1"]
        if (st["identity"]!=model_identity(spec) or st["motion"]["workspace_conveyor_speed_mm_s"]!=ref["motion"]["workspace_conveyor_speed_mm_s"]
                or not np.allclose(st["frame"][:3,:3],ref["frame"][:3,:3],atol=1e-7,rtol=0)
                or not np.allclose(st["frame"][1:3,3],ref["frame"][1:3,3],atol=1e-7,rtol=0)
                or profile!=ref["profile"]):
            raise ValueError(f"{robot} · Check model, conveyor, product pose and spray profile")
        speed=float(st["motion"]["workspace_conveyor_speed_mm_s"])
        bank[robot],before[robot]=_blocks(robot,st,z,speed)
        spans[robot]=float(np.ptp(z["ml_time_s"]))
        margins[robot]=_margin(z["ml_joints_rad"],model).tolist()
    bases={r:s["base"] for r,s in stations.items()}
    early=labels is not None
    original_end=float(_finish(bank))
    original={r:list(v) for r,v in bank.items()}
    def place(piece,receiver,candidate):
        return _place(piece,receiver,candidate,stations,model,spec,guard,bases,stop,early)
    bank,moves,examined,feasible=distribute(bank,speed,place,stop,progress,early)
    after=dict(zip(ROBOTS,_loads(bank,speed).tolist()))
    if not np.isclose(sum(before.values()),sum(after.values()),atol=.001,rtol=0):
        raise ValueError("Lost spray duration")
    added=0
    if early and np.any(bits==0):
        def fill(candidate):
            count,missed=_fill(candidate,stations,runs,vertices,faces,scene,labels,bits,
                               speed,spec,guard,bases,stop,progress)
            return (missed,_finish(candidate),np.ptp(_loads(candidate,speed))),count
        rank,added=fill(bank)
        # A balanced assignment can consume the only reachable slot for a gap.
        if moves and (rank[0]>0 or rank[1]>original_end):
            progress("Checking remaining windows on the original assignment")
            other,count=fill(original)
            if other<rank:
                bank,moves,added=original,[],count
        after=dict(zip(ROBOTS,_loads(bank,speed).tolist()))
    projected_span={r:float((bank[r][-1].x[-1]-bank[r][0].x[0])/speed) for r in ROBOTS}
    report=dict(added_passes=added,original_end_mm=original_end,projected_end_mm=float(_finish(bank)),
                before=before,after=after,moves=moves,examined=examined,feasible=feasible,
                original_elapsed_s=spans,projected_elapsed_s=projected_span,
                recorded_margins_deg=margins,speed_mm_s=speed)
    result=dict(report=report,bank=bank,stations=stations,sources=sources,before_bits=bits.copy())
    if moves or added:
        projected=np.zeros_like(bits)
        for i,r in enumerate(ROBOTS):
            tr=_track(bank[r],stations[r],speed)
            d=np.diff(tr["time"])*tr["on"][:-1]
            _replay(tr,(np.r_[d,0.]+np.r_[0.,d])/2,tr["depth"]+.25,i,scene,projected,
                    None,None,stop,progress,None,1)
            runs[r]=(tr,*runs[r][1:])
        if np.any((bits!=0)&(projected==0)) or (not added and not np.array_equal(bits!=0,projected!=0)):
            raise ValueError("Reassignment changed the sampled spray footprint")
        bits[:]=projected
    return result


def _validate(block,robot,station,source,vertices,faces,cancel,stop,progress):
    from core.atxx_saved import validate_side
    st=station
    motion=st["motion"]
    t=(block.x-1000*motion["workspace_x_min_m"])/motion["workspace_conveyor_speed_mm_s"]
    world,rotation=_world(block,st,block.x)
    frame=st["frame"]
    path=dict(display_mm=block.points@frame[:3,:3].T+1000*frame[:3,3],time_s=t,
              world_mm=world,world_quat_xyzw=rotation.as_quat(),origin_x_mm=block.x,
              spray_on=np.ones(len(t),bool),met=True,rescheduled=True,executable=False,
              _side_joints=block.q)
    if block.touchup and block.depth<80:
        path["flange_standoff_mm"]=block.depth
    ownership=(source["labels"],source["assigned"],block.patches)
    config=motion,st["rate"],st["maximum"]
    result=validate_side(path,vertices,faces,st["profile"],frame,st["base"],config,
                         robot,cancel,stop,progress,kind=block.method,ownership=ownership)
    if not result["six"]["passed"]:
        raise ValueError(f"{robot} · Reassigned painting group failed AT2–AT4")
    return result["at4"]["_export_payload"][:2]


def _station_replay(job,r,vertices,faces,folder,out,cancel,stop,progress):
    from core.atxxx_merge import _original_groups,_pair,_local_track
    from core.trajectory_5 import run_at5
    from core.integrated_f6 import replay
    st=job["stations"][r]
    motion,frame,base=st["motion"],st["frame"],st["base"]
    speed=job["report"]["speed_mm_s"]
    original=_original_groups(folder,job["sources"][r],speed,r)
    blocks=job["bank"][r]
    paths=[]
    for i,b in enumerate(blocks):
        stop()
        if b.changed:
            progress(f"{r} · AT2–AT4 · {b.method} {i+1}/{len(blocks)}")
            pair=_validate(b,r,st,job["sources"][b.source],vertices,faces,cancel,stop,progress)
            paths.append(_pair(folder/f"new_{i}.csv",*pair))
        else:
            paths.append(original[b.index])
    if len(paths)>1:
        progress(f"{r} · AT5 · Rebuilding spray-off transfers")
        settings=dict(conveyor=speed/1000,current_x=float(frame[0,3]),axis=base[0,:3].tolist(),
                      x_min=float(motion["workspace_x_min_m"]),x_max=float(motion["workspace_x_max_m"]))
        result=run_at5(paths,vertices*.001,faces,np.linalg.inv(base)@frame,settings,
                       ROOT/"reachability",robot_name=r,stop_event=cancel,progress_callback=progress)
        if result["painting_live_limit_failures"] or result["transfer_live_limit_failures"]:
            raise ValueError(f"{r} · AT5 dynamics failed")
        payload=result["csv"],result["joints"]
    else:
        payload=paths[0].read_bytes(),paths[0].with_suffix(".csv.joints.json").read_bytes()
    final=_pair(out/(r+".csv"),*payload)
    ctx=dict(bases={r:base},product=frame,vertical_config=(motion,st["rate"],st["maximum"]))
    track=replay(ctx,r,final)
    if [g.paint for g in track.groups]!=[True,False]*(len(paths)-1)+[True]:
        raise ValueError(f"{r} · Unexpected spray/transfer sequence")
    local=[]
    for g,b in zip(track.groups[::2],blocks):
        if not np.allclose(g.world_x[[0,-1]]*1000,b.x[[0,-1]],atol=.01,rtol=0):
            raise ValueError(f"{r} · Conveyor window changed during validation")
        local.append(_local_track(g,base,frame,st["cone"],b.depth))
    from core.atxxx_archive import write_station
    write_station(job,r,vertices,faces,paths,final,track)
    return track,local


def check_cell(tracks,bases,guard,stop,progress):
    from core.aubo_cell_collision import synchronized_samples
    from core.aubo_replay import clock
    origin,duration,speed=clock(tracks.values())
    starts={r:tracks[r].groups[0].joints[0] for r in ROBOTS}
    count=0
    for t,joints in synchronized_samples(tracks,starts,origin,duration,speed,max_samples=300000):
        stop()
        if count%200==0:
            progress(f"Robot collision check · {t:.2f} / {duration:.2f} s")
        why=guard.conflict(bases,joints)
        if why:
            raise ValueError(f"Cell conflict at X {origin+t*speed:.5f} m · {why}")
        count+=1
    return dict(samples=count,conveyor_s=duration,origin_m=origin,
                scope="Sampled arm/tool envelopes, endpoint holds and AT5 transfers. No approach or departure.")


def exit_margin(track,motion):
    speed=motion["workspace_conveyor_speed_mm_s"]/1000
    gap=motion["workspace_x_max_m"]-track.end
    if (not np.isfinite([track.start,track.end,track.speed,gap,speed]).all() or speed<=0
            or abs(track.speed-speed)>1e-8 or track.start<motion["workspace_x_min_m"]-1e-8
            or gap < -1e-8 or track.end<=track.start):
        raise ValueError("Replay exceeds conveyor window or clock differs")
    return float(max(0.,gap)/speed)


def publish(data,vertices,faces,parent,cancel,progress):
    from core.aubo_motion import enabled
    from core.aubo_preview import load_model
    from core.aubo_cell_collision import CellGuard
    from core.aubo_workplace import saved_bases
    from core.atxxx_merge import _coverage
    if not enabled():
        raise ValueError("Validation requires AUBO simulation mode")
    job=data["balance"]

    def stop():
        if cancel.is_set():
            raise RuntimeError("Validation cancelled")
    stop()
    bases=saved_bases(ROOT)
    for r in ROBOTS:
        if not np.allclose(bases[r],job["stations"][r]["base"],atol=1e-9,rtol=0):
            raise ValueError(f"{r} · Installation changed since ATXX")
    dest=Path(parent)/("ATXXX_balance_"+uuid4().hex[:12])
    with TemporaryDirectory(dir=parent,prefix=".balance-") as tmp:
        out=Path(tmp)/"result"
        out.mkdir()
        final,local={},{}
        report=dict(job["report"],executable=False,warnings=data["warnings"])
        for r in ROBOTS:
            folder=Path(tmp)/r
            folder.mkdir()
            final[r],local[r]=_station_replay(job,r,vertices,faces,folder,out,cancel,stop,progress)
        spec,mesh=load_model(ROOT)
        report["cell"]=check_cell(final,bases,CellGuard(spec,mesh),stop,progress)
        from core.aubo_preview import joint_bounds
        low,high=np.array(joint_bounds(spec)).T
        report["replay_sample_reserve_deg"]={}
        for r,tr in final.items():
            q=np.vstack([g.joints for g in tr.groups])
            report["replay_sample_reserve_deg"][r]=np.rad2deg(np.minimum(q-low,high-q).min(axis=0)).tolist()
        report["elapsed_s"]={r:(tr.end-tr.start)/tr.speed for r,tr in final.items()}
        inputs=dict(data,compensation=dict(params=None,sources={
            r:(None,job["stations"][r]["profile"]) for r in ROBOTS}))
        report["coverage"]=_coverage(inputs,vertices,faces,local,out,stop,progress)
        with np.load(out/"combined_coverage.npz",allow_pickle=False) as z:
            if np.any((job["before_bits"]!=0)&(z["bits"]==0)):
                raise ValueError("Newly missed CAD samples after validation. No export.")
            missing=int(np.count_nonzero(z["bits"]==0))
        total=float(data["area"].sum())
        stats=report["coverage"]
        stats.update(missed_samples=missing,covered_percent=100*(1-stats["missed_mm2"]/total),
                     target_mm2=total,original_missed_mm2=float(data["area"][job["before_bits"]==0].sum()))
        report["status"]="partial" if missing else ("unverified" if data["warnings"] else "sampled_complete")
        report["exit_margin_s"]={r:exit_margin(tr,job["stations"][r]["motion"]) for r,tr in final.items()}
        report["finish_mm"]=1000*max(tr.end for tr in final.values())
        dest=dest.with_name(dest.name+"_"+report["status"])
        (out/"simulation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        stop()
        out.rename(dest)
    return dest
