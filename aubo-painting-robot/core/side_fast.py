"""Bounded rigid adjustments for Side F6. Proposals always need AT2 through AT4."""
import numpy as np
from core.side_coverage import accepted
from scipy.spatial.transform import Rotation
from core.side_wall import sampled_gap, wall_cost, wall_screen


def offsets(plan,path,speed):
    t=np.asarray(path["time_s"])
    yield 0.
    if plan.get("relative_speed")!=0 or speed<=0 or "reference_s" not in plan:
        return
    lo,hi=plan["reference_s"]
    for dx in (-5.,5.,-20.,20.,-50.,50.):
        if lo<=t[0]+dx/speed and t[-1]+dx/speed<=hi:
            yield dx


def adjusted(plan,path,speed,dx,angle,label):
    dt=dx/speed if dx else 0.
    def shift(rows):
        return [dict(r,start_s=r["start_s"]+dt,end_s=r["end_s"]+dt) for r in rows]
    rows=shift(plan["schedule"])
    if "seed_schedule" in plan:
        plan=dict(plan,seed_schedule=shift(plan["seed_schedule"]))
    rotation=Rotation.from_quat(path["world_quat_xyzw"])*Rotation.from_euler("z",angle,degrees=True)
    return (dict(plan,schedule=rows,contact_retry=True,order_change="Local X / axial roll",
                 local_roll_deg=angle,local_shift_mm=dx),
            dict(path,time_s=np.asarray(path["time_s"])+dt,world_mm=np.asarray(path["world_mm"])+[dx,0,0],
                 origin_x_mm=np.asarray(path["origin_x_mm"])+dx,world_quat_xyzw=rotation.as_quat(),
                 rescheduled=True,roll_search=True,roll_family=int(label)))


def shortlist(model,bounds,plan,path,speed,base,stop,walls=None):
    from Trajectory_Search import branches,spline_bounds
    from core.side_motion import RESERVE_RAD
    from core.side_roll_search import families
    t=np.asarray(path["time_s"])
    frames=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
    rows=[]
    from core.f6_envelope import balanced_shift, burden
    shifts=list(offsets(plan,path,speed))
    if plan.get("relative_speed")==0 and speed>0 and "reference_s" in plan:
        lo,hi=plan["reference_s"]
        left,right=(lo-t[0])*speed,(hi-t[-1])*speed
        if left<right:
            centre=balanced_shift(path["world_mm"],base,model,left,right)
            for dx in (centre,(left+centre)/2,(right+centre)/2):
                if min(abs(dx-old) for old in shifts)>1.:
                    shifts.append(dx)
    for dx in shifts:
        xyz=((np.asarray(path["world_mm"])+[dx,0,0])/1000-base[:3,3])@base[:3,:3]
        for angle in ((-5,5,-15,15,-30,30,-60,60,-90,90,180) if not dx else (0,-10,10)):
            stop()
            target=frames@Rotation.from_euler("z",angle,degrees=True).as_matrix()
            for q in branches(model,xyz,target,stop):
                spline,check=spline_bounds(t,q,model,bounds,RESERVE_RAD)
                if not (check["position_ok"] and check["dynamics_ok"]):
                    continue
                gap=sampled_gap(walls,q,stop)
                if gap<=0:
                    continue
                peak=burden(check)+wall_cost(gap)
                travel=np.abs(np.diff(q[:,3:],axis=0)).sum()
                score=peak+.002*travel+.0002*abs(dx)+.0001*abs(angle)
                label=int(families(model,q[:1],stop)[0])
                rows.append((score,dx,angle,label,spline))
    # Keep different shoulder/elbow/wrist solutions in the probe batch.
    rows.sort(key=lambda row:row[0])
    counts={}
    chosen=[]
    for row in rows:
        label=row[3]
        if counts.get(label,0)<4:
            chosen.append(row)
            counts[label]=counts.get(label,0)+1
            if len(chosen)==16:
                break
    return chosen


def screen_rows(rows,path,report,screen):
    from core.side_roll_search import anchors
    t=np.asarray(path["time_s"])
    idx=anchors(path,report)
    times=np.unique(np.r_[t[idx],(t[idx]+t[np.minimum(idx+1,len(t)-1)])/2])
    x=np.interp(times,t,path["origin_x_mm"])
    positions=np.concatenate([x+row[1] for row in rows])
    states=np.vstack([row[4](times) for row in rows])
    order=np.argsort(positions,kind="stable")
    clear=np.empty(len(order),bool)
    clear[order]=screen(states[order],positions[order])
    return clear.reshape(len(rows),-1).all(axis=1)


def recover_local(plan,path,speed,report,frame,base,workspace,v,f,name,event,stop,progress):
    from core.aubo_preview import load_model
    from core.side_roll_search import make_screen
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    spec,mesh_path=load_model(workspace)
    walls=wall_screen(spec,mesh_path,base,progress)
    model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
    rows=shortlist(model,limits(spec),plan,path,speed,base,stop,walls)
    progress(f"[F6 local] {len(rows)} spline candidates retained for screening")
    if not rows:
        return
    if report.get("workplace_sha256"):
        screen=make_screen(spec,report,frame,base,workspace,v,f,name,event,stop,progress)
        passed=screen_rows(rows,path,report,screen)
        rows=[r for r,ok in zip(rows,passed) if ok]
    yield from ranked_paths(rows,plan,path,speed,stop,progress)


def ranked_paths(rows,plan,path,speed,stop,progress,*,limit=3):
    """Retain the physical joint solution that earned each TCP path its score."""
    seen=set()
    for _,dx,angle,label,curve in rows:
        stop()
        if (dx,angle) in seen:
            continue  # Full validation already tries other families on this clock.
        seen.add((dx,angle))
        trial,candidate=adjusted(plan,path,speed,dx,angle,label)
        candidate.pop("_atx_joints",None)
        candidate["auto_side"]=True
        candidate["_side_joints"]=curve(np.asarray(path["time_s"]))
        progress(f"[F6 local] X shift {dx:+.1f} mm · roll {angle:+}° · family {label} · checking AT2–AT4")
        yield trial,candidate
        if len(seen)>=limit:
            break


def compare_plans(vertical,plans,speed,frame,base,model,bounds,stop,progress,surface,walls):
    from core.side_initial import proposals, turn_path
    from core.side_reschedule import _search
    choices=[]
    seen=set()
    for cycle in plans:
        stop()
        if cycle.get("original_links") or "seed_schedule" in cycle:
            continue
        key=tuple((r["row"],r["offset_x"],r["up"],r["section"]["low"],r["section"]["high"],
                   r["section"]["seconds"],r["transfer_s"]) for r in cycle["schedule"])
        if key in seen:
            continue
        seen.add(key)
        number=len(seen)
        progress(f"[F6 initial] Plan {number} · {len(key)} strokes · screening orders and IK")
        rows=list(proposals(vertical,cycle,speed,frame,base,model,bounds,stop,None,
                            walls=walls,ranked=True))
        for rank,(cost,row) in enumerate(rows):
            choices.append((rank,cost,number,row))
        progress(f"[F6 initial] Plan {number} · {len(rows)} sparse proposals")
        if number>=8:
            break
    # Give each viable stroke set a chance before revisiting a different placement.
    accepted=0
    batch=[]
    checked={}
    for _,_,number,(plan,centre,roll,seed) in sorted(choices,key=lambda x:x[:2])[:10]:
        progress(f"[F6 initial] Plan {number} · {plan['order_change']} · centre {centre:.3f} s · roll {roll}°")
        # Product-locked CAD rays are identical across X shifts and axial rolls.
        # Only check finalists and never reuse their collision or AT4 verdicts.
        key=number,plan["order_change"]
        if surface is not None:
            if key not in checked:
                pair=turn_path(vertical,plan,speed,frame,surface,stop)
                checked[key]=pair[0] if pair else None
            plan=checked[key]
            if plan is None:
                continue
        plan=dict(plan,initial_order=plan["order_change"],initial_plan=number)
        best=None
        for strength,padding in ((0.,1.025),(.2,1.12)):
            stop()
            trial=dict(plan,turn_strength=strength)
            pair=next(_search(vertical,speed,frame,base,model,bounds,stop,progress,
                              trial,[centre],[roll],5,padding,seed=seed,retain_joints=True,
                              walls=walls),None)
            if pair is not None:
                gap=sampled_gap(walls,pair[1]["_side_joints"],stop)
                cost=pair[0]["seconds"]+wall_cost(gap)
                if gap>0 and (best is None or cost<best[0]):
                    best=cost,pair
        if best is not None:
            batch.append(best)
            accepted+=1
            # Compare actual clocks before spending a MoveIt call on the
            # sparse winner. Remaining plans stay lazy after the first pair.
            if len(batch)==2:
                for _,candidate in sorted(batch,key=lambda row:row[0]):
                    yield candidate
                batch.clear()
            if accepted>=5:
                break
    for _,candidate in batch:
        yield candidate


def early_sweeps(vertical,plans,speed,frame,base,model,bounds,stop,progress,surface=None,walls=None):
    """Compare independent plans before the original late-sweep fallback."""
    from core.side_reschedule import _orders,_search
    attempts=0
    eligible=[c for c in plans if c.get("relative_speed")==0 and accepted(c.get("percent",0))
              and speed>0 and c.get("schedule") and all("section" in r and "offset_x" in r
              for r in c["schedule"]) and np.ptp(c["reference_s"])>c["seconds"]]
    if "base_rotation" in vertical and vertical.get("rows") and speed<vertical["max_speed"]:
        yield from compare_plans(vertical,eligible,speed,frame,base,model,bounds,stop,progress,surface,walls)
    for cycle in eligible:
        lo,hi=cycle["reference_s"]
        slack=hi-lo-cycle["seconds"]
        for plan in _orders(cycle,vertical["max_speed"]-speed):
            if plan.get("order_change")!="rotate":
                continue
            # Moving the longest transfer outside the pass can leave more time
            # before Side for the preceding groups. Try two late placements.
            for fraction in (.90,.725):
                stop()
                centre=lo+cycle["seconds"]/2+fraction*slack
                attempts+=1
                pair=next(_search(vertical,speed,frame,base,model,bounds,stop,progress,
                                  plan,[centre],[200],5,1.12,retain_joints=True,walls=walls),None)
                if pair is not None:
                    yield pair
                if attempts>=12:
                    return


def first_candidates(vertical,plans,speed,frame,base,model,bounds,motion,maximum,surface,stop,progress,walls=None):
    """Construct a refined TCP trajectory, then select actual dense IK tracks."""
    from core.side_speed import refinements
    from core.f6_retime import proposals,update_cycle
    from Trajectory_Search import ranked,spline_bounds
    from core.side_motion import RESERVE_RAD
    sweeps=early_sweeps(vertical,plans,speed,frame,base,model,bounds,stop,progress,surface,walls)
    deferred=[]
    ordinary=0
    for plan,path in sweeps:
        if "initial_order" not in plan:
            ordinary+=1
            if ordinary>2:
                break
        q=path.pop("_side_joints")
        selected=q
        original_plan,original_path=plan,path
        report=dict(joints_rad=q)
        refined=next(refinements(vertical,plan,path,report,frame,speed,base,model,bounds,
                                 maximum,stop,progress,surface,quick=True),None)
        if refined is not None:
            plan,path=refined
            selected=None
            best_cost=np.inf
            xyz=(path["world_mm"]/1000-base[:3,3])@base[:3,:3]
            target=base[:3,:3].T@Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()
            for joints,_ in ranked(model,xyz,target,path["time_s"],bounds,stop):
                _,check=spline_bounds(path["time_s"],joints,model,bounds,RESERVE_RAD)
                if not (check["position_ok"] and check["dynamics_ok"]):
                    continue
                gap=sampled_gap(walls,joints,stop)
                if gap>0 and (selected is None or wall_cost(gap)<best_cost):
                    selected=joints
                    best_cost=wall_cost(gap)
                    if best_cost==0:
                        break
        if selected is None or sampled_gap(walls,selected,stop)<=0:
            plan,path,selected=original_plan,original_path,q
        baseline=None
        if selected is not None and (refined is not None or "initial_order" in plan):
            faster=next((item for item in proposals(path,dict(joints_rad=selected),frame,base,model,bounds,
                         motion,maximum,stop) if sampled_gap(walls,item["_atx_joints"],stop)>0),None)
            if faster is not None:
                baseline=plan,path,selected
                selected=faster.pop("_atx_joints")
                plan=update_cycle(plan,path["time_s"],faster["time_s"],selected,q)
                path=faster
        # Test the actual winning roll before paying for all local perturbations.
        if "initial_order" in plan and selected is not None:
            travel=float(np.rad2deg(np.abs(np.diff(selected[:,3:],axis=0)).sum()))
            gap=sampled_gap(walls,selected,stop)
            if walls is not None:
                progress(f"[F6 initial] Sampled wall/ceiling gap {1000*gap:.1f} mm")
            progress(f"[F6 initial] {plan['initial_order']} · {plan['seconds']:.3f} s · checking AT2–AT4")
            yield (dict(plan,order_change=plan["initial_order"],wrist_travel_deg=travel),
                   dict(path,auto_side=True,roll_search=True,_side_joints=selected))
            if baseline is not None:
                original,slower,joints=baseline
                yield (dict(original,order_change=original["initial_order"]),
                       dict(slower,auto_side=True,roll_search=True,_side_joints=joints))
        deferred.append((plan,path))
    for plan,path in deferred[:3]:
        rows=shortlist(model,bounds,plan,path,speed,base,stop,walls)
        progress(f"[F6 auto] {len(rows)} joint candidates · {plan['seconds']:.3f} s · checking best first")
        for trial,candidate in ranked_paths(rows,plan,path,speed,stop,progress):
            trial.update(contact_retry=False,order_change=plan.get("initial_order","rotate")+" and optimize",
                         wrist_travel_deg=float(np.rad2deg(np.abs(np.diff(candidate["_side_joints"][:,3:],axis=0)).sum())))
            yield trial,candidate


def automatic(vertical,plans,speed,frame,base,workspace,config,surface,stop,progress):
    from core.aubo_preview import load_model
    from Axial_IK import AxialIK
    from D1_Vertical import limits
    try:
        stop()
        progress("[F6 auto] Optimizing stroke order, timing and wrist posture")
        spec,mesh_path=load_model(workspace)
        walls=wall_screen(spec,mesh_path,base,progress)
        model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
        yield from first_candidates(vertical,plans,speed,frame,base,model,limits(spec),
                                    config[0],config[2],surface,stop,progress,walls)
    except (ValueError,RuntimeError,OSError,ImportError) as exc:
        stop()
        progress(f"[F6 auto] Continuing ordinary schedule search · {exc}")

