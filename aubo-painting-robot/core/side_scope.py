"""F stages 1–6-9. Simulation only."""
import numpy as np
from core.side_coverage import MIN_PERCENT, PREFERRED_PERCENT, accepted, inspection_masks

INSPECTION_ONLY=True
LOCKED="F AUTO SIDE is limited to Stage 1 through Stage 6-9. Preview only. Execution disabled."


def validation_rank(plan, candidate, six):
    """A failed attempt can improve diagnostics, never displace a validated pass."""
    valid = bool(accepted(plan["percent"]) and candidate["met"] and six["passed"]
                 and six["stages"].get("6-9") and "_at4" in six)
    return (valid, plan["percent"] if valid else 0., six["scene"]=="UNAVAILABLE",
            bool(six.get("at2_passed")), bool(six.get("at3_samples")), bool(six.get("continuous")),
            bool(candidate["met"]), plan["percent"])


def require_planning():
    if INSPECTION_ONLY:
        raise ValueError(LOCKED)


def analyse(vertices,faces,labels,allowed,selected,methods,profile,view,event,progress,
            budget=250000, *, product=None,robot_base=None,vertical_config=None,robot_name="robot1",side_seed=None):
    from core.fast_paint_coverage import _triangle_samples,VTKSurface
    from core.visible_side import CameraView
    v=np.asarray(vertices,float)
    f=np.asarray(faces,int)
    ids=[i for i in selected if methods.get(i) in ("visible_side","side_surface")]
    target=np.asarray(allowed,bool)&np.isin(labels,ids)
    if not target.any():raise ValueError("Select a Side Surface for F stage 1.")
    def stop():
        if event.is_set():raise RuntimeError("F stage 1 cancelled")
    stop()
    progress("[F 1] Sampling selected side surfaces")
    frame=np.eye(4) if product is None else np.asarray(product,float)
    if getattr(event, "atxx_path", None) is not None:
        from core.atxx_saved import validate_side
        return validate_side(event.atxx_path, v, f, profile, frame, robot_base, vertical_config,
                             robot_name, event, stop, progress)
    y_axis=frame[1,:3]
    projected=v@y_axis
    center_y=(projected.min()+projected.max())/2+1000.*frame[1,3]
    if robot_base is not None:
        # The robot stays on one world side regardless of viewport or zoom.
        dy=1000.*float(np.asarray(robot_base)[1,3])-center_y
        if abs(dy)<1e-6:
            dy=float(np.average((v[f[target]]@y_axis).mean(axis=1)))+1000.*frame[1,3]-center_y
        if abs(dy)<1e-6:raise ValueError("Robot and selection centred on World Y. Check robot placement.")
        view=dict(position_mm=v.mean(0),direction=-np.sign(dy)*y_axis,parallel=True,vertical=frame[2,:3])
    camera=CameraView(view,v,VTKSurface(v,f,profile,1.,solid_gun=True))
    p,fi,w,cross,areas=_triangle_samples(v,f,target,2.,event,budget,adaptive=True)
    normals=cross[fi]/(2*areas[fi,None])
    progress("[F 1] Checking visibility against the complete CAD model")
    visible=camera.mask(p,normals,stop)
    toward=-camera.direction if camera.parallel else camera.eye-p
    cosine=np.sum(normals*toward,axis=1)/np.maximum(np.linalg.norm(toward,axis=-1),1e-12)
    kind=np.where(~visible,0,np.where(cosine<.5,1,2))
    stop()
    result=dict(status="F_SIDE_SCOPE_ONLY",executable=False,points_mm=p,face_ids=fi,
                classes=kind,area_mm2=np.bincount(kind,weights=w,minlength=3),
                visible=visible,direction=camera.direction.copy())
    progress("[F 2] Checking World Y sight lines and nozzle distance intervals")
    direction=float(camera.direction@y_axis)
    if abs(direction)<.1:
        result["distance_error"]="Choose a visible side facing World +Y or −Y."
        return result
    sign=-np.sign(direction)
    outward=sign*y_axis
    eligible=visible & ((normals@outward)>=.5-1e-9)
    # A camera ray may see around a projection that blocks an axial spray.
    for j,i in enumerate(np.flatnonzero(eligible)):
        if j%128==0:stop()
        eligible[i]=camera.surface.clear_to_plane(p[i]+camera.ray_length*outward,p[i])
    stop()
    y=p@y_axis+1000.*frame[1,3]
    result.update(weights_mm2=w,eligible=eligible,side_sign=sign)
    if eligible.any():
        result["distance"]=distance_window(y[eligible],w[eligible],sign)
    else:
        result["distance_error"]="No visible samples pass the World Y sight line and 60° angle checks."
    rear=(sign*(y-center_y)<-1e-6)&((normals@outward)<-1e-6)
    result["multi"]=multi_plane(p,normals,y,w,sign,frame,camera.surface,stop,progress,rear,robot_base is None)
    result["auto"]=automatic_report(result["multi"],w)
    progress(f"[F 2] Automatic same-side coverage {result['auto']['percent']:.3f}%")
    if vertical_config is not None:
        if not result["auto"]["passed"]:
            result["vertical_error"]="Stage 2 below 70% of selection. Vertical screening paused."
        else:
            from core.side_vertical_screen import installed
            try:
                result["vertical"]=installed(result,frame,np.asarray(robot_base),*vertical_config,stop,progress)
            except (ValueError,ImportError,OSError,RuntimeError) as exc:
                stop()
                result["vertical_error"]=str(exc)
                progress("[F 3] Unavailable · "+str(exc))
    if "vertical" in result:
        if not accepted(result["vertical"]["percent"]):
            result["passage_error"]="Stage 3 below 70% of selection. Combination paused."
        else:
            from core.side_passage import passage
            try:
                result["excluded"]=result["auto"]["excluded"]
                result["passage"]=passage(result,v,f,frame,camera.surface,stop,progress)
                progress("[F 4] "+result["passage"]["status"])
                from core.side_cycle import cycle
                cone=float(profile.get("spray_cone_angle_deg",0))
                def fresh_plans():
                    first=cycle(result,v,f,frame,camera.surface,cone,stop,progress)
                    progress("[F 4] "+first["status"])
                    alternatives=first.pop("alternatives",[])
                    result.setdefault("cycle",first)
                    return [first,*alternatives]

                from core.side_reschedule import schedules,trial_count
                from core.f_search_progress import SearchProgress
                from core.side_validation import clearance,validate
                progress("[F 5] Sampling continuous world and conveyor-relative paths")
                try:
                    from core.side_replay import prepare
                    from core.aubo_preview import load_model
                    from core.aubo_workplace import saved_bases
                    from pathlib import Path
                    workspace=Path(__file__).resolve().parents[2]
                    base=np.asarray(robot_base)
                    speed=result["passage"]["speed_mm_s"]
                    previous=None
                    if side_seed is not None:
                        from core.side_seed import reassess
                        from zipfile import BadZipFile
                        try:
                            previous=reassess(side_seed,result,v,f,frame,camera.surface,
                                             float(profile["spray_cone_angle_deg"]),stop)
                        except (ValueError,TypeError,IndexError,KeyError,OSError,BadZipFile,OverflowError,AttributeError,EOFError) as exc:
                            progress(f"[F] Previous path skipped · {exc}")
                        else:
                            progress(f"[F] Previous path · current coverage {previous[0]['percent']:.4f}% · rechecking AT2–AT4")
                    # A rechecked preferred seed can finish without rebuilding every
                    # stroke combination. Resume the ordinary search on rejection.
                    lazy=previous is not None and (isinstance(side_seed,str) or
                                                   previous[0]["percent"]>=PREFERRED_PERCENT)
                    plans=[] if lazy else fresh_plans()
                    if previous is not None:
                        plans=[previous[0]]+[p for p in plans if p.get("schedule")]
                    meter=SearchProgress(progress,trial_count(result["vertical"],plans,speed))
                    goal=min(PREFERRED_PERCENT,max((p.get("percent",0) for p in plans),default=0.))
                    def proposals():
                        nonlocal goal
                        if lazy:
                            meter.begin("previous schedule")
                            yield previous
                            plans.extend(p for p in fresh_plans() if p.get("schedule"))
                            meter.total=trial_count(result["vertical"],plans,speed)
                            goal=min(PREFERRED_PERCENT,max(p.get("percent",0) for p in plans))
                        yield from schedules(result["vertical"],plans,speed,frame,base,workspace,
                                             stop,progress,meter,previous=previous,previous_checked=lazy)
                    options=proposals()
                    from itertools import chain
                    from core.side_recovery import CollisionRetries
                    retries=CollisionRetries()
                    options=chain(options,retries.candidates(result["vertical"],speed,frame,base,
                                                             workspace,stop,progress,camera.surface))
                    from core.side_roll_search import recover as recover_roll, placements
                    from core.side_fast import recover_local,automatic
                    if previous is None:
                        options=chain(automatic(result["vertical"],plans,speed,frame,base,workspace,
                                                vertical_config,camera.surface,stop,progress),options)
                    cad_queue=[]
                    tried_cad=set()
                    local_queue=[]
                    tried_local=set()
                    roll_queue=[]
                    tried_roll=set()
                    def with_roll_retries(original):
                        for trial in original:
                            yield trial
                            while cad_queue:
                                from core.side_seed import repair_contacts
                                plan,path,report=cad_queue.pop()
                                for repaired,payload in repair_contacts(plan,path,report,result,v,f,
                                                                      frame,camera.surface,cone,stop,progress):
                                    yield repaired,payload
                            while local_queue:
                                plan,path,report=local_queue.pop()
                                try:
                                    yield from recover_local(plan,path,speed,report,frame,base,workspace,
                                                             v,f,robot_name,event,stop,progress)
                                except (ValueError,RuntimeError,OSError,ImportError) as exc:
                                    stop()
                                    progress(f"[F6 local] Proposal unavailable · {exc}")
                            while roll_queue:
                                plan,path,report=roll_queue.pop()
                                try:
                                    for shifted,trial_path in placements(plan,path,speed):
                                        stop()
                                        progress(f"[F6] Wrist search at X {trial_path['origin_x_mm'][0]:.2f} mm")
                                        for proposal in recover_roll(trial_path,report,frame,base,workspace,v,f,
                                                                     robot_name,event,stop,progress):
                                            yield dict(shifted,contact_retry=True,order_change="MoveIt axial roll"),proposal
                                except (ValueError,RuntimeError,OSError,ImportError) as exc:
                                    stop()
                                    progress(f"[F6] Roll proposal unavailable · {exc}")
                    # Exhaust the original search first. A successful route must
                    # never be displaced by the more expensive IK recovery.
                    incomplete=[]
                    corridor_log=[]
                    def corridor_progress(message):
                        if message.startswith("[F6]"):
                            corridor_log.append(message[:500])
                        progress(message)
                    def last_resort():
                        if not incomplete or (best and best[0]):
                            return
                        from core.side_corridor import recover
                        seed=max(incomplete,key=lambda p:p["percent"])
                        try:
                            yield from recover(seed,result["vertical"],speed,frame,base,workspace,
                                               v,f,robot_name,event,stop,corridor_progress,vertical_config[2])
                        except (ValueError,RuntimeError,OSError,ImportError) as exc:
                            stop()
                            corridor_progress(f"[F6] Roll corridor unavailable · {exc}")
                    options=chain(with_roll_retries(options),last_resort())
                    history=[]
                    best=None
                    for index,(plan,candidate) in enumerate(options):
                        stop()
                        if not accepted(plan.get("percent",0)):
                            continue
                        if best and best[0] and plan["percent"] <= best[1]:
                            continue
                        if not meter.unique(candidate):continue
                        clearance(candidate,frame,camera.surface,stop)
                        progress(f"[F 6] Schedule {index+1}, {plan['seconds']:.3f} s")
                        def finish(report,path=candidate):
                            progress("[F AT4] Certifying the moving path and checking the RViz CSV / joints JSON")
                            spec,_=load_model(workspace)
                            return prepare(path,report,spec,robot_name,base,saved_bases(workspace),frame,
                                vertical_config[0],vertical_config[2],v,f,camera.surface,event,stop,progress)

                        six=validate(candidate,frame,base,camera.surface,profile,v,f,robot_name,
                                     event,stop,progress,motion=vertical_config[0],finalize=finish)
                        meter.cause=six.get("collision_cause")
                        retries.record(plan,candidate,six)
                        reason=six["scene"]
                        if (reason in ("INCOMPLETE_IK","BLOCKED_NO_CONTINUOUS_IK")
                                and plan.get("relative_speed")==0 and not plan.get("turn_strength")
                                and not plan.get("contact_retry") and candidate.get("met")
                                and 2<=len(plan.get("schedule",()))<=50
                                and all("section" in s and "offset_x" in s for s in plan["schedule"])):
                            incomplete.append(plan)
                        if (reason=="BLOCKED_BY_CAD" and plan.get("relative_speed")==0
                                and plan.get("order_change")!="CAD-clear stroke run" and len(tried_cad)<3
                                and np.any(six.get("gun_collision",()))):
                            token=tuple((r.get("row"),r.get("offset_x"),r["up"]) for r in plan["schedule"])
                            if token not in tried_cad:
                                tried_cad.add(token)
                                cad_queue.append((plan,candidate,six))
                        if (reason in ("COLLISION","BLOCKED_BY_SPLINE","INCOMPLETE_IK",
                                       "BLOCKED_NO_CONTINUOUS_IK","BLOCKED_BEFORE_AT3")
                                and not candidate.get("roll_search")
                                and reason not in tried_local and len(tried_local)<2):
                            tried_local.add(reason)
                            local_queue.append((plan,candidate,six))
                        if (six["scene"]=="COLLISION" and six.get("at2_passed")
                                and meter.cause in ("self","wall","peer","product")
                                and not candidate.get("roll_search") and candidate.get("rescheduled")
                                and len(tried_roll)<4):
                            key=(meter.cause,len(plan["schedule"]))
                            if key not in tried_roll:
                                tried_roll.add(key)
                                roll_queue.append((plan,candidate,six))
                        history.append(dict(schedule=index+1,seconds=float(plan["seconds"]),
                            coverage_percent=float(plan["percent"]),strokes=len(plan["schedule"]),roll=plan.get("roll_offset_deg"),
                            order=plan.get("order_change","original"),roll_family=candidate.get("roll_family"),
                            branch_retimed=plan.get("branch_retimed",False),
                            local_roll_deg=plan.get("local_roll_deg",0),
                            start_x_mm=float(candidate["origin_x_mm"][0]),
                            branches=six.get("branch_history",[]),passed=six["passed"]))
                        six["schedule_history"]=history
                        six["corridor_diagnostics"]=corridor_log
                        if candidate.get("roll_search") and corridor_log:
                            corridor_progress(f"[F6] {plan.get('order_change')} validation · {reason}")
                        score=validation_rank(plan,candidate,six)
                        valid=score[0]
                        if reason=="UNAVAILABLE":
                            progress("[F AT3] Validation unavailable · "+str(six.get("error",""))[-500:])
                            if best is not None and best[0]:
                                break
                        if best is not None and score<=best:
                            continue
                        best=score
                        result.update(trajectory=candidate,cycle=plan,six=six,shown_schedule=index+1)
                        result.pop("replay_error",None)
                        if "replay_error" in six:
                            result["replay_error"]=six["replay_error"]
                        if valid:
                            result["at4"]=six.pop("_at4")
                            if six.get("saved_side_joints") and (not candidate.get("auto_side") or "seed_schedule" in plan):
                                if plan["percent"] < goal:
                                    continue
                                progress("[F6] Side joints passed AT4 · keeping validated conveyor clock")
                                break
                            from core.side_speed import refinements,improve
                            from core.f6_retime import optimize
                            from D1_Vertical import limits
                            from Axial_IK import AxialIK
                            def check(path):
                                return validate(path,frame,base,camera.surface,profile,v,f,robot_name,
                                    event,stop,progress,motion=vertical_config[0],
                                    finalize=lambda r:finish(r,path))
                            def check_clock(path):
                                clearance(path,frame,camera.surface,stop)
                                return check(path) if path["met"] else None
                            try:
                                spec,_=load_model(workspace)
                                model=AxialIK(spec["urdf"],spec["base"],spec["tip"],spec["joints"])
                                bounds=limits(spec)
                                if plan.get("relative_speed")==0:
                                    trials=refinements(result["vertical"],plan,candidate,six,frame,speed,
                                        base,model,bounds,vertical_config[2],stop,progress,camera.surface)
                                    improve(result,trials,check,stop,progress)
                                optimize(result,frame,base,model,bounds,vertical_config[0],
                                         vertical_config[2],stop,progress,check_clock)
                            except (ValueError,RuntimeError,ImportError,OSError,KeyError) as exc:
                                stop()
                                progress(f"[F6] Keeping validated pass · {exc}")
                            if plan["percent"] >= goal:
                                break
                            progress(f"[F6] Retained validated {plan['percent']:.3f}% · searching for higher coverage")
                            continue
                        if reason=="UNAVAILABLE":
                            break
                except ValueError as exc:
                    result["trajectory_error"]=str(exc)
            except (ValueError,RuntimeError,ImportError) as exc:
                stop()
                result["passage_error"]=str(exc)
                progress("[F 4] Unavailable · "+str(exc))
    result.update(inspection_masks(result))
    return result


NEAR_MM=80.
FAR_MM=150.


def distance_window(y,weights,sign):
    """Closed intervals in signed world Y. Maximize area, then prefer closer."""
    depth=np.round(sign*np.asarray(y,float),9)
    w=np.asarray(weights,float)
    if (sign not in (-1,1) or depth.ndim!=1 or not len(depth) or depth.shape!=w.shape
            or not np.isfinite(depth).all() or not np.isfinite(w).all() or np.any(w<=0)):
        raise ValueError("Invalid distance samples")
    start=np.round(depth+NEAR_MM,9)
    end=np.round(depth+FAR_MM,9)
    low,high=start.max(),end.min()
    common=None
    if low<=high:
        common=tuple(sorted((sign*low,sign*high)))
        best=low
    else:
        # Add starts before removing ends at the same coordinate.
        x,idx=np.unique(np.r_[start,end],return_inverse=True)
        entering=np.bincount(idx[:len(w)],weights=w,minlength=len(x))
        leaving=np.bincount(idx[len(w):],weights=w,minlength=len(x))
        area=np.cumsum(entering-leaving)+leaving
        best=x[np.flatnonzero(area>=area.max()-w.sum()*1e-12)[0]]
    return dict(common=common,best_y_mm=float(sign*best),
                span=tuple(sorted((sign*start.min(),sign*end.max()))),
                missing_mm=max(0.,float(low-high)))


def clear_rays(surface,points,outward,stop,distance=FAR_MM):
    """Check the entire 150 mm approach segment against all CAD triangles."""
    hit=surface.locator.IntersectWithLine
    args=(surface.tol,surface.t,surface.hit,surface.pcoord,surface.sub,surface.cell)
    eps=4*surface.tol
    valid=np.empty(len(points),bool)
    for k in range(0,len(points),1024):
        stop()
        block=points[k:k+1024]
        for j,(origin,end) in enumerate(zip(block+distance*outward,block-eps*outward)):
            valid[k+j]=(not hit(origin,end,*args) or
                        float(surface.t)*(distance+eps)>=distance-eps)
    return valid


def normal_directions(normals,weights,sign):
    """Area-weighted directions for unresolved faces on the installed side."""
    if not len(normals):return []
    directions=np.array(normals,float,copy=True)
    directions[:,1]=sign*np.maximum(sign*directions[:,1],.10)
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    _,groups=np.unique(np.rint(directions*5),axis=0,return_inverse=True)
    groups=groups.ravel()
    area=np.bincount(groups,weights=weights)
    vectors=np.stack([np.bincount(groups,weights=weights*x) for x in directions.T],axis=1)
    result=[]
    for k in np.argsort(-area):
        if area[k]<=0:continue
        axis=vectors[k]/np.linalg.norm(vectors[k])
        if all(axis@prior<.985 for prior in result):result.append(axis)
        if len(result)==12:break
    return result


def multi_plane(points,normals,y,w,sign,frame,surface,stop,progress,rear,compare_reverse):
    """Count each sample once. Separate reverse directions from same-side reach."""
    total=float(w.sum())
    owner=np.full(len(w),-1,int)
    settings=[]
    rotation=frame[:3,:3]
    # Start with the axial direction, then progressively more oblique rings.
    same_area=0.
    # Exclude a rear sample only after all same-side directions fail even
    # at the shortest allowed distance. Keep unresolved front samples.
    excluded=rear.copy()
    for tilt,count in ((0,1),(40,8),(65,12),(80,16),(52,16),(85,24),(89,0),
                       (105,16),(120,24),(145,24)):
        if tilt>90 and not compare_reverse:break
        a=np.deg2rad(tilt)
        rays=[np.array([np.sin(a)*np.cos(b),sign*np.cos(a),np.sin(a)*np.sin(b)])
              for b in np.arange(count)*2*np.pi/count]
        if not count:
            unassigned=owner<0
            rays=normal_directions(normals[unassigned]@rotation.T,w[unassigned],sign)
        while rays:
            stop()
            pending=np.flatnonzero(owner<0)
            if w[pending].sum()<=(100-PREFERRED_PERCENT)/100*total and (tilt>90 or not excluded.any()):break
            # Estimate priority only. Every accepted sample gets an exact ray.
            sample=pending[::max(1,len(pending)//1024)]
            scores=(normals[sample]@rotation.T@np.asarray(rays).T>=.5-1e-9).T@w[sample]
            world=rays.pop(int(scores.argmax()))
            outward=world@rotation
            ids=pending[(normals[pending]@outward)>=.5-1e-9]
            if not len(ids):continue
            clear=clear_rays(surface,points[ids],outward,stop)
            if tilt<90:
                excluded[ids[clear]]=False
                blocked=ids[~clear & excluded[ids]]
                if len(blocked):
                    near=clear_rays(surface,points[blocked],outward,stop,NEAR_MM)
                    excluded[blocked[near]]=False
            ids=ids[clear]
            # A fixed Y plane provides a closed interval in axial distance.
            factor=abs(world[1])
            while len(ids):
                stop()
                origin=distance_window(y[ids]/factor,w[ids],np.sign(world[1]))["best_y_mm"]*factor
                gap=(origin-y[ids])/world[1]
                inside=(gap>=NEAR_MM-1e-6)&(gap<=FAR_MM+1e-6)
                if not inside.any():raise ValueError("Unstable nozzle interval")
                chosen=ids[inside]
                owner[chosen]=len(settings)
                settings.append(dict(y_mm=float(origin),spray=(-world).tolist(),reverse=tilt>90,
                                     area_mm2=float(w[chosen].sum())))
                ids=ids[~inside]
        area=float(w[owner>=0].sum())
        if tilt<90:same_area=area
        progress(f"[F 2] {len(settings)} plane/direction settings · {100*area/total:.3f}% selected area")
        if area>=PREFERRED_PERCENT/100*total and (tilt>90 or not excluded.any()):break
    return dict(owner=owner,excluded=excluded,settings=settings,area_mm2=area,percent=100*area/total,
                passed=bool(area>=MIN_PERCENT/100*total),same_percent=100*same_area/total,
                same_passed=bool(same_area>=MIN_PERCENT/100*total))


def automatic_report(multi,w):
    owner=multi["owner"]
    settings=multi["settings"]
    same=[i for i,s in enumerate(settings) if not s["reverse"]]
    covered=np.isin(owner,same)
    excluded=multi["excluded"]
    assert not np.any(covered & excluded)
    area=float(w.sum())
    reached=float(w[covered].sum())
    # Prefer the fixed, straight pass. If absent, use the largest gain.
    straight=[i for i in same if abs(settings[i]["spray"][1])>.999999]
    best=max(straight or same,key=lambda i:settings[i]["area_mm2"],default=None)
    return dict(covered=covered,excluded=excluded,area=area,reached=reached,
                percent=100*reached/area if area else 0.,passed=bool(area and accepted(100*reached/area)),
                primary=settings[best] if best is not None else None,
                settings=[settings[i] for i in same])
