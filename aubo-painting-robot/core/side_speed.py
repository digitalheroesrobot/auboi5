"""Bounded simulation refinement of one already validated product-locked side pass."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from Trajectory_Search import demand, ranked, spline_bounds
from core.side_motion import RESERVE_RAD
from core.side_reschedule import rebuild
from core.side_trajectory import trajectory


def knots(plan):
    return np.array([(i["start_s"],i["end_s"]) for i in plan["schedule"]]).ravel()


def phase_load(path,plan,q,limits,maximum):
    """Local time multipliers from the limiting joint and Cartesian segment."""
    t=np.asarray(path["time_s"])
    edges=np.searchsorted(t,knots(plan)-1e-8)
    if edges[-1]!=len(t)-1 or np.any(np.diff(edges)<=0):
        raise ValueError("Expected distinct stroke and transfer boundaries")
    joint=demand(t,q,limits)
    tcp=np.maximum.reduce([np.linalg.norm(np.diff(path[k],axis=0),axis=1)
                           for k in ("world_mm","display_mm")])/np.diff(t)/maximum
    return np.array([max(joint[i:j+1].max(),tcp[i:j].max()) for i,j in zip(edges,edges[1:])])


def tangent(u):
    # Unit initial velocity, zero final velocity, zero accelerations at both ends.
    return u*(1-u)**3*(1+3*u)


def stroke_clock(count,seconds,k0,k1):
    """Retain every F5 cosine witness while changing the speed law."""
    witness=(1-np.cos(np.pi*np.arange(count+1)/count))/2
    lo=np.zeros_like(witness)
    hi=np.ones_like(witness)
    for _ in range(44):
        u=(lo+hi)/2
        value=u**3*(10-15*u+6*u*u)+k0*tangent(u)-k1*tangent(1-u)
        lo,hi=np.where(value<witness,u,lo),np.where(value<witness,hi,u)
    edges=(lo+hi)/2
    edges[0],edges[-1]=0.,1.
    n=np.maximum(1,np.ceil(np.diff(edges)*seconds/.01).astype(int))
    start=np.repeat(edges[:-1],n)
    fraction=(np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n))/np.repeat(n,n)
    u=np.r_[start+fraction*np.repeat(np.diff(edges),n),1.]
    return u,u**3*(10-15*u+6*u*u)+k0*tangent(u)-k1*tangent(1-u)


def endpoint_rates(plan,strength):
    rows=plan["schedule"]
    rates=np.zeros((len(rows),2))
    for i,item in enumerate(rows):
        r=item["section"]
        velocity=(r["high"]-r["low"])/r["seconds"]
        for j,gap in enumerate((item["transfer_s"],rows[i+1]["transfer_s"] if i+1<len(rows) else 0.)):
            if i+j not in plan.get("original_links",()) and gap>0 and velocity>0:
                # Bound tangent excursions even for a long link next to a short sweep.
                rates[i,j]=min(strength,6./(gap*velocity))
    return rates


def wrist_frames(quat,t,amount):
    """Remove part of the accumulated spin about the instantaneous nozzle axis."""
    turns=Rotation.from_quat(quat)
    local=(turns[:-1].inv()*turns[1:]).as_rotvec()
    spin=np.r_[0.,np.cumsum(local[:,2])]
    correction=-amount*(spin-spin[0])
    correction=(np.pi/2)*np.tanh(correction/(np.pi/2))
    return (turns*Rotation.from_rotvec(np.column_stack((np.zeros((len(t),2)),correction)))).as_quat()


def proposal(vertical,plan,path,frame,speed,factors,strength,roll,stop):
    centre=knots(plan)[[0,-1]].mean()
    trial=rebuild(plan,centre,factors)
    if trial is None:return None
    trial.update(turn_strength=strength,spin_reduction=roll,order_change="speed refinement")
    candidate=trajectory(vertical,trial,speed,frame,stop)
    # Transfer orientation follows the original clock, including any previously
    # validated free roll. Reject a changed spray direction at any stroke.
    t=candidate["time_s"]
    old=np.asarray(path["time_s"])
    mapped=np.interp(t,knots(trial),knots(plan)).clip(old[0],old[-1])
    reference=Slerp(old,Rotation.from_quat(path["world_quat_xyzw"]))(mapped)
    q=wrist_frames(reference.as_quat(),t,roll)
    axis=Rotation.from_quat(q).as_matrix()[:,:,2]
    stroke=~candidate["transfer"]
    nominal=Rotation.from_quat(candidate["world_quat_xyzw"]).as_matrix()[:,:,2]
    if not np.allclose(axis[stroke],nominal[stroke],atol=1e-6,rtol=0):
        return None
    candidate.update(world_quat_xyzw=q,rescheduled=True)
    return trial,candidate


def travel(q):
    return float(np.abs(np.diff(q[:,3:6],axis=0)).sum())


def checked_turns(vertical,plan,path,frame,speed,factors,strength,roll,stop,surface):
    from core.side_validation import clearance
    pair=proposal(vertical,plan,path,frame,speed,factors,strength,roll,stop)
    if pair is None:return None
    trial,candidate=pair
    clearance(candidate,frame,surface,stop)
    if candidate["met"]:return pair
    bad=candidate["too_close"]|candidate["too_far"]|candidate["bad_spray"]
    if not strength or np.any(bad & ~candidate["transfer"]):return None
    # A transfer ends at the start of the next spray stroke, numbered from 1.
    ends=knots(trial)[::2]
    blocked=np.unique(np.searchsorted(ends,candidate["time_s"][bad]-1e-9))
    fallback=dict(plan,original_links=sorted(set(plan.get("original_links",()))|set(blocked.tolist())))
    pair=proposal(vertical,fallback,path,frame,speed,factors,strength,roll,stop)
    if pair is not None:
        clearance(pair[1],frame,surface,stop)
        if pair[1]["met"]:return pair
    return None


def refinements(vertical,plan,path,report,frame,speed,base,model,limits,maximum,stop,progress,surface,*,quick=False):
    """Rank bounded trials, then leave full collision and replay checks to F6."""
    if plan.get("relative_speed")!=0 or not plan.get("schedule"):return
    if any("section" not in x or "offset_x" not in x for x in plan["schedule"]):return
    joints=np.asarray(report["joints_rad"])
    maximum=min(float(maximum),float(vertical["max_speed"]),350.)
    load=phase_load(path,plan,joints,limits,maximum)
    durations=np.diff(knots(plan))
    candidates=[]
    baseline_travel=travel(joints)
    settings=((.70,.45,.65),(.80,.3,.3),(.88,.2,0.),(.93,.12,.15),(.9,0.,0.))
    for floor,strength,roll in (((.88,.2,0.),) if quick else settings):
        factors=np.clip(load*1.06,floor,1.)
        for _ in range(3):
            stop()
            if durations@factors>=plan["seconds"]-.001:break
            pair=checked_turns(vertical,plan,path,frame,speed,factors,strength,roll,stop,surface)
            if pair is None:break
            trial,candidate=pair
            t=candidate["time_s"]
            xyz=(candidate["world_mm"]/1000-base[:3,3])@base[:3,:3]
            target=base[:3,:3].T@Rotation.from_quat(candidate["world_quat_xyzw"]).as_matrix()
            edges=np.searchsorted(t,knots(trial)-1e-8)
            next_factors=None
            best=None
            for q,_ in ranked(model,xyz,target,t,limits,stop,edges=edges):
                ratio=phase_load(candidate,trial,q,limits,maximum)
                retry=factors*np.where(ratio>.99,ratio*1.04,1.)
                if next_factors is None or durations@retry<durations@next_factors:
                    next_factors=retry
                if ratio.max()>1.:continue
                _,bounds=spline_bounds(t,q,model,limits,RESERVE_RAD)
                if bounds["position_ok"] and bounds["dynamics_ok"]:
                    cost=travel(q)
                    if roll and cost>baseline_travel:continue
                    if best is None or cost<best:best=cost
            if best is not None:
                candidates.append((trial["seconds"],best,trial,candidate))
                break
            if next_factors is None or np.allclose(next_factors,factors):break
            factors=next_factors
    for seconds,wrist,trial,candidate in sorted(candidates,key=lambda x:x[:2]):
        stop()
        progress(f"[F6] Rechecking {seconds:.3f} s · estimated wrist travel {np.rad2deg(wrist):.1f}°")
        yield trial,candidate

def improve(result,options,check,stop,progress):
    """Keep the verified baseline intact until a shorter replay passes all stages."""
    baseline=result["cycle"]["seconds"]
    wrist=travel(np.asarray(result["six"]["joints_rad"]))
    history=result["six"]["schedule_history"]
    for trial,candidate in options:
        stop()
        if trial["seconds"]>=baseline or not candidate["met"]:continue
        report=check(candidate)
        history.append(dict(schedule=1+history[-1]["schedule"],seconds=float(trial["seconds"]),
                            strokes=len(trial["schedule"]),order="speed refinement",
                            roll=trial.get("roll_offset_deg"),branch_retimed=True,
                            branches=report.get("branch_history",[]),passed=report["passed"]))
        if not report["passed"] or "_at4" not in report:continue
        actual=travel(np.asarray(report["joints_rad"]))
        if trial["spin_reduction"] and actual>wrist+1e-8:continue
        stop()
        trial.update(baseline_seconds=float(baseline),wrist_travel_deg=float(np.rad2deg(actual)),
                     baseline_wrist_deg=float(np.rad2deg(wrist)))
        report["schedule_history"]=history
        result.update(cycle=trial,trajectory=candidate,six=report,at4=report.pop("_at4"),
                      shown_schedule=history[-1]["schedule"])
        progress(f"[F6] Verified side pass {baseline:.3f} → {trial['seconds']:.3f} s")
        return
    progress("[F6] Retained the validated original side pass")
