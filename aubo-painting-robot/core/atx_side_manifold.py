"""CAD-in-the-loop projection for the six-axis moving side surface optimizer.

Original coverage targets are immutable; projected guards are optimization
hints, never new coverage claims or substitutes for independent validation.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from core.atx_side_fixed_baseline import target_covered


def projected_guards(dynamics,part,proposal,failures,transform,stop):
    """Find actual CAD-checked nearby poses at the rejected exact arrival times.

    Include inserted guide times as well as source times. At physical source
    times preserve BOTH the original target and the previously checked center
    ray target. No synthetic gap can replace a physical target.
    """
    refs=part["fixed_baseline_source_points"]
    points=part["connected_points"]
    search=dynamics.search
    rotation=transform[:3,:3];translation=transform[:3,3]
    velocity=dynamics.axis*dynamics.conveyor
    times=[];positions=[];axes=[]
    # Bounded, distributed feedback rather than spending the whole budget
    # on a single endpoint. Time and shape remain continuous.
    if len(failures)>48:
        failures=[failures[i] for i in np.unique(np.linspace(0,len(failures)-1,48).astype(int))]
    for t,pos,orientation,j,gap in failures:
        stop()
        if j is None:
            a=int(np.clip(np.searchsorted(proposal.clock,t)-1,0,len(points)-2))
            f=float(np.clip((t-proposal.clock[a])/(proposal.clock[a+1]-proposal.clock[a]),0.,1.))
            ref_pos=(1-f)*np.asarray(points[a]["nozzle_mm"])+f*np.asarray(points[a+1]["nozzle_mm"])
            ref_quat=Slerp([0.,1.],Rotation.from_quat([points[a]["quat_xyzw"],points[a+1]["quat_xyzw"]]))([f]).as_quat()[0]
        else:
            ref_pos=np.asarray(points[j]["nozzle_mm"])
            ref_quat=points[j]["quat_xyzw"]
        interp=Slerp([0.,1.],Rotation.from_quat([orientation,ref_quat]))
        valid=None
        for fraction in (.2,.4,.6,.8,1.):
            stop()
            q=interp([fraction]).as_quat()[0]
            origin=(1-fraction)*np.asarray(pos)+fraction*ref_pos
            axis=Rotation.from_quat(q).as_matrix()[:,2]
            # Prefer a little interior standoff when the real CAD allows it.
            # These are only trials; no clearance tolerance is reduced.
            for retreat in (1.5,0.,3.):
                p=origin-retreat*axis
                w=search.gap_witness(p,q) if gap else search.witness(p,q)
                if w is None:continue
                if not gap and j is not None and (
                    (not refs[j].get("connector_only") and not target_covered(refs[j],p,w,search,dynamics.profile,quat=q))
                    or not target_covered(points[j],p,w,search,dynamics.profile,quat=q)):
                    continue
                valid=(p,axis);break
            if valid is not None:break
        if valid is None:continue
        p,axis=valid
        times.append(t);positions.append(p@rotation.T/1000.+translation+t*velocity)
        axes.append(axis@rotation.T)
    if not times:return None
    return np.asarray(times),np.asarray(positions),np.asarray(axes)


def recovery_subsets(pools,by_id,stop,limit=10):
    """Largest-first contiguous strip subsets; never fabricate a skipped edge.

    Every candidate uses ORIGINAL guide fragments. A trim may cut a strip
    at an anchor, but cannot connect two disjoint pieces by deleting their
    intervening CAD rows. Full-window certification is required downstream.
    """
    unique={}
    def add(parts):
        stop()
        ids={k for p in parts for k in p["pose_ids"]}
        if len(ids)<2:return
        key=tuple(sorted(ids))
        if key in unique:return
        unique[key]=parts
    for pool in pools:
        if not pool:continue
        full={k for p in pool for k in p["pose_ids"]}
        n=len(pool)
        # Highest coverage candidates: contiguous windows or leave a strip out.
        if n>1:
            for i in range(n):add(pool[:i]+pool[i+1:])
            for count in sorted({max(1,n//2),max(1,n-2),1},reverse=True):
                for i in range(n-count+1):add(pool[i:i+count])
        # Retain the longest contiguous portion of a troublesome guide.
        for part in pool:
            stop()
            if part["standard_stroke_index"]<0 or "connected_points" in part:continue
            ids=part["pose_ids"]
            if len(ids)<3:continue
            for a,b in ((0,len(ids)-1),(1,len(ids)),(0,(len(ids)+1)//2),(len(ids)//2,len(ids))):
                sub=ids[a:b]
                if len(sub)<2:continue
                trimmed=dict(standard_stroke_index=part["standard_stroke_index"],
                             reverse=part.get("reverse",False),pose_ids=list(sub))
                add([trimmed])
                if n<=12:
                    revised=[trimmed if p is part else p for p in pool]
                    if {k for p in revised for k in p["pose_ids"]}<full:add(revised)
    # Preserve a few different sizes: the numerically easiest answer often
    # needs a whole turn removed, not just one endpoint.
    ranked=sorted(unique.items(),key=lambda x:(-len(x[0]),len(x[1]),x[0]))
    if len(ranked)<=limit:return [p for _,p in ranked]
    head=ranked[:max(1,limit-3)]
    head_keys={key for key,_ in head}
    single=[row for row in ranked if len(row[1])==1 and row[0] not in head_keys]
    tail=single[:3]
    # Try an independently paintable simple strip early, so a bounded
    # search doesn't spend all its time on high-coverage impossible turns.
    ordered=head[:1]+tail[:1]+head[1:]+tail[1:]
    return [p for _,p in ordered[:limit]]


def recover_subset(pools,by_id,all_ids,build,assess,stop,*,limit=10):
    """Find a *certified* partial. Numerical failure is never a usable route."""
    from core.atx_side_dynamics import passed,rank
    best=None
    try:
        for subset in recovery_subsets(pools,by_id,stop,limit):
            stop()
            ids={k for p in subset for k in p["pose_ids"]}
            if not ids<all_ids or (best is not None and len(ids)<len(set(best["pose_ids"]))):continue
            candidate=build(subset,ids)
            if candidate is None:continue
            if set(candidate["pose_ids"])!=ids:continue
            if not passed(candidate):assess(candidate)
            if not passed(candidate):continue
            if best is None or (-len(ids),rank(candidate))<(-len(set(best["pose_ids"])),rank(best)):
                best=candidate
    except TimeoutError:
        pass
    return best
