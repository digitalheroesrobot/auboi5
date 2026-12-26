"""Limit-checked geometric retiming for display-only MoveGroup approaches."""
import math
import numpy as np
from scipy.interpolate import CubicSpline, CubicHermiteSpline
from core.aubo_replay import STATIONS

# A tight goal region can defeat a sampling planner even when both endpoints
# are valid. Wider search goals are proposals only, not replay tolerances.
MOVEGROUP_TRIALS = (
    ("forward exact", False, 1e-5, False, 3, 5.),
    ("forward recovery", False, .002, True, 2, 4.),
    ("reverse exact", True, 1e-5, True, 2, 4.),
    ("reverse recovery", True, .002, True, 2, 4.),
    ("forward wider recovery", False, .005, True, 2, 4.),
    ("reverse wider recovery", True, .005, True, 2, 4.),
)


def restore_movegroup_path(nodes,start,goal,reverse=False,tolerance=1e-5):
    """Orient a static-scene proposal and restore the exact requested endpoints.

    A relaxed goal is joined to the exact joint goal, never used as the
    playback endpoint. The caller must retime and collision-check the entire
    resulting path (including the join) before accepting it.
    """
    q=np.asarray(nodes,float);start=np.asarray(start,float);goal=np.asarray(goal,float)
    if start.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([start,goal]).all():
        raise ValueError("Invalid approach endpoints")
    if q.ndim!=2 or q.shape[1:]!=(6,) or len(q)<1 or not np.isfinite(q).all():
        raise ValueError("Invalid MoveGroup joint path")
    if not np.isfinite(tolerance) or not 1e-5<=tolerance<=.005:
        raise ValueError("Invalid MoveGroup recovery tolerance")
    query_start,query_goal=(goal,start) if reverse else (start,goal)
    if np.max(np.abs(q[0]-query_start))>1e-5:
        raise ValueError("MoveGroup recovery start mismatch")
    gap=float(np.max(np.abs(q[-1]-query_goal)))
    if gap>tolerance+1e-9:
        raise ValueError("MoveGroup recovery goal outside search tolerance")
    if len(q)==1 and np.max(np.abs(query_start-query_goal))>1e-10:
        raise ValueError("MoveGroup returned no motion to distinct endpoints")
    q=q.copy();q[0]=query_start
    if gap>1e-5:
        q=np.vstack((q,query_goal))
    else:
        q[-1]=query_goal
    # Native timing only applies to the unreversed, unextended path.
    native_compatible=not reverse and gap<=1e-5
    return (q[::-1].copy() if reverse else q),native_compatible


def _nodes(nodes,start,goal):
    q=np.asarray(nodes,float);start=np.asarray(start,float);goal=np.asarray(goal,float)
    if start.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([start,goal]).all():
        raise ValueError("Invalid approach endpoints")
    if q.ndim!=2 or q.shape[1:]!=(6,) or len(q)<1 or not np.isfinite(q).all():
        raise ValueError("Invalid MoveGroup joint path")
    if np.max(np.abs(q[0]-start))>1e-5 or np.max(np.abs(q[-1]-goal))>1e-5:
        raise ValueError("MoveGroup approach endpoint mismatch")
    if len(q)==1 and np.max(np.abs(start-goal))>1e-10:
        raise ValueError("MoveGroup returned no motion to distinct endpoints")
    q=q.copy();q[0]=start;q[-1]=goal
    return q

def _limits(limits):
    # The model already contains the verified manufacturer 97% profile.
    v=np.array([d["max_velocity"] for d in limits],float)*.99
    a=np.array([d["max_acceleration"] for d in limits],float)*.99
    if v.shape!=(6,) or a.shape!=(6,) or not np.isfinite([v,a]).all() or min(v)<=0 or min(a)<=0:
        raise ValueError("Invalid verified approach limits")
    return v,a

def _unique(q):
    keep=[q[0]]
    for point in q[1:]:
        if np.max(np.abs(point-keep[-1]))>1e-10:keep.append(point)
    keep[-1]=q[-1]
    return np.asarray(keep)

def approach_path(nodes,start,goal,limits):
    """Conservative stop-to-stop fallback for paths that cannot be smoothed."""
    q=_unique(_nodes(nodes,start,goal))
    if len(q)==1:return dict(times=[0.],joints=q.tolist())
    v,a=_limits(limits)
    delta=np.abs(np.diff(q,axis=0))
    dt=np.maximum(.04,np.maximum(np.max(1.875*delta/v,axis=1),
                                 np.sqrt(np.max(5.774*delta/a,axis=1))))
    return dict(times=np.r_[0.,np.cumsum(dt)].tolist(),joints=q.tolist())

def smooth_approach(nodes,start,goal,limits,bounds,*,times=None,velocities=None):
    """Continuous velocity through MoveGroup knots; exact conservative cubic hulls.
    
    Prefer native MoveGroup timing/velocities if supplied. Otherwise use
    chord-length clamped interpolation. Uniform time dilation preserves the
    geometry and guarantees velocity/acceleration bounds on every segment.
    """
    q=_nodes(nodes,start,goal)
    v,a=_limits(limits);bounds=np.asarray(bounds,float)
    if times is None:
        q=_unique(q)
        if len(q)==1:return dict(times=[0.],joints=q.tolist())
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        # Inverse global smoothstep gives the end knots enough time to
        # accelerate/decelerate even with hundreds of dense planner samples.
        progress=arc/arc[-1]
        lo=np.zeros_like(progress);hi=np.ones_like(progress)
        for _ in range(50):
            mid=(lo+hi)*.5
            below=mid*mid*(3-2*mid)<progress
            lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
        t=(lo+hi)*.5;t[0]=0.;t[-1]=1.
        spline=CubicSpline(t,q,bc_type=((1,np.zeros(6)),(1,np.zeros(6))))
    else:
        t=np.asarray(times,float);vel=np.asarray(velocities,float).copy()
        if t.shape!=(len(q),) or vel.shape!=q.shape or not np.isfinite(t).all() or not np.isfinite(vel).all() or len(t)<2 or np.any(np.diff(t)<=0):
            raise ValueError("Invalid native MoveGroup timing")
        t=t-t[0];vel[0]=0.;vel[-1]=0.
        spline=CubicHermiteSpline(t,q,vel)
    dt=np.diff(t)
    d=spline(t,1)
    # Bernstein coefficients: derivative convex hulls hold over whole intervals.
    controls=np.stack((q[:-1],q[:-1]+d[:-1]*dt[:,None]/3,
                       q[1:]-d[1:]*dt[:,None]/3,q[1:]),axis=1)
    if not np.isfinite(controls).all() or np.any(controls<bounds[:,0]-1e-9) or np.any(controls>bounds[:,1]+1e-9):
        raise ValueError("Smooth approach joint position hull outside limits")
    dv=3*np.diff(controls,axis=1)/dt[:,None,None]
    da=2*np.diff(dv,axis=1)/dt[:,None,None]
    scale=max(float(np.max(np.abs(dv)/v)),math.sqrt(float(np.max(np.abs(da)/a))),.001)
    return dict(times=(t*scale).tolist(),joints=q.tolist(),controls=controls.tolist())

def _evaluate(q0,q1,u,controls=None):
    u=np.asarray(u)
    if controls is None:
        blend=u**3*(10+u*(-15+6*u))
        return q0+blend[...,None]*(q1-q0)
    w=1-u
    weights=np.stack((w**3,3*w*w*u,3*w*u*u,u**3),axis=-1)
    return weights@controls

def sample_approach(plan,t):
    times=np.asarray(plan["times"],float);q=np.asarray(plan["joints"],float)
    if len(times)==1 or t>=times[-1]:return q[-1].copy()
    if t<=0:return q[0].copy()
    i=max(0,int(np.searchsorted(times,t,side="right")-1))
    u=(t-times[i])/(times[i+1]-times[i])
    controls=np.asarray(plan["controls"][i]) if "controls" in plan else None
    return _evaluate(q[i],q[i+1],u,controls)

def collision_samples(plan):
    times=np.asarray(plan["times"]);q=np.asarray(plan["joints"])
    controls=np.asarray(plan["controls"]) if "controls" in plan else None
    chunks=[];count=1
    for i,dt in enumerate(np.diff(times)):
        c=controls[i] if controls is not None else None
        # Derivative hull, not just endpoint displacement: accounts for curves.
        span=3*float(np.max(np.abs(np.diff(c,axis=0)))) if c is not None else 1.875*float(np.max(np.abs(q[i+1]-q[i])))
        n=max(1,math.ceil(float(dt)/.01),math.ceil(span/math.radians(.25)))
        count+=n
        if count>30000:raise ValueError("Approach collision sample budget exceeded")
        chunks.append(_evaluate(q[i],q[i+1],np.arange(n)/n,c))
    return np.vstack((*chunks,q[-1:]))

class ApproachSchedule:
    """Serial, synchronized pre-roll; conveyor stays stationary until completion."""
    def __init__(self,plans,starts,order=None):
        self.plans=plans
        self.order=tuple(s for s in STATIONS if s in plans) if order is None else tuple(order)
        if len(self.order)!=len(plans) or set(self.order)!=set(plans):
            raise ValueError("Invalid certified serial approach order")
        self.starts={s:np.asarray(starts[s],float) for s in STATIONS}
        for s,plan in plans.items():
            times=np.asarray(plan["times"],float);q=np.asarray(plan["joints"],float)
            if (s not in STATIONS or times.ndim!=1 or len(times)<1 or q.shape!=(len(times),6)
                    or not np.isfinite(times).all() or not np.isfinite(q).all()
                    or times[0]!=0. or np.any(np.diff(times)<=0.)
                    or not np.allclose(q[0],self.starts[s],atol=1e-9,rtol=0)):
                raise ValueError("Invalid MoveGroup approach schedule")
            if "controls" in plan:
                c=np.asarray(plan["controls"],float)
                if (c.shape!=(len(times)-1,4,6) or not np.isfinite(c).all()
                        or not np.allclose(c[:,0],q[:-1],atol=1e-9,rtol=0)
                        or not np.allclose(c[:,-1],q[1:],atol=1e-9,rtol=0)):
                    raise ValueError("Invalid MoveGroup cubic controls")
        self.duration=sum(float(plans[s]["times"][-1]) for s in STATIONS if s in plans)
    def sample(self,t):
        result={s:q.copy() for s,q in self.starts.items()}
        offset=0.
        for s in self.order:
            plan=self.plans[s];duration=float(plan["times"][-1])
            if t>=offset:result[s]=sample_approach(plan,t-offset)
            offset+=duration
        return result


def approach_key(tracks,starts,origin):
    """Session-local cache identity; scene/model/settings never change in a replay session."""
    from core.aubo_cell_collision import track_digest
    return (float(origin),tuple((s,np.asarray(starts[s],dtype="<f8").tobytes()) for s in STATIONS),
            tuple((s,track_digest(tracks[s])) for s in STATIONS if s in tracks))


def accept_prepared_approach(result,request):
    """Reject stale, incomplete or mismatched approach results before caching."""
    if (result.get("request_id")!=request.get("request_id") or result.get("scope")!=request.get("scope")
            or result.get("approach_sampled_collision_passed") is not True):
        raise ValueError("Stale or incomplete MoveGroup approach result")
    plans=result["plans"]
    if set(plans)!=set(request["goals"]):raise ValueError("Incomplete MoveGroup approach result")
    schedule=ApproachSchedule(plans,request["starts"],result.get("order"))
    for s,goal in request["goals"].items():
        if not np.allclose(plans[s]["joints"][-1],goal,rtol=0,atol=1e-9):
            raise ValueError("MoveGroup approach endpoint mismatch")
    if request["scope"]=="combined" and result.get("combined_sampled_collision_passed") is not True:
        raise ValueError("Missing synchronized collision result")
    return schedule
