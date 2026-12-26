"""MoveGroup geometric path retiming for display-only replay approaches."""
import math
import numpy as np
from core.aubo_replay import STATIONS

def approach_path(nodes,start,goal,limits):
    """Exact goal, conservative stop-to-stop quintics along planned segments."""
    q=np.asarray(nodes,float)
    start=np.asarray(start,float);goal=np.asarray(goal,float)
    if start.shape!=(6,) or goal.shape!=(6,) or not np.isfinite([start,goal]).all():
        raise ValueError("Invalid approach endpoints")
    if q.ndim!=2 or q.shape[1:]!=(6,) or len(q)<1 or not np.isfinite(q).all():
        raise ValueError("Invalid MoveGroup joint path")
    if np.max(np.abs(q[0]-start))>1e-5 or np.max(np.abs(q[-1]-goal))>1e-5:
        raise ValueError("MoveGroup approach endpoint mismatch")
    q=np.vstack((start,q,goal))
    keep=[q[0]]
    for point in q[1:]:
        if np.max(np.abs(point-keep[-1]))>1e-10:keep.append(point)
    if len(keep)==1:return dict(times=[0.],joints=[goal.tolist()])
    keep[-1]=goal
    q=np.asarray(keep)
    velocity=np.array([d["max_velocity"] for d in limits],float)*.5
    acceleration=np.array([d["max_acceleration"] for d in limits],float)*.5
    if not np.isfinite(velocity).all() or not np.isfinite(acceleration).all() or min(velocity)<=0 or min(acceleration)<=0:
        raise ValueError("Invalid verified approach limits")
    delta=np.abs(np.diff(q,axis=0))
    dt=np.maximum(.04,np.maximum(np.max(1.875*delta/velocity,axis=1),
                                 np.sqrt(np.max(5.774*delta/acceleration,axis=1))))
    return dict(times=np.r_[0.,np.cumsum(dt)].tolist(),joints=q.tolist())

def sample_approach(plan,t):
    times=np.asarray(plan["times"],float);q=np.asarray(plan["joints"],float)
    if len(times)==1 or t>=times[-1]:return q[-1].copy()
    i=max(0,int(np.searchsorted(times,t,side="right")-1))
    u=max(0.,(t-times[i])/(times[i+1]-times[i]))
    blend=u**3*(10+u*(-15+6*u))
    return q[i]+blend*(q[i+1]-q[i])

def collision_samples(plan):
    times=np.asarray(plan["times"]);q=np.asarray(plan["joints"])
    chunks=[];count=1
    for i,dt in enumerate(np.diff(times)):
        n=max(1,math.ceil(float(dt)/.01),
              math.ceil(1.875*float(np.max(np.abs(q[i+1]-q[i])))/math.radians(.25)))
        count+=n
        if count>30000:raise ValueError("Approach collision sample budget exceeded")
        u=np.arange(n)/n
        blend=u**3*(10+u*(-15+6*u))
        chunks.append(q[i]+blend[:,None]*(q[i+1]-q[i]))
    return np.vstack((*chunks,q[-1:]))

class ApproachSchedule:
    """Serial, synchronized pre-roll; conveyor stays stationary until completion."""
    def __init__(self,plans,starts):
        self.plans=plans
        self.starts={s:np.asarray(starts[s],float) for s in STATIONS}
        for s,plan in plans.items():
            times=np.asarray(plan["times"],float);q=np.asarray(plan["joints"],float)
            if (s not in STATIONS or times.ndim!=1 or len(times)<1 or q.shape!=(len(times),6)
                    or not np.isfinite(times).all() or not np.isfinite(q).all()
                    or times[0]!=0. or np.any(np.diff(times)<=0.)
                    or not np.allclose(q[0],self.starts[s],atol=1e-9,rtol=0)):
                raise ValueError("Invalid MoveGroup approach schedule")
        self.duration=sum(float(plans[s]["times"][-1]) for s in STATIONS if s in plans)
    def sample(self,t):
        result={s:q.copy() for s,q in self.starts.items()}
        offset=0.
        for s in STATIONS:
            if s not in self.plans:continue
            plan=self.plans[s];duration=float(plan["times"][-1])
            if t>=offset:result[s]=sample_approach(plan,t-offset)
            offset+=duration
        return result
