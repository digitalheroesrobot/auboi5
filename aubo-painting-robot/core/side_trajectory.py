"""F5 sampled Cartesian preview. No controller commands or execution approval."""
import numpy as np
from core.side_coverage import accepted
from scipy.spatial.transform import Rotation, Slerp


def trajectory(vertical,cycle,conveyor,frame,stop):
    items=cycle.get("schedule",[])
    if not items:
        raise ValueError(cycle["status"])
    rows=vertical["rows"]
    lo=rows[0]["left"]-rows[0]["xmax"]
    begin,end=items[0]["start_s"],items[-1]["end_s"]
    a,b=cycle["reference_s"]
    if not (0<=begin<end<=b+1e-8 and a<=begin):
        raise ValueError("Side trajectory outside connected reach window")
    times=[]
    coords=[]
    rotations=[]
    links=[]
    origin=Rotation.from_matrix(vertical["base_rotation"])
    rates=None
    if cycle.get("turn_strength",0)>0:
        from core.side_speed import endpoint_rates,stroke_clock,tangent
        rates=endpoint_rates(cycle,cycle["turn_strength"])
    for i,item in enumerate(items):
        stop()
        r=item["section"] if "section" in item else rows[item["row"]]
        t=item["start_s"]
        dt=r["seconds"]
        if dt<=0 or abs(item["end_s"]-t-dt)>1e-8:
            raise ValueError("Inconsistent stroke clock")
        rot=origin*Rotation.from_quat(r["quat"])
        if not np.allclose(rot.apply([0,0,1]),r["axis"],atol=1e-6):
            raise ValueError("Spray axis mismatch")
        z0,z1=(r["low"],r["high"]) if item["up"] else (r["high"],r["low"])
        start=np.array([item.get("offset_x",cycle["world_x0"]-lo),r["y"],z0])
        if times:
            gap=t-times[-1][-1]
            if gap<0 or abs(gap-item["transfer_s"])>1e-8:
                raise ValueError("Inconsistent transfer clock")
            prev=Rotation.from_quat(rotations[-1][-1])
            if gap>1e-9:
                u=np.linspace(0.,1.,max(3,int(np.ceil(gap/.01))+1))[1:]
                blend=u**3*(10-15*u+6*u*u)
                if cycle.get("adaptive_links") and (rates is None or i in cycle.get("original_links",())):
                    # Keep finite, observable travel even near long rest-to-rest turns.
                    # Recheck dynamics after blending in a small cubic component.
                    blend=.97*blend+.03*u**2*(3-2*u)
                times.append(times[-1][-1]+gap*u)
                coords.append(coords[-1][-1]+blend[:,None]*(start-coords[-1][-1]))
                if rates is not None:
                    previous=items[i-1]
                    last=previous["section"]
                    vz=(last["high"]-last["low"])/last["seconds"]*(1 if previous["up"] else -1)
                    coords[-1][:,2]+=gap*(rates[i-1,1]*vz*tangent(u)
                                          -rates[i,0]*(z1-z0)/dt*tangent(1-u))
                turns=Rotation.from_quat([prev.as_quat(),rot.as_quat()])
                rotations.append(Slerp([0.,1.],turns)(blend.clip(0,1)).as_quat())
                links.append(np.ones(len(u),bool))
            elif np.linalg.norm(coords[-1][-1]-start)>1e-6 or (prev.inv()*rot).magnitude()>1e-6:
                raise ValueError("Discontinuous zero-time transfer")
        # Include every sampling instant used by the timed ray test.
        count=max(8,int(np.ceil((abs(z1-z0)*np.pi/2+cycle["relative_speed"]*dt)/5.)))
        if rates is None:
            count*=max(1,int(np.ceil(dt/(count*.01))))
            u=np.linspace(0.,1.,count+1)
            fraction=(1-np.cos(np.pi*u))/2
        else:
            u,fraction=stroke_clock(count,dt,*rates[i])
        if times:u,fraction=u[1:],fraction[1:]
        times.append(t+dt*u)
        coords.append(np.column_stack((np.full_like(u,start[0]),np.full_like(u,r["y"]),z0+(z1-z0)*fraction)))
        rotations.append(np.tile(rot.as_quat(),(len(u),1)))
        links.append(np.zeros(len(u),bool))
    t=np.concatenate(times)
    world=np.vstack(coords)
    world[:,0]+=lo+(conveyor-cycle["relative_speed"])*t
    q=np.vstack(rotations)
    q[1:]*=np.cumprod(np.where(np.sum(q[1:]*q[:-1],axis=1)<0,-1,1))[:,None]
    if not np.isfinite(np.c_[t,world,q]).all() or np.any(np.diff(t)<=0):
        raise ValueError("Invalid preview samples")
    display=world.copy()
    display[:,0]+=1000*frame[0,3]-(lo+conveyor*t)
    return dict(executable=False,met=bool(accepted(cycle["percent"])),time_s=t,world_mm=world,
                display_mm=display,world_quat_xyzw=q,origin_x_mm=lo+conveyor*t,
                transfer=np.concatenate(links),spray_on=np.ones(len(t),bool))
