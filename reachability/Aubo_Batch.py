"""F6 simulation only. Batch exact whole-robot checks in the live MoveGroup."""
import os
import numpy as np

SERVICE="/auboi5/check_batch"
SIZE=128


def connect(scene,stage="F AT3"):
    def serial(reason):
        print(f"[{stage}] Serial MoveIt checks · {reason}",flush=True)
        return None

    if os.environ.get(f"AUBO_{stage}_SERIAL" if stage in ("AT4","AT5") else "AUBO_AT3_SERIAL")=="1":
        return serial("explicit serial mode")
    try:
        from auboi5_collision_batch.srv import CheckBatch
    except ImportError:
        return serial("batch interface unavailable")
    client=scene.node.create_client(CheckBatch,SERVICE)
    if not client.wait_for_service(timeout_sec=1.):
        return serial("batch capability unavailable")
    def call(q,offsets):
        # Reject duplicates or a batch service offered by a different node.
        owners=[(name,ns) for name,ns in scene.node.get_node_names_and_namespaces()
                if any(s==SERVICE for s,_ in scene.node.get_service_names_and_types_by_node(name,ns))]
        if owners!=[("move_group","/")]:
            raise RuntimeError("Unverified MoveGroup batch provider")
        req=CheckBatch.Request()
        req.product_id=scene.id
        req.joints=list(scene.model["joints"])
        req.positions=q.ravel().tolist()
        req.offsets=offsets.ravel().tolist()
        req.components=scene.components()
        reply=scene.call(client,req)
        if reply.error:
            raise RuntimeError("MoveIt collision batch failed: "+reply.error)
        scene.verify_snapshot(reply.snapshot)
        return reply.valid,reply.workers
    return call


def check_path(scene,robot,frame,q,x,stop,*,early=False):
    inv=np.linalg.inv(robot)
    blocked=[]
    compare=os.environ.get("AUBO_AT3_COMPARE")=="1"
    def place(i):
        pose=frame.copy()
        pose[0,3]=x[i]/1000.
        scene.place(inv@pose)

    print(f"[F AT3] Parallel MoveIt · {len(q)} samples · batches of {SIZE}",flush=True)
    for start in range(0,len(q),SIZE):
        stop()
        end=min(len(q),start+SIZE)
        place(start)
        first=scene.valid(q[start])
        # Displacements from this batch's exact live placement, never cumulative.
        offsets=((x[start:end]-x[start])/1000.)[:,None]*inv[:3,0]
        flags,workers=scene.f_batch(q[start:end],offsets)
        stop()
        flags=np.asarray(flags)
        if (flags.shape!=(end-start,) or flags.dtype.kind not in "iu"
                or not np.isin(flags,[0,1]).all() or not 1<=workers<=min(4,end-start)):
            raise RuntimeError("Incomplete or malformed MoveIt collision batch")
        # Check both endpoints using the existing independently placed live service.
        if bool(flags[0])!=first:
            raise RuntimeError(f"Batch/serial MoveIt disagreement at sample {start+1}")
        for i in range(start+1 if compare else max(start+1,end-1),end):
            stop()
            place(i)
            if bool(flags[i-start])!=scene.valid(q[i]):
                raise RuntimeError(f"Batch/serial MoveIt disagreement at sample {i+1}")
        for i in range(start,end):
            stop()
            if not scene.waypoint_wall_clear(q[i]) or not flags[i-start]:
                blocked.append(i)
        if early and blocked:
            break
        print(f"[F AT3 · 6-2] MoveIt {end}/{len(q)} · {workers} workers",flush=True)
    scene.verify()
    return dict(executable=False,joint_names=scene.model["joints"],blocked=blocked,checked=end)


def check_at4(points,axis,service,serial,stop,*,stage="AT4"):
    """AT4 positions are absolute conveyor metres, axis is in robot base."""
    stop()
    first=serial(*points[0])  # places and verifies the live reference mesh
    x=np.asarray([p for p,_ in points],float)
    q=np.asarray([j for _,j in points],float)
    offsets=(x-x[0])[:,None]*np.asarray(axis,float)
    flags,workers=service(q,offsets)
    stop()
    flags=np.asarray(flags)
    if (flags.shape!=(len(points),) or flags.dtype.kind not in "iu"
            or not np.isin(flags,[0,1]).all() or not 1<=workers<=min(4,len(points))):
        raise RuntimeError(f"Incomplete or malformed {stage} MoveIt batch")
    compare=os.environ.get(f"AUBO_{stage}_COMPARE")=="1"
    for i,(position,joints) in enumerate(points):
        if compare or i in (0,len(points)-1):
            stop()
            reference=first if i==0 else serial(position,joints)
            if bool(flags[i])!=reference:
                raise RuntimeError(f"{stage} batch/serial MoveIt disagreement at X={position:.9f}m")
    return flags


def check_station(scene, service, q, stop):
    """All joint candidates see the same product pose; no conveyor displacement."""
    stop()
    if q.ndim != 2 or q.shape[1] != 6 or not 0 < len(q) <= SIZE or not np.isfinite(q).all():
        raise ValueError("Invalid F6 station batch")
    if service is None or len(q) <= 2:
        flags = []
        for row in q:
            stop()
            flags.append(scene.valid(row))
        return flags
    first = scene.valid(q[0])
    stop()
    flags, workers = service(q, np.zeros((len(q), 3)))
    stop()
    flags = np.asarray(flags)
    if (flags.shape != (len(q),) or flags.dtype.kind not in "iu"
            or not np.isin(flags, [0,1]).all() or type(workers) is not int
            or not 1 <= workers <= min(4,len(q))):
        raise RuntimeError("Incomplete or malformed F6 MoveIt batch")
    compare = os.environ.get("AUBO_AT3_COMPARE") == "1"
    for i in (range(len(q)) if compare else (0,len(q)-1)):
        stop()
        if bool(flags[i]) != (first if i == 0 else scene.valid(q[i])):
            raise RuntimeError(f"F6 batch/serial MoveIt disagreement at candidate {i+1}")
    return flags
