#!/usr/bin/env python3
"""One planning-only AUBO session per host/domain, including child workers."""
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
from Joint_Dimensions import aubo_context


def stationary(root,context):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"aubo-painting-robot"))
    from core.trajectory_x_search import search
    from core.robot3_stationary import json_default
    request=json.loads((root/"request.json").read_text())
    settings=request["search_context"]
    with np.load(root/"mesh.npz",allow_pickle=False) as mesh:
        settings.update(vertices_m=mesh["vertices"],faces=mesh["faces"])
    for key in ("world_robot","world_product"):settings[key]=np.asarray(settings[key],float)
    class Stop:
        def is_set(self):return (root/"stop").exists()
    if request["kwargs"].get("robot_name")!=context["station"]:raise ValueError("Wrong AUBO station")
    from core.aubo_workplace import signature
    if signature(context["station"],settings["world_robot"],context["cell_bases"])!=context["workplace_sha256"]:
        raise ValueError("Station installation changed; rerun the analysis")
    result=search(request["records"],np.asarray(request["product_transform"],float),request["source_unit"],
                  Path(__file__).resolve().parent,search_context=settings,
                  progress_callback=lambda s:print(s,flush=True),stop_event=Stop(),**request["kwargs"])
    for group in result.get("groups",[]):
        if group.get("validated_job"):
            group["validated_job"]["plan"]["robot_model_sha256"]=context["sha256"]
            group["validated_job"]["plan"]["workplace_sha256"]=context["workplace_sha256"]
    (root/"result.json").write_text(json.dumps(result,default=json_default,allow_nan=False))


def main(stage,root):
    context=aubo_context()
    if context is None:raise RuntimeError("AUBO worker must use a verified isolated model")
    root=Path(root)
    # Same lock as ATX. Do not start separate concurrent station sessions
    # against one MoveIt scene. All child workers live inside this ownership.
    lockpath=Path(tempfile.gettempdir())/f"auboi5-atx-{os.getuid()}-85.lock"
    with lockpath.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another AUBO analysis owns the planning scene")
        from Aubo_Simulation import probe
        def stop():
            if (root/"stop").exists():raise RuntimeError("AUBO analysis cancelled")
        if stage not in ("stationary","at4","at5"):raise ValueError("Unknown AUBO analysis stage")
        probe(stop=stop)
        from Compute_Backend import get_backend
        backend=get_backend()  # Report the selected device before any stage dispatch.
        try:
            if stage=="stationary":stationary(root,context)
            elif stage=="at4":
                from AT4_Simulation import run
                run(root)
            elif stage=="at5":
                from AT5_Simulation import run
                run(root)
            else:raise ValueError("Unknown AUBO analysis stage")
        finally:
            scope="stationary parent (child analysis reports separately)" if stage=="stationary" else stage
            print(f"[COMPUTE] {scope}: active={backend.name}; GPU batches={backend.gpu_calls}; CPU batches={backend.cpu_calls}; {backend.reason}",flush=True)



if __name__=="__main__":
    try:main(sys.argv[1],sys.argv[2])
    except Exception as exc:
        print(f"[AUBO FAILED] {exc}",file=sys.stderr,flush=True)
        sys.exit(1)
