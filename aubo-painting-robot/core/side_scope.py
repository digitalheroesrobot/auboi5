"""F stage 1. Sample selected side CAD only, without generating nozzle poses."""
import numpy as np

STAGE_ONE_ONLY=True
LOCKED="F AUTO SIDE is limited to Stage 1. Trajectory generation and validation are disabled."


def require_planning():
    if STAGE_ONE_ONLY:
        raise ValueError(LOCKED)


def analyse(vertices,faces,labels,allowed,selected,methods,profile,view,event,progress,
            budget=250000):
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
    camera=CameraView(view,v,VTKSurface(v,f,profile,1.,solid_gun=True))
    p,fi,w,cross,areas=_triangle_samples(v,f,target,2.,event,budget,adaptive=True)
    normals=cross[fi]/(2*areas[fi,None])
    progress("[F 1] Checking visibility against the complete CAD model")
    visible=camera.mask(p,normals,stop)
    toward=-camera.direction if camera.parallel else camera.eye-p
    cosine=np.sum(normals*toward,axis=1)/np.maximum(np.linalg.norm(toward,axis=-1),1e-12)
    kind=np.where(~visible,0,np.where(cosine<.5,1,2))
    stop()
    return dict(status="F_SIDE_SCOPE_ONLY",executable=False,points_mm=p,face_ids=fi,
                classes=kind,area_mm2=np.bincount(kind,weights=w,minlength=3),
                visible=visible,direction=camera.direction.copy())
