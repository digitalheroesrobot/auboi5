"""F stages 1 and 2. Sample selected side CAD only, without generating nozzle poses."""
import numpy as np

INSPECTION_ONLY=True
LOCKED="F AUTO SIDE is limited to Stage 1 and Stage 2. Trajectory generation and validation are disabled."


def require_planning():
    if INSPECTION_ONLY:
        raise ValueError(LOCKED)


def analyse(vertices,faces,labels,allowed,selected,methods,profile,view,event,progress,
            budget=250000, *, product=None):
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
    result=dict(status="F_SIDE_SCOPE_ONLY",executable=False,points_mm=p,face_ids=fi,
                classes=kind,area_mm2=np.bincount(kind,weights=w,minlength=3),
                visible=visible,direction=camera.direction.copy())
    progress("[F 2] Checking World Y sight lines and nozzle distance intervals")
    frame=np.eye(4) if product is None else np.asarray(product,float)
    y_axis=frame[1,:3]
    direction=float(camera.direction@y_axis)
    if abs(direction)<.1 or not visible.any():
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
