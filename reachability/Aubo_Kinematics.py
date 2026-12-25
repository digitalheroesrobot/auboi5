"""Six-axis hypotheses; never certificates or motion commands."""
import numpy as np


def prune_numerical_knots(q, model):
    """Remove numerical near-duplicates only, retaining both path endpoints.

    A translation-only threshold would accidentally remove genuine roll motion.
    Require both sub-0.1 microradian joint change and sub-10 nanometre TCP
    displacement, plus negligible full-frame rotation. All original Cartesian
    source witnesses, live collision and exact spline checks remain mandatory.
    """
    q=np.asarray(q,float)
    if len(q)<3:return q
    out=[q[0]]
    def redundant(a,b):
        if np.max(np.abs(b-a))>1e-7:return False
        p,r,*_=model.fk(a)
        pp,rr,*_=model.fk(b)
        return np.linalg.norm(pp-p)<1e-8 and np.linalg.norm(rr-r)<5e-7
    for x in q[1:-1]:
        if not redundant(out[-1],x):out.append(x)
    if len(out)>1 and redundant(out[-1],q[-1]):out.pop()
    out.append(q[-1])
    return np.asarray(out)


def nullspace_seeds(model,q,*,step=.18):
    """Explore the one axial-task null direction on a six-joint arm.

    The perturbations are only IK initializers, not substituted waypoints.
    """
    try:
        _,_,jp,ja=model.fk(q)
        _,s,vh=np.linalg.svd(np.vstack((jp,.25*ja)),full_matrices=True)
        # 5 independent task dimensions; the sixth direction is redundancy.
        if vh.shape!=(6,6) or s[4]<1e-8:return []
        direction=vh[-1]
        return [np.clip(q+sign*step*direction,model.lower+1e-8,model.upper-1e-8)
                for sign in (-1,1)]
    except (ValueError,AttributeError,np.linalg.LinAlgError,IndexError):
        return []


def posture_penalty(model,q):
    """Soft singularity cost on the five constrained task dimensions."""
    try:
        _,_,jp,ja=model.fk(q)
        s=np.linalg.svd(np.vstack((jp,.25*ja)),compute_uv=False)
        return .002/(.005+float(s[4]))
    except (ValueError,AttributeError,np.linalg.LinAlgError,IndexError):
        return 0.


def predictive_solution(model, target, previous, prior, dt, previous_dt, limits, base):
    """One additional acceleration-aware hypothesis on AT4's diverse branch.

    Keep the original continuation if no improvement. It remains subject to
    the caller's full source-witness and moving-scene validation.
    """
    if prior is None or dt<=0 or previous_dt<=0:return base
    v0=(previous-prior)/previous_dt
    guess=np.clip(previous+v0*dt,model.lower+1e-8,model.upper-1e-8)
    try:
        alternative=model.solve(*target,guess)
    except (ValueError,np.linalg.LinAlgError):
        return base
    def score(item):
        if item is None:return float("inf")
        q=item[0];v=(q-previous)/dt
        ar=(v-v0)/(.5*(previous_dt+dt))
        return max(float(np.max(abs(v)/limits[0])),float(np.max(abs(ar)/limits[1])))+.01*posture_penalty(model,q)
    return alternative if score(alternative)<score(base) else base
