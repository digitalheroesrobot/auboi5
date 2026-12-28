"""Optional CUDA planning kernels. Never used for robot execution certification.

The CPU path requires only NumPy. CUDA is lazy, bounded and optional; the same
application configuration is read by the GUI and its ROS analysis subprocess.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import threading
import sys
import site

import numpy as np

MODES=("auto","cpu","gpu")
CONFIG=Path(__file__).resolve().parents[1]/"aubo-painting-robot/config/robot_settings.json"
_LOCK=threading.Lock()
_BACKENDS={}


def cuda_package_directory():
    """Optional packages for the current Python minor version, not a GUI venv.

    ROS workers deliberately disable the user site and strip PYTHONPATH.
    Append (never prepend) this dedicated directory so ROS/system NumPy and
    SciPy keep precedence. No changes to the environment are needed on CPU.
    """
    return Path.home()/".local/share/auboi5"/f"cuda-python-{sys.version_info.major}.{sys.version_info.minor}"


def _import_cuda(name):
    # Keep ROS/venv packages first. A same-version ordinary user CuPy
    # installation can also be discovered without enabling the user site
    # globally or executing its .pth files.
    directories=[]
    gui_site=os.environ.get("AUBO_GUI_CUDA_SITE")
    if gui_site and (Path(gui_site)/"cupy"/"__init__.py").is_file():
        directories.append(Path(gui_site))
    directories.append(cuda_package_directory())
    user=site.getusersitepackages()
    if isinstance(user,str) and (Path(user)/"cupy"/"__init__.py").is_file():
        directories.append(Path(user))
    for directory in directories:
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.append(str(directory))
    try:
        return importlib.import_module(name)
    except TypeError as exc:
        # CuPy 13 uses runtime dtype annotations absent in NumPy 1.21.
        # Preserve any older, actually compatible CuPy installation;
        # never monkeypatch or replace the loaded NumPy binary in-process.
        if "_DTypeMeta" in str(exc) and "not subscriptable" in str(exc):
            raise RuntimeError(f"NumPy {np.__version__} at {np.__file__} is incompatible with the installed CuPy "
                               "runtime dtype annotations; repair the isolated CUDA environment (Setup_CUDA.py --repair)") from exc
        raise


def configured_mode():
    override=os.environ.get("AUBO_COMPUTE_BACKEND")
    if override is not None:
        return override.lower() if override.lower() in MODES else "cpu"
    try:
        mode=json.loads(CONFIG.read_text(encoding="utf-8")).get("compute_backend","auto")
        return mode if mode in MODES else "cpu"
    except (OSError,ValueError,TypeError,AttributeError):
        return "auto"


class ComputeBackend:
    def __init__(self, mode="auto", *, log=print, importer=None):
        if mode not in MODES:
            raise ValueError("Unknown compute backend")
        self.requested=mode
        self.log=log
        self.device="CPU"
        self.cp=None
        self.device_index=0
        self.reason="CPU explicitly selected"
        self.gpu_calls=0
        self.cpu_calls=0
        self._qualified_models=set()
        self._qualification_lock=threading.RLock()
        if mode!="cpu":
            try:
                cp=(importer or _import_cuda)("cupy")
                count=cp.cuda.runtime.getDeviceCount()
                if count<1:
                    raise RuntimeError("No CUDA device")
                failures=[]
                for index in range(count):
                    try:
                        with cp.cuda.Device(index):
                            result=cp.asnumpy(cp.asarray([1.,2.],dtype=cp.float64)*2)
                            if not np.array_equal(result,[2.,4.]):
                                raise RuntimeError("CUDA arithmetic self-test failed")
                            props=cp.cuda.runtime.getDeviceProperties(index)
                            name=props.get("name",f"CUDA device {index}")
                        self.device=name.decode(errors="replace") if isinstance(name,bytes) else str(name)
                        self.device_index=index
                        self.cp=cp
                        self.reason=f"CUDA self-test passed (visible device {index})"
                        if failures:self.log("[COMPUTE] Skipped failed CUDA devices: "+"; ".join(failures))
                        break
                    except Exception as exc:
                        failures.append(f"device {index}: {type(exc).__name__}: {exc}")
                if self.cp is None:
                    raise RuntimeError("; ".join(failures))
            except Exception as exc:
                self.reason=f"{type(exc).__name__}: {exc}"
        if mode!="cpu" and os.environ.get("AUBO_GPU_ENV_WARNING"):
            self.log("[COMPUTE] "+os.environ["AUBO_GPU_ENV_WARNING"])
        self.log(f"[COMPUTE] requested={mode}; active={self.name}; {self.device}; {self.reason}")
        if mode!="cpu":
            if self.cp is not None:
                self.log(f"[COMPUTE] Python={sys.executable}; CuPy={getattr(self.cp,'__file__','unknown')}")
            else:
                from CUDA_Diagnostics import diagnostic_hint
                self.log(f"[COMPUTE] Python={sys.executable}; NumPy={np.__version__} ({np.__file__}); {diagnostic_hint(self.reason)}")

    @property
    def name(self):
        return "GPU" if self.cp is not None else "CPU"

    def disable_cuda(self, reason):
        self.cp=None
        self.device="CPU"
        self.reason=reason
        self.log(f"[COMPUTE] GPU failed; CPU fallback: {reason}")

    def run(self, name, cpu, gpu, *, size, threshold=4096, check=None):
        """Only optional numerical kernels enter this exception boundary.

        Do not put collision checks, cancellation or execution inside callbacks.
        GPU results are downloaded and checked before returning; any failure
        retries the complete kernel on the unmodified CPU path.
        """
        cp=self.cp
        if cp is not None and size>=threshold:
            try:
                with cp.cuda.Device(self.device_index):
                    out=cp.asnumpy(gpu(cp))
                if check is not None and not check(out):
                    raise ValueError("Invalid GPU result")
                self.gpu_calls+=1
                return out
            except Exception as exc:
                self.disable_cuda(f"{name}: {type(exc).__name__}: {exc}")
        self.cpu_calls+=1
        return cpu()


def get_backend(mode=None):
    mode=configured_mode() if mode is None else mode
    with _LOCK:
        if mode not in _BACKENDS:
            _BACKENDS[mode]=ComputeBackend(mode)
        return _BACKENDS[mode]


def triangle_points(tri, uv, backend):
    """Equal-area quadrature arithmetic, with unchanged CPU subdivision/weights."""
    tri=np.asarray(tri,dtype=np.float64)
    uv=np.asarray(uv,dtype=np.float64)
    def calc(t,u):
        return (t[:,None,0]+u[None,:,0,None]*(t[:,None,1]-t[:,None,0])
                +u[None,:,1,None]*(t[:,None,2]-t[:,None,0]))
    shape=(len(tri),len(uv),3)
    return backend.run("triangle quadrature",lambda:calc(tri,uv),
        lambda cp:calc(cp.asarray(tri),cp.asarray(uv)),
        size=len(tri)*len(uv),check=lambda x:x.shape==shape and np.isfinite(x).all())


def _prepare_batch_chain(xp, chain):
    """Convert immutable FK constants once per numerical proposal batch."""
    prepared = []
    for xyz, rotation, index, axis in chain:
        if index is None:
            prepared.append((xp.asarray(xyz), xp.asarray(rotation), index, None, None, None))
            continue
        ax, ay, az = axis
        skew = xp.asarray([[0., -az, ay], [az, 0., -ax], [-ay, ax, 0.]])
        prepared.append((xp.asarray(xyz), xp.asarray(rotation), index,
                         xp.asarray(axis), skew, skew @ skew))
    return prepared


def _batch_fk_prepared(xp, chain, q, *, full_orientation=False):
    """Batched Rodrigues FK/Jacobians for a prepared numerical chain."""
    n = len(q)
    p = xp.zeros((n, 3), dtype=q.dtype)
    r = xp.broadcast_to(xp.eye(3, dtype=q.dtype), (n, 3, 3)).copy()
    origins = xp.zeros((n, q.shape[1], 3), dtype=q.dtype)
    axes = xp.zeros_like(origins)
    eye = xp.eye(3, dtype=q.dtype)
    for xyz, rotation, index, axis, skew, skew_squared in chain:
        p = p + (r @ xyz[None, :, None])[:, :, 0]
        r = r @ rotation
        if index is not None:
            origins[:, index] = p
            axes[:, index] = (r @ axis[:, None])[:, :, 0]
            angle = q[:, index, None, None]
            r = r @ (eye + xp.sin(angle)*skew + (1.-xp.cos(angle))*skew_squared)
    jp = xp.cross(axes, p[:, None, :] - origins).transpose(0, 2, 1)
    if full_orientation:
        # Angular derivative of each rotation-matrix column about the
        # spatial joint axis. Flatten in row-major matrix order (9 x joint count).
        ja=xp.cross(axes[:,:,None,:],r.transpose(0,2,1)[:,None,:,:]).transpose(0,3,2,1).reshape(n,9,q.shape[1])
    else:
        ja = xp.cross(axes, r[:, None, :, 2]).transpose(0, 2, 1)
    return p, r, jp, ja


def _batch_fk(xp, chain, q, *, full_orientation=False):
    """Batched FK using the actual loaded revolute-joint chain."""
    return _batch_fk_prepared(xp, _prepare_batch_chain(xp, chain), q, full_orientation=full_orientation)


def damped_axial_proposals(xp, model, seeds, goals, directions, *,
                          iterations, clip_initial):
    """Shared numerical IK proposal kernel; not a feasibility validator.

    Ranking uses 24 iterations with clipped seeds; axial recovery uses 64
    without initial clipping. Keep both existing algorithms' parameters.
    All arrays and fixed chain transforms are prepared only for this batch,
    never cached across robot descriptions or validation calls.
    """
    lo = xp.asarray(model.lower)
    hi = xp.asarray(model.upper)
    q = xp.asarray(seeds)
    if clip_initial:
        q = xp.clip(q, lo, hi)
    goal = xp.asarray(goals)
    direction = xp.asarray(directions)
    chain = _prepare_batch_chain(xp, model.chain)
    damping = 1e-4 * xp.eye(6, dtype=q.dtype)
    for _ in range(iterations):
        p, r, jp, ja = _batch_fk_prepared(xp, chain, q)
        jac = xp.concatenate((jp, .25*ja), axis=1)
        error = xp.concatenate((goal-p, .25*(direction-r[:, :, 2])), axis=1)
        jt = jac.transpose(0, 2, 1)
        dq = (jt @ xp.linalg.solve(jac @ jt+damping, error[:, :, None]))[:, :, 0]
        q = xp.clip(q + xp.clip(dq, -.15, .15), lo, hi)
    return q


def _native_chain(model):
    from Axial_IK import AxialIK
    return (type(model) is AxialIK and getattr(model.fk,"__func__",None) is AxialIK.fk
            and hasattr(model,"chain"))


def _chain_id(model):
    digest=hashlib.sha256(json.dumps(model.names).encode())
    for value in (model.lower,model.upper):
        digest.update(np.asarray(value,dtype="<f8").tobytes())
    for xyz, rotation, index, axis in model.chain:
        digest.update(np.asarray([index if index is not None else -1],dtype="<i8").tobytes())
        for value in (xyz,rotation,axis):
            if value is not None:digest.update(np.asarray(value,dtype="<f8").tobytes())
    return digest.hexdigest()


def qualify_six_axis_backend(model, backend, stop=lambda:None):
    """Prove actual device/model arithmetic before using six-axis CUDA kernels.

    Only numerical hypotheses are qualified, not motion certificates. The
    check is per exact kinematic chain and process; it never caches ROS state,
    collision replies, or validation results. No device or qualification
    failure leaves the existing CPU implementations available.
    """
    if backend.cp is None:return False
    if len(model.lower)!=6:return True  # preserve the legacy seven-axis policy
    if not _native_chain(model):return False
    stop()
    key=_chain_id(model)
    with backend._qualification_lock:
        if backend.cp is None:return False
        if key in backend._qualified_models:return True
        cp=backend.cp
        try:
            rng=np.random.default_rng(1485)
            q=np.vstack((model.center,rng.uniform(model.lower+.15*model.span,
                                                   model.upper-.15*model.span,(7,6))))
            expected=tuple(np.asarray(v) for v in zip(*(model.fk(j) for j in q)))
            full=np.stack([np.column_stack([
                ((model.fk(j+d*1e-6)[1]-model.fk(j-d*1e-6)[1])/(2e-6)).ravel()
                for d in np.eye(6)]) for j in q])
            seeds=np.clip(q+.035*rng.normal(size=q.shape),model.lower,model.upper)
            with cp.cuda.Device(backend.device_index):
                actual=tuple(cp.asnumpy(v) for v in _batch_fk(cp,model.chain,cp.asarray(q)))
                orientation=cp.asnumpy(_batch_fk(cp,model.chain,cp.asarray(q),full_orientation=True)[3])
                for value,ref in zip(actual,expected):
                    if value.shape!=ref.shape or not np.isfinite(value).all() or not np.allclose(value,ref,rtol=1e-10,atol=1e-10):
                        raise ValueError("six-axis FK or axial Jacobian parity")
                if orientation.shape!=full.shape or not np.isfinite(orientation).all() or not np.allclose(orientation,full,rtol=1e-6,atol=2e-7):
                    raise ValueError("six-axis full orientation Jacobian parity")
                for iterations,clip in ((24,True),(64,False)):
                    reference=damped_axial_proposals(np,model,seeds,expected[0],expected[1][:,:,2],
                                                     iterations=iterations,clip_initial=clip)
                    proposed=cp.asnumpy(damped_axial_proposals(cp,model,seeds,expected[0],expected[1][:,:,2],
                                                              iterations=iterations,clip_initial=clip))
                    if (proposed.shape!=reference.shape or not np.isfinite(proposed).all()
                            or np.any(proposed<model.lower-1e-10) or np.any(proposed>model.upper+1e-10)
                            or not np.allclose(proposed,reference,rtol=1e-7,atol=1e-7)):
                        raise ValueError(f"six-axis {iterations}-iteration axial IK proposal parity")
        except Exception as exc:
            backend.disable_cuda(f"AUBO six-axis model self-test: {type(exc).__name__}: {exc}")
            return False
        backend._qualified_models.add(key)
        backend.log(f"[COMPUTE] AUBO six-axis CUDA model self-test PASS ({key[:12]}); GPU proposals enabled, CPU/MoveIt certification unchanged.")
    stop()
    return True



def batch_fk_cpu(model, joints, stop=lambda:None):
    return _cpu_fk(model,joints,stop,True)


def batch_poses_cpu(model, joints, stop=lambda:None):
    """Same FP64 FK, omitting unused Jacobian construction for pose checks."""
    return _cpu_fk(model,joints,stop,False)[:2]


def _cpu_fk(model,joints,stop,jacobians):
    """Bounded FP64 CPU FK for *every* original sample, in original order.

    Native AxialIK uses the same SciPy rotation-vector conversion as scalar
    FK. Non-native models keep their scalar semantics. No scene, validity
    or trajectory certificate is cached; CUDA is not used by this API.
    """
    from scipy.spatial.transform import Rotation
    q=np.asarray(joints,dtype=np.float64)
    if q.ndim!=2:
        raise ValueError("FK batch requires a joint matrix")
    if not len(q):
        return (np.empty((0,3)),np.empty((0,3,3)),
                np.empty((0,3,q.shape[1])),np.empty((0,3,q.shape[1])))
    adapter=getattr(model,"fk_batch_cpu",None)
    if adapter is not None:
        return adapter(q,stop)
    if not _native_chain(model) or q.shape[1]!=len(model.lower):
        values=[]
        for row in q:
            stop()
            values.append(model.fk(row))
        return tuple(np.asarray(v) for v in zip(*values))
    parts=[]
    for begin in range(0,len(q),512):
        stop()
        rows=q[begin:begin+512]; n=len(rows)
        p=np.zeros((n,3));r=np.broadcast_to(np.eye(3),(n,3,3)).copy()
        if jacobians:
            origins=np.zeros((n,q.shape[1],3));axes=np.zeros_like(origins)
        for xyz,rotation,index,axis in model.chain:
            p=p+(r@xyz[:,None])[:,:,0]
            r=r@rotation
            if index is not None:
                if jacobians:
                    origins[:,index]=p
                    axes[:,index]=(r@axis[:,None])[:,:,0]
                r=r@Rotation.from_rotvec(rows[:,index,None]*axis).as_matrix()
        if not jacobians:
            parts.append((p,r))
            continue
        jp=np.cross(axes,p[:,None,:]-origins).transpose(0,2,1)
        ja=np.cross(axes,r[:,None,:,2]).transpose(0,2,1)
        parts.append((p,r,jp,ja))
    stop()
    return tuple(np.concatenate(v,axis=0) for v in zip(*parts))


def batch_fk_proposals(model, joints, backend, stop=lambda:None):
    """Chunked GPU proposal FK, with vectorized CPU fallback and model parity."""
    q=np.asarray(joints,dtype=np.float64)
    if not _native_chain(model) or q.ndim!=2 or q.shape[1]!=6 or not len(q):
        return batch_fk_cpu(model,q,stop)
    if backend.cp is None or len(q)<32 or not qualify_six_axis_backend(model,backend,stop):
        backend.cpu_calls+=1
        return batch_fk_cpu(model,q,stop)
    parts=[]
    for begin in range(0,len(q),2048):
        stop()
        rows=q[begin:begin+2048]; n=len(rows)
        def packed(xp):
            p,r,jp,ja=_batch_fk(xp,model.chain,xp.asarray(rows))
            return xp.concatenate((p,r.reshape(n,9),jp.reshape(n,18),ja.reshape(n,18)),axis=1)
        def cpu():
            p,r,jp,ja=batch_fk_cpu(model,rows)
            return np.concatenate((p,r.reshape(n,9),jp.reshape(n,18),ja.reshape(n,18)),axis=1)
        x=backend.run("batched FK/Jacobian proposals",cpu,packed,size=n,threshold=32,
                      check=lambda v:v.shape==(n,48) and np.isfinite(v).all())
        parts.append(x)
    stop()
    x=np.concatenate(parts)
    return x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:30].reshape(-1,3,6),x[:,30:48].reshape(-1,3,6)


def candidate_fk_points(model, points, backend, stop=lambda:None):
    """FK seed matching only, never the authoritative collision/pose validator."""
    points=np.asarray(points,dtype=np.float64)
    result=[]
    # Keep cancellation responsive and bound device memory.
    for begin in range(0,len(points),2048):
        stop()
        q=points[begin:begin+2048]
        def cpu():
            return batch_fk_cpu(model,q,stop)[0]
        if not hasattr(model,"chain") or (len(getattr(model,"lower",()))==6 and (not _native_chain(model)
                or (len(q)>=128 and backend.cp is not None and not qualify_six_axis_backend(model,backend,stop)))):
            result.append(cpu())
            continue
        result.append(backend.run("candidate FK",cpu,
            lambda cp:_batch_fk(cp,model.chain,cp.asarray(q))[0],
            size=len(q),threshold=128,
            check=lambda x:x.shape==(len(q),3) and np.isfinite(x).all()))
    return np.concatenate(result) if result else np.empty((0,3))


def axial_gpu_seeds(model, position, orientation, seeds, backend, stop=lambda:None):
    """Parallel damped least-squares proposals; CPU IK must refine/certify each.

    The original CPU search always runs first. This optional recovery pass
    cannot remove any of its candidates or change its validation.
    """
    seeds=np.asarray(seeds,dtype=np.float64)
    if seeds.ndim!=2 or len(seeds)==0:
        return []
    return axial_gpu_seed_batch(model,np.broadcast_to(position,(len(seeds),3)),
        np.broadcast_to(orientation,(len(seeds),3,3)),seeds,backend,stop)


def axial_gpu_seed_batch(model, positions, orientations, seeds, backend, stop=lambda:None):
    """GPU seed proposals for independent targets; CPU validation is mandatory."""
    if backend.cp is None or not qualify_six_axis_backend(model,backend,stop):
        return []
    seeds=np.asarray(seeds,dtype=np.float64)
    positions=np.asarray(positions,dtype=np.float64)
    orientations=np.asarray(orientations,dtype=np.float64)
    if positions.shape!=(len(seeds),3) or orientations.shape!=(len(seeds),3,3):
        raise ValueError("Invalid batched IK target shapes")
    if seeds.ndim!=2 or len(seeds)==0:
        return []
    # Short bounded batches, cancellation between batches.
    out=[]
    for begin in range(0,len(seeds),128):
        stop()
        batch=seeds[begin:begin+128]
        def gpu(cp):
            return damped_axial_proposals(
                cp, model, batch, positions[begin:begin+len(batch)],
                orientations[begin:begin+len(batch), :, 2],
                iterations=64, clip_initial=False)
        values=backend.run("batched axial IK seeds",lambda:np.empty((0,batch.shape[1])),
                           gpu,size=len(batch),threshold=1,
                           check=lambda x:x.shape==batch.shape and np.isfinite(x).all())
        if len(values)!=len(batch):
            return []
        out.extend(values)
    return out


def _cone_metrics(xp, delta, normals, axis, tangent):
    # Keep the original FP64 expressions; no approximate ray or mesh test.
    axial=xp.einsum("ij,j->i",delta,axis)
    length=xp.linalg.norm(delta,axis=1)
    radial2=xp.maximum(0.,length**2-axial**2)
    facing=xp.einsum("ij,ij->i",normals,-delta)-.02*length
    return axial,radial2-(axial*tangent)**2,facing,length


def cone_mask(delta, normals, axis, tangent, max_axial, backend):
    """Cone/facing broad phase only. Near-boundary decisions use original CPU math."""
    delta=np.asarray(delta,dtype=np.float64)
    normals=np.asarray(normals,dtype=np.float64)
    axis=np.asarray(axis,dtype=np.float64)
    def cpu(d=delta,n=normals):
        axial=np.einsum("ij,j->i",d,axis)
        length=np.linalg.norm(d,axis=1)
        radial2=np.maximum(0.,length**2-axial**2)
        facing=np.einsum("ij,ij->i",n,-d)>.02*length
        return (axial>0)&(axial<=max_axial)&(radial2<=(axial*tangent)**2)&facing
    def gpu(cp):
        a,r,f,length=_cone_metrics(cp,cp.asarray(delta),cp.asarray(normals),cp.asarray(axis),tangent)
        passed=(a>0)&(a<=max_axial)&(r<=0)&(f>0)
        # FP64 roundoff near any of the four original decision boundaries
        # falls back to CPU. Non-finite intermediate values also fall back.
        linear_tol=1e-10*cp.maximum(1.,length)
        squared_tol=1e-10*cp.maximum(1.,length**2)
        near=(cp.abs(a)<=linear_tol)|(cp.abs(a-max_axial)<=linear_tol)|(
            cp.abs(r)<=squared_tol)|(cp.abs(f)<=linear_tol)|(
            ~cp.isfinite(a)|~cp.isfinite(r)|~cp.isfinite(f)|~cp.isfinite(length))
        return cp.where(near,2,passed).astype(cp.uint8)
    result=backend.run("spray cone broad phase",cpu,gpu,size=len(delta),threshold=16384,
        check=lambda x:x.shape==(len(delta),) and x.dtype==np.uint8 and np.isin(x,[0,1,2]).all())
    near=result==2
    if near.any():
        result[near]=cpu(delta[near],normals[near])
    return result.astype(bool)


class CoverageUnion:
    """Bounded GPU sparse footprint unions; CPU weights and ranking stay exact.

    Binary unit/sample associations are counted with FP64 (integer counts are
    exact within the existing 30-million-association budget). Never move CAD
    visibility or collision queries into this kernel.
    """
    def __init__(self,matrix,backend):
        self.matrix=matrix
        self.backend=backend
        self.device_matrix=None

    def covered(self,active):
        active=np.asarray(active,dtype=bool)
        rows,units=active.shape
        samples=self.matrix.shape[1]
        if units!=self.matrix.shape[0]:
            raise ValueError("Invalid coverage union shape")
        def cpu():
            out=np.zeros((rows,samples),bool)
            for i,row in enumerate(active):
                if row.any():
                    out[i,self.matrix[row].indices]=True
            return out
        def gpu(cp):
            if self.device_matrix is None:
                sparse=importlib.import_module("cupyx.scipy.sparse")
                self.device_matrix=sparse.csr_matrix(
                    (cp.ones(self.matrix.nnz,dtype=cp.float64),
                     cp.asarray(self.matrix.indices),cp.asarray(self.matrix.indptr)),
                    shape=self.matrix.shape).T.tocsr()
            counts=self.device_matrix @ cp.asarray(active.T,dtype=cp.float64)
            # Check counts before the boolean conversion; invalid outputs
            # fail closed to the original CPU sparse union.
            valid=cp.isfinite(counts)&(counts>=0)&(counts<=units)&(counts==cp.floor(counts))
            return cp.where(valid,counts>0,2).T.astype(cp.uint8)
        result=self.backend.run("World X sparse coverage union",cpu,gpu,
            size=self.matrix.nnz*rows if rows>=4 else 0,threshold=2_000_000,
            check=lambda x:x.shape==(rows,samples) and x.dtype==np.uint8 and np.isin(x,[0,1]).all())
        if self.backend.cp is None:
            self.device_matrix=None
        return result.astype(bool,copy=False)


def optimizer_fk_batch(model, points, backend, stop=lambda:None, *, full_orientation=False):
    """Full FK/Jacobians for numerical proposals, never final certification.

    For the actual URDF AxialIK model, use the same Rodrigues chain in NumPy
    or CUDA batches. Custom models retain their exact scalar implementation.
    All final FK, geometry, limits and collision validators remain scalar/live.
    """
    q=np.asarray(points,dtype=np.float64)
    if q.ndim!=2 or q.shape[1] not in (6,7):
        raise ValueError("Invalid optimizer joint batch")
    # Do not bypass custom or overridden FK implementations.
    supported=_native_chain(model)
    rows_orientation=9 if full_orientation else 3
    dof=q.shape[1]
    start_orientation=12+3*dof
    columns=start_orientation+rows_orientation*dof
    out=[]
    for start in range(0,len(q),512):
        stop()
        batch=q[start:start+512]
        def pack(xp,values):
            p,r,jp,ja=_batch_fk(xp,model.chain,values,full_orientation=full_orientation)
            return xp.concatenate((p,r.reshape(-1,9),jp.reshape(-1,3*dof),ja.reshape(-1,rows_orientation*dof)),axis=1)
        def scalar():
            rows=[]
            for joints in batch:
                stop()
                p,r,jp,ja=model.fk(joints)
                if full_orientation:
                    # Custom models keep their own FK, including test models.
                    eps=1e-6
                    ja=np.column_stack([(model.fk(joints+eps*d)[1]-r).ravel()/eps for d in np.eye(dof)])
                rows.append(np.r_[p,r.ravel(),jp.ravel(),ja.ravel()])
            return np.asarray(rows)
        if not supported or (len(batch)<16 and not full_orientation):
            values=scalar()
        else:
            def cpu():
                result=pack(np,batch)
                # Preserve the original solver's scalar behavior on invalid
                # intermediate arithmetic; never hide a failed evaluation.
                return result if np.isfinite(result).all() else scalar()
            can_gpu=backend.cp is not None and len(batch)>=256 and qualify_six_axis_backend(model,backend,stop)
            values=backend.run("optimizer FK/Jacobians",cpu,lambda cp:pack(cp,cp.asarray(batch)),
                size=len(batch) if can_gpu else 0,threshold=256,
                check=lambda a:a.shape==(len(batch),columns) and np.isfinite(a).all())
        out.append(values)
    data=np.concatenate(out,axis=0) if out else np.empty((0,columns))
    return data[:,:3],data[:,3:12].reshape(-1,3,3),data[:,12:start_orientation].reshape(-1,3,dof),data[:,start_orientation:].reshape(-1,rows_orientation,dof)
