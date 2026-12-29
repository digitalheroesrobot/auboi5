"""Bounded station F6 geometry jobs. Motion validation stays on the group worker."""
from concurrent.futures import ThreadPoolExecutor
import os


def capacity():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def lanes(groups, triangles):
    # As in paintable_area, bound per-worker copies of the CAD locator.
    return max(1, min(4, capacity() // groups, 500000 // max(1, triangles)))


def ordered_map(fn, items, workers, stop):
    """Share read-only arrays. Bound queued work and preserve input order."""
    from collections import deque
    items = iter(items)
    if workers <= 1:
        for item in items:
            stop()
            yield fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="f6-guide") as pool:
        pending = deque()
        try:
            for item in items:
                stop()
                pending.append(pool.submit(fn,item))
                if len(pending) >= workers:
                    yield pending.popleft().result()
            while pending:
                stop()
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def _start_guides(inputs, cancel):
    global _inputs, _cancel
    _inputs, _cancel = inputs, cancel


def _remote_guide(patch):
    return _make_guide(_inputs, patch, _cancel)


def _make_guide(inputs, patch, event):
    from core.standard_special_patterns import design_special_guides
    v,f,labels,allowed,methods,groups,profile,spacing,views,geometry=inputs
    result=design_special_guides(v,f,labels,allowed,{patch},methods,{patch:groups[patch]},
        profile,spacing,event,lambda _:None,hole_entry_views=views,_geometry=geometry)
    return result[0][0]


def independent_guides(inputs, selected, workers, event, progress):
    """Run one lane in the group process and isolate VTK in spawned siblings."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from core.standard_special_patterns import _check
    from core.standard_waypoints import progress_event
    ctx=multiprocessing.get_context("spawn")
    patches=sorted(selected)
    cancel=ctx.Event()
    # Never serialize the parent event: it owns the geometry cache and scene lock.
    from concurrent.futures import wait
    routes={}
    with ProcessPoolExecutor(workers-1,mp_context=ctx,initializer=_start_guides,
                             initargs=(inputs,cancel)) as pool:
        pending={}
        try:
            for start in range(0,len(patches),workers):
                _check(event)
                batch=patches[start:start+workers]
                pending={i:pool.submit(_remote_guide,i) for i in batch[1:]}
                routes[batch[0]]=_make_guide(inputs,batch[0],event)
                for i,future in pending.items():
                    while not future.done():
                        _check(event)
                        wait([future],timeout=.1)
                    _check(event)
                    routes[i]=future.result()
                progress_event(progress,"geometry",f"Checked {len(routes)}/{len(patches)} independent guides")
        finally:
            cancel.set()
            for future in pending.values():
                future.cancel()
    return [routes[i] for i in patches]
