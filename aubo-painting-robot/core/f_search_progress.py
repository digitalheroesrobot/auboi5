"""Run-local F6 trial accounting. Never reuse a clearance certificate."""
from hashlib import sha256
from time import monotonic

import numpy as np
from core.standard_waypoints import progress_event


class SearchProgress:
    def __init__(self,callback,total):
        self.callback=callback
        self.total=total
        self.started=monotonic()
        self.count=0
        self.seen=set()
        self.cause=None

    def begin(self,description):
        done=self.count
        self.count+=1
        elapsed=monotonic()-self.started
        estimate=elapsed*(self.total-done)/done if done>=3 else None
        progress_event(self.callback,"f_search",
                       f"F6 · trial {self.count}/{self.total} · {description}",
                       done=done,total=self.total,remaining_s=estimate)

    def unique(self,path):
        # Same product, robot and settings within this run. Include solver mode
        # because the original and rescheduled paths use different IK searches.
        digest=sha256(bytes([bool(path.get("rescheduled"))]))
        for key in ("time_s","origin_x_mm","world_mm","world_quat_xyzw","spray_on"):
            digest.update(np.ascontiguousarray(path[key],dtype=np.float64).tobytes())
        key=digest.digest()
        if key in self.seen:
            self.callback("[F] Skipping duplicate timed TCP path")
            return False
        self.seen.add(key)
        return True

    def rolls(self,angles):
        # After a tool or self collision, try a larger wrist change first.
        # Never discard an angle, including when contact data are unavailable.
        remaining=list(angles)
        previous=None
        while remaining:
            index=0
            if previous is not None and self.cause in ("product","self"):
                index=max(range(len(remaining)),key=lambda i:abs((remaining[i]-previous+180)%360-180))
            previous=remaining.pop(index)
            self.cause=None
            yield previous
