"""Reuse the strict AUBO ATX collision transaction for all motion stages."""
import numpy as np
from Aubo_ATX import Scene, rigid
from Joint_Dimensions import aubo_context
from core.aubo_workplace import validate_base


class AuboMotionScene(Scene):
    namespace=""
    runtime_mode="hardware_free"

    def __init__(self,node,vertices,faces,base,budget=None):
        context=aubo_context()
        if context is None:
            raise RuntimeError("An isolated AUBO model context is required")
        self.base=rigid(base).copy()
        self.budget=budget
        self.adds=0
        self.moves=0
        super().__init__(node,vertices,faces,context["sha256"])
        try:
            station_base=validate_base(context["workplace_base"])
            self.configure_workplace(context["station"],station_base,bases=context["cell_bases"])
            if self.workplace_id!=context["workplace_sha256"]:raise RuntimeError("Workplace context changed")
            self.frame=self.model["base"]
            for key in ("base","tip","group","joints"):
                if self.model[key]!=context[key]:
                    raise RuntimeError("Live AUBO model does not match the motion worker")
        except Exception:
            self.restore()
            raise

    def read_description(self,name):
        if name!="move_group":raise RuntimeError("Unsupported model source")
        return self.verify_runtime()["urdf"]

    def place(self,matrix):
        if self.budget is not None:self.budget.check()
        target=rigid(matrix)
        if self.target is not None and np.array_equal(target,self.target):
            self.verify()
            return
        previous = self.target
        super().place(target)
        if previous is not None and getattr(self, "atx_fast_move", False):
            self.moves += 1
        else:
            self.adds += 1
