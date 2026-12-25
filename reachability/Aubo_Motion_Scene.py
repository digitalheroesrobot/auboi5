"""Reuse the strict AUBO ATX collision transaction for all motion stages."""
import numpy as np
from Aubo_ATX import Scene, rigid
from Joint_Dimensions import aubo_context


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
        self.frame=self.model["base"]
        for key in ("base","tip","group","joints"):
            if self.model[key]!=context[key]:
                raise RuntimeError("Live AUBO model does not match the motion worker")

    def read_description(self,name):
        if name!="move_group":raise RuntimeError("Unsupported model source")
        return self.verify_runtime()["urdf"]

    def place(self,matrix):
        if self.budget is not None:self.budget.check()
        target=rigid(matrix)
        if self.target is not None and np.array_equal(target,self.target):
            self.verify()
            return
        super().place(target)
        self.adds+=1
