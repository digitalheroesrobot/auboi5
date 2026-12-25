"""Robot-specific dimensions for isolated numerical workers.

Legacy callers remain strictly seven-axis. Only an explicitly selected
six-axis AUBO simulation worker changes the joint-vector width. Cartesian
XYZ+quaternion records always contain seven values independently.
"""
import json
import os


def aubo_context():
    station=os.environ.get("AUBO_ANALYSIS_STATION")
    if not station:
        return None
    if station not in ("robot1","robot2","robot3") or os.environ.get("ROS_DOMAIN_ID")!="85" or os.environ.get("ROS_LOCALHOST_ONLY")!="1":
        raise RuntimeError("AUBO analysis requires the isolated simulation domain and a valid station")
    context=json.loads(os.environ["AUBO_MOTION_CONTEXT"])
    names=context["joints"]
    if (not isinstance(names,list) or len(names)!=6 or len(set(names))!=6
            or not all(isinstance(n,str) and n for n in names)
            or not all(isinstance(context[k],str) and context[k] for k in ("base","tip","group","sha256"))
            or context["tip"]!="sprayer_tcp"
            or len(context["sha256"])!=64):
        raise RuntimeError("Invalid six-axis AUBO model context")
    return dict(context,station=station)


def joint_count():
    return 6 if aubo_context() is not None else 7
