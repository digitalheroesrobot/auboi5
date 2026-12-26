"""A partial side surface remains partial through AT4/AT5 paired exports."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.trajectory_4 import build_at4_export_payload
from core.trajectory_5 import load_at5_groups,build_at5_payload,SCOPE


class CoverageExportTests(unittest.TestCase):
    def test_partial_identity_survives_paired_exports_and_transfer_validation(self):
        names=[f"joint{i}" for i in range(6)]
        digest="0"*64
        pending=[dict(source_group=11,pending_pose_ids=[21,22])]
        csvfile=io.StringIO()
        writer=csv.writer(csvfile)
        writer.writerow(["at4_time_s","product_world_x_m","surface_group_id","stroke_id",
            "phase","spray_on","conveyor_mm_s","target_paint_mm_s","validation_scope",
            "execution_preflight_required","robot_tcp_x_m","robot_tcp_y_m","robot_tcp_z_m",
            "qx","qy","qz","qw"]+[f"joint{i}_rad" for i in range(1,7)])
        phases=[]
        for gid,start,end in ((1,0.,1.),(2,3.,4.)):
            phases.append(dict(group=gid,stroke=gid,phase="PAINT",start_s=start,end_s=end,
                start_x_m=.9+.03*start,end_x_m=.9+.03*end,target_mm_s=50.,
                validation_scope="PAINT_ONLY_SIMULATION",execution_preflight_required=True,
                joint_names=names,robot_model_sha256=digest,model_signature="fixture"))
            for t in (start,end):
                writer.writerow([t,.9+.03*t,gid,gid,"PAINT",1,30.,50.,"PAINT_ONLY_SIMULATION",1,
                                 0.,0.,0.,0.,0.,0.,1.]+[0.]*6)
        result=dict(phases=phases,csv=csvfile.getvalue().encode(),robot_name="robot3",
                    side_pending_coverage={"1":pending})
        with patch("core.aubo_motion.export_identity",return_value=(names,digest)):
            waypoints,joints,_=build_at4_export_payload(result)
            j=json.loads(joints)
            self.assertEqual(j[0]["side_pending_coverage"],pending)
            self.assertEqual(j[0]["side_coverage_status"],"PARTIAL_TARGETS_PENDING")
            self.assertNotIn("side_coverage_status",j[1])
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/"sample.csv"
                path.write_bytes(waypoints)
                Path(str(path)+".joints.json").write_bytes(joints)
                groups=load_at5_groups([path],30.,"robot3")
            self.assertEqual(groups[0]["side_pending_coverage"],pending)
            def common(phase):
                return dict(phase=phase,validation_scope=SCOPE,robot_name="robot3",joint_names=names,
                    robot_model_sha256=digest,model_signature="fixture",execution_preflight_required=True,
                    executable=False,interpolation="QUINTIC_HERMITE_Q_V_A",spray_state_semantics="FOLLOWING_INTERVAL",
                    approach_and_final_stop_validated=False,multi_robot_collisions_validated=False,
                    sampled_collision_validation_only=True,conveyor_mm_s=30.,live_dynamics_passed=True)
            def paint(g):
                return dict(common("PAINT"),**{k:g[k] for k in ("group_id","time_s","world_x_m","joints","poses","velocity")},
                    spray_on=[1,0],joint_velocity_rad_s=[[0.]*6]*2,joint_acceleration_rad_s2=[[0.]*6]*2)
            transfer=dict(common("TRANSFER"),group_id="transfer",before_group_id="1",after_group_id="2",
                start_s=1.,end_s=3.,time_s=[2.],world_x_m=[.96],poses=[[0.,0.,0.,0.,0.,0.,1.]],
                joints=[[0.]*6],joint_velocity_rad_s=[[0.]*6],joint_acceleration_rad_s2=[[0.]*6],
                spray_on=[0],velocity="0",transfer_acceleration_limit_rad_s2=[3.]*6,
                live_acceleration_limit_rad_s2=[3.]*6,transfer_acceleration_simulation_only=False)
            validated=build_at5_payload([paint(groups[0]),transfer,paint(groups[1])],"robot3",groups)
        phases=json.loads(validated["joints"])
        self.assertEqual(phases[0]["side_pending_coverage"],pending)
        self.assertNotIn("side_pending_coverage",phases[1])
        self.assertNotIn("side_pending_coverage",phases[2])
        self.assertEqual(validated["samples"],5)


if __name__=="__main__":unittest.main()
