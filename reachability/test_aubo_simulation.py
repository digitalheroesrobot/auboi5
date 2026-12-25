"""Offline regression for the isolated MoveIt startup policy."""
import ast
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from Aubo_Simulation import REQUIRED, SERVICES, LAUNCH_FILE, graph_state, ensure_simulation


class Node:
    def __init__(self):
        self.peers=[]
        self.services=[]
    def get_name(self):return "probe"
    def get_namespace(self):return "/"
    def get_node_names_and_namespaces(self):return [("probe","/"),*self.peers]
    def get_service_names_and_types(self):return [(s,[]) for s in self.services]
    def ready(self):
        self.peers=[(s,"/") for s in REQUIRED]
        self.services=list(SERVICES)


class StartupTests(unittest.TestCase):
    def test_move_group_launch_avoids_global_node_remap(self):
        launch = Path(__file__).resolve().parents[1]/"src/auboi5_painting_moveit/launch/painting_simulation.launch.py"
        calls = [n for n in ast.walk(ast.parse(launch.read_text()))
                 if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="Node"
                 and any(k.arg=="executable" and isinstance(k.value,ast.Constant)
                         and k.value.value=="move_group" for k in n.keywords)]
        self.assertEqual(len(calls),1)
        self.assertNotIn("name",{kw.arg for kw in calls[0].keywords})
        args=next(ast.literal_eval(k.value) for k in calls[0].keywords if k.arg=="arguments")
        self.assertEqual(args,["--ros-args","-r","moveit_simple_controller_manager:__node:=auboi5_sim_moveit_helper"])

    def test_graph_states(self):
        n=Node()
        self.assertEqual(graph_state(n),"empty")
        n.peers=[("_ros2cli_daemon","/")]
        self.assertEqual(graph_state(n),"empty")
        n.peers=[("unrelated","/")]
        self.assertEqual(graph_state(n),"occupied")
        n.peers=[("move_group","/")]
        self.assertEqual(graph_state(n),"occupied")
        n.ready()
        self.assertEqual(graph_state(n),"ready")
        n.peers.append(("move_group","/"))
        with self.assertRaisesRegex(RuntimeError,"Duplicate"):graph_state(n)
        n.peers=[("controller_manager","/")]
        with self.assertRaisesRegex(RuntimeError,"Controller manager"):graph_state(n)
        n.peers=[("move_group","/robot3")]
        with self.assertRaisesRegex(RuntimeError,"scoped"):graph_state(n)

    def exercise(self,n,spin,**opts):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,
                {"ROS_DOMAIN_ID":"85","ROS_LOCALHOST_ONLY":"1"}), patch.dict(sys.modules,
                {"rclpy":SimpleNamespace(spin_once=spin)}), patch("Aubo_Simulation.Path.home",
                return_value=Path(tmp)), patch("Aubo_Simulation.shutil.which",return_value="/opt/ros/humble/bin/ros2"), patch(
                "Aubo_Simulation.subprocess.Popen") as popen:
            popen.return_value.poll.return_value=None
            ensure_simulation(n,discovery_grace=0.,**opts)
            return popen.call_args_list

    def test_existing_ready_reused(self):
        n=Node();n.ready()
        self.assertEqual(self.exercise(n,Mock()),[])

    def test_empty_auto_launch(self):
        n=Node()
        calls=self.exercise(n,lambda *a,**k:n.ready())
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0].args[0][1:],["launch",str(LAUNCH_FILE),
                                               "domain_id:=85","rviz:=false","with_sprayer:=true"])
        self.assertTrue(calls[0].kwargs["start_new_session"])
        self.assertEqual(calls[0].kwargs["env"]["ROS_DOMAIN_ID"],"85")

    def test_partial_graph_waits_without_launch(self):
        n=Node();n.peers=[("move_group","/")]
        self.assertEqual(self.exercise(n,lambda *a,**k:n.ready()),[])

    def test_unrelated_graph_refuses_start(self):
        n=Node();n.peers=[("other","/")]
        with self.assertRaisesRegex(RuntimeError,"timed out"):
            self.exercise(n,Mock(),timeout=0.)

    def test_wrong_domain_blocked(self):
        with patch.dict(sys.modules,{"rclpy":SimpleNamespace()}), patch.dict(os.environ,
                {"ROS_DOMAIN_ID":"25","ROS_LOCALHOST_ONLY":"1"}):
            with self.assertRaisesRegex(RuntimeError,"domain 85"):ensure_simulation(Node())


if __name__=="__main__":unittest.main()
