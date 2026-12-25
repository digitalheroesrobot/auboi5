"""Offline regression for the isolated MoveIt startup policy."""
import ast
import fcntl
import os
from pathlib import Path
import sys
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from Aubo_Simulation import (REQUIRED, SERVICES, LAUNCH_FILE, graph_state, ensure_simulation,
                             stop_owned_launch, supervise, dedicated_launch_command, stop_previous_launches)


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

    def test_humble_cli_daemon_does_not_occupy_domain(self):
        n=Node()
        daemon="_ros2cli_daemon_85_178f0abf9dad4b379aae49cc2945e9e0"
        n.peers=[(daemon,"/")]
        self.assertEqual(graph_state(n),"empty")
        n.ready()
        n.peers.append((daemon,"/"))
        self.assertEqual(graph_state(n),"ready")

    def test_daemon_filter_does_not_hide_real_conflicts(self):
        n=Node()
        daemon="_ros2cli_daemon_85_178f0abf9dad4b379aae49cc2945e9e0"
        for peer in (("unrelated","/"),("controller_manager_sim","/"),
                     ("_ros2cli_daemon_custom","/"),(daemon,"/other"),
                     (daemon.replace("_85_","_84_"),"/")):
            n.peers=[(daemon,"/"),peer]
            self.assertEqual(graph_state(n),"occupied")
        n.peers=[(daemon,"/"),("controller_manager","/")]
        with self.assertRaisesRegex(RuntimeError,"Controller manager"):
            graph_state(n)

    def test_managed_launch_starts_with_humble_daemon_present(self):
        n=Node()
        daemon=("_ros2cli_daemon_85_178f0abf9dad4b379aae49cc2945e9e0","/")
        n.peers=[daemon]
        def spin(*args,**kwargs):
            n.ready()
            n.peers.append(daemon)
        calls=self.exercise(n,spin,managed=True,allow_launch=True)
        self.assertEqual(len(calls),1)

    def test_managed_worker_never_starts_detached_launch(self):
        n=Node()
        with patch.dict(os.environ,{"AUBO_MANAGED_SIMULATION":"1"}):
            calls=self.exercise(n,lambda *a,**k:n.ready())
        self.assertEqual(calls,[])

    def test_managed_startup_cancellation_cleans_owned_launch(self):
        n=Node()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,
                {"ROS_DOMAIN_ID":"85","ROS_LOCALHOST_ONLY":"1"}), patch.dict(sys.modules,
                {"rclpy":SimpleNamespace(spin_once=Mock())}), patch("Aubo_Simulation.Path.home",
                return_value=Path(tmp)), patch("Aubo_Simulation.shutil.which",return_value="/opt/ros/humble/bin/ros2"), patch(
                "Aubo_Simulation.subprocess.Popen") as popen, patch("Aubo_Simulation.stop_owned_launch") as shutdown:
            popen.return_value.poll.return_value=None
            with self.assertRaises(InterruptedError):
                ensure_simulation(n,discovery_grace=0.,managed=True,allow_launch=True,
                    stop=Mock(side_effect=[None,InterruptedError("closed")]))
            shutdown.assert_called_once_with(popen.return_value)

    def test_stop_owned_launch_graceful_signal(self):
        launch=Mock()
        launch.poll.return_value=None
        stop_owned_launch(launch)
        launch.send_signal.assert_called_once_with(signal.SIGINT)
        launch.wait.assert_called_once_with(timeout=12.)
        launch.terminate.assert_not_called()

    def test_stop_owned_real_subprocess(self):
        # Real private process group; no ROS installation required.
        with subprocess.Popen([sys.executable,"-c",
                "import signal,time; signal.signal(signal.SIGINT,lambda *_:exit(0)); print('ready',flush=True); time.sleep(60)"],
                stdout=subprocess.PIPE,start_new_session=True,text=True) as child:
            self.assertEqual(child.stdout.readline().strip(),"ready")
            stop_owned_launch(child)
            self.assertEqual(child.returncode,0)

    def test_supervisor_parent_exit_cleans_fresh_launch(self):
        node=Mock()
        launch=Mock()
        launch.poll.return_value=None
        ros=SimpleNamespace(init=Mock(),create_node=Mock(return_value=node),shutdown=Mock())
        options=SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,
                {"ROS_DOMAIN_ID":"85","ROS_LOCALHOST_ONLY":"1"}), patch.dict(
                sys.modules,{"rclpy":ros,"rclpy.signals":options}), patch(
                "Aubo_Simulation.Path.home",return_value=Path(tmp)), patch(
                "Aubo_Simulation.os.getppid",side_effect=[99,99,100]), patch(
                "Aubo_Simulation.signal.signal"), patch(
                "Aubo_Simulation.stop_previous_launches") as cleanup, patch(
                "Aubo_Simulation.ensure_simulation",return_value=launch), patch(
                "Aubo_Simulation.stop_owned_launch") as shutdown:
            supervise(99)
            cleanup.assert_called_once()
            node.destroy_node.assert_called_once()
            shutdown.assert_called_once_with(launch)

    def test_second_gui_cannot_stop_first_gui_launch(self):
        ros=SimpleNamespace(init=Mock())
        options=SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,
                {"ROS_DOMAIN_ID":"85","ROS_LOCALHOST_ONLY":"1"}), patch.dict(
                sys.modules,{"rclpy":ros,"rclpy.signals":options}), patch(
                "Aubo_Simulation.Path.home",return_value=Path(tmp)), patch(
                "Aubo_Simulation.os.getppid",return_value=99), patch(
                "Aubo_Simulation.signal.signal"), patch(
                "Aubo_Simulation.stop_previous_launches") as cleanup:
            cache=Path(tmp)/".cache/auboi5/simulation"
            cache.mkdir(parents=True)
            with (cache/"supervisor-85.lock").open("a") as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,"Another AUBO GUI"):
                    supervise(99)
            cleanup.assert_not_called()
            ros.init.assert_not_called()

    def test_managed_startup_refuses_unowned_ready_graph(self):
        n=Node();n.ready()
        with self.assertRaisesRegex(RuntimeError,"unverified"):
            self.exercise(n,Mock(),timeout=0.,managed=True,allow_launch=True)

    def test_managed_startup_waits_until_old_graph_disappears(self):
        n=Node();n.ready()
        states=iter([[],[(s,"/") for s in REQUIRED]])
        def spin(*args,**kwargs):
            n.peers=next(states)
        calls=self.exercise(n,spin,managed=True,allow_launch=True)
        self.assertEqual(len(calls),1)

    def test_dedicated_launch_match(self):
        pkg=["/usr/bin/python3","/opt/ros/humble/bin/ros2","launch",
             "auboi5_painting_moveit",LAUNCH_FILE.name]
        source=["ros2","launch",str(LAUNCH_FILE)]
        for args in (pkg,pkg+["domain_id:=85","rviz:=false"],source):
            self.assertTrue(dedicated_launch_command(args,"/"))
        for args in (pkg+["domain_id:=25"],pkg+["domain_id:=85","domain_id:=85"],
                     ["ros2","launch","other",LAUNCH_FILE.name],
                     ["ros2","launch","/tmp/painting_simulation.launch.py"],
                     ["ros2","run","moveit_ros_move_group","move_group"]):
            self.assertFalse(dedicated_launch_command(args,"/"))

    def test_stale_launch_sigint_does_not_touch_other_domain(self):
        # Simulate real ros2 launcher argv via a harmless executable script.
        with tempfile.TemporaryDirectory() as tmp:
            ros2=Path(tmp)/"ros2"
            ros2.write_text("#!"+sys.executable+"\nimport signal,time\n"
                            "signal.signal(signal.SIGINT,lambda *_:exit(0))\n"
                            "print('ready',flush=True)\ntime.sleep(60)\n")
            ros2.chmod(0o700)
            args=[str(ros2),"launch",str(LAUNCH_FILE)]
            old=subprocess.Popen(args+["domain_id:=85"],stdout=subprocess.PIPE,text=True)
            other=subprocess.Popen(args+["domain_id:=84"],stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(old.stdout.readline().strip(),"ready")
                self.assertEqual(other.stdout.readline().strip(),"ready")
                stop_previous_launches(lambda:None,timeout=3.)
                self.assertEqual(old.wait(timeout=2),0)
                self.assertIsNone(other.poll())
            finally:
                for proc in (old,other):
                    if proc.poll() is None:proc.terminate()
                    proc.wait(timeout=2)
                    proc.stdout.close()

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
