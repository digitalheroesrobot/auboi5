"""Discover or start the dedicated planning-only AUBO simulation.

No driver, motion command, controller or scene update. Managed shutdown
replaces verified older dedicated launches and owns the fresh launch.
A live model and scene must still be verified by the analysis worker.
"""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import subprocess
import time

PUBLISHERS = ("auboi5_sim_joint_state_publisher", "auboi5_sim_robot_state_publisher")
LAUNCH_FILE = (Path(__file__).resolve().parents[1]/
               "src/auboi5_painting_moveit/launch/painting_simulation.launch.py")
REQUIRED = frozenset(("move_group", *PUBLISHERS))
SERVICES = frozenset(("/move_group/get_parameters", "/get_planning_scene",
                      "/apply_planning_scene", "/check_state_validity"))
# ROS 2 Humble's CLI daemon uses a domain-specific, random UUID suffix.
# Keep the old exact name for compatibility; do not ignore arbitrary peers.
CLI_DAEMON_NAME = re.compile(r"_ros2cli_daemon(?:_85(?:_[0-9a-fA-F]{32})?)?")


def simulation_cache():
    cache = Path.home()/".cache"/"auboi5"/"simulation"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    return cache


def dedicated_launch_command(argv, cwd):
    """Recognize only this workspace's AUBO simulation on domain 85."""
    if not argv:
        return False
    if Path(argv[0]).name.startswith("python") and len(argv) > 1:
        argv = argv[1:]
    if len(argv) < 3 or Path(argv[0]).name != "ros2" or argv[1] != "launch":
        return False
    args = argv[2:]
    if args[:2] == ["auboi5_painting_moveit", LAUNCH_FILE.name]:
        args = args[2:]
    else:
        workspace = LAUNCH_FILE.parents[3]
        allowed = {LAUNCH_FILE.resolve(),
                   (workspace/"install/auboi5_painting_moveit/share/auboi5_painting_moveit/launch"/LAUNCH_FILE.name).resolve(),
                   (workspace/"install/share/auboi5_painting_moveit/launch"/LAUNCH_FILE.name).resolve()}
        if (Path(cwd)/args[0]).resolve() not in allowed:
            return False
        args = args[1:]
    # The launch defaults to 85 and explicitly sets localhost-only.
    # Never signal another domain or an ambiguous invocation.
    domains = [a.split(":=", 1)[1] for a in args if a.startswith("domain_id:=")]
    return all(":=" in a and not a.startswith("-") for a in args) and domains in ([], ["85"])


def stop_previous_launches(stop, *, timeout=20.):
    """SIGINT verified same-user launchers, not arbitrary ROS nodes.

    pidfds pin the process identity across inspection and signaling, so a
    reused PID cannot cause an unrelated process to be signaled.
    """
    import select
    targets = []
    try:
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            stop()
            try:
                if proc.stat().st_uid != os.getuid():
                    continue
                fd = os.pidfd_open(int(proc.name))
            except (OSError, ValueError):
                continue
            try:
                argv = [os.fsdecode(a) for a in (proc/"cmdline").read_bytes().split(b"\0") if a]
                cwd = os.readlink(proc/"cwd")
                if not dedicated_launch_command(argv, cwd):
                    continue
                try:
                    signal.pidfd_send_signal(fd, signal.SIGINT)
                except ProcessLookupError:
                    continue
                print(f"[AUBO] Stopping older dedicated MoveIt launch PID {proc.name}.", flush=True)
                targets.append((fd, proc.name))
                fd = None
            except (OSError, ValueError):
                continue
            finally:
                if fd is not None:
                    os.close(fd)
        deadline = time.monotonic()+timeout
        for fd, pid in targets:
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            while not poller.poll(200):
                stop()
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Older AUBO launch PID {pid} did not stop. "
                                       "Close its original terminal before retrying.")
    finally:
        for fd, _ in targets:
            os.close(fd)


def graph_state(node):
    """Only auto-launch into an empty domain, never over an unrelated graph."""
    own = (node.get_name(), node.get_namespace())
    nodes = [tuple(n) for n in node.get_node_names_and_namespaces()]
    for name in REQUIRED:
        matches = [n for n in nodes if n[0] == name]
        if matches and matches != [(name, "/")]:
            raise RuntimeError(f"Duplicate or scoped AUBO planning node: {name} ({matches!r}). Restart the dedicated simulation with the current launch file.")
    if any(n == "controller_manager" for n, _ in nodes):
        raise RuntimeError("Controller manager detected; blocked")
    # A ROS CLI daemon and this discovery probe do not own the simulation.
    peers = [(name, ns) for name, ns in nodes if (name, ns) != own
             and not (ns == "/" and CLI_DAEMON_NAME.fullmatch(name))]
    if REQUIRED.issubset({n for n, ns in peers if ns == "/"}):
        services = {name for name, _ in node.get_service_names_and_types()}
        if SERVICES.issubset(services):
            return "ready"
    return "occupied" if peers else "empty"


def ensure_simulation(node, *, stop=lambda: None, timeout=90., discovery_grace=4.,
                      allow_launch=None, managed=False):
    import rclpy
    if os.environ.get("ROS_DOMAIN_ID") != "85" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("Use the dedicated localhost-only AUBO simulation domain 85")
    if allow_launch is None:
        allow_launch = os.environ.get("AUBO_MANAGED_SIMULATION") != "1"
    cache = simulation_cache()
    log_path = cache/"moveit.log"
    deadline = time.monotonic()+timeout
    empty_since = None
    launch = None
    previous_state = None
    # Retain this distinct lock in the launcher (not the analysis scene lock)
    # so another app cannot auto-launch while DDS discovery is still pending.
    try:
        with (cache/"domain-85.lock").open("a") as lock:
            while True:
                stop()
                state = graph_state(node)
                if managed and state != previous_state:
                    previous_state = state
                    if state == "occupied":
                        print(f"[AUBO] Waiting for domain 85 graph: {node.get_node_names_and_namespaces()!r}", flush=True)
                    elif state == "empty":
                        print("[AUBO] Domain 85 empty; checking for a stable discovery window.", flush=True)
                if launch is not None and launch.poll() is not None:
                    raise RuntimeError(f"AUBO MoveIt launch exited ({launch.returncode}). Check {log_path}")
                if state == "ready" and (not managed or launch is not None):
                    print("[AUBO] Dedicated MoveIt discovered on local domain 85; verifying model and scene next.", flush=True)
                    return launch
                now = time.monotonic()
                if now >= deadline:
                    raise RuntimeError(f"AUBO MoveIt discovery timed out (domain 85, graph {state}). "
                                       f"Discovered nodes: {node.get_node_names_and_namespaces()!r}. "
                                       f"Check {log_path}; an unverified or incomplete simulation must be stopped in its own terminal.")
                if state == "empty" and allow_launch:
                    if empty_since is None:
                        empty_since = now
                    if launch is None and now-empty_since >= discovery_grace:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            pass  # Another app is already launching; keep discovering.
                        else:
                            if graph_state(node) == "empty":
                                ros2 = shutil.which("ros2")
                                if not ros2:
                                    raise RuntimeError("ROS 2 launch unavailable. Source ROS and build/source the AUBO workspace.")
                                if not LAUNCH_FILE.is_file():
                                    raise RuntimeError(f"Missing current AUBO launch source: {LAUNCH_FILE}")
                                digest = hashlib.sha256(LAUNCH_FILE.read_bytes()).hexdigest()[:12]
                                env = dict(os.environ, ROS_DOMAIN_ID="85", ROS_LOCALHOST_ONLY="1")
                                with log_path.open("w") as log:
                                    launch = subprocess.Popen(
                                        [ros2, "launch", str(LAUNCH_FILE),
                                         "domain_id:=85", "rviz:=false", "with_sprayer:=true"],
                                        env=env, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=(lock.fileno(),))
                                print(f"[AUBO] Starting dedicated planning-only MoveIt (launch PID {launch.pid}, source {digest}). Log: {log_path}", flush=True)
                            else:
                                fcntl.flock(lock, fcntl.LOCK_UN)
                else:
                    empty_since = None
                rclpy.spin_once(node, timeout_sec=.2)
    except BaseException:
        if managed and launch is not None:
            stop_owned_launch(launch)
        raise


def stop_owned_launch(launch):
    """Gracefully shut down our own launch, never a discovered process."""
    if launch.poll() is None:
        launch.send_signal(signal.SIGINT)
        try:
            launch.wait(timeout=12.)
        except subprocess.TimeoutExpired:
            launch.terminate()
            try:
                launch.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                # The private session/group was created by our own Popen.
                if launch.poll() is None:
                    try:
                        os.killpg(launch.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                launch.wait(timeout=5.)


def supervise(parent_pid):
    """Stay alive with the GUI, clean the owned launch on close or parent exit."""
    import rclpy
    import uuid
    from rclpy.signals import SignalHandlerOptions
    if os.environ.get("ROS_DOMAIN_ID") != "85" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("Use the dedicated localhost-only AUBO simulation domain 85")
    if parent_pid != os.getppid():
        raise RuntimeError("AUBO simulation supervisor must be a direct GUI child")
    stopping = False
    def request_stop(*_):
        nonlocal stopping
        stopping = True
    def stop():
        if stopping or os.getppid() != parent_pid:
            raise InterruptedError("AUBO GUI closed")
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    launch = None
    # Held for the entire GUI lifetime, not just DDS discovery. A second GUI
    # must not stop the first GUI's app-owned simulation.
    with (simulation_cache()/"supervisor-85.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another AUBO GUI owns domain 85. Close it before starting a new session.")
        try:
            stop_previous_launches(stop)
            stop()
            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node("auboi5_discovery_"+uuid.uuid4().hex[:8])
            try:
                launch = ensure_simulation(node, stop=stop, allow_launch=True, managed=True)
            finally:
                node.destroy_node()
                rclpy.shutdown()
            if launch is None:
                raise RuntimeError("AUBO supervisor did not acquire its own MoveIt launch.")
            print("AUBO_SUPERVISOR_READY OWNED", flush=True)
            while True:
                stop()
                if launch.poll() is not None:
                    raise RuntimeError(f"Owned AUBO launch exited ({launch.returncode}); use START / CHECK")
                time.sleep(.2)
        except InterruptedError:
            pass
        finally:
            if launch is not None:
                stop_owned_launch(launch)
                print("[AUBO] Owned MoveIt stopped.", flush=True)


def probe(*, stop=lambda: None):
    """Run startup before long analysis budgets begin."""
    import rclpy
    import uuid
    rclpy.init(args=[])
    node = rclpy.create_node("auboi5_discovery_"+uuid.uuid4().hex[:8])
    try:
        ensure_simulation(node, stop=stop)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--supervise":
        supervise(int(sys.argv[2]))
    elif len(sys.argv)==1:
        probe()
    else:
        raise SystemExit("Usage: Aubo_Simulation.py [--supervise GUI_PID]")
