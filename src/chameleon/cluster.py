"""Multi-node launch: one agent per node relays the existing control pipes to the controller."""

import argparse
from datetime import timedelta
import multiprocessing as mp
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, answer_challenge, deliver_challenge
import os
from pathlib import Path
import socket
import struct
import threading
import time
import traceback

from .process_control import child_process_leaks, terminate_processes, write_json_atomic


AUTHKEY_FILE = "cluster.authkey"
PROBE_TTL_S = 0.02
SIOCGIFADDR = 0x8915


def interface_address(interface: str) -> str:
    """Resolve this node's fabric address; a login node's address is never usable."""
    import fcntl

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        packed = fcntl.ioctl(probe.fileno(), SIOCGIFADDR,
                             struct.pack("256s", interface.encode("ascii")[:15]))
    return socket.inet_ntoa(packed[20:24])


def probe_name(host, pid) -> str:
    return f"cluster-probe-{host}-{pid}.json"


def controller_host(host=None, interface="eno1") -> str:
    return host or os.environ.get("CHAMELEON_CONTROLLER_HOST") or interface_address(interface)


def tcp_store(host, port, *, is_master, timeout):
    """Leave world_size unset so later generations reuse one server; some builds lack libuv."""
    import torch.distributed as dist

    options = dict(is_master=is_master, timeout=timeout)
    if is_master:
        options["wait_for_workers"] = False
    try:
        return dist.TCPStore(host, port, **options)
    except RuntimeError as error:
        if "libuv" not in str(error):
            raise
        return dist.TCPStore(host, port, use_libuv=False, **options)


def _write_authkey(path: Path, key: bytes) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(key.hex(), encoding="ascii")
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def _read_authkey(path: Path, deadline: float) -> bytes:
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"cluster authkey {path} never appeared")
        time.sleep(0.2)
    return bytes.fromhex(path.read_text(encoding="ascii").strip())


def _connect(host, port, authkey, deadline):
    """Agents may start before the controller binds, so retry until the deadline."""
    while True:
        try:
            return Client((host, port), authkey=authkey)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _receive(connection, deadline, label):
    if not connection.poll(max(0., deadline - time.monotonic())):
        raise TimeoutError(f"cluster {label} did not arrive within the launch timeout")
    return connection.recv()


def _relay_frames(source, sink):
    """Forward whole frames, so either peer can still choose recv_bytes() or recv()."""
    try:
        while True:
            sink.send_bytes(source.recv_bytes())
    except (EOFError, OSError, ValueError):
        pass
    finally:
        # Closing both ends propagates a killed worker's EOF to the controller, and vice versa.
        for end in (source, sink):
            try:
                end.close()
            except OSError:
                pass


def _start_relay(pipe, remote):
    for source, sink in ((pipe, remote), (remote, pipe)):
        threading.Thread(target=_relay_frames, args=(source, sink), daemon=True).start()


def _device_count(override=None) -> int:
    if override is not None:
        return override
    try:
        import torch

        return torch.cuda.device_count()
    except BaseException:
        return 0


class NodeAgent:
    """Spawn and supervise this node's workers; the worker code itself is unchanged."""

    def __init__(self, host, port, authkey):
        self.host, self.port, self.authkey = host, port, authkey
        self.processes = {}
        self.baseline = {process.pid for process in mp.active_children()}

    def spawn(self, request):
        from .runtime import _runtime_worker

        context = mp.get_context("spawn")
        arguments, pending = request["args"], []
        for rank, index in zip(request["ranks"], request["device_indices"]):
            parent, child = context.Pipe()
            process = context.Process(target=_runtime_worker, args=(
                arguments["topology"], rank, arguments["device_kind"], arguments["backend"],
                arguments["dtype_name"], arguments["store_spec"], arguments["timeout_s"], child,
                arguments["origin"], arguments["lr"], arguments["weight_decay"],
                arguments["behavior"], arguments["directory"], arguments["capture_state"], index))
            try:
                process.start()
            finally:
                child.close()
            self.processes[rank] = process
            pending.append((rank, parent))
        return {"pids": {rank: self.processes[rank].pid for rank, _ in pending}}, pending

    def _workers(self):
        return {rank: {"pid": process.pid, "exitcode": process.exitcode, "alive": process.is_alive()}
                for rank, process in self.processes.items()}

    def handle(self, request):
        command = request["command"]
        if command == "probe":
            return {"workers": self._workers()}, []
        if command == "signal":
            if request["how"] not in ("kill", "terminate"):
                raise ValueError("agent signal must be kill or terminate")
            process = self.processes[request["rank"]]
            if process.is_alive():
                getattr(process, request["how"])()
            return {}, []
        if command == "join":
            process = self.processes[request["rank"]]
            process.join(request["timeout"])
            return {"exitcode": process.exitcode, "alive": process.is_alive()}, []
        if command == "audit":
            return {"node": socket.gethostname(), "workers": self._workers(),
                    "leaked_pids": child_process_leaks(
                        self.baseline,
                        owned_pids={p.pid for p in self.processes.values()})}, []
        if command == "spawn":
            return self.spawn(request)
        raise ValueError(f"unknown cluster agent command {command!r}")


def agent_main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chameleon.cluster")
    parser.add_argument("--controller", required=True, help="controller address as host:port")
    parser.add_argument("--authkey-file")
    parser.add_argument("--artifact-dir", default="artifacts/test-results")
    parser.add_argument("--devices", type=int, help="override this node's device count")
    parser.add_argument("--timeout-s", type=float, default=300.)
    arguments = parser.parse_args(argv)
    host, _, port = arguments.controller.rpartition(":")
    root = Path(arguments.artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    # The controller reads worker replies as files, so prove this node shares the directory.
    write_json_atomic(root / probe_name(socket.gethostname(), os.getpid()),
                      {"node": socket.gethostname(), "pid": os.getpid(),
                       "devices": _device_count(arguments.devices)})
    deadline = time.monotonic() + arguments.timeout_s
    authkey_path = Path(arguments.authkey_file or root / AUTHKEY_FILE)
    while True:
        authkey = _read_authkey(authkey_path, deadline)
        try:
            connection = _connect(host, int(port), authkey, deadline)
            break
        except AuthenticationError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
    agent = NodeAgent(host, int(port), authkey)
    try:
        connection.send({"role": "agent", "host": socket.gethostname(), "pid": os.getpid(),
                         "devices": _device_count(arguments.devices)})
        while True:
            try:
                request = connection.recv()
            except (EOFError, OSError):
                break
            if request["command"] == "shutdown":
                connection.send({})
                break
            try:
                reply, pending = agent.handle(request)
            except BaseException:
                connection.send({"error": traceback.format_exc()})
                continue
            connection.send(reply)
            # Relays open only after the reply, so the controller is free to accept them.
            relay_deadline = time.monotonic() + arguments.timeout_s
            for rank, pipe in pending:
                relay = _connect(agent.host, agent.port, authkey, relay_deadline)
                relay.send({"role": "relay", "rank": rank})
                _start_relay(pipe, relay)
    finally:
        terminate_processes(list(agent.processes.values()))
        connection.close()
    return 0


class _AgentChannel:
    def __init__(self, connection, hello):
        self.connection, self.host = connection, hello["host"]
        self.pid, self.devices = hello["pid"], hello["devices"]
        self.workers, self._probed = {}, 0.

    def request(self, payload, timeout):
        self.connection.send(payload)
        if not self.connection.poll(timeout):
            raise TimeoutError(f"cluster agent on {self.host} did not answer {payload['command']}")
        reply = self.connection.recv()
        if "error" in reply:
            raise RuntimeError(f"cluster agent on {self.host}: {reply['error']}")
        return reply

    def invalidate(self):
        self._probed = 0.

    def probe(self, timeout):
        """One request covers every rank on this node, so polling loops stay cheap."""
        if time.monotonic() - self._probed > PROBE_TTL_S:
            self.workers = {int(rank): row for rank, row
                            in self.request({"command": "probe"}, timeout)["workers"].items()}
            self._probed = time.monotonic()
        return self.workers


class RemoteProcess:
    """Only the process attributes runtime/process_control use, served by the node agent."""

    def __init__(self, agent, rank, pid, timeout_s):
        self._agent, self.rank, self.pid, self._timeout_s = agent, rank, pid, timeout_s
        self._exitcode = None

    def _row(self):
        if self._exitcode is not None:
            return {"pid": self.pid, "exitcode": self._exitcode, "alive": False}
        row = self._agent.probe(self._timeout_s)[self.rank]
        if row["exitcode"] is not None:
            self._exitcode = row["exitcode"]
        return row

    def is_alive(self):
        return self._row()["alive"]

    @property
    def exitcode(self):
        return self._row()["exitcode"]

    def _signal(self, how):
        self._agent.request({"command": "signal", "rank": self.rank, "how": how}, self._timeout_s)
        self._agent.invalidate()

    def kill(self):
        self._signal("kill")

    def terminate(self):
        self._signal("terminate")

    def join(self, timeout=None):
        row = self._agent.request({"command": "join", "rank": self.rank, "timeout": timeout},
                                  (timeout or 0.) + self._timeout_s)
        self._agent.invalidate()
        if row["exitcode"] is not None:
            self._exitcode = row["exitcode"]

    def close(self):
        return None


class ClusterLauncher:
    """Controller side: register agents, host the rendezvous store, own the relayed pipes."""

    def __init__(self, nodes: int, *, host=None, interface="eno1", port=29500, store_port=None,
                 authkey_file=None, artifact_dir="artifacts/test-results", timeout_s=300.):
        if type(nodes) is not int or nodes < 1:
            raise ValueError("cluster nodes must be an integer >= 1")
        self.nodes, self.port = nodes, port
        self.host = controller_host(host, interface)
        self.store_port = port + 1 if store_port is None else store_port
        self.timeout_s = timeout_s
        self.root = Path(artifact_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.authkey_path = Path(authkey_file) if authkey_file else self.root / AUTHKEY_FILE
        self._authkey = os.urandom(32)
        _write_authkey(self.authkey_path, self._authkey)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((self.host, self.port))
        self._socket.listen(128)
        self.agents, self._store = [], None

    def _accept(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("cluster launcher timed out waiting for a connection")
        self._socket.settimeout(remaining)
        client, _ = self._socket.accept()
        client.setblocking(True)
        connection = Connection(client.detach())
        deliver_challenge(connection, self._authkey)
        answer_challenge(connection, self._authkey)
        return connection

    def start(self):
        """Accept one agent per node and prove the working directory is actually shared."""
        deadline = time.monotonic() + self.timeout_s
        while len(self.agents) < self.nodes:
            connection = self._accept(deadline)
            hello = _receive(connection, deadline, "agent registration")
            if hello.get("role") != "agent":
                raise RuntimeError("cluster registration protocol mismatch")
            self.agents.append(_AgentChannel(connection, hello))
        missing = [agent.host for agent in self.agents if not self._probe(agent).exists()]
        if missing:
            raise RuntimeError(f"working directory {self.root} is not shared with {missing}; "
                               "multi-node runs read worker replies as files")
        return self

    def _probe(self, agent):
        return Path(self.root, probe_name(agent.host, agent.pid))

    def placement(self, world_size):
        """Block assignment: fill each node's cards in order, so rank order follows nodes."""
        plan = []
        for index, agent in enumerate(self.agents):
            for device in range(agent.devices):
                if len(plan) < world_size:
                    plan.append((index, device))
        if len(plan) < world_size:
            raise RuntimeError(f"cluster has {len(plan)} devices for {world_size} ranks")
        return plan

    def local_world_size(self, world_size):
        plan = self.placement(world_size)
        return max(sum(node == index for node, _ in plan) for index in range(len(self.agents)))

    def store_spec(self, prefix):
        """One controller-hosted TCPStore serves every generation through its own prefix."""
        if self._store is None:
            self._store = tcp_store(self.host, self.store_port, is_master=True,
                                    timeout=timedelta(seconds=self.timeout_s))
        return ("tcp", self.host, self.store_port, prefix)

    def spawn(self, arguments, world_size):
        plan = self.placement(world_size)
        groups = {}
        for rank, (node, device) in enumerate(plan):
            groups.setdefault(node, []).append((rank, device))
        deadline = time.monotonic() + self.timeout_s
        pids = {}
        for node, items in groups.items():
            reply = self.agents[node].request(
                {"command": "spawn", "ranks": [rank for rank, _ in items],
                 "device_indices": [device for _, device in items], "args": arguments},
                max(0., deadline - time.monotonic()))
            pids.update({int(rank): pid for rank, pid in reply["pids"].items()})
        connections = {}
        while len(connections) < world_size:
            connection = self._accept(deadline)
            hello = _receive(connection, deadline, "worker relay")
            if hello.get("role") != "relay" or hello["rank"] in connections:
                raise RuntimeError("cluster relay protocol mismatch")
            connections[hello["rank"]] = connection
        processes = [RemoteProcess(self.agents[plan[rank][0]], rank, pids[rank], self.timeout_s)
                     for rank in range(world_size)]
        return [connections[rank] for rank in range(world_size)], processes

    def audit(self):
        return [dict(agent.request({"command": "audit"}, self.timeout_s), devices=agent.devices)
                for agent in self.agents]

    def close(self):
        for agent in self.agents:
            try:
                agent.request({"command": "shutdown"}, self.timeout_s)
            except (OSError, EOFError, RuntimeError, TimeoutError):
                pass
            agent.connection.close()
            self._probe(agent).unlink(missing_ok=True)
        self.agents.clear()
        self._store = None
        self._socket.close()
        self.authkey_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(agent_main())
