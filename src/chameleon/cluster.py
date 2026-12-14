"""Multi-node launch: one agent per node relays the existing control pipes to the controller."""

import argparse
from datetime import timedelta
import errno
import hashlib
import hmac
import json
import multiprocessing as mp
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, answer_challenge, deliver_challenge, wait
import os
from pathlib import Path
from select import select
import socket
import threading
import time
import traceback

from .process_control import audit_tcp_ports, child_process_leaks, terminate_processes, write_json_atomic


AUTHKEY_FILE = "cluster.authkey"
PROBE_TTL_S = 0.02


def probe_name(host, pid) -> str:
    return f"cluster-probe-{host}-{pid}.json"


def controller_host(host=None) -> str:
    """launch_dcu.sh resolves the fabric address on node0; a login node's address is never usable."""
    resolved = host or os.environ.get("CHAMELEON_CONTROLLER_HOST")
    if not resolved:
        raise ValueError("cluster controller address is unset: give controller_host in the config "
                         "or CHAMELEON_CONTROLLER_HOST")
    return resolved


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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="ascii") as handle:
        handle.write(key.hex())
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    try:
        dfd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _read_authkey(path: Path, deadline: float) -> bytes:
    while True:
        try:
            if path.parent.exists():
                os.listdir(path.parent)
            if path.exists():
                data = path.read_text(encoding="ascii").strip()
                if data:
                    return bytes.fromhex(data)
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"cluster authkey {path} never appeared")
        time.sleep(0.2)


def _connect(host, port, authkey, deadline):
    """Agents may start before the controller binds, so retry until the deadline."""
    while True:
        try:
            return Client((host, port), authkey=authkey)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)


def _chain_key():
    """The launcher exports a fresh key to this step via Slurm and Docker environments."""
    if os.environ.get("CHAMELEON_EVAL_MODE") != "chain":
        return None
    key = bytes.fromhex(os.environ["CHAMELEON_CHAIN_KEY"])
    if len(key) != 32:
        raise ValueError("invalid chain launch key")
    return key


def _bootstrap_ports(key):
    digest = hashlib.sha256(b"bootstrap" + key).digest()
    return [15000 + int.from_bytes(digest[i:i+4], "big") % 16000 for i in range(0, 16, 4)]


def _bootstrap_listener(host, key, controller_port):
    for port in _bootstrap_ports(key):
        if port != controller_port:
            try:
                # create_server sets SO_REUSEADDR on POSIX.
                return socket.create_server((host, port), backlog=128)
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
    raise RuntimeError(f"no available bootstrap port on {host}")


def _endpoint_frame(key, port):
    data = port.to_bytes(2, "big")
    return data + hmac.digest(key, b"control:" + data, "sha256")


def _discover_endpoint(host, key, deadline):
    """Only accept an authenticated response for this run, even if another step owns a candidate."""
    ports = _bootstrap_ports(key)
    while time.monotonic() < deadline:
        for port in ports:
            try:
                with socket.create_connection((host, port), timeout=.5) as peer:
                    with peer.makefile("rb") as stream:
                        frame = stream.read(34)
                    actual = int.from_bytes(frame[:2], "big")
                    if actual and hmac.compare_digest(frame, _endpoint_frame(key, actual)):
                        return actual
            except OSError:
                pass
        time.sleep(.1)
    raise TimeoutError(f"no signed chain endpoint on {host}, candidates {ports}")


def _receive(connection, deadline, label):
    if not connection.poll(max(0., deadline - time.monotonic())):
        raise TimeoutError(f"cluster {label} did not arrive within the launch timeout")
    return connection.recv()


def _relay(pipe, remote):
    """Forward whole frames both ways, so either peer can still choose recv_bytes() or recv().

    One thread owns both ends: on Linux, closing a socket that another thread is blocked reading
    does not send FIN, so a killed worker's EOF would only reach the controller at its deadline.
    """
    peers = {pipe: remote, remote: pipe}
    try:
        while True:
            for source in wait(list(peers)):
                peers[source].send_bytes(source.recv_bytes())
    except (EOFError, OSError):
        pass
    finally:
        pipe.close()
        remote.close()


def _device_count(override=None) -> int:
    if override is not None:
        return override
    import torch

    return torch.cuda.device_count()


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
            old_cache = {}
            try:
                mode = os.environ.get("CHAMELEON_EVAL_MODE")
                if mode == "atomic256" or (mode == "chain" and arguments["device_kind"] == "cuda"):
                    # spawn inherits these before unpickling the model or importing torch.
                    for key, name in (("TRITON_CACHE_DIR","triton"), ("TORCHINDUCTOR_CACHE_DIR","inductor")):
                        old_cache[key] = os.environ.get(key)
                        os.environ[key] = f"/tmp/chameleon/rank-{rank}/{name}"
                process.start()
            finally:
                for key, value in old_cache.items():
                    if value is None:
                        os.environ.pop(key)
                    else:
                        os.environ[key] = value
                child.close()
            self.processes[rank] = process
            pending.append((rank, parent))
        return {"pids": {rank: self.processes[rank].pid for rank, _ in pending}}, pending

    def _workers(self):
        return {rank: {"pid": process.pid, "exitcode": process.exitcode, "alive": process.is_alive()}
                for rank, process in self.processes.items()}

    def handle(self, request):
        command = request["command"]
        if command == "calibrate":
            from .transfer_calibration import agent_calibration
            return agent_calibration(request), []
        if command == "capacity":
            import torch
            from .profiler import device_identity
            from .eval_io import verify_cache
            cache = Path(request["cache_dir"])
            # The login preflight already hashes every array. Check the pinned manifest
            # on each mount without reading all the arrays 32 times over NFS.
            digest = (hashlib.sha256((cache / "cache.json").read_bytes()).hexdigest()
                      if os.environ.get("CHAMELEON_EVAL_MODE") == "chain" else verify_cache(cache))
            return {"cache_manifest_sha256":digest,
                    "devices": [dict(index=i, free=int(free), total=int(total), identity=device_identity(torch.device("cuda",i)))
                                for i in range(torch.cuda.device_count())
                                for free,total in [torch.cuda.mem_get_info(i)]],
                    "host":socket.gethostname(), "allocation_node":os.environ.get("CHAMELEON_NODE_HOST"),
                    "node_index":os.environ.get("CHAMELEON_NODE_INDEX"), "hip":torch.version.hip, "torch":str(torch.__version__),
                    "rccl":torch.cuda.nccl.version() if torch.cuda.is_available() else None}, []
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


def _register_agent(arguments, host, port):
    deadline = time.monotonic() + arguments.timeout_s
    authkey = _chain_key()
    if authkey is not None:
        port = _discover_endpoint(host, authkey, deadline)
        return authkey, port, _connect(host, port, authkey, deadline)
    root = Path(arguments.artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Legacy runs still read worker replies as files.
    write_json_atomic(root / probe_name(socket.gethostname(), os.getpid()), {})
    if port == "0":
        while True:
            os.listdir(root)
            try:
                port = json.loads((root/"endpoint.json").read_text(encoding="utf-8"))["port"]
                break
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("controller did not publish its bound port")
                time.sleep(.2)
    authkey_path = Path(arguments.authkey_file or root / AUTHKEY_FILE)
    while True:
        authkey = _read_authkey(authkey_path, deadline)
        try:
            return authkey, int(port), _connect(host, int(port), authkey, deadline)
        except AuthenticationError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def agent_main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chameleon.cluster")
    parser.add_argument("--controller", required=True, help="host:0 discovers the bound controller port")
    parser.add_argument("--authkey-file")
    parser.add_argument("--artifact-dir", default="artifacts/test-results")
    parser.add_argument("--devices", type=int, help="override this node's device count")
    parser.add_argument("--timeout-s", type=float, default=300.)
    arguments = parser.parse_args(argv)
    host, _, port = arguments.controller.rpartition(":")
    devices = _device_count(arguments.devices)
    authkey, port, connection = _register_agent(arguments, host, port)
    agent = NodeAgent(host, port, authkey)
    try:
        node = (os.environ["CHAMELEON_NODE_HOST"] if os.environ.get("CHAMELEON_EVAL_MODE") == "chain"
                else socket.gethostname())
        connection.send({"role": "agent", "host": node, "pid": os.getpid(),
                         "devices": devices, "node_index":os.environ.get("CHAMELEON_NODE_INDEX")})
        while True:
            try:
                request = connection.recv()
            except (EOFError, OSError):
                break
            if request["command"] == "shutdown":
                workers = terminate_processes(list(agent.processes.values()))
                connection.send(dict(workers=workers, leaked_pids=child_process_leaks(agent.baseline)))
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
                threading.Thread(target=_relay, args=(pipe, relay), daemon=True).start()
    finally:
        terminate_processes(list(agent.processes.values()))
        connection.close()
    return 0


class _AgentChannel:
    def __init__(self, connection, hello):
        self.connection, self.host = connection, hello["host"]
        self.pid, self.devices = hello["pid"], hello["devices"]
        self.node_index = hello.get("node_index")
        self.workers, self._probed = {}, 0.

    def request(self, payload, timeout):
        self.connection.send(payload)
        if not self.connection.poll(timeout):
            # A late reply would answer the next request, so this channel is unusable from here on.
            self.connection.close()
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
        # Each node's container has its own PID namespace, so a process is (node, pid).
        self.node = agent.host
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

    def __init__(self, nodes: int, *, host=None, port=0, store_port=0,
                 authkey_file=None, artifact_dir="artifacts/test-results", timeout_s=300.):
        if type(nodes) is not int or nodes < 1:
            raise ValueError("cluster nodes must be an integer >= 1")
        self.nodes, self.port = nodes, port
        self.host = controller_host(host)
        self.store_port = store_port or 0
        self.timeout_s = timeout_s
        self.root = Path(artifact_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._authkey = _chain_key()
        self.chain = self._authkey is not None
        self.bootstrap_port = None
        # Bind before publishing the key, so a failed bind leaves no authkey behind.
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((self.host, self.port))
        self._socket.listen(128)
        self.port = self._socket.getsockname()[1]
        self.authkey_path = Path(authkey_file) if authkey_file else self.root / AUTHKEY_FILE
        if not self.chain:
            self._authkey = os.urandom(32)
            try:
                _write_authkey(self.authkey_path, self._authkey)
                write_json_atomic(self.root/"endpoint.json",dict(host=self.host,port=self.port),fsync=True)
            except BaseException:
                self._socket.close()
                self.authkey_path.unlink(missing_ok=True)
                raise
        self.agents, self._store = [], None

    def _accept(self, deadline):
        """Drop peers that fail the handshake, such as an agent holding a crashed run's authkey."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("cluster launcher timed out waiting for a connection")
            self._socket.settimeout(remaining)
            client, _ = self._socket.accept()
            client.setblocking(True)
            connection = Connection(client.detach())
            try:
                deliver_challenge(connection, self._authkey)
                answer_challenge(connection, self._authkey)
                return connection
            except (AuthenticationError, EOFError, OSError):
                connection.close()

    def _register(self, bootstrap=None):
        deadline = time.monotonic() + self.timeout_s
        while len(self.agents) < self.nodes:
            if bootstrap is not None:
                ready, _, _ = select([self._socket, bootstrap], [], [], max(0, deadline - time.monotonic()))
                if not ready:
                    raise TimeoutError(f"registered {len(self.agents)} of {self.nodes} chain agents")
                if bootstrap in ready:
                    with bootstrap.accept()[0] as peer:
                        try:
                            peer.sendall(_endpoint_frame(self._authkey, self.port))
                        except OSError:
                            pass
                if self._socket not in ready:
                    continue
            connection = self._accept(deadline)
            hello = _receive(connection, deadline, "agent registration")
            if hello.get("role") != "agent":
                raise RuntimeError("cluster registration protocol mismatch")
            self.agents.append(_AgentChannel(connection, hello))
        if any(agent.node_index is not None for agent in self.agents):
            if sorted(int(a.node_index) for a in self.agents) != list(range(self.nodes)):
                raise ValueError("agent node indices differ from Slurm placement")
            self.agents.sort(key=lambda a:int(a.node_index))

    def start(self):
        """Keep the kernel-assigned port bound throughout endpoint discovery and registration."""
        if self.chain:
            with _bootstrap_listener(self.host, self._authkey, self.port) as server:
                self.bootstrap_port = server.getsockname()[1]
                self._register(server)
            if any(a.node_index is None or a.devices != 8 for a in self.agents):
                raise ValueError("chain requires 8 devices per indexed Slurm node")
            if len({a.host for a in self.agents}) != self.nodes:
                raise ValueError("duplicate chain node")
            return self
        self._register()
        try:
            list(self.root.iterdir())
        except OSError:
            pass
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

    def store_spec(self, prefix):
        """One controller-hosted TCPStore serves every generation through its own prefix."""
        if self._store is None:
            self._store = tcp_store(self.host, self.store_port, is_master=True,
                                    timeout=timedelta(seconds=self.timeout_s))
            self.store_port = self._store.port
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
            self.agents[node].invalidate()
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
        if self._socket.fileno() == -1:
            return
        nodes = []
        for agent in self.agents:
            try:
                result = agent.request({"command": "shutdown"}, self.timeout_s)
                nodes.append(dict(host=agent.host,pid=agent.pid,**result))
            except (OSError, EOFError, RuntimeError, TimeoutError) as error:
                nodes.append(dict(host=agent.host,pid=agent.pid,error=str(error)))
            agent.connection.close()
            if not self.chain:
                self._probe(agent).unlink(missing_ok=True)
        self.agents.clear()
        ports = [self.port] + ([self.store_port] if self._store is not None else [])
        if self.bootstrap_port:
            ports.append(self.bootstrap_port)
        self._store = None
        self._socket.close()
        if not self.chain:
            self.authkey_path.unlink(missing_ok=True)
            (self.root/"endpoint.json").unlink(missing_ok=True)
        deadline = time.monotonic()+5
        while True:
            listening,reusable = audit_tcp_ports(ports,self.host)
            if (not listening and reusable) or time.monotonic() >= deadline:
                break
            time.sleep(.05)
        clean = (len(nodes)==self.nodes and not listening and reusable and
                 all("error" not in n and not n["leaked_pids"] and
                     all(not w["alive"] and w["exitcode"] is not None for w in n["workers"]) for n in nodes))
        report = dict(clean=clean,host=self.host,ports=ports,port_listening=listening,
                      port_reusable=reusable,agents=nodes)
        write_json_atomic(self.root/"shutdown.json",report,fsync=True)
        return report


if __name__ == "__main__":
    raise SystemExit(agent_main())
