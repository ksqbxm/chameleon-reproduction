"""Measured two-worker P2P and group startup costs, with bounded spawn cleanup."""

from datetime import timedelta
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import traceback

from .contracts import _finite, _integer, require_exact_fields
from .environment import validate_device
from .process_control import (ProcessAuditError, audit_tcp_ports, child_process_leaks,
                              close_processes, reserve_tcp_ports, terminate_processes,
                              wait_processes, write_json_atomic)


class CalibrationError(ProcessAuditError):
    pass


def _validate_sizes(sizes):
    if not isinstance(sizes, (tuple, list)) or not sizes:
        raise ValueError("tensor_bytes must be a nonempty sequence")
    for size in sizes:
        _integer("tensor_bytes", size)
    if len(set(sizes)) != len(sizes):
        raise ValueError("tensor_bytes must be unique")


def _calibration_worker(rank, device, backend, ports, directory, sizes, warmup,
                        iterations, timeout_s):
    import torch
    import torch.distributed as dist
    from .profiler import device_identity

    target = torch.device(f"cuda:{rank}" if device == "cuda" else "cpu")
    record = {"rank": rank, "worker_id": f"calibration-{rank}", "generation": 0,
              "pid": os.getpid(), "device_identity": None,
              "group_bootstrap_s": [], "transfers": []}
    try:
        if device == "cuda":
            torch.cuda.set_device(target)
        record["device_identity"] = device_identity(target)
        def initialize(port):
            timeout = timedelta(seconds=timeout_s)
            if isinstance(port, tuple):
                from .runtime import _make_store
                rendezvous = dict(store=_make_store(port, 2, timeout))
            else:
                rendezvous = dict(init_method=f"tcp://127.0.0.1:{port}")
            dist.init_process_group(backend, **rendezvous, rank=rank, world_size=2, timeout=timeout)
        initialize(ports[0])
        dist.barrier()
        if device == "cuda":
            torch.cuda.synchronize(target)
        for port in ports[1:]:
            start = time.monotonic()
            dist.destroy_process_group()
            initialize(port)
            # Force lazy communicator initialization; process-group construction alone is insufficient for NCCL.
            dist.barrier()
            if device == "cuda":
                torch.cuda.synchronize(target)
            record["group_bootstrap_s"].append(time.monotonic() - start)
        for size in sizes:
            value = torch.empty(size, dtype=torch.uint8, device=target)
            for source, destination in ((0, 1), (1, 0)):
                for iteration in range(warmup + iterations):
                    value.fill_(source + 1 if rank == source else 0)
                    dist.barrier()
                    if device == "cuda":
                        torch.cuda.synchronize(target)
                        start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        start_event.record()
                    start = time.monotonic()
                    if rank == source:
                        dist.send(value, dst=destination)
                    else:
                        dist.recv(value, src=source)
                    if device == "cuda":
                        end_event.record()
                        end_event.synchronize()
                    wall_s = time.monotonic() - start
                    execution_s = start_event.elapsed_time(end_event) / 1000 if device == "cuda" else wall_s
                    if not torch.equal(value, torch.full_like(value, source + 1)):
                        raise RuntimeError("P2P tensor contents differ from source")
                    if iteration >= warmup:
                        record["transfers"].append({"source": source, "destination": destination,
                                                    "tensor_bytes": size, "iteration": iteration - warmup,
                                                    "execution_time_s": execution_s, "wall_time_s": wall_s})
        record["verified"] = True
    except BaseException:
        record["error"] = traceback.format_exc()
        raise
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            write_json_atomic(Path(directory, f"rank-{rank}.json"), record)


def run_transfer_calibration(device: str, world_size: int = 2, *,
                             tensor_bytes: tuple[int, ...] = (64, 4096, 65536),
                             warmup: int = 2, iterations: int = 3, bootstrap_rounds: int = 2,
                             timeout_s: float = 60,
                             artifact_dir: str = "artifacts/test-results", external_output=False) -> dict:
    _integer("world_size", world_size)
    if world_size != 2:
        raise ValueError("transfer calibration requires exactly two real ranks")
    for name, value in (("warmup", warmup), ("iterations", iterations), ("bootstrap_rounds", bootstrap_rounds)):
        _integer(name, value, 0 if name == "warmup" else 1)
    _finite("timeout_s", timeout_s, positive=True)
    _validate_sizes(tensor_bytes)
    if Path(artifact_dir).is_absolute() and not external_output:
        raise ValueError("artifact_dir must be relative to the project working directory")
    backend = validate_device(device, world_size)
    root = Path(artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    ports = reserve_tcp_ports(bootstrap_rounds + 1)
    baseline = {p.pid for p in mp.active_children()}
    context = mp.get_context("spawn")
    processes, records, error = [], [], None
    audit = {"port": ports[-1]}
    with tempfile.TemporaryDirectory(prefix="calibration-", dir=root) as directory:
        audit["rendezvous_dir"] = directory
        deadline = time.monotonic() + timeout_s
        try:
            for rank in range(2):
                process = context.Process(target=_calibration_worker,
                    args=(rank, device, backend, ports, directory, tensor_bytes, warmup,
                          iterations, timeout_s))
                process.start()
                processes.append(process)
            wait_processes(processes, deadline, "calibration")
        except BaseException as exc:
            error = exc
        finally:
            audit["workers"] = terminate_processes(processes)
            audit["leaked_pids"] = child_process_leaks(baseline)
            records = [json.loads(path.read_text(encoding="utf-8"))
                       for path in sorted(Path(directory).glob("rank-*.json"))]
            close_processes(processes)
    audit["rendezvous_removed"] = not Path(audit["rendezvous_dir"]).exists()
    audit["port_listening"], audit["port_reusable"] = audit_tcp_ports(ports)
    audit["clean"] = (not audit["leaked_pids"] and audit["rendezvous_removed"]
                      and not audit["port_listening"] and audit["port_reusable"]
                      and all(not w["alive"] for w in audit["workers"]))
    if not audit["clean"]:
        error = RuntimeError(f"calibration resource cleanup failed; original error: {error}")
    report = {"schema_version": 1, "device": device, "backend": backend, "world_size": 2,
              "tensor_bytes": list(tensor_bytes), "iterations": iterations,
              "bootstrap_rounds": bootstrap_rounds, "records": records, "audit": audit,
              "error": str(error) if error else None}
    if not error:
        try:
            validate_calibration(report)
        except ValueError as exc:
            error = exc
            report["error"] = str(exc)
    Path(root, f"transfer-calibration-{device}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if error:
        raise CalibrationError(str(error), audit) from error
    return report


def agent_calibration(request):
    """One endpoint per agent. Read the result locally before returning it over the control pipe."""
    rank, timeout = request["rank"], request["timeout"]
    with tempfile.TemporaryDirectory(prefix="chameleon-p2p-") as directory:
        process = mp.get_context("spawn").Process(target=_calibration_worker, args=(
            rank, request["device"], request["backend"], request["stores"], directory,
            request["sizes"], 1, request["iterations"], timeout))
        process.start()
        try:
            wait_processes([process], time.monotonic()+timeout, "cross-node calibration")
        finally:
            worker, = terminate_processes([process])
            close_processes([process])
        record = json.loads(Path(directory,f"rank-{rank}.json").read_text(encoding="utf-8"))
        return dict(worker=worker, record=record)


def cross_node_calibration(launcher, device, sizes, world, *, iterations=3):
    from concurrent.futures import ThreadPoolExecutor
    _validate_sizes(sizes)
    if len(launcher.agents) < 2:
        raise ValueError("cross-node calibration requires two agents")
    backend = "nccl" if device=="cuda" else "gloo"
    stores = [launcher.store_spec(f"calibration-{i}") for i in range(2)]
    def endpoint(rank):
        return launcher.agents[rank].request(dict(command="calibrate", device=device, backend=backend,
            rank=rank, sizes=sizes, iterations=iterations, stores=stores, timeout=launcher.timeout_s),
            launcher.timeout_s+15)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(endpoint, (0,1)))
    placement = {f"physical-{i:03}":node for i,(node,_) in enumerate(launcher.placement(world))}
    report = dict(schema_version=2,device=device,backend=backend,world_size=2,tensor_bytes=list(sizes),
                  iterations=iterations,bootstrap_rounds=1,records=[r["record"] for r in results],
                  audit=dict(workers=[r["worker"] for r in results],worker_nodes=placement,
                             agents=[a.host for a in launcher.agents[:2]]),error=None)
    validate_calibration(report)
    return report


def validate_calibration(report: dict) -> None:
    from .profiler import validate_device_identity
    require_exact_fields(report, ("schema_version", "device", "backend", "world_size", "tensor_bytes", "iterations",
                                  "bootstrap_rounds", "records", "audit", "error"), "calibration")
    if (type(report["schema_version"]) is not int or report["schema_version"] not in (1,2)
            or type(report["world_size"]) is not int or report["world_size"] != 2
            or report["device"] not in ("cpu", "cuda")
            or report["backend"] != ("nccl" if report["device"] == "cuda" else "gloo")):
        raise ValueError("invalid calibration schema/device/backend")
    for name in ("iterations", "bootstrap_rounds"):
        _integer(name, report[name])
    sizes = report["tensor_bytes"]
    if not isinstance(sizes, list):
        raise ValueError("invalid calibrated tensor sizes")
    _validate_sizes(sizes)
    records = report["records"]
    if (not isinstance(records, list) or len(records) != 2
            or any(not isinstance(r, dict) for r in records)):
        raise ValueError("calibration requires records from two distinct real ranks")
    for record in records:
        require_exact_fields(record, ("rank", "worker_id", "generation", "pid", "device_identity",
                                      "group_bootstrap_s", "transfers", "verified"), "rank calibration")
        _integer("rank", record["rank"], 0)
        _integer("pid", record["pid"])
        _integer("generation", record["generation"], 0)
    remote = report["schema_version"] == 2
    if {r["rank"] for r in records} != {0, 1} or not remote and len({r["pid"] for r in records}) != 2:
        raise ValueError("calibration requires records from two distinct real ranks")
    audit = report["audit"]
    if remote:
        require_exact_fields(audit, ("workers","worker_nodes","agents"), "cross-node audit")
        if (len(audit["agents"]) != 2 or not {0,1} <= set(audit["worker_nodes"].values())
                or report["device"]=="cuda" and len(set(audit["agents"]))!=2):
            raise ValueError("invalid cross-node calibration placement")
    else:
        require_exact_fields(audit, ("port", "rendezvous_dir", "workers", "leaked_pids", "rendezvous_removed",
                                     "port_listening", "port_reusable", "clean"), "calibration audit")
    if not isinstance(audit["workers"], list) or len(audit["workers"]) != 2:
        raise ValueError("invalid calibration worker audit")
    for worker in audit["workers"]:
        require_exact_fields(worker, ("pid", "exitcode", "alive"), "worker audit")
        _integer("worker pid", worker["pid"])
        if worker["alive"] is not False or type(worker["exitcode"]) is not int or worker["exitcode"] != 0:
            raise ValueError("calibration workers must exit successfully")
    if remote:
        if report["error"] is not None or any(audit["workers"][r["rank"]]["pid"] != r["pid"] for r in records):
            raise ValueError("cross-node calibration endpoint mismatch")
    elif (report["error"] is not None or audit["clean"] is not True or audit["leaked_pids"]
            or not isinstance(audit["leaked_pids"], list)
            or audit["rendezvous_removed"] is not True or audit["port_listening"] is not False
            or audit["port_reusable"] is not True
            or {w["pid"] for w in audit["workers"]} != {r["pid"] for r in records}):
        raise ValueError("calibration failed or resources were not cleaned up")
    expected = {(src, dst, size, iteration) for src, dst in ((0, 1), (1, 0))
                for size in sizes for iteration in range(report["iterations"])}
    for record in records:
        validate_device_identity(record["device_identity"])
        if not isinstance(record["group_bootstrap_s"], list):
            raise ValueError("invalid group bootstrap samples")
        if (record["verified"] is not True or record["worker_id"] != f"calibration-{record['rank']}"
                or record["generation"] != 0 or record["device_identity"]["type"] != report["device"]
                or len(record["group_bootstrap_s"]) != report["bootstrap_rounds"]):
            raise ValueError("invalid rank calibration identity/bootstrap")
        if report["device"] == "cuda" and record["device_identity"]["index"] != record["rank"]:
            raise ValueError("CUDA ranks must use distinct real devices")
        for duration in record["group_bootstrap_s"]:
            _finite("group bootstrap", duration, positive=True)
        transfers = record["transfers"]
        if not isinstance(transfers, list):
            raise ValueError("invalid transfer sample list")
        observed = set()
        for row in transfers:
            require_exact_fields(row, ("source", "destination", "tensor_bytes", "iteration",
                                       "execution_time_s", "wall_time_s"), "transfer sample")
            for name in ("source", "destination", "iteration"):
                _integer(name, row[name], 0)
            _integer("tensor_bytes", row["tensor_bytes"])
            key = row["source"], row["destination"], row["tensor_bytes"], row["iteration"]
            if key in observed:
                raise ValueError("duplicate transfer sample")
            observed.add(key)
            _finite("P2P execution time", row["execution_time_s"])
            _finite("P2P wall time", row["wall_time_s"], positive=True)
        if observed != expected:
            raise ValueError("missing or unexpected transfer samples")
    devices = [r["device_identity"] for r in records]
    if (devices[0]["torch"] != devices[1]["torch"]
            or (report["device"] == "cpu" and devices[0] != devices[1])
            or (report["device"] == "cuda" and devices[0]["cuda"] != devices[1]["cuda"])):
        raise ValueError("calibration ranks must share the execution environment")


def calibration_times_s(report: dict) -> tuple[dict[tuple[int, int, int], float], float]:
    """Validate once and aggregate endpoint means for every measured size/direction."""
    validate_calibration(report)
    endpoints = []
    for record in report["records"]:
        totals = {}
        for row in record["transfers"]:
            key = row["source"], row["destination"], row["tensor_bytes"]
            totals[key] = totals.get(key, 0.) + row["execution_time_s"]
        endpoints.append({key: total / report["iterations"] for key, total in totals.items()})
    transfers = {key: max(endpoint[key] for endpoint in endpoints) for key in endpoints[0]}
    bootstrap = max(sum(r["group_bootstrap_s"]) / report["bootstrap_rounds"] for r in report["records"])
    return transfers, bootstrap


def transfer_time_s(report: dict, source: int, destination: int, tensor_bytes: int) -> float:
    """Use the slower measured endpoint mean; uncalibrated sizes require new measurements."""
    for name, value in (("source", source), ("destination", destination), ("tensor_bytes", tensor_bytes)):
        _integer(name, value, 1 if name == "tensor_bytes" else 0)
    transfers, _ = calibration_times_s(report)
    if (source, destination, tensor_bytes) not in transfers:
        raise ValueError("missing P2P calibration for this edge/tensor size")
    return transfers[source, destination, tensor_bytes]


def group_bootstrap_time_s(report: dict) -> float:
    _, bootstrap = calibration_times_s(report)
    return bootstrap
