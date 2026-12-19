"""Run one Slurm step per selected allocation, one owned container per node."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hmac
import ipaddress
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[1]

# SOFT e2b5d5c, experiments/e2e_eval/config.py ENV. NU flags have no effect
# on Chameleon's own planner or its transfer granularity.
ENV = dict(
    PYTHONUNBUFFERED="1", LAUNCH_BACKEND="torchrun", NU_DISABLE_SPLIT_GROUP="1",
    CUDA_DEVICE_MAX_CONNECTIONS="1", HSA_FORCE_FINE_GRAIN_PCIE="1", OMP_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false", NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1",
    NCCL_PXN_DISABLE="0", NCCL_PLUGIN_P2P="ib", NCCL_SOCKET_IFNAME="eno1",
    GLOO_SOCKET_IFNAME="eno1", NCCL_NET_PLUGIN="shca", RCCL_PXN_GPU_BALANCE="1",
    SHCA_DEBUG_MASK="0", SHCA_CMR_LOG_LEVEL="1", UCX_IB_NUM_PATHS="1",
    TORCH_COMPILE_DISABLE="1", NU_RECOVERY_WAVE_MB="64", NU_RECOVERY_SYNC_WAVES="0",
    NU_PREALLOC_VRAM_GB="36", NCCL_DEBUG="WARN", RCCL_DELAY_UNLINK_SHM="1",
)


def probe(script):
    # Capture the fabric IP in the idle probe, without a separate srun for the head.
    subprocess.run([sys.executable, script], stdin=subprocess.DEVNULL, check=True)
    ip = subprocess.check_output(["ip", "-4", "-o", "addr", "show", ENV["GLOO_SOCKET_IFNAME"]],
                                 text=True, stdin=subprocess.DEVNULL)
    address = ipaddress.IPv4Interface(ip.split("inet ", 1)[1].split()[0]).ip
    print("CHAMELEON_IP", os.environ["SLURMD_NODENAME"], address, flush=True)


def step_receipt(key, host, job, step_id):
    message = f"CHAMELEON_STEP {host} {job} {step_id}"
    return message + " " + hmac.digest(key.encode(), message.encode(), "sha256").hex()


def watch(proc, job, nodes, key, confirmed, log_path):
    # Only trust the wrapper on this srun's own pipe. Never query all steps of a shared job.
    with proc.stdout, log_path.open("a", encoding="utf-8", buffering=1) as log:
        for line in proc.stdout:
            if not line.startswith("CHAMELEON_STEP "):
                log.write(line)
                print(line, end="", flush=True)
                continue
            _, host, owner, step_id, _ = line.split()
            if (host not in nodes or job != owner or not re.fullmatch("[0-9]+", step_id)
                    or job in confirmed
                    or not hmac.compare_digest(line.strip(), step_receipt(key, host, job, step_id))):
                raise ValueError(f"invalid step receipt for job {job}")
            confirmed[job] = step_id
            receipt = f"STEP {job}.{step_id} {','.join(nodes)}"
            print(receipt, file=log)
            print(receipt, flush=True)
    code = proc.wait()
    if code or job not in confirmed:
        raise RuntimeError(f"srun {job}.{confirmed.get(job, '?')} exited {code}, check node logs")


def cancel_running(processes, confirmed, cleanup):
    # Another step can fail before a peer has even been allocated a step number.
    deadline = time.monotonic() + 2
    while any(p.poll() is None and j not in confirmed for j, p in processes.items()) and time.monotonic() < deadline:
        time.sleep(.05)
    for job, proc in processes.items():
        if proc.poll() is not None:
            continue
        target = f"{job}.{confirmed.get(job, '')}"
        if re.fullmatch(r"[1-9][0-9]*\.[0-9]+", target):
            try:
                cleanup[job] = "scancel_step_term"
                subprocess.run(["scancel", "--signal=TERM", target], stdin=subprocess.DEVNULL, check=True, timeout=10)
                continue
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Cannot cancel {target}: {error}", file=sys.stderr)
        cleanup[job] = "terminate_srun"
        proc.terminate()
    # Slurm TERM lets the node-local trap clean only the container it owns.
    deadline = time.monotonic() + 30
    for proc in processes.values():
        try:
            proc.wait(timeout=max(0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def launch(root, cfg, placement):
    hosts = cfg["nodes"]
    if (not hosts or hosts != sorted(placement) or len(hosts)*8 != cfg["world_size"]
            or not root.is_absolute() or not Path(cfg["cache"]).is_absolute()
            or not (root / "config.json").is_file()):
        raise ValueError("expected preflighted nodes and absolute paths")
    head = str(ipaddress.IPv4Address(placement[hosts[0]]["ip"]))
    groups = {}
    for host in hosts:
        groups.setdefault(placement[host]["jobid"], []).append(host)
    cross_job_smoke = cfg.get("sequence_id") == "smoke" and len(groups) == 2
    key = secrets.token_hex(32)
    env = dict(os.environ, CHAMELEON_CHAIN_KEY=key)
    processes, confirmed, cleanup = {}, {}, {}
    interrupted = None

    def stop(signum, _frame):
        nonlocal interrupted
        interrupted = signal.Signals(signum).name

    signals = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):
        signals.append(signal.SIGHUP)
    previous = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            pending = set()
            try:
                deadline = time.monotonic() + 900
                for job, nodes in groups.items():
                    if interrupted:
                        raise InterruptedError("chain launch interrupted")
                    command = ["srun", "--jobid=" + job, "--nodelist=" + ",".join(nodes),
                               "--overlap", "--kill-on-bad-exit=1", "--export=ALL",
                               "-N", str(len(nodes)), "-n", str(len(nodes)), "--ntasks-per-node=1",
                               "python3", "-B", str(SCRIPT), "--jobid", job, "--node", head,
                               "--nodelist", ",".join(hosts), "--config", str(root / "config.json"),
                               "--output-dir", str(root), "--image", cfg["image"], "--cache-dir", cfg["cache"]]
                    if cross_job_smoke:
                        command.append("--cross-job-smoke")
                    proc = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, start_new_session=True,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                    processes[job] = proc
                    pending.add(pool.submit(watch, proc, job, nodes, key, confirmed, root / "logs" / f"srun-{job}.log"))
                while pending:
                    done, pending = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                    if interrupted:
                        raise InterruptedError("chain launch interrupted")
                    if len(confirmed) < len(groups) and time.monotonic() >= deadline:
                        raise TimeoutError("Slurm step registration timed out")
            except BaseException:
                cancel_running(processes, confirmed, cleanup)
                raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for row in placement.values():
            job = row["jobid"]
            row.update(step_id=confirmed.get(job), exit_code=processes[job].poll() if job in processes else None,
                       launcher_signal=interrupted, cleanup_requested=cleanup.get(job))


def on_node(args, hosts):
    host = os.environ["SLURMD_NODENAME"]
    index = hosts.index(host)
    job = os.environ["SLURM_JOB_ID"]
    step_id = os.environ.get("SLURM_STEP_ID") or os.environ.get("SLURM_STEPID", "")
    if job != args.jobid or not re.fullmatch("[0-9]+", step_id):
        raise ValueError(f"unexpected step {job}.{step_id} on {host}")
    if os.environ["SLURM_PROCID"] == "0":
        print(step_receipt(os.environ["CHAMELEON_CHAIN_KEY"], host, job, step_id), flush=True)
    out, cache = args.output_dir, args.cache_dir
    settings = dict(ENV, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO / "src"),
                    CHAMELEON_EVAL_MODE="chain", CHAMELEON_SKIP_CONTAINER_CHECK="1",
                    CHAMELEON_CONTROLLER_HOST=args.node, CHAMELEON_CONTROL_DIR=str(out / "control"),
                    CHAMELEON_NODE_INDEX=str(index), CHAMELEON_NODE_HOST=host, CHAMELEON_IMAGE=args.image,
                    TRITON_CACHE_DIR="/tmp/chameleon/triton", TORCHINDUCTOR_CACHE_DIR="/tmp/chameleon/inductor")
    # Only mount this run writable. The wrapper cleans up precisely its own Docker CID.
    command = ["bash", str(SCRIPT.with_name("run_owned_container.sh")), "--rm", "--init",
               "--network=host", "--ipc=host", "--shm-size=64G", "--privileged",
               "--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined", "--ulimit", "memlock=-1:-1",
               "--device=/dev/kfd", "--device=/dev/mkfd", "--device=/dev/dri",
               "--group-add", "video", "--group-add", "render",
               "-v", "/opt/hyhal:/opt/hyhal:ro", "-v", f"{REPO}:{REPO}:ro", "-w", str(REPO),
               "-v", f"{cache}:{cache}:ro", "-v", f"{out}:{out}", "-e", "CHAMELEON_CHAIN_KEY"]
    for key, value in settings.items():
        command.extend(["-e", f"{key}={value}"])
    os.execvp("bash", [*command, args.image, "python", "-B", str(SCRIPT), *sys.argv[1:], "--container"])


def in_container(args):
    os.umask(0o022)
    index = int(os.environ["CHAMELEON_NODE_INDEX"])
    logs = args.output_dir / "logs"
    if args.cross_job_smoke:
        # The probe inherits this exact container's NU/NCCL settings and releases
        # all GPU contexts before the training agent starts.
        subprocess.run([sys.executable, "-B", str(SCRIPT.with_name("cross_job_smoke.py")),
                        str(logs / "cross-job-nccl.log")],
                       stdin=subprocess.DEVNULL, check=True, timeout=300)
    agent = [sys.executable, "-B", "-m", "chameleon.cluster", "--controller", args.node + ":0",
             "--artifact-dir", str(args.output_dir / "control"), "--timeout-s", str(args.timeout_s)]
    with (logs / f"agent-{index}.log").open("w") as stream:
        if index:
            os.dup2(stream.fileno(), 1)
            os.dup2(stream.fileno(), 2)
            os.execv(sys.executable, agent)
        local = subprocess.Popen(agent, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            command = [sys.executable, "-B", "-m", "chameleon.chain_run", "--config", str(args.config)]
            with (logs / "controller.log").open("wb") as log:
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL) as controller:
                    for line in controller.stdout:
                        log.write(line)
                        log.flush()
                        sys.stdout.buffer.write(line)
                        sys.stdout.buffer.flush()
            return controller.returncode or local.wait(timeout=60)
        finally:
            if local.poll() is None:
                local.terminate()
                try:
                    local.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    local.kill()
                    local.wait()


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        return probe(sys.argv[2])
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--jobid", required=True)
    parser.add_argument("--nodelist", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--node", required=True, help=argparse.SUPPRESS)
    parser.add_argument("--cross-job-smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--container", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    hosts = args.nodelist.split(",")
    if args.container:
        return in_container(args)
    return on_node(args, hosts)


if __name__ == "__main__":
    raise SystemExit(main())
