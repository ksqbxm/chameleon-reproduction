"""Start one owned container per preflighted node in an existing Slurm allocation."""
import argparse
import ipaddress
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys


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


def launch(args, hosts):
    out = args.output_dir
    if (not args.jobid.isdecimal() or len(set(hosts)) != len(hosts) or not all(hosts)
            or not out.is_absolute() or not args.cache_dir.is_absolute()
            or args.config.parent != out or not args.config.is_file()
            or not all((out / name).is_dir() for name in ("logs", "control"))):
        raise ValueError("expected precreated output, config and explicit allocation hosts")
    srun = ["srun", "--jobid=" + args.jobid, "--overlap", "--kill-on-bad-exit=1"]
    ip = subprocess.check_output(
        [*srun, "-N1", "-n1", "-w", hosts[0], "ip", "-4", "-o", "addr", "show", ENV["GLOO_SOCKET_IFNAME"]],
        text=True, stdin=subprocess.DEVNULL)
    head = str(ipaddress.IPv4Interface(ip.split("inet ", 1)[1].split()[0]).ip)
    command = [*srun, "--export=ALL", "-w", args.nodelist, "-N", str(len(hosts)), "-n", str(len(hosts)),
               "--ntasks-per-node=1", "python3", "-B", str(SCRIPT), *sys.argv[1:], "--node", head]
    # Keep the step-specific key out of process arguments, files and launch logs.
    env = dict(os.environ, CHAMELEON_CHAIN_KEY=secrets.token_hex(32))
    with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL) as step:
        previous = signal.signal(signal.SIGTERM, lambda *_: step.terminate())
        try:
            return step.wait()
        finally:
            if step.poll() is None:
                step.terminate()
            signal.signal(signal.SIGTERM, previous)


def on_node(args, hosts):
    host = os.environ["SLURMD_NODENAME"]
    index = hosts.index(host)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--jobid", required=True)
    parser.add_argument("--nodelist", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--node", help=argparse.SUPPRESS)
    parser.add_argument("--container", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    hosts = args.nodelist.split(",")
    if args.container:
        return in_container(args)
    if args.node:
        return on_node(args, hosts)
    return launch(args, hosts)


if __name__ == "__main__":
    raise SystemExit(main())
