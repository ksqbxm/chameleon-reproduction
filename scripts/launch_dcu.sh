#!/usr/bin/env bash
# Launch a multi-node DCU run: one relay agent per node plus the controller, all in containers.
# Nothing runs on the login node except srun itself; HEAD_IP is resolved on node0.
set -euo pipefail

if [[ ${3:-} == eval ]]; then
    exec bash "$(dirname "$0")/launch_eval.sh" "$@"
fi

usage() {
    cat >&2 <<'USAGE'
usage: launch_dcu.sh <nodes> <config> <train|recover-demo> [options] [-- extra args]

options:
  -w, --nodelist <list>   Slurm nodelist (default: $SLURM_JOB_NODELIST)
  --jobid <id>            run inside an existing allocation (adds --overlap)
  --head-ip <ip>          skip detection and use this controller address
  --image <image>         container image (default: $CHAMELEON_IMAGE)
  --                      everything after this goes to the chameleon subcommand

example:
  launch_dcu.sh 4 configs/dcu_large.json recover-demo -w node[01-04] --jobid 12345 \
      -- --profile artifacts/dcu-profile.json --inter-fault-duration-s 600
USAGE
    exit 2
}

[ $# -ge 3 ] || usage
NODES="$1"; CONFIG="$2"; COMMAND="$3"; shift 3

NODELIST="${SLURM_JOB_NODELIST:-}"
JOBID="${SLURM_JOB_ID:-}"
HEAD_IP=""
IMAGE="${CHAMELEON_IMAGE:-}"
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        -w|--nodelist) NODELIST="$2"; shift 2;;
        --nodelist=*) NODELIST="${1#*=}"; shift;;
        --jobid) JOBID="$2"; shift 2;;
        --jobid=*) JOBID="${1#*=}"; shift;;
        --head-ip) HEAD_IP="$2"; shift 2;;
        --head-ip=*) HEAD_IP="${1#*=}"; shift;;
        --image) IMAGE="$2"; shift 2;;
        --image=*) IMAGE="${1#*=}"; shift;;
        --) shift; EXTRA=("$@"); break;;
        *) echo "launch_dcu.sh: unknown option $1" >&2; usage;;
    esac
done

[ -n "$NODELIST" ] || { echo "launch_dcu.sh: -w <nodelist> is required" >&2; exit 2; }
[ -n "$IMAGE" ] || { echo "launch_dcu.sh: --image <image> is required" >&2; exit 2; }
[ -f "$CONFIG" ] || { echo "launch_dcu.sh: no such config $CONFIG" >&2; exit 2; }

PYTHON="${PYTHON:-python3}"
read -r IFACE ARTIFACT_DIR TIMEOUT CONFIG_NODES <<EOC
$("$PYTHON" - "$CONFIG" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
cluster = config.get("cluster")
if cluster is None:
    raise SystemExit(f"{sys.argv[1]} has no cluster section; it is a single-node configuration")
print(cluster["controller_interface"], config["artifact_dir"],
      cluster["timeout_s"], cluster["nodes"])
PY
)
EOC

# A failed read leaves these empty; set -e cannot see inside the here-document.
[ -n "${IFACE:-}" ] && [ -n "${CONFIG_NODES:-}" ] || {
    echo "launch_dcu.sh: could not read the cluster section of $CONFIG" >&2; exit 2; }

[ "$NODES" = "$CONFIG_NODES" ] || {
    echo "launch_dcu.sh: $CONFIG declares $CONFIG_NODES nodes, not $NODES" >&2; exit 2; }

# Agents and controller are two sruns over the same nodes, so they must share one allocation.
SRUN_OPTS=()
if [ -n "$JOBID" ]; then
    SRUN_OPTS=(--jobid="$JOBID" --overlap)
else
    echo "launch_dcu.sh: warning - no --jobid and no \$SLURM_JOB_ID; run this inside salloc/sbatch" >&2
fi

NODE0="$(scontrol show hostnames "$NODELIST" | awk 'NR==1{print}')"
if [ -z "$HEAD_IP" ]; then
    # The login node's own address is never reachable as the controller.
    HEAD_IP="$(srun "${SRUN_OPTS[@]}" -N1 -n1 -w "$NODE0" \
        ip -4 -o addr show "$IFACE" < /dev/null | awk 'NR==1{split($4,a,"/");print a[1]}')"
fi
[ -n "$HEAD_IP" ] || { echo "launch_dcu.sh: could not resolve $IFACE on $NODE0" >&2; exit 1; }
mkdir -p "$ARTIFACT_DIR"
CONTROL_DIR=$(mktemp -d "$ARTIFACT_DIR/control-XXXXXXXX")
echo "launch_dcu.sh: controller on $NODE0, $NODES agents on $NODELIST, endpoint in $CONTROL_DIR" >&2

# memlock=-1 and --privileged are required for RDMA registration and /dev/kfd access.
# --init: python as PID 1 would ignore SIGTERM and never reap orphans, so containers outlive srun.
wrapper="$(cd "$(dirname "$0")" && pwd)/run_owned_container.sh"
DOCKER_OPTS=(--rm --init --network=host --ipc=host --privileged
    --shm-size=64G --ulimit memlock=-1:-1
    --group-add video --group-add render
    --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri
    -v /opt/hyhal:/opt/hyhal:ro -v "$PWD":"$PWD" -w "$PWD")
ENV_OPTS=(
    -e NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1"
    -e NCCL_SOCKET_IFNAME="$IFACE"
    -e GLOO_SOCKET_IFNAME="$IFACE"
    -e NCCL_NET_PLUGIN=shca
    -e NCCL_PXN_DISABLE=0
    -e NCCL_PLUGIN_P2P=ib
    -e RCCL_PXN_GPU_BALANCE=1
    -e RCCL_DELAY_UNLINK_SHM=1
    -e UCX_IB_NUM_PATHS=1
    -e HSA_FORCE_FINE_GRAIN_PCIE=1
    -e CHAMELEON_SKIP_CONTAINER_CHECK=1
    -e CHAMELEON_CONTROLLER_HOST="$HEAD_IP"
    -e CHAMELEON_CONTROL_DIR="$CONTROL_DIR"
    -e PYTHONPATH="$PWD/src")

# The only background jobs in this shell are its own two Slurm steps. Install
# the traps before starting either one, including the interval before $! is saved.
stop_steps() {
    local pid
    for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || true; done
}
trap stop_steps EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

srun "${SRUN_OPTS[@]}" --kill-on-bad-exit=1 -N "$NODES" --ntasks-per-node=1 -w "$NODELIST" \
    bash "$wrapper" "${DOCKER_OPTS[@]}" "${ENV_OPTS[@]}" "$IMAGE" \
    python -m chameleon.cluster --controller "$HEAD_IP:0" \
        --artifact-dir "$CONTROL_DIR" --timeout-s "$TIMEOUT" < /dev/null &
agents=$!

srun "${SRUN_OPTS[@]}" -N1 -n1 -w "$NODE0" \
    bash "$wrapper" "${DOCKER_OPTS[@]}" "${ENV_OPTS[@]}" "$IMAGE" \
    python -m chameleon "$COMMAND" --config "$CONFIG" "${EXTRA[@]+"${EXTRA[@]}"}" < /dev/null &
controller=$!
wait "$controller"
wait "$agents"
