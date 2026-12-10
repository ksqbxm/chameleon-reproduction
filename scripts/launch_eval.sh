#!/usr/bin/env bash
set -euo pipefail
nodes=$1 config=$2
shift 3
job=${SLURM_JOB_ID:-} hosts=${SLURM_JOB_NODELIST:-} ip="" dry=0
image=${CHAMELEON_IMAGE:-42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146}
while (($#)); do
    case $1 in
        --jobid) job=$2; shift 2;;
        -w|--nodelist) hosts=$2; shift 2;;
        --head-ip) ip=$2; shift 2;;
        --image) image=$2; shift 2;;
        --dry-run) dry=1; shift;;
        --) shift; break;;
        *) echo "unknown launch option $1" >&2; exit 2;;
    esac
done
extra=("$@")
out= cache= run_id=
for ((i=0;i<${#extra[@]};i++)); do
    case ${extra[i]} in
        --output-dir) out=${extra[i+1]} ;;
        --cache-dir) cache=${extra[i+1]} ;;
        --run-id) run_id=${extra[i+1]} ;;
        --dry-run) dry=1 ;;
    esac
done
[[ -n $job && -n $hosts && $out == /* && $cache == /* && -n $run_id && -f $config ]] || {
    echo "eval requires existing allocation, nodelist, config, run-id, absolute cache-dir and output-dir" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd -P)
config=$(realpath "$config")
out=$(realpath -m "$out")
[[ "$out/" != "$repo/"* && ! -e "$out/manifest.json" ]] || { echo "invalid or used run directory" >&2; exit 2; }
readarray -t settings < <("${PYTHON:-python3}" - "$config" "$run_id" <<'PY'
import hashlib,json,sys
sys.stdout.reconfigure(newline="\n")
c=json.load(open(sys.argv[1]))
r=next(r for r in c["matrix"] if r["run_id"]==sys.argv[2])
s=json.load(open(r["reference_spec"]))
if hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()!=r["reference_hash"]:
    raise ValueError("changed SOFT reference spec")
print(c["cluster"]["nodes"])
print(c["cluster"]["controller_port"])
print(c["cluster"]["timeout_s"])
for k,v in s["env"].items():
    print(f"{k}={v}")
PY
)
[[ ${settings[0]} == "$nodes" ]]
port=${settings[1]} timeout=${settings[2]}
probe=("${PYTHON:-python3}" "${SOFT_REPO:-$repo/../SOFT}/experiments/e2e_eval/preflight.py" "$job" "$hosts" "$nodes" "$out")
if ((dry)); then
    "${probe[@]}" --dry-run
    ip=${ip:-'<node0-eno1>'}
else
    if ! "${probe[@]}"; then
        "${PYTHON:-python3}" "$repo/src/chameleon/eval_record.py" "$config" "$run_id" "$out"
        exit 1
    fi
    mapfile -t ordered < <(scontrol show hostnames "$hosts")
    [[ ${#ordered[@]} -eq $nodes ]]
    if [[ -z "$ip" ]]; then
        ip=$(srun --jobid="$job" --overlap -w "${ordered[0]}" -N1 -n1 ip -4 -o addr show eno1 | awk 'NR==1{split($4,a,"/");print a[1]}')
    fi
    [[ -n $ip ]]
fi
envs=()
for setting in "${settings[@]:3}"; do envs+=(-e "$setting"); done
cmd=(srun --jobid="$job" --overlap --kill-on-bad-exit=1 -w "$hosts" -N "$nodes" --ntasks-per-node=1
     bash -c 'idx=$SLURM_NODEID; wrapper=$1; shift; exec bash "$wrapper" --rm --init -e "CHAMELEON_NODE_INDEX=$idx" -e "CHAMELEON_NODE_HOST=${SLURMD_NODENAME:-$(hostname)}" "$@"' bash "$repo/scripts/run_owned_container.sh"
     --network=host --ipc=host --shm-size=64G --privileged --cap-add=SYS_PTRACE --security-opt seccomp=unconfined
     --ulimit memlock=-1:-1 --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --group-add video --group-add render
     -v /opt/hyhal:/opt/hyhal:ro -v /public/home/qianyj1:/public/home/qianyj1 -v "$repo:$repo:ro" -w "$repo"
     -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$repo/src" -e CHAMELEON_SKIP_CONTAINER_CHECK=1 -e "CHAMELEON_CONTROLLER_HOST=$ip"
     -e "CHAMELEON_IMAGE=$image" "${envs[@]}" "$image" bash -c '
       set -eu
       out=$1; address=$2; timeout=$3; cfg=$4; cache=$5; shift 5
       test -r "$cfg"
       mkdir -p "$out/attempts/0/nodes"
       agent=(python -m chameleon.cluster --controller "$address" --timeout-s "$timeout" --artifact-dir "$out/control")
       if ((CHAMELEON_NODE_INDEX)); then exec "${agent[@]}" >"$out/attempts/0/nodes/$CHAMELEON_NODE_INDEX.log" 2>&1; fi
       "${agent[@]}" >"$out/attempts/0/nodes/0.log" 2>&1 & agent_pid=$!
       trap '\''kill "$agent_pid" 2>/dev/null || true'\'' EXIT
       python -m chameleon eval --config "$cfg" "$@" >"$out/attempts/0/controller.log" 2>&1
       wait "$agent_pid"
     ' bash "$out" "$ip:$port" "$timeout" "$config" "$cache" "${extra[@]}")
if ((dry)); then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}"; fi
