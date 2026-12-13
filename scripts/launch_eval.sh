#!/usr/bin/env bash
set -euo pipefail
nodes=$1 config=$2 action=$3
shift 3
job= hosts= ip="" dry=0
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
[[ -n $out && -n $cache && -n $run_id && -f $config ]] || {
    echo "eval requires a config, run-id, absolute cache-dir and output-dir" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd -P)
soft=${SOFT_REPO:-$repo/../SOFT}
export PYTHONDONTWRITEBYTECODE=1
config=$(realpath "$config")
[[ $out == /* || $out == [A-Za-z]:/* ]] && [[ $cache == /* || $cache == [A-Za-z]:/* ]] || exit 2
out=$(realpath -m "$out")
[[ "$out/" != "$repo/"* && ! -e "$out/manifest.json" ]] || { echo "invalid or used run directory" >&2; exit 2; }
settings_text=$("${PYTHON:-python3}" - "$config" "$run_id" "$repo/src" "$soft" <<'PY'
import hashlib,json,sys,os,pathlib
sys.stdout.reconfigure(newline="\n")
c=json.load(open(sys.argv[1]))
r=next(r for r in c["matrix"] if r["run_id"]==sys.argv[2])
s=json.load(open(r["reference_spec"]))
if hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()!=r["reference_hash"]:
    raise ValueError("changed SOFT reference spec")
print(c["cluster"]["nodes"])
print(0)  # Discover the live controller port in this run's control directory.
print(c["cluster"]["timeout_s"])
print(s["mode"])
print(r["reference_spec"])
print(int(c.get("local_contract",False)))
if c.get("local_contract"):
    sys.path.insert(0,sys.argv[3])
    from chameleon.eval_config import check_local
    check_local(c)
elif s["mode"] == "atomic256":
    if c["world_size"] != s["world_size"] or c["cluster"]["nodes"] * 8 != c["world_size"]:
        raise ValueError("world size differs between the spec and launch configuration")
    for path, key in ((c["reference_manifest"], "manifest_sha256"),
            (pathlib.Path(sys.argv[4])/"experiments/e2e_eval/config.py", "contract_source_sha256")):
        if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() != c[key]:
            raise SystemExit("changed pinned SOFT reference")
for k,v in s["env"].items():
    print(f"{k}={v}")
PY
)
readarray -t settings <<< "$settings_text"
[[ ${settings[0]} == "$nodes" && ${#settings[@]} -gt 5 ]]
port=${settings[1]} timeout=${settings[2]}
mode=${settings[3]} spec=${settings[4]} local_contract=${settings[5]}
if ((local_contract)); then
    [[ $action != export ]] || exit 2
    mounts=(-v "$cache:$cache:ro")
    if ((!dry)); then
        for file in cache.json samples.json effective.json tokens.npy labels.npy loss_mask.npy position_ids.npy sample_ids.npy; do
            [[ -r $cache/$file ]] || { echo "missing shared cache file $cache/$file" >&2; exit 2; }
        done
    fi
else
    export SOFT_REPO="$soft"
    mounts=(-v "$soft:$soft:ro" -e "SOFT_REPO=$soft")
fi
if [[ $mode == atomic256 ]]; then
    [[ $image == 42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146 ]] || exit 2
    probe=("${PYTHON:-python3}" "$repo/scripts/atomic_launch.py" select "$out" "$nodes")
    if ((local_contract)); then probe+=(--local); fi
    if [[ -n $job ]]; then probe+=(--jobid "$job"); fi
    if [[ -n $hosts ]]; then probe+=(--nodelist "$hosts"); fi
    if ((dry)); then
        "${probe[@]}" --dry-run
        job=${job:-'<job-by-size-then-id>'}
        hosts="<${nodes}-sorted-idle-nodes>"
        node0='<first-idle-node>'
    else
        if ! selection=$("${probe[@]}"); then
            [[ $action == export ]] || "${PYTHON:-python3}" "$repo/src/chameleon/eval_record.py" "$config" "$run_id" "$out"
            exit 1
        fi
        read -r job hosts <<< "$selection"
        node0=${hosts%%,*}
    fi
else
    job=${job:-${SLURM_JOB_ID:-}}
    hosts=${hosts:-${SLURM_JOB_NODELIST:-}}
    [[ -n $job && -n $hosts ]] || exit 2
    probe=("${PYTHON:-python3}" "$soft/experiments/e2e_eval/preflight.py" "$job" "$hosts" "$nodes" "$out")
    if ((dry)); then
        "${probe[@]}" --dry-run
        node0='<first-node>'
    elif ! "${probe[@]}"; then
        "${PYTHON:-python3}" "$repo/src/chameleon/eval_record.py" "$config" "$run_id" "$out"
        exit 1
    else
        node0=$(scontrol show hostnames "$hosts" | awk 'NR==1{print}')
    fi
fi
if ((dry)); then ip=${ip:-'<node0-eno1>'}; fi
if [[ -z $ip && $action != export ]]; then
    ip=$(srun --jobid="$job" --overlap -w "$node0" -N1 -n1 ip -4 -o addr show eno1 < /dev/null | awk 'NR==1{split($4,a,"/");print a[1]}')
    [[ -n $ip ]]
fi
envs=()
for setting in "${settings[@]:6}"; do envs+=(-e "$setting"); done
if [[ $action == export ]]; then hosts=$node0; nodes=1; fi
cmd=(srun --jobid="$job" --overlap --kill-on-bad-exit=1 -w "$hosts" -N "$nodes" --ntasks-per-node=1
     bash -ec '
         wrapper=$1; mode=$2; hosts=$3; shift 3
         host=${SLURMD_NODENAME:-$(hostname -s)}
         idx=$SLURM_PROCID
         if [[ $mode == atomic256 ]]; then
             IFS=, read -ra ordered <<< "$hosts"
             for idx in "${!ordered[@]}"; do [[ ${ordered[idx]} != "$host" ]] || break; done
             [[ ${ordered[idx]} == "$host" ]] || exit 2
         fi
         exec bash "$wrapper" --rm --init -e "CHAMELEON_NODE_INDEX=$idx" -e "CHAMELEON_NODE_HOST=$host" "$@"
     ' bash "$repo/scripts/run_owned_container.sh" "$mode" "$hosts"
     --network=host --ipc=host --shm-size=64G --privileged --cap-add=SYS_PTRACE --security-opt seccomp=unconfined
     --ulimit memlock=-1:-1 --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --group-add video --group-add render
     -v /opt/hyhal:/opt/hyhal:ro -v /public/home/qianyj1:/public/home/qianyj1 -v "$repo:$repo:ro" -w "$repo"
     -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH="$repo/src" -e CHAMELEON_SKIP_CONTAINER_CHECK=1 -e "CHAMELEON_CONTROLLER_HOST=$ip"
     "${mounts[@]}" -e "CHAMELEON_EVAL_MODE=$mode"
     -e TRITON_CACHE_DIR=/tmp/chameleon/triton -e TORCHINDUCTOR_CACHE_DIR=/tmp/chameleon/inductor
     -e "CHAMELEON_IMAGE=$image" "${envs[@]}" "$image")
if [[ $mode == atomic256 ]]; then
    cmd+=(bash -ec '
        alloc=${PYTORCH_ALLOC_CONF:-},${PYTORCH_CUDA_ALLOC_CONF:-},${PYTORCH_HIP_ALLOC_CONF:-}
        alloc=${alloc//[[:space:]]/}
        [[ ${NCCL_SHM_DISABLE:-0} != 1 && ${alloc,,} != *expandable_segments:true* ]] ||
            { echo "incompatible atomic256 SHM or allocator environment" >&2; exit 2; }
        exec "$@"
    ' bash)
fi
if [[ $action == export ]]; then
    cmd+=(python -m chameleon eval-export-contract --spec "$spec" --soft-root "$soft" --output-dir "$cache" --reuse)
else
    cmd+=(bash -c '
       set -eu
       out=$1; address=$2; timeout=$3; cfg=$4; cache=$5; shift 5
       test -r "$cfg"
       mkdir -p "$out/attempts/0/nodes"
       agent=(python -m chameleon.cluster --controller "$address" --timeout-s "$timeout" --artifact-dir "$out/control")
       if ((CHAMELEON_NODE_INDEX)); then exec "${agent[@]}" >"$out/attempts/0/nodes/$CHAMELEON_NODE_INDEX.log" 2>&1; fi
       "${agent[@]}" >"$out/attempts/0/nodes/0.log" 2>&1 & agent_pid=$!
       trap '\''kill "$agent_pid" 2>/dev/null || true'\'' EXIT
       rc=0
       python -m chameleon eval --config "$cfg" "$@" >"$out/attempts/0/controller.log" 2>&1 || rc=$?
       if ((rc)) && [[ ! -f "$out/control/shutdown.json" ]]; then exit "$rc"; fi
       wait "$agent_pid"
       trap - EXIT
       exit "$rc"
     ' bash "$out" "$ip:$port" "$timeout" "$config" "$cache" "${extra[@]}")
    if [[ $mode == atomic256 ]]; then
        cmd=("${PYTHON:-python3}" "$repo/scripts/atomic_launch.py" supervise "$out" "$config" "$run_id" "${cmd[@]}")
    fi
fi
if ((dry)); then printf '%q ' "${cmd[@]}"; printf '\n'; else exec "${cmd[@]}" < /dev/null; fi
