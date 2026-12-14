"""SOFT workload validation and minimum-peak contiguous initial partitions."""
import os
from pathlib import Path

from .contracts import stable_hash
from .eval_io import external, file_hash, read, save
from .eval_record import POLICY_INTERVAL_S, WORLD_SIZES, applicable_intervals
from .eval_record import REFERENCE_INTERVALS as INTERVALS

ATOMIC = "atomic256"
LOCAL = Path(__file__).resolve().parents[2] / "contracts/8b"
CASES = {32: ("no_fault", "single_gpu"), 64: ("single_gpu",)}


def local_digest():
    return stable_hash({str(p.relative_to(LOCAL).as_posix()): read(p) for p in LOCAL.rglob("*.json")})


def check_local(cfg):
    if cfg.get("local_contract"):
        manifest = LOCAL / f"{cfg['world_size']}g/manifest.json"
        if (Path(cfg["reference_manifest"]) != manifest or file_hash(manifest) != cfg["manifest_sha256"]
                or local_digest() != cfg["contract_source_sha256"]):
            raise ValueError("changed local 8B contract")
        for row in cfg["matrix"]:
            spec = read(row["reference_spec"])
            if spec.get("_source") is None or spec["world_size"] != cfg["world_size"]:
                raise ValueError("expected pinned local 8B spec")
            validate_spec(spec)
            if stable_hash(spec) != row["reference_hash"] or row["D"] != POLICY_INTERVAL_S:
                raise ValueError("changed local workload or policy interval")


def reference_config():
    root = Path(os.environ.get("SOFT_REPO", Path(__file__).resolve().parents[3] / "SOFT"))
    return root / "experiments/e2e_eval/config.py"

MODELS = {"8b":(36,4096,12288,32), "14b":(40,5120,17408,40), "32b":(64,5120,25600,64)}
FIXED = {"single_gpu":[13], "same_node_double":[12,13], "cross_node_double":[13,29], "node_failure":list(range(8,16))}
IMAGE = "42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146"


def validate_spec(s, *, soft_root=None):
    c, m, name, w = s["contract"], s["model"], s["model_name"], s["world_size"]
    if "_source" in s:
        if (w not in CASES or s["case_id"] not in CASES[w] or s["mode"] != ATOMIC or name != "8b"
                or s != read(LOCAL / f"{w}g" / (s["case_id"] + ".json"))
                or s["config_id"] != stable_hash({k:v for k,v in s.items() if k != "config_id"})
                or s["workload_id"] != stable_hash(c) or s["env"].get("TORCH_COMPILE_DISABLE") != "1"):
            raise ValueError("invalid local 8B workload identity")
        return
    if s["mode"] == ATOMIC:
        # Use the versioned producer's validation, including the seeded physical trace.
        source = reference_config() if soft_root is None else Path(soft_root)/"experiments/e2e_eval/config.py"
        import runpy
        runpy.run_path(str(source))["validate_spec"](s)
        if s["method"] != "soft" or s["config_id"] != stable_hash({k:v for k,v in s.items() if k != "config_id"}):
            raise ValueError("invalid SOFT atomic reference identity")
        return
    if name not in MODELS or w not in (64,128,256) or s["method"] != "soft" or s["schema_version"] != 3:
        raise ValueError("expected a schema v3 SOFT reference spec for 64/128/256 devices")
    if tuple(m[k] for k in ("layers","hidden","ffn","heads")) != MODELS[name] or (m["groups"],m["kv"]) != (8,128):
        raise ValueError("reference model dimensions differ from agreed workload")
    tp, pp = {"8b":(8,4), "14b":(4,8), "32b":(8,8)}[name] if w==256 else ((8 if name=="32b" else 4),4)
    expected = dict(model={k:m[k] for k in ("layers","hidden","ffn","heads","groups","kv")}, model_name=name,
                    world_size=w, gbs=16*w//(tp*pp), mbs=1, seq_length=2048, dtype="bf16",
                    seed=s["seed"], tokenizer="/public/home/qianyj1/yuhui/models/Qwen3-8B",
                    data_path="/public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document",split="98,1,1",
                    recompute=dict(granularity="full",method="uniform",num_layers=1) if name!="8b" else None,
                    steady_window=dict(skip=2,take_last=5,minimum=3) if s["mode"]=="formal" else None,fault_trace_hash=stable_hash(s["faults"]),
                    measurement_semantics="compact-committed-batch-v3",
                    optimizer=dict(name="adam",lr=1e-5,min_lr=1e-6,betas=[.9,.999],eps=1e-8,weight_decay=.01,
                                   clip_grad=1,decay="cosine",warmup_iters=0,init_std=.02,hidden_dropout=.1,attention_dropout=.1),
                    architecture=dict(position="rope",rotary_base=1000000,attention="GQA",activation="swiglu",
                                      normalization="RMSNorm",qk_layernorm=True,bias_linear=False,tied_embeddings=False,
                                      attention_softmax_in_fp32=True))
    diffs = sorted(expected.keys() ^ c.keys() | {k for k in expected.keys() & c.keys() if expected[k] != c[k]})
    if diffs or s["gbs"] != expected["gbs"] or s["image"] != IMAGE:
        raise ValueError(f"reference workload mismatch: {diffs or ['gbs/image']}")
    if (m["tp"],m["pp"])!=(tp,pp) or type(s["recompute"]) is not bool or s["recompute"] != (name!="8b"):
        raise ValueError("reference parallel preset or full recompute mismatch")
    case, mode, events = s["case_id"], s["mode"], s["faults"]
    if mode not in ("formal","smoke") or case not in (*FIXED,"no_fault","continuous4"):
        raise ValueError("unknown case or mode")
    times = [6,14,22,30] if mode=="formal" else [3,7,11,15]
    times = times if case=="continuous4" else times[:int(case!="no_fault")]
    formal = mode == "formal"
    end = times[-1] + (6 if formal else 11) if times else (8 if formal else 20)
    if [e["iteration"] for e in events] != times or s["train_iters"] != end:
        raise ValueError("reference fault boundaries or training horizon mismatch")
    if s["checkpoint_interval"] != (4 if formal else 2):
        raise ValueError("reference checkpoint interval mismatch")
    seen = set()
    for i,e in enumerate(events):
        ranks=e["kill_ranks"]
        if (e["event_id"]!=i or len(ranks)!=len(set(ranks)) or any(type(r)!=int or not 8<=r<w or r in seen for r in ranks)
                or (len(ranks)!=1 if case=="continuous4" else ranks!=FIXED[case])):
            raise ValueError("invalid reference physical fault trace")
        seen.update(ranks)
    if case in ("same_node_double","cross_node_double","node_failure") and name!="14b":
        raise ValueError("case outside formal matrix")


def intervals(s):
    if s.get("mode") == ATOMIC:
        return (POLICY_INTERVAL_S,)
    if s["model_name"]=="14b":
        if s["case_id"]=="single_gpu":
            return INTERVALS
        if s["case_id"]=="continuous4":
            return INTERVALS[:-1]
    return (1800,)


def generate(manifest, world, model, output, dry=False):
    out, matrix = external(output), []
    if manifest is None:
        if world not in CASES:
            raise ValueError("local 8B evaluation requires --world-size 32 or 64")
        manifest = LOCAL / f"{world}g/manifest.json"
    manifest = Path(manifest).resolve()
    reference=read(manifest)
    local = manifest.is_relative_to(LOCAL)
    atomic = reference.get("mode") == ATOMIC
    if world is None:
        world = reference["world_size"]
    if (world not in (WORLD_SIZES if atomic else (64,128,256))
            or reference["schema_version"] != (4 if atomic else 3) or reference["world_size"]!=world):
        raise ValueError("reference manifest schema or world size mismatch")
    for path in reference["runs"]:
        if local:
            path = manifest.parent / path
        s=read(path)
        if s["world_size"]!=world:
            raise ValueError(f"reference world size differs from manifest: {path}")
        if s["method"]!="soft" or model and model!=s["model_name"]:
            continue
        if s["schema_version"] != reference["schema_version"] or s["mode"] != reference["mode"]:
            raise ValueError("reference run and manifest protocol differ")
        validate_spec(s)
        if atomic:
            applicable_intervals(s, POLICY_INTERVAL_S)
            if world < 256 and (s["model_name"] != "8b" or s["case_id"] not in ("no_fault", "single_gpu")):
                raise ValueError("small atomic matrix requires 8b no_fault and single_gpu")
        for duration in intervals(s):
            row = dict(reference_spec=str(Path(path).resolve()),reference_hash=stable_hash(s), D=duration,
                       run_id=f"chameleon-{s['model_name']}-{s['case_id']}-{s['mode']}-r{s['repeat_id']}-D{duration}")
            matrix.append(row)
    if not matrix or len({r["run_id"] for r in matrix})!=len(matrix):
        raise ValueError("empty or duplicate SOFT matrix")
    result = dict(schema_version=1,world_size=world,cluster=dict(nodes=world//8,controller_port=0,
                  controller_interface="eno1",timeout_s=900), matrix=matrix, output_dir=str(out))
    if atomic:
        expected = 2 if world < 256 else sum(6 if name == "14b" else 2 for name in MODELS if not model or name == model)
        if local:
            expected = len(CASES[world])
            result["local_contract"] = True
        if len(matrix) != expected:
            raise ValueError("incomplete atomic256 reference matrix")
        matrix.sort(key=lambda r: "14b-single_gpu-" not in r["run_id"])
        result.update(mode=ATOMIC, reference_manifest=str(Path(manifest).resolve()),
                      manifest_sha256=file_hash(manifest), contract_source_sha256=local_digest() if local else file_hash(reference_config()))
        check_local(result)
    if not dry:
        if (out/"config.json").exists():
            raise FileExistsError(out/"config.json")
        save(out/"config.json",result)
    return result


def layout_costs(c):
    import torch
    from .qwen import QwenStage
    from .model import model_module_order, parameter_inventory
    order = model_module_order(c)
    entries = parameter_inventory(QwenStage(c,order,"meta",torch.bfloat16))
    rows=[]
    for name in order:
        params = [p.numel for p in entries if p.module_id==name]
        n, h, s = sum(params), c.hidden_size, c.sequence_length
        # BF16 weights plus FP32 master, moments and accumulation buffers.
        state = dict(weights=2*n,master=4*n,moments=8*n,gradients=4*n,steps=4*len(params))
        if name.startswith("blocks."):
            activation = 2*s*(5*h+3*c.ffn+2*c.groups*c.kv+2*c.num_heads*c.kv)
            attention = 4*c.num_heads*s*s
            temporary = attention + activation if c.recompute else attention + 2*s*c.ffn
            activation = 2*s*h if c.recompute else activation + attention
        else:
            activation = s*(4*c.vocab_size if name=="lm_head" else 2*h)
            temporary = activation
        rows.append(dict(name=name,params=n,**state,static=sum(state.values()),activation=activation,
                         temporary=max(temporary,4*max(params)),communication=4*s*h,
                         recovery_reserve=2*s*h))
    return rows


def partition(rows, pp, ga, lower=False, *, nonempty=False):
    """Minimax recurrence; the tuple of cut positions breaks exact ties."""
    n=len(rows)
    prev={0:(0,())}
    for stage in range(pp):
        now={}
        for end in range(stage+1,n-(pp-stage-1)+1):
            total=acts=tmp=comm=reserve=0
            for start in range(end-1,stage-1,-1):
                r=rows[start]
                total+=r["static"]
                acts+=r["activation"]
                tmp=max(tmp,r["temporary"])
                comm=max(comm,r["communication"])
                reserve=max(reserve,r["recovery_reserve"])
                # Layout v2 requires a decoder block in each contiguous segment.
                # Attach embedding to block 0 and norm/head to the last block.
                if nonempty and (end == 1 or (end < n and end >= n-2)):
                    continue
                if start in prev:
                    peak=total if lower else total+acts*min(pp-stage,ga)+tmp+comm+reserve
                    entry=max(peak,prev[start][0]), (*prev[start][1],end)
                    if end not in now or entry<now[end]:
                        now[end]=entry
        prev=now
    peak,cuts=prev[n]
    return peak,[tuple(r["name"] for r in rows[a:b]) for a,b in zip((0,*cuts),cuts)]


def workload_contract(spec):
    ignored = {"fault_trace_hash"}
    if spec["contract"].get("measurement_semantics") == ATOMIC:
        ignored.add("steady_window")
    return {k:v for k,v in spec["contract"].items() if k not in ignored}


def check_reference_evidence(spec, evidence):
    path = Path(spec["output_dir"]) / "measurements" / "measurements.json"
    if path.is_file():
        reference = read(path)
        if reference["status"] in ("ok", "aborted"):
            identity = reference["evidence_identity"]
            for key in ("input_sha256", "effective_model", "sample_anchors", "runtime"):
                if not evidence.get(key) or evidence[key] != identity.get(key):
                    raise ValueError(f"SOFT and Chameleon {key} evidence differs: {path}")


def layout_group(spec, evidence):
    contract = workload_contract(spec)
    return stable_hash([contract, evidence["effective_model"], evidence["input_sha256"], evidence["runtime"]])


def candidates(rows,gbs,world,budget,group):
    for pp in range(1,min(len(rows),world)+1):
        dp=world//pp
        if world%pp or gbs%dp:
            continue
        ga=gbs//dp
        lower,_=partition(rows,pp,ga,True)
        peak,stages=partition(rows,pp,ga)
        yield dict(pp=pp,dp=dp,tp=1,ga=ga,stage_modules=stages,estimated_peak_bytes=peak,
                   static_lower_bound_bytes=lower,budget_bytes=budget,
                   layout_id=stable_hash([group,stages]),status="estimated_infeasible" if lower>budget else "unverified")
