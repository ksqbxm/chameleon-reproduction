"""Resolve v2 draws or the fixed, single-event burst experiment."""
import hashlib
import json
from pathlib import Path

from .eval_config import MODELS

BURST_SHA256 = "bf979c56c70a57901f44a4284173369f3a4de90086f9146075d28984e05bfa39"
BURST_V3_SHA256 = "950458fe107e4dd042fd9561421a8767c1956a66698a703bcddc53f41d5061e4"
BURST_V5_SHA256 = "452b107c9bf618cc8b0589e9a55e56e9694cfde0ade622119433df0f85585bd7"
GPT_MODELS = ("g6b7", "g13b", "g30b")
# Independent TP1 starts for all four fault sizes at each scale.
GPT_INITIAL_PP = {64: 8, 128: 16, 256: 32}

# SOFT 5358fc663b423f0dee5a85ab2128abdc1b8bc2c0, experiments/e2e_eval/faults/v2
MANIFEST_SHA256 = "5dd13dc5708ba05c4221e51b0a39cfe5e45f7c41fea0d6a9dfcf70da9bf2d13f"
GROUPS = {
    64: {"primary": ("A-11-w64", "B-11-w64")},
    128: {"primary": ("A-11-w128", "B-11-w128")},
    256: {"primary": ("A-11", "B-11"), "errorbars": ("A-22", "A-33")},
}


def burst_contract(destination=None, *, digest=BURST_SHA256):
    files = {BURST_SHA256: "burst_v2.json", BURST_V3_SHA256: "burst_v3.json", BURST_V5_SHA256: "burst_v5.json"}
    if digest not in files:
        raise ValueError("unpinned burst contract")
    raw = (Path(__file__).resolve().parents[2] / "contracts" / files[digest]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("wrong shared burst contract digest")
    if destination is not None:
        destination.write_bytes(raw)
    return json.loads(raw)


def gpt_config(contract, model, world_size, pp):
    m = contract["model_specs"][model]
    if m["world_size"] != world_size:
        raise ValueError(f"{model} requires world size {m['world_size']}")
    if pp is None:
        pp = GPT_INITIAL_PP[world_size]
    if type(pp) is not int or not 1 <= pp <= m["layers"] or world_size % pp:
        raise ValueError("initial PP must divide the world size and fit the decoder layers")
    return dict(model=model, num_layers=m["layers"], hidden_size=m["hidden"], ffn=m["ffn"],
                num_heads=m["heads"], groups=m["groups"], kv=m["kv"], vocab_size=m["padded_vocab_size"],
                eps=m["eps"], qk_layernorm=m["qk_layernorm"], architecture=contract["architecture"],
                tokenizer=contract["tokenizer"], recompute=True,
                cache=m["cache"], sample_cycle=192000, seed=contract["seed"], sequence_length=contract["seq_length"],
                micro_batch_size=contract["mbs"], initial_steps=contract["initial_steps"],
                tp=1, pp=pp, dp=world_size // pp, gbs=4*world_size, dropout=.1, sequence_sha256=BURST_V5_SHA256)


def scale_config(spec, world_size, *, model="14b", initial_pp=None):
    cfg = dict(spec, world_size=world_size)
    cfg.update(cfg.pop("scales")[str(world_size)])
    if model in GPT_MODELS:
        cfg.update(gpt_config(burst_contract(digest=BURST_V5_SHA256), model, world_size, initial_pp))
        # Pin the model-specific export at login preflight, never reuse the 14B hashes.
        cfg.pop("cache_sha256")
        cfg.pop("sums_sha256")
        return cfg
    if initial_pp is not None:
        raise ValueError("initial PP override requires a GPT burst")
    if model != "14b":
        if world_size not in GROUPS or model not in MODELS:
            raise ValueError("the scaled smoke stays on the original 14B preset")
        layers, hidden, ffn, heads = MODELS[model]
        cfg.update(model=model, num_layers=layers, hidden_size=hidden, ffn=ffn, num_heads=heads)
    if cfg["pp"] * cfg["dp"] != world_size or cfg["gbs"] != 128 * cfg["dp"]:
        raise ValueError("inconsistent TP1 scale")
    return cfg


def map_fault(active_ranks, kind, u):
    if not 0 <= u < 1:
        raise ValueError("invalid selection value")
    active = set(active_ranks)
    if kind == "single_gpu":
        candidates = sorted(active - {0})
    elif kind == "node_failure":
        candidates = sorted({r // 8 for r in active} - {0})
    else:
        raise ValueError("unknown fault kind")
    if not candidates:
        raise ValueError("no eligible fault target")
    selected = candidates[int(u * len(candidates))]
    if kind == "single_gpu":
        return [selected]
    return list(range(selected * 8, selected * 8 + 8))


def resolve_event(event, active, alive, world_size):
    active, alive = set(active), set(alive)
    if not active <= alive <= set(range(world_size)) or (event["kind"] == "node_failure" and world_size % 8):
        raise ValueError("invalid physical membership")
    if "u" in event:
        targets = map_fault(active, event["kind"], event["u"])
    else:
        targets = event["target_ranks"]
        if not targets or 0 in targets or len(set(targets)) != len(targets) or not set(targets) <= active:
            raise ValueError("fixed burst victims must all be active non-control ranks")
    failed = alive.intersection(targets)
    lost = world_size - len(alive) + len(failed)
    return dict(event, target_ranks=targets, failed_ranks=sorted(failed),
                previously_failed_ranks=sorted(set(targets) - alive), active_count_before=len(active),
                active_victims=sorted(failed & active), idle_victims=sorted(failed - active),
                positions=[dict(node_index=r // 8, local_gpu=r % 8) for r in sorted(failed)],
                cumulative_lost=lost, lost_fraction=lost / world_size)


def load_stream(cfg, name, destination=None):
    """Archive the exact file used to choose each event."""
    if name.startswith("S"):
        digest = cfg.get("sequence_sha256", BURST_SHA256)
        contract = burst_contract(destination, digest=digest)
        scale = contract["scales"][str(cfg["world_size"])]
        if name not in scale["cases"] or cfg["model"] not in contract["models"]:
            raise ValueError("unsupported burst case or model at this scale")
        if any(cfg[k] != scale[k] for k in ("gbs", "mtti_s", "lr_decay_iters")):
            raise ValueError("burst workload differs from the frozen scale")
        if digest == BURST_V5_SHA256:
            m = contract["model_specs"][cfg["model"]]
            if (cfg["world_size"] != m["world_size"]
                    or cfg.get("padded_vocab_size", m["padded_vocab_size"]) != m["padded_vocab_size"]):
                raise ValueError("burst scale or vocabulary differs from the frozen GPT workload")
            if "num_layers" in cfg:
                expected = gpt_config(contract, cfg["model"], cfg["world_size"], cfg["pp"])
                if "train_iters" in cfg:
                    expected["train_iters"] = (contract["initial_steps"] + 1 + contract["aftershock_steps"]
                                               + contract["steady_steps"][1])
                if any(cfg.get(k) != v for k, v in expected.items()):
                    raise ValueError("burst model or inputs differ from the frozen GPT workload")
        elif "num_layers" in cfg and (
                tuple(cfg[k] for k in ("num_layers", "hidden_size", "ffn", "num_heads")) != MODELS[cfg["model"]]
                or (cfg["seed"], cfg["micro_batch_size"], cfg["sequence_length"], cfg["vocab_size"]) !=
                (contract["seed"], contract["mbs"], contract["seq_length"], contract["padded_vocab_size"])):
            raise ValueError("burst model or inputs differ from the frozen workload")
        cases = contract["cases"] if digest == BURST_SHA256 else scale["cases"]
        return dict(sequence_id=name, world_size=cfg["world_size"], events=cases[name])
    if cfg.get("model") in GPT_MODELS:
        raise ValueError("GPT requires a v5 burst case")
    root = Path(__file__).resolve().parents[2] / "configs/faults/v2"
    manifest = (root / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("wrong SOFT v2 SHA256SUMS digest")
    sums = {file: value for value, file in (line.split() for line in manifest.decode("ascii").splitlines())}
    path = root / f"{name}.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sums.get(path.name):
        raise ValueError(f"wrong SOFT v2 digest for {name}")
    stream = json.loads(raw)
    world = cfg["world_size"]
    if (stream["schema_version"] != 2 or stream["sequence_id"] != name
            or stream["world_size"] != world or stream["gpus_per_node"] != 8 or stream["repair"]
            or not stream["events"]):
        raise ValueError(f"invalid v2 stream for {name} at world size {world}")
    for index, event in enumerate(stream["events"], 1):
        if (event["fault_index"] != index or event["kind"] not in ("single_gpu", "node_failure")
                or not 0 <= event["u"] < 1 or not 0 <= event["offset"] < 1 or "failed_ranks" in event):
            raise ValueError(f"invalid v2 event {index} in {name}")
    if destination is not None:
        destination.write_bytes(raw)
    return stream
