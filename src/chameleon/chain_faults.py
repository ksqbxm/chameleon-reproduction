"""Frozen v2 draws are mapped only against the last committed training layout."""
import hashlib
import json
from pathlib import Path

from .eval_config import MODELS

# The 27B sweep point is a custom 32B-shaped model with narrower FFNs.
CHAIN_MODELS = {**MODELS, "27b": (64, 5120, 20480, 64)}

# SOFT 5358fc663b423f0dee5a85ab2128abdc1b8bc2c0, experiments/e2e_eval/faults/v2
MANIFEST_SHA256 = "5dd13dc5708ba05c4221e51b0a39cfe5e45f7c41fea0d6a9dfcf70da9bf2d13f"
GROUPS = {
    64: {"primary": ("A-11-w64", "B-11-w64")},
    128: {"primary": ("A-11-w128", "B-11-w128")},
    256: {"primary": ("A-11", "B-11"), "errorbars": ("A-22", "A-33")},
}


def scale_config(spec, world_size, *, model="14b"):
    cfg = dict(spec, world_size=world_size)
    cfg.update(cfg.pop("scales")[str(world_size)])
    if model != "14b":
        if world_size not in GROUPS or model not in CHAIN_MODELS:
            raise ValueError("the scaled smoke stays on the original 14B preset")
        layers, hidden, ffn, heads = CHAIN_MODELS[model]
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
    targets = map_fault(active, event["kind"], event["u"])
    failed = alive.intersection(targets)
    lost = world_size - len(alive) + len(failed)
    return dict(event, target_ranks=targets, failed_ranks=sorted(failed),
                previously_failed_ranks=sorted(set(targets) - alive), active_count_before=len(active),
                active_victims=sorted(failed & active), idle_victims=sorted(failed - active),
                positions=[dict(node_index=r // 8, local_gpu=r % 8) for r in sorted(failed)],
                cumulative_lost=lost, lost_fraction=lost / world_size)


def load_stream(cfg, name, destination=None):
    """Read the exact SOFT v2 bytes, including for the 16-card smoke."""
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
