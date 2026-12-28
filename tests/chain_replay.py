"""CPU-only planner check. The fixture is never a production profile."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chameleon.chain_faults import BURST_V3_SHA256, GROUPS, burst_contract, load_stream, resolve_event, scale_config
from chameleon.chain_run import center_for, physical, topology as make_topology
from chameleon.contracts import ClusterState, FailureEvent, WorkerIdentity, stable_hash
from chameleon.decision_center import RecoveryState
from chameleon.eval_config import layout_costs
from chameleon.model import parameter_inventory
from chameleon.plan_cache import PlanCache
from chameleon.qwen import QwenStage
from chameleon.runtime import DynamicTopology, ReroutingTopology
from chameleon.state_sources import StateTensor, WorkerInventory


def fixture(config, rows, cal):
    # SOFT gives TP1 regression coefficients, not Chameleon's per-module
    # snapshot. Approximate compute and message time for this CPU test only.
    modules, metrics, tensors = {}, {}, {}
    for r in rows:
        name = r["name"]
        modules[name] = dict(parameter_bytes=r["weights"], gradient_bytes=r["gradients"],
                             adamw_bytes=r["master"] + r["moments"] + r["steps"])
        tensors[name] = []
        metrics[f"modules.{name}.saved_activation_bytes"] = {"samples": [r["activation"]]}
        for field, k in (("forward", "fwd"), ("backward", "bwd")):
            timing = cal["compute"][k]
            if name.startswith("blocks."):
                us = timing["theta_us_per_layer"]["1"]
            elif name == "embedding":
                us = timing["delta_F_us"]["1"] + timing["delta_us"]["1"]
            else:
                us = (timing["delta_L_us"]["1"] + timing["delta_us"]["1"]) / 2
            metrics[f"modules.{name}.{field}_s"] = {"ema": us / 1e6}
    metrics["modules.loss_and_runtime.saved_activation_bytes"] = {"samples": [0]}
    meta = QwenStage(config, tuple(modules), "meta", torch.bfloat16)
    for p in parameter_inventory(meta):
        for kind in ("parameter", "step", "exp_avg", "exp_avg_sq", "master"):
            shape, size = ((), 4) if kind == "step" else (p.shape, 4*p.numel)
            dtype = "torch.bfloat16" if kind == "parameter" else "torch.float32"
            tensors[p.module_id].append(StateTensor(p.name, p.module_id, kind, shape, dtype,
                                                    p.nbytes if kind == "parameter" else size))
    identity = dict(config_hash=stable_hash(asdict(config)), model_hash="cpu-fixture",
                    module_order=tuple(modules), module_parameter_bytes={r["name"]: r["weights"] for r in rows})
    profile = dict(schema_version=4, metrics=metrics, identity=identity,
                   steps=[dict(step_id=1, trace=[], memory=dict(kind="fixture", modules=modules))],
                   calibrations=[dict(schema_version=1, tensor_bytes=[cal["comm"]["boundary_payload_bytes"]])])
    return profile, tensors


def replay(name, events, spec, cal):
    initial_steps = spec.get("initial_steps", 20)
    topology = make_topology(dict(spec, train_iters=initial_steps+9*len(events)))
    config = topology.config
    rows = layout_costs(config)
    profile, tensor_map = fixture(config, rows, cal)
    required = tuple(t for ts in tensor_map.values() for t in ts)
    stages = topology.layouts[0]
    layers = [sum(m.startswith("blocks.") for m in stage) for stage in stages]
    assert min(layers) >= 1 and sum(layers) == spec["num_layers"] and len(layers) == spec["pp"]
    if spec["model"] == "14b":
        assert layers == [1]*27 + [3]*4 + [1]
    print(name, spec["model"], "PP layers", layers, flush=True)
    steady, transient = (int(spec[k]*2**30) for k in ("budget_gib", "transient_gib"))
    world, cache = spec["world_size"], PlanCache()
    alive = set(range(world))
    center_for(topology, profile, cache, spec, 1).precompute_single_failures(topology, profile)
    for index, draw in enumerate(events):
        workers = topology.ranks
        owners = tuple(tuple(workers[r] if r is not None else None for r in ranks)
                       for ranks in topology.pipeline_ranks)
        active = {physical(w) for row in owners for w in row if w is not None}
        event = resolve_event(draw, active, alive, world)
        failed = tuple(w.worker_id for w in workers if physical(w) in event["active_victims"])
        alive.difference_update(event["target_ranks"])
        assert 0 in alive and world - len(alive) == event["cumulative_lost"]
        center = center_for(topology, profile, cache, spec, len(failed))
        step = initial_steps + 6*index
        inventories = tuple(WorkerInventory(w, step, tuple(t for m in stage for t in tensor_map[m]))
                            for pipeline, layout in zip(owners, topology.layouts)
                            for w, stage in zip(pipeline, layout) if w and w.worker_id not in failed)
        state = RecoveryState(ClusterState(workers, spec["gbs"], index, step), FailureEvent(failed, index, step),
                              topology.layouts, owners, topology.pipeline_micro_batches, required, inventories)
        candidate = center.select(state, profile, spec["mtti_s"]).candidate
        peak = max(s["peak_bytes"] for m in candidate.memory for s in m.stages)
        transition = candidate.derivation["estimated_transient_peak_bytes"]
        assert peak <= steady and transition <= transient
        workers = tuple(WorkerIdentity(w.worker_id, i, index+1)
                        for i, w in enumerate(state.survivor_state.workers))
        assert {physical(w) for w in workers} == alive
        new = ClusterState(workers, spec["gbs"], index+1, step)
        if candidate.policy == "dynamic":
            manifest = candidate.execution
            topology = DynamicTopology.from_plan(manifest.plan, config, state=new, assignments=manifest.assignments)
        else:
            ranks = {w.worker_id: w.rank for w in workers}
            topology = ReroutingTopology(new, config, topology.layouts[0], topology.pipeline_micro_batches,
                                         tuple(tuple(ranks.get(w.worker_id) if w else None for w in row)
                                               for row in owners))
        print(name, index+1, candidate.policy, len(workers), round(peak/2**30, 3), round(transition/2**30, 3),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cal14", type=Path, help="original 14B v2 fixture")
    source.add_argument("--burst", type=Path, help="same-model SOFT calibration JSON for burst checks")
    source.add_argument("--control-calibration", type=Path, help="SOFT 8B or 32B timing fixture for A-11")
    parser.add_argument("--world-size", type=int, choices=GROUPS)
    parser.add_argument("--burst-v3", action="store_true", help="check four independent bursts per scale")
    args = parser.parse_args()
    if args.burst_v3 and not args.burst:
        parser.error("--burst-v3 requires --burst with a same-model timing fixture")
    if not __debug__ or bool(args.world_size) != bool(args.control_calibration):
        parser.error("enable assertions and specify --world-size with --control-calibration only")
    data = (args.burst or args.control_calibration or args.cal14).read_bytes()
    cal = json.loads(data)
    model = "14b" if args.cal14 else cal["model_name"]
    if args.control_calibration and model not in ("8b", "32b"):
        parser.error("A-11 model controls require an 8B or 32B timing fixture")
    expected = {
        "8b": "cebff1e61e2f6966166155300c596f9e8899521dd9a4a97feea71c17c1003dd3",
        "14b": "fa29c191626153005666db2869ba6398cdc89363d2abff0bcfe8cd18c7571285",
        "32b": "c350833c3fdaa93fa1b3ad35de6038ef61b52d298db034bb5d8a0ee917bf3968",
    }
    if args.burst:
        expected["14b"] = "e517c8eff0099a7a259cb916f9e700d926a70eb6e1eb6c582d66e572eac021e8"
    assert hashlib.sha256(data).hexdigest() == expected[model]
    spec = json.loads((ROOT / "configs/chain_14b.json").read_bytes())
    size = cal["comm"]["boundary_payload_bytes"]
    seconds = size/cal["comm"]["p2p_inter_bytes_per_s"] + cal["comm"]["link_inter_us"]/1e6
    curve = {(a, 1-a, size): seconds for a in (0, 1)}
    # Only the external snapshot/calibration readers are substituted. Exercise the
    # real Eq. 8 selector, partitioning, ownership, assignment, and both HBM checks.
    count = 0
    with patch("chameleon.estimators.validate_snapshot", new=lambda *_: None), \
            patch("chameleon.restorer.validate_snapshot", new=lambda *_: None), \
            patch("chameleon.restorer.calibration_times_s", new=lambda _: (curve, 0.)):
        for world in ([args.world_size] if args.world_size else GROUPS):
            cfg = scale_config(spec, world, model=model)
            if args.burst_v3:
                cfg["sequence_sha256"] = BURST_V3_SHA256
                for name in burst_contract(digest=BURST_V3_SHA256)["scales"][str(world)]["cases"]:
                    events = load_stream(cfg, name)["events"]
                    assert len(events) == 1 and len(events[0]["target_ranks"]) == int(name[1:])
                    replay(f"w{world}-{name}", events, cfg, cal)
                    count += 1
                continue
            if args.burst:
                name = f"S{world//8}"
                events = load_stream(cfg, name)["events"]
                assert len(events) == 1 and len(events[0]["target_ranks"]) == world//8
                replay(name, events, cfg, cal)
                count += 1
                continue
            groups = [GROUPS[world]["primary"][:1]] if args.control_calibration else GROUPS[world].values()
            for group in groups:
                for name in group:
                    singles, nodes = (world//16, max(1, world//128)) if name.startswith("B-") else (world//8, 0)
                    events = load_stream(cfg, name)["events"]
                    assert sum(e["kind"] == "single_gpu" for e in events) == singles
                    assert sum(e["kind"] == "node_failure" for e in events) == nodes
                    replay(name, events, cfg, cal)
                    count += len(events)
    assert count == (args.world_size//8 if args.world_size else 12 if args.burst_v3 else 3 if args.burst else 152)
    print("CPU chain planning OK:", count, "events (estimated GiB, not measured peaks)")


if __name__ == "__main__":
    main()
