"""CPU-only 114-event planner check. The fixture is never a production profile."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chameleon.contracts import ClusterState, FailureEvent, WorkerIdentity, stable_hash
from chameleon.decision_center import DecisionCenter, RecoveryState
from chameleon.eval_config import layout_costs, partition
from chameleon.model import parameter_inventory
from chameleon.plan_cache import PlanCache
from chameleon.qwen import QwenConfig, QwenStage
from chameleon.runtime import DynamicTopology, ReroutingTopology, SymmetricTopology
from chameleon.state_sources import StateTensor, WorkerInventory


def fixture(config, rows, cal):
    # cal14 gives TP1 regression coefficients, not Chameleon's per-module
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
    identity = dict(config_hash=stable_hash(asdict(config)), model_hash="cal14-cpu-fixture",
                    module_order=tuple(modules), module_parameter_bytes={r["name"]: r["weights"] for r in rows})
    profile = dict(schema_version=4, metrics=metrics, identity=identity,
                   steps=[dict(step_id=1, trace=[], memory=dict(kind="fixture", modules=modules))],
                   calibrations=[dict(schema_version=1, tensor_bytes=[cal["comm"]["boundary_payload_bytes"]])])
    return profile, tensors


def replay(name, events, spec, cal):
    config = QwenConfig(spec["vocab_size"], spec["hidden_size"], spec["num_layers"], spec["num_heads"],
                        spec["ffn"], spec["groups"], spec["kv"], spec["gbs"], "", 20+9*len(events),
                        spec["eps"], recompute=True, chain=True, sample_cycle=spec["sample_cycle"])
    rows = layout_costs(config)
    profile, tensor_map = fixture(config, rows, cal)
    required = tuple(t for ts in tensor_map.values() for t in ts)
    _, stages = partition(rows, spec["pp"], spec["gbs"]//spec["dp"], nonempty=True)
    assert [sum(m.startswith("blocks.") for m in stage) for stage in stages] == [1]*27 + [3]*4 + [1]
    steady, transient = (int(spec[k]*2**30) for k in ("budget_gib", "transient_gib"))
    world, cache = spec["pp"]*spec["dp"], PlanCache()
    workers = tuple(WorkerIdentity(f"physical-{r:03}", r, 0) for r in range(world))
    topology = SymmetricTopology(ClusterState(workers, spec["gbs"]), config, tuple(stages))
    for index, event in enumerate(events):
        failed = tuple(f"physical-{r:03}" for r in event["failed_ranks"])
        d, step = topology.dp_size, 20 + 6*index
        center = DecisionCenter(config, expected_identity=profile["identity"], r_dp=(d-1, d, d+1),
                                r_pp=range(1, 41), memory_capacity_bytes=steady,
                                transient_capacity_bytes=transient, plan_cache=cache)
        if not index:
            center.precompute_single_failures(topology, profile)
        owners = tuple(tuple(topology.ranks[r] if r is not None else None for r in ranks)
                       for ranks in topology.pipeline_ranks)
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
        assert len(workers) == world - event["cumulative_lost"]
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
    assert len(workers) == 224


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal14", required=True, type=Path)
    data = parser.parse_args().cal14.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "fa29c191626153005666db2869ba6398cdc89363d2abff0bcfe8cd18c7571285"
    cal = json.loads(data)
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
        for name, digest in spec["faults"].items():
            raw = (ROOT / "configs/faults" / (name + ".json")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest
            events = json.loads(raw)["events"]
            replay(name, events, spec, cal)
            count += len(events)
    assert count == 114
    print("CPU chain planning OK:", count, "events (estimated GiB, not measured peaks)")


if __name__ == "__main__":
    main()
