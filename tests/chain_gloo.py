"""Two real safe-point failures and recovery commits with synchronous CPU/Gloo."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chameleon.chain_data import digest
from chameleon.chain_faults import scale_config
from chameleon.chain_report import reduce_run
from chameleon.chain_run import PlanCache, center_for, fit_profile, layout, measure, runtime, topology
from chameleon.eval_io import save


def main():
    import numpy as np
    os.environ["CHAMELEON_EVAL_MODE"] = "chain"
    cfg = scale_config(json.loads((ROOT / "configs/chain_14b.json").read_bytes()), 64)
    with tempfile.TemporaryDirectory(prefix="chain-gloo-") as tmp:
        path = Path(tmp)
        cfg.update(model="synthetic", num_layers=2, pp=2, dp=2, hidden_size=16, num_heads=2,
                   groups=1, kv=8, ffn=32, sequence_length=8, vocab_size=32, gbs=128, train_iters=38,
                   cache=tmp, sample_cycle=384, cache_sha256="synthetic", world_size=4,
                   events=[dict(fault_index=1, kind="single_gpu", u=.8, offset=.25),
                           dict(fault_index=2, kind="single_gpu", u=.7, offset=.6)])
        ids = np.random.default_rng(1234).integers(0, 32, (384,8), dtype=np.int64)
        labels, mask = (ids+1)%32, np.ones_like(ids, dtype="<f4")
        for key, arr in dict(tokens=ids, labels=labels, loss_mask=mask, position_ids=ids).items():
            np.save(path / (key+".npy"), arr)
        rows = [[i, 8, hashlib.sha256(ids[i].tobytes()+labels[i].tobytes()+mask[i].tobytes()).hexdigest()]
                for i in range(len(ids))]
        hashes = [digest(rows[i:i+128]) for i in range(0,len(ids),128)]
        save(path / "measurements/shared_samples.json", dict(cache_sha256="synthetic", batch_sha256=hashes))
        initial = topology(cfg)
        table = dict(model="synthetic", sequence_id="gloo", gbs=128, mtti_s=cfg["mtti_s"], budget_gib=30.6,
                     lr_decay_iters=cfg["lr_decay_iters"],
                     initial_layout=layout(initial), events=[], planned_faults=2,
                     padded_vocab_size=32, sample_cycle=384)
        profile = fit_profile(initial, path / "profile", cfg)
        cache = PlanCache()
        center_for(initial, profile, cache, cfg, 1).precompute_single_failures(initial, profile)
        with runtime(initial, path / "train", cfg) as rt:
            with (path / "measurements/events.jsonl").open("x", encoding="utf-8") as stream:
                measure(rt, cfg, table, profile, cache, stream, hashes)
            assert rt.state.generation == 2 and len(rt.state.workers) == 2
            final = rt.state.committed_global_step
            assert 32 <= final <= 38
            reports = rt.inspect_state()
            assert all(r["parameter_steps"] and all(t["step"] == final for t in r["parameter_steps"])
                       for r in reports)
        assert rt.audit["clean"]
        result = reduce_run(path, table)
        assert result["status"] == "ok", result.get("failure_reason")
        assert [f["active_count"] for f in result["faults"]] == [3,2]
        assert all(s["batch_verified"] and s["loss_agrees"] for s in result["steps"])
        for fault in result["faults"]:
            step = result["steps"][fault["iteration"]-1]
            parts = fault["commit_breakdown_s"]
            assert fault["commit_interval_s"] == step["duration_s"]
            assert abs(fault["residual_s"]) < .001, fault["residual_s"]
            assert math.isclose(math.fsum(parts.values()) + fault["residual_s"], step["duration_s"])
            assert fault["R_wall_s"] == step["end_s"] - fault["injection_s"]
            assert fault["wall_minus_phase_sum_s"] == fault["R_wall_s"] - sum(fault["phases"].values())
            assert parts["harness_staged_validation_s"] > 0 and parts["harness_event_write_s"] > 0
            assert parts["harness_flush_s"] > 0 and parts["harness_commit_sync_s"] > 0
            if fault["strategy"] == "rerouting":
                assert parts["model_rebuild_s"] == parts["optimizer_rebuild_s"] == 0
            else:
                assert parts["model_rebuild_s"] > 0 and parts["optimizer_rebuild_s"] > 0
                assert fault["worker_max_s"]["memory_allocate_s"] >= parts["memory_allocate_s"]
            print(f"fault {fault['fault_index']} interval={step['duration_s']:.6f}s "
                  f"harness={fault['harness_s']:.6f}s residual={fault['residual_s']:.9f}s")
        assert any(f["worker_max_s"]["memory_allocate_s"] > 0 for f in result["faults"])
    print("GLOO CHAIN OK")


if __name__ == "__main__":
    main()
