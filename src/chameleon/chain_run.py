"""Controller for one uninterrupted chain. Only GPU workers load the training model."""
import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

from .chain_data import verify_arrays, verify_batch
from .chain_faults import BURST_V5_SHA256, load_stream, resolve_event
from .contracts import ClusterState, FailureEvent, WorkerIdentity, stable_hash
from .decision_center import DecisionCenter
from .eval_config import layout_costs, partition
from .eval_io import read, save
from .plan_cache import PlanCache
from .runtime import DistributedRuntime, ReroutingTopology, SymmetricTopology


def topology(cfg):
    from .qwen import GPTConfig, QwenConfig
    if cfg["tp"] != 1 or cfg["overlap_grad_reduce"] or not cfg["recompute"]:
        raise ValueError("chain requires TP1, full recompute and no gradient overlap")
    pp, dp = cfg["pp"], cfg["dp"]
    if cfg["gbs"] % dp or cfg["micro_batch_size"] != 1:
        raise ValueError("initial microbatch partition must be symmetric with MBS 1")
    fields = ("vocab_size", "hidden_size", "num_layers", "num_heads", "ffn", "groups", "kv", "cache",
              "train_iters", "lr_decay_iters", "eps", "sequence_length", "micro_batch_size", "seed",
              "dropout", "recompute", "sample_cycle")
    config = GPTConfig if cfg.get("sequence_sha256") == BURST_V5_SHA256 else QwenConfig
    c = config(global_batch_size=cfg["gbs"], cache_digest=cfg.get("cache_sha256", ""), chain=True,
               **{k: cfg[k] for k in fields})
    peak, stages = partition(layout_costs(c), pp, cfg["gbs"] // dp, nonempty=True)
    if peak > cfg["budget_gib"] * 2**30:
        raise ValueError(f"initial TP1/PP{pp} estimate {peak/2**30:.3f} GiB exceeds steady budget")
    workers = tuple(WorkerIdentity(f"physical-{i:03}", i, 0) for i in range(pp*dp))
    return SymmetricTopology(ClusterState(workers, cfg["gbs"]), c, tuple(stages))


def physical(worker):
    return int(worker.worker_id.split("-")[-1])


def active_ranks(topo):
    return {physical(topo.ranks[r]) for pipeline in topo.pipeline_ranks for r in pipeline if r is not None}


def layout(topo):
    replicas = []
    for p, pipeline in enumerate(topo.layouts):
        lo, stages = 0, []
        for s, modules in enumerate(pipeline):
            layers = [int(m.split(".")[1]) for m in modules if m.startswith("blocks.")]
            if not layers or layers != list(range(lo, lo+len(layers))):
                raise ValueError("layout v2 requires consecutive nonempty decoder segments")
            rank = topo.pipeline_ranks[p][s]
            stages.append(dict(layers=[lo, lo+len(layers)], tp_size=1,
                               ranks=[] if rank is None else [physical(topo.ranks[rank])]))
            lo += len(layers)
        if lo != topo.config.num_layers:
            raise ValueError("incomplete model in pipeline")
        replicas.append(dict(replica_id=p, num_microbatches=topo.pipeline_micro_batches[p], stages=stages))
    return dict(version=2, replicas=replicas)


def center_for(topo, profile, cache, cfg, lost):
    d, n = topo.dp_size, len(topo.ranks)-lost
    return DecisionCenter(topo.config, expected_identity=profile["identity"],
                          r_dp=tuple(x for x in (d-1, d, d+1) if 0 < x <= min(n, cfg["gbs"])),
                          r_pp=range(1, min(n, topo.config.num_layers)+1),
                          memory_capacity_bytes=int(cfg["budget_gib"] * 2**30),
                          transient_capacity_bytes=int(cfg["transient_gib"] * 2**30), plan_cache=cache)


def _installation(result, parts, start):
    """Account for serial intervals on the head. Only physical rank 0 shares its clock."""
    joined, moved, staged, installed = (result[name][0] for name in ("joined", "targets", "staged", "installed"))
    control = result["control_timing"]
    join_end = joined["abort_start_s"] + joined["comm_abort_s"] + joined["comm_init_s"]
    move_end = moved["move_start_s"] + moved["transfer_s"]
    staged_end = staged["group_start_s"] + staged["group_build_s"]
    barrier_end = installed["barrier_start_s"] + installed["barrier_s"]
    parts.update(
        harness_recovery_preflight_s=control["preflight_end_s"] - start - control["topology_build_s"],
        topology_build_s=control["topology_build_s"],
        migration_prepare_s=control["dispatch_s"] - control["preflight_end_s"],
        harness_dispatch_s=joined["abort_start_s"] - control["dispatch_s"],
        abort_s=joined["comm_abort_s"], world_rebuild_s=joined["comm_init_s"],
        harness_join_sync_s=moved["move_start_s"] - join_end,
        harness_transfer_validation_s=control["transfer_validation_s"],
        harness_transfer_sync_s=staged["group_start_s"] - move_end - control["transfer_validation_s"],
        group_build_s=staged["group_build_s"],
        harness_staged_validation_s=control["staged_validation_s"],
        harness_staged_sync_s=installed["install_start_s"] - staged_end - control["staged_validation_s"],
        memory_release_s=installed["memory_release_s"],
        layout_install_s=installed["barrier_start_s"] - installed["install_start_s"] - installed["memory_release_s"],
        barrier_s=installed["barrier_s"], harness_install_sync_s=control["install_check_s"] - barrier_end)
    if moved["move_timers"]:
        parts.update(moved["move_timers"])
    else:
        # Rerouting retains both model and AdamW and only inventories existing state.
        parts.update(model_rebuild_s=0., optimizer_rebuild_s=0., memory_allocate_s=0.,
                     harness_target_inventory_s=moved["transfer_s"])
    # Rank 0 can retain every tensor while another worker allocates a new stage.
    maxima = {key: max(r["move_timers"].get(key, 0.) for r in result["targets"])
              for key in ("memory_allocate_s", "model_rebuild_s", "optimizer_rebuild_s")}
    maxima["memory_release_s"] = max(r["memory_release_s"] for r in result["installed"])
    return maxima


def choose_and_recover(rt, failure, timing, profile, cache, cfg, parts):
    start = time.monotonic()
    state = rt.recovery_state(failure)
    state_ready = time.monotonic()
    center = center_for(rt.topology, profile, cache, cfg, len(failure.failed_worker_ids))
    candidates = center.evaluate_candidates(state, profile)
    decision = center.select_candidates(candidates, cfg["mtti_s"],
                                        elapsed_s=timing["detect_s"] + time.monotonic()-start)
    decided = time.monotonic()
    decide_s = decided-start
    rows = decision.derivation["candidates"]
    estimates = []
    for row in rows:
        fields = {k: row.get(k) for k in ("policy", "plan_id", "feasible", "selected", "score",
                  "estimated_step_time_s", "estimated_transition_time_s", "estimated_transient_peak_bytes",
                  "rejection_reasons")}
        fields["estimated_peak_bytes"] = max((s["peak_bytes"] for m in row["memory"]
                                            for s in m["stages"]), default=None)
        estimates.append(fields)
    route = next(r for r in estimates if r["policy"] == "rerouting")
    recovering = time.monotonic()
    result = rt.recover(failure, decision)
    recovered = time.monotonic()
    parts.update(harness_fault_report_s=start-timing["injection_s"]-timing["detect_s"],
                 harness_state_snapshot_s=state_ready-start, planning_s=decided-state_ready,
                 harness_candidate_report_s=recovering-decided,
                 harness_install_finalize_s=recovered-result["control_timing"]["install_check_s"])
    maxima = _installation(result, parts, recovering)
    phases = dict(detect_s=timing["detect_s"], decide_s=decide_s,
                  abort_s=result["joined"][0]["comm_abort_s"],
                  world_rebuild_s=result["joined"][0]["comm_init_s"],
                  group_build_s=result["staged"][0]["group_build_s"],
                  state_transfer_s=result["targets"][0]["transfer_s"],
                  barrier_s=result["installed"][0]["barrier_s"])
    scores = [r["score"] for r in estimates if r["score"] is not None]
    reason = ("only usable candidate" if len(scores) == 1 else decision.derivation["tie_break"]
              if len(set(scores)) == 1 else "highest Equation 8 score")
    plan = dict(policy=decision.plan.policy, layout=layout(rt.topology), candidates=estimates,
                predicted_step_s=decision.plan.estimated_step_time_s, selection_reason=reason,
                elapsed_before_decision_s=decision.derivation["elapsed_before_decision_s"],
                rerouting_infeasible_reason=None if route["feasible"] else "; ".join(route["rejection_reasons"]))
    if isinstance(rt.topology, ReroutingTopology):
        t = rt.topology
        plan["routes"] = [dict(replica_id=p, stage=s, owners=[
            physical(t.ranks[t.task_rank(p, s, mb)]) for mb in range(t.pipeline_micro_batches[p])])
            for p, ranks in enumerate(t.pipeline_ranks) for s, rank in enumerate(ranks) if rank is None]
    return plan, phases, result["staged"], maxima, recovered


def _commit_timing(clock, timing, parts, io, step_start):
    """Split the original inclusive timers without charging any interval twice."""
    start, end = clock["interval_start_s"], clock["interval_end_s"]
    prefix = timing["injection_s"] - timing["actual_offset_s"]
    drain = timing["exit_ready_s"] - timing["injection_s"]
    replay = clock["replay"]
    parts.update(
        harness_before_prefix_s=prefix-start-io["previous_s"],
        discarded_prefix_s=timing["actual_offset_s"], prefix_drain_s=drain,
        victim_exit_s=timing["retire_s"],
        harness_detection_sync_s=timing["detect_s"]-drain-timing["retire_s"],
        harness_event_write_s=io["write_s"], harness_flush_s=io["flush_s"],
        harness_replay_dispatch_s=clock["compute_start_s"]-step_start,
        harness_step_sync_s=replay["step_sync_s"],
        replay_compute_s=replay["update_end_s"]-clock["compute_start_s"]-replay["step_sync_s"],
        harness_commit_validation_s=replay["commit_validation_s"],
        harness_commit_sync_s=end-replay["update_end_s"]-replay["commit_validation_s"])
    interval = end - start
    return dict(commit_interval_s=interval, commit_breakdown_s=parts,
                harness_s=math.fsum(v for k, v in parts.items() if k.startswith("harness_")),
                residual_s=interval-math.fsum(parts.values()))


def runtime(topo, directory, cfg, launcher=None, profile=False):
    timeout = 900 if profile else cfg.get("runtime_timeout_s", 900)
    return DistributedRuntime(topo, artifact_dir=str(directory), device="cuda" if launcher else "cpu",
                              dtype="bfloat16", timeout_s=timeout if launcher else 120, launcher=launcher,
                              lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                              behavior="calibrate" if profile else "normal")


def fit_profile(topo, directory, cfg, launcher=None):
    from .eval_profile import compose
    from .transfer_calibration import cross_node_calibration, run_transfer_calibration
    sizes = (4, 65536, 16 << 20, 256 << 20, 1 << 30) if launcher else (4, 1024, 65536)
    cal = [run_transfer_calibration("cuda" if launcher else "cpu", tensor_bytes=sizes,
                                    artifact_dir=str(directory), external_output=True,
                                    timeout_s=900 if launcher else 120)]
    if launcher:
        cal.append(cross_node_calibration(launcher, "cuda", sizes, len(topo.ranks)))
    with runtime(topo, directory, cfg, launcher, profile=True) as trainer:
        trainer.train_step()
        trainer.train_step()
        return compose(topo.config, trainer.snapshot_profiles(), cal)


def emit_commits(rt, reply, staged, emit, cfg, hashes, idle_count=0):
    topo, i = rt.topology, reply["step_id"]
    routed = isinstance(topo, ReroutingTopology)
    gbs = cfg["gbs"]
    batch, commits = [None] * gbs, []
    learning_rate = reply["reports"][0]["learning_rate"]
    for rank, row in enumerate(reply["reports"]):
        if row["learning_rate"] != learning_rate:
            raise RuntimeError(f"inconsistent optimizer learning rate at step {i}")
        p, s = topo.location(rank)
        witnesses = row["consumed_samples"]
        indices = []
        if routed:
            indices = [item["global_micro_batch"] for item in row["trace"]
                       if item["stage"] == 0 and item["kind"] == "forward"]
        elif s == 0:
            base = sum(topo.pipeline_micro_batches[:p])
            indices = range(base, base+topo.pipeline_micro_batches[p])
        for j, witness in zip(indices, witnesses, strict=True):
            if batch[j] is not None:
                raise ValueError(f"duplicate logical sample {j} in step {i}")
            batch[j] = witness
        start, end = row["interval_start_s"], row["interval_end_s"]
        loss = row["loss_global_sum"] / gbs
        if not math.isfinite(loss) or row["global_sample_count"] != gbs:
            raise RuntimeError("non-finite loss or inconsistent global batch")
        data = dict(iteration=i, rank_location=[p,s,0], padded_vocab_size=cfg["vocab_size"],
                    interval_start_s=start, interval_end_s=end, commit_interval_s=end-start,
                    samples=witnesses, consumed_samples=i*gbs, loss=loss, skipped=False,
                    active_count=len(topo.ranks), idle_count=idle_count,
                    recovery=staged is not None, generation=rt.state.generation)
        if routed:
            data["sample_indices"] = indices
        for field in ("peak_allocated_bytes","peak_reserved_bytes"):
            data[field] = (max(row[field], staged[rank][field] if staged else 0)
                           if rt.device == "cuda" else 0)
        commits.append(data)
    if None in batch:
        raise RuntimeError(f"unserved logical sample at step {i}")
    checksum = verify_batch(batch, i, gbs, hashes)
    commits[0]["batch_sha256"] = checksum
    commits[0]["learning_rate"] = learning_rate
    for w, data in zip(topo.ranks, commits):
        emit("commit", rank=physical(w), **data)
    if max(r["peak_allocated_bytes"] for r in commits) > cfg["transient_gib"] * 2**30:
        raise RuntimeError("measured device allocation exceeds recovery ceiling")
    return commits[0]["commit_interval_s"]


def measure(rt, cfg, table, profile, cache, stream, hashes):
    clocks = {physical(r["worker"]): r["clock_id"] for r in rt.ready}
    io = dict(write_s=0., flush_s=0.)

    def emit(event, rank=0, **row):
        start = time.monotonic()
        stream.write(json.dumps(dict(event=event, rank=rank, clock_id=clocks[rank], attempt=0,
                                     **row), allow_nan=False, separators=(",",":")) + "\n")
        io["write_s"] += time.monotonic() - start

    def flush():
        start = time.monotonic()
        stream.flush()
        io["flush_s"] += time.monotonic() - start

    for row in rt.ready:
        emit("runtime", rank=physical(row["worker"]), memory_bytes=row["memory_bytes"],
             pid=row["pid"], device=row["device"])
    initial = []
    initial_steps = cfg.get("initial_steps", 20)
    for _ in range(initial_steps):
        reply = rt.train_step()
        io.update(write_s=0., flush_s=0.)
        initial.append(emit_commits(rt, reply, None, emit, cfg, hashes))
        flush()
    emit("chain_t0_verified", steps=initial_steps, samples=initial_steps*cfg["gbs"])
    reference = statistics.median(initial[3:])
    print(f"{initial_steps} committed batches verified", flush=True)
    world = cfg["world_size"]
    alive = set(range(world))
    for draw in cfg["events"]:
        event = resolve_event(draw, active_ranks(rt.topology), alive, world)
        k, offset = event["fault_index"], event["offset"]
        victims = set(event["active_victims"])
        workers = tuple(w.worker_id for w in rt.topology.ranks if physical(w) in victims)
        if not victims or len(workers) != len(victims):
            raise ValueError(f"invalid active victims at event {k}")
        step = rt.state.committed_global_step
        failure = FailureEvent(workers, rt.state.generation, step)
        io["previous_s"] = io["write_s"] + io["flush_s"]
        timing = rt.inject_prefix(failure, offset, reference)
        alive.difference_update(event["failed_ranks"])
        emit("chain_fault", iteration=step+1, requested_offset=offset,
             reference_step_s=reference, **event, **timing)
        flush()
        before_plan_io = io["write_s"] + io["flush_s"]
        parts = {}
        plan, phases, staged, maxima, recovered = choose_and_recover(rt, failure, timing, profile, cache, cfg, parts)
        parts["harness_fault_report_s"] -= before_plan_io - io["previous_s"]
        active = active_ranks(rt.topology)
        plan.update(active_ranks=sorted(active), idle_ranks=sorted(alive-active))
        table["events"].append(dict(event, **plan))
        emit("chain_decision", fault_index=k, **plan)
        flush()
        if rt.device == "cuda" and max(r["peak_allocated_bytes"] for r in staged) > cfg["transient_gib"] * 2**30:
            raise RuntimeError("measured migration exceeds recovery ceiling")
        window = []
        for j in range(9):
            if j == 0:
                step_start = time.monotonic()
                parts["harness_layout_report_s"] = step_start - recovered - (io["write_s"] + io["flush_s"] - before_plan_io)
            reply = rt.train_step()
            if j == 0:
                clock = reply["reports"][0]
                breakdown = _commit_timing(clock, timing, parts, io, step_start)
            # The current commit and recovery records are written after interval_end_s.
            io.update(write_s=0., flush_s=0.)
            if j == 0:
                emit("chain_recovery", fault_index=k, iteration=step+1,
                     recovery_step_wall_s=clock["interval_end_s"]-clock["compute_start_s"],
                     worker_max_s=maxima, **phases, **breakdown)
            duration = emit_commits(rt, reply, staged if j == 0 else None, emit, cfg, hashes,
                                    idle_count=len(plan["idle_ranks"]))
            flush()
            if j >= 3:
                window.append(duration)
            if len(window) >= 3 and statistics.pstdev(window) / statistics.mean(window) <= .03:
                break
        reference = statistics.median(window)
        print(f"event {k} committed step {step+1} {plan['policy']} active={len(rt.state.workers)} "
              f"steady={reference:.6f}s n={len(window)}", flush=True)


def prepare(root, cfg, launcher, initial, provenance, cache):
    from concurrent.futures import ThreadPoolExecutor

    def probe(agent):
        return agent.request(dict(command="capacity", cache_dir=cfg["cache"]), launcher.timeout_s)

    with ThreadPoolExecutor(max_workers=len(launcher.agents)) as pool:
        probes = list(pool.map(probe, launcher.agents))
    save(root / "control/nodes.json", probes)
    if (len(initial.ranks) != cfg["world_size"] or len(probes)*8 != len(initial.ranks)
            or [r["allocation_node"] for r in probes] != cfg["nodes"]
            or any(len(r["devices"]) != 8 or r["cache_manifest_sha256"] != cfg["cache_sha256"]
                   for r in probes)):
        raise RuntimeError("rank order, GPU count or shared cache differs from preflight")
    if not cfg["events"]:
        return None
    print("Collecting native TP1 profiling before measured training", flush=True)
    start = time.monotonic()
    profile = fit_profile(initial, root / "calibration", cfg, launcher)
    profiling = dict(source="Chameleon native TP1 on this allocation", commit=cfg["commit"],
                     profile_s=time.monotonic()-start, profile_hash=stable_hash(profile),
                     config_hash=profile["identity"]["config_hash"], calibration_file="calibration/profile.json",
                     model=cfg["model"], layers=cfg["num_layers"], tp=1, pp=cfg["pp"], dp=cfg["dp"],
                     train_iters=cfg["train_iters"], image=cfg["image"], jobid=cfg["jobid"], nodes=cfg["nodes"])
    provenance["profiling"] = profiling
    save(root / "calibration/profile.json", profile)
    center = center_for(initial, profile, cache, cfg, 1)
    estimator, _ = center._planner(profile)
    estimate = estimator.memory(initial.layouts[0], (center.memory_capacity_bytes,) * cfg["pp"],
                                micro_batches=initial.pipeline_micro_batches[0])
    if not estimate.feasible:
        raise ValueError(f"profiled initial layout exceeds steady budget: {estimate.reasons}")
    start = time.monotonic()
    profiling["precomputed_single_failures"] = center.precompute_single_failures(initial, profile)
    profiling["precompute_s"] = time.monotonic()-start
    print(f"profiling {profiling['profile_s']:.3f}s, precompute {profiling['precompute_s']:.3f}s", flush=True)
    return profile


def main():
    from .chain_report import reduce_run
    from .cluster import ClusterLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    path = parser.parse_args().config
    root, cfg = path.parent, read(path)
    if (os.environ.get("CHAMELEON_IMAGE") != cfg["image"] or os.environ.get("TORCH_COMPILE_DISABLE") != "1"
            or os.environ.get("CHAMELEON_EVAL_MODE") != "chain"):
        raise ValueError("chain container environment mismatch")
    receipt = read(root / "measurements/shared_samples.json")
    if receipt["cache_sha256"] != cfg["cache_sha256"]:
        raise ValueError("unexpected shared cache receipt")
    verify_arrays(cfg)
    initial = topology(cfg)
    table = {k: cfg[k] for k in ("model","sequence_id","sequence_sha256","gbs","budget_gib","mtti_s","lr_decay_iters")}
    if cfg["sequence_id"].startswith("S"):
        expected = load_stream(cfg, cfg["sequence_id"])["events"]
        if cfg["events"] != expected:
            raise ValueError("fixed training events differ from the pinned burst contract")
        table["fault_stream_version"] = 5 if cfg["sequence_sha256"] == BURST_V5_SHA256 else 3
        if table["fault_stream_version"] == 5:
            table.update(initial_steps=cfg["initial_steps"], initial_pp=cfg["pp"])
    table.update(initial_layout=layout(initial), planned_faults=len(cfg["events"]), events=[],
                 padded_vocab_size=cfg["vocab_size"], sample_cycle=cfg["sample_cycle"])
    provenance = {k: cfg[k] for k in ("commit", "nodes", "jobid", "image", "sequence_sha256", "cache_sha256")}
    provenance.update(config_sha256=stable_hash(cfg), initial_layout=table["initial_layout"])
    if table.get("fault_stream_version") == 5:
        provenance.update(initial_tp=cfg["tp"], initial_pp=cfg["pp"], initial_dp=cfg["dp"],
                          initial_microbatches_per_replica=cfg["gbs"] // cfg["dp"])
    cache = PlanCache()
    launcher = ClusterLauncher(len(cfg["nodes"]), artifact_dir=root / "control", timeout_s=900)
    failure = None
    try:
        launcher.start()
        profile = prepare(root, cfg, launcher, initial, provenance, cache)
        save(root / "provenance.json", provenance)
        with (root / "measurements/events.jsonl").open("x", encoding="utf-8") as stream:
            # A new training process family starts with initial weights, RNG and sample zero.
            with runtime(initial, root / "training", cfg, launcher) as rt:
                measure(rt, cfg, table, profile, cache, stream, receipt["batch_sha256"])
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        closed = launcher.close()
        save(root / "provenance.json", provenance)
        if not closed or not closed["clean"]:
            failure = failure or "cluster workers or listening ports survived shutdown"
        report = reduce_run(root, table, provenance, failure)
    if report["status"] != "ok":
        raise RuntimeError(report.get("failure_reason") or "chain verification failed")
    print(f"{cfg['sequence_id']} report verified", flush=True)


if __name__ == "__main__":
    main()
