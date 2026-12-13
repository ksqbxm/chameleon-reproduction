"""Chameleon measurement runner. Only the controller clock measures cross-rank pauses."""
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .contracts import ClusterState, FailureEvent, WorkerIdentity, stable_hash
from .decision_center import DecisionCenter, NoUsablePolicyError
from .eval_config import (ATOMIC, candidates, check_local, check_reference_evidence, intervals,
                          layout_costs, layout_group, validate_spec, workload_contract)
from .eval_data import KEYS, arrays, check_shared_inputs, effective_count, external, read, save
from .eval_profile import compose
from .eval_record import measurement_header, needs_rerouting_diagnostic, survivor_policy
from .plan_cache import PlanCache
from .process_control import write_json_atomic
from .qwen import QwenConfig
from .runtime import DistributedRuntime, SymmetricTopology
from .state_sources import MissingSurvivorSourceError


def load_workload(spec, directory):
    import hashlib
    manifest = (directory/"cache.json").read_bytes()
    contract = json.loads(manifest)
    expected = workload_contract({"contract": contract["reference_contract"]})
    horizon = spec["contract"].get("dataset_iters", spec["train_iters"])
    if workload_contract(spec) != expected or contract["seq"]!=2048 or contract["count"] < spec["gbs"]*horizon:
        raise ValueError("cache workload or coverage mismatch")
    if "_source" in spec:
        check_shared_inputs(directory, spec, contract)
    cache=arrays(str(directory))
    evidence=contract["evidence_identity"]
    if not all(any(n.endswith(suffix) for n in evidence["input_sha256"]) for suffix in (".bin",".idx")) or not ({"tokenizer.json","vocab.json"} & evidence["input_sha256"].keys()):
        raise ValueError("missing source fingerprints")
    for i in range(8):
        h=hashlib.sha256()
        for k in KEYS[:3]:
            h.update(cache[k][i].tobytes())
        if h.hexdigest()!=evidence["sample_anchors"].get(str(i)):
            raise ValueError(f"reference sample {i} mismatch")
    f=evidence["effective_model"]
    m=spec["model"]
    required=dict(num_layers=m["layers"],hidden_size=m["hidden"],ffn_hidden_size=m["ffn"],
                  num_attention_heads=m["heads"],num_query_groups=m["groups"],kv_channels=m["kv"],
                  recompute_granularity="full" if spec["recompute"] else None,
                  recompute_method="uniform" if spec["recompute"] else None,recompute_num_layers=1 if spec["recompute"] else None,
                  seed=spec["seed"],global_batch_size=spec["gbs"],bf16=True,fp16=False,
                  accumulate_allreduce_grads_in_fp32=True, reset_position_ids=False,reset_attention_mask=False,
                  init_method_std=.02,hidden_dropout=.1,attention_dropout=.1)
    for key in ("main_params_dtype","main_grads_dtype","exp_avg_dtype","exp_avg_sq_dtype"):
        required[key]="torch.float32"
    if "_source" in spec:
        required.update(padded_vocab_size=152064,layernorm_epsilon=1e-5,eod_mask_loss=False)
    for key,v in required.items():
        if f.get(key)!=str(v):
            raise ValueError(f"unsupported reference {key}: {f.get(key)} vs {v}")
    if contract["lr_decay_iters"] != spec["contract"].get("lr_decay_iters", spec["train_iters"]):
        raise ValueError("reference cosine schedule horizon mismatch; export this case separately")
    config=QwenConfig(int(f["padded_vocab_size"]),m["hidden"],m["layers"],m["heads"],m["ffn"],m["groups"],
                      m["kv"],spec["gbs"],str(directory),spec["train_iters"],float(f["layernorm_epsilon"]),
                      seed=spec["seed"],recompute=spec["recompute"],per_token=contract["per_token"],
                      lr_decay_iters=contract["lr_decay_iters"],cache_digest=stable_hash(contract["files"]))
    return config,dict(evidence),hashlib.sha256(manifest).hexdigest()


def runtime(config, layout, root, device, launcher, profile=False):
    world=layout["dp"]*layout["pp"]
    workers=tuple(WorkerIdentity(f"physical-{i:03}",i,0) for i in range(world))
    topology=SymmetricTopology(ClusterState(workers,config.global_batch_size),config,
                               tuple(map(tuple,layout["stage_modules"])))
    root.mkdir(parents=True,exist_ok=True)
    return DistributedRuntime(topology,device=device,dtype="bfloat16",lr=1e-5,weight_decay=.01,timeout_s=900,
                              artifact_dir=str(root),behavior="calibrate" if profile else "normal",launcher=launcher)


def stages(steps, recs, smoke=False, windows=None):
    out=[]
    for index in range(len(recs)+1):
        ordinary=[s for s in steps if s["stage"]==index and s["compute_s"] is not None]
        if windows is not None:
            wanted = windows[index]
            sample = [s for s in ordinary if s["iteration"] in wanted]
            if [s["iteration"] for s in sample] != wanted:
                sample = []
        else:
            sample = (ordinary[5:10] if len(ordinary) >= 10 else ordinary) if smoke else ordinary[2:][-5:]
            if not smoke and len(sample) < 3:
                sample = []
        out.append(dict(stage=index,valid_steps=len(ordinary),window_iterations=[r["iteration"] for r in sample],
                        t_s=statistics.mean(r["compute_s"] for r in sample) if sample else None,
                        effective_tokens_per_sample=sum(r["tokens"] for r in sample)/sum(r["samples"] for r in sample) if sample else None,
                        measured_samples=sum(r["samples"] for r in sample),measured_tokens=sum(r["tokens"] for r in sample),
                        peak_reserved_bytes=max((r.get("peak_reserved_bytes",0) for r in ordinary),default=None),
                        peak_allocated_bytes=max((r["peak_allocated_bytes"] for r in ordinary if r["peak_allocated_bytes"] is not None),default=None)))
    return out


def select_in_window(center,state,profile,interval,commit_ns,record):
    mark=time.monotonic_ns()
    candidates=center.evaluate_candidates(state,profile)
    elapsed=(time.monotonic_ns()-commit_ns)/1e9 if commit_ns is not None else 0.
    record.update(interval_s=interval,elapsed_before_decision_s=elapsed,remaining_interval_s=interval-elapsed)
    try:
        decision=center.select_candidates(candidates,interval,elapsed_s=elapsed)
        rows=decision.derivation["candidates"]
        record["candidates"]=[dict({k:r.get(k) for k in ("policy","plan_id","score","estimated_step_time_s",
            "estimated_transition_time_s","selected","feasible","rejection_reasons")},
            estimated_peak_bytes=max((stage["peak_bytes"] for mem in r["memory"] for stage in mem["stages"]),
                                     default=None)) for r in rows]
        record["candidate_cache_hits"]={r["policy"]: (r["derivation"].get("routing_cache_hit",False)
            if r["policy"]=="rerouting" else r["derivation"].get("dynamic_search_cache",{}).get("hit",False))
            for r in rows}
        scores=[r["score"] for r in rows if r["score"] is not None]
        reason=("only usable candidate" if len(scores)==1 else
                decision.derivation["tie_break"] if scores.count(max(scores))>1 else "highest Equation 8 score")
        record.update(selector_policy=decision.plan.policy,selection_reason=reason)
        if record.get("diagnostic")=="force_rerouting":
            route,=(c for c in candidates if c.policy=="rerouting")
            decision=center.select_candidates((route,),interval,elapsed_s=elapsed)
            record["execution_reason"]="forced diagnostic, selected flags describe the unmodified selector"
        return decision
    except NoUsablePolicyError as error:
        record["rejected_candidates"]=[{k:r.get(k) for k in ("policy","score","rejection_reasons")}
                                       for r in error.derivation["candidates"]]
        raise
    finally:
        record["decision_s"]=(time.monotonic_ns()-mark)/1e9


def decision_center(rt,profile,budget,cache,failed,gbs):
    d=rt.topology.dp_size
    n=len(rt.state.workers)-failed
    rd=tuple(i for i in (d-1,d,d+1) if 0<i<=min(n,gbs))
    pp=range(1,min(n,rt.topology.config.num_layers+3)+1)
    return DecisionCenter(rt.topology.config,expected_identity=profile["identity"],r_dp=rd,r_pp=pp,
                          plan_cache=cache,memory_capacity_bytes=budget)


def measure(rt, spec, D, profile, budget, root, result):
    start=time.monotonic_ns
    steps, records, cache = [],result["recoveries"],PlanCache()
    records.clear()
    validate = result.get("diagnostic") == "validate_state"
    physical={w.worker_id:i for i,w in enumerate(rt.state.workers)}
    pending=None
    stage=0
    events={e["iteration"]:e for e in spec["faults"]}
    atomic = spec["mode"] == ATOMIC
    windows = spec["contract"]["steady_window"] if atomic else None
    logs=root/"measurements"
    logs.mkdir(parents=True,exist_ok=True)
    if profile.get("schema_version")==4 and len(rt.state.workers)>1:
        mark=start()
        center=decision_center(rt,profile,budget,cache,1,spec["gbs"])
        scenarios=center.precompute_single_failures(rt.topology,profile)
        result.update(precompute_s=(start()-mark)/1e9,precomputed_single_failures=scenarios)
        from .estimators import estimate_symmetric_time
        estimator,_=center._planner(profile)
        forward,backward=estimator.stage_durations(rt.topology.layouts[0])
        result["estimated_step_time_s"]=estimate_symmetric_time(num_stages=len(forward),
            global_micro_batches=rt.topology.global_micro_batches,dp_size=rt.topology.dp_size,
            forward_s=max(forward),backward_s=max(backward)).step_time_s
    seq=0
    def emit(event, **data):
        nonlocal seq
        seq+=1
        with (logs/"events.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(dict(run=result["run_id"],attempt=0,generation=rt.state.generation,event=event,
                rank="controller",sequence=seq,monotonic_ns=start(),**data),allow_nan=False)+"\n")
    try:
        with rt:
            result["initial_placement"]=[dict(physical_rank=i,worker=asdict(w),node=getattr(rt.processes[i],"node",None),
                 pid=rt.processes[i].pid,local_device=rt.ready[i]["device"],loaded_libraries=rt.ready[i].get("loaded_libraries"),pipeline=rt.topology.location(i)[0],
                 stage=rt.topology.location(i)[1]) for i,w in enumerate(rt.topology.ranks)]
            if atomic:
                save(root/"train-ready.json", {"generation":rt.state.generation})
            previous=start()
            for iteration in range(1,spec["train_iters"]+1):
                emit("step_start",iteration=iteration)
                step_start=start()
                reply=rt.train_step()
                now=start()
                if atomic and iteration == spec["train_iters"]:
                    result["terminal_commit_wall_ns"]=time.time_ns()
                consumed=sorted(s for r in reply["reports"] for s in r["consumed_samples"])
                if len(consumed)!=spec["gbs"] or reply["global_sample_count"]!=spec["gbs"] or [s[0] for s in consumed]!=reply["sample_ids"]:
                    raise ValueError("forward samples disagree with committed progress")
                anchors=result.get("evidence_identity",{}).get("sample_anchors",{})
                if any(str(i) in anchors and digest!=anchors[str(i)] for i,n,digest in consumed):
                    raise ValueError("committed sample content differs from reference")
                emit("commit",iteration=iteration,samples=consumed,highwater=iteration*spec["gbs"])
                peaks=[r["peak_allocated_bytes"] for r in reply["reports"] if "peak_allocated_bytes" in r]
                tokens=sum(n for i,n,digest in consumed)
                loss=reply["loss_global_sum"]/max(1,tokens) if rt.topology.config.per_token else reply["loss_global_mean"]
                if atomic and (not math.isfinite(loss) or reply["sample_ids"] != list(range((iteration-1)*spec["gbs"], iteration*spec["gbs"]))):
                    raise ValueError("invalid committed loss or sample sequence")
                wall = (now - previous) / 1e9
                row=dict(iteration=iteration,stage=stage,samples=reply["global_sample_count"],loss=loss,
                         commit_interval_s=wall,compute_s=wall if pending is None else None,tokens=tokens,
                         highwater=iteration*spec["gbs"],recovery=pending is not None,peak_allocated_bytes=max(peaks,default=None),
                         peak_reserved_bytes=max((r.get("peak_reserved_bytes",0) for r in reply["reports"]),default=0))
                steps.append(row)
                if atomic:
                    row.update(batch_verified=True, gbs_consistent=True, samples_per_s=row["samples"]/wall)
                    if iteration == spec["train_iters"]:
                        write_json_atomic(root/"terminal-commit.json", {"iteration":iteration}, fsync=True)
                result["progress_highwater"]=iteration
                if pending is not None:
                    if pending["iteration"]+1!=iteration or reply["sample_ids"][0]!=(iteration-1)*spec["gbs"]:
                        raise RuntimeError("recovery did not continue from committed high-watermark")
                    if atomic:
                        pending["commit_peak_allocated_bytes"] = row["peak_allocated_bytes"]
                    if not validate:
                        pending.update(wall_s=(now-pending.pop("start_ns"))/1e9,recovery_step_s=(now-step_start)/1e9,
                                       rollback_steps=0,rollback_s=0.,recovery_credit_steps=1)
                    pending=None
                previous=now
                if iteration not in events:
                    continue
                event=events[iteration]
                pairs=[(w,rt.processes[w.rank]) for w in rt.state.workers if physical[w.worker_id] in event["kill_ranks"]]
                rec=dict(event_id=event["event_id"],iteration=iteration,failed_ranks=event["kill_ranks"])
                if result.get("diagnostic"):
                    rec["diagnostic"]=result["diagnostic"]
                records.append(rec)
                stage+=1
                if not pairs:
                    rec.update(no_active_target=True,wall_s=0.,net_s=0.,rollback_s=0.,rollback_steps=0,recovery_credit_steps=0,
                               active_ranks=[physical[w.worker_id] for w in rt.state.workers])
                    continue
                failure=FailureEvent(tuple(w.worker_id for w,p in pairs),rt.state.generation,iteration)
                center=decision_center(rt,profile,budget,cache,len(pairs),spec["gbs"])
                if validate:
                    preview,_=rt.preview_recovery_state(failure)
                rec["precompute_in_pause"]=False
                if sys.platform.startswith("linux"):
                    import resource
                    rec["controller_process_peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
                emit("fault_start",event_id=event["event_id"],physical_ranks=event["kill_ranks"])
                kill_start=None if validate else start()
                if not validate:
                    rec["start_ns"]=kill_start
                for w,p in pairs:
                    p.kill()
                rec["kills"]=[]
                for w,p in pairs:
                    p.join(15)
                    if p.is_alive() or p.exitcode in (None,0):
                        raise RuntimeError("physical target failed to exit")
                    rec["kills"].append(dict(worker=w.worker_id,node=getattr(p,"node",None),pid=p.pid,exitcode=p.exitcode))
                if not validate:
                    rec["detection_s"]=(start()-kill_start)/1e9
                try:
                    state=rt.recovery_state(failure)
                except MissingSurvivorSourceError as error:
                    rec.update(aborted=True,reason=str(error),wall_s=None if validate else (start()-kill_start)/1e9,active_ranks=[],
                               surviving_ranks=[physical[w.worker_id] for w in rt.state.workers if w.worker_id not in failure.failed_worker_ids])
                    result["status"]="aborted"
                    rt.close(str(error))
                    break
                if validate and preview!=state:
                    raise RuntimeError("live survivor inventory disagrees with preview")
                decision=select_in_window(center,state,profile,D,kill_start,rec)
                rec["policy"]=decision.plan.policy
                recovery=rt.recover(failure,decision)
                if not validate:
                    rec["recovery_return_s"]=(start()-kill_start)/1e9
                else:
                    rec["validated_survivors"]=len(recovery["source_hashes"])
                rec["recovery_peak_allocated_bytes"]=max((r["peak_allocated_bytes"] for r in recovery["staged"] if "peak_allocated_bytes" in r),default=None)
                rec["recovery_peak_reserved_bytes"]=max((r["peak_reserved_bytes"] for r in recovery["staged"] if "peak_reserved_bytes" in r),default=None)
                rec.update(source_map=recovery["state_sources"],layout=recovery["actual_topology"],
                           cache=cache.stats,active_ranks=[physical[w.worker_id] for w in rt.state.workers],
                           **{k:v for k,v in recovery.items() if k.startswith("actual_") and k.endswith("_s")})
                emit("recovery_return",event_id=event["event_id"])
                pending=rec
    finally:
        result["stages"]=stages(steps,records,smoke=spec["mode"]=="smoke",windows=windows)
        if not records and result["stages"][0]["t_s"] and "estimated_step_time_s" in result:
            result["step_relative_error"]=result["estimated_step_time_s"]/result["stages"][0]["t_s"]-1
        if records and records[-1].get("aborted"):
            result["stages"].pop()
        for i,r in enumerate(records):
            if r.get("recovery_credit_steps")==1 and result["stages"][i+1]["t_s"]:
                r["net_s"]=max(0.,r["wall_s"]-result["stages"][i+1]["t_s"])
        result["steps"] = steps
        alive = set(range(spec["world_size"]))
        active = spec["world_size"]
        for i, s in enumerate(result["stages"]):
            if i:
                r = records[i - 1]
                alive.difference_update(r["failed_ranks"])
                active = len(r["active_ranks"]) if r.get("active_ranks") is not None else None
            rows = [x for x in steps if x["stage"] == i]
            if atomic:
                s["save_s"] = None
            s.update(
                initial_gpus=spec["world_size"],
                alive_gpus=len(alive),
                active_gpus=active,
                gbs=spec["gbs"],
                gbs_consistent=all(x["samples"] == spec["gbs"] for x in rows) if rows else None,
                gpu_retention_ratio=active / len(alive) if active is not None and alive else None,
                active_fraction_of_initial=active / spec["world_size"] if active is not None else None,
            )
            for x in rows:
                x.update(
                    tokens_per_s=x["samples"] * spec["contract"]["seq_length"] / x["commit_interval_s"],
                    effective_tokens_per_s=x["tokens"] / x["commit_interval_s"],
                    effective_tokens_per_s_alive_gpu=x["tokens"] / x["commit_interval_s"] / len(alive),
                )
        for r in records:
            if atomic:
                r.setdefault("active_ranks", None)
                r.setdefault("wall_s", None)
                r.setdefault("rollback_s", None)
                r.setdefault("recovery_credit_steps", 0)
                peaks = (r.get("preview_peak_allocated_bytes"), r.get("recovery_peak_allocated_bytes"),
                         r.get("commit_peak_allocated_bytes"))
                r.update(load_s=None, recovery_peak_bytes=max((p for p in peaks if p is not None), default=None))
            if validate:
                for key in tuple(r):
                    if key.endswith("_s"):
                        del r[key]
                continue
            abort=r.get("actual_comm_abort_s")
            init=r.get("actual_comm_init_s")
            if init is not None:
                init+=r["actual_training_group_install_s"]
            transfer=0. if r.get("policy")=="rerouting" else r.get("actual_transfer_validation_s")
            r.update(detection_s=r.get("detection_s"), decision_s=r.get("decision_s"),
                comm_abort_s=abort,comm_init_s=init,
                comm_rebuild_s=abort+init if abort is not None and init is not None else None,
                state_transfer_s=transfer,restart_init_s=None,rollback_loss_s=r.get("rollback_s"),
                phases_disjoint=True,phase_sources=dict(detection_s="kill to confirmed exit",
                    decision_s="candidate evaluation and selection",
                    comm_abort_s="old groups destroyed on the slowest rebuilding worker",
                    comm_init_s="same worker survivor init + controller training group install",
                    state_transfer_s="migration and ACKs; no migration for rerouting",
                    recovery_step_s="first resumed train_step through commit"))
            parts=[r.get(k) for k in ("detection_s","decision_s","comm_rebuild_s","state_transfer_s","recovery_step_s")]
            if r.get("wall_s") is not None and None not in parts:
                r["unattributed_s"]=max(0.,r["wall_s"]-sum(parts))
        result["resource_audit"]=rt.audit
        with (logs/"steps.csv").open("w",newline="",encoding="utf-8") as stream:
            if steps:
                writer=csv.DictWriter(stream,fieldnames=list(steps[0]))
                writer.writeheader()
                writer.writerows(steps)
    if result["status"]!="aborted":
        complete = all(s["t_s"] for s in result["stages"])
        if atomic:
            complete = (result["progress_highwater"] == spec["train_iters"] and
                        (rt.audit or {}).get("clean") is True and
                        [s["window_iterations"] for s in result["stages"]] == windows)
            if not complete:
                result["issues"].append("incomplete atomic progress, steady windows or worker cleanup")
            if spec["case_id"] == "single_gpu" and complete:
                result["continuous_policy"] = survivor_policy(spec, records)
        result["status"]="ok" if spec["mode"]=="smoke" or complete else "incomplete"


def run(config_path, run_id, cache_dir, output, launcher, after_oom=None, *,
        debug_validate_state=False, debug_force_rerouting=None):
    from .transfer_calibration import cross_node_calibration, run_transfer_calibration
    root=external(output)
    cfg=read(config_path)
    check_local(cfg)
    row=next((r for r in cfg["matrix"] if r["run_id"]==run_id),None)
    if not row:
        raise ValueError("unknown run ID")
    spec=read(row["reference_spec"])
    validate_spec(spec)
    if stable_hash(spec)!=row["reference_hash"] or row["D"] not in intervals(spec):
        raise ValueError("reference spec or interval changed")
    forced=debug_force_rerouting is not None
    if forced != (row.get("diagnostic")=="force_rerouting") or forced and debug_validate_state:
        raise ValueError("forced rerouting requires its own diagnostic configuration and switch")
    if forced:
        formal=read(debug_force_rerouting)
        if (not cfg.get("local_contract") or formal["run_id"]!=run_id
                or not needs_rerouting_diagnostic(formal,spec)):
            raise ValueError("rerouting diagnostic requires a formal dynamic selection")
    # The launcher rendezvous may already exist; exclusive manifest creation owns the run.
    root.mkdir(parents=True,exist_ok=True)
    with (root/"manifest.json").open("x",encoding="utf-8") as f:
        json.dump(dict(run_id=run_id,reference=row),f)
    result=measurement_header(spec,row,root)
    if forced:
        result["formal_measurement"]=str(debug_force_rerouting)
    if debug_validate_state:
        result.update(diagnostic="validate_state",kind="diagnostic")
    attempts=[]
    phase="preflight"
    try:
        c,evidence,cache_hash=load_workload(spec,Path(cache_dir).resolve())
        if cfg.get("cache_manifest_sha256",cache_hash)!=cache_hash:
            raise ValueError("shared sample manifest changed after handoff preflight")
        if forced and (formal["model"]["cache_digest"]!=c.cache_digest or
                       {p["cache_manifest_sha256"] for p in formal["environment"]}!={cache_hash}):
            raise ValueError("diagnostic and formal cache identities differ")
        if launcher is None:
            raise ValueError("formal runs require the per-node DCU launcher")
        with ThreadPoolExecutor(max_workers=len(launcher.agents)) as pool:
            probes=list(pool.map(lambda a: a.request({"command":"capacity","cache_dir":c.cache},launcher.timeout_s),
                                 launcher.agents))
        if any(p["cache_manifest_sha256"]!=cache_hash for p in probes):
            raise ValueError("cache manifest differs between compute nodes")
        if any(os.environ.get(k)!=str(v) for k,v in spec["env"].items()):
            raise ValueError("container environment differs from SOFT reference")
        if len(probes)*8 != cfg["world_size"] or any(len(p["devices"])!=8 or not p["hip"] for p in probes):
            raise ValueError("expected eight HIP devices on each reference node")
        device=probes[0]["devices"][0]
        evidence["runtime"]=dict(torch=probes[0]["torch"],hip=probes[0]["hip"],device_name=device["identity"]["name"],
                                 image=os.environ["CHAMELEON_IMAGE"],memory_bytes=device["total"])
        if any(p["torch"]!=probes[0]["torch"] or p["hip"]!=probes[0]["hip"] or
               any(d["total"]!=device["total"] or d["identity"]["name"]!=device["identity"]["name"] for d in p["devices"])
               for p in probes):
            raise ValueError("inconsistent hardware or runtime across nodes")
        if evidence["runtime"]["image"] != spec["image"]:
            raise ValueError("running container image differs from reference")
        costs=layout_costs(c)
        result.update(evidence_identity=evidence,environment=probes,param_count=sum(r["params"] for r in costs),
                      model=asdict(c),memory_components=costs)
        if not cfg.get("local_contract"):
            check_reference_evidence(spec,evidence)
        budget=min(d["free"] for p in probes for d in p["devices"])
        phase="calibration"
        calibration_start=time.monotonic()
        sizes=(4,65536,16<<20,256<<20,1<<30) if cfg.get("local_contract") else (4,65536,1<<20,8<<20)
        cal=run_transfer_calibration("cuda",tensor_bytes=sizes,external_output=True,
                                     artifact_dir=str(root/"calibration"),timeout_s=launcher.timeout_s)
        if cfg.get("local_contract"):
            remote=cross_node_calibration(launcher,"cuda",sizes,cfg["world_size"])
            save(root/"calibration/transfer-calibration-cross-node.json",remote)
            cal=[cal,remote]
        result["transfer_calibration_s"]=time.monotonic()-calibration_start
        group = layout_group(spec,evidence)
        result["layout_group"] = group
        minimum=1
        if after_oom:
            if cfg.get("local_contract"):
                raise ValueError("local runs require the original PP8 initial topology")
            old=read(after_oom)
            if (old["status"]!="oom" or old["error_evidence"]["stage"]!="recovery" or
                old.get("layout_group")!=group or
                old["contract"]["recompute"]!=spec["contract"]["recompute"]):
                raise ValueError("larger PP requires measured recovery OOM from this configuration")
            minimum=old["parallel_identity"]["pp"]+1
            result["retest_group_after_recovery_oom"]=str(after_oom)
        # All repeats and cases in this matrix use the first proven layout. An OOM
        # starts a separate cohort with a strictly larger PP and its own evidence.
        freeze_dir=external(cfg["output_dir"])/"calibration"/group
        freeze_dir.mkdir(exist_ok=True,parents=True)
        frozen_path=freeze_dir/f"minimum-{minimum}.json"
        frozen=read(frozen_path) if frozen_path.exists() else None
        result["layout_evidence"]=str(frozen_path)
        phase="capacity"
        capacity_start=time.monotonic()
        for choice in candidates(costs,c.global_batch_size,spec["world_size"],budget,group):
            if cfg.get("local_contract") and choice["pp"] != 8:
                continue
            if frozen and choice["pp"]!=frozen["pp"]:
                continue
            attempts.append(choice)
            if frozen:
                if (choice["layout_id"]!=frozen["layout_id"] or
                    tuple(map(tuple,frozen["stage_modules"]))!=tuple(choice["stage_modules"])):
                    raise ValueError("frozen partition differs from current planner")
                choice.update(status="frozen",source=frozen["source"])
                break
            if choice["pp"]<minimum:
                choice["status"]="excluded_by_recovery_evidence"
            if choice["status"]!="unverified":
                continue
            directory=root/"calibration"/f"pp{choice['pp']}"
            trial=runtime(c,choice,directory,"cuda",launcher)
            try:
                with trial:
                    timing=[]
                    for i in range(min(10, spec["train_iters"])):
                        t=time.monotonic()
                        step=trial.train_step()
                        tokens=effective_count(c.cache,step["sample_ids"]) if c.per_token else None
                        loss=step["loss_global_sum"]/max(1,tokens) if c.per_token else step["loss_global_mean"]
                        timing.append(dict(step=i+1,time_s=time.monotonic()-t,loss=loss,samples=step["global_sample_count"],
                                           devices=[{k:r[k] for k in ("device","peak_allocated_bytes","peak_reserved_bytes","free_bytes")} for r in step["reports"]]))
                choice.update(status="ok",ordinary_steps=len(timing),training=timing,resource_audit=trial.audit)
                save(root/"calibration"/"pp-search.json",attempts)
                candidate=dict(pp=choice["pp"],layout_id=choice["layout_id"],stage_modules=choice["stage_modules"],source=str(root/"calibration"/"pp-search.json"))
                proof=freeze_dir/(root.name+"-"+str(os.getpid())+"-"+str(time.time_ns())+".tmp.json")
                save(proof,candidate)
                try:
                    os.link(proof,frozen_path)
                except FileExistsError:
                    if read(frozen_path)["layout_id"]!=candidate["layout_id"]:
                        raise RuntimeError("concurrent capacity searches selected different layouts")
                finally:
                    proof.unlink(missing_ok=True)
                break
            except Exception:
                errs=[read(p) for p in directory.glob("error-rank-*.json")]
                if not any(e["hbm_oom"] for e in errs) or not (trial.audit or {}).get("clean"):
                    raise
                choice.update(status="oom",error_evidence=errs,resource_audit=trial.audit,directory=str(directory))
        else:
            if frozen:
                raise ValueError("frozen PP is no longer legal for this workload")
            status="oom" if any(r["status"]=="oom" for r in attempts) else "estimated_infeasible"
            if status=="oom":
                failed=next(r for r in reversed(attempts) if r["status"]=="oom")
                err=next(e for e in failed["error_evidence"] if e["hbm_oom"])
                result["error_evidence"]=dict(stage="capacity",device=err["device"],log=str(Path(failed["directory"])/f"error-rank-{err['rank']}.json"))
            result.update(status=status,issues=["No remaining legal PP passed capacity verification"])
            return result
        result["capacity_search_s"]=time.monotonic()-capacity_start
        result.update(parallel_identity=dict(tp=1,pp=choice["pp"],dp=choice["dp"],ga=choice["ga"],recompute=c.recompute,
                          stage_modules=choice["stage_modules"]),layout_id=choice["layout_id"],config_id=choice["layout_id"])
        phase="profiling"
        profile_start=time.monotonic()
        with runtime(c,choice,root/"calibration"/"profile-ranks","cuda",launcher,True) as trainer:
            for _ in range(2):
                trainer.train_step()
            profile=compose(c,trainer.snapshot_profiles(),cal)
        result["profile_s"]=time.monotonic()-profile_start
        save(root/"calibration"/"profile.json",profile)
        result["profile_hash"]=stable_hash(profile)
        phase="training"
        rt=runtime(c,choice,root/"attempts"/"0"/"ranks","cuda",launcher)
        measure(rt,spec,row["D"],profile,budget,root,result)
    except Exception as error:
        import traceback
        errs=[(p,read(p)) for p in (root/"calibration"/"profile-ranks" if phase=="profiling" else root/"attempts").rglob("error-rank-*.json")]
        oom=next(((p,e) for p,e in errs if e["hbm_oom"]),None)
        if oom:
            status="oom"
        elif isinstance(error, NoUsablePolicyError):
            status="incomplete"
        else:
            status="blocked" if phase=="preflight" else "failed"
        result.update(status=status,issues=[str(error)])
        failure=root/"error.log"
        failure.write_text(traceback.format_exc(),encoding="utf-8")
        during=any("start_ns" in r and r.get("wall_s") is None for r in result["recoveries"])
        result["error_evidence"]=dict(stage="recovery" if during else phase,device=oom[1]["device"] if oom else None,
                                      log=str(oom[0] if oom else failure))
    finally:
        result["pp_search"]=attempts
        save(root/"calibration"/"pp-search.json",attempts)
        name = "pending.json" if spec["mode"] == ATOMIC else "measurements.json"
        save(root/"measurements"/name,result)
        repo=Path(__file__).resolve().parents[2]
        def git(*args):
            return subprocess.check_output(["git","-c",f"safe.directory={repo.as_posix()}","-C",str(repo),*args],text=True).strip()
        save(root/"manifest.json",dict(reference=row,method="chameleon",schema_version=spec["schema_version"],argv=sys.argv,commit=git("rev-parse","HEAD"),
             dirty=bool(git("status","--porcelain")),image=spec["image"],env={k:os.getenv(k) for k in spec["env"]},
             **{k:v for k,v in result.items() if k not in ("method","schema_version","pp_search","recoveries","stages")}))
    return result
