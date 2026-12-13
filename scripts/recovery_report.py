"""Summarize a single handoff directory, keeping diagnostics out of formal comparisons."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from chameleon.eval_io import read
from chameleon.eval_config import LOCAL


# diag_jit_raw_20261212.tar.gz, t2_ckpt32/{no_fault,single_gpu} measurements.
# Restart has zero credited commits. Its pause is outside the seven commit intervals.
CKPT_INTERVALS = (24.860815648920834, 2.1472932919859886, 27.082611290039495, 3.679954102030024,
                  3.691703758900985, 3.735569942044094, 3.7451139830518514)
CKPT_PAUSE = 111.70843224902637
CKPT_TOTAL = 74.3742825910449 + sum(CKPT_INTERVALS) + CKPT_PAUSE + 25.65895944298245
CKPT = dict(source="T2 Megatron ckpt 32g, different runtime, TP4 PP4 DP2, 16 active after restart",
            no_fault_t_s=2.102772393031046, post_t_s=3.724129227998977, recovery_credit_steps=0,
            restart_init_s=72.30342082597781, load_s=28.45486113196239, net_s=CKPT_PAUSE,
            fault_to_commit_s=CKPT_PAUSE+CKPT_INTERVALS[2], end_to_end_s=CKPT_TOTAL,
            samples_per_s=224/CKPT_TOTAL)
# T6 used rerouting. Only the first two commits are comparable after a policy change.
T6_LOSS = (12.765232503414154, 9.695068359375, 11.86799144744873, 11.600266635417938,
           10.94263043999672, 10.264938294887543, 9.889063715934753)
PHASES = ("detection_s","elapsed_before_decision_s","decision_s","comm_abort_s","comm_init_s",
          "actual_training_group_install_s","state_transfer_s","recovery_return_s","recovery_step_s",
          "wall_s","recovery_credit_steps","net_s","unattributed_s")


def summarize(m):
    world,case=m["world_size"],m["case_id"]
    spec=read(LOCAL/f"{world}g/{case}.json")
    if m["workload_id"]!=spec["workload_id"] or m["contract"]!=spec["contract"]:
        raise ValueError("measurement differs from pinned workload")
    steps=m["steps"]
    complete=(m["status"]=="ok" and m["progress_highwater"]==spec["train_iters"]
              and [s["iteration"] for s in steps]==list(range(1,spec["train_iters"]+1))
              and [s["window_iterations"] for s in m["stages"]]==spec["contract"]["steady_window"])
    rec=next(iter(m["recoveries"]),{})
    policy=rec.get("policy")
    if case=="single_gpu":
        complete=complete and rec.get("recovery_credit_steps")==1 and rec.get("wall_s") is not None
    steady=m["stages"][-1].get("t_s") if m["stages"] else None
    row=dict(world_size=world, case_id=case, status=m["status"], complete=complete, issues=m["issues"],
             error_evidence=m.get("error_evidence"), oom=True if m["status"]=="oom" else False if complete else None,
             policy=policy, selector_policy=rec.get("selector_policy"), selection_reason=rec.get("selection_reason"),
             execution_reason=rec.get("execution_reason"), candidates=rec.get("candidates",rec.get("rejected_candidates",[])),
             precompute_s=m.get("precompute_s"), cache_hits=rec.get("candidate_cache_hits"),
             transfer_calibration_s=m.get("transfer_calibration_s"), t_s=steady,
             window_iterations=m["stages"][-1]["window_iterations"] if m["stages"] else [],
             phases={k:rec.get(k) for k in PHASES} if rec else {}, lifecycle=m.get("lifecycle"),
             shutdown=m.get("shutdown"),
             loss=[s["loss"] for s in steps], peak_recovery_bytes=rec.get("recovery_peak_bytes"))
    if world==32:
        limit=len(T6_LOSS) if policy=="rerouting" else 2
        row["loss_delta_vs_T6"]=[x-y for x,y in zip(row["loss"],T6_LOSS[:limit])]
    if complete:
        # Chameleon includes recovery inside the first resumed commit interval.
        wall=m["lifecycle"]["init_s"]+sum(s["commit_interval_s"] for s in steps)+m["lifecycle"]["teardown_s"]
        row.update(end_to_end_s=wall,samples_per_s=sum(s["samples"] for s in steps)/wall)
    if case=="no_fault":
        row.update(estimated_t_s=m.get("estimated_step_time_s"),step_relative_error=m.get("step_relative_error"))
        return row
    post=[s for s in steps if s["iteration"]>spec["faults"][0]["iteration"]]
    candidate=next((c for c in row["candidates"] if c["policy"]==policy),{})
    estimated=candidate.get("estimated_peak_bytes")
    step=candidate.get("estimated_step_time_s")
    actual=max((s["peak_allocated_bytes"] for s in post if s.get("peak_allocated_bytes") is not None),default=None)
    elapsed=rec.get("elapsed_before_decision_s")
    row.update(rerouting_completed=complete and policy=="rerouting",
               estimated_t_s=step,step_relative_error=step/steady-1 if step and steady and complete else None,
               estimated_peak_bytes=estimated,
               peak_allocated_bytes=actual,peak_reserved_bytes=max((s["peak_reserved_bytes"] for s in post),default=None),
               peak_relative_error=estimated/actual-1 if estimated and actual and complete else None,
               decision_within_one_second=elapsed<=1 if elapsed is not None else None,
               pp_after=[len(p) for p in rec.get("layout",{}).get("layouts",[])])
    return row


def report(directory):
    handoff=read(directory/"handoff.json")
    action=handoff["action"]
    if action not in ("run","diagnostic"):
        raise ValueError("a dry run has no measurements")
    diagnostic=action=="diagnostic"
    rows=[]
    for path in sorted(directory.glob("*g/**/measurements/measurements.json")):
        m=read(path)
        if diagnostic != bool(m.get("diagnostic") or m.get("kind")=="diagnostic"):
            raise ValueError("cannot mix formal and diagnostic measurements")
        if diagnostic and m.get("diagnostic")!="force_rerouting":
            raise ValueError("expected a forced rerouting diagnostic")
        rows.append(dict(summarize(m),source=str(path)))
    if not rows:
        raise ValueError("no published measurements")
    result=dict(commit=handoff["commit"],kind=action)
    if diagnostic:
        if len(rows)!=1 or rows[0]["world_size"]!=32 or rows[0]["case_id"]!="single_gpu":
            raise ValueError("expected exactly one 32g single_gpu diagnostic")
        return dict(result,formal_measurement=handoff["formal_measurement"],diagnostic=rows[0])
    result["formal"]=rows
    reference=next((r["t_s"] for r in rows if r["case_id"]=="no_fault" and r["complete"]),None)
    if 32 in handoff["worlds"]:
        result["interim_megatron_ckpt_32g"]=CKPT
        for r in rows:
            if r["world_size"]!=32 or r["case_id"]!="single_gpu" or not r["complete"]:
                continue
            r.update(post_over_no_fault=r["t_s"]/reference if reference else None,
                     vs_ckpt_ratio=dict(fault_to_commit=r["phases"]["wall_s"]/CKPT["fault_to_commit_s"],
                                        net=r["phases"]["net_s"]/CKPT["net_s"],post_t=r["t_s"]/CKPT["post_t_s"],
                                        samples_per_s=r["samples_per_s"]/CKPT["samples_per_s"]))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(report(parser.parse_args().directory),indent=2,ensure_ascii=False,allow_nan=False))
