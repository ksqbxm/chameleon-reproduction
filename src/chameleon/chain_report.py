"""Reduce commit evidence using the SOFT e2b5d5c and 87cd91c chain metrics."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .chain_data import digest, sha, verify_batch
from .chain_faults import BURST_V5_SHA256, GPT_MODELS, burst_contract, load_stream, resolve_event
from .eval_io import read, save

PHASES = ("detect_s", "abort_s", "decide_s", "world_rebuild_s", "group_build_s",
          "state_transfer_s", "barrier_s", "recovery_step_wall_s")
T0 = 20


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _windows(durations, gbs):
    result = {"raw_steps_s": durations}
    for name, start in (("all", 0), ("from_2", 1), ("from_4", 3)):
        times = durations[start:]
        median = statistics.median(times)
        result[name] = dict(n=len(times), median_s=median, samples_per_s=gbs / median,
                            cv=statistics.pstdev(times) / statistics.mean(times))
    return result


def _peaks(commits, start, stop):
    ranks = {}
    for step in range(start, stop):
        for rank, row in commits[step].items():
            values = ranks.setdefault(str(rank), {"allocated_bytes": 0, "reserved_bytes": 0})
            for name in values:
                values[name] = max(values[name], row["peak_" + name])
    result = {"by_rank": ranks}
    for kind in ("allocated", "reserved"):
        field = kind + "_bytes"
        top = max(sorted(ranks, key=int), key=lambda r: ranks[r][field])
        result["max_" + field] = ranks[top][field]
        result[kind + "_rank"] = int(top)
    return result


def _mapping(layout, world, layers, gbs, routed=False):
    """Map physical ranks in v2 order. Rerouted holes have no native physical rank."""
    slots = [None] * world
    replicas = layout["replicas"]
    _check(layout["version"] == 2 and sum(r["num_microbatches"] for r in replicas) == gbs
           and len({r["replica_id"] for r in replicas}) == len(replicas), "invalid layout v2")
    for rep in replicas:
        end = 0
        for i, stage in enumerate(rep["stages"]):
            low, high = stage["layers"]
            ranks = stage["ranks"]
            _check(low == end < high and (len(ranks) == stage["tp_size"] > 0 or (routed and not ranks)),
                   f"invalid segment in replica {rep['replica_id']} stage {i}")
            end = high
            for tp, rank in enumerate(ranks):
                _check(0 <= rank < world and slots[rank] is None, f"invalid or repeated rank {rank}")
                slots[rank] = [rep["replica_id"], i, tp]
        _check(end == layers and rep["num_microbatches"] > 0, "incomplete replica")
    return slots


def _step(i, rows, slots, layout, clock, gbs, hashes, recovery, routed, vocab, idle_count, soft_smoke):
    _check(rows.keys() == {r for r, pos in enumerate(slots) if pos}, f"incomplete commit at step {i}")
    lr = None if soft_smoke else rows[clock]["learning_rate"]
    if not soft_smoke:
        _check(math.isfinite(lr) and lr > 0, f"bad learning rate at step {i}")
        _check(all(row["active_count"] == len(rows) and row["idle_count"] == idle_count
                   for row in rows.values()), f"bad rank counts at step {i}")
    losses, batch = {}, []
    if routed:
        batch = [None] * gbs
    for rank, row in rows.items():
        _check(row["consumed_samples"] == i * gbs and not row.get("skipped")
               and row["rank_location"] == slots[rank] and row["recovery"] == recovery
               and row.get("padded_vocab_size", vocab) == vocab, f"bad step {i}, rank {rank}")
        if row["loss"] is not None:
            losses[str(rank)] = row["loss"]
        witnesses = row["samples"]
        if slots[rank][1:] != [0, 0]:
            _check(not witnesses, f"unexpected input on rank {rank} at step {i}")
        if routed and witnesses:
            for j, sample in zip(row["sample_indices"], witnesses, strict=True):
                _check(0 <= j < gbs and batch[j] is None, f"duplicate routed sample at step {i}")
                batch[j] = sample
    if not routed:
        for rep in layout["replicas"]:
            witnesses = rows[rep["stages"][0]["ranks"][0]]["samples"]
            _check(len(witnesses) == rep["num_microbatches"], f"wrong replica size at step {i}")
            batch.extend(witnesses)
    _check(None not in batch and losses and all(map(math.isfinite, losses.values())),
           f"missing samples or invalid loss at step {i}")
    checksum = verify_batch(batch, i, gbs, hashes)
    row = rows[clock]
    _check(row.get("batch_sha256", checksum) == checksum, f"live batch digest differs at step {i}")
    start, end, duration = row["interval_start_s"], row["interval_end_s"], row["commit_interval_s"]
    _check(duration > 0 and math.isclose(end-start, duration, abs_tol=1e-6), f"bad clock at step {i}")
    primary = min(losses, key=int)
    return dict(iteration=i, start_s=start, end_s=end, duration_s=duration, samples=gbs,
                sample_start=(i-1)*gbs, cache_start=(i-1)*gbs % (128*len(hashes)), batch_sha256=checksum,
                batch_verified=True, learning_rate=lr, active_count=len(rows), idle_count=idle_count,
                loss=losses[primary], loss_rank=int(primary),
                loss_by_rank=losses, loss_agrees=len(set(losses.values())) == 1)


def _cost(steps, mark, phases, gbs):
    """One recovery commit, two aftershocks, then the first valid 3..6 step CV window."""
    times = [s["duration_s"] for s in steps]
    _check(6 <= len(times) <= 9, "invalid recovery window length")
    stop = 6
    while stop < 9 and statistics.pstdev(times[3:stop]) / statistics.mean(times[3:stop]) > .03:
        stop += 1
    _check(stop == len(times), "incorrect CV extension")
    windows = _windows(times, gbs)
    tk = windows["from_4"]["median_s"]
    first = steps[0]
    signal = mark["injection_s"]
    _check(first["start_s"] <= signal <= mark["exit_ready_s"] <= first["end_s"],
           "injection or exit outside the recovery interval")
    wall = first["end_s"] - signal
    prefix = signal - first["start_s"]
    discarded = mark["actual_offset_s"]
    recovered = first["samples"]
    post = gbs / tk
    credit = recovered / post
    base = max(0., wall - credit)
    excess = [max(0., t-tk) for t in times[1:3]]
    after = sum(excess)
    residual = wall - sum(phases.values())
    return dict(windows=windows, t_k=times[3:], observed_step_s=tk,
                cv_extended=len(times) > 6, high_cv=windows["from_4"]["cv"] > .03,
                G_rec=recovered, Q_post=post, R_wall_s=wall, R_eq_base_s=base, R_eq_s=base+after,
                aftershock_s=times[1:3], aftershock_excess_s=excess, charged_aftershock_s=after,
                discarded_timer_s=discarded, discarded_since_commit_s=prefix,
                before_timer_s=prefix-discarded, prefix_plus_R_eq_s=prefix+base+after,
                observed_credit_s=credit, phases=phases,
                first_excess_s=phases["recovery_step_wall_s"]-tk,
                wall_minus_phase_sum_s=residual, unattributed_s=residual)


def _commit_breakdown(event, duration):
    # Older Chameleon runs and SOFT have only the original inclusive PHASES.
    if "commit_breakdown_s" not in event:
        return {}
    parts = event["commit_breakdown_s"]
    residual = event["residual_s"]
    harness = math.fsum(v for k, v in parts.items() if k.startswith("harness_"))
    _check(all(math.isfinite(v) and v >= 0 for v in parts.values()), "invalid commit timer")
    _check(math.isclose(event["commit_interval_s"], duration, abs_tol=1e-6)
           and math.isclose(math.fsum(parts.values()) + residual, duration, abs_tol=1e-6)
           and math.isclose(harness, event["harness_s"], abs_tol=1e-6),
           "recovery timers do not match the commit interval")
    return dict(commit_interval_s=duration, commit_breakdown_s=parts, residual_s=residual,
                harness_s=harness, worker_max_s=event["worker_max_s"])


def _measure(root, report, table):
    receipt = read(root / "measurements/shared_samples.json")
    plans, initial = table["events"], table["initial_layout"]
    gbs, world = table["gbs"], report["world_size"]
    layers = initial["replicas"][0]["stages"][-1]["layers"][1]
    soft_smoke = table["sequence_id"] == "smoke" and initial["replicas"][0]["stages"][0]["tp_size"] == 4
    clock = min(plans[-1]["active_ranks"]) if soft_smoke else 0
    draws = None
    initial_steps = T0
    if report["model"] in GPT_MODELS or report.get("fault_stream_version") == 5:
        _check(report["sequence_sha256"] == BURST_V5_SHA256 and report.get("fault_stream_version") == 5,
               "expected the pinned v5 contract")
        contract = burst_contract(digest=BURST_V5_SHA256)
        initial_steps = contract["initial_steps"]
        pp = table["initial_pp"]
        dp = len(initial["replicas"])
        _check(table["initial_steps"] == initial_steps
               and pp * dp == world == contract["model_specs"][report["model"]]["world_size"]
               and layers == contract["model_specs"][report["model"]]["layers"]
               and all(len(r["stages"]) == pp and r["num_microbatches"] == 4*pp
                       and all(s["tp_size"] == 1 for s in r["stages"])
                       for r in initial["replicas"]), "wrong v5 initial layout or step count")
        report.update(initial_steps=initial_steps, initial_tp=1, initial_pp=pp, initial_dp=dp,
                      initial_microbatches_per_replica=gbs // dp)
    if not soft_smoke and report["sequence_sha256"]:
        path = root / "sequence.json"
        _check(sha(path) == report["sequence_sha256"], "wrong frozen sequence digest")
        if report.get("fault_stream_version") in (3, 5):
            _check(table["sequence_id"].startswith("S"), "wrong burst case")
            sequence = load_stream(report, table["sequence_id"])
        else:
            sequence = read(path)
        draws = sequence["events"]
        _check(sequence["sequence_id"] == table["sequence_id"] and len(draws) == report["planned_faults"],
               "wrong frozen sequence or event count")
    report.update(clock_rank=clock, cache_sha256=receipt["cache_sha256"], capacity_bytes={})
    commits, waits = defaultdict(dict), defaultdict(dict)
    signals, phases, clocks = {}, {}, {}
    verified = False
    with (root / "measurements/events.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            rank, kind = row["rank"], row["event"]
            if kind == "error":
                report["errors"].append(row)
                continue
            _check(row.get("attempt", 0) == 0 and row["clock_id"]
                   and clocks.setdefault(rank, row["clock_id"]) == row["clock_id"],
                   f"attempt or monotonic clock changed on rank {rank}")
            if kind == "runtime":
                report["capacity_bytes"][str(rank)] = row["memory_bytes"]
            elif kind == "commit":
                step = commits[row["iteration"]]
                _check(rank not in step, f"duplicate commit from rank {rank}")
                step[rank] = row
            elif kind == "recovery_diagnostic_span" and row["name"] == "donor_grad_sync":
                waits[row["iteration"]][str(rank)] = row["gpu_wait_ms"] / 1000
            elif rank == clock and kind == "chain_t0_verified":
                verified = row["steps"] == initial_steps and row["samples"] == initial_steps*gbs
            elif rank == clock and kind in ("chain_fault", "chain_recovery"):
                dest = signals if kind == "chain_fault" else phases
                index = row["fault_index"]
                _check(index not in dest, f"duplicate {kind} at fault {index}")
                dest[index] = row
    report["clock_id"] = clocks[clock]
    _check(set(map(int, report["capacity_bytes"])) == set(range(world)), "missing runtime evidence")
    steps = report["steps"]

    def collect(stop, layout, slots, recovery=False, routed=False):
        start = len(steps) + 1
        for i in range(start, stop):
            step = _step(i, commits[i], slots, layout, clock, gbs, receipt["batch_sha256"],
                         recovery and i == start, routed, report["padded_vocab_size"], len(alive-active), soft_smoke)
            _check(not steps or math.isclose(steps[-1]["end_s"], step["start_s"], abs_tol=1e-6,
                                              rel_tol=0.), f"non-contiguous commit interval at step {i}")
            steps.append(step)
        return steps[start-1:]

    active = set(range(world))
    alive = active.copy()
    slots = _mapping(initial, world, layers, gbs)
    report["rank_mapping"] = slots
    collect(initial_steps+1, initial, slots)
    _check(verified, "missing live t0 batch verification")
    durations = [s["duration_s"] for s in steps]
    report["t0"] = dict(batch_verified=True, first_batch_sha256=steps[0]["batch_sha256"],
                        windows=_windows(durations, gbs), peak=_peaks(commits, 1, initial_steps+1))
    report["t0"][f"steps_2_{initial_steps}_s"] = durations[1:]
    reference = report["t0"]["windows"]["from_4"]["median_s"]
    if report.get("fault_stream_version") == 5:
        report["Q0"] = gbs / reference
    for k, plan in enumerate(plans, 1):
        report["failed_fault_index"] = k
        mark = signals[k]
        start = mark["iteration"]
        end = signals[k+1]["iteration"] if k+1 in signals else len(commits)+1
        _check(plan["fault_index"] == k and start == len(steps)+1
               and mark["requested_offset"] == plan["offset"]
               and math.isclose(reference, mark["reference_step_s"], abs_tol=1e-6),
               f"fault offset, reference step or boundary differs at fault {k}")
        if not soft_smoke:
            draw = draws[k-1] if draws is not None else {f: plan[f] for f in ("fault_index", "kind", "u", "offset")}
            resolved = resolve_event(draw, active, alive, world)
            _check(all(mark[key] == plan[key] == value for key, value in resolved.items()),
                   f"fault mapping differs from pre-injection layout at fault {k}")
        failed = set(plan["failed_ranks"])
        victims = active & failed
        _check(victims and failed <= alive and len(failed) == len(plan["failed_ranks"]),
               f"invalid physical victims at fault {k}")
        alive -= failed
        strategy = plan.get("strategy") or plan["policy"]
        routed = strategy == "rerouting"
        layout = plan["layout"]
        slots = _mapping(layout, world, layers, gbs, routed)
        active = {r for r, pos in enumerate(slots) if pos}
        _check(active <= alive and clock in active and sorted(active) == sorted(plan["active_ranks"])
               and sorted(alive-active) == sorted(plan["idle_ranks"]), f"bad rank assignment at fault {k}")
        window = collect(end, layout, slots, True, routed)
        if report.get("fault_stream_version") == 5:
            _check(phases.keys() == signals.keys() and phases[k]["iteration"] == start,
                   "recovery step differs from injection step")
        spans = {p: phases[k][p] for p in PHASES}
        _check(all(math.isfinite(v) and v >= 0 for v in spans.values()), f"bad phase at fault {k}")
        data = _cost(window, mark, spans, gbs)
        data.update(_commit_breakdown(phases[k], window[0]["duration_s"]))
        donors = waits[start]
        summary = dict(plan, strategy=strategy, status="selected",
                       active_victims=sorted(victims), idle_victims=sorted(failed-victims),
                       active_count=len(active), idle_count=len(alive-active),
                       cumulative_lost=world-len(alive), lost_fraction=(world-len(alive))/world,
                       rank_mapping=slots, iteration=start, injection_s=mark["injection_s"],
                       reference_step_s=reference, actual_offset_s=mark["actual_offset_s"],
                       planned_timer_s=plan["offset"] * reference,
                       prefix_microbatches=mark["prefix_microbatches"], exit_ready_s=mark["exit_ready_s"],
                       mtti_s=table["mtti_s"], donor_ranks=sorted(map(int, donors)),
                       donor_wait_by_rank_s=donors, donor_grad_wait_s=max(donors.values(), default=None),
                       recovery_peak=_peaks(commits, start, start+1), aftershock_peak=_peaks(commits, start+1, start+3),
                       steady_peak=_peaks(commits, start+3, end), **data)
        for selected in plan.get("candidates", ()):
            if selected["selected"]:
                predicted = selected["estimated_step_time_s"]
                summary.update(predicted_step_s=predicted, Q=gbs/predicted,
                               predicted_peak_bytes=selected["estimated_peak_bytes"],
                               predicted_recovery_peak_bytes=selected["estimated_transient_peak_bytes"],
                               predicted_transition_s=selected["estimated_transition_time_s"])
        report["faults"].append(summary)
        reference = data["observed_step_s"]
    _check(len(steps) == len(commits) and len(signals) == len(plans) == report["planned_faults"],
           "unexpected or incomplete fault chain")
    report["failed_fault_index"] = None


def _write_reports(root, report, provenance):
    fields = ("fault_index", "iteration", "strategy", "status", "failed_ranks", "active_count",
              "idle_count", "rerouting_infeasible_reason", "offset", "reference_step_s",
              "planned_timer_s", "discarded_timer_s", "discarded_since_commit_s", "before_timer_s",
              *PHASES, "unattributed_s", "first_excess_s", "R_wall_s", "G_rec", "Q_post",
              "observed_credit_s", "R_eq_base_s", "charged_aftershock_s", "R_eq_s", "prefix_plus_R_eq_s",
              "t_k", "observed_step_s", "cv_extended", "high_cv", "predicted_step_s",
              "predicted_transition_s", "mtti_s")
    lines = [f"# Chameleon · {report['sequence_id']}", "",
             f"状态 {report['status']}，已提交 {len(report['steps'])} 步，"
             f"已记录 {len(report['faults'])}/{report['planned_faults']} 次故障。",
             f"运行提交 `{provenance.get('commit', '未记录')}`。", ""]
    if report.get("failure_reason"):
        lines += [report["failure_reason"], ""]
    if report["steps"]:
        lines += [f"首批 SHA-256 为 `{report['steps'][0]['batch_sha256']}`。", ""]
    profile = report["profiling"]
    if profile:
        lines += ["## 规划器实测输入", "", "| 字段 | 值 |", "|---|---|"]
        lines.extend(f"| {key} | `{value}` |" for key, value in profile.items())
        lines += [""]
    else:
        lines += ["本次未使用规划器标定数据。", ""]
    lines += ["## 与论文设置的差异", "",
              "本实验固定 TP1，三套系统共用的 layout v2 要求每段至少包含一个 decoder 层。"
              "初始切分保留本仓 minimax 的同分规则。仅在副本切分一致、微批均分且有完整同段健康副本时考虑改道。"
              "以定时信号模拟故障检测，进程在通信安全点退出，未模拟 RCCL 集合通信中途被强杀。", ""]
    if report["faults"]:
        if "commit_breakdown_s" in report["faults"][0]:
            lines += ["## 恢复步计时", "",
                      "相邻提交间隔等于 commit_breakdown_s 各项之和加 residual_s。"
                      "harness_s 汇总其中的 harness_ 项，worker_max_s 是各工作进程的单项最大值，均不重复加总。"
                      "原有 phases 和 R_wall 保持原口径。", ""]
        lines += ["## 恢复记录", "", "时间单位为秒。稳态步长取恢复步及两步余波后的 3–6 步中位数。",
                  "", "| 事件 | 提交步 | 故障卡 | 策略 | 活动卡 | R_wall | R_eq | 稳态步长 | 改道不可行原因 |",
                  "|---:|---:|---|---|---:|---:|---:|---:|---|"]
    extra = ("sequence", "observed_R_eq_s", "aftershock_1_s", "aftershock_2_s", "calibration_digest",
             "recovery_peak_bytes", "aftershock_peak_bytes", "steady_peak_bytes")
    with (root / "faults.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*fields, *extra))
        writer.writeheader()
        for event in report["faults"]:
            row = {key: event.get(key) for key in fields}
            row.update(event["phases"], sequence=report["sequence_id"], observed_R_eq_s=event["R_eq_s"],
                       aftershock_1_s=event["aftershock_s"][0], aftershock_2_s=event["aftershock_s"][1],
                       calibration_digest=report["calibration_digest"])
            for name in ("recovery_peak", "aftershock_peak", "steady_peak"):
                row[name + "_bytes"] = event[name]["max_allocated_bytes"]
            writer.writerow(row)
            lines.append(f"| {row['fault_index']} | {row['iteration']} | {row['failed_ranks']} | "
                         f"{row['strategy']} | {row['active_count']} | {row['R_wall_s']:.6f} | "
                         f"{row['R_eq_s']:.6f} | {row['observed_step_s']:.6f} | "
                         f"{row['rerouting_infeasible_reason'] or '—'} |")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def reduce_run(root, table, provenance=None, failure=None):
    """Publish the measured prefix even if the run or evidence validation failed."""
    root = Path(root)
    provenance = provenance or {}
    profile = provenance.get("profiling") or {}
    initial = table["initial_layout"]
    world = sum(len(s["ranks"]) for r in initial["replicas"] for s in r["stages"])
    report = dict(schema_version=1, system="chameleon", world_size=world, model=table["model"],
                  gbs=table["gbs"], initial_layout=initial, mtti_s=table["mtti_s"],
                  lr_decay_iters=table.get("lr_decay_iters"),
                  sequence_id=table["sequence_id"], sequence_sha256=table.get("sequence_sha256"),
                  budget_gib=table["budget_gib"], padded_vocab_size=table.get("padded_vocab_size",152576),
                  sample_cycle=table.get("sample_cycle",192000),
                  table_sha256=digest(table), profiling=profile,
                  calibration_digest=table.get("calibration_digest") or profile.get("profile_hash"),
                  planned_faults=table.get("planned_faults", len(table["events"])),
                  fault_injection=dict(active="timer_signal_then_communication_safe_point_exit",
                                       mid_collective_kill=False,
                                       synthetic=table["model"] == "synthetic"),
                  status="ok", failed_fault_index=None, errors=[], steps=[], faults=[])
    if table.get("fault_stream_version") in (3, 5):
        report["fault_stream_version"] = table["fault_stream_version"]
    save(root / "measurements/decision_table.json", table)
    causes = [str(failure)] if failure else []
    try:
        _measure(root, report, table)
    except (KeyError, ValueError, OSError, IndexError, ArithmeticError, TypeError) as error:
        causes.append(f"{type(error).__name__}: {error}")
    causes.extend(f"rank {row['rank']} {row.get('message', 'error')}" for row in report["errors"])
    if causes:
        reason = " | ".join(causes)
        oom = "out of memory" in reason.lower() or any(e.get("status") == "oom" for e in report["errors"])
        report.update(status="oom" if oom else "failed", failure_reason=reason)
    steps = report["steps"]
    report.update(total_samples=sum(s["samples"] for s in steps),
                  total_wall_s=steps[-1]["end_s"] - steps[0]["start_s"] if steps else None)
    _write_reports(root, report, provenance)
    save(root / "chain_summary.json", report)
    return report
