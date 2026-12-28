"""Persistent DP/PP training and survivor recovery at committed safe points."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import tempfile
import threading
import time
import traceback

from .contracts import (ClusterState, FailureEvent, ModelConfig, UnrecoverableStateError,
                        WorkerIdentity, _finite, _integer, stable_hash)
from .data import next_sample_ids
from .environment import validate_device
from .global_loss import GlobalBatchAccounting
from .schedule import build_1f1b_schedule
from .step import StepCommit
from .restorer import TargetSlot, synchronization_rounds
from .process_control import (ProcessAuditError, child_process_leaks, close_processes,
                              terminate_processes, wait_processes, write_json_atomic)


class _Topology:
    def _validate_state(self):
        if self.state.global_batch_size != self.config.global_batch_size:
            raise ValueError("cluster and model global batch sizes must match")
        if {w.rank for w in self.state.workers} != set(range(len(self.state.workers))):
            raise ValueError("runtime requires dense ranks, independent of stable worker IDs")

    @property
    def global_micro_batches(self):
        return (self.config.global_batch_size + self.config.micro_batch_size - 1) // self.config.micro_batch_size

    @property
    def ranks(self):
        return tuple(sorted(self.state.workers, key=lambda worker: worker.rank))

    def location(self, rank):
        _integer("rank", rank, 0)
        for pipeline, ranks in enumerate(self.pipeline_ranks):
            if rank in ranks:
                return pipeline, ranks.index(rank)
        raise ValueError("rank must belong to the topology")

    @property
    def module_owners(self):
        return {module: tuple(sorted(self.pipeline_ranks[p][s]
                                    for p, layout in enumerate(self.layouts)
                                    for s, stage in enumerate(layout)
                                    if module in stage and self.pipeline_ranks[p][s] is not None))
                for module in (name for stage in self.layouts[0] for name in stage)}

    def validate_staged_parameters(self, staged, dense, required):
        # module_owners scans the whole target layout. Build it once for this
        # generation, not once per survivor per parameter and Adam tensor.
        owners = self.module_owners
        expected = {rank: set() for rank in dense.values()}
        for tensor in required:
            for rank in owners[tensor.module_id]:
                expected[rank].add(tensor.parameter_name)
        for row in staged:
            if set(row["parameter_names"]) != expected[dense[row["worker"].worker_id]]:
                raise RuntimeError("staged target parameter ownership differs from selected plan")

    @property
    def synchronization_rounds(self):
        return synchronization_rounds({module: tuple(self.ranks[rank].worker_id for rank in owners)
                                       for module, owners in self.module_owners.items()})

    def micro_batches(self, state: ClusterState, pipeline: int):
        _integer("pipeline", pipeline, 0)
        if pipeline >= self.dp_size:
            raise ValueError("pipeline must belong to the topology")
        if (state.workers != self.state.workers or state.generation != self.state.generation
                or state.global_batch_size != self.config.global_batch_size):
            raise ValueError("step state must match the runtime topology")
        ids = next_sample_ids(state)
        size = self.config.micro_batch_size
        batches = tuple(ids[start:start + size] for start in range(0, len(ids), size))
        start = sum(self.pipeline_micro_batches[:pipeline])
        return batches[start:start + self.pipeline_micro_batches[pipeline]]

    def _validate_layouts(self, layouts):
        from .model import validate_stage_layout

        for layout in layouts:
            validate_stage_layout(self.config, layout)


@dataclass(frozen=True)
class SymmetricTopology(_Topology):
    state: ClusterState
    config: ModelConfig
    stage_modules: tuple[tuple[str, ...], ...]

    def __post_init__(self):
        self._validate_layouts((self.stage_modules,))
        self._validate_state()
        if len(self.state.workers) % self.pp_size:
            raise ValueError("symmetric workers must fill every DP/PP stage")
        if self.global_micro_batches % self.dp_size:
            raise ValueError("symmetric runtime requires equal positive micro-batch counts")

    @property
    def pp_size(self):
        return len(self.stage_modules)

    @property
    def dp_size(self):
        return len(self.state.workers) // self.pp_size

    @property
    def layouts(self):
        return (self.stage_modules,) * self.dp_size

    @property
    def pipeline_lengths(self):
        return (self.pp_size,) * self.dp_size

    @property
    def pipeline_micro_batches(self):
        return (self.global_micro_batches // self.dp_size,) * self.dp_size

    @property
    def pipeline_ranks(self):
        return tuple(tuple(range(p * self.pp_size, (p + 1) * self.pp_size)) for p in range(self.dp_size))


@dataclass(frozen=True)
class DynamicTopology(_Topology):
    """Initial training layout; plan/manifest metadata never restores old tensors."""
    state: ClusterState
    config: ModelConfig
    layouts: tuple[tuple[tuple[str, ...], ...], ...]
    pipeline_micro_batches: tuple[int, ...]
    pipeline_ranks: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        if not isinstance(self.layouts, tuple) or not self.layouts:
            raise ValueError("layouts must be a nonempty tuple")
        self._validate_layouts(self.layouts)
        self._validate_state()
        if not isinstance(self.pipeline_micro_batches, tuple):
            raise ValueError("pipeline micro-batch counts must be a tuple")
        for count in self.pipeline_micro_batches:
            _integer("pipeline micro-batch count", count)
        if (len(self.pipeline_micro_batches) != self.dp_size
                or sum(self.pipeline_micro_batches) != self.global_micro_batches):
            raise ValueError("pipeline micro-batch counts must preserve the global count")
        if self.pipeline_ranks == ():
            offset, pipelines = 0, []
            for length in self.pipeline_lengths:
                pipelines.append(tuple(range(offset, offset + length)))
                offset += length
            object.__setattr__(self, "pipeline_ranks", tuple(pipelines))
        if (not isinstance(self.pipeline_ranks, tuple)
                or any(not isinstance(ranks, tuple) for ranks in self.pipeline_ranks)
                or tuple(map(len, self.pipeline_ranks)) != self.pipeline_lengths):
            raise ValueError("pipeline ranks must match layout lengths")
        ranks = tuple(rank for pipeline in self.pipeline_ranks for rank in pipeline)
        for rank in ranks:
            _integer("pipeline rank", rank, 0)
        if len(ranks) != len(self.ranks) or set(ranks) != set(range(len(self.ranks))):
            raise ValueError("pipeline ranks must cover each dense rank exactly once")

    @property
    def dp_size(self):
        return len(self.layouts)

    @property
    def pipeline_lengths(self):
        return tuple(map(len, self.layouts))

    @classmethod
    def from_plan(cls, plan, config, *, state: ClusterState, assignments):
        if not plan.feasible:
            raise ValueError("runtime requires a feasible dynamic plan")
        if plan.time.derivation["profile_identity"]["config_hash"] != stable_hash(asdict(config)):
            raise ValueError("runtime config must match the dynamic plan profile")
        if (not isinstance(state, ClusterState) or state.global_batch_size != plan.global_batch_size
                or state.generation not in (plan.generation, plan.generation + 1)):
            raise ValueError("target state must match the dynamic plan batch and generation")
        target_workers = {worker.worker_id: worker for worker in state.workers}
        if set(target_workers) != {worker.worker_id for worker in plan.survivors}:
            raise ValueError("target state must contain exactly the dynamic plan survivors")
        if (not isinstance(assignments, tuple)
                or any(not isinstance(assignment, tuple) or len(assignment) != 2
                       or not isinstance(assignment[0], TargetSlot)
                       or not isinstance(assignment[1], WorkerIdentity)
                       for assignment in assignments)):
            raise ValueError("assignments must be an immutable tuple of slot/worker pairs")
        slots = {(slot.pipeline, slot.stage): (slot, worker) for slot, worker in assignments}
        assigned_workers = tuple(worker for _, worker in assignments)
        expected = {(p, s) for p, layout in enumerate(plan.layouts) for s in range(len(layout))}
        if (len(slots) != len(assignments) or set(slots) != expected
                or len(set(assigned_workers)) != len(assigned_workers)
                or set(assigned_workers) != set(plan.survivors)
                or any(slot.modules != plan.layouts[p][s] or worker not in plan.survivors
                       for (p, s), (slot, worker) in slots.items())):
            raise ValueError("assignments must match dynamic plan slots and survivor identities")
        ranks = tuple(tuple(target_workers[slots[p, s][1].worker_id].rank for s in range(length))
                      for p, length in enumerate(plan.pipeline_lengths))
        return cls(state, config, plan.layouts, plan.pipeline_micro_batches, ranks)


@dataclass(frozen=True)
class ReroutingTopology(_Topology):
    """Initial logical slots, with missing tasks served by existing same-stage peers."""
    state: ClusterState
    config: ModelConfig
    stage_modules: tuple[tuple[str, ...], ...]
    pipeline_micro_batches: tuple[int, ...]
    pipeline_ranks: tuple[tuple[int | None, ...], ...]

    def __post_init__(self):
        self._validate_layouts((self.stage_modules,))
        self._validate_state()
        if (not isinstance(self.pipeline_ranks, tuple) or not self.pipeline_ranks
                or any(not isinstance(row, tuple) or len(row) != self.pp_size for row in self.pipeline_ranks)):
            raise ValueError("logical pipeline rank slots must match the unchanged stage layout")
        ranks = tuple(rank for row in self.pipeline_ranks for rank in row if rank is not None)
        for rank in ranks:
            _integer("native rank", rank, 0)
        if len(ranks) != len(self.ranks) or set(ranks) != set(range(len(self.ranks))):
            raise ValueError("native slots must cover each physical rank exactly once; no idle workers")
        if (not isinstance(self.pipeline_micro_batches, tuple)
                or len(self.pipeline_micro_batches) != self.dp_size):
            raise ValueError("pipeline micro-batch counts must match logical pipelines")
        for count in self.pipeline_micro_batches:
            _integer("pipeline micro-batch count", count)
        if sum(self.pipeline_micro_batches) != self.global_micro_batches:
            raise ValueError("pipeline micro-batch counts must preserve the global count")
        if any(all(row[stage] is None for row in self.pipeline_ranks) for stage in range(self.pp_size)):
            raise ValueError("rerouting infeasible: Fi >= Ndp leaves no healthy same-stage peer")

    @property
    def pp_size(self):
        return len(self.stage_modules)

    @property
    def dp_size(self):
        return len(self.pipeline_ranks)

    @property
    def layouts(self):
        return (self.stage_modules,) * self.dp_size

    @property
    def pipeline_lengths(self):
        return (self.pp_size,) * self.dp_size

    @property
    def logical_slots(self):
        return self.dp_size * self.pp_size

    def task_rank(self, pipeline, stage, micro_batch):
        for name, value in (("pipeline", pipeline), ("stage", stage), ("micro_batch", micro_batch)):
            _integer(name, value, 0)
        if pipeline >= self.dp_size or stage >= self.pp_size:
            raise ValueError("task must belong to a logical pipeline/stage")
        if micro_batch >= self.pipeline_micro_batches[pipeline]:
            raise ValueError("micro_batch must belong to its logical pipeline")
        native = self.pipeline_ranks[pipeline][stage]
        if native is not None:
            return native
        # Match DecisionCenter's stable peer ordering; balance all missing slots together.
        peers = sorted((row[stage] for row in self.pipeline_ranks if row[stage] is not None),
                       key=lambda rank: self.ranks[rank].worker_id)
        offset = sum(self.pipeline_micro_batches[p] for p in range(pipeline)
                     if self.pipeline_ranks[p][stage] is None)
        return peers[(offset + micro_batch) % len(peers)]

    @property
    def transfer_edges(self):
        return tuple(sorted({(self.task_rank(p, s, mb), self.task_rank(p, s + 1, mb))
                             for p, count in enumerate(self.pipeline_micro_batches)
                             for s in range(self.pp_size - 1) for mb in range(count)}))


class RuntimeErrorWithAudit(ProcessAuditError):
    pass


def _write_reply(connection, directory, rank, kind, worker, **values):
    """Send chain reports through the relay, without a second host opening a newly written file."""
    payload = dict(kind=kind, worker=asdict(worker), **values)
    if os.environ.get("CHAMELEON_EVAL_MODE") == "chain":
        connection.send_bytes(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode())
        return
    path = Path(directory) / f"rank-{rank}-{kind}.json"
    write_json_atomic(path, payload)
    connection.send_bytes(kind.encode("ascii"))


def _synchronize(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)


def _warm_pipeline(ranks, rank, group, device, dtype, shape):
    """Connect both directions of every pipeline edge before schedule-dependent P2P."""
    stage = ranks.index(rank)
    peers = ranks[max(0, stage - 1):stage] + ranks[stage + 1:stage + 2]
    return _warm_peers(peers, rank, group, device, dtype, shape)


def _warm_peers(peers, rank, group, device, dtype, shape):
    import torch
    import torch.distributed as dist

    messages = sorted((source, target) for peer in peers
                      for source, target in ((rank, peer), (peer, rank)))
    ops, rows = [], []
    for source, target in messages:
        sending = source == rank
        tensor = torch.full(shape, source + 1 if sending else 0, device=device, dtype=dtype)
        peer = target if sending else source
        ops.append(dist.P2POp(dist.isend if sending else dist.irecv, tensor, peer, group))
        rows.append(dict(action="send" if sending else "recv", peer_rank=peer,
                         device=str(device), shape=list(shape), tensor_bytes=tensor.numel() * tensor.element_size()))
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        _synchronize(device)
    for (source, _), op, row in zip(messages, ops, rows):
        row["value"] = op.tensor.flatten()[0].item()
        if not torch.all(op.tensor == source + 1).item():
            raise RuntimeError("pipeline connection warmup received the wrong peer value")
    return rows


def _exchange(topology, rank, group, batches, send, receive, device, dtype, origin):
    """Pair the current send with the next operation's receive, then drain both."""
    import torch
    import torch.distributed as dist

    ops, rows = [], []
    incoming = None
    if origin is not None:
        start = time.monotonic() - origin
    for action, specification in (("send", send), ("recv", receive)):
        if specification is None:
            continue
        kind, mb, peer, tensor = specification
        if action == "recv":
            tensor = torch.empty((len(batches[mb]), topology.config.sequence_length,
                                  topology.config.hidden_size), device=device, dtype=dtype)
            incoming = tensor
        else:
            tensor = tensor.detach().contiguous()
        ops.append(dist.P2POp(dist.isend if action == "send" else dist.irecv,
                             tensor, peer, group))
        rows.append({"action": action, "kind": kind, "micro_batch": mb,
                     "rank": rank, "peer_rank": peer,
                     "worker_id": topology.ranks[rank].worker_id,
                     "peer_worker_id": topology.ranks[peer].worker_id,
                     "shape": list(tensor.shape), "dtype": str(dtype),
                     "device": str(device), "tensor_bytes": tensor.numel() * tensor.element_size()})
    if ops:
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        if origin is not None:
            end = time.monotonic() - origin
            for row in rows:
                row.update(start_s=start, end_s=end)
    return incoming, rows


def _reduce_gradients(topology, rank, model, owner_groups, origin, optimizer=None, divisor=None):
    """Drain each owner color, then normalize each complete gradient once by B."""
    import torch.distributed as dist

    device = next(model.parameters()).device
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    module_parameters = {module: sorted((name, p) for name, p in parameters.items()
                                        if name.startswith(module + ".")) for module in model.module_ids}
    owners = topology.module_owners
    synced, allreduces = [], []
    # All pipelines finish their P2P before any rank changes collective groups.
    dist.barrier()
    for color, modules in enumerate(topology.synchronization_rounds):
        pending = []
        for module in modules:
            if rank not in owners[module]:
                continue
            for name, parameter in module_parameters[module]:
                gradient = optimizer.grads.get(parameter) if hasattr(optimizer, "grads") else parameter.grad
                if gradient is None:
                    raise RuntimeError(f"missing trainable gradient: {name}")
                launched = time.monotonic() - origin if origin is not None else None
                work = dist.all_reduce(gradient, op=dist.ReduceOp.SUM,
                                       group=owner_groups[module], async_op=True)
                pending.append((work, name, gradient, module, launched))
        # Each device owns at most one module in a color and uses one communicator.
        for work, *_ in pending:
            work.wait()
        if origin is not None:
            completed = time.monotonic() - origin
        for _, name, gradient, module, launched in pending:
            gradient.div_(divisor if divisor is not None else topology.config.global_batch_size)
            synced.append(name)
            allreduces.append(dict(parameter=name, module=module, color=color,
                                   owner_ranks=dist.get_process_group_ranks(owner_groups[module]),
                                   device=str(device), backend=dist.get_backend(),
                                   tensor_bytes=gradient.numel() * gradient.element_size(),
                                   async_op=True, reduction="SUM", divisor=divisor if divisor is not None else topology.config.global_batch_size))
            if origin is not None:
                allreduces[-1].update(start_s=launched, end_s=completed)
        dist.barrier()
    if set(synced) != set(parameters) or len(synced) != len(parameters):
        raise RuntimeError("owner rounds must synchronize every trainable parameter exactly once")
    return synced, allreduces


def _train_worker_step(topology, rank, model, optimizer, pp_group, owner_groups,
                       state, profiler, origin, capture_path, *, prefix=None, replay=None):
    # Formal Qwen measurements use the controller's clock. Preserve logical traces
    # for routing validation without collecting worker diagnostics in this path.
    if hasattr(model.config, "family") and profiler is None:
        origin = None
    if isinstance(topology, ReroutingTopology):
        from .rerouting import train_rerouted_step
        return train_rerouted_step(topology, rank, model, optimizer, pp_group, owner_groups,
                                   state, origin, capture_path, prefix=prefix, replay=replay)
    import torch.distributed as dist
    from .data import make_batch
    from .global_loss import micro_batch_loss_sum

    pipeline, stage = topology.location(rank)
    pipeline_ranks = topology.pipeline_ranks[pipeline]
    depth = len(pipeline_ranks)
    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    batches = topology.micro_batches(state, pipeline)
    if prefix is not None:
        batches = batches[:max(1, int(len(batches) * prefix))]
    queue = build_1f1b_schedule(depth, len(batches), pipeline=pipeline)[stage]
    step_id = state.committed_global_step + 1
    optimizer.zero_grad(set_to_none=True)
    if replay is not None:
        sync_start = time.monotonic()
    dist.barrier()
    _synchronize(device)
    if replay is not None:
        replay["step_sync_s"] = time.monotonic() - sync_start
    if origin is not None:
        start = time.monotonic()
    trace, communication, graphs, losses, consumed = [], [], {}, {}, []
    incoming, rows = _exchange(topology, rank, pp_group, batches, None,
                              ("activation", 0, pipeline_ranks[stage - 1], None) if stage else None,
                              device, dtype, origin)
    communication.extend(rows)
    with profiler.step(step_id) if profiler else nullcontext():
        for index, op in enumerate(queue):
            if origin is not None:
                left = time.monotonic() - origin
            scope = (profiler.operation(op.kind, op.micro_batch, pipeline=pipeline,
                                        stage=stage, phase=op.phase) if profiler else nullcontext())
            mb = op.micro_batch
            with scope:
                if op.kind == "forward":
                    batch = (make_batch(batches[mb], model.config, device=device)
                             if stage in (0, depth - 1) else None)
                    if stage == 0 and hasattr(batch,"witnesses"):
                        consumed.extend(batch.witnesses)
                    inputs = batch.inputs if stage == 0 else incoming.requires_grad_()
                    output = model(inputs, batches[mb]) if hasattr(model.config, "family") else model(inputs)
                    if stage == depth - 1:
                        loss = batch.loss(output, model.config) if hasattr(model.config, "family") else micro_batch_loss_sum(output, batch.targets)
                        losses[mb] = loss.detach()
                        output = loss
                    graphs[mb] = inputs, output
                    send = (("activation", mb, pipeline_ranks[stage + 1], output)
                            if stage + 1 < depth else None)
                else:
                    inputs, output = graphs.pop(mb)
                    if stage == depth - 1:
                        output.backward()
                    else:
                        output.backward(incoming)
                    send = ("gradient", mb, pipeline_ranks[stage - 1], inputs.grad) if stage else None
            trace.append({"pipeline": pipeline, "stage": stage, "micro_batch": mb,
                          "kind": op.kind, "phase": op.phase})
            if origin is not None:
                trace[-1].update(start_s=left, end_s=time.monotonic() - origin)
            receive = None
            if index + 1 < len(queue):
                following = queue[index + 1]
                if following.kind == "forward" and stage:
                    receive = "activation", following.micro_batch, pipeline_ranks[stage - 1], None
                if following.kind == "backward" and stage + 1 < depth:
                    receive = "gradient", following.micro_batch, pipeline_ranks[stage + 1], None
            incoming, rows = _exchange(topology, rank, pp_group, batches, send, receive,
                                       device, dtype, origin)
            communication.extend(rows)
        if graphs:
            raise RuntimeError("pipeline left in-flight autograd graphs")
        if prefix is not None:
            return len(batches)
        if origin is not None:
            pipeline_s = time.monotonic() - start
        count = sum(len(batches[mb]) for mb in losses)
        synced, allreduces, global_loss = _complete_update(topology, rank, model, optimizer, owner_groups,
                                                          tuple(losses.values()), count, origin)
    if replay is not None:
        replay["update_end_s"] = time.monotonic()
    if origin is not None:
        completed_s = time.monotonic() - origin
    report = {"pid": os.getpid(), "pipeline": pipeline, "stage": stage,
              "sample_ids": [sample_id for batch in batches for sample_id in batch],
              "micro_batches": [list(batch) for batch in batches], "trace": trace,
              "communication": communication, "synchronized_parameters": synced,
              "allreduces": allreduces, "synchronization_rounds": topology.synchronization_rounds,
              "loss_batches": [{"sample_ids": list(batches[mb]), "loss_sum": loss.item()}
                               for mb, loss in losses.items()],
              "loss_global_sum": global_loss[0].item(), "global_sample_count": int(global_loss[1].item()),
              "device": str(device), "backend": dist.get_backend(), "profile_step": profiler.steps[-1] if profiler else None}
    if origin is not None:
        report.update(pipeline_wall_time_s=pipeline_s, training_wall_time_s=completed_s - (start - origin),
                      optimizer_completed_s=completed_s)
    if hasattr(model.config,"family"):
        report["consumed_samples"] = consumed
    _capture_worker_state(model, optimizer, capture_path)
    return report


def _discard_prefix(topology, rank, model, optimizer, pp_group, owner_groups, state, device, offset, reference):
    """Run a real 1F1B prefix. Only the stable clock rank records the timer signal."""
    import torch
    import torch.distributed as dist
    signal = []
    started = time.monotonic()
    if rank == 0:
        timer = threading.Timer(offset * reference, lambda: signal.append(time.monotonic()))
        timer.start()
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            n = _train_worker_step(topology, rank, model, optimizer, pp_group, owner_groups,
                                   state, None, None, None, prefix=offset)
        # Prefix has no gradient synchronization or optimizer update. The previous
        # commit was acknowledged only after every owner SUM handle completed.
        optimizer.zero_grad(set_to_none=True)
        for param in model.parameters():
            param.grad = None
        dist.barrier()
        _synchronize(device)
        if rank == 0:
            timer.join()
            return dict(injection_s=signal[0], actual_offset_s=signal[0]-started,
                        exit_ready_s=time.monotonic(), prefix_microbatches=n)
        return dict(prefix_microbatches=n)
    finally:
        if rank == 0:
            timer.cancel()


def _complete_update(topology, rank, model, optimizer, owner_groups, losses, sample_count, origin):
    """Both execution policies share owner SUM, one normalization and AdamW."""
    import torch
    import torch.distributed as dist

    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    mixed = hasattr(optimizer, "master")
    if mixed and model.config.per_token:
        from .eval_data import effective_count
        ids = range(optimizer.committed_step * model.config.global_batch_size, (optimizer.committed_step+1) * model.config.global_batch_size)
        divisor = max(1, effective_count(model.config.cache, ids))
    else:
        divisor = None
    synced, allreduces = _reduce_gradients(topology, rank, model, owner_groups, origin, optimizer, divisor)
    loss_sum = torch.stack(losses).sum() if losses else torch.zeros((), device=device, dtype=dtype)
    sum_dtype = torch.float32 if mixed else torch.float64
    global_loss = torch.stack((loss_sum.to(sum_dtype),
                               torch.tensor(sample_count, device=device, dtype=sum_dtype)))
    dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
    if global_loss[1].item() != topology.config.global_batch_size:
        raise RuntimeError("global sample count differs from fixed B")
    if mixed:
        optimizer.update(topology, rank, optimizer.committed_step)
    else:
        optimizer.step()
    _synchronize(device)
    return synced, allreduces, global_loss


def _capture_worker_state(model, optimizer, capture_path):
    # Test evidence is written only after the update; it is never a runtime state source.
    if capture_path is not None:
        import torch
        parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
        torch.save({"parameters": {name: p.detach().cpu().clone() for name, p in parameters.items()},
                    "gradients": {name: (optimizer.grads[p] if hasattr(optimizer,"grads") else p.grad).detach().cpu().clone() for name, p in parameters.items()},
                    "optimizer_state": {name: {key: value.detach().cpu().clone()
                                               for key, value in optimizer.state[p].items()}
                                        for name, p in parameters.items()}}, capture_path)


def _create_training_groups(topology, rank, backend, device, dtype, timeout, groups):
    import torch
    import torch.distributed as dist

    pipeline, _ = topology.location(rank)
    pp_group, owner_groups = None, {}
    # Every rank creates and warms each group in the same order, before subset P2P.
    owners = topology.module_owners
    rerouting = isinstance(topology, ReroutingTopology)
    specifications = [tuple(range(len(topology.ranks)))] if rerouting else list(topology.pipeline_ranks)
    pp_group_count = len(specifications)
    specifications += list(dict.fromkeys(owners.values()))
    p2p_warmup = []
    for index, ranks in enumerate(specifications):
        group = dist.new_group(list(ranks), timeout=timeout, backend=backend)
        if rank in ranks:
            groups.append(group)
            dist.all_reduce(torch.zeros(1, device=device, dtype=dtype), group=group)
            _synchronize(device)
            if index == (0 if rerouting else pipeline):
                pp_group = group
                config = topology.config
                shape = (min(config.micro_batch_size, config.global_batch_size),
                         config.sequence_length, config.hidden_size)
                if rerouting:
                    peers = sorted({target if source == rank else source
                                    for source, target in topology.transfer_edges if rank in (source, target)})
                    p2p_warmup = _warm_peers(peers, rank, group, device, dtype, shape)
                else:
                    p2p_warmup = _warm_pipeline(ranks, rank, group, device, dtype, shape)
            if index >= pp_group_count:
                owner_groups.update({module: group for module, peers in owners.items() if peers == ranks})
        dist.barrier()
        _synchronize(device)
    return pp_group, owner_groups, specifications, p2p_warmup


def _make_store(spec, world_size, timeout):
    """A plain path keeps the single-node FileStore; a tuple reaches the controller's TCPStore."""
    import torch.distributed as dist

    if isinstance(spec, str):
        return dist.FileStore(spec, world_size)
    kind, host, port, prefix = spec
    if kind != "tcp":
        raise ValueError("unsupported rendezvous store specification")
    from .cluster import tcp_store

    return dist.PrefixStore(prefix, tcp_store(host, port, is_master=False, timeout=timeout))


def _runtime_worker(topology, rank, device_kind, backend, dtype_name, store_spec,
                    timeout_s, connection, origin, lr, weight_decay, behavior, directory,
                    capture_state, device_index=None):
    import torch
    import torch.distributed as dist
    from .model import PipelineStage, build_initial_model, _to_initial_device
    from .profiler import Profiler
    from .recovery import inspect_live_state, transfer_state

    groups = []
    identity = topology.ranks[rank]
    try:
        torch.set_num_threads(1)
        index = rank if device_index is None else device_index
        if device_kind == "cuda":
            torch.cuda.set_device(index)
        device = torch.device("cuda", index) if device_kind == "cuda" else torch.device("cpu")
        dtype = getattr(torch, dtype_name)
        timeout = timedelta(seconds=timeout_s)
        # Binding device_id makes torch create subgroups with ncclCommSplit, which RCCL 2.22
        # does not support; on ROCm new_group stays on the full bootstrap path.
        eager_device_id = device if device_kind == "cuda" and torch.version.hip is None else None
        dist.init_process_group(backend, store=_make_store(store_spec, len(topology.ranks), timeout),
                                rank=rank, world_size=len(topology.ranks), timeout=timeout,
                                device_id=eager_device_id)
        pp_group, owner_groups, specifications, p2p_warmup = _create_training_groups(
            topology, rank, backend, device, dtype, timeout, groups)
        owners = topology.module_owners
        rerouting = isinstance(topology, ReroutingTopology)
        pipeline, stage = topology.location(rank)
        mixed = getattr(topology.config, "family", None) in ("qwen3", "mistral")
        chain = getattr(topology.config, "chain", False)
        last_commit = None
        recovering = False
        if mixed:
            from .qwen import QwenStage
            from .mixed_precision import MasterAdam
            structure = None
            model = QwenStage(topology.config, topology.layouts[pipeline][stage], device, dtype)
            optimizer = MasterAdam(model, lr, weight_decay)
        else:
            initial = build_initial_model(topology.config)
            # Meta tensors contain shapes/structure only, never a recoverable parameter value.
            structure = deepcopy(initial).to(device="meta")
            model = _to_initial_device(PipelineStage(initial, topology.layouts[pipeline][stage]), device, dtype)
            del initial
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                     lr=lr, weight_decay=weight_decay, amsgrad=False)
        loaded = {}
        if chain:
            loaded.update(clock_id=f"{identity.worker_id}/{os.getpid()}/{time.monotonic_ns()}",
                          memory_bytes=torch.cuda.mem_get_info(device)[1] if device.type == "cuda" else 0)
        if mixed and device.type=="cuda" and Path("/proc/self/maps").exists():
            libraries = {s.split()[-1] for s in Path("/proc/self/maps").read_text().splitlines() if "/" in s}
            loaded["loaded_libraries"] = sorted(p for p in libraries if any(k in Path(p).name.lower()
                                                  for k in ("rccl","nccl","amdhip","libhsa","shca")))
        _write_reply(connection, directory, rank, "ready", identity, pid=os.getpid(), **loaded,
                     parameter_names=[name for name, p in model.named_parameters() if p.requires_grad],
                     groups=specifications, module_owners=owners,
                     parameter_owners={name: dist.get_process_group_ranks(owner_groups[module])
                                       for name, p in model.named_parameters() if p.requires_grad
                                       for module in topology.layouts[pipeline][stage] if name.startswith(module + ".")},
                     synchronization_rounds=topology.synchronization_rounds, p2p_warmup=p2p_warmup,
                     float32_matmul_precision=torch.get_float32_matmul_precision(),
                     device=str(device), backend=backend,
                     **(dict(initial_topology=dict(logical_slots=topology.logical_slots,
                             physical_workers=len(topology.ranks), pipeline_ranks=topology.pipeline_ranks,
                             layouts=topology.layouts, pipeline_micro_batches=topology.pipeline_micro_batches))
                        if rerouting else {}))
        committed = topology.state
        profiler = None
        _profile_record = None
        while True:
            command = connection.recv_bytes(maxlength=7)
            if command == b"stop":
                break
            if command == b"prefix":
                offset, reference = connection.recv()
                if not chain or not mixed or committed.committed_global_step < 2:
                    raise RuntimeError("prefix needs a committed chain optimizer")
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                timing = _discard_prefix(topology, rank, model, optimizer, pp_group, owner_groups,
                                         committed, device, offset, reference)
                _write_reply(connection, directory, rank, "drained", identity,
                             step_id=committed.committed_global_step, **timing)
                continue
            if command == b"fault" and chain:
                # All workers ACKed the drained prefix. Simulate loss of this process
                # without invoking any RCCL teardown collective on the failed rank.
                os._exit(86)
            if command == b"detect" and chain and rank == 0:
                _write_reply(connection, directory, rank, "noticed", identity,
                             step_id=committed.committed_global_step, detected_s=time.monotonic())
                continue
            if command == b"profile":
                _write_reply(connection, directory, rank, "profile", identity,
                             step_id=committed.committed_global_step,
                             profile=profiler.snapshot() if profiler else _profile_record)
                continue
            if command == b"inspect":
                if mixed and device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                inspected = inspect_live_state(model, optimizer, committed.committed_global_step)
                if mixed and device.type=="cuda":
                    inspected["inspection_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                _write_reply(connection, directory, rank, "inspect", identity,
                             step_id=committed.committed_global_step, **inspected)
                continue
            if command in (b"recover", b"resume"):
                debug = command == b"recover"
                if mixed and device.type=="cuda" and not chain:
                    torch.cuda.reset_peak_memory_stats(device)
                target, manifest, store_path = connection.recv()
                old_rank, old_identity = rank, identity
                new_identity = next(w for w in target.ranks if w.worker_id == identity.worker_id)
                abort_start = time.monotonic()
                for group in reversed(groups):
                    dist.destroy_process_group(group)
                groups.clear()
                dist.destroy_process_group()
                init_start = time.monotonic()
                dist.init_process_group(backend, store=_make_store(store_path, len(target.ranks), timeout),
                                        rank=new_identity.rank, world_size=len(target.ranks), timeout=timeout,
                                        device_id=eager_device_id)
                # Dense survivor ranks no longer identify the physical card on HIP.
                dist.barrier(device_ids=[index] if device.type == "cuda" else None)
                _write_reply(connection, directory, old_rank, "joined", old_identity,
                             step_id=committed.committed_global_step, pid=os.getpid(),
                             comm_abort_s=init_start-abort_start, comm_init_s=time.monotonic()-init_start,
                             **(dict(abort_start_s=abort_start) if chain else {}),
                             new_worker=asdict(new_identity), device=str(device), store=str(store_path))
                if connection.recv_bytes(maxlength=7) != b"move":
                    raise RuntimeError("recovery requires survivor group ACKs before migration")
                moving = time.monotonic()
                move_timers = {} if chain else None
                if manifest is not None:
                    candidate, candidate_optimizer, evidence = transfer_state(manifest, old_identity,
                        {w.worker_id: w.rank for w in target.ranks}, structure, model, optimizer,
                        device, committed.committed_global_step, debug=debug,
                        **(dict(timers=move_timers) if chain else {}))
                else:
                    candidate, candidate_optimizer = model, optimizer
                    evidence = inspect_live_state(model, optimizer, committed.committed_global_step, debug=debug)
                moved_at = time.monotonic()
                if move_timers:
                    # Include construction of the rank map and release of migration temporaries.
                    move_timers["state_prepare_s"] = move_timers.pop("exchange_start") - moving
                    move_timers["transfer_cleanup_s"] = moved_at - move_timers.pop("evidence_ready")
                _write_reply(connection, directory, old_rank, "moved", old_identity,
                             **(dict(move_start_s=moving, move_timers=move_timers) if chain else {}),
                             step_id=committed.committed_global_step, transfer_s=moved_at-moving, **evidence)
                if connection.recv_bytes(maxlength=7) != b"groups":
                    raise RuntimeError("recovery requires all target tensor ACKs before training groups")
                building = time.monotonic()
                pp_group, owner_groups, specifications, p2p_warmup = _create_training_groups(
                    target, new_identity.rank, backend, device, dtype, timeout, groups)
                owners = target.module_owners
                _write_reply(connection, directory, old_rank, "staged", old_identity,
                             group_build_s=time.monotonic()-building,
                             **(dict(group_start_s=building) if chain else {}),
                             step_id=committed.committed_global_step, new_worker=asdict(new_identity),
                             pid=os.getpid(), device=str(device), backend=backend,
                             **(dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                     peak_reserved_bytes=torch.cuda.max_memory_reserved(device)) if mixed and device.type=="cuda" else {}),
                             parameter_names=[name for name, p in candidate.named_parameters() if p.requires_grad],
                             groups=specifications, module_owners=owners,
                             parameter_owners={name: dist.get_process_group_ranks(owner_groups[module])
                                               for module, peers in owners.items() if new_identity.rank in peers
                                               for name, p in candidate.named_parameters()
                                               if p.requires_grad and (name == module or name.startswith(module + "."))},
                             synchronization_rounds=target.synchronization_rounds, p2p_warmup=p2p_warmup)
                if connection.recv_bytes(maxlength=7) != b"install":
                    raise RuntimeError("recovery requires controller install after all target validations")
                # Every target has ACKed. Only now can obsolete source modules/state be released.
                if chain:
                    installing = time.monotonic()
                model, optimizer = candidate, candidate_optimizer
                del candidate, candidate_optimizer
                if chain:
                    released = time.monotonic()
                profiler = None
                topology, identity, rank, committed = target, new_identity, new_identity.rank, target.state
                rerouting = isinstance(topology, ReroutingTopology)
                barrier = time.monotonic()
                if chain:
                    dist.barrier()
                    _synchronize(device)
                    recovering = True
                _write_reply(connection, directory, old_rank, "set", old_identity,
                             barrier_s=time.monotonic()-barrier,
                             **(dict(install_start_s=installing, barrier_start_s=barrier,
                                     memory_release_s=released-installing if manifest is not None else 0.)
                                if chain else {}),
                             step_id=committed.committed_global_step, new_worker=asdict(identity),
                             released_after_ack=True)
                continue
            if command != b"step":
                raise RuntimeError("worker requires the current committed state at a safe point")
            if rank == 0 and behavior == "error":
                raise RuntimeError("injected runtime worker failure")
            if rank == 0 and behavior == "hang":
                time.sleep(3600)
            step_id = committed.committed_global_step + 1
            capture_path = (str(Path(directory) / f"step-{step_id}-rank-{rank}.pt")
                            if capture_state else None)
            if mixed:
                # The recovery interval includes the discarded prefix, installation and first replay.
                if device.type=="cuda" and not recovering:
                    torch.cuda.reset_peak_memory_stats(device)
                optimizer.committed_step = committed.committed_global_step
            replay = {} if chain and recovering and rank == 0 else None
            compute_start = time.monotonic()
            report = _train_worker_step(topology, rank, model, optimizer, pp_group, owner_groups,
                                        committed, profiler, origin, capture_path, replay=replay)
            if replay is not None:
                report["replay"] = replay
            if chain:
                recovering = False
                report["learning_rate"] = optimizer.inner.param_groups[0]["lr"]
                # Ordinary PP does not need a 256-rank trace on every commit.
                if not rerouting and profiler is None:
                    for key in ("trace", "communication", "allreduces", "synchronization_rounds"):
                        report.pop(key, None)
            elif mixed:
                with (Path(directory).parent / f"rank-{index}-{identity.worker_id}.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(rank=rank, worker=asdict(identity),generation=identity.generation, sequence=step_id,event="optimizer_complete",attempt=Path(directory).name,monotonic_ns=time.monotonic_ns(),loss=report["loss_global_sum"],sample_count=report["global_sample_count"]))+"\n")
            if mixed and device.type == "cuda":
                report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                              free_bytes=torch.cuda.mem_get_info(device)[0])
            _write_reply(connection, directory, rank, "ack", identity, step_id=step_id, **report)
            if connection.recv_bytes(maxlength=7) != b"commit":
                raise RuntimeError("worker requires controller commit after optimizer acknowledgement")
            committed = replace(committed, committed_global_step=step_id)
            now = time.monotonic()
            if mixed and step_id == 2 and profiler is not None:
                _profile_record = profiler.snapshot()
                profiler = None
            if profiler is None and not rerouting and (not mixed or (step_id == 1 and behavior == "calibrate")):
                options = (dict(pp_size=topology.pp_size) if isinstance(topology, SymmetricTopology)
                           else dict(pp_size=max(topology.pipeline_lengths), pipeline_lengths=topology.pipeline_lengths))
                profiler = Profiler(model, optimizer, dp_size=topology.dp_size, rank=rank, **options)
            metadata = {}
            if chain:
                metadata.update(interval_start_s=last_commit if last_commit is not None else compute_start,
                                interval_end_s=now, compute_start_s=compute_start)
                last_commit = now
            if mixed and step_id == 1:
                from .state_sources import adamw_inventory
                metadata["tensors"] = [asdict(t) for t in adamw_inventory(model, optimizer, committed_global_step=step_id)]
            _write_reply(connection, directory, rank, "safe", identity, step_id=step_id, **metadata)
    except BaseException as exc:
        try:
            if getattr(topology.config, "family", None) in ("qwen3", "mistral"):
                write_json_atomic(Path(directory).parent / f"error-rank-{rank}.json", dict(rank=rank,device=str(locals().get("device")),type=type(exc).__name__,
                    hbm_oom=isinstance(exc, torch.OutOfMemoryError) and device_kind=="cuda" and "cpu" not in str(exc).lower(),
                    step=locals().get("step_id"), traceback=traceback.format_exc()))
            _write_reply(connection, directory, rank, "error", identity, error=traceback.format_exc(),
                         unrecoverable=isinstance(exc, UnrecoverableStateError))
        except (OSError, EOFError):
            pass
        raise
    finally:
        try:
            for group in reversed(groups):
                dist.destroy_process_group(group)
            if dist.is_initialized():
                dist.destroy_process_group()
        finally:
            connection.close()


def compare_runtime_profile(reports, topology):
    """Estimate compute from measured scopes; report the full measured step separately."""
    from .estimators import estimate_operation_time, estimate_symmetric_time

    if any(report["profile_step"] is None for report in reports):
        return None  # The first real update warms AdamW; no synthetic state or timings.
    symmetric = isinstance(topology, SymmetricTopology)
    estimates, forwards, backwards = [], [], []
    for pipeline in range(topology.dp_size):
        durations = {}
        for report in reports:
            if report["pipeline"] != pipeline:
                continue
            trace = report["profile_step"]["trace"]
            if symmetric:
                for kind, samples in (("forward", forwards), ("backward", backwards)):
                    samples.append(sum(row["end_s"] - row["start_s"] for row in trace if row["kind"] == kind)
                                   / len(report["micro_batches"]))
            durations.update({(pipeline, row["stage"], row["micro_batch"], row["kind"]):
                              row["end_s"] - row["start_s"] for row in trace})
        estimates.append(estimate_operation_time(durations, num_stages=topology.pipeline_lengths[pipeline],
                         pipeline_micro_batches=topology.pipeline_micro_batches[pipeline],
                         pipeline=pipeline))
    uniform = (estimate_symmetric_time(num_stages=topology.pp_size,
                                     global_micro_batches=topology.global_micro_batches, dp_size=topology.dp_size,
                                     forward_s=max(forwards), backward_s=max(backwards))
               if symmetric else None)
    return {"equation9": asdict(uniform) if uniform else None,
            "equation10": {"pipeline_lengths": topology.pipeline_lengths,
                           "pipeline_micro_batches": topology.pipeline_micro_batches,
                           "global_micro_batches": topology.global_micro_batches},
            "equation11_pipelines": [asdict(item) for item in estimates],
            "estimated_compute_time_s": max(item.step_time_s for item in estimates),
            "measured_pipeline_time_s": max(report["pipeline_wall_time_s"] for report in reports),
            "measured_training_time_s": max(report["training_wall_time_s"] for report in reports),
            "boundary": "measured operation scopes estimate computation; full step includes P2P, SUM, AdamW and profiling"}


class DistributedRuntime:
    """Controller holds identities and metadata, with no initial model backup."""

    def __init__(self, topology: SymmetricTopology | DynamicTopology | ReroutingTopology, *, device="cpu", dtype="float64",
                 timeout_s=120, artifact_dir="artifacts/test-results", capture_state=False,
                 lr=1e-3, weight_decay=.01, behavior="normal", launcher=None):
        _finite("timeout_s", timeout_s, positive=True)
        _finite("lr", lr, positive=True)
        _finite("weight_decay", weight_decay)
        if dtype not in ("float64", "float32") and not (
                dtype == "bfloat16" and getattr(topology.config, "family", None) in ("qwen3", "mistral")):
            raise ValueError("runtime dtype must be float64 or float32")
        if behavior not in ("normal", "error", "hang", "calibrate"):
            raise ValueError("invalid runtime test behavior")
        if Path(artifact_dir).is_absolute() and not getattr(topology.config, "family", None):
            raise ValueError("artifact_dir must be relative to the project working directory")
        if topology.state.committed_global_step != 0:
            raise ValueError("initial runtime cannot initialize already committed training state")
        self.topology, self.device, self.dtype = topology, device, dtype
        self.launcher = launcher
        # The controller runs no worker in a cluster; placement() checks each node's cards.
        self.backend = validate_device(device, len(topology.ranks) if launcher is None else 1)
        self.timeout_s, self.capture_state = timeout_s, capture_state
        self.lr, self.weight_decay, self.behavior = lr, weight_decay, behavior
        self.root = Path(artifact_dir)
        self.commit = StepCommit(topology.state)
        self.processes, self.connections, self.ready = [], [], []
        self.steps, self.audit = [], None
        self.recoveries, self._retired = [], []
        self._stores = []
        self._required = None
        self._committed_inventories = ()
        self._debug_validate_state = False
        self._directory = None
        self._closed = False
        self._child_baseline = set()

    @property
    def state(self):
        return self.commit.state

    @contextmanager
    def _abort_on_error(self):
        try:
            yield
        except BaseException as exc:
            self.close(str(exc))
            if isinstance(exc, UnrecoverableStateError):
                raise
            raise RuntimeErrorWithAudit(str(exc), self.audit) from exc

    def _check_deadline(self, kind, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"runtime {kind} exceeded hard timeout {self.timeout_s}s")

    def _collect(self, kind, deadline, *, ranks=None):
        inline = os.environ.get("CHAMELEON_EVAL_MODE") == "chain"
        pending = set(range(len(self.connections)) if ranks is None else ranks)
        result = {}
        while pending:
            self._check_deadline(kind, deadline)
            pipes = [self.connections[rank] for rank in sorted(pending)]
            for connection in wait(pipes, timeout=min(.1, max(0, deadline - time.monotonic()))):
                rank = self.connections.index(connection)
                try:
                    if inline:
                        message = json.loads(connection.recv_bytes())
                        token = message["kind"].encode("ascii")
                    else:
                        token = connection.recv_bytes(maxlength=7)
                except EOFError as exc:
                    raise RuntimeError("runtime worker exited before the expected reply") from exc
                received_s = time.monotonic() - self.origin
                if token not in (kind.encode("ascii"), b"error"):
                    raise RuntimeError("runtime reply protocol mismatch")
                if not inline:
                    message = json.loads((self.directory / f"rank-{rank}-{token.decode('ascii')}.json").read_text(encoding="utf-8"))
                worker = WorkerIdentity(**message["worker"])
                if message.get("kind") != token.decode("ascii") or worker != self.topology.ranks[rank]:
                    raise RuntimeError("runtime reply identity or protocol mismatch")
                if token == b"error":
                    if message.get("unrecoverable"):
                        raise UnrecoverableStateError(message["error"])
                    raise RuntimeError(message["error"])
                if kind != "ready":
                    _integer("reply step_id", message.get("step_id"), 0)
                    if message["step_id"] != self.state.committed_global_step + (kind == "ack"):
                        raise RuntimeError("runtime reply is for the wrong global step")
                message.update(worker=worker, received_s=received_s)
                result[rank] = message
                pending.remove(rank)
        self._check_deadline(kind, deadline)
        return [result[rank] for rank in sorted(result)]

    def __enter__(self):
        if self._closed or self._directory is not None:
            raise RuntimeError("runtime can only be opened once")
        self._child_baseline = {process.pid for process in mp.active_children()}
        self.origin = time.monotonic()
        with self._abort_on_error():
            self.root.mkdir(parents=True, exist_ok=True)
            self._directory = tempfile.TemporaryDirectory(prefix="runtime-", dir=self.root)
            self.directory = Path(self._directory.name)
            if self.launcher is None:
                self.rendezvous_file = self.directory / "store"
                self._stores.append(self.rendezvous_file)
                context = mp.get_context("spawn")
                for rank in range(len(self.topology.ranks)):
                    parent, child = context.Pipe()
                    self.connections.append(parent)
                    process = context.Process(target=_runtime_worker, args=(self.topology, rank, self.device,
                        self.backend, self.dtype, str(self.rendezvous_file), self.timeout_s, child, self.origin,
                        self.lr, self.weight_decay, self.behavior, str(self.directory), self.capture_state))
                    try:
                        process.start()
                        self.processes.append(process)
                    finally:
                        child.close()
            else:
                self.rendezvous_file = None
                connections, processes = self.launcher.spawn(dict(
                    topology=self.topology, device_kind=self.device, backend=self.backend,
                    dtype_name=self.dtype,
                    store_spec=self.launcher.store_spec((self.directory.name+"-" if self.dtype=="bfloat16" else "")+f"generation-{self.topology.state.generation}"),
                    timeout_s=self.timeout_s, origin=self.origin, lr=self.lr,
                    weight_decay=self.weight_decay, behavior=self.behavior,
                    directory=str(self.directory), capture_state=self.capture_state),
                    len(self.topology.ranks))
                self.connections.extend(connections)
                self.processes.extend(processes)
            self.ready = self._collect("ready", self.origin + self.timeout_s)
            # Containers on different nodes have their own PID namespaces, so a process is (node, pid).
            if (len({(getattr(process, "node", None), row["pid"])
                     for row, process in zip(self.ready, self.processes)}) != len(self.topology.ranks)
                    or any(row["pid"] != process.pid for row, process in zip(self.ready, self.processes))):
                raise RuntimeError("runtime workers must have distinct real PIDs")
            return self

    def train_step(self):
        if not self.ready or self._closed:
            raise RuntimeError("runtime must be open at a safe point")
        with self._abort_on_error():
            deadline = time.monotonic() + self.timeout_s
            step_id = self.state.committed_global_step + 1
            sample_ids = next_sample_ids(self.state)
            for connection in self.connections:
                connection.send_bytes(b"step")
            replies = self._collect("ack", deadline)
            replay = replies[0].get("replay")
            if replay is not None:
                validation_start = time.monotonic()
            reports = [dict({key: value for key, value in reply.items() if key not in ("kind", "received_s")},
                            worker=asdict(reply["worker"])) for reply in replies]
            if isinstance(self.topology, ReroutingTopology):
                from .rerouting import validate_routing_reports
                validate_routing_reports(self.topology, self.state, reports)
            accounting = GlobalBatchAccounting(self.state, expected_owners={
                row["worker"].worker_id: set(row["parameter_names"]) for row in self.ready})
            for report in reports:
                for batch in report["loss_batches"]:
                    accounting.add_micro_batch(batch["sample_ids"], batch["loss_sum"], sample_count=len(batch["sample_ids"]))
            loss = accounting.report()
            rtol, atol = ((1e-4, 1e-6) if self.dtype in ("float32", "bfloat16") else
                          (1e-7, 1e-9) if self.device == "cuda" else (1e-8, 1e-10))
            if any(report["global_sample_count"] != loss.global_sample_count
                   or not math.isclose(report["loss_global_sum"], loss.loss_global_sum, rel_tol=rtol, abs_tol=atol)
                   for report in reports):
                raise RuntimeError("worker global SUM does not match sample accounting")
            comparison = compare_runtime_profile(reports, self.topology)
            if self.capture_state:
                import torch
                snapshots = [torch.load(self.directory / f"step-{step_id}-rank-{rank}.pt", weights_only=True)
                             for rank in range(len(self.topology.ranks))]
            self._check_deadline("step", deadline)
            commits = []
            for reply in replies:
                before = self.state.committed_global_step
                advanced = self.commit.acknowledge(reply["worker"], reply["step_id"])
                commits.append({"worker_id": reply["worker"].worker_id, "before": before,
                                "after": self.state.committed_global_step, "advanced": advanced,
                                "ack_received_s": reply["received_s"], "commit_s": time.monotonic() - self.origin})
            if replay is not None:
                replay["commit_validation_s"] = time.monotonic() - validation_start
            for connection in self.connections:
                connection.send_bytes(b"commit")
            safe = self._collect("safe", deadline)
            if getattr(self.topology.config, "chain", False):
                for report, receipt in zip(reports, safe):
                    for key in ("interval_start_s", "interval_end_s", "compute_start_s"):
                        report[key] = receipt[key]
            if self.dtype == "bfloat16" and step_id == 1:
                self._cache_metadata(safe)
            result = {"step_id": step_id, "sample_ids": list(sample_ids),
                      "loss_global_sum": loss.loss_global_sum, "global_sample_count": loss.global_sample_count,
                      "loss_global_mean": loss.loss_global_mean, "commits": commits, "reports": reports,
                      "profile_comparison": comparison,
                      "safe_worker_ids": [reply["worker"].worker_id for reply in safe]}
            if self.capture_state:
                result["snapshots"] = snapshots
            if self.dtype == "bfloat16":
                self.steps.append({k:v for k,v in result.items() if k in ("step_id","global_sample_count","loss_global_mean")})
            else:
                self.steps.append(result)
            return result

    def snapshot_profiles(self):
        """Export cumulative versioned profiles only on explicit safe-point requests."""
        if not self.ready or self._closed:
            raise RuntimeError("runtime must be open at a safe point")
        with self._abort_on_error():
            deadline = time.monotonic() + self.timeout_s
            for connection in self.connections:
                connection.send_bytes(b"profile")
            return [reply["profile"] for reply in self._collect("profile", deadline)]

    def inject_prefix(self, failure, offset, reference):
        """Drain all logical pipelines, then retire victims under their physical IDs."""
        victims = self._failed_ranks(failure)
        if 0 in victims or not 0 <= offset < 1 or reference <= 0 or not self.topology.config.chain:
            raise ValueError("invalid chain fault or clock victim")
        with self._abort_on_error():
            deadline = time.monotonic() + self.timeout_s
            for conn in self.connections:
                conn.send_bytes(b"prefix")
                conn.send((offset, reference))
            replies = self._collect("drained", deadline)
            retiring = time.monotonic()
            for rank in victims:
                self.connections[rank].send_bytes(b"fault")
            for rank in victims:
                self.processes[rank].join(30)
                if self.processes[rank].exitcode != 86:
                    raise RuntimeError(f"rank {rank} did not exit at the communication safe point")
            retire_s = time.monotonic() - retiring
            self.connections[0].send_bytes(b"detect")
            noticed, = self._collect("noticed", deadline, ranks=[0])
            result = {k:replies[0][k] for k in ("injection_s","actual_offset_s","exit_ready_s","prefix_microbatches")}
            result["detect_s"] = noticed["detected_s"] - result["injection_s"]
            result["retire_s"] = retire_s
            return result

    def inspect_state(self):
        """Explicit diagnostic API. Opt into content checks during this validation run."""
        if not self.ready or self._closed or self.state.committed_global_step < 1:
            raise RuntimeError("state inspection requires a committed safe point")
        self._debug_validate_state = True
        with self._abort_on_error():
            deadline = time.monotonic() + self.timeout_s
            for connection in self.connections:
                connection.send_bytes(b"inspect")
            replies = self._collect("inspect", deadline)
            self._cache_metadata(replies)
            return replies

    def _cache_metadata(self, replies):
        from .state_sources import build_state_source_map
        inventories = self._inventories(replies)
        required = {t.key: t for i in inventories for t in i.tensors}
        expected_names = {name for row in self.ready for name in row["parameter_names"]}
        if {t.parameter_name for t in required.values()} != expected_names:
            raise RuntimeError("live inventory must cover all initial trainable parameters")
        sources = build_state_source_map(self.state, tuple(required.values()), inventories)
        self._required = sources.required
        self._committed_inventories = inventories

    def _inventories(self, replies):
        from .state_sources import StateTensor, WorkerInventory
        return tuple(WorkerInventory(r["worker"], r["step_id"],
                     tuple(StateTensor(**dict(t, shape=tuple(t["shape"]))) for t in r["tensors"])) for r in replies)

    def _failed_ranks(self, failure):
        if (not self.ready or self._closed or not isinstance(failure, FailureEvent)
                or failure.generation != self.state.generation
                or failure.committed_global_step != self.state.committed_global_step
                or not set(failure.failed_worker_ids) <= {w.worker_id for w in self.state.workers}):
            raise ValueError("failure must describe the current committed safe point")
        return {w.rank for w in self.topology.ranks if w.worker_id in failure.failed_worker_ids}

    def _failure_ranks(self, failure):
        failed = self._failed_ranks(failure)
        if self.launcher is not None:
            # One fresh node probe covers all local ranks, including unexpected deaths.
            for agent in self.launcher.agents:
                agent.invalidate()
        for rank, process in enumerate(self.processes):
            if self.launcher is None:
                process.join(0)
            if rank in failed:
                if process.is_alive() or process.exitcode in (None, 0):
                    raise ValueError("harness must confirm a real killed worker PID/exitcode before recovery")
            elif not process.is_alive():
                raise ValueError("FailureEvent omits a dead worker")
        return tuple(rank for rank in range(len(self.processes)) if rank not in failed)

    def _require_recovery_step(self):
        if self.state.committed_global_step < 2:
            raise RuntimeError("recovery requires at least two committed steps")

    def preview_recovery_state(self, failure):
        """Build a hypothetical recovery state at a safe point without killing workers."""
        failed = self._failed_ranks(failure)
        self._require_recovery_step()
        for process in self.processes:
            process.join(0)
            if not process.is_alive():
                raise ValueError("recovery preview requires every current worker to be alive")
        inspected = self.inspect_state()
        ranks = tuple(rank for rank in range(len(self.processes)) if rank not in failed)
        replies = [inspected[rank] for rank in ranks]
        recovery, _ = self._build_recovery_state(failure, ranks, replies)
        return recovery, inspected

    def recovery_state(self, failure):
        """External harness submits the failure; only surviving control pipes participate."""
        ranks = self._failure_ranks(failure)
        with self._abort_on_error():
            recovery, _ = self._inspect_recovery(failure, ranks, time.monotonic() + self.timeout_s)
            return recovery

    def _inspect_recovery(self, failure, ranks, deadline):
        self._require_recovery_step()
        if self._required is None:
            raise RuntimeError("recovery requires complete model metadata from before the failure")
        if not self._debug_validate_state:
            return self._build_recovery_state(failure, ranks, ())
        for rank in ranks:
            self.connections[rank].send_bytes(b"inspect")
        replies = self._collect("inspect", deadline, ranks=ranks)
        return self._build_recovery_state(failure, ranks, replies)

    def _build_recovery_state(self, failure, ranks, replies):
        from .decision_center import RecoveryState
        from .state_sources import MissingSurvivorSourceError, build_state_source_map
        if not ranks:
            raise MissingSurvivorSourceError("no surviving workers")
        # Tensor descriptors change only at install. Every safe ACK checked the current step and identity.
        inventories = (self._inventories(replies) if replies else
                       tuple(replace(self._committed_inventories[r], committed_global_step=failure.committed_global_step)
                             for r in ranks))
        survivor_state = replace(self.state, workers=tuple(self.topology.ranks[r] for r in ranks))
        build_state_source_map(survivor_state, self._required, inventories)
        for reply, inventory in zip(replies, inventories):
            if (len(reply["hashes"]) != len(inventory.tensors)
                    or {tuple(r["key"]) for r in reply["hashes"]} != {t.key for t in inventory.tensors}):
                raise UnrecoverableStateError("incomplete live survivor state hashes")
        recovery = RecoveryState(self.state, failure, self.topology.layouts,
            tuple(tuple(self.topology.ranks[r] if r is not None else None for r in row)
                  for row in self.topology.pipeline_ranks),
            self.topology.pipeline_micro_batches, self._required, inventories)
        return recovery, replies

    def recover(self, failure, decision):
        """Rebuild groups in the existing survivors and commit only fully validated targets."""
        from .decision_center import PolicyDecision, ReroutingPlan
        from .recovery import validate_manifest, validate_transfer_reports
        from .restorer import MigrationManifest
        from .state_sources import build_state_source_map

        if not isinstance(decision, PolicyDecision) or decision.candidate.execution is None:
            raise ValueError("recovery requires the unique selected Equation 8 execution plan")
        chain = getattr(self.topology.config, "chain", False)
        ranks = self._failure_ranks(failure)
        if (decision.plan.generation != self.state.generation
                or decision.plan.global_batch_size != self.state.global_batch_size):
            raise ValueError("decision differs from the failed topology")
        with self._abort_on_error():
            deadline = time.monotonic() + self.timeout_s
            recovery, inspected = self._inspect_recovery(failure, ranks, deadline)
            execution = decision.candidate.execution
            survivors = tuple(sorted(recovery.survivor_state.workers, key=lambda w: w.worker_id))
            new_workers = tuple(WorkerIdentity(w.worker_id, rank, self.state.generation + 1)
                                for rank, w in enumerate(survivors))
            new_state = ClusterState(new_workers, self.state.global_batch_size, self.state.generation + 1,
                                     self.state.committed_global_step)
            dense = {w.worker_id: w.rank for w in new_workers}
            sources = build_state_source_map(recovery.survivor_state, self._required, recovery.inventories)
            manifest = execution if isinstance(execution, MigrationManifest) else None
            if manifest is not None:
                if (manifest.plan.time.derivation["profile_identity"]["config_hash"]
                        != stable_hash(asdict(self.topology.config))):
                    raise ValueError("dynamic recovery model config must match the plan profile")
                validate_manifest(manifest, sources)
                if chain:
                    topology_start = time.monotonic()
                target = DynamicTopology.from_plan(manifest.plan, self.topology.config,
                                                   state=new_state, assignments=manifest.assignments)
                if chain:
                    topology_end = time.monotonic()
            elif isinstance(execution, ReroutingPlan):
                if execution.state != recovery:
                    raise ValueError("rerouting decision differs from live failure/state inventory")
                if chain:
                    topology_start = time.monotonic()
                pipeline_ranks = tuple(tuple(dense[w.worker_id] if w is not None and w.worker_id in dense else None
                                             for w in row)
                                       for row in execution.state.pipeline_workers)
                target = ReroutingTopology(new_state, self.topology.config, execution.state.layouts[0],
                                          execution.state.pipeline_micro_batches, pipeline_ranks)
                if chain:
                    topology_end = time.monotonic()
                for inventory in recovery.inventories:
                    p, s = target.location(dense[inventory.worker.worker_id])
                    expected = {t for t in self._required if t.module_id in target.layouts[p][s]}
                    if set(inventory.tensors) != expected:
                        raise ValueError("rerouting must retain complete existing stage state")
            else:
                raise ValueError("selected execution requires a manifest or rerouting plan")
            self._check_deadline("recovery preflight", deadline)
            if self.launcher is None:
                store = self.directory / f"store-generation-{new_state.generation}"
                self._stores.append(store)
                store_spec = str(store)
            else:
                store_spec = self.launcher.store_spec((self.directory.name+"-" if self.dtype=="bfloat16" else "")+f"generation-{new_state.generation}")
            began = time.monotonic()
            if manifest is not None and chain:
                from .recovery import worker_transfers
                transfers = worker_transfers(manifest)
            else:
                transfers = None
            if chain:
                dispatch = time.monotonic()
            for rank in ranks:
                self.connections[rank].send_bytes(b"recover" if self._debug_validate_state else b"resume")
                payload = transfers[self.topology.ranks[rank]] if transfers is not None else manifest
                self.connections[rank].send((target, payload, store_spec))
            joined = self._collect("joined", deadline, ranks=ranks)
            for row in joined:
                if (row["pid"] != self.processes[row["worker"].rank].pid
                        or WorkerIdentity(**row["new_worker"]) != new_workers[dense[row["worker"].worker_id]]):
                    raise RuntimeError("survivor identity/PID changed during group reconstruction")
            joined_s = time.monotonic()
            for rank in ranks:
                self.connections[rank].send_bytes(b"move")
            moved = self._collect("moved", deadline, ranks=ranks)
            if chain:
                transfer_check = time.monotonic()
            if manifest is not None:
                if self._debug_validate_state:
                    validate_transfer_reports(manifest, moved)
                else:
                    validate_transfer_reports(manifest, moved, debug=False)
            else:
                if self._inventories(moved) != recovery.inventories:
                    raise RuntimeError("rerouting changed retained parameter/AdamW metadata")
            if self._debug_validate_state:
                field = "held_before_ack" if manifest is not None else "hashes"
                before = sorted((r["worker"].worker_id, tuple(t["key"]), t["digest"])
                                for r in inspected for t in r["hashes"])
                after = sorted((r["worker"].worker_id, tuple(t["key"]), t["digest"])
                               for r in moved for t in r[field])
                if before != after:
                    raise UnrecoverableStateError("survivor state changed during group reconstruction or transfer")
            validated_s = time.monotonic()
            for rank in ranks:
                self.connections[rank].send_bytes(b"groups")
            staged = self._collect("staged", deadline, ranks=ranks)
            if chain:
                staged_check = time.monotonic()
                print(f"recovery generation={new_state.generation} staged={len(staged)} "
                      f"join_s={joined_s-began:.3f} transfer_and_check_s={validated_s-joined_s:.3f} "
                      f"stage_s={staged_check-validated_s:.3f}", flush=True)
            target.validate_staged_parameters(staged, dense, self._required)
            for row in staged:
                if (row["pid"] != self.processes[row["worker"].rank].pid or row["backend"] != self.backend
                        or WorkerIdentity(**row["new_worker"]) != new_workers[dense[row["worker"].worker_id]]):
                    raise RuntimeError("staged training groups have the wrong survivor identity/backend")
            if chain:
                print(f"recovery generation={new_state.generation} "
                      f"staged_validation_s={time.monotonic()-staged_check:.6f}", flush=True)
            self._check_deadline("recovery", deadline)
            if chain:
                staged_validated = time.monotonic()
            for rank in ranks:
                self.connections[rank].send_bytes(b"install")
            installed = self._collect("set", deadline, ranks=ranks)
            if chain:
                install_check = time.monotonic()
            if any(not r["released_after_ack"]
                   or WorkerIdentity(**r["new_worker"]) != new_workers[dense[r["worker"].worker_id]] for r in installed):
                raise RuntimeError("survivor installation was not acknowledged")
            old_processes, old_connections = self.processes, self.connections
            order = sorted(ranks, key=lambda r: dense[self.topology.ranks[r].worker_id])
            retired = [p for rank, p in enumerate(old_processes) if rank not in ranks]
            self._retired.extend(retired)
            for rank, connection in enumerate(old_connections):
                if rank not in ranks:
                    connection.close()
            self.processes = [old_processes[r] for r in order]
            self.connections = [old_connections[r] for r in order]
            self.ready = sorted([dict(row, worker=WorkerIdentity(**row["new_worker"])) for row in staged],
                                key=lambda r: r["worker"].rank)
            self.topology, self.commit = target, StepCommit(new_state)
            if not self._debug_validate_state:
                by_id = {i.worker.worker_id:i for i in self._inventories(moved)}
                self._committed_inventories = tuple(replace(by_id[w.worker_id], worker=w) for w in new_workers)
            critical = max(joined, key=lambda r:r.get("comm_abort_s",0)+r.get("comm_init_s",0))
            result = dict(failure=asdict(failure), decision=decision.derivation, policy=decision.plan.policy,
                generation=new_state.generation, committed_global_step=new_state.committed_global_step,
                killed=[dict(pid=p.pid, exitcode=p.exitcode, alive=p.is_alive()) for p in retired],
                joined=joined, targets=moved, staged=staged, installed=installed,
                state_sources=[dict(module_id=module,
                                    worker_ids=[worker.worker_id for worker in workers])
                               for module, workers in sources.module_sources],
                source_hashes=[dict(worker=asdict(row["worker"]), hashes=row["hashes"])
                               for row in inspected],
                actual_topology=dict(policy=decision.plan.policy, workers=[asdict(w) for w in new_workers],
                                     layouts=target.layouts, pipeline_ranks=target.pipeline_ranks,
                                     pipeline_micro_batches=target.pipeline_micro_batches),
                actual_comm_abort_s=critical.get("comm_abort_s"), actual_comm_init_s=critical.get("comm_init_s"),
                actual_group_rebuild_s=joined_s - began, actual_transfer_validation_s=validated_s - joined_s,
                actual_training_group_install_s=time.monotonic() - validated_s,
                source_release_after_all_target_acks=True)
            # Keep metadata only. No tensor values or reference state enter recovery.
            for field in ("joined", "targets", "staged", "installed"):
                result[field] = [dict(r, worker=asdict(r["worker"])) for r in result[field]]
            if chain:
                result["control_timing"] = dict(topology_build_s=topology_end-topology_start,
                    preflight_end_s=began, dispatch_s=dispatch,
                    transfer_validation_s=validated_s-transfer_check,
                    staged_validation_s=staged_validated-staged_check, install_check_s=install_check)
                self.recoveries.append(dict(policy=result["policy"], generation=new_state.generation))
            else:
                self.recoveries.append(result)
            return result

    def close(self, error=None):
        if self._closed:
            return
        self._closed = True
        if self._directory is None:
            self.audit = {"clean": True, "workers": [], "committed_global_step": self.state.committed_global_step}
            return
        close_failed = False
        try:
            if error is None:
                for connection in self.connections:
                    try:
                        connection.send_bytes(b"stop")
                    except (OSError, EOFError):
                        pass
                grace = 120 if getattr(self.topology.config, "chain", False) else 10
                deadline = time.monotonic() + min(self.timeout_s, grace)
                try:
                    wait_processes(self.processes, deadline, "runtime shutdown")
                except (RuntimeError, TimeoutError) as exc:
                    error = str(exc)
                    close_failed = True
        finally:
            workers = terminate_processes(self.processes + self._retired)
            for connection in self.connections:
                connection.close()
            close_processes(self.processes + self._retired)
            self._directory.cleanup()
        owned_pids = {worker["pid"] for worker in workers}
        nodes = None
        if self.launcher is not None:
            try:
                nodes = self.launcher.audit()
            except (OSError, EOFError, RuntimeError, TimeoutError) as exc:
                # A node that cannot report is itself a cleanup failure, not a silent pass.
                nodes = [{"node": None, "workers": {}, "leaked_pids": [], "error": str(exc)}]
                error = error or f"cluster node audit failed: {exc}"
        leaked = sorted(set(child_process_leaks(self._child_baseline, owned_pids=owned_pids))
                        | {pid for node in nodes or () for pid in node["leaked_pids"]}
                        | {worker["pid"] for worker in workers if worker["alive"]})
        self.audit = {"workers": workers, "leaked_pids": leaked,
                      "rendezvous_backend": "FileStore" if nodes is None else "TCPStore",
                      "rendezvous_port": None if nodes is None else self.launcher.store_port,
                      "rendezvous_file": None if self.rendezvous_file is None else str(self.rendezvous_file),
                      "rendezvous_file_removed": (self.rendezvous_file is None
                                                  or not self.rendezvous_file.exists()),
                      "rendezvous_files": [dict(path=str(path), removed=not path.exists()) for path in self._stores],
                      "rendezvous_dir": str(self.directory), "rendezvous_removed": not self.directory.exists(),
                      "committed_global_step": self.state.committed_global_step, "error": error,
                      "device": self.device, "backend": self.backend, "nodes": nodes}
        self.audit["clean"] = (not leaked and not self.directory.exists()
                               and not any("error" in node for node in nodes or ()))
        if not self.audit["clean"]:
            error = self.audit["error"] = f"runtime resource cleanup failed; original error: {error}"
            close_failed = True
        serializable = [{key: value for key, value in step.items() if key != "snapshots"} for step in self.steps]
        self.report_path = self.root / f"{self.directory.name}-{self.device}-{self.dtype}-{self.behavior}.json"
        ready = [dict(row, worker=asdict(row["worker"])) for row in self.ready]
        self.report_path.write_text(json.dumps({"audit": self.audit, "ready": ready, "steps": serializable,
                                               "recoveries": self.recoveries}, indent=2,
                                              allow_nan=False), encoding="utf-8")
        if close_failed:
            raise RuntimeErrorWithAudit(error, self.audit)

    def __exit__(self, exc_type, exc_value, exc_tb):
        self.close(str(exc_value) if exc_value else None)
