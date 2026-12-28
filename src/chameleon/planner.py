"""Algorithm 1 dynamic search for one survivor state, without policy selection.

Plans describe logical target slots; physical worker matching, state-source checks
and measured transition costs belong to the Restorer. Memory capacity is uniform
across target slots. No transition estimate is fabricated here.
"""

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from itertools import accumulate, combinations, product

from .contracts import ClusterState, ModelConfig, WorkerIdentity, _finite, _integer, stable_hash
from .estimators import Estimator, MemoryEstimate, TimeEstimate


def _range_values(name, values):
    values = tuple(values)
    if not values:
        raise ValueError(f"{name} must be an explicit nonempty range")
    for value in values:
        _integer(name, value)
    return tuple(sorted(set(values)))


def integer_partitions(survivors: int, dp: int, r_pp) -> tuple[tuple[int, ...], ...]:
    """Canonical nondecreasing pipeline lengths, using every survivor."""
    _integer("survivors", survivors)
    _integer("dp", dp)
    allowed = _range_values("Rpp", r_pp)

    def visit(remaining, slots, minimum, prefix):
        if slots == 0:
            if remaining == 0:
                yield prefix
            return
        for length in allowed:
            if length >= minimum and length * slots <= remaining <= allowed[-1] * slots:
                yield from visit(remaining - length, slots - 1, length, (*prefix, length))

    return tuple(visit(survivors, dp, allowed[0], ()))


def repair_zero_partitions(partitions: tuple[int, ...]) -> tuple[int, ...] | None:
    """Fill zero partitions from the current largest donor; IDs are tuple indices."""
    if not partitions:
        raise ValueError("partitions must be nonempty")
    for count in partitions:
        _integer("partition", count, 0)
    if sum(partitions) < len(partitions):
        return None
    counts = list(partitions)
    for pipeline in range(len(counts)):
        if counts[pipeline] == 0:
            donor = max(range(len(counts)), key=lambda i: (counts[i], -i))
            counts[donor] -= 1
            counts[pipeline] = 1
    return tuple(counts)


def batch_distributions(global_micro_batches: int, pipeline_lengths: tuple[int, ...]
                        ) -> tuple[tuple[int, ...], ...]:
    """Proportional floor allocation, then every remainder distribution and repair."""
    _integer("global_micro_batches", global_micro_batches)
    lengths = tuple(pipeline_lengths)
    if not lengths:
        raise ValueError("pipeline_lengths must be nonempty")
    for length in lengths:
        _integer("pipeline length", length)
    if global_micro_batches < len(lengths):
        return ()
    total = sum(lengths)
    base = tuple(global_micro_batches * length // total for length in lengths)

    def visit(pipeline, remaining, prefix):
        if pipeline == len(base) - 1:
            yield repair_zero_partitions((*prefix, base[pipeline] + remaining))
            return
        for count in range(remaining + 1):
            yield from visit(pipeline + 1, remaining - count, (*prefix, base[pipeline] + count))

    return tuple(sorted(set(visit(0, global_micro_batches - sum(base), ()))))


def layer_distributions(num_layers: int, num_stages: int) -> tuple[tuple[int, ...], ...]:
    """Balanced block counts: each remainder stage gets exactly one extra block."""
    _integer("num_layers", num_layers)
    _integer("num_stages", num_stages)
    base, remainder = divmod(num_layers, num_stages)
    return tuple(sorted(tuple(base + (stage in extra) for stage in range(num_stages))
                        for extra in combinations(range(num_stages), remainder)))


def layer_layouts(module_order: tuple[str, ...], layer_modules: tuple[str, ...], num_stages: int
                  ) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Keep model order, prefix on the first stage and suffix on the last stage.

    Non-block modules between blocks stay with the preceding block. Zero-block
    endpoint stages are valid; stages with no model module are excluded.
    """
    if (not layer_modules or len(set(module_order)) != len(module_order)
            or tuple(name for name in module_order if name in layer_modules) != tuple(layer_modules)):
        raise ValueError("layer_modules must be unique and follow module_order")
    positions = tuple(module_order.index(name) for name in layer_modules)
    layouts = []
    for counts in layer_distributions(len(layer_modules), num_stages):
        boundaries = (0, *(positions[count] if count < len(positions) else positions[-1] + 1
                           for count in accumulate(counts[:-1])), len(module_order))
        layout = tuple(tuple(module_order[start:end]) for start, end in zip(boundaries, boundaries[1:]))
        if all(layout):
            layouts.append(layout)
    return tuple(layouts)


@dataclass(frozen=True)
class DynamicPlan:
    global_batch_size: int
    generation: int
    survivors: tuple[WorkerIdentity, ...]
    profile_hash: str
    pipeline_lengths: tuple[int, ...]
    pipeline_micro_batches: tuple[int, ...]
    layouts: tuple[tuple[tuple[str, ...], ...], ...]
    time: TimeEstimate | None
    memory: tuple[MemoryEstimate, ...]
    plan_id: str = field(init=False)

    def __post_init__(self):
        ClusterState(self.survivors, self.global_batch_size, self.generation)
        if (not all(isinstance(values, tuple) for values in
                    (self.pipeline_lengths, self.pipeline_micro_batches, self.layouts))
                or any(not isinstance(layout, tuple) or any(not isinstance(stage, tuple) for stage in layout)
                       for layout in self.layouts)):
            raise ValueError("plan lengths, micro-batches and nested layouts must be tuples")
        for count in self.pipeline_lengths:
            _integer("pipeline length", count)
        for count in self.pipeline_micro_batches:
            _integer("pipeline micro-batch count", count)
        if (not self.pipeline_lengths or len(self.pipeline_lengths) != len(self.pipeline_micro_batches)
                or tuple(len(layout) for layout in self.layouts) != self.pipeline_lengths
                or sum(self.pipeline_lengths) != len(self.survivors)):
            raise ValueError("pipeline lengths, layouts and micro-batches must match survivors")
        if self.time is not None:
            if self.layouts != self.time.derivation["layouts"]:
                raise ValueError("plan layout must match its time estimate")
            if self.profile_hash != self.time.derivation["profile_hash"]:
                raise ValueError("plan profile must match its time estimate")
            if (self.pipeline_micro_batches != self.time.derivation["pipeline_micro_batches"]
                    or sum(self.pipeline_micro_batches) != self.time.derivation["global_micro_batches"]):
                raise ValueError("plan micro-batches must match the estimated distribution")
            if self.time.feasible:
                _finite("estimated step time", self.time.step_time_s, positive=True)
        object.__setattr__(self, "plan_id", "dynamic-" + stable_hash({
            "workers": tuple(asdict(w) for w in sorted(self.survivors, key=lambda w: w.worker_id)),
            "generation": self.generation, "global_batch_size": self.global_batch_size,
            "lengths": self.pipeline_lengths, "batch": self.pipeline_micro_batches,
            "layouts": self.layouts, "profile_hash": self.profile_hash,
        }))

    @property
    def policy(self) -> str:
        return "dynamic"

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(reason for estimate in self.memory for reason in estimate.reasons)

    @property
    def feasible(self) -> bool:
        return not self.reasons and self.time is not None and self.time.feasible

    @property
    def estimated_step_time_s(self) -> float | None:
        return self.time.step_time_s if self.time is not None else None


class NoFeasibleDynamicPlanError(RuntimeError):
    def __init__(self, reasons: tuple[str, ...], rejected_plan: DynamicPlan | None):
        self.reasons = reasons
        self.rejected_plan = rejected_plan
        super().__init__("; ".join(reasons))


def _chain_distribution(total, nm, r_dp, allowed, split):
    """Find the exact minimax length/batch tuple without expanding all partitions.

    For one PP length, candidate batches start at the proportional floor and
    extend by at most DP-1. With Nm >= workers, none need zero repair. Eq. 11
    and Eq. 14 are nondecreasing in the number of micro-batches (adding one
    only inserts dependencies). Thus a duration cap gives a closed interval
    of feasible batches per length. Floors over lengths summing to total never
    exceed Nm, so testing the sum of the upper ends suffices.
    """
    if nm < total:
        raise ValueError("chain search requires at least one micro-batch per survivor")
    if not allowed:
        return None
    degrees = tuple(d for d in r_dp if d*allowed[0] <= total <= d*allowed[-1])
    if not degrees:
        return None
    floor = {p: nm*p//total for p in allowed}
    times = {}
    for p in allowed:
        for m in range(floor[p], floor[p]+max(degrees)):
            result = split(p, m)
            if result is None:
                break
            times[p, m] = result[0]

    def find(limit):
        top = {}
        for (p, m), t in times.items():
            if t <= limit:
                top[p] = m
        lengths = sorted(top, reverse=True)

        @lru_cache(None)
        def capacity(n, k):
            if k == 0:
                return 0 if n == 0 else -nm
            return max((top[p] + capacity(n-p, k-1) for p in lengths
                        if (k-1)*lengths[-1] <= n-p <= (k-1)*lengths[0]), default=-nm)

        @lru_cache(None)
        def recover(n, k, minimum, need):
            if k == 0:
                return () if n == 0 and need <= 0 else None
            # Preserve the original length_sets traversal for tied optima.
            for p in lengths:
                if minimum <= p <= n//k and capacity(n-p, k-1) >= need-top[p]:
                    tail = recover(n-p, k-1, p, need-top[p])
                    if tail is not None:
                        return (p, *tail)

        for dp in degrees:
            if capacity(total, dp) < nm:
                continue
            pp = recover(total, dp, allowed[0], nm)
            if pp is None:
                continue
            # First lexicographic feasible batch vector, as in batch_distributions.
            batch = [floor[p] for p in pp]
            left = nm - sum(batch)
            for i in reversed(range(dp)):
                add = min(left, top[pp[i]]-batch[i])
                batch[i] += add
                left -= add
            assert not left
            return limit, pp, tuple(batch), tuple(split(p, m) for p, m in zip(pp, batch))

    thresholds = sorted(set(times.values()))
    lo, hi = 0, len(thresholds)
    while lo < hi:
        middle = (lo + hi) // 2
        if find(thresholds[middle]) is None:
            lo = middle + 1
        else:
            hi = middle
    return find(thresholds[lo]) if lo < len(thresholds) else None


class Planner:
    def __init__(self, estimator: Estimator, *, config: ModelConfig, r_dp, r_pp,
                 memory_capacity_bytes: int):
        if estimator.profile["identity"]["config_hash"] != stable_hash(asdict(config)):
            raise ValueError("planner config must match profile config identity")
        if estimator.layer_modules != tuple(f"blocks.{i}" for i in range(config.num_layers)):
            raise ValueError("planner layers must match the configured blocks in model order")
        _integer("memory_capacity_bytes", memory_capacity_bytes, 0)
        self.estimator = estimator
        self.config = config
        self.r_dp = _range_values("Rdp", r_dp)
        self.r_pp = _range_values("Rpp", r_pp)
        self.memory_capacity_bytes = memory_capacity_bytes
        self.global_micro_batches = (config.global_batch_size + config.micro_batch_size - 1) // config.micro_batch_size
        self.chain = getattr(config, "chain", False)
        if self.chain:
            from .eval_config import layout_costs
            self.profile_hash = stable_hash(estimator.profile)
            self.estimator.workspace_rows = {row["name"]: row for row in layout_costs(config)}
            self.splits = {}

    def candidates(self, state: ClusterState):
        """Enumerate only this state's dynamic candidates, retaining OOM diagnostics."""
        if state.global_batch_size != self.config.global_batch_size:
            raise ValueError("state must preserve the configured global batch size")
        workers = tuple(sorted(state.workers, key=lambda worker: worker.worker_id))
        order = tuple(self.estimator.profile["identity"]["module_order"])
        profile_hash = stable_hash(self.estimator.profile)
        for dp in self.r_dp:
            for lengths in integer_partitions(len(workers), dp, self.r_pp):
                batches = batch_distributions(self.global_micro_batches, lengths)
                if not batches:
                    continue
                options = [layer_layouts(order, self.estimator.layer_modules, pp) for pp in lengths]
                peaks = {}
                for layouts in product(*options):
                    for batch in batches:
                        keys = [(i,layout,batch[i]) for i,layout in enumerate(layouts)]
                        for i,layout,n in keys:
                            if (i,layout,n) not in peaks:
                                peaks[i,layout,n] = self.estimator.memory(layout, (self.memory_capacity_bytes,) * len(layout),
                                                                         pipeline=i, micro_batches=n)
                        memory = tuple(peaks[key] for key in keys)
                        memory_feasible = all(estimate.feasible for estimate in memory)
                        time = (self.estimator.dynamic_time(layouts, batch, global_micro_batches=self.global_micro_batches)
                                if memory_feasible else None)
                        yield DynamicPlan(state.global_batch_size, state.generation, workers, profile_hash,
                                          lengths, batch, layouts, time, memory)

    def paper_best(self, state):
        """Section IV-A. Minimize each pipeline independently before taking the maximum."""
        from .partition_search import best_split, pipeline_duration
        from .eval_config import layout_costs, partition
        if state.global_batch_size != self.config.global_batch_size:
            raise ValueError("state must preserve the configured global batch size")
        order = tuple(self.estimator.profile["identity"]["module_order"])
        workers = tuple(sorted(state.workers, key=lambda w:w.worker_id))
        total, nm = len(workers), self.global_micro_batches
        rows = list(self.estimator.workspace_rows.values()) if self.chain else layout_costs(self.config)
        cached, best = self.splits if self.chain else {}, None
        minimax = {}
        # Equation 14 uses the same averaged decoder costs at every stage. Check
        # each prefix before expanding its remainder choices, including endpoints.
        mem = self.estimator.profile["steps"][-1]["memory"]["modules"]
        metrics = self.estimator.profile["metrics"]
        def static(name):
            row = mem[name]
            return row["parameter_bytes"] + row["gradient_bytes"] + row["adamw_bytes"]
        def activation(name):
            return max(metrics[f"modules.{name}.saved_activation_bytes"]["samples"])
        blocks = self.estimator.layer_modules
        block_state = sum(map(static, blocks)) / len(blocks)
        block_acts = sum(map(activation, blocks)) / len(blocks)
        durations = tuple(tuple(metrics[f"modules.{m}.{kind}_s"]["ema"] for kind in ("forward","backward"))
                          for m in order)
        def split(pp, batch):
            key = pp, batch
            if key not in cached:
                def fits(i,count):
                    endpoints = (order[:1] if i==0 else ()) + (order[-2:] if i==pp-1 else ())
                    saved = sum(map(activation,endpoints)) + (activation("loss_and_runtime") if i==pp-1 else 0)
                    peak = count*block_state + sum(map(static,endpoints)) + min(pp-i,batch)*(count*block_acts+saved)
                    return peak + self.estimator.workspace((*endpoints, blocks[0])) <= self.memory_capacity_bytes
                limit = best[0] if best else float("inf")
                selected = best_split(order,len(blocks),pp,batch,durations,fits,limit)
                # Also try the initial minimax partition. Apply the same measured HBM filter.
                slots = min(batch, pp)
                if (pp,slots) not in minimax:
                    _, stages = partition(rows,pp,slots,nonempty=self.chain)
                    minimax[pp,slots] = tuple(stages)
                layout = minimax[pp,slots]
                if self.estimator.memory(layout,(self.memory_capacity_bytes,)*pp,micro_batches=batch).feasible:
                    f,b = self.estimator.stage_durations(layout)
                    seconds = pipeline_duration(f,b,batch)
                    if seconds < (selected[0] if selected else limit):
                        selected = seconds,layout
                cached[key] = selected
            return cached[key]
        total_state=sum(map(static,order))
        allowed = tuple(pp for pp in self.r_pp if pp <= len(blocks)+(0 if self.chain else 2) and
                        total_state <= pp*self.memory_capacity_bytes)
        def length_sets(remaining,slots,minimum):
            if slots == 0:
                if remaining == 0:
                    yield ()
                return
            # Try balanced partitions early. Stream all legal alternatives.
            for length in reversed(allowed):
                if minimum <= length and length*slots <= remaining <= length+allowed[-1]*(slots-1):
                    for suffix in length_sets(remaining-length,slots-1,length):
                        yield (length,*suffix)
        if self.chain:
            best = _chain_distribution(total, nm, self.r_dp, allowed, split)
        for dp in (() if self.chain else self.r_dp):
            if dp>nm or not allowed:
                continue
            for lengths in length_sets(total,dp,allowed[0]):
                for batch in batch_distributions(nm,lengths):
                    parts=[]
                    for pp, n in zip(lengths,batch):
                        part=split(pp,n)
                        if part is None or best and part[0]>=best[0]:
                            break
                        parts.append(part)
                    if len(parts)==dp:
                        best=max(p[0] for p in parts),lengths,batch,parts
        if best is None:
            raise NoFeasibleDynamicPlanError(("no feasible Section IV-A split in supplied ranges",),None)
        _,lengths,batch,parts=best
        layouts=tuple(p[1] for p in parts)
        return DynamicPlan(state.global_batch_size,state.generation,workers,stable_hash(self.estimator.profile),
                           lengths,batch,layouts,self.estimator.dynamic_time(layouts,batch,global_micro_batches=nm,
                                                                            trace=not self.chain),
                           tuple(self.estimator.memory(layout,(self.memory_capacity_bytes,)*len(layout),pipeline=i,
                                                       micro_batches=batch[i])
                                 for i,layout in enumerate(layouts)))

    def best_dynamic_plan(self, state: ClusterState) -> DynamicPlan:
        """Minimize estimated post-recovery step time; break exact ties by plan ID."""
        if getattr(self.config, "family", None) in ("qwen3", "mistral"):
            return self.paper_best(state)
        best, rejected, reasons = None, None, set()
        for plan in self.candidates(state):
            if not plan.feasible:
                if rejected is None:
                    rejected = plan
                reasons.update(plan.reasons)
            elif best is None or (plan.estimated_step_time_s, plan.plan_id) < (best.estimated_step_time_s, best.plan_id):
                best = plan
        if best is None:
            details = tuple(sorted(reasons)) or (
                f"no legal dynamic plan: {len(state.workers)} survivors, Rdp={self.r_dp}, Rpp={self.r_pp}, "
                f"{self.global_micro_batches} global micro-batches, {self.config.num_layers} layers; "
                "pipelines require data and nonempty stages",)
            raise NoFeasibleDynamicPlanError(details, rejected)
        return best
