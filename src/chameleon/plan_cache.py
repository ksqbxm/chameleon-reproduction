"""In-memory candidate cache. Live inventories, migration ACKs and scoring are never cached."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace

from .contracts import stable_hash
from .planner import DynamicPlan, NoFeasibleDynamicPlanError, Planner


@dataclass(frozen=True)
class DynamicSearchLookup:
    key: str
    hit: bool
    plan: DynamicPlan | None
    reasons: tuple[str, ...]
    rejected_plan: DynamicPlan | None

    @property
    def feasible(self):
        return self.plan is not None


@dataclass(frozen=True)
class _Entry:
    plan: DynamicPlan | None
    reasons: tuple[str, ...]
    rejected_plan: DynamicPlan | None


class PlanCache:
    """Cache topology-dependent search results across optimizer commits."""

    def __init__(self):
        self._entries: dict[str, _Entry] = {}
        self._routes = {}
        self._splits = {}
        self._hits = 0
        self._misses = 0

    @property
    def stats(self):
        return {"entries": len(self._entries), "hits": self._hits, "misses": self._misses}

    def clear(self):
        self._entries.clear()
        self._routes.clear()
        self._splits.clear()
        self._hits = 0
        self._misses = 0

    def key(self, planner: Planner, recovery_state) -> str:
        """Bind topology/failure, model/config, full profile and search limits; omit D."""
        return stable_hash({
            "schema_version": 2,
            "state": {
                "generation": recovery_state.cluster.generation,
                "batch": recovery_state.cluster.global_batch_size,
                "workers": [[asdict(w) if w else None for w in row] for row in recovery_state.pipeline_workers],
                "failed_worker_ids": sorted(recovery_state.failure.failed_worker_ids),
                "layouts": recovery_state.layouts,
                "pipeline_micro_batches": recovery_state.pipeline_micro_batches,
            },
            "model_identity": planner.estimator.profile["identity"]["model_hash"],
            "config_identity": planner.estimator.profile["identity"]["config_hash"],
            "config": asdict(planner.config),
            "profile_hash": planner.profile_hash if planner.chain else stable_hash(planner.estimator.profile),
            "search": {
                "Rdp": planner.r_dp,
                "Rpp": planner.r_pp,
                "memory_capacity_bytes": planner.memory_capacity_bytes,
            },
        })

    def routing(self, planner, state, build):
        key = self.key(planner, state)
        hit = key in self._routes
        if not hit:
            self._routes[key] = build()
        return deepcopy(self._routes[key]), hit

    def search(self, planner: Planner, recovery_state, *, template=None) -> DynamicSearchLookup:
        key = self.key(planner, recovery_state)
        if key in self._entries:
            self._hits += 1
            entry = deepcopy(self._entries[key])
            return DynamicSearchLookup(key, True, entry.plan, entry.reasons, entry.rejected_plan)
        self._misses += 1
        try:
            survivors = recovery_state.survivor_state
            if planner.chain:
                # A single-pipeline split depends only on PP, local micro-batches,
                # the measured configuration and the budget. Reuse it across
                # generations, never a placement, manifest or source inventory.
                key_split = (planner.profile_hash, planner.memory_capacity_bytes)
                planner.splits = self._splits.setdefault(key_split, {})
            # Qwen's logical split depends on the number of survivors, before physical matching.
            plan = (planner.best_dynamic_plan(survivors) if template is None else
                    replace(template, survivors=tuple(sorted(survivors.workers, key=lambda w:w.worker_id))))
            entry = _Entry(plan, (), None)
        except NoFeasibleDynamicPlanError as error:
            entry = _Entry(None, error.reasons, error.rejected_plan)
        # Chain precomputation stores up to 256 worker substitutions sharing
        # one immutable template. Lookup already returns a defensive copy.
        self._entries[key] = entry if planner.chain and template is not None else deepcopy(entry)
        return DynamicSearchLookup(key, False, entry.plan, entry.reasons, entry.rejected_plan)
