"""Migration and communication planning; no tensor transfer or topology commit."""

from copy import deepcopy
from dataclasses import asdict, dataclass

from .coloring import conflict_graph, dsatur
from .contracts import WorkerIdentity, _finite, _integer, stable_hash
from .hungarian import hungarian
from .planner import DynamicPlan
from .profiler import validate_snapshot
from .state_sources import StateSourceMap, StateTensor
from .transfer_calibration import calibration_times_s


def synchronization_rounds(unit_devices):
    """Shared deterministic module rounds for manifests and real owner SUMs."""
    return dsatur(conflict_graph(unit_devices))


@dataclass(frozen=True)
class TargetSlot:
    pipeline: int
    stage: int
    modules: tuple[str, ...]

    def __post_init__(self):
        _integer("pipeline", self.pipeline, 0)
        _integer("stage", self.stage, 0)
        if (not isinstance(self.modules, tuple) or not self.modules
                or any(not isinstance(m, str) or not m.strip() for m in self.modules)
                or len(set(self.modules)) != len(self.modules)):
            raise ValueError("target slot requires unique nonempty module IDs")


@dataclass(frozen=True)
class TensorAction:
    tensor: StateTensor
    source: WorkerIdentity
    destination: WorkerIdentity
    slot: TargetSlot

    @property
    def retained(self):
        return self.source == self.destination


@dataclass(frozen=True)
class MigrationManifest:
    manifest_id: str
    plan: DynamicPlan
    assignments: tuple[tuple[TargetSlot, WorkerIdentity], ...]
    cost_matrix: tuple[tuple[int, ...], ...]
    migration_bytes: int
    actions: tuple[TensorAction, ...]
    migration_rounds: tuple[tuple[TensorAction, ...], ...]
    synchronization_rounds: tuple[tuple[str, ...], ...]
    held_sources: tuple[tuple[WorkerIdentity, StateTensor], ...]
    release_after_ack: tuple[tuple[WorkerIdentity, StateTensor], ...]


class MigrationAcknowledgements:
    """Release permission only after every target validates its complete state."""

    def __init__(self, manifest: MigrationManifest):
        self._manifest = manifest
        self._pending = set(manifest.actions)

    def acknowledge(self, action: TensorAction, *, manifest_id: str):
        if manifest_id != self._manifest.manifest_id:
            raise ValueError("ACK manifest differs from the current recovery")
        if action not in self._pending:
            raise ValueError("unknown or duplicate target tensor ACK")
        self._pending.remove(action)

    @property
    def complete(self):
        return not self._pending

    def releasable_sources(self):
        if not self.complete:
            raise RuntimeError("source state must remain alive until all target ACKs")
        return self._manifest.release_after_ack


def migration_cost_matrix(sources: StateSourceMap, slots: tuple[TargetSlot, ...]):
    """Rows are stable survivor IDs; columns are logical target slots."""
    modules = {t.module_id for t in sources.required}
    if (len(slots) != len(sources.inventories)
            or len({(s.pipeline, s.stage) for s in slots}) != len(slots)
            or any(not set(s.modules) <= modules for s in slots)):
        raise ValueError("target slots must be unique, nonempty and match survivor count")
    rows = []
    for inventory in sources.inventories:
        held = set(inventory.tensors)
        missing = dict.fromkeys(modules, 0)
        for tensor in sources.required:
            if tensor not in held:
                missing[tensor.module_id] += tensor.nbytes
        rows.append(tuple(sum(missing[m] for m in slot.modules) for slot in slots))
    return tuple(rows)


@dataclass(frozen=True)
class TransitionEstimate:
    unoverlapped_search_time_s: float
    migration_time_s: float
    common_control_time_s: float | None
    derivation: dict
    manifest_id: str | None

    def __post_init__(self):
        _finite("unoverlapped_search_time_s", self.unoverlapped_search_time_s)
        _finite("migration_time_s", self.migration_time_s)
        _finite("policy transition", self.estimated_transition_time_s)
        if self.common_control_time_s is not None:
            _finite("common_control_time_s", self.common_control_time_s)
            _finite("total transition", self.estimated_total_time_s)

    @property
    def estimated_transition_time_s(self):
        """Policy-specific paper-model time for Equation 8."""
        return self.unoverlapped_search_time_s + self.migration_time_s

    @property
    def estimated_total_time_s(self):
        if self.common_control_time_s is None:
            return None
        return self.estimated_transition_time_s + self.common_control_time_s


class MissingTransitionCalibrationError(ValueError):
    """Policy transition cannot be estimated from the measured calibration."""


class Restorer:
    def __init__(self, profile: dict, *, expected_identity: dict):
        validate_snapshot(profile, expected_identity)
        self._profile = deepcopy(profile)
        self._profile_hash = stable_hash(self._profile)
        self._transfer_times = {}
        self._cross_times = {}
        self._nodes = {}
        self._bootstrap_time = None
        for report in self._profile["calibrations"]:
            transfers, bootstrap = calibration_times_s(report)
            target = self._transfer_times
            if report["schema_version"] == 2:
                self._nodes = report["audit"]["worker_nodes"]
                target = self._cross_times
            else:
                self._bootstrap_time = bootstrap
            for size in report["tensor_bytes"]:
                target[size] = max(transfers[0, 1, size], transfers[1, 0, size])

    @property
    def common_control_time_s(self):
        return self._bootstrap_time

    def plan(self, dynamic: DynamicPlan, sources: StateSourceMap) -> MigrationManifest:
        state = sources.state
        if (not dynamic.feasible or dynamic.generation != state.generation
                or dynamic.global_batch_size != state.global_batch_size
                or set(dynamic.survivors) != set(state.workers)
                or dynamic.profile_hash != self._profile_hash):
            raise ValueError("dynamic plan must match survivor state and profile identity")
        modules = {t.module_id for t in sources.required}
        module_bytes = {module: sum(t.nbytes for t in sources.required
                                   if t.module_id == module and t.kind == "parameter") for module in modules}
        if module_bytes != self._profile["identity"]["module_parameter_bytes"]:
            raise ValueError("state inventory must match the complete profiled model")
        for layout in dynamic.layouts:
            flattened = tuple(module for stage in layout for module in stage)
            if flattened != tuple(self._profile["identity"]["module_order"]):
                raise ValueError("each target pipeline must contain the complete ordered model")
        slots = tuple(TargetSlot(pipeline, stage, stage_modules)
                      for pipeline, layout in enumerate(dynamic.layouts)
                      for stage, stage_modules in enumerate(layout))
        costs = migration_cost_matrix(sources, slots)
        matching = hungarian(costs)
        assignments = tuple(sorted(((slots[column], inventory.worker)
                                    for inventory, column in zip(sources.inventories, matching.columns)),
                                   key=lambda pair: (pair[0].pipeline, pair[0].stage)))
        local = {i.worker: set(i.tensors) for i in sources.inventories}
        actions = []
        module_sources = dict(sources.module_sources)
        for slot, worker in assignments:
            for tensor in sources.required:
                if tensor.module_id in slot.modules:
                    source = worker if tensor in local[worker] else module_sources[tensor.module_id][0]
                    actions.append(TensorAction(tensor, source, worker, slot))
        migrations = {f"transfer-{i:08d}": action for i, action in enumerate(actions) if not action.retained}
        from .coloring import transfer_rounds
        edges = {k:(a.source.worker_id,a.destination.worker_id) for k,a in migrations.items()}
        migration_rounds = tuple(tuple(migrations[k] for k in row) for row in transfer_rounds(edges))
        owners = {module: tuple(worker.worker_id for slot, worker in assignments if module in slot.modules)
                  for module in modules}
        sync_rounds = synchronization_rounds(owners)
        held = tuple((i.worker, t) for i in sources.inventories for t in sorted(i.tensors, key=lambda t: t.key))
        target_state = {(a.destination, a.tensor) for a in actions}
        release = tuple(pair for pair in held if pair not in target_state)
        assert matching.total_cost == sum(a.tensor.nbytes for a in actions if not a.retained)
        manifest_id = "migration-" + stable_hash({"plan_id": dynamic.plan_id,
                                          "committed_global_step": state.committed_global_step,
                                          "actions": tuple(asdict(action) for action in actions)})
        return MigrationManifest(manifest_id, dynamic, assignments, costs, matching.total_cost, tuple(actions),
                                 migration_rounds, sync_rounds, held, release)

    def estimate_transition(self, manifest: MigrationManifest, *,
                            unoverlapped_search_time_s: float) -> TransitionEstimate:
        """Use the measured curve for each physical link and the slowest edge in each round."""
        _finite("unoverlapped search time", unoverlapped_search_time_s)
        if manifest.plan.profile_hash != self._profile_hash:
            raise ValueError("manifest profile identity differs from transition profile")
        if self._bootstrap_time is None:
            raise MissingTransitionCalibrationError("missing transfer/bootstrap calibration for dynamic transition")
        round_times = []
        for row in manifest.migration_rounds:
            times = []
            for action in row:
                curve = self._transfer_times
                if self._nodes and self._nodes[action.source.worker_id] != self._nodes[action.destination.worker_id]:
                    curve = self._cross_times
                if action.tensor.nbytes not in curve:
                    if self._profile["schema_version"] == 4:
                        # Piecewise linear interpolation; large messages use the measured chunk slope.
                        size = action.tensor.nbytes
                        sizes = sorted(curve)
                        hi = next((s for s in sizes if s >= size), sizes[-1])
                        lo = max((s for s in sizes if s < hi), default=0)
                        if size > hi:
                            times.append(curve[hi] * size / hi)
                        else:
                            base = curve.get(lo, 0.)
                            times.append(base + (curve[hi]-base)*(size-lo)/(hi-lo))
                        continue
                    raise MissingTransitionCalibrationError(f"missing P2P calibration for tensor size {action.tensor.nbytes}")
                times.append(curve[action.tensor.nbytes])
            round_times.append(max(times))
        migration = sum(round_times)
        return TransitionEstimate(unoverlapped_search_time_s, migration, self._bootstrap_time, {
            "migration_bytes": manifest.migration_bytes, "migration_round_times_s": tuple(round_times),
            "search_source": "caller measured search that did not overlap training",
            "transfer_source": ("measured sizes with linear interpolation and largest-message bandwidth extrapolation" if self._profile["schema_version"] == 4 else "slower measured direction and endpoint mean, exact tensor size"),
            "common_control_source": "measured two-rank bootstrap; account equally for both policies",
            "boundary": ("intra-node and cross-node two-rank proxies; " if self._nodes else "two-rank homogeneous calibration proxy; ") +
                        "target-scale bootstrap, edge bandwidth, "
                        "ACK and module/optimizer reconstruction overhead require runtime measurement",
        }, manifest.manifest_id)
