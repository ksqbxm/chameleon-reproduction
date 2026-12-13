from random import Random

import pytest

from chameleon.estimators import estimate_pipeline_time
from chameleon.partition_search import best_split
from chameleon.planner import layer_layouts


@pytest.mark.parametrize("seed",range(12))
def test_balanced_search_against_every_legal_split(seed):
    rng=Random(seed)
    for layers,pp in ((5,1),(7,4),(6,4),(4,6)):
        order=("embedding",*(f"blocks.{i}" for i in range(layers)),"final_norm","lm_head")
        times={m:(rng.randint(1,20),rng.randint(1,30)) for m in order}
        batch=1+seed%7
        def fits(i,count):
            return i!=seed%pp or count <= (layers+seed%2)//pp
        options=[]
        for layout in layer_layouts(order,order[1:-2],pp):
            if all(fits(i,sum(m in order[1:-2] for m in stage)) for i,stage in enumerate(layout)):
                f,b=zip(*(tuple(map(sum,zip(*(times[m] for m in stage)))) for stage in layout))
                options.append((estimate_pipeline_time(f,b,batch).step_time_s,layout))
        args=(order,layers,pp,batch,list(times.values()),fits)
        actual=best_split(*args)
        if not options:
            assert actual is None
        else:
            optimum=min(options)[0]
            assert actual in options and actual[0]==optimum
            assert best_split(*args,limit=optimum) is None


@pytest.mark.parametrize("batch",[2,8,21])
def test_64_layer_42_stage_search(batch):
    # This shape admits 513,791,607,420 balanced arrangements.
    layers,pp=64,42
    rng=Random(1234)
    order=tuple(range(layers+3))
    times=[(.5,.7),*((1+.03*rng.random(),2+.03*rng.random()) for _ in range(layers)),(.1,.2),(1.1,1.8)]
    t,layout=best_split(order,layers,pp,batch,times,lambda *_:True)
    assert tuple(m for stage in layout for m in stage)==order and len(layout)==pp
    f,b=zip(*(tuple(map(sum,zip(*(times[m] for m in stage)))) for stage in layout))
    assert t==pytest.approx(estimate_pipeline_time(f,b,batch).step_time_s,rel=2e-14)

def test_heterogeneous_42_stage_schedule_needs_more_than_the_first_bound():
    rng=Random(1)
    times=[(rng.uniform(.1,4),rng.uniform(.1,6)) for _ in range(67)]
    t,layout=best_split(tuple(range(67)),64,42,21,times,lambda *_:True)
    # Also solved independently via a MILP with explicit 1F1B precedence.
    assert t==pytest.approx(538.4750979039557,rel=2e-14)
    assert len(layout)==42


def test_t6_peak_and_search_reuse_across_commits(monkeypatch):
    from dataclasses import asdict, replace
    from types import SimpleNamespace
    from chameleon.contracts import ClusterState, FailureEvent, WorkerIdentity, stable_hash
    from chameleon.decision_center import RecoveryState
    from chameleon.eval_config import layout_costs, partition
    from chameleon.eval_run import decision_center
    from chameleon.plan_cache import PlanCache
    from chameleon.qwen import QwenConfig
    from chameleon.runtime import SymmetricTopology

    # T6 profile memory counters only. Synthetic durations do not test the policy winner.
    config=QwenConfig(152064,4096,36,32,12288,8,128,32,"",18,1e-5)
    rows=layout_costs(config)
    _,layout=partition(rows,8,8)
    workers=tuple(WorkerIdentity(f"physical-{i:03}",i,0) for i in range(32))
    topology=SymmetricTopology(ClusterState(workers,32),config,tuple(layout))
    modules,metrics={},{}
    for row in rows:
        name=row["name"]
        modules[name]=dict(parameter_bytes=row["weights"],gradient_bytes=row["gradients"],
                           adamw_bytes=row["master"]+row["moments"]+row["steps"])
        saved={"embedding":16384,"final_norm":16785408,"lm_head":16777216}.get(name,1371881472)
        metrics[f"modules.{name}.saved_activation_bytes"]={"samples":[saved]}
        for kind in ("forward","backward"):
            metrics[f"modules.{name}.{kind}_s"]={"ema":.01}
    metrics["modules.loss_and_runtime.saved_activation_bytes"]={"samples":[2491441160]}
    profile=dict(schema_version=4,metrics=metrics,steps=[dict(step_id=1,trace=[],
                 memory=dict(kind="fixture",modules=modules))],identity=dict(module_order=tuple(modules),
                 module_parameter_bytes=modules,model_hash="fixture",config_hash=stable_hash(asdict(config))))
    monkeypatch.setattr("chameleon.estimators.validate_snapshot",lambda *_:None)
    cache=PlanCache()
    center=decision_center(SimpleNamespace(topology=topology,state=topology.state),profile,64076382208,cache,1,32)
    assert center.precompute_single_failures(topology,profile)==32
    state=RecoveryState(replace(topology.state,committed_global_step=2),FailureEvent((workers[13].worker_id,),0,2),
                        topology.layouts,tuple(tuple(workers[r] for r in row) for row in topology.pipeline_ranks),
                        topology.pipeline_micro_batches,(),())
    _,planner=center._planner(profile)
    lookup=cache.search(planner,state)
    assert lookup.hit and lookup.feasible and workers[13] not in lookup.plan.survivors
    assert sum(lookup.plan.pipeline_lengths)==31
    (_,memory,_,_),hit=cache.routing(planner,state,lambda:pytest.fail("recomputed after commit"))
    assert hit and memory.feasible
    peak=max(memory.stages,key=lambda s:s["peak_bytes"])
    assert peak["activation_slots"]==4 and peak["peak_bytes"]==53763370248
    assert peak["peak_bytes"]==pytest.approx(53683673088,rel=.1)
    planner.estimator.profile["metrics"]["modules.embedding.forward_s"]["ema"]=.02
    assert not cache.routing(planner,state,lambda:None)[1]
