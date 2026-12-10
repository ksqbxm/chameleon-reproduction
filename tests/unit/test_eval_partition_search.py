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
