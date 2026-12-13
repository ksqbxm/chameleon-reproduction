from pathlib import Path
import runpy

import pytest

from chameleon.eval_config import LOCAL
from chameleon.eval_io import read, save
from chameleon.eval_record import measurement_header, needs_rerouting_diagnostic, projection_record

SCRIPTS=Path(__file__).resolve().parents[2]/"scripts"


def fixture(tmp_path,world=32,policy="dynamic"):
    spec=read(LOCAL/f"{world}g/single_gpu.json")
    row=dict(run_id="fixture",D=1800)
    result=measurement_header(spec,row,tmp_path)
    rec=dict(iteration=2,failed_ranks=[13],policy=policy,active_ranks=[i for i in range(world) if i!=13],
             candidates=[dict(policy=p,selected=p==policy,estimated_peak_bytes=105) for p in ("dynamic","rerouting")],
             recovery_credit_steps=1,wall_s=5.,net_s=4.,elapsed_before_decision_s=.4)
    result.update(status="ok",progress_highwater=7,lifecycle=dict(init_s=1.,teardown_s=1.),
        recoveries=[rec],steps=[dict(iteration=i,loss=1.,commit_interval_s=5. if i==3 else 1.,
            samples=world,peak_allocated_bytes=100,peak_reserved_bytes=110) for i in range(1,8)],
        stages=[dict(window_iterations=w,t_s=1. if w else None) for w in spec["contract"]["steady_window"]])
    return spec,row,result


def test_formal_source_gate_and_projection_isolation(tmp_path):
    spec,row,m=fixture(tmp_path)
    assert needs_rerouting_diagnostic(m,spec)
    assert not needs_rerouting_diagnostic(fixture(tmp_path,policy="rerouting")[2],spec)
    assert needs_rerouting_diagnostic(dict(m,status="oom",progress_highwater=2),spec)
    for invalid in (dict(status="failed",recoveries=[]),dict(progress_highwater=6),dict(world_size=64),
                    dict(diagnostic="force_rerouting"),dict(kind="diagnostic")):
        with pytest.raises(ValueError):
            needs_rerouting_diagnostic(dict(m,**invalid),spec)
    m.update(diagnostic="force_rerouting",kind="diagnostic")
    with pytest.raises(ValueError,match="diagnostic"):
        projection_record(spec,row,m,tmp_path)
    path=tmp_path/"measurements.json"
    save(path,m)
    with pytest.raises(ValueError,match="diagnostic"):
        runpy.run_path(str(SCRIPTS/"run_eval_matrix.py"))["pair_ettr"]([path])


def test_report_counts_each_pause_once_and_keeps_diagnostic_separate(tmp_path):
    report=runpy.run_path(str(SCRIPTS/"recovery_report.py"))["report"]
    _,_,m=fixture(tmp_path,policy="rerouting")
    path=tmp_path/"32g/runs/fixture/measurements/measurements.json"
    handoff=tmp_path/"handoff.json"
    save(handoff,dict(action="run",worlds=[32],commit="fixture"))
    save(path,m)
    summary=report(tmp_path)
    row,=summary["formal"]
    assert row["end_to_end_s"]==13. and row["samples_per_s"]==224/13.
    assert row["rerouting_completed"] and row["peak_relative_error"]==pytest.approx(.05)
    assert row["decision_within_one_second"] and row["oom"] is False
    assert summary["interim_megatron_ckpt_32g"]["fault_to_commit_s"]==pytest.approx(138.79104354)
    save(path,dict(m,kind="diagnostic",diagnostic="force_rerouting"))
    with pytest.raises(ValueError,match="cannot mix"):
        report(tmp_path)
    save(handoff,dict(action="diagnostic",worlds=[32],commit="fixture",formal_measurement="fixture"))
    summary=report(tmp_path)
    assert summary["diagnostic"]["rerouting_completed"] and "formal" not in summary
    save(path,dict(read(path),status="oom",steps=m["steps"][:2],progress_highwater=2))
    row=report(tmp_path)["diagnostic"]
    assert row["oom"] and not row["rerouting_completed"] and row["peak_relative_error"] is None


def test_no_64g_baseline_substitution(tmp_path):
    report=runpy.run_path(str(SCRIPTS/"recovery_report.py"))["report"]
    save(tmp_path/"handoff.json",dict(action="run",worlds=[64],commit="fixture"))
    save(tmp_path/"64g/runs/fixture/measurements/measurements.json",fixture(tmp_path,64)[2])
    result=report(tmp_path)
    assert "interim_megatron_ckpt_32g" not in result and "vs_ckpt_ratio" not in result["formal"][0]
