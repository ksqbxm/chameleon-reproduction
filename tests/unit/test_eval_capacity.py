"""Exercise cohort selection and classification independently of available HBM."""
from pathlib import Path
from types import SimpleNamespace

from chameleon import eval_run
from chameleon.contracts import stable_hash
from chameleon.eval_data import read, save
from chameleon.qwen import QwenConfig


def test_capacity_oom_frozen_cohort_and_recovery_retest(tmp_path, monkeypatch):
    root=tmp_path/"matrix"
    spec=dict(schema_version=3,model_name="8b",world_size=64,case_id="no_fault",train_iters=8,repeat_id=0,mode="formal",seed=1234,
              fault_seed=1234,contract={"recompute":None},recompute=False,image="fixture",env={},faults=[],output_dir=str(tmp_path/"reference"))
    source=tmp_path/"ref.json"
    save(source,spec)
    cfg=tmp_path/"config.json"
    save(cfg,dict(output_dir=str(root),world_size=64,matrix=[dict(reference_spec=str(source),reference_hash=stable_hash(spec),D=1800,run_id="row")]))
    monkeypatch.setattr(eval_run,"validate_spec",lambda s: None)
    c=QwenConfig(11,4,2,2,8,1,4,64,"fixture",20,1e-5,sequence_length=4)
    evidence=dict(effective_model={"test":True},input_sha256={"fixture":"test-only"})
    monkeypatch.setattr(eval_run,"load_workload",lambda *args:(c,dict(evidence),"fixture-cache"))
    monkeypatch.setenv("CHAMELEON_IMAGE","fixture")
    monkeypatch.setattr("chameleon.transfer_calibration.run_transfer_calibration",lambda *a,**kw:{})
    monkeypatch.setattr(eval_run,"compose",lambda *args:{"fixture":True})
    dev=dict(total=10**9,free=10**9,identity={"name":"fixture"})
    launcher=SimpleNamespace(timeout_s=90,agents=[SimpleNamespace(request=lambda *_:dict(cache_manifest_sha256="fixture-cache",devices=[dev]*8,hip="fixture",torch="fixture"))]*8)
    attempts=[]
    class Trial:
        audit={"clean":True}
        def __init__(self,pp,directory):
            self.pp,self.directory=pp,directory
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def train_step(self):
            if self.pp==1:
                save(self.directory/"error-rank-0.json",dict(hbm_oom=True,device="fixture"))
                raise RuntimeError("fixture OOM")
            return dict(reports=[],global_sample_count=64,loss_global_mean=1.)
        def snapshot_profiles(self):
            return []
    def runtime(c,choice,directory,device,launcher,profile=False):
        if directory.parent.name=="calibration" and directory.name.startswith("pp"):
            attempts.append(choice["pp"])
        return Trial(choice["pp"],directory)
    monkeypatch.setattr(eval_run,"runtime",runtime)
    monkeypatch.setattr(eval_run,"measure",lambda *args:args[-1].update(status="ok"))
    def execute(name,after=None):
        return eval_run.run(cfg,"row",tmp_path,tmp_path/name,launcher,after)
    first=execute("first")
    assert first["status"]=="ok" and attempts==[1,2] and first["pp_search"][-1]["ordinary_steps"]==8
    assert first["config_id"]==first["layout_id"]==first["pp_search"][-1]["layout_id"]==read(first["layout_evidence"])["layout_id"]
    again=execute("again")
    assert again["config_id"]==first["config_id"] and attempts==[1,2]
    oom=tmp_path/"oom.json"
    save(oom,dict(first,status="oom",error_evidence={"stage":"recovery"}))
    larger=execute("retest",oom)
    assert larger["parallel_identity"]["pp"]==4 and larger["config_id"]!=first["config_id"]
    assert attempts==[1,2,4] and read(Path(first["layout_evidence"]))["pp"]==2
    foreign=tmp_path/"other.json"
    save(foreign,dict(read(oom),layout_group="unrelated"))
    assert execute("mismatch",foreign)["status"]=="failed"

    from chameleon.contracts import UnrecoverableStateError
    from chameleon.decision_center import NoUsablePolicyError
    def at_fault(error):
        def measure(*args):
            args[-1]["recoveries"].append(dict(start_ns=1))
            raise error
        return measure
    for name,error,status in (
        ("no-window",NoUsablePolicyError({"candidates":[{"rejection_reasons":["window exhausted"]}]}),"incomplete"),
        ("bad-ack",UnrecoverableStateError("invalid transfer ACK"),"failed"),
    ):
        monkeypatch.setattr(eval_run,"measure",at_fault(error))
        row=execute(name)
        assert row["status"]==status and row["error_evidence"]["stage"]=="recovery"




def test_matrix_keeps_every_attempt_and_replays_whole_group_after_recovery_oom(tmp_path,monkeypatch):
    import runpy
    import subprocess
    import sys
    import pytest
    spec=tmp_path/"spec.json"
    save(spec,dict(contract={"fixture":True},mode="formal",train_iters=50))
    cfg=tmp_path/"matrix.json"
    save(cfg,dict(output_dir=str(tmp_path),cluster={"nodes":8},matrix=[
        dict(reference_spec=str(spec),reference_hash=stable_hash(read(spec)),D=1800,run_id=name) for name in ("no-fault","one-kill","four-kill")]))
    calls=[]
    statuses=iter(("blocked","ok","oom","ok","ok","ok"))
    def launch(argv):
        out=Path(argv[argv.index("--output-dir")+1])
        name=argv[argv.index("--run-id")+1]
        status=next(statuses)
        if "--after-recovery-oom" in argv:
            assert read(argv[-1])["error_evidence"]["stage"]=="recovery"
        calls.append((name,status))
        save(out/"measurements"/"measurements.json",dict(run_id=name,status=status,applicable_intervals_s=[1800],
                                                       error_evidence={"stage":"recovery"} if status=="oom" else {}))
        return SimpleNamespace(returncode=int(status!="ok"))
    monkeypatch.setattr(subprocess,"run",launch)
    script=Path(__file__).resolve().parents[2]/"scripts"/"run_eval_matrix.py"
    monkeypatch.setattr(sys,"argv",[str(script),"run","--config",str(cfg),"--cache-root",str(tmp_path/"data"),
                                  "--jobid","123","--nodelist","fixture"])
    with pytest.raises(RuntimeError,match="blocked"):
        runpy.run_path(str(script),run_name="__main__")
    manifest=next((tmp_path/"groups").glob("*.json"))
    assert len(read(manifest)["attempts"])==1 and not read(manifest)["comparison"]
    runpy.run_path(str(script),run_name="__main__")
    runpy.run_path(str(script),run_name="__main__")
    group=read(manifest)
    assert [name for name,status in calls]==["no-fault","no-fault","one-kill","no-fault","one-kill","four-kill"]
    assert [read(p)["status"] for p in group["attempts"]]==["blocked","ok","oom","ok","ok","ok"]
    assert group["comparison"]==group["attempts"][-3:] and group["cohort"]==1

    # Exhausting PP in a fresh group leaves the remaining rows explicitly unmeasured.
    second=tmp_path/"exhausted"
    save(cfg,dict(read(cfg),output_dir=str(second)))
    statuses=iter(("estimated_infeasible",))
    runpy.run_path(str(script),run_name="__main__")
    exhausted=read(next((second/"groups").glob("*.json")))
    assert len(exhausted["attempts"])==len(exhausted["comparison"])==1
    assert [r["run_id"] for r in exhausted["unmeasured"]]==["one-kill","four-kill"]
