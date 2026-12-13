import pytest
import torch

from chameleon.contracts import ClusterState, WorkerIdentity
from chameleon.eval_data import cache_batch, write_cache
from chameleon.model import model_module_order
from chameleon.qwen import QwenConfig, QwenStage
from chameleon.runtime import DistributedRuntime, SymmetricTopology


def assert_workers(runtime,device,count):
    assert [r["device"] for r in runtime.ready]==[f"cuda:{i}" if device=="cuda" else "cpu" for i in range(count)]
    assert all(r["backend"]==("nccl" if device=="cuda" else "gloo") for r in runtime.ready)


def test_stage_local_training_and_live_master(tmp_path, device):
    from chameleon.mixed_precision import MasterAdam
    c = QwenConfig(11,8,2,4,12,2,4,4,str(tmp_path),10,1e-5,sequence_length=4,dropout=.1)
    seq=torch.arange(4)
    items=[dict(tokens=(seq+i)%11,labels=(seq+i+1)%11,loss_mask=(seq!=i%4).float(),position_ids=seq) for i in range(12)]
    write_cache(items,len(items),4,tmp_path)
    stage=QwenStage(c, model_module_order(c),device,torch.bfloat16)
    workers=tuple(WorkerIdentity(f"q-{i}",i,0) for i in range(2))
    t=SymmetricTopology(ClusterState(workers,4), c, (("embedding","blocks.0"),("blocks.1","final_norm","lm_head")))
    optimizer=MasterAdam(stage,1e-5,.01)
    runtime=DistributedRuntime(t,device=device,dtype="bfloat16",artifact_dir=str(tmp_path),capture_state=True,
                               lr=1e-5,weight_decay=.01,behavior="calibrate")
    with runtime:
        assert_workers(runtime,device,2)
        for step in range(3):
            optimizer.zero_grad()
            losses=[]
            for i in range(4*step,4*step+4):
                b=cache_batch(c.cache,(i,),device)
                loss=b.loss(stage(b.inputs,(i,)),c)
                losses.append(loss.item())
                loss.backward()
            actual=runtime.train_step()
            assert abs(actual["loss_global_sum"]-sum(losses))<1e-4
            for report in actual["reports"]:
                profiling = step == 1
                assert ("optimizer_completed_s" in report) == profiling
                for field in ("trace", "communication", "allreduces"):
                    assert report[field]
                    assert all(("start_s" in row) == ("end_s" in row) == profiling for row in report[field])
            grads={name:optimizer.grads[p]/4 for name,p in stage.named_parameters()}
            norm=sum(g.norm().square() for g in grads.values()).sqrt()
            clip=(1/(norm+1e-6)).clamp(max=1)
            for snap in actual["snapshots"]:
                for name,g in snap["gradients"].items():
                    torch.testing.assert_close(g,(grads[name]*clip).cpu(),rtol=2e-5,atol=2e-6)
                    state=snap["optimizer_state"][name]
                    assert state["step"].item()==step+1 and state["master"].dtype==torch.float32
            for name,p in stage.named_parameters():
                optimizer.master[p].grad=grads[name]*clip
            from math import cos,pi
            for group in optimizer.inner.param_groups:
                group["lr"]=1e-6+9e-6*(1+cos(pi*step/10))/2
            optimizer.inner.step()
            with torch.no_grad():
                for p,m in optimizer.master.items():
                    p.copy_(m)
            expected = optimizer.state
            params = dict(stage.named_parameters())
            for snap in actual["snapshots"]:
                for n,record in snap["optimizer_state"].items():
                    for key in ("master","exp_avg","exp_avg_sq"):
                        torch.testing.assert_close(record[key],expected[params[n]][key].cpu(),rtol=2e-5,atol=2e-7)
                    torch.testing.assert_close(snap["parameters"][n],params[n].cpu(),rtol=0,atol=0)
        profiles=runtime.snapshot_profiles()
        assert all(p["steps"][0]["step_id"]==2 for p in profiles)
        assert all(any(t["kind"]=="master" for t in r["tensors"]) for r in runtime.inspect_state())
    assert runtime.audit["clean"]


def _profile_qwen(tmp_path, device, dp, train_iters):
    from chameleon.eval_run import runtime
    from chameleon.eval_profile import compose
    from chameleon.transfer_calibration import run_transfer_calibration
    c=QwenConfig(7,4,2,2,8,1,4,2*dp,str(tmp_path),train_iters,1e-5,sequence_length=3,dropout=0)
    seq=torch.arange(3)
    samples=[dict(tokens=(seq+i)%7,labels=(seq+i+1)%7,loss_mask=torch.ones(3),position_ids=seq)
             for i in range(c.global_batch_size*train_iters)]
    write_cache(samples,len(samples),3,tmp_path)
    layout=dict(dp=dp,pp=2,stage_modules=[("embedding","blocks.0"),("blocks.1","final_norm","lm_head")])
    cal=run_transfer_calibration(device,tensor_bytes=(4,128),warmup=0,iterations=1,bootstrap_rounds=1,
                                 artifact_dir=str(tmp_path/"cal"),external_output=True)
    with runtime(c,layout,tmp_path/"profile",device,None,True) as trainer:
        assert_workers(trainer,device,dp*2)
        for _ in range(2):
            trainer.train_step()
        profile=compose(c,trainer.snapshot_profiles(),cal)
    assert profile["steps"][-1]["step_id"] == 2
    return c, layout, profile


@pytest.mark.parametrize("diagnostic", [None, "validate_state", "force_rerouting"])
def test_atomic_single_failure_before_step_three(tmp_path, diagnostic):
    from chameleon.eval_run import measure, runtime

    c, layout, profile = _profile_qwen(tmp_path, "cpu", dp=2, train_iters=7)
    spec = dict(mode="atomic256", case_id="single_gpu", world_size=4, gbs=c.global_batch_size,
                train_iters=7, faults=[dict(event_id=0, iteration=2, inject_step=3, kill_ranks=[1])],
                contract=dict(steady_window=[[], [5, 6, 7]], seq_length=c.sequence_length))
    result = dict(run_id="cpu-single_gpu", status="incomplete", issues=[], recoveries=[],
                  evidence_identity={"sample_anchors": {}})
    if diagnostic:
        result.update(kind="diagnostic",diagnostic=diagnostic)
    rt = runtime(c, layout, tmp_path/"actual", "cpu", None)
    measure(rt, spec, 1800, profile, 10**9, tmp_path, result)
    assert result["status"] == "ok" and rt.audit["clean"]
    recovery, = rt.recoveries
    assert result["precomputed_single_failures"] == 4 and result["precompute_s"] > 0
    rec, = result["recoveries"]
    assert rec["candidate_cache_hits"] == {"rerouting": True, "dynamic": True}
    assert {c["policy"] for c in rec["candidates"]} == {"dynamic","rerouting"}
    if diagnostic == "force_rerouting":
        assert rec["policy"] == "rerouting" and rec["state_transfer_s"] == 0
    if diagnostic == "validate_state":
        assert rec["validated_survivors"] == 3 and all(t["hashes"] for t in recovery["targets"])
        assert not any(k.endswith("_s") for k in rec)
    else:
        assert recovery["source_hashes"] == [] and all("hashes" not in t for t in recovery["targets"])
        assert "preview_validation_s" not in rec and "live_validation_s" not in rec
        assert rec["recovery_return_s"]+rec["recovery_step_s"] <= rec["wall_s"]
        assert rec["wall_s"] == pytest.approx(sum(rec[k] for k in ("detection_s","decision_s",
            "comm_abort_s","comm_init_s","state_transfer_s","recovery_step_s","unattributed_s")))
    assert recovery["committed_global_step"] == 2 and recovery["generation"] == 1
    assert recovery["killed"][0]["exitcode"] and recovery["source_release_after_all_target_acks"]
    for target in recovery["targets"]:
        assert {p["step"] for p in target["parameter_steps"]} == {2}
        assert {t["kind"] for t in target["tensors"]} == {"parameter", "master", "step", "exp_avg", "exp_avg_sq"}
    assert result["recoveries"][0]["active_ranks"] == [0, 2, 3]
    assert [s["iteration"] for s in result["steps"] if s["recovery"]] == [3]
    assert [s["highwater"] for s in result["steps"]] == [i*c.global_batch_size for i in range(1, 8)]
    assert result["stages"][1]["window_iterations"] == [5, 6, 7]


def test_four_real_kills_from_current_generation(tmp_path, device):
    from chameleon.eval_run import runtime, measure
    from chameleon.eval_data import save
    c, layout, profile = _profile_qwen(tmp_path, device, dp=3, train_iters=18)
    events=[dict(iteration=t,kill_ranks=[r],event_id=i) for i,(t,r) in enumerate(zip((3,7,11,15),(1,2,3,4)))]
    result=dict(run_id="four-kills",status="incomplete",recoveries=[dict(event_id=e["event_id"],iteration=e["iteration"],failed_ranks=e["kill_ranks"]) for e in events])
    rt=runtime(c,layout,tmp_path/"actual",device,None)
    spec = dict(faults=events, gbs=6, mode="smoke", train_iters=18, world_size=6,
                contract={"seq_length": c.sequence_length})
    measure(rt,spec,1800,profile,10**9,tmp_path,result)
    save(tmp_path/"measurements.json",result)
    assert result["resource_audit"]["clean"]
    assert all(r["kills"][0]["exitcode"] for r in result["recoveries"] if "kills" in r)
    placement={r["worker"]["worker_id"]:r["local_device"] for r in result["initial_placement"]}
    for ready in rt.ready:
        assert ready["device"]==placement[ready["worker"].worker_id]
        assert ready["backend"]==("nccl" if device=="cuda" else "gloo")
    assert result["status"]=="ok" and rt.state.generation==4 and rt.state.committed_global_step==18
    assert all(r["cache"]["hits"] and r["rollback_steps"]==0 for r in result["recoveries"])



@pytest.mark.parametrize("bad_digest,killed",[(False,[1]),(False,[0,1]),(True,[1])])
def test_only_missing_live_state_is_recorded_as_abort(tmp_path,device,monkeypatch,bad_digest,killed):
    from chameleon.contracts import UnrecoverableStateError
    from chameleon.eval_run import runtime,measure
    c=QwenConfig(7,4,2,2,8,1,4,2,str(tmp_path),4,1e-5,sequence_length=3,dropout=0)
    seq=torch.arange(3)
    write_cache([dict(tokens=seq,labels=seq+1,loss_mask=torch.ones(3),position_ids=seq)]*8,8,3,tmp_path)
    layout=dict(dp=1,pp=2,stage_modules=[("embedding","blocks.0"),("blocks.1","final_norm","lm_head")])
    rt=runtime(c,layout,tmp_path/"actual",device,None)
    result=dict(run_id="abort-check",status="incomplete",recoveries=[])
    spec=dict(faults=[dict(iteration=3,kill_ranks=killed,event_id=0)],gbs=2,mode="smoke",train_iters=4,
              world_size=2,contract={"seq_length": c.sequence_length})
    if bad_digest:
        def corrupt(_):
            raise UnrecoverableStateError("invalid survivor digest")
        monkeypatch.setattr(rt,"recovery_state",corrupt)
        with pytest.raises(UnrecoverableStateError,match="invalid survivor digest"):
            measure(rt,spec,1800,{"identity":{}},10**9,tmp_path,result)
        assert result["status"]!="aborted" and "aborted" not in result["recoveries"][0]
    else:
        measure(rt,spec,1800,{"identity":{}},10**9,tmp_path,result)
        assert result["status"]=="aborted"
        reason="no surviving workers" if len(killed)==2 else "lm_head"
        assert reason in result["recoveries"][0]["reason"]
    assert rt.audit["clean"] and result["progress_highwater"]==3
