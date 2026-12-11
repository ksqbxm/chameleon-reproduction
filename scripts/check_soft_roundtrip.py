"""Exercise the installed SOFT importer, simulator and figure writer using labelled fixtures."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from chameleon.eval_cli import main as eval_cli
from chameleon.eval_config import generate
from chameleon.eval_data import read,save


def check(soft,root):
    tool=soft/"experiments"/"e2e_eval"/"eval.py"
    def call(*args,valid=True):
        p=subprocess.run([sys.executable,str(tool),*map(str,args)],capture_output=True,text=True,encoding="utf8")
        if (p.returncode==0)!=valid:
            raise AssertionError(p.stdout+p.stderr)
    for world in (64,128,256):
        out=root/f"soft{world}"
        call("generate","--mode","formal","--repeats",3,"--world-size",world,"--method","soft","--output-dir",out)
        manifest=out/"manifest.json"
        matrix=generate(manifest,world,None,root/f"chameleon{world}",True)
        assert len(matrix["matrix"])==63
        # A foreign run must not silently disappear from a formal comparison.
        mixed=read(manifest)
        foreign=root/"foreign.json"
        save(foreign,dict(read(mixed["runs"][0]),world_size=32))
        save(root/"mixed.json",dict(mixed,runs=[*mixed["runs"],str(foreign)]))
        try:
            generate(root/"mixed.json",world,None,root/"mixed-out",True)
        except ValueError as error:
            assert "world size" in str(error)
        else:
            raise AssertionError("accepted a mixed-world manifest")
        # A login node only needs the standard library to export a blocked probe.
        probe_run = root / f"blocked{world}"
        row = matrix["matrix"][0]
        cfg = root / "matrix.json"
        cfg.write_text(json.dumps(matrix), encoding="utf-8")
        save(probe_run / "preflight/result.json", {"status": "blocked", "issues": ["n4 HCU 3: VRAM%=0% HCU%=63.8%"]})
        subprocess.run([sys.executable, "-S", str(Path(__file__).resolve().parents[1] / "src/chameleon/eval_record.py"),
                        str(cfg), row["run_id"], str(probe_run)], check=True)
        blocked = probe_run / "measurements/measurements.json"
        assert read(blocked)["status"] == "blocked" and "HCU 3" in read(blocked)["issues"][0]
        refs=[read(p) for p in read(manifest)["runs"]]
        def case(name,repeat):
            return next(r for r in refs if (r["case_id"],r["repeat_id"],r["model_name"])==(name,repeat,"14b"))
        attempts,comparison=[],[]
        for repeat in range(3):
            s=case("single_gpu",repeat)
            evidence=dict(test_fixture=True,runtime={"device_name":"synthetic fixture"},input_sha256={"fixture.bin":"a"*64},
                          effective_model={"num_layers":"40"},sample_anchors={"0":"b"*64})
            base=dict(schema_version=s["schema_version"],status="ok",contract=s["contract"],evidence_identity=evidence,
                      checkpoint_interval=1,progress_highwater=12,
                      steps=[dict(iteration=i,compute_s=None if i==7 else 2.,commit_interval_s=6. if i==7 else 2.)
                             for i in range(1,13)],
                      stages=[dict(t_s=2.,effective_tokens_per_sample=100,initial_gpus=world,alive_gpus=world-i,
                                   gpu_retention_ratio=1.,active_fraction_of_initial=(world-i)/world,
                                   active_gpus=world-i,gbs=s["gbs"],gbs_consistent=True,valid_steps=6-i,window_iterations=ids)
                              for i,ids in enumerate(([3,4,5,6],[10,11,12]))],
                      recoveries=[dict(event_id=0,iteration=6,failed_ranks=[13],active_ranks=[r for r in range(world) if r!=13],wall_s=6,net_s=4,rollback_s=0,recovery_credit_steps=1)],
                      **{k:s[k] for k in ("model_name","case_id","repeat_id","world_size","mode","config_id")})
            save(Path(s["output_dir"])/"measurements"/"measurements.json",dict(base,method="soft",
                 parallel_identity=dict(tp=s["model"]["tp"],pp=s["model"]["pp"],dp=s["gbs"]//16,recompute=True)))
            item=dict(base,method="chameleon",parallel_identity=dict(tp=1,pp=16,dp=world//16,recompute=True),
                      applicable_intervals_s=[1800],run_id=f"fixture-r{repeat}",layout_id="fixture-layout",config_id="fixture-layout")
            inp=root/"fixture.json"
            def include(payload):
                path=root/f"selected-{len(comparison)}.json"
                save(path,payload)
                attempts.append(str(path))
                comparison.append(str(path))
            include(item)
            def submit(payload,valid=True):
                save(inp,payload)
                call("import-measurements","--manifest",manifest,"--input",inp,valid=valid)
            submit(item)
            submit(item)
            for key in ("input_sha256","effective_model","sample_anchors"):
                submit(dict(item,evidence_identity={k:v for k,v in evidence.items() if k!=key}),False)
            submit(dict(item,evidence_identity=dict(evidence,sample_anchors={"0":"c"*64})),False)
            submit(dict(item,contract=dict(s["contract"],fault_trace_hash="wrong")),False)
            submit(dict(item,stages=[dict(t_s=9),dict(t_s=9)]),False)
            submit(dict(item,recoveries=[dict(item["recoveries"][0],active_ranks=[13])]),False)
            submit(dict(item,recoveries=[dict(item["recoveries"][0],iteration=29)]),False)
            if not repeat:
                include(dict(item,applicable_intervals_s=[600],status="oom",stages=[],
                       error_evidence=dict(device="fixture",stage="recovery",log="fixture.log")))
                include(dict(item,applicable_intervals_s=[3600],status="aborted",stages=item["stages"][:1],
                            progress_highwater=6,steps=item["steps"][:6],
                            recoveries=[dict(event_id=0,iteration=6,failed_ranks=[13],active_ranks=[],aborted=True)]))
        superseded=root/"lower-pp-oom.json"
        save(superseded,dict(read(comparison[1]),parallel_identity=dict(tp=1,pp=8,dp=world//8,recompute=True),
                             layout_id="fixture-lower-pp",config_id="fixture-lower-pp"))
        attempts.insert(0,str(superseded))
        group=root/"group.json"
        args=["eval-report","--soft-root",str(soft),"--manifest",str(manifest),"--groups",str(group)]
        # Hardware equality must also be checked when SOFT is measured after Chameleon.
        bad=root/"different-runtime.json"
        m=read(comparison[0])
        save(bad,dict(m,evidence_identity=dict(m["evidence_identity"],runtime={"device_name":"different fixture"})))
        save(group,dict(attempts=[str(bad)],comparison=[str(bad)]))
        try:
            eval_cli(args)
        except ValueError as error:
            assert "runtime evidence differs" in str(error)
        else:
            raise AssertionError("accepted a different compute device")
        attempts.append(str(blocked))
        comparison.append(str(blocked))
        save(group,dict(attempts=attempts,comparison=comparison))
        assert eval_cli(args)==0
        coverage=read(out/"coverage"/"chameleon-coverage.json")
        assert coverage[-1]["status"] == "blocked" and coverage[-1]["comparison"]
        assert len(coverage)==7 and coverage[0]["status"]=="oom" and not coverage[0]["comparison"]
        assert all(read(p)["layout_id"]!="fixture-lower-pp" for p in (out/"imports").glob("*.json"))
        rows=read(out/"simulation"/"results.json")["rows"]
        rows=[r for r in rows if r["method"]=="chameleon" and r["accounting"]=="with_checkpoint_saves"]
        good=[r for r in rows if r["status"]=="ok" and r["interval_s"]==1800]
        assert len(good)==3 and all(r["samples_per_s"]==898*s["gbs"]/1800 for r in good)
        assert all(r["effective_tokens_per_s"]==898*s["gbs"]*100/1800 for r in good)
        assert any(r["status"]=="oom" and r["samples_per_s"] is None for r in rows)
        assert any(r["status"]=="aborted" and r["samples_per_s"]==0 for r in rows)
        assert any(r["status"]=="missing_D_measurement" for r in rows)
        assert list((out/"figures").glob("*.png")) and list((out/"figures").glob("*.pdf"))
    print("64/128/256 matrices and SOFT import, simulation, report fixtures passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soft-root",required=True,type=Path)
    with tempfile.TemporaryDirectory() as scratch:
        check(p.parse_args().soft_root,Path(scratch))
