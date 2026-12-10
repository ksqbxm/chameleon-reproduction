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
    for world in (128,64):
        out=root/f"soft{world}"
        call("generate","--world-size",world,"--method","soft","--output-dir",out)
        manifest=out/"manifest.json"
        matrix=generate(manifest,world,None,root/f"chameleon{world}",True)
        assert len(matrix["matrix"])==63
        if world==64:
            continue
        refs=[read(p) for p in read(manifest)["runs"]]
        def case(name,repeat):
            return next(r for r in refs if (r["case_id"],r["repeat_id"],r["model_name"])==(name,repeat,"14b"))
        attempts,comparison=[],[]
        for repeat in range(3):
            s=case("single_gpu",repeat)
            evidence=dict(test_fixture=True,runtime={"device_name":"synthetic fixture"},input_sha256={"fixture.bin":"a"*64},
                          effective_model={"num_layers":"40"},sample_anchors={"0":"b"*64})
            base=dict(schema_version=s["schema_version"],status="ok",contract=s["contract"],evidence_identity=evidence,
                      checkpoint_interval=1,stages=[dict(t_s=2.,effective_tokens_per_sample=100)]*2,
                      recoveries=[dict(event_id=0,iteration=30,failed_ranks=[13],active_ranks=[r for r in range(world) if r!=13],wall_s=6,net_s=4,rollback_s=0,recovery_credit_steps=1)],
                      **{k:s[k] for k in ("model_name","case_id","repeat_id","world_size","mode","config_id")})
            save(Path(s["output_dir"])/"measurements"/"measurements.json",dict(base,method="soft",
                 parallel_identity=dict(tp=4,pp=4,dp=8,recompute=False)))
            item=dict(base,method="chameleon",parallel_identity=dict(tp=1,pp=16,dp=8,recompute=False),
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
                            recoveries=[dict(event_id=0,iteration=30,failed_ranks=[13],active_ranks=[],aborted=True)]))
        superseded=root/"lower-pp-oom.json"
        save(superseded,dict(read(comparison[1]),parallel_identity=dict(tp=1,pp=8,dp=16,recompute=False),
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
        save(group,dict(attempts=attempts,comparison=comparison))
        assert eval_cli(args)==0
        coverage=read(out/"coverage"/"chameleon-coverage.json")
        assert len(coverage)==6 and coverage[0]["status"]=="oom" and not coverage[0]["comparison"]
        assert all(read(p)["layout_id"]!="fixture-lower-pp" for p in (out/"imports").glob("*.json"))
        rows=read(out/"simulation"/"results.json")["rows"]
        rows=[r for r in rows if r["method"]=="chameleon" and r["accounting"]=="with_checkpoint_saves"]
        good=[r for r in rows if r["status"]=="ok" and r["interval_s"]==1800]
        assert len(good)==3 and all(r["samples_per_s"]==898*128/1800 for r in good)
        assert all(r["effective_tokens_per_s"]==898*128*100/1800 for r in good)
        assert any(r["status"]=="oom" and r["samples_per_s"] is None for r in rows)
        assert any(r["status"]=="aborted" and r["samples_per_s"]==0 for r in rows)
        assert any(r["status"]=="missing_D_measurement" for r in rows)
        assert list((out/"figures").glob("*.png")) and list((out/"figures").glob("*.pdf"))
    print("64/128 matrices and SOFT import, simulation, report fixtures passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soft-root",required=True,type=Path)
    with tempfile.TemporaryDirectory() as scratch:
        check(p.parse_args().soft_root,Path(scratch))
