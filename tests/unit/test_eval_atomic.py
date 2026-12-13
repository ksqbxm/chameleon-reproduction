"""Atomic256 CPU contracts. All observations and scheduler responses here are fixtures."""
from contextlib import nullcontext
from pathlib import Path
import json
import os
import runpy
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from chameleon import eval_data, eval_run
from chameleon.contracts import WorkerIdentity, stable_hash
from chameleon.eval_config import ATOMIC, generate, reference_config, workload_contract
from chameleon.eval_io import read, save
from chameleon.eval_record import measurement_header

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


@pytest.fixture
def suite(tmp_path, monkeypatch):
    source = reference_config()
    if not source.exists():
        pytest.skip("requires the adjacent SOFT atomic256 checkout or SOFT_REPO")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(source.parent))
    manifest = runpy.run_path(str(source))["generate"](tmp_path/"soft", 256, 1, ATOMIC, methods=("soft",))
    cfg = generate(manifest, 256, None, tmp_path/"chameleon")
    return manifest, cfg


def test_atomic_matrix_and_cache_groups(suite):
    manifest, cfg = suite
    specs = [read(row["reference_spec"]) for row in cfg["matrix"]]
    assert len(specs) == 10 and {r["D"] for r in cfg["matrix"]} == {1800}
    assert (specs[0]["model_name"], specs[0]["case_id"]) == ("14b","single_gpu")
    for s in specs:
        assert s["recompute"] == (s["model_name"] != "8b")
        assert s["gbs"] == {"8b":256, "14b":128, "32b":64}[s["model_name"]]
        assert s["train_iters"] == {"continuous4":18, "no_fault":5}.get(s["case_id"], 7)
        assert s["contract"]["lr_decay_iters"] == s["contract"]["dataset_iters"] == 18
    assert len({stable_hash(workload_contract(s)) for s in specs}) == 3
    trace = next(s["faults"] for s in specs if s["case_id"] == "continuous4")
    assert [(e["inject_step"], e["kill_ranks"]) for e in trace] == [(3,[22]),(7,[39]),(11,[64]),(15,[101])]
    truncated = read(manifest)
    truncated["runs"].pop()
    save(manifest, truncated)
    with pytest.raises(ValueError, match="incomplete atomic"):
        generate(manifest, 256, None, manifest.parent/"incomplete", dry=True)


@pytest.mark.parametrize("count", [4, 8, 16, 32])
def test_atomic_allocation_and_idle_order(suite, tmp_path, monkeypatch, count):
    driver = runpy.run_path(str(SCRIPTS/"atomic_launch.py"))
    table = "999 31 short\n888 32 enough\n97 40 equal\n102 40 chosen"
    hosts = ["a12r1n09", *(f"node{i:02}" for i in range(39))]
    def query(argv, **kw):
        if argv[0] == "squeue":
            assert "-u" in argv and argv[argv.index("-t")+1] == "RUNNING"
            return table
        assert argv == ["scontrol", "show", "hostnames", "chosen"]
        return "\n".join(reversed(hosts))
    def probe(argv, **kw):
        assert argv == ["srun","--overlap","--jobid=102","-w","chosen","-N","40",
                        "--ntasks-per-node=1","python3","/public/home/qianyj1/harry/lxh/e2e_runs/check_idle.py"]
        return NS(returncode=0, stdout="\n".join(n + (" BUSY" if n=="node01" else " TRUE_IDLE")
                                                  for n in reversed(hosts)), stderr="")
    monkeypatch.setattr(subprocess, "check_output", query)
    monkeypatch.setattr(subprocess, "run", probe)
    driver["select"](tmp_path,count,False)
    result = read(tmp_path/"preflight/result.json")
    assert result["job"] == "102" and result["nodes"] == [hosts[1], *hosts[3:count+2]]
    from preflight import allocation, idle_nodes
    assert allocation(f"3 {count} exact", count) == ("3",count,"exact")
    with pytest.raises(ValueError, match="eligible idle nodes"):
        idle_nodes("\n".join(f"{n} BUSY" for n in hosts), hosts, count)
    table = f"999 {count-1} short"
    with pytest.raises(ValueError, match="no eligible"):
        driver["select"](tmp_path,count,False)
    assert read(tmp_path/"preflight/result.json")["status"] == "blocked"


def test_shared_export_and_resihp_reader(suite, tmp_path, monkeypatch):
    """Stub the unavailable Megatron backend, run the actual exporter and both readers."""
    manifest, cfg = suite
    resihp = ROOT.parent/"resihp-reproduction"
    if not resihp.is_dir():
        pytest.skip("requires the adjacent ResiHP checkout")
    monkeypatch.syspath_prepend(str(resihp))
    from resihp.eval import effective_model, prepare, topology
    from resihp.sample_cache import Samples, witness
    row = next(r for r in cfg["matrix"] if "32b-no_fault" in r["run_id"])
    s = read(row["reference_spec"])
    m = s["model"]
    q = NS(num_layers=m["layers"], model_dim=m["hidden"], ffn=m["ffn"], num_heads=m["heads"],
           groups=8, kv=128, vocab=1024, rms_eps=1e-6, dropout=.1, batch_size=s["gbs"],
           seed=s["seed"], recompute=True)
    em = effective_model(q, False)
    args = NS(**{k:{"None":None,"True":True,"False":False,"torch.float32":torch.float32}.get(v,v)
                 for k,v in em.items()})
    args.__dict__.update(seed=s["seed"], optimizer="adam", lr=1e-5, min_lr=1e-6, lr_decay_style="cosine",
                         lr_warmup_iters=0, lr_decay_iters=18, adam_beta1=.9, adam_beta2=.999, adam_eps=1e-8,
                         weight_decay=.01, clip_grad=1., init_method_std=.02, use_distributed_optimizer=False,
                         seq_length=2048, split="98,1,1", calculate_per_token_loss=False)
    dsrow = dict(tokens=np.full(2048,2,np.int16), labels=np.full(2048,3,np.int16),
                 position_ids=np.arange(2048,dtype=np.int16), loss_mask=np.ones(2048,np.float32))
    count = 18*s["gbs"]
    def builder(cls, sizes, leader, config):
        assert sizes == [count,0,0] and leader()
        return NS(build=lambda:([dsrow]*count,None,None))
    native = dict(parse_and_validate_args=lambda **kw:args, GPTDataset=object,
                  core_gpt_dataset_config_from_args=lambda a:a, BlendedMegatronDatasetBuilder=builder)
    run_path = runpy.run_path
    monkeypatch.setattr(runpy, "run_path", lambda p, **kw:native if Path(p).name=="pretrain_gpt_nu.py" else run_path(p,**kw))
    sources = {name:"a"*64 for name in ("alpaca_text_document.bin","alpaca_text_document.idx","tokenizer.json")}
    monkeypatch.setitem(sys.modules,"entrypoint",NS(fingerprint_inputs=lambda:sources))
    monkeypatch.setattr(sys,"path",list(sys.path))
    monkeypatch.setattr(sys,"argv",list(sys.argv))
    for key in (*s["env"],"RANK","LOCAL_RANK","WORLD_SIZE"):
        monkeypatch.setenv(key,"")
    out = tmp_path/"shared"/"32b"
    eval_data.export_reference(row["reference_spec"],reference_config().parents[2],out)
    evidence = read(out/"cache.json")["evidence_identity"]
    actual_argv = read(out/"cache.json")["generator_argv"]
    assert actual_argv[actual_argv.index("--eval-interval")+1] == "100000"
    assert actual_argv[actual_argv.index("--eval-iters")+1] == "0"
    assert eval_data.verify_cache(out) == eval_data.file_hash(out/"cache.json")
    for r in cfg["matrix"]:
        spec = read(r["reference_spec"])
        if spec["model_name"] != "32b":
            continue
        c, identity, _ = eval_run.load_workload(spec,out)
        assert c.lr_decay_iters == 18 and c.train_iters == spec["train_iters"]
        other = Samples(NS(cache=str(out/"samples.json"),seq=2048,seed=c.seed,iterations=c.train_iters,
                           batch_size=c.global_batch_size,vocab=c.vocab_size),verify=True)
        assert {str(i):witness(other.arrays,i)[2] for i in range(8)} == identity["sample_anchors"]
        torch.testing.assert_close(other.batch(0)["tokens"].long(),eval_data.cache_batch(
            str(out),list(range(c.global_batch_size)),"cpu").inputs)
        effective = read(out/"effective.json")
        assert effective["sample_arrays_sha256"] == {k:v["sha256"] for k,v in other.manifest["arrays"].items()}
        assert effective["lr_decay_iters"] == 18 and effective["main_params_dtype"] == "fp32"
        assert identity == evidence and identity["input_sha256"] == other.manifest["input_sha256"]
        save(Path(spec["output_dir"])/"evidence.json",dict(input_sha256=sources,effective_model=em))
        run = tmp_path/r["run_id"]
        save(run/"configs/soft-spec.json",spec)
        save(run/"manifest.json",dict(reference_hash=stable_hash(spec),reference_dir=spec["output_dir"],
             cache=str(out/"samples.json"),effective=str(out/"effective.json"),parallel_identity=topology(spec)))
        peer_config, _, _, peer_identity = prepare(run,False)
        assert peer_config.lr_decay_iters == c.lr_decay_iters and peer_identity == identity
    ids = np.load(out/"sample_ids.npy")
    np.testing.assert_array_equal(ids,np.arange(count))
    with (out/"sample_ids.npy").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="sample_ids"):
        eval_data.verify_cache(out)


class FixtureRuntime:
    """Supply committed CPU test observations to the production measurement writer."""
    def __init__(self, spec):
        self.batch = spec["gbs"]
        self.step = 0
        world = spec["world_size"]
        workers = tuple(WorkerIdentity(f"fixture-{r}",r,0) for r in range(world))
        self.state = NS(workers=workers,generation=0)
        self.topology = NS(ranks=workers, dp_size=world//16, location=lambda r:divmod(r,16),
                           config=NS(num_layers=40,per_token=False))
        self.processes = [NS(pid=r+1, kill=lambda:None, join=lambda t:None, is_alive=lambda:False,
                             exitcode=-9) for r in range(world)]
        self.ready = [{"device":r%8} for r in range(world)]
        self.audit = {"clean":True}

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        pass

    def train_step(self):
        ids = list(range(self.step*self.batch,(self.step+1)*self.batch))
        self.step += 1
        return dict(sample_ids=ids,global_sample_count=self.batch,loss_global_mean=1./self.step,
                    reports=[dict(consumed_samples=[[i,2047,f"{i:064x}"] for i in ids],
                                  peak_allocated_bytes=1024,peak_reserved_bytes=2048)])

    def recovery_state(self,failure):
        return NS(recovery_id="cpu-fixture")

    def preview_recovery_state(self,failure):
        return self.recovery_state(failure), []

    def recover(self,failure,decision):
        keep = [w for w in self.state.workers if w.worker_id not in failure.failed_worker_ids]
        self.processes = [self.processes[w.rank] for w in keep]
        self.state.generation += 1
        self.state.workers = [WorkerIdentity(w.worker_id,i,self.state.generation) for i,w in enumerate(keep)]
        return dict(staged=[dict(peak_allocated_bytes=4096,peak_reserved_bytes=8192)],
                    state_sources=["fixture"],actual_topology={"fixture":True})


def test_native_writer_roundtrips_all_ten_atomic_records(suite,tmp_path,monkeypatch):
    manifest, cfg = suite
    from eval import main as soft_cli
    decision = NS(plan=NS(policy="fixture"),derivation={"candidates":[]})
    monkeypatch.setattr(eval_run,"DecisionCenter",lambda *a,**kw:NS(precompute_dynamic=lambda *a,**kw:[]))
    monkeypatch.setattr(eval_run,"select_in_window",lambda *a:decision)
    evidence = dict(input_sha256={"fixture":"synthetic"},effective_model={"fixture":"synthetic"},
                    sample_anchors={str(i):f"{i:064x}" for i in range(8)},runtime={"fixture":True})
    by_model = {}
    for row in cfg["matrix"]:
        s = read(row["reference_spec"])
        out = tmp_path/row["run_id"]
        m = measurement_header(s,row,out)
        parallel = dict(tp=1,pp=16,dp=16,recompute=s["recompute"])
        m.update(evidence_identity=evidence, test_fixture=True, parallel_identity=parallel,
                 config_id=stable_hash(parallel), layout_id=stable_hash(parallel))
        eval_run.measure(FixtureRuntime(s),s,1800,{"identity":"fixture"},1,out,m)
        assert m["status"] == "ok" and len(m["steps"]) == s["train_iters"]
        assert m["policy_interval_s"] == 1800 and m["applicable_intervals_s"] == [600,1800,3600,7200,30960,78480]
        if s["case_id"] == "single_gpu":
            assert m["continuous_policy"] == {"rule":"all_survivors"}
        assert [step["iteration"] for step in m["steps"] if step["compute_s"] is None] == m["fault_steps"]
        assert [stage["window_iterations"] for stage in m["stages"]] == s["contract"]["steady_window"]
        assert [r["recovery_peak_bytes"] for r in m["recoveries"]] == [4096]*len(s["faults"])
        m["lifecycle"] = dict(init_s=.5,teardown_s=.25,source="synthetic CPU fixture")
        ref = dict(m,method="soft",config_id=s["config_id"],parallel_identity={
                   "tp":s["model"]["tp"],"pp":s["model"]["pp"],
                   "dp":256//(s["model"]["tp"]*s["model"]["pp"])})
        ref.pop("applicable_intervals_s")
        save(Path(s["output_dir"])/"measurements/measurements.json",ref)
        path = out/"measurements/measurements.json"
        save(path,m)
        by_model.setdefault(s["model_name"],[]).append(path)
    pair = runpy.run_path(str(SCRIPTS/"run_eval_matrix.py"))["pair_ettr"]
    for paths in by_model.values():
        pair(paths)
        for path in paths:
            m = read(path)
            assert m["ettr"] == pytest.approx(m["progress_highwater"]*m["t_iter_0_s"]/m["ettr_window_s"])
            soft_cli(["import-measurements","--manifest",str(manifest),"--input",str(path)])
    assert len(list((manifest.parent/"imports").glob("*.json"))) == 10
    bad = read(by_model["14b"][0])
    for key,value in (("fault_steps",[4]),("stages",[dict(bad["stages"][0],window_iterations=[1,2]),bad["stages"][1]])):
        path = tmp_path/"invalid.json"
        save(path,dict(bad,**{key:value}))
        with pytest.raises(ValueError):
            soft_cli(["import-measurements","--manifest",str(manifest),"--input",str(path)])


@pytest.mark.parametrize("exit_code,expected", [(0,"ok"),(17,"failed")])
def test_supervisor_accounts_for_node_exit(tmp_path,exit_code,expected):
    supervisor = runpy.run_path(str(SCRIPTS/"atomic_launch.py"))["supervise"]
    pending = tmp_path/"measurements/pending.json"
    child = """
import pathlib, sys, time
p=pathlib.Path(sys.argv[1])
assert (p/'measurements').is_dir()
(p/'train-ready.json').touch()
time.sleep(.1)
(p/'terminal-commit.json').touch()
time.sleep(.15)
(p/'measurements/pending.json').write_text('{"status":"ok","issues":[]}')
sys.exit(int(sys.argv[2]))
"""
    assert supervisor(tmp_path,[sys.executable,"-c",child,str(tmp_path),str(exit_code)],None,None) == exit_code
    m = read(pending.with_name("measurements.json"))
    assert m["status"] == expected and not pending.exists()
    assert m["lifecycle"]["init_s"] >= 0 and m["lifecycle"]["teardown_s"] > 0


def test_terminal_commit_is_synced_before_publication(tmp_path, monkeypatch):
    marker = tmp_path/"terminal-commit.json"
    synced = []
    fsync = os.fsync
    def check_sync(fd):
        if marker.exists():
            import stat
            assert stat.S_ISDIR(os.fstat(fd).st_mode)
            return fsync(fd)
        assert not marker.exists()
        assert os.fstat(fd).st_size > 0
        synced.append(read(marker.with_suffix(".tmp")))
        fsync(fd)
    monkeypatch.setattr(os, "fsync", check_sync)
    spec = dict(mode=ATOMIC, world_size=32, gbs=1, case_id="no_fault", train_iters=1, faults=[],
                contract=dict(steady_window=[[1]], seq_length=2048))
    result = dict(run_id="local", status="blocked", issues=[], recoveries=[])
    eval_run.measure(FixtureRuntime(spec), spec, 1800, {}, 1, tmp_path, result)
    assert synced == [read(marker)] == [{"iteration": 1}]


@pytest.mark.parametrize("visible", [True, False], ids=["delayed-marker", "missing-marker"])
def test_supervisor_terminal_visibility_grace(tmp_path, monkeypatch, visible):
    supervisor = runpy.run_path(str(SCRIPTS/"atomic_launch.py"))["supervise"]
    terminal = tmp_path/"terminal-commit.json"
    pending = tmp_path/"measurements/pending.json"
    epoch = 1_700_000_000
    clock = NS(now=0.)
    def launch(argv, *, stdin):
        assert stdin==subprocess.DEVNULL
        (tmp_path/"train-ready.json").touch()
        save(pending, {"status": "ok", "issues": []})
        return nullcontext(NS(poll=lambda: 0 if clock.now >= 1 else None))
    def sleep(seconds):
        clock.now += seconds
        assert clock.now <= 3.000001  # Exit at 1s, grace ends at 3s.
        if visible and clock.now >= 1.2 and not terminal.exists():
            terminal.touch()
            os.utime(terminal, (epoch + .75, epoch + .75))
    monkeypatch.setitem(supervisor.__globals__, "subprocess", NS(Popen=launch,DEVNULL=subprocess.DEVNULL))
    monkeypatch.setitem(supervisor.__globals__, "time",
                        NS(monotonic=lambda: clock.now, time=lambda: epoch + clock.now, sleep=sleep))
    rc = supervisor(tmp_path, ["local"], None, None)
    record = read(pending.with_name("measurements.json"))
    if visible:
        assert rc == 0 and record["status"] == "ok"
        assert record["lifecycle"]["teardown_s"] == pytest.approx(.25)
    else:
        assert clock.now == pytest.approx(3.)
        assert rc != 0 and record["status"] == "failed"
        assert record["lifecycle"]["teardown_s"] is None


def test_local_matrix_dry_run_never_calls_cluster_tools(suite,tmp_path):
    _, cfg = suite
    tripwire = tmp_path/"called"
    for name in ("squeue","scontrol","srun","scancel","ssh","docker","hy-smi"):
        command = tmp_path/name
        command.write_text('#!/usr/bin/env bash\necho "$0" >> "$TRIPWIRE"\nexit 97\n',newline="\n")
        command.chmod(0o755)
    config = Path(cfg["output_dir"])/"config.json"
    env = dict(os.environ,PATH=str(tmp_path)+os.pathsep+os.environ["PATH"],TRIPWIRE=tripwire.as_posix(),
               PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",PYTHON=Path(sys.executable).as_posix())
    p = subprocess.run([sys.executable,"-S",str(SCRIPTS/"run_eval_matrix.py"),"dry-run","--config",str(config),
                        "--cache-root",str(tmp_path/"cache"),"--soft-root",str(reference_config().parents[2])],
                       capture_output=True,env=env,encoding="utf-8",timeout=120)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    cases = [json.loads(line) for line in lines if line.startswith("{")]
    assert len(cases) == 10 and "14b-single_gpu" in cases[0]["run_id"]
    exports = [line for line in lines if "eval-export-contract" in line]
    training = [line for line in lines if " supervise " in line]
    assert len(exports) == 3 and len(training) == 10
    assert all(any("/256g/"+model in line for line in exports) for model in ("8b","14b","32b"))
    for line in exports+training:
        for expected in ("run_owned_container.sh","--overlap","--rm","--init","RCCL_DELAY_UNLINK_SHM=1",
                         "NCCL_PXN_DISABLE=0","RCCL_PXN_GPU_BALANCE=1","TORCHINDUCTOR_CACHE_DIR=/tmp",
                         "TRITON_CACHE_DIR=/tmp","-ubuntu22.04-dtk2610-"):
            assert expected in line
    assert not tripwire.exists() and not (tmp_path/"cache").exists()
    assert set(config.parent.iterdir()) == {config}


def test_failure_before_controller_publication(suite,tmp_path):
    _, cfg = suite
    row = cfg["matrix"][0]
    run = tmp_path/"startup-failure"
    supervise = runpy.run_path(str(SCRIPTS/"atomic_launch.py"))["supervise"]
    assert supervise(run,[sys.executable,"-c","raise SystemExit(19)"],
                     Path(cfg["output_dir"])/"config.json",row["run_id"]) == 19
    m = read(run/"measurements/measurements.json")
    assert m["status"] == "failed" and m["steps"] == [] and m["lifecycle"]["init_s"] is None


def test_worker_cache_is_local_before_spawn(monkeypatch):
    from chameleon import cluster
    seen = []
    keys = ("TRITON_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR")
    def record():
        seen.append(tuple(os.environ[key] for key in keys))
    monkeypatch.setenv("CHAMELEON_EVAL_MODE",ATOMIC)
    for key in keys:
        monkeypatch.setenv(key,"/tmp/controller")
    context = NS(Pipe=lambda:(None,NS(close=lambda:None)),Process=lambda **kw:NS(pid=123,start=record))
    monkeypatch.setattr(cluster.mp,"get_context",lambda method:context)
    args = dict.fromkeys("topology device_kind backend dtype_name store_spec timeout_s origin lr weight_decay behavior directory capture_state".split())
    cluster.NodeAgent("localhost",1,b"fixture").spawn(dict(args=args,ranks=[8,9],device_indices=[0,1]))
    assert seen == [(f"/tmp/chameleon/rank-{r}/triton",f"/tmp/chameleon/rank-{r}/inductor") for r in (8,9)]
    assert all(os.environ[key] == "/tmp/controller" for key in keys)
