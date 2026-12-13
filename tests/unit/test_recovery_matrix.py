from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from chameleon.eval_config import LOCAL
from chameleon.eval_io import KEYS, file_hash, read, save

SHA = "a"*40


@pytest.fixture
def matrix(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    import recovery_matrix
    monkeypatch.setattr(recovery_matrix, "RUNS", tmp_path)
    monkeypatch.setattr(recovery_matrix.shutil, "disk_usage", lambda _: SimpleNamespace(free=201<<30))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(subprocess, "check_output",
                        lambda cmd, **kw: "21 8 n[1-8]" if cmd[0]=="squeue" else SHA if "HEAD" in cmd else "")
    return recovery_matrix


def cache(base, world):
    path = base/f"ws4-20261211-v2/shared_cache/{world}g/8b"
    path.mkdir(parents=True)
    for key in (*KEYS, "sample_ids"):
        (path/f"{key}.npy").write_bytes(b"fixture")
    for name in ("samples.json", "effective.json"):
        save(path/name, {})
    save(path/"cache.json", dict(reference_contract=read(LOCAL/f"{world}g/single_gpu.json")["contract"],
         files={key:file_hash(path/f"{key}.npy") for key in (*KEYS,"sample_ids")},
         metadata_sha256={name:file_hash(path/name) for name in ("samples.json","effective.json")}))
    return path


def test_refuse_wrong_commit_or_dirty_tree(matrix, monkeypatch):
    for wrong in (SHA[:8], "b"*40):
        with pytest.raises(ValueError, match="40-character"):
            matrix.check_checkout(wrong)
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw: SHA if "HEAD" in cmd else "?? file")
    with pytest.raises(ValueError, match="clean"):
        matrix.check_checkout(SHA)


def test_handoff_dry_run_checks_both_caches_and_only_three_cases(matrix, tmp_path, capfd):
    args = ["dry-run","--expected-commit",SHA]
    cache(tmp_path,32)
    with pytest.raises(FileNotFoundError, match="cache.json"):
        matrix.main(args)
    directory = cache(tmp_path,64)
    matrix.main(args)
    text = capfd.readouterr().out
    assert text.count(" supervise ") == 3 and "--debug-force-rerouting" not in text
    assert "eval-export-contract" not in text and "SOFT_REPO" not in text
    assert text.count("TORCH_COMPILE_DISABLE=1") == 3
    base, = tmp_path.glob("chameleon-dry-run-*")
    assert read(base/"64g/config.json")["cache_manifest_sha256"] == file_hash(directory/"cache.json")
    (directory/"sample_ids.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sample_ids cache file hash"):
        matrix.main(args)
    assert len(list(tmp_path.glob("chameleon-*"))) == 1


def test_diagnostic_separate_and_conditional(matrix, tmp_path, monkeypatch):
    from test_recovery_report import fixture
    folder = tmp_path/"chameleon-run-formal"
    root = folder/"32g/runs/group/0/chameleon-8b-single_gpu-atomic256-r0-D1800"
    directory = cache(tmp_path,32)
    source = root/"measurements/measurements.json"
    save(root/"manifest.json", dict(commit=SHA,dirty=False,run_id=root.name,status="ok"))
    def formal(policy):
        _,_,m=fixture(root,policy=policy)
        return dict(m,run_id=root.name,model=dict(cache=str(directory)),
                    environment=[dict(cache_manifest_sha256=file_hash(directory/"cache.json"))])
    launches = []
    def run(cmd,**kw):
        launches.append((cmd,kw))
        out=Path(cmd[cmd.index("--output-dir")+1])
        _,_,m=fixture(out,policy="rerouting")
        save(out/"measurements/measurements.json",dict(m,kind="diagnostic",diagnostic="force_rerouting",
                                                      shutdown=dict(clean=True,step_exit_code=0)))
    monkeypatch.setattr(subprocess, "run",run)
    args = ["rerouting-diag","--expected-commit",SHA,"--formal-dir",str(folder)]
    save(source, formal("rerouting"))
    matrix.main(args)
    assert not launches and not list(tmp_path.glob("chameleon-diagnostic-*"))
    save(source, formal("dynamic"))
    matrix.main(args)
    matrix.main(args)
    assert len(list(tmp_path.glob("chameleon-diagnostic-*"))) == 2
    for cmd, options in launches:
        assert cmd[-2:] == ["--debug-force-rerouting",source.as_posix()]
        out = Path(cmd[cmd.index("--output-dir")+1])
        assert out.name == "diagnostic" and not out.is_relative_to(folder)
        assert read(out.parent/"diagnostic-report.json")["diagnostic"]["rerouting_completed"]
        assert (out.parents[1]/"rerouting-diag.tar.gz.sha256").is_file()
        assert cmd[2] == "4" and options["stdin"] == subprocess.DEVNULL
        assert read(cmd[3])["matrix"][1]["diagnostic"] == "force_rerouting"
    save(directory/"cache.json", dict(read(directory/"cache.json"),updated=True))
    with pytest.raises(ValueError, match="exact formal"):
        matrix.main(args)
    assert len(launches) == 2


def test_capacity_oom_leaves_report_and_fails_handoff(matrix,tmp_path,monkeypatch):
    from chameleon.eval_record import measurement_header
    cache(tmp_path,32)
    cache(tmp_path,64)
    def fail_capacity(cmd, **kwargs):
        cfg=read(cmd[cmd.index("--config")+1])
        row=cfg["matrix"][0]
        root=Path(cfg["output_dir"])/"runs"/"group"/"0"/row["run_id"]
        m=measurement_header(read(row["reference_spec"]),row,root)
        save(root/"measurements/measurements.json",dict(m,status="oom",error_evidence={"stage":"capacity"}))
    monkeypatch.setattr(subprocess,"run",fail_capacity)
    with pytest.raises(RuntimeError,match="incomplete formal cases"):
        matrix.main(["run","--expected-commit",SHA,"--world-size","32"])
    report,=tmp_path.glob("chameleon-run-*/32g/formal-report.json")
    row,=read(report)["formal"]
    assert row["oom"] is True and not row["complete"]
    assert (report.parents[1]/"nofault32.tar.gz.sha256").is_file()


def test_all_cache_problems_before_first_launch(matrix,tmp_path,monkeypatch):
    a,b = cache(tmp_path,32),cache(tmp_path,64)
    monkeypatch.setattr(subprocess,"run",lambda *a,**kw: pytest.fail("premature launch"))
    args=["single32","--expected-commit",SHA]
    (a/"labels.npy").unlink()
    (b/"cache.json").unlink()
    (b/"effective.json").unlink()
    with pytest.raises(FileNotFoundError) as error:
        matrix.main(args)
    for path in (a/"labels.npy", b/"cache.json", b/"effective.json"):
        assert str(path) in str(error.value)
    a,b=cache(tmp_path/"other",32),cache(tmp_path/"other",64)
    (a/"labels.npy").write_bytes(b"changed")
    (b/"sample_ids.npy").write_bytes(b"bad")
    (b/"effective.json").write_text("[]")
    with pytest.raises(ValueError) as error:
        matrix.main(args+["--cache-root",str(b.parents[1])])
    assert all(key in str(error.value) for key in ("labels","sample_ids","effective.json"))
    assert not list(tmp_path.glob("chameleon-*"))


def test_existing_allocation_requires_at_least_eight_nodes(matrix,monkeypatch):
    table="20 7 n[1-7]\n21 8 n[8-15]\n22 8 n[16-23]\n23 16 n[24-39]\n24 N/A unknown"
    monkeypatch.setattr(subprocess,"check_output",lambda *a,**kw: table)
    for job in (None,20,24,99):
        with pytest.raises(ValueError,match="--jobid"):
            matrix.existing_allocation(job)
    assert matrix.existing_allocation(21)=="21"
    assert matrix.existing_allocation(23)=="23"
    monkeypatch.setenv("SLURM_JOB_ID","22")
    assert matrix.existing_allocation(None)=="22"


@pytest.mark.parametrize("job,count", [("1398510",4),("1398510",8),("1403882",8)])
def test_larger_allocation_probe_excludes_bad_node(matrix,tmp_path,monkeypatch,job,count):
    import atomic_launch
    hosts = {"1398510":"a12r3n[08-12,14-20],f14r1n09", "1403882":"a14r4n[01-33]"}
    nodes = {"1398510":[f"a12r3n{i:02}" for i in range(8,21) if i!=13]+["f14r1n09"],
             "1403882":[f"a14r4n{i:02}" for i in range(1,34)]}
    table = "\n".join(f"{j} {len(nodes[j])} {hosts[j]}" for j in hosts)
    def query(cmd,**kwargs):
        if cmd[0]=="squeue":
            return table
        assert cmd==["scontrol","show","hostnames",hosts[job]]
        return "\n".join(nodes[job])
    eligible=[n for n in nodes[job] if n!="a14r4n15"]
    def probe(cmd,**kwargs):
        assert cmd[0]=="srun" and f"--jobid={job}" in cmd and cmd[-1].endswith("/check_idle.py")
        assert cmd[cmd.index("-w")+1]==(hosts[job] if job=="1398510" else ",".join(eligible))
        assert cmd[cmd.index("-N")+1]==str(len(eligible)) and kwargs["stdin"]==subprocess.DEVNULL
        output="\n".join(n+(" BUSY" if n==eligible[0] else " TRUE_IDLE") for n in reversed(eligible))
        return SimpleNamespace(stdout=output,stderr="",returncode=0)
    monkeypatch.setattr(subprocess,"check_output",query)
    monkeypatch.setattr(subprocess,"run",probe)
    selected=matrix.existing_allocation(int(job))
    atomic_launch.select(tmp_path,count,False,job=selected,local=True)
    result=read(tmp_path/"preflight/result.json")
    assert result["job"]==job and result["nodes"]==eligible[1:count+1]


@pytest.mark.parametrize("actions,names", [([],["nofault32","single32","single64"]),
                                           (["single64"],["single64"]),(["single32"],["single32"]),
                                           (["nofault32"],["nofault32"])])
def test_cases_and_independent_archives(matrix,tmp_path,monkeypatch,actions,names):
    import run_eval_matrix
    from chameleon.eval_record import measurement_header
    cache(tmp_path,32)
    cache(tmp_path,64)
    events=[]
    monkeypatch.setattr(matrix.shutil,"disk_usage",lambda _: SimpleNamespace(free=200*10**9))
    monkeypatch.setattr(matrix.time,"sleep",events.append)
    def launch(cmd,**kw):
        assert cmd[cmd.index("--jobid")+1]=="21"
        assert "--soft-root" not in cmd and "--debug-force-rerouting" not in cmd
        if cmd[0] != "bash":
            assert kw["stdin"]==subprocess.DEVNULL
            monkeypatch.setattr(sys,"argv",cmd[2:])
            return run_eval_matrix.main()
        cfg=read(cmd[3])
        row,=[r for r in cfg["matrix"] if r["run_id"]==cmd[cmd.index("--run-id")+1]]
        root=Path(cmd[cmd.index("--output-dir")+1])
        spec=read(row["reference_spec"])
        case=spec["case_id"]
        name=("nofault" if case=="no_fault" else "single")+str(cfg["world_size"])
        events.append(name)
        m=measurement_header(spec,row,root)
        count=spec["train_iters"]
        m.update(status="ok",progress_highwater=count,lifecycle=dict(init_s=1.,teardown_s=1.),
                 shutdown=dict(clean=True,step_exit_code=0),
                 steps=[dict(iteration=i,loss=1.,commit_interval_s=1.,stage=0,tokens=80,samples=32,peak_reserved_bytes=110)
                        for i in range(1,count+1)],
                 stages=[dict(window_iterations=w,t_s=1.,alive_gpus=32) for w in spec["contract"]["steady_window"]])
        if case=="single_gpu":
            m["continuous_policy"]=dict(rule="all_survivors")
            m["recoveries"]=[dict(policy="dynamic",recovery_credit_steps=1,wall_s=3.,net_s=2.,failed_ranks=[13],
                                  active_ranks=[i for i in range(spec["world_size"]) if i!=13])]
        save(root/"measurements/measurements.json",m)
        (root/"cluster.authkey").write_text("private")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(subprocess,"run",launch)
    matrix.main([*actions,"--expected-commit",SHA])
    assert events==([names[0],15,names[1],15,names[2]] if len(names)>1 else names)
    out,=tmp_path.glob("chameleon-run-*")
    assert len(list(out.glob("*.tar.gz")))==len(names)
    for name in names:
        path=out/f"{name}.tar.gz"
        assert path.with_suffix(".gz.sha256").read_text().split()==[file_hash(path),path.name]
        with tarfile.open(path) as tar:
            assert not any("authkey" in n for n in tar.getnames())
            measured,=[n for n in tar.getnames() if n.endswith("/measurements.json")]
            assert ("no_fault" in measured)==(name=="nofault32")
            assert f"{name[-2:]}g/" in measured
    if len(names)>1:
        assert len(read(out/"64g/formal-report.json")["formal"])==3
        single,=out.glob("32g/runs/*/0/*single_gpu*/measurements/measurements.json")
        assert "no_fault" in read(single)["no_fault_reference"] and read(single)["ettr"]==pytest.approx(7/9)


def test_disk_limit_before_launch(matrix,tmp_path,monkeypatch):
    cache(tmp_path,32)
    cache(tmp_path,64)
    monkeypatch.setattr(matrix.shutil,"disk_usage",lambda _: SimpleNamespace(free=200*10**9-1))
    with pytest.raises(ValueError,match="200 GB"):
        matrix.main(["--expected-commit",SHA])
    assert not list(tmp_path.glob("chameleon-*"))


def test_probe_every_node_on_pinned_step(tmp_path,monkeypatch):
    from chameleon.eval_preflight import select_idle, IDLE_SCRIPT
    nodes = [f"n{i}" for i in range(1,9)]
    monkeypatch.setattr(subprocess,"check_output",lambda cmd,**kw:
                        "20 16 m[1-16]\n21 8 n[1-8]" if cmd[0]=="squeue" else "\n".join(nodes))
    def probe(cmd,**kw):
        assert cmd==["srun","--overlap","--jobid=21","-w","n[1-8]","-N","8","--ntasks-per-node=1","python3",IDLE_SCRIPT]
        assert kw["stdin"]==subprocess.DEVNULL
        return SimpleNamespace(stdout="n1 BUSY\n"+"\n".join(n+" TRUE_IDLE" for n in nodes[1:]),stderr="",returncode=0)
    monkeypatch.setattr(subprocess,"run",probe)
    assert select_idle(tmp_path,4,"21",None)[1]==nodes[1:5]
    with pytest.raises(ValueError,match="only 7 eligible"):
        select_idle(tmp_path,8,"21",None)
