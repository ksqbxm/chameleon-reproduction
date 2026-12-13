from pathlib import Path
import subprocess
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
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw: SHA if "HEAD" in cmd else "")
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
    folder = tmp_path/"chameleon-run-formal"
    root = folder/"32g/runs/group/0/chameleon-8b-single_gpu-atomic256-r0-D1800"
    directory = cache(tmp_path,32)
    source = root/"measurements/measurements.json"
    save(root/"manifest.json", dict(commit=SHA,dirty=False,run_id=root.name,status="ok"))
    formal = dict(run_id=root.name, status="ok", model=dict(cache=str(directory)),
                  environment=[dict(cache_manifest_sha256=file_hash(directory/"cache.json"))])
    monkeypatch.setattr(matrix.eval_record, "needs_rerouting_diagnostic",
                        lambda m, spec: m["policy"] == "dynamic", raising=False)
    launches = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: launches.append((cmd,kw)))
    args = ["diagnose","--expected-commit",SHA,"--formal-dir",str(folder)]
    save(source, dict(formal,policy="rerouting"))
    matrix.main(args)
    assert not launches and not list(tmp_path.glob("chameleon-diagnostic-*"))
    save(source, dict(formal,policy="dynamic"))
    matrix.main(args)
    matrix.main(args)
    assert len(list(tmp_path.glob("chameleon-diagnostic-*"))) == 2
    for cmd, options in launches:
        assert cmd[-2:] == ["--debug-force-rerouting",source.as_posix()]
        out = Path(cmd[cmd.index("--output-dir")+1])
        assert out.name == "diagnostic" and not out.is_relative_to(folder)
        assert cmd[2] == "4" and options["stdin"] == subprocess.DEVNULL
        assert read(cmd[3])["matrix"][1]["diagnostic"] == "force_rerouting"
    save(directory/"cache.json", dict(read(directory/"cache.json"),updated=True))
    with pytest.raises(ValueError, match="exact formal"):
        matrix.main(args)
    assert len(launches) == 2


def test_capacity_oom_leaves_report_and_fails_handoff(matrix,tmp_path,monkeypatch):
    from chameleon.eval_record import measurement_header
    cache(tmp_path,32)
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
