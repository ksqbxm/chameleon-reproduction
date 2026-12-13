"""Login-node clock and NFS visibility fixtures for the atomic supervisor."""
from contextlib import nullcontext
import os
from pathlib import Path
import runpy
import subprocess
from types import SimpleNamespace

import pytest

from chameleon.eval_io import read, save


@pytest.fixture
def launch(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts/atomic_launch.py"
    supervise = runpy.run_path(str(script))["supervise"]
    config, spec = tmp_path/"config.json", tmp_path/"spec.json"
    save(config, dict(matrix=[dict(run_id="case", reference_spec=str(spec))]))
    save(spec, dict(train_iters=2))
    clock = SimpleNamespace(now=0.)
    epoch = 1_700_000_000
    def tick(seconds):
        clock.now += seconds
        assert clock.now <= 3.000001
    monkeypatch.setitem(supervise.__globals__, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: epoch+clock.now, sleep=tick))

    def run(rc=0, delayed_pending=False, local=False, shutdown=None, **changes):
        root = tmp_path/"out"
        if local:
            save(config,dict(read(config),local_contract=True))
        pending = root/"measurements/pending.json"
        record = dict(run_id="case", status="ok", issues=[], progress_highwater=2,
                      steps=[dict(iteration=1), dict(iteration=2)],
                      terminal_commit_wall_ns=epoch*10**9+750_000_000)
        record.update(changes)
        def start(argv, *, stdin):
            assert stdin==subprocess.DEVNULL
            (root/"train-ready.json").touch()
            if shutdown is not None:
                save(root/"control/shutdown.json",shutdown)
            if delayed_pending:
                (root/"terminal-commit.json").touch()
            else:
                save(pending, record)
            save(root/"manifest.json", record)
            return nullcontext(SimpleNamespace(poll=lambda: rc if clock.now>=1 else None))
        if delayed_pending:
            # The terminal marker is visible immediately. Only refreshing
            # the measurements directory twice reveals the pending file.
            visits = []
            def refresh(path):
                if Path(path)==pending.parent and clock.now>=1:
                    visits.append(path)
                    if len(visits)==2:
                        save(pending, record)
                return os.listdir(path)
            monkeypatch.setitem(supervise.__globals__, "os", SimpleNamespace(listdir=refresh))
        monkeypatch.setitem(supervise.__globals__, "subprocess", SimpleNamespace(Popen=start,DEVNULL=subprocess.DEVNULL))
        result = supervise(root, ["fixture"], config, "case")
        measured = read(pending.with_name("measurements.json"))
        assert read(root/"manifest.json")["lifecycle"] == measured["lifecycle"] == read(root/"lifecycle.json")
        return result, measured
    return run


def test_valid_commit_time_survives_missing_terminal_marker(launch):
    rc, record = launch()
    assert rc == 0 and record["status"] == "ok"
    assert record["lifecycle"]["teardown_s"] == pytest.approx(.25)
    assert "terminal_commit_wall_ns" in record["lifecycle"]["source"]


@pytest.mark.parametrize("audit", [None, {"clean":False}, {"clean":True}])
def test_local_success_requires_worker_and_port_cleanup(launch, audit):
    rc, record=launch(local=True,shutdown=audit)
    assert record["shutdown"]["step_exit_code"]==0
    assert (rc==0 and record["status"]=="ok") == bool(audit and audit["clean"])


@pytest.mark.parametrize("changes", [
    dict(rc=9), dict(run_id="different"), dict(progress_highwater=1), dict(steps=[dict(iteration=1)]),
    dict(terminal_commit_wall_ns=1), dict(terminal_commit_wall_ns=1_700_000_002_000_000_000),
])
def test_no_fabricated_completion(launch, changes):
    rc, record = launch(**changes)
    assert rc != 0 and record["status"] == "failed"
    assert record["lifecycle"]["teardown_s"] is None


def test_pending_record_visibility_retried_even_with_both_markers(launch):
    rc, record = launch(delayed_pending=True)
    assert rc == 0 and record["status"] == "ok"
