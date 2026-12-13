"""Login-node supervision for atomic256. Only the node step starts containers."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon.eval_config import reference_config
from chameleon.eval_io import read, save
from chameleon.eval_record import measurement_header


def select(directory, count, dry, job=None, hosts=None, local=False):
    if local:
        from chameleon.eval_preflight import idle_command, select_idle
    else:
        sys.path.insert(0, str(reference_config().parent))
        from preflight import idle_command, select_idle
    if dry:
        print(json.dumps(["squeue", "-h", "-u", "<user>", "-t", "RUNNING", "-o", "%i %D %N"]))
        count_hint = "<nodelist-size>" if hosts else "<allocation-size>"
        print(json.dumps(idle_command(job or "<job-by-size-then-id>", hosts or "<allocated-nodes>", count_hint)))
        return
    try:
        job, nodes, _ = select_idle(directory, count, job, hosts)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        save(directory/"preflight/result.json", dict(status="blocked", issues=[str(error)]))
        raise
    save(directory/"preflight/result.json", dict(status="ok", job=job, nodes=nodes))
    print(job, ",".join(nodes))


def _marker_mtime(path, clock_offset, earliest, latest):
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return None
    # Bound the filesystem timestamp to the observed run in case the node clocks differ.
    return max(earliest, min(latest, mtime + clock_offset))


def _controller_commit(record, config, run_id, clock_offset, ready_at, exited_at):
    """Accept a missing terminal marker only with matching, complete controller evidence."""
    stamp = record.get("terminal_commit_wall_ns")
    if (type(stamp) is not int or ready_at is None or not run_id or record.get("run_id") != run_id
            or record["status"] != "ok"):
        return None
    committed_at = stamp / 1e9 + clock_offset
    if not ready_at <= committed_at <= exited_at:
        return None
    row = next(r for r in read(config)["matrix"] if r["run_id"] == run_id)
    last = read(row["reference_spec"])["train_iters"]
    if (record.get("progress_highwater") == last and
            [s["iteration"] for s in record.get("steps", [])] == list(range(1, last+1))):
        return committed_at


def supervise(directory, argv, config, run_id):
    local = config is not None and read(config).get("local_contract")
    shutdown = directory / "control/shutdown.json"
    pending = directory / "measurements/pending.json"
    ready = directory / "train-ready.json"
    terminal = directory / "terminal-commit.json"
    if any(p.exists() for p in (ready, terminal, pending, pending.with_name("measurements.json"))):
        raise FileExistsError(directory)
    pending.parent.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    ready_at = terminal_at = None
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL) as step:
        # Stop only this srun step, whose node-local wrappers own the Docker CIDs.
        previous = signal.signal(signal.SIGTERM, lambda *_: step.terminate())
        try:
            while True:
                rc = step.poll()
                now = time.monotonic()
                if rc is not None:
                    exited_at = now
                    clock_offset = exited_at - time.time()
                    break
                if ready_at is None and ready.exists():
                    ready_at = now
                if terminal_at is None and terminal.exists():
                    terminal_at = now
                time.sleep(.05)
        finally:
            if step.poll() is None:
                step.terminate()
            signal.signal(signal.SIGTERM, previous)
    source = "supervisor monotonic marker receipt, srun launch through owned container exit"
    # Refresh both NFS directories after exit. A cached negative lookup on
    # pending.json can outlive either marker. Never count retries as teardown.
    deadline = exited_at + 2
    while True:
        os.listdir(directory)
        os.listdir(pending.parent)
        if ready_at is None:
            latest = exited_at if terminal_at is None else terminal_at
            ready_at = _marker_mtime(ready, clock_offset, begin, latest)
            if ready_at is not None:
                source += " (post-exit train-ready mtime fallback)"
        if terminal_at is None:
            earliest = begin if ready_at is None else ready_at
            terminal_at = _marker_mtime(terminal, clock_offset, earliest, exited_at)
            if terminal_at is not None:
                source += " (post-exit terminal-commit mtime fallback)"
        published = pending.is_file()
        remaining = deadline - time.monotonic()
        if local and shutdown.parent.is_dir():
            os.listdir(shutdown.parent)
        if (published and ready_at is not None and terminal_at is not None
                and (not local or shutdown.is_file())) or remaining <= 0:
            break
        time.sleep(min(.05, remaining))
    if published:
        m = read(pending)
        if terminal_at is None and rc == 0:
            terminal_at = _controller_commit(m, config, run_id, clock_offset, ready_at, exited_at)
            if terminal_at is not None:
                source += " (controller terminal_commit_wall_ns fallback)"
    else:
        row = next(r for r in read(config)["matrix"] if r["run_id"] == run_id)
        m = measurement_header(read(row["reference_spec"]), row, directory)
        m.update(status="failed", issues=[f"step exited {rc} without a controller record"])
    m["lifecycle"] = dict(init_s=None if ready_at is None else ready_at-begin,
                          teardown_s=None if terminal_at is None else exited_at-terminal_at,
                          source=source)
    if local:
        audit = read(shutdown) if shutdown.is_file() else {}
        m["shutdown"] = dict(audit, step_exit_code=rc)
        if audit.get("clean") is not True:
            m["issues"].append("missing or failed worker and port shutdown audit")
            if m["status"] in ("ok","aborted"):
                m["status"] = "failed"
    if m["status"] in ("ok","aborted") and (rc or ready_at is None or m["status"] == "ok" and terminal_at is None):
        m["status"] = "failed"
        m["issues"].append(f"incomplete supervisor lifecycle or node exit {rc}")
    save(directory/"lifecycle.json", m["lifecycle"])
    manifest = directory/"manifest.json"
    if manifest.exists():
        save(manifest, dict(read(manifest), lifecycle=m["lifecycle"], status=m["status"], issues=m["issues"]))
    save(pending.with_name("measurements.json"), m)
    pending.unlink(missing_ok=True)
    return rc or int(m["status"] not in ("ok", "aborted"))


if __name__ == "__main__":
    command, directory, *args = sys.argv[1:]
    if command == "select":
        parser = argparse.ArgumentParser()
        parser.add_argument("count", type=int)
        parser.add_argument("--jobid")
        parser.add_argument("--nodelist")
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument("--local", action="store_true")
        options = parser.parse_args(args)
        select(Path(directory), options.count, options.dry_run, options.jobid, options.nodelist, options.local)
    elif command == "supervise":
        config, run_id, *argv = args
        sys.exit(supervise(Path(directory), argv, config, run_id))
    else:
        raise SystemExit(f"unknown command {command}")
