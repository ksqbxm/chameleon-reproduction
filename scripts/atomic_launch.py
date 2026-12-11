"""Login-node supervision for atomic256. Only the node step starts containers."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon.eval_config import reference_config
from chameleon.eval_io import read, save
from chameleon.eval_record import measurement_header


def select(directory, count, dry, job=None, hosts=None):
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


def supervise(directory, argv, config, run_id):
    pending = directory / "measurements/pending.json"
    ready = directory / "train-ready.json"
    terminal = directory / "terminal-commit.json"
    if any(p.exists() for p in (ready, terminal, pending, pending.with_name("measurements.json"))):
        raise FileExistsError(directory)
    begin = time.monotonic()
    ready_at = terminal_at = None
    with subprocess.Popen(argv) as step:
        # Stop only this srun step, whose node-local wrappers own the Docker CIDs.
        previous = signal.signal(signal.SIGTERM, lambda *_: step.terminate())
        try:
            while True:
                rc = step.poll()
                now = time.monotonic()
                if ready_at is None and ready.exists():
                    ready_at = now
                if terminal_at is None and terminal.exists():
                    terminal_at = now
                if rc is not None:
                    break
                time.sleep(.05)
        finally:
            if step.poll() is None:
                step.terminate()
            signal.signal(signal.SIGTERM, previous)
    if pending.is_file():
        m = read(pending)
    else:
        row = next(r for r in read(config)["matrix"] if r["run_id"] == run_id)
        m = measurement_header(read(row["reference_spec"]), row, directory)
        m.update(status="failed", issues=[f"step exited {rc} without a controller record"])
    m["lifecycle"] = dict(init_s=None if ready_at is None else ready_at-begin,
                          teardown_s=None if terminal_at is None else now-terminal_at,
                          source="supervisor monotonic marker receipt, srun launch through owned container exit")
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
        options = parser.parse_args(args)
        select(Path(directory), options.count, options.dry_run, options.jobid, options.nodelist)
    elif command == "supervise":
        config, run_id, *argv = args
        sys.exit(supervise(Path(directory), argv, config, run_id))
    else:
        raise SystemExit(f"unknown command {command}")
