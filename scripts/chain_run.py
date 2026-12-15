"""Launch Chameleon on zz-login02 in existing Slurm allocations, one chain per step."""
import argparse
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
sys.path.insert(0, str(REPO / "src"))
from chameleon.chain_data import sha, verify_cache
from chameleon.chain_faults import GROUPS, load_stream, scale_config
from chameleon.eval_io import read, save
from chameleon.eval_preflight import select_idle


def check_checkout(expected):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True,
                                       stdin=subprocess.DEVNULL).strip()
    if not re.fullmatch("[0-9a-f]{40}", expected) or git("rev-parse", "HEAD") != expected:
        raise ValueError("expected full pinned commit at HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("need a clean checkout including untracked files")


def check_space():
    subprocess.run(["df", "-h", "/public/home/qianyj1"], check=True, stdin=subprocess.DEVNULL)
    if shutil.disk_usage(RUNS).free < 30 * 10**9:
        raise ValueError(f"need at least 30 GB free under {RUNS}")


def write_sequence(root, name, cfg):
    file = root / "sequence.json"
    if name == "t0":
        events = []
        save(file, dict(sequence_id=name, world_size=cfg["world_size"], events=events))
    else:
        events = load_stream(cfg, name, destination=file)["events"]
    cfg.update(sequence_id=name, sequence_sha256=sha(file), events=events, train_iters=20+9*len(events))


def archive_run(root):
    check_space()
    archive = root.with_name(root.name + ".tar.gz")

    def regular(info):
        if info.isdir() and Path(info.name).name.startswith(("runtime-", "calibration-")):
            return None  # Private temporary directories may survive an interrupted worker.
        if (info.isdir() or info.isfile()) and not info.name.endswith((".authkey", ".key", ".pem", ".bundle")):
            return info

    with tarfile.open(archive, "x:gz") as stream:
        stream.add(root, arcname=root.name, filter=regular)
        names = set(stream.getnames())
    digest = sha(archive)
    sidecar = archive.with_name(archive.name + ".sha256")
    with sidecar.open("x", encoding="ascii") as output:
        output.write(f"{digest}  {archive.name}\n")
    if sidecar.read_text(encoding="ascii").split() != [sha(archive), archive.name]:
        raise ValueError(f"archive failed SHA-256 validation: {archive}")
    print("ARCHIVE", archive, digest, flush=True)
    return digest, names


def complete(suite, name, commit):
    marker = suite / f"{name}.done.json"
    if not marker.is_file():
        return False
    receipt = read(marker)
    root = (suite / receipt["run"]).resolve()
    if root.parent != suite or not root.name.startswith(name + "-") or receipt["commit"] != commit:
        raise ValueError(f"invalid completion marker {marker}")
    archive = suite / (root.name + ".tar.gz")
    sidecar = suite / (archive.name + ".sha256")
    return (archive.is_file() and sidecar.is_file() and sha(archive) == receipt["sha256"]
            and sidecar.read_text(encoding="ascii").split() == [receipt["sha256"], archive.name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "t0", "primary", "errorbars"), nargs="?")
    parser.add_argument("--world-size", type=int, choices=GROUPS, help="default 256, omit for smoke")
    parser.add_argument("--only", help="one stream at the selected world size")
    parser.add_argument("--expect-sha", required=True)
    parser.add_argument("--jobid", type=int)
    parser.add_argument("--resume", type=Path, help="existing suite directory printed by a previous launch")
    args = parser.parse_args()
    action = args.action or "primary"
    if action == "smoke" and args.world_size:
        parser.error("smoke always uses 16 ranks, omit --world-size")
    world = 16 if action == "smoke" else args.world_size or 256
    groups = GROUPS.get(world, {})
    if action == "errorbars" and action not in groups:
        parser.error("errorbars applies only to 256 ranks")
    cases = groups.get(action, (action,))
    if args.only is not None:
        eligible = groups.get(action, ()) if args.action else sum(groups.values(), ())
        if args.only not in eligible:
            parser.error("--only must belong to the selected world size and group")
        cases = (args.only,)
    if socket.gethostname().split(".")[0] != "zz-login02" or not os.environ.get("TMUX"):
        parser.error("start the runner inside tmux on zz-login02")
    check_checkout(args.expect_sha)
    check_space()
    cfg = scale_config(read(REPO / "configs/chain_14b.json"), world)
    cfg["commit"] = args.expect_sha
    # Validate the whole group before opening any Slurm step, including check_idle.
    for name in cases:
        if name != "t0":
            load_stream(cfg, name)
    if args.resume:
        suite = args.resume.resolve()
        if suite.parent != RUNS.resolve() or not suite.name.startswith("chameleon-chain-"):
            parser.error("--resume must reference a Chameleon suite")
        previous = read(suite / "suite.json")
        if (previous["commit"] != args.expect_sha or previous["world_size"] != world
                or not set(cases) <= set(previous["cases"])):
            parser.error("--resume requires the same commit, world size and original cases")
    else:
        suite = Path(tempfile.mkdtemp(dir=RUNS, prefix=f"chameleon-chain-w{world}-")).resolve()
        save(suite / "suite.json", dict(commit=args.expect_sha, world_size=world, cases=cases))
    print("SUITE", suite, flush=True)
    pending = [name for name in cases if not complete(suite, name, args.expect_sha)]
    if not pending:
        print("All selected archives already verified")
        return
    receipt = verify_cache(cfg)
    job, hosts = str(args.jobid) if args.jobid else None, None
    for i, name in enumerate(pending):
        if i:
            time.sleep(15)
        check_space()
        check_checkout(args.expect_sha)
        root = Path(tempfile.mkdtemp(dir=suite, prefix=name + "-"))
        print("RUN", root, flush=True)
        for directory in ("measurements", "control", "logs", "calibration", "training", "preflight"):
            (root / directory).mkdir()
        run = cfg.copy()
        write_sequence(root, name, run)
        job, nodes, _ = select_idle(root, world // 8, job, hosts)
        hosts = ",".join(nodes)
        print("PLACEMENT", job, hosts, flush=True)
        run.update(jobid=job, nodes=nodes)
        save(root / "config.json", run)
        save(root / "measurements/shared_samples.json", receipt)
        cmd = [sys.executable, "-B", str(REPO / "scripts/launch_chain.py"),
               "--config", str(root / "config.json"), "--jobid", job, "--nodelist", hosts,
               "--image", cfg["image"], "--cache-dir", cfg["cache"], "--output-dir", str(root),
               "--timeout-s", "900"]
        try:
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
            report = read(root / "chain_summary.json")
            if (report["status"] != "ok" or report["sequence_id"] != name or report["world_size"] != world
                    or len(report["faults"]) != len(run["events"])
                    or report["sequence_sha256"] != run["sequence_sha256"]):
                raise RuntimeError(report.get("failure_reason", "incomplete measurement"))
        finally:
            checksum, names = archive_run(root)
        required = ["config.json", "sequence.json", "measurements/events.jsonl",
                    "measurements/shared_samples.json", "measurements/decision_table.json",
                    "chain_summary.json", "faults.csv", "report.md", "provenance.json"]
        if run["events"]:
            required.append("calibration/profile.json")
        missing = [path for path in required if f"{root.name}/{path}" not in names]
        if missing:
            raise ValueError(f"archive missing evidence {missing}")
        save(suite / f"{name}.done.json", dict(commit=args.expect_sha, run=root.name, sha256=checksum))
        print(name.upper(), "OK", flush=True)


if __name__ == "__main__":
    main()
