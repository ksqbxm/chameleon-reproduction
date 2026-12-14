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
from chameleon.chain_report import soft_first_batch
from chameleon.eval_io import read, save
from chameleon.eval_preflight import select_idle

GROUPS = {"primary": ("A-11", "B-11"), "errorbars": ("A-22", "A-33")}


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
    if shutil.disk_usage(RUNS).free < 200 * 10**9:
        raise ValueError(f"need at least 200 GB free under {RUNS}")


def write_sequence(root, name, cfg):
    file = root / "sequence.json"
    if name in cfg["faults"]:
        shutil.copyfile(REPO / "configs/faults" / f"{name}.json", file)
        if sha(file) != cfg["faults"][name]:
            raise ValueError(f"wrong frozen sequence digest for {name}")
    else:
        cases = [(7, .25), (10, .6)] if name == "smoke" else []
        events = [dict(fault_index=k, kind="single_gpu", failed_ranks=[rank], offset=offset,
                       positions=[dict(node_index=rank//8, local_gpu=rank%8)])
                  for k, (rank, offset) in enumerate(cases, 1)]
        save(file, dict(sequence_id=name, events=events))
    sequence = read(file)
    events = sequence["events"]
    cfg.update(sequence_id=name, sequence_sha256=sha(file), events=events, train_iters=20+9*len(events))


def t0_gate(ours, soft_digest, cfg):
    report = read(ours / "chain_summary.json")
    if (report["status"] != "ok" or report["sequence_id"] != "t0" or report["world_size"] != 256
            or report["cache_sha256"] != cfg["cache_sha256"] or report["gbs"] != cfg["gbs"]
            or len(report["steps"]) != 20 or not report["steps"][0]["batch_verified"]
            or report["steps"][0]["batch_sha256"] != soft_digest):
        raise ValueError(f"need complete Chameleon t0 with first batch matching SOFT {soft_digest}")
    print("T0 FIRST BATCH MATCH", soft_digest, flush=True)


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
    parser.add_argument("action", choices=("smoke", "t0", *GROUPS), nargs="?")
    parser.add_argument("--only", choices=sum(GROUPS.values(), ()))
    parser.add_argument("--expect-sha", required=True)
    parser.add_argument("--jobid", type=int)
    parser.add_argument("--resume", type=Path, help="existing suite directory printed by a previous launch")
    parser.add_argument("--t0", type=Path, help="Chameleon t0 run directory containing chain_summary.json")
    parser.add_argument("--soft-t0", type=Path, help="SOFT t0-14b raw measurements/events.jsonl")
    args = parser.parse_args()
    if args.only and args.action and args.only not in GROUPS.get(args.action, ()):
        parser.error("--only must belong to the selected group")
    action = args.action or "primary"
    cases = (args.only,) if args.only else GROUPS.get(action, (action,))
    if action in GROUPS and not (args.t0 and args.soft_t0):
        parser.error("formal chains require --t0 and --soft-t0")
    if socket.gethostname().split(".")[0] != "zz-login02" or not os.environ.get("TMUX"):
        parser.error("start the runner inside tmux on zz-login02")
    check_checkout(args.expect_sha)
    check_space()
    cfg = read(REPO / "configs/chain_14b.json")
    smoke = cfg.pop("smoke")
    if action == "smoke":
        cfg.update(smoke)
    cfg.update(commit=args.expect_sha, world_size=cfg["pp"] * cfg["dp"])
    soft_digest = soft_first_batch(args.soft_t0) if args.soft_t0 else None
    if action in GROUPS:
        t0_gate(args.t0, soft_digest, cfg)
        cfg.update(t0=str(args.t0.resolve()), soft_t0=str(args.soft_t0.resolve()), first_batch_sha256=soft_digest)
    if args.resume:
        suite = args.resume.resolve()
        if (suite.parent != RUNS.resolve() or not suite.name.startswith("chameleon-chain-")
                or read(suite / "suite.json")["commit"] != args.expect_sha):
            parser.error("--resume must reference a Chameleon suite at this commit")
    else:
        suite = Path(tempfile.mkdtemp(dir=RUNS, prefix="chameleon-chain-")).resolve()
        save(suite / "suite.json", dict(commit=args.expect_sha, cases=cases))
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
        job, nodes, _ = select_idle(root, cfg["world_size"] // 8, job, hosts)
        hosts = ",".join(nodes)
        print("PLACEMENT", job, hosts, flush=True)
        run = dict(cfg, jobid=job, nodes=nodes)
        write_sequence(root, name, run)
        save(root / "config.json", run)
        save(root / "measurements/shared_samples.json", receipt)
        cmd = [sys.executable, "-B", str(REPO / "scripts/launch_chain.py"),
               "--config", str(root / "config.json"), "--jobid", job, "--nodelist", hosts,
               "--image", cfg["image"], "--cache-dir", cfg["cache"], "--output-dir", str(root),
               "--timeout-s", "900"]
        try:
            subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
            report = read(root / "chain_summary.json")
            if (report["status"] != "ok" or report["sequence_id"] != name
                    or len(report["faults"]) != len(run["events"])
                    or report["sequence_sha256"] != run["sequence_sha256"]):
                raise RuntimeError(report.get("failure_reason", "incomplete measurement"))
            if name == "t0" and soft_digest:
                t0_gate(root, soft_digest, cfg)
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
