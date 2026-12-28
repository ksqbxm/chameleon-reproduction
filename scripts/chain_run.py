"""Launch each chain inside explicitly selected Slurm allocations on zz-login02."""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
sys.path.insert(0, str(REPO / "src"))
from launch_chain import launch

from chameleon.chain_data import sha, verify_cache
from chameleon.chain_faults import (
    BURST_SHA256,
    BURST_V3_SHA256,
    BURST_V4_SHA256,
    GROUPS,
    MISTRAL_MODELS,
    burst_contract,
    load_stream,
    mistral_config,
    scale_config,
)
from chameleon.chain_slurm import select_nodes
from chameleon.eval_io import read, save


def estimated_minutes(name, world, model="14b"):
    if name.startswith("S"):
        return {"8b": 45, "14b": 60, "32b": 90, "m7b": 45, "m12b": 60, "m24b": 90}[model]
    if name in ("smoke", "t0"):
        return 45 if name == "smoke" else 20
    if model != "14b":
        # Include the on-allocation TP1 profile and all 8/16/32 recoveries.
        return {"8b": {64: 70, 128: 150, 256: 460},
                "32b": {64: 135, 128: 390, 256: 1250}}[model][world]
    a, b = {64: (65, 55), 128: (90, 65), 256: (140, 100)}[world]
    return a if name.startswith("A-") else b


def replace_text(path, content):
    # The container may own the report. Replace it in the login-owned directory.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


def record_placement(root, run, placement, history):
    nodes = run["nodes"]
    path = root / "provenance.json"
    data = read(path) if path.exists() else {k: run[k] for k in ("commit", "jobid", "nodes")}
    data.update(slurm=placement, estimate_minutes=run["estimate_minutes"], margin_minutes=run["margin_minutes"])
    notes = ["## Slurm 节点组合", "", f"本次使用 {len(nodes)} 个节点，作业 `{run['jobid']}`。"]
    if not history:
        notes.append("同规模首次运行，尚无对照节点。")
    for key, label in (("baseline", "同规模基准"), ("previous", "上次成功运行")):
        if key not in history:
            continue
        reference = history[key]
        old = reference["nodes"]
        changed = nodes != old
        data[key] = dict(reference, nodes_changed=changed)
        notes.append(f"与{label} `{reference['run']}` 相比，节点组合{'有变化' if changed else '相同'}。")
        if changed:
            notes.append(f"新增 {', '.join(sorted(set(nodes)-set(old)))}，"
                         f"移出 {', '.join(sorted(set(old)-set(nodes)))}。")
    replace_text(path, json.dumps(data, ensure_ascii=False))
    report = root / "report.md"
    if report.exists():
        replace_text(report, report.read_text(encoding="utf-8") + "\n" + "\n".join(notes) + "\n")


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
    cfg.update(sequence_id=name, sequence_sha256=sha(file), events=events,
               train_iters=cfg.get("initial_steps", 20)+9*len(events))
    if cfg["model"] == "32b" and cfg["world_size"] == 256 and (
            name == "A-11" or cfg["sequence_sha256"] == BURST_V3_SHA256):
        # The 256-GPU controller checks ownership on every survivor before installation.
        # This took up to 496s on 14B and can exceed the 900s watchdog at 32B.
        cfg["runtime_timeout_s"] = 2400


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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "t0", "primary", "errorbars"), nargs="?")
    parser.add_argument("--world-size", type=int, choices=GROUPS, help="default 256, omit for smoke")
    parser.add_argument("--model", choices=("8b", "14b", "32b", *MISTRAL_MODELS), default="14b")
    parser.add_argument("--only", help="one stream at the selected world size")
    burst = parser.add_mutually_exclusive_group()
    burst.add_argument("--burst-v3", action="store_true", help="use the four-size single-event contract with --only S<n>")
    burst.add_argument("--burst-v4", action="store_true", help="run one Mistral burst with --only S<n>")
    parser.add_argument("--initial-pp", type=int, help="initial TP1 pipeline size for --burst-v4 (default 32)")
    parser.add_argument("--expect-sha", required=True)
    jobs = parser.add_mutually_exclusive_group(required=True)
    jobs.add_argument("--jobid", help="one existing Slurm allocation")
    jobs.add_argument("--jobids", help="comma-separated existing allocations in priority order")
    parser.add_argument("--estimate-minutes", type=int, help="override the estimate for each individual run")
    parser.add_argument("--margin-minutes", type=int, default=30)
    parser.add_argument("--split-smoke", action="store_true", help="one smoke node from each of two jobs")
    parser.add_argument("--resume", type=Path, help="existing suite directory printed by a previous launch")
    args = parser.parse_args(argv)
    args.jobids = [args.jobid] if args.jobid is not None else args.jobids.split(",")
    if len(set(args.jobids)) != len(args.jobids) or any(not re.fullmatch("[1-9][0-9]*", j) for j in args.jobids):
        parser.error("specify distinct positive numeric job IDs")
    if args.split_smoke and (args.action != "smoke" or len(args.jobids) != 2):
        parser.error("--split-smoke requires smoke --jobids J1,J2")
    if args.margin_minutes < 0 or (args.estimate_minutes is not None and args.estimate_minutes <= 0):
        parser.error("estimate must be positive and margin nonnegative")
    action = args.action or "primary"
    if action == "smoke" and args.world_size:
        parser.error("smoke always uses 16 ranks, omit --world-size")
    world = 16 if action == "smoke" else args.world_size or 256
    groups = GROUPS.get(world, {})
    if action == "errorbars" and action not in groups:
        parser.error("errorbars applies only to 256 ranks")
    cases = groups.get(action, (action,))
    if args.burst_v4 != (args.model in MISTRAL_MODELS):
        parser.error("--burst-v4 requires --model m7b, m12b or m24b and vice versa")
    if (args.burst_v3 or args.burst_v4) and (action != "primary" or not args.only or not args.only.startswith("S")):
        parser.error("--burst-v3/--burst-v4 requires a single primary burst case")
    if args.burst_v4:
        if args.initial_pp is None:
            args.initial_pp = 32
        try:
            mistral_config(burst_contract(digest=BURST_V4_SHA256), args.model, world, args.initial_pp)
        except ValueError as error:
            parser.error(str(error))
    elif args.initial_pp is not None:
        parser.error("--initial-pp requires --burst-v4")
    if args.only is not None:
        eligible = groups.get(action, ()) if args.action else sum(groups.values(), ())
        if action == "primary" and args.only.startswith("S"):
            digest = BURST_V4_SHA256 if args.burst_v4 else BURST_V3_SHA256 if args.burst_v3 else BURST_SHA256
            eligible = burst_contract(digest=digest)["scales"][str(world)]["cases"]
        if args.only not in eligible:
            parser.error("--only must belong to the selected world size and group")
        cases = (args.only,)
    if args.model != "14b" and not cases[0].startswith("S"):
        if world == 16 or cases != groups["primary"][:1]:
            parser.error("8b and 32b require --only A-11[-w64|-w128] or the selected scale's S case")
    return args, world, cases


def main():
    args, world, cases = parse_args()
    if socket.gethostname().split(".")[0] != "zz-login02" or not os.environ.get("TMUX"):
        raise SystemExit("start the runner inside tmux on zz-login02")
    check_checkout(args.expect_sha)
    check_space()
    cfg = scale_config(read(REPO / "configs/chain_14b.json"), world, model=args.model, initial_pp=args.initial_pp)
    cfg["commit"] = args.expect_sha
    if args.burst_v3:
        cfg["sequence_sha256"] = BURST_V3_SHA256
    # Validate the whole group before opening any Slurm step, including check_idle.
    for name in cases:
        if name != "t0":
            load_stream(cfg, name)
    if args.resume:
        suite = args.resume.resolve()
        if suite.parent != RUNS.resolve() or not suite.name.startswith("chameleon-chain-"):
            raise ValueError("--resume must reference a Chameleon suite")
        previous = read(suite / "suite.json")
        if (previous["commit"] != args.expect_sha or previous["world_size"] != world
                or previous.get("model", "14b") != args.model
                or previous.get("burst_v4", False) != args.burst_v4 or previous.get("initial_pp") != args.initial_pp
                or previous.get("burst_v3", False) != args.burst_v3 or not set(cases) <= set(previous["cases"])):
            raise ValueError("--resume requires the same commit, model, world size, initial PP, "
                             "burst contract and original cases")
    else:
        suffix = "" if args.model == "14b" else args.model + "-"
        suite = Path(tempfile.mkdtemp(dir=RUNS, prefix=f"chameleon-chain-w{world}-{suffix}")).resolve()
        metadata = dict(commit=args.expect_sha, world_size=world, cases=cases, model=args.model, burst_v3=args.burst_v3)
        if args.burst_v4:
            metadata.update(burst_v4=True, initial_pp=args.initial_pp)
        save(suite / "suite.json", metadata)
    print("SUITE", suite, flush=True)
    pending = [name for name in cases if not complete(suite, name, args.expect_sha)]
    if not pending:
        print("All selected archives already verified")
        return
    receipt = verify_cache(cfg)
    if args.burst_v4:
        cfg.update(cache_sha256=receipt["cache_sha256"], sums_sha256=receipt["sums_sha256"])
    history_path = RUNS / f"chameleon-placement-w{world}.json"
    history = read(history_path) if history_path.exists() else {}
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
        probe_minutes = 2 if name == "smoke" and len(args.jobids) > 1 else 0
        estimate = args.estimate_minutes or (estimated_minutes(name, world, args.model) + probe_minutes)
        print(f"{name} needs {world//8} nodes for {estimate} + {args.margin_minutes} min", flush=True)
        placement = select_nodes(root, args.jobids, world // 8, (estimate + args.margin_minutes)*60,
                                 history.get("baseline", {}).get("nodes", []), args.split_smoke,
                                 fallback=history.get("previous", {}).get("nodes", []))
        jobs = [j for j in args.jobids if any(row["jobid"] == j for row in placement.values())]
        run.update(jobid=",".join(jobs), nodes=list(placement), estimate_minutes=estimate,
                   margin_minutes=args.margin_minutes)
        save(root / "config.json", run)
        save(root / "measurements/shared_samples.json", receipt)
        try:
            launch(root, run, placement)
            report = read(root / "chain_summary.json")
            if (report["status"] != "ok" or report["sequence_id"] != name or report["world_size"] != world
                    or ((name.startswith("S") or args.model != "14b") and report.get("model") != args.model)
                    or len(report["faults"]) != len(run["events"])
                    or report["sequence_sha256"] != run["sequence_sha256"]
                    or not (root / "provenance.json").is_file()):
                raise RuntimeError(report.get("failure_reason", "incomplete measurement"))
        finally:
            try:
                record_placement(root, run, placement, history)
            finally:
                checksum, names = archive_run(root)
        required = ["config.json", "sequence.json", "measurements/events.jsonl",
                    "measurements/shared_samples.json", "measurements/decision_table.json",
                    "chain_summary.json", "faults.csv", "report.md", "provenance.json"]
        if run["events"]:
            required.append("calibration/profile.json")
        cross_job_smoke = name == "smoke" and len(jobs) == 2
        if cross_job_smoke:
            required.append("logs/cross-job-nccl.log")
        missing = [path for path in required if f"{root.name}/{path}" not in names]
        if missing:
            raise ValueError(f"archive missing evidence {missing}")
        history["previous"] = dict(run=root.name, nodes=run["nodes"])
        if name == "t0" or "baseline" not in history:
            history["baseline"] = history["previous"]
        replace_text(history_path, json.dumps(history))
        save(suite / f"{name}.done.json", dict(commit=args.expect_sha, run=root.name, sha256=checksum))
        print(name.upper(), "OK", flush=True)
        if cross_job_smoke:
            print("Verified cross-job smoke", flush=True)


if __name__ == "__main__":
    main()
