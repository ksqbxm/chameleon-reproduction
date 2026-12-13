"""Launch the pinned Chameleon 8B matrix or a separate conditional 32-device rerouting diagnostic."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
sys.path.insert(0, str(REPO/"src"))
from chameleon import eval_record
from chameleon.eval_config import LOCAL, generate, workload_contract
from chameleon.eval_io import SHARED_KEYS, SHARED_METADATA, external, file_hash, read, read_verified_cache, save
from chameleon.eval_preflight import running_allocations

FORMAL = {"nofault32": (32,"no_fault"), "single32": (32,"single_gpu"), "single64": (64,"single_gpu")}


def check_checkout(expected):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()
    if not re.fullmatch("[0-9a-f]{40}", expected) or git("rev-parse", "HEAD") != expected:
        raise ValueError("expected the full pinned 40-character commit at HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("the pinned checkout must be clean, including untracked files")


def diagnostic_source(directory, expected):
    directory = directory.resolve()
    if directory.parent != RUNS.resolve() or not directory.name.startswith("chameleon-run-"):
        raise ValueError("--formal-dir must be the new formal matrix directory under e2e_runs")
    matches = list((directory/"32g/runs").glob("*/0/chameleon-8b-single_gpu-*/measurements/measurements.json"))
    if len(matches) != 1:
        raise ValueError("expected one formal 32g single_gpu measurement")
    path = matches[0]
    formal = read(path)
    manifest = read(path.parent.parent/"manifest.json")
    if (manifest.get("commit") != expected or manifest.get("dirty") is not False
            or manifest.get("run_id") != formal["run_id"] or manifest.get("status") != formal.get("status")):
        raise ValueError("formal measurement requires a matching manifest and clean commit")
    if eval_record.needs_rerouting_diagnostic(formal, read(LOCAL/"32g/single_gpu.json")):
        return path, formal
    return None, None


def check_cache(root, world, formal):
    directory = (root/f"{world}g/8b").resolve()
    spec = read(LOCAL/f"{world}g/single_gpu.json")
    manifest, digest = read_verified_cache(directory)
    if workload_contract({"contract":manifest["reference_contract"]}) != workload_contract(spec):
        raise ValueError(f"wrong shared sample contract in {directory}")
    if formal:
        if (Path(formal["model"]["cache"]) != directory
                or {node["cache_manifest_sha256"] for node in formal["environment"]} != {digest}):
            raise ValueError("diagnostic must reuse the exact formal shared sample cache")
    return digest


def check_caches(root, formal):
    worlds = (32,) if formal else (32,64)
    files = ("cache.json", *SHARED_METADATA, *(key+".npy" for key in SHARED_KEYS))
    required = [root/f"{world}g/8b"/name for world in worlds for name in files]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing read-only sample files:\n"+"\n".join(missing))
    hashes, errors = {}, []
    for world in worlds:
        try:
            hashes[world] = check_cache(root,world,formal)
        except (OSError,KeyError,ValueError,TypeError) as error:
            errors.append(f"{world}g/8b: {error}")
    if errors:
        raise ValueError("invalid read-only shared cache:\n"+"\n".join(errors))
    return hashes


def existing_allocation(jobid):
    requested = str(jobid) if jobid is not None else os.environ.get("SLURM_JOB_ID")
    eligible = [job for job,size,_ in map(str.split,running_allocations().splitlines())
                if job.isdecimal() and size.isdecimal() and int(size) >= 8]
    if requested in eligible:
        return requested
    if not requested and len(eligible)==1:
        return eligible[0]
    raise ValueError(f"specify --jobid for one RUNNING allocation with at least 8 nodes, eligible IDs {eligible}")


def check_space():
    if shutil.disk_usage(RUNS).free < 200 * 10**9:
        raise ValueError(f"need at least 200 GB free in {RUNS}")


def record_result(out, base, name, world, case):
    from recovery_report import report
    if not any(base.glob("**/measurements/measurements.json")):
        return None
    summary = report(out)
    if name=="rerouting-diag":
        result = summary["diagnostic"]
        path = base/"diagnostic-report.json"
    else:
        result = next((r for r in summary["formal"] if (r["world_size"],r["case_id"])==(world,case)),None)
        path = base/"formal-report.json"
        if result:
            save(base/f"{name}-report.json",dict(summary,formal=[result]))
            if name=="single32":
                print(f"single32 policy={result['policy']}",flush=True)
    save(path,summary)
    print(f"Report through {name} {path}",flush=True)
    return result


def package(out, base, name, row, case):
    def regular(info):
        if (info.isdir() or info.isfile()) and not info.name.endswith((".authkey",".key",".pem",".bundle","/cluster.tmp")):
            return info
    paths = [out/"handoff.json", base/"config.json", base/"calibration"]
    if name=="rerouting-diag":
        paths.extend([base/"diagnostic",base/"diagnostic-report.json"])
    else:
        paths.append(base/f"{name}-report.json")
        paths.extend(base.glob(f"runs/*/0/{row['run_id']}"))
        paths.extend(base.glob(f"groups/*-{case}.json"))
    archive = out/f"{name}.tar.gz"
    with tarfile.open(archive,"x:gz") as tar:
        for path in paths:
            if path.exists() and not path.is_symlink():
                tar.add(path, arcname=path.relative_to(out).as_posix(), filter=regular)
    with (out/f"{archive.name}.sha256").open("x",encoding="ascii") as stream:
        stream.write(f"{file_hash(archive)}  {archive.name}\n")
    print(f"Archive {archive} and {archive.name}.sha256",flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="run",
                        choices=("dry-run", "run", *FORMAL, "rerouting-diag", "diagnose"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--world-size", type=int, choices=(32,64), help="default to both sizes for the matrix")
    parser.add_argument("--jobid", type=int)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--formal-dir", type=Path, help="matrix root printed by run, only for diagnose")
    args = parser.parse_args(argv)
    diagnostic = args.action in ("rerouting-diag","diagnose")
    dry = args.action == "dry-run"
    if diagnostic and not args.formal_dir and sys.stdin.isatty():
        args.formal_dir = Path(input("single32 formal directory (chameleon-run-...): ").strip())
    if diagnostic != bool(args.formal_dir) or diagnostic and args.world_size == 64:
        parser.error("rerouting-diag requires --formal-dir and only supports 32 devices")
    if args.world_size and args.action in FORMAL:
        parser.error("choose either a named case or --world-size")
    check_checkout(args.expected_commit)
    cases = [args.action] if args.action in FORMAL else [
        name for name,(world,_) in FORMAL.items() if not args.world_size or args.world_size==world]
    default_cache = RUNS/"ws4-20261211-v2/shared_cache"
    source = formal = None
    if diagnostic:
        source, formal = diagnostic_source(args.formal_dir, args.expected_commit)
        if not source:
            print("Skipped diagnostic. Formal 32g single_gpu already executed rerouting.")
            return
        cases = ["rerouting-diag"]
        default_cache = Path(formal["model"]["cache"]).parents[1]
    caches = external(args.cache_root or default_cache)
    hashes = check_caches(caches, formal)
    check_space()
    job = args.jobid if dry else existing_allocation(args.jobid)
    kind = "diagnostic" if diagnostic else "dry-run" if dry else "run"
    worlds = [32] if diagnostic else sorted({FORMAL[name][0] for name in cases})
    out = Path(tempfile.mkdtemp(dir=RUNS, prefix=f"chameleon-{kind}-"))
    print(f"Matrix directory {out}", flush=True)
    save(out/"handoff.json", dict(action=kind, commit=args.expected_commit, worlds=worlds, cases=cases,
                                  jobid=job, cache_root=str(caches),
                                  cache_manifest_sha256=hashes, formal_measurement=str(source) if source else None))
    allocation = ["--jobid", str(job)] if job else []
    env = dict(os.environ, PYTHON=Path(sys.executable).as_posix(), PYTHONDONTWRITEBYTECODE="1")
    for index,name in enumerate(cases):
        world,case = FORMAL["single32" if diagnostic else name]
        if index and not dry:
            time.sleep(15)
            check_checkout(args.expected_commit)
            check_space()
            existing_allocation(job)
            if check_cache(caches,world,None) != hashes[world]:
                raise ValueError(f"{world}g cache changed since preflight")
        base = out/f"{world}g"
        cfg = generate(None, world, "8b", base, dry=True)
        cfg["cache_manifest_sha256"] = hashes[world]
        config = base/"config.json"
        row, = [r for r in cfg["matrix"] if read(r["reference_spec"])["case_id"] == case]
        if diagnostic:
            row["diagnostic"] = "force_rerouting"
            command = ["bash", (REPO/"scripts/launch_eval.sh").as_posix(), str(cfg["cluster"]["nodes"]),
                       config.as_posix(), "eval", *allocation, "--", "--run-id", row["run_id"],
                       "--cache-dir", (caches/"32g/8b").as_posix(), "--output-dir", (base/"diagnostic").as_posix(),
                       "--debug-force-rerouting", source.as_posix()]
        else:
            command = [sys.executable, "-B", str(REPO/"scripts/run_eval_matrix.py"), kind,
                       "--config", str(config), "--cache-root", str(caches), "--case-id", case, *allocation]
        save(config, cfg)
        print(f"Starting {name}",flush=True)
        try:
            subprocess.run(command, stdin=subprocess.DEVNULL, env=env, check=True)
        finally:
            if not dry:
                try:
                    result = record_result(out,base,name,world,case)
                finally:
                    package(out,base,name,row,case)
        if dry:
            continue
        if not result or not result["complete"]:
            raise RuntimeError(f"incomplete {kind if diagnostic else 'formal'} cases {name} in {out}")
        shutdown = result.get("shutdown") or {}
        if shutdown.get("clean") is not True or shutdown.get("step_exit_code") != 0:
            raise RuntimeError(f"{name} missing clean worker, port and step exit audit in {out}")
        if diagnostic and not result["rerouting_completed"]:
            raise RuntimeError("forced rerouting did not complete")
    print(f"Matrix directory {out}")


if __name__ == "__main__":
    main()
