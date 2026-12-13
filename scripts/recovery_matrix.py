"""Launch the pinned Chameleon 8B matrix or a separate conditional 32-device rerouting diagnostic."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/public/home/qianyj1/harry/lxh/e2e_runs")
sys.path.insert(0, str(REPO/"src"))
from chameleon import eval_record
from chameleon.eval_config import CASES, LOCAL, generate, workload_contract
from chameleon.eval_io import external, read, save, verify_cache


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
    manifest = read(directory/"cache.json")
    if workload_contract({"contract":manifest["reference_contract"]}) != workload_contract(spec):
        raise ValueError(f"wrong shared sample contract in {directory}")
    digest = verify_cache(directory)
    if formal:
        if (Path(formal["model"]["cache"]) != directory
                or {node["cache_manifest_sha256"] for node in formal["environment"]} != {digest}):
            raise ValueError("diagnostic must reuse the exact formal shared sample cache")
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-run", "run", "diagnose"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--world-size", type=int, choices=(32,64), help="default to both sizes for the matrix")
    parser.add_argument("--jobid", type=int)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--formal-dir", type=Path, help="matrix root printed by run, only for diagnose")
    args = parser.parse_args(argv)
    diagnostic = args.action == "diagnose"
    if diagnostic != bool(args.formal_dir) or diagnostic and args.world_size == 64:
        parser.error("diagnose requires --formal-dir and only supports 32 devices")
    check_checkout(args.expected_commit)
    worlds = [args.world_size] if args.world_size else [32,64]
    default_cache = RUNS/"ws4-20261211-v2/shared_cache"
    source = formal = None
    if diagnostic:
        source, formal = diagnostic_source(args.formal_dir, args.expected_commit)
        if not source:
            print("Skipped diagnostic. Formal 32g single_gpu already executed rerouting.")
            return
        worlds = [32]
        default_cache = Path(formal["model"]["cache"]).parents[1]
    caches = external(args.cache_root or default_cache)
    hashes = {world:check_cache(caches, world, formal) for world in worlds}
    if shutil.disk_usage(RUNS).free <= 200 * 1024**3:
        raise ValueError(f"need over 200 GiB free in {RUNS}")
    kind = "diagnostic" if diagnostic else args.action
    out = Path(tempfile.mkdtemp(dir=RUNS, prefix=f"chameleon-{kind}-"))
    print(f"Matrix directory {out}", flush=True)
    save(out/"handoff.json", dict(action=kind, commit=args.expected_commit, worlds=worlds, cache_root=str(caches),
                                  cache_manifest_sha256=hashes, formal_measurement=str(source) if source else None))
    allocation = ["--jobid", str(args.jobid)] if args.jobid else []
    summary = None
    env = dict(os.environ, PYTHON=Path(sys.executable).as_posix(), PYTHONDONTWRITEBYTECODE="1")
    for world in worlds:
        base = out/f"{world}g"
        cfg = generate(None, world, "8b", base, dry=True)
        cfg["cache_manifest_sha256"] = hashes[world]
        config = base/"config.json"
        if diagnostic:
            row = next(r for r in cfg["matrix"] if read(r["reference_spec"])["case_id"] == "single_gpu")
            row["diagnostic"] = "force_rerouting"
            command = ["bash", (REPO/"scripts/launch_eval.sh").as_posix(), str(cfg["cluster"]["nodes"]),
                       config.as_posix(), "eval", *allocation, "--", "--run-id", row["run_id"],
                       "--cache-dir", (caches/"32g/8b").as_posix(), "--output-dir", (base/"diagnostic").as_posix(),
                       "--debug-force-rerouting", source.as_posix()]
        else:
            command = [sys.executable, "-B", str(REPO/"scripts/run_eval_matrix.py"), args.action,
                       "--config", str(config), "--cache-root", str(caches), *allocation]
        save(config, cfg)
        try:
            subprocess.run(command, stdin=subprocess.DEVNULL, env=env, check=True)
        finally:
            if (diagnostic or args.action == "run") and any(out.glob("*g/**/measurements/measurements.json")):
                from recovery_report import report
                path = base/("diagnostic-report.json" if diagnostic else "formal-report.json")
                # Keep a snapshot after each size, including any published failure record.
                summary = report(out)
                save(path, summary)
                print(f"Report through {world}g {path}", flush=True)
    if args.action == "run":
        expected = {(w, case) for w in worlds for case in CASES[w]}
        completed = {(r["world_size"],r["case_id"]) for r in (summary or {}).get("formal",[]) if r["complete"]}
        if completed != expected:
            raise RuntimeError(f"incomplete formal cases {sorted(expected-completed)} in {out}")
    print(f"Matrix directory {out}")


if __name__ == "__main__":
    main()
