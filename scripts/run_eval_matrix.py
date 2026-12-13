"""Export reference caches or run complete, layout-consistent Chameleon comparison groups."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from chameleon.contracts import stable_hash
from chameleon.eval_config import ATOMIC, check_local, workload_contract
from chameleon.eval_io import external, file_hash, read, save
from chameleon.eval_record import WORLD_SIZES, applicable_intervals, projection_record


def pair_ettr(paths, *, reference=None):
    measured = [(Path(path), read(path)) for path in paths]
    if reference:
        measured.append((Path(reference), read(reference)))
    if any(m.get("diagnostic") or m.get("kind") == "diagnostic" for _,m in measured):
        raise ValueError("diagnostic runs cannot enter ETTR comparisons")
    ref = next(((p,m) for p,m in measured if m["case_id"] == "no_fault" and m["status"] == "ok"), None)
    if ref is None:
        return
    ref_path, baseline = ref
    for path, m in measured:
        if m["status"] != "ok" or (reference and path == Path(reference)):
            continue
        if (m["layout_id"] != baseline["layout_id"] or m["evidence_identity"] != baseline["evidence_identity"]
                or workload_contract(m) != workload_contract(baseline)):
            raise ValueError("ETTR requires a matching no-fault reference")
        lifecycle = m["lifecycle"]
        steps = m["steps"]
        wall = lifecycle["init_s"] + sum(s["commit_interval_s"] for s in steps) + lifecycle["teardown_s"]
        alive = [s["alive_gpus"] for s in m["stages"]]
        alive_seconds = (lifecycle["init_s"]*alive[0] + lifecycle["teardown_s"]*alive[-1]
                         + sum(s["commit_interval_s"]*alive[s["stage"]] for s in steps))
        tokens = sum(s["tokens"] for s in steps)
        t0 = baseline["stages"][0]["t_s"]
        m.update(ettr=m["progress_highwater"] * t0 / wall, ettr_window_s=wall,
                 t_iter_0_s=t0, no_fault_reference=str(ref_path),
                 samples_per_s=sum(s["samples"] for s in steps)/wall,
                 effective_tokens_per_s=tokens/wall, effective_tokens_per_s_alive_gpu=tokens/alive_seconds)
        save(path, m)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "run", "dry-run"))
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--case-id", choices=("no_fault","single_gpu"), help="one local 8B case")
    p.add_argument("--world-size", type=int, choices=WORLD_SIZES, help="defaults to the configuration size")
    p.add_argument("--cache-root", required=True, type=Path)
    p.add_argument("--soft-root", type=Path)
    p.add_argument("--jobid")
    p.add_argument("--nodelist")
    args = p.parse_args()
    cfg = read(args.config)
    local = cfg.get("local_contract")
    check_local(cfg)
    if local and (args.action == "export" or args.soft_root):
        p.error("local 8B runs only read an existing shared cache")
    atomic = cfg.get("mode") == ATOMIC
    world = cfg.get("world_size")
    if args.world_size is not None and args.world_size != world:
        p.error("--world-size differs from the configuration")
    if atomic:
        manifest = cfg["reference_manifest"]
        if (world not in WORLD_SIZES or cfg["cluster"]["nodes"] != world // 8
                or file_hash(manifest) != cfg["manifest_sha256"] or read(manifest)["world_size"] != world):
            p.error("world size, node count or pinned manifest differs from the configuration")
    if args.soft_root:
        os.environ["SOFT_REPO"] = str(args.soft_root.resolve())
    root, caches = external(cfg["output_dir"]), external(args.cache_root)
    if args.action == "export" and args.soft_root is None:
        p.error("export needs --soft-root in the reference environment")
    local_export = not atomic and args.action == "export" and Path("/.dockerenv").is_file()
    if not atomic and not local_export and args.action in ("export","run") and not (args.jobid and args.nodelist):
        p.error("run needs an existing --jobid and --nodelist")
    groups = defaultdict(list)
    exported = set()
    allocation = []
    if args.jobid or not atomic:
        allocation.extend(["--jobid", args.jobid or "JOBID"])
    if args.nodelist or not atomic:
        allocation.extend(["--nodelist", args.nodelist or "NODELIST"])
    def command(script, action, row, cache, out):
        return ["bash", (ROOT/"scripts"/script).as_posix(), str(cfg["cluster"]["nodes"]),
                args.config.resolve().as_posix(), action, *allocation,
                *(["--dry-run"] if args.action == "dry-run" else []),
                "--", "--run-id", row["run_id"], "--cache-dir", cache.as_posix(), "--output-dir", out.as_posix()]
    specs = {row["reference_spec"]: read(row["reference_spec"]) for row in cfg["matrix"]}
    if args.case_id and (not local or not any(s["case_id"] == args.case_id for s in specs.values())):
        p.error("--case-id requires a matching local 8B row")
    for row in cfg["matrix"]:
        spec = specs[row["reference_spec"]]
        if stable_hash(spec) != row["reference_hash"] or atomic and spec["world_size"] != world:
            raise ValueError(f"reference spec or world size changed for {row['run_id']}")
        if atomic:
            applicable_intervals(spec, row["D"])
    for row in cfg["matrix"]:
        spec = specs[row["reference_spec"]]
        if args.case_id and spec["case_id"] != args.case_id:
            continue
        contract = workload_contract(spec)
        group = stable_hash([contract,spec["mode"]])
        cache = caches/f"{world}g"/spec["model_name"] if atomic else caches/stable_hash([contract,spec["train_iters"]])
        if not local and cache not in exported and (args.action == "export" or atomic and args.action == "dry-run"):
            launch = command("launch_eval.sh", "export", row, cache, root/"export-preflight"/cache.name)
            if local_export:
                launch = [sys.executable, "-m", "chameleon", "eval-export-contract", "--spec", row["reference_spec"],
                          "--soft-root", str(args.soft_root), "--output-dir", str(cache), "--reuse"]
            subprocess.run(launch, check=True)
            exported.add(cache)
        groups[group].append((row,cache))
    if args.action == "export":
        return
    for group, rows in groups.items():
        suffix = "-"+args.case_id if args.case_id else ""
        manifest = root/"groups"/(group+suffix+".json")
        evidence = read(manifest) if manifest.exists() else dict(attempts=[],comparison=[])
        if args.action == "run" and evidence["comparison"]:
            continue
        after, cohort = None, 0
        while True:
            paths, unmeasured = [], []
            upgrade = False
            for index,(row, cache) in enumerate(rows):
                out = root/"runs"/group/str(cohort)/row["run_id"]
                # A failed or blocked attempt stays immutable when the matrix is resumed.
                base = out
                retry = 0
                while (out/"measurements"/"measurements.json").is_file():
                    prior = out/"measurements"/"measurements.json"
                    if str(prior) not in evidence["attempts"] or read(prior)["status"] not in ("failed","blocked","incomplete"):
                        break
                    retry += 1
                    out = base.with_name(f"{base.name}-retry{retry}")
                launch = command("launch_dcu.sh", "eval", row, cache, out)
                if after:
                    launch.extend(["--after-recovery-oom",str(after)])
                if args.action == "dry-run":
                    if atomic:
                        spec = specs[row["reference_spec"]]
                        print(json.dumps(dict(run_id=row["run_id"], D=row["D"], world_size=world, nodes=world//8,
                                              applicable_intervals_s=applicable_intervals(spec, row["D"]),
                                              train_iters=spec["train_iters"],
                                              faults=spec["faults"], windows=spec["contract"]["steady_window"],
                                              tp=1, pp_policy="initial-8" if local else "min-feasible", gbs=spec["gbs"],
                                              recompute=spec["contract"]["recompute"])), flush=True)
                        subprocess.run(launch, check=True)
                    else:
                        print(json.dumps(launch))
                    continue
                measured = out/"measurements"/"measurements.json"
                if not measured.exists():
                    rc = subprocess.run(launch).returncode
                    if not measured.is_file():
                        raise RuntimeError(f"launcher returned {rc} without a measurement in {out}")
                result = projection_record(specs[row["reference_spec"]], row, read(measured), measured)
                if str(measured) not in evidence["attempts"]:
                    evidence["attempts"].append(str(measured))
                    save(manifest,evidence)
                if not local and result["status"]=="oom" and result["error_evidence"]["stage"]=="recovery":
                    after, cohort = measured, cohort+1
                    upgrade = True
                    break
                if atomic and row["run_id"].startswith("chameleon-14b-single_gpu-") and result["status"] != "ok":
                    raise RuntimeError(f"14b single_gpu gate {result['status']}: {measured}")
                if result["status"] not in ("ok","aborted","estimated_infeasible","oom"):
                    raise RuntimeError(f"{result['status']} in {measured}, see rank and controller logs")
                paths.append(str(measured))
                if result["status"]=="estimated_infeasible" or (result["status"]=="oom" and result["error_evidence"]["stage"]=="capacity"):
                    # No layout is available to measure any other row in this cohort.
                    unmeasured=[dict(row,reason="no feasible initial PP",evidence=str(measured)) for row,_ in rows[index+1:]]
                    break
            if upgrade:
                continue
            if args.action == "run":
                if atomic:
                    baseline = root/"groups"/(group+"-no_fault.json")
                    reference = None
                    if args.case_id == "single_gpu" and baseline.exists():
                        reference, = read(baseline)["comparison"]
                    pair_ettr(paths, reference=reference)
                save(manifest,dict(evidence,cohort=cohort,comparison=paths,unmeasured=unmeasured))
            break


if __name__ == "__main__":
    main()
