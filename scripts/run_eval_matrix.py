"""Export reference caches or run complete, layout-consistent Chameleon comparison groups."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from chameleon.contracts import stable_hash
from chameleon.eval_config import workload_contract
from chameleon.eval_data import external, read, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "run", "dry-run"))
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--cache-root", required=True, type=Path)
    p.add_argument("--soft-root", type=Path)
    p.add_argument("--jobid")
    p.add_argument("--nodelist")
    args = p.parse_args()
    cfg = read(args.config)
    root, caches = external(cfg["output_dir"]), external(args.cache_root)
    if args.action == "export" and args.soft_root is None:
        p.error("export needs --soft-root in the reference environment")
    if args.action == "run" and not (args.jobid and args.nodelist):
        p.error("run needs an existing --jobid and --nodelist")
    groups = defaultdict(list)
    for row in cfg["matrix"]:
        spec = read(row["reference_spec"])
        if stable_hash(spec) != row["reference_hash"]:
            raise ValueError(f"reference spec changed for {row['run_id']}")
        contract = workload_contract(spec)
        group = stable_hash([contract,spec["mode"]])
        cache = caches/stable_hash([contract,spec["train_iters"]])
        if args.action == "export" and not (cache/"cache.json").exists():
            subprocess.run([sys.executable,"-m","chameleon","eval-export-contract","--spec",row["reference_spec"],
                            "--soft-root",str(args.soft_root),"--output-dir",str(cache)],check=True)
        groups[group].append((row,cache))
    if args.action == "export":
        return
    for group, rows in groups.items():
        manifest = root/"groups"/(group+".json")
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
                launch = ["bash", str(ROOT/"scripts"/"launch_dcu.sh"), str(cfg["cluster"]["nodes"]),
                          str(args.config.resolve()), "eval", "--jobid",args.jobid or "JOBID",
                          "--nodelist",args.nodelist or "NODELIST","--","--run-id",row["run_id"],
                          "--cache-dir",str(cache),"--output-dir",str(out)]
                if after:
                    launch.extend(["--after-recovery-oom",str(after)])
                if args.action == "dry-run":
                    print(json.dumps(launch))
                    continue
                measured = out/"measurements"/"measurements.json"
                if not measured.exists():
                    rc = subprocess.run(launch).returncode
                    if not measured.is_file():
                        raise RuntimeError(f"launcher returned {rc} without a measurement in {out}")
                result = read(measured)
                if result["run_id"]!=row["run_id"] or result["applicable_intervals_s"]!=[row["D"]]:
                    raise ValueError(f"unexpected measurement in {out}")
                if str(measured) not in evidence["attempts"]:
                    evidence["attempts"].append(str(measured))
                    save(manifest,evidence)
                if result["status"]=="oom" and result["error_evidence"]["stage"]=="recovery":
                    after, cohort = measured, cohort+1
                    upgrade = True
                    break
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
                save(manifest,dict(evidence,cohort=cohort,comparison=paths,unmeasured=unmeasured))
            break


if __name__ == "__main__":
    main()
