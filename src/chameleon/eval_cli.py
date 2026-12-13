"""Public commands for the external SOFT baseline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .contracts import stable_hash
from .eval_config import check_reference_evidence, generate, workload_contract
from .eval_data import external, read, save
from .eval_record import POLICY_INTERVAL_S, WORLD_SIZES, applicable_intervals, projection_record


def report_groups(soft_root, manifest_path, groups, no_plots):
    tool=soft_root/"experiments"/"e2e_eval"/"eval.py"
    manifest=read(manifest_path)
    output=external(manifest["output_dir"])
    specs=[read(p) for p in manifest["runs"]]
    comparison, coverage, layouts = [], [], {}
    previous_imports = {p: read(p) for p in (output/"imports").glob("*.json")}
    retained = []
    keys=("model_name","world_size","case_id","repeat_id","mode")
    for name in groups:
        group=read(name)
        for skipped in group.get("unmeasured",[]):
            s=read(skipped["reference_spec"])
            coverage.append(dict(measurement=None,comparison=False,status="not_run",group=str(name),
                                 run_id=skipped["run_id"],applicable_intervals_s=applicable_intervals(s, skipped["D"]),
                                 reason=skipped["reason"],evidence=skipped["evidence"],
                                 **{k:s[k] for k in keys}))
        selected=set(group["comparison"])
        if not selected.issubset(group["attempts"]):
            raise ValueError(f"comparison contains unrecorded attempts in {name}")
        for path in group["attempts"]:
            m=read(path)
            reference=next((s for s in specs if s["method"]=="soft" and all(s[k]==m[k] for k in keys)
                            and s["contract"]==m["contract"]),None)
            if m["method"]!="chameleon" or reference is None:
                raise ValueError(f"attempt differs from SOFT workload: {path}")
            # A pre-layout failure has no observed TP/PP/DP tuple for the v4 importer.
            included=path in selected and (m["mode"] != "atomic256" or m["layout_id"] is not None)
            import_path = path
            export = m
            advertised = m["applicable_intervals_s"]
            if included and m["mode"] == "atomic256":
                row = dict(run_id=m["run_id"], D=POLICY_INTERVAL_S, reference_hash=stable_hash(reference))
                export = projection_record(reference, row, m, path)
                advertised = export["applicable_intervals_s"]
                if export is not m:
                    import_path = Path(path).with_name("measurements.scalability.json")
                    save(import_path, export)
                    if m in previous_imports.values():
                        # The old import already owns its D slot. Import only the five new slots.
                        if export.get("continuous_policy") != m.get("continuous_policy"):
                            raise ValueError("old imported D=1800 slot lacks its survivor policy; "
                                             "import the full verified export in a fresh SOFT output directory")
                        retained.append(m)
                        export = dict(export, applicable_intervals_s=[
                            d for d in export["applicable_intervals_s"] if d not in m["applicable_intervals_s"]])
                        import_path = Path(path).with_name("measurements.additional-intervals.json")
                        save(import_path, export)
            coverage.append(dict(measurement=path,comparison=included,group=str(name),
                                 **{k:m[k] for k in (*keys,"run_id","layout_id","status")},
                                 applicable_intervals_s=advertised,
                                 parallel_identity=m["parallel_identity"],error_evidence=m.get("error_evidence"),
                                 issues=m.get("issues",[]),capacity_trials=[
                                     {k:r[k] for k in ("layout_id","pp","status","error_evidence","directory","source") if k in r}
                                     for r in m.get("pp_search",[])]))
            if included:
                comparison.append((import_path,export,reference))
    save(output/"coverage"/"chameleon-coverage.json",coverage)
    for path,m,reference in comparison:
        if m["status"] in ("ok","aborted"):
            check_reference_evidence(reference,m["evidence_identity"])
        cohort=stable_hash([workload_contract(m),m["mode"]])
        if m["layout_id"] is not None and layouts.setdefault(cohort,m["layout_id"])!=m["layout_id"]:
            raise ValueError(f"inconsistent frozen layout in comparison: {path}")
    # SOFT simulates every imported row, including any left from previous reports.
    selected_rows=[m for _,m,_ in comparison] + retained
    for path, previous in previous_imports.items():
        if previous["method"]=="chameleon" and previous not in selected_rows:
            raise ValueError(f"existing Chameleon import outside selected comparison: {path}")
    for path,_,_ in comparison:
        subprocess.run([sys.executable,str(tool),"import-measurements","--manifest",str(manifest_path),"--input",str(path)],check=True)
    for sub in ("simulate","report"):
        subprocess.run([sys.executable,str(tool),sub,"--manifest",str(manifest_path),*(["--no-plots"] if no_plots else [])],check=True)


def main(argv):
    parser=argparse.ArgumentParser(prog="chameleon")
    commands=parser.add_subparsers(dest="command",required=True)
    conf=commands.add_parser("eval-config")
    conf.add_argument("--manifest",help="omit to use the local 32/64-device 8B contract")
    conf.add_argument("--world-size",type=int,choices=WORLD_SIZES,help="defaults to the SOFT manifest size")
    conf.add_argument("--model",choices=("8b","14b","32b"))
    conf.add_argument("--pp-policy",choices=("min-feasible",),default="min-feasible")
    conf.add_argument("--dry-run",action="store_true")
    exp=commands.add_parser("eval-export-contract")
    exp.add_argument("--spec",required=True)
    exp.add_argument("--soft-root",required=True)
    exp.add_argument("--reuse",action="store_true",help="verify and reuse a published cache")
    run=commands.add_parser("eval")
    run.add_argument("--config",required=True)
    run.add_argument("--run-id",required=True)
    run.add_argument("--cache-dir",required=True)
    run.add_argument("--after-recovery-oom",type=Path)
    run.add_argument("--inter-fault-duration-s",type=float)
    run.add_argument("--faults",type=Path)
    run.add_argument("--dry-run",action="store_true")
    debug=run.add_mutually_exclusive_group()
    debug.add_argument("--debug-validate-state",action="store_true",help="untimed recovery hash validation only")
    debug.add_argument("--debug-force-rerouting",type=Path,metavar="FORMAL_MEASUREMENTS",
                       help="diagnostic only, after a formal 32g single_gpu dynamic selection")
    for cmd in (conf,exp,run):
        cmd.add_argument("--output-dir",required=True,type=Path)
    report=commands.add_parser("eval-report")
    report.add_argument("--soft-root",type=Path,required=True)
    report.add_argument("--manifest",type=Path,required=True)
    report.add_argument("--groups",type=Path,nargs="+",required=True)
    report.add_argument("--no-plots",action="store_true")
    args=parser.parse_args(argv)
    if args.command=="eval-config":
        matrix=generate(args.manifest,args.world_size,args.model,args.output_dir,args.dry_run)
        print(json.dumps(matrix))
    elif args.command=="eval-export-contract":
        if not Path("/.dockerenv").is_file():
            parser.error("eval-export-contract requires the reference Docker container")
        from .eval_data import export_reference, verify_cache
        from .eval_run import load_workload
        try:
            manifest = export_reference(args.spec,args.soft_root,args.output_dir)
        except FileExistsError:
            if not args.reuse:
                raise
            out = external(args.output_dir)
            verify_cache(out)
            load_workload(read(args.spec),out)
            manifest = out/"cache.json"
        print(manifest)
    elif args.command=="eval-report":
        report_groups(args.soft_root,args.manifest,args.groups,args.no_plots)
    else:
        from .cluster import ClusterLauncher
        from .eval_run import run
        cfg=read(args.config)
        row=next((r for r in cfg["matrix"] if r["run_id"]==args.run_id),None)
        if row is None or args.inter_fault_duration_s not in (None,row["D"]):
            parser.error("run-id or D does not match generated matrix")
        out=external(args.output_dir)
        if args.faults:
            actual=read(args.faults)["faults"]
            ref=read(row["reference_spec"])["faults"]
            if [(r["iteration"],r["kill_ranks"]) for r in actual]!=[(r["iteration"],r["kill_ranks"]) for r in ref]:
                parser.error("fault file differs from SOFT reference")
        if args.dry_run:
            print(json.dumps(dict(**row,output_dir=str(out),nodes=cfg["cluster"]["nodes"])))
            return 0
        cluster=cfg["cluster"]
        launcher=ClusterLauncher(cluster["nodes"],host=os.environ.get("CHAMELEON_CONTROLLER_HOST"),
             timeout_s=cluster["timeout_s"],artifact_dir=str(out/"control"))
        try:
            launcher.start()
            result=run(args.config,args.run_id,args.cache_dir,out,launcher,args.after_recovery_oom,
                       debug_validate_state=args.debug_validate_state,debug_force_rerouting=args.debug_force_rerouting)
        finally:
            shutdown=launcher.close()
        if not shutdown["clean"]:
            raise RuntimeError("incomplete cluster shutdown, see control/shutdown.json")
        print(json.dumps({"status":result["status"],"output":str(out)}))
        observed = ("ok","aborted") if cfg.get("mode") == "atomic256" else ("ok",)
        return 0 if result["status"] in observed else 1
    return 0
