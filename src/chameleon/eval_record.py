"""Measurement identity shared by the login-node probe and training controller."""

import json
import hashlib
import sys
from pathlib import Path


WORLD_SIZES = (32, 64, 128, 256)
REFERENCE_INTERVALS = (600, 1800, 3600, 7200, 30960, 78480)
POLICY_INTERVAL_S = 1800


def applicable_intervals(spec, policy_interval):
    if spec["mode"] != "atomic256":
        return [policy_interval]
    world = spec["world_size"]
    if world not in WORLD_SIZES or policy_interval != POLICY_INTERVAL_S:
        raise ValueError("atomic projection requires a supported world size and D=1800 policy")
    expected = [d * 256 // world for d in REFERENCE_INTERVALS]
    if spec["contract"]["mtbf_s"] not in (list(REFERENCE_INTERVALS), expected):
        raise ValueError("SOFT mtbf_s must match the reference or world-size-scaled intervals")
    return expected


def survivor_policy(spec, recoveries):
    """The native recovery installs every surviving physical worker in its new topology."""
    failed = spec["faults"][0]["kill_ranks"]
    if len(recoveries) != 1 or recoveries[0]["failed_ranks"] != failed:
        raise ValueError("single_gpu recovery differs from the physical fault in the spec")
    expected = set(range(spec["world_size"])) - set(failed)
    ranks = recoveries[0].get("active_ranks")
    if (not isinstance(ranks, list) or not all(type(r) is int for r in ranks)
            or len(ranks) != len(expected) or set(ranks) != expected):
        raise ValueError("single_gpu active_ranks contradict the native all_survivors policy")
    return {"rule": "all_survivors"}


def needs_rerouting_diagnostic(formal, spec):
    """Require an actual decision. A later migration OOM must not hide the selected policy."""
    if (formal.get("diagnostic") or formal.get("kind") != "atomic" or formal.get("status") not in ("ok","failed","oom")
            or formal.get("method") != "chameleon" or spec["world_size"] != 32
            or spec["case_id"] != "single_gpu" or spec["model_name"] != "8b"
            or any(formal.get(k) != spec[k] for k in ("world_size","model_name","case_id","contract","workload_id"))
            or len(formal.get("recoveries",[])) != 1
            or formal["progress_highwater"] < spec["faults"][0]["iteration"]):
        raise ValueError("expected a formal 32g 8B single_gpu decision")
    if formal["status"]=="ok":
        survivor_policy(spec, formal["recoveries"])
        if (formal["progress_highwater"] != spec["train_iters"]
                or [s["window_iterations"] for s in formal["stages"]] != spec["contract"]["steady_window"]):
            raise ValueError("incomplete formal progress or windows")
    rec, = formal["recoveries"]
    if (rec["iteration"] != spec["faults"][0]["iteration"] or rec.get("policy") not in ("rerouting", "dynamic")
            or rec["failed_ranks"] != spec["faults"][0]["kill_ranks"]
            or [r["policy"] for r in rec.get("candidates",[]) if r["selected"]] != [rec["policy"]]):
        raise ValueError("missing or inconsistent formal policy selection")
    return rec["policy"] == "dynamic"


def projection_record(spec, row, measured, path):
    """Verify fresh output or derive a projection copy from a pinned historical run."""
    if measured.get("diagnostic") or measured.get("kind") == "diagnostic":
        raise ValueError("diagnostic runs cannot enter a comparison")
    if measured["run_id"] != row["run_id"]:
        raise ValueError("measurement run_id differs from the matrix")
    expected = applicable_intervals(spec, row["D"])
    advertised = measured["applicable_intervals_s"]
    if spec["mode"] != "atomic256":
        if advertised != expected:
            raise ValueError("measurement interval differs from the matrix")
        return measured
    if (measured["contract"] != spec["contract"] or measured["world_size"] != spec["world_size"]
            or measured["workload_id"] != spec["workload_id"] or measured["case_id"] != spec["case_id"]):
        raise ValueError("measurement differs from the SOFT reference workload")
    legacy = (spec["world_size"] == 256 and advertised == [POLICY_INTERVAL_S]
              and "policy_interval_s" not in measured)
    if legacy:
        original = json.loads((Path(path).parent.parent / "manifest.json").read_text(encoding="utf-8"))
        if any(original["reference"].get(k) != row[k] for k in ("D", "run_id", "reference_hash")):
            raise ValueError("legacy measurement lacks matching D=1800 run provenance")
    elif advertised != expected or measured.get("policy_interval_s") != POLICY_INTERVAL_S:
        raise ValueError("measurement projection intervals or policy D differ from the matrix")
    for rec in measured["recoveries"]:
        if ("interval_s" in rec or legacy and "policy" in rec) and rec.get("interval_s") != POLICY_INTERVAL_S:
            raise ValueError("observed recovery decision differs from D=1800")
    result = dict(measured, applicable_intervals_s=expected, policy_interval_s=row["D"]) if legacy else measured
    if measured["case_id"] == "single_gpu" and measured["status"] == "ok":
        policy = survivor_policy(spec, measured["recoveries"])
        if legacy and "continuous_policy" not in result:
            result["continuous_policy"] = policy
        elif result.get("continuous_policy") != policy:
            raise ValueError("continuous_policy differs from the observed survivor set")
    return result


def measurement_header(spec, row, root):
    run_id = row["run_id"]
    record = dict(
        schema_version=spec["schema_version"],
        method="chameleon",
        status="blocked",
        run_id=run_id,
        contract=spec["contract"],
        parallel_identity={"tp": 1, "pp": None},
        applicable_intervals_s=applicable_intervals(spec, row["D"]),
        checkpoint_interval=1,
        config_id=run_id,
        layout_id=None,
        progress_highwater=0,
        steps=[],
        stages=[],
        issues=[],
        source_run=str(root),
        recoveries=[],
        **{k: spec[k] for k in ("model_name", "world_size", "case_id", "repeat_id", "mode", "seed", "fault_seed")},
    )
    if spec["mode"] == "atomic256":
        record.update(policy_interval_s=row["D"], kind="validation" if spec["case_id"] == "continuous4" else "atomic",
                      workload_id=spec["workload_id"], checkpoint_interval=spec["checkpoint_interval"],
                      config_id=hashlib.sha256(run_id.encode()).hexdigest(),
                      fault_steps=[e["inject_step"] for e in spec["faults"]],
                      lifecycle=dict(init_s=None, teardown_s=None, source=None), evidence_identity=None)
    if row.get("diagnostic"):
        record.update(kind="diagnostic", diagnostic=row["diagnostic"])
    return record


if __name__ == "__main__":
    # Login-node export when the device probe prevents the container from starting.
    config, run_id, out = sys.argv[1:]
    root = Path(out)
    row = next(r for r in json.loads(Path(config).read_text(encoding="utf-8"))["matrix"] if r["run_id"] == run_id)
    spec = json.loads(Path(row["reference_spec"]).read_text(encoding="utf-8"))
    probe = json.loads((root / "preflight/result.json").read_text(encoding="utf-8"))
    if probe["status"] != "blocked":
        raise ValueError("missing blocked probe")
    result = measurement_header(spec, row, root)
    result["issues"] = probe["issues"]
    dest = root / "measurements/measurements.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
