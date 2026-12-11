"""Measurement identity shared by the login-node probe and training controller."""

import json
import hashlib
import sys
from pathlib import Path


def measurement_header(spec, row, root):
    run_id = row["run_id"]
    record = dict(
        schema_version=spec["schema_version"],
        method="chameleon",
        status="blocked",
        run_id=run_id,
        contract=spec["contract"],
        parallel_identity={"tp": 1, "pp": None},
        applicable_intervals_s=[row["D"]],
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
        record.update(kind="validation" if spec["case_id"] == "continuous4" else "atomic",
                      workload_id=spec["workload_id"], checkpoint_interval=spec["checkpoint_interval"],
                      config_id=hashlib.sha256(run_id.encode()).hexdigest(),
                      fault_steps=[e["inject_step"] for e in spec["faults"]],
                      lifecycle=dict(init_s=None, teardown_s=None, source=None), evidence_identity=None)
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
