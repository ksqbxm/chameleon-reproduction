"""Replay the immutable SOFT e2b5d5c smoke tarball with the Chameleon reducer."""
import argparse
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon.chain_report import reduce_run


def check(archive):
    with tempfile.TemporaryDirectory() as directory, tarfile.open(archive, "r:gz") as data:
        root = Path(directory)
        meta = root / "measurements"
        meta.mkdir()
        for name in ("events.jsonl", "shared_samples.json"):
            (meta / name).write_bytes(data.extractfile("smoke/run/measurements/" + name).read())
        table = json.load(data.extractfile("smoke/run/measurements/decision_table.json"))
        result = reduce_run(root, table)
        expected = json.load(data.extractfile("smoke/run/chain_summary.json"))
    if result["status"] != "ok" or expected["status"] != "ok" or len(expected["faults"]) != 2:
        raise ValueError(result.get("failure_reason", "expected a successful two-fault SOFT smoke"))
    for observed, reference in zip(result["faults"], expected["faults"], strict=True):
        if any(observed[k] != reference[k] for k in ("fault_index", "iteration")):
            raise ValueError("fault index or recovery step differs")
        fields = ("R_wall_s", "observed_step_s", "R_eq_s")
        errors = [abs(observed[k]-reference[k]) for k in fields]
        errors.extend(abs(a-b) for a, b in zip(observed["t_k"], reference["t_k"], strict=True))
        if any(not math.isfinite(d) or d > .001 for d in errors):
            raise ValueError(f"replay differs by over 1 ms at fault {reference['fault_index']}: {errors}")
        print(f"step {observed['iteration']} R_wall={observed['R_wall_s']:.9f} "
              f"median={observed['observed_step_s']:.9f} R_eq={observed['R_eq_s']:.9f} "
              f"max_error_ms={max(errors)*1000:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive)
