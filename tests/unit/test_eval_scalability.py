"""Chameleon CPU fixtures for the proposed four-size SOFT v4 interface."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from chameleon import eval_cli, eval_config, eval_run
from chameleon.contracts import stable_hash
from chameleon.eval_io import read, save
from chameleon.eval_record import applicable_intervals, measurement_header, projection_record
from test_eval_atomic import FixtureRuntime, SCRIPTS


REFERENCE = [600, 1800, 3600, 7200, 30960, 78480]


def reference_manifest(root, world):
    runs = []
    for case in ("no_fault", "single_gpu"):
        fault = case == "single_gpu"
        faults = [dict(event_id=0, iteration=2, inject_step=3, kill_ranks=[13])] if fault else []
        contract = dict(world_size=world, gbs=world, seq_length=2048, recompute=None,
                        mtbf_s=REFERENCE, fault_trace_hash=stable_hash(faults),
                        measurement_semantics="atomic256", steady_window=[[], [5,6,7]] if fault else [[3,4,5]])
        spec = dict(schema_version=4, mode="atomic256", world_size=world, model_name="8b", method="soft",
                    model={"tp":4,"pp":4}, case_id=case, repeat_id=0, seed=1234, fault_seed=1234,
                    gbs=world, recompute=False, train_iters=7 if fault else 5, faults=faults,
                    checkpoint_interval=20, contract=contract, workload_id=stable_hash(contract),
                    output_dir=str(root/"soft-runs"/case), env={"RCCL_DELAY_UNLINK_SHM":"1"})
        source = root/(case+".json")
        save(source, dict(spec, config_id=stable_hash(spec)))
        runs.append(str(source))
    manifest = root/"manifest.json"
    save(manifest, dict(mode="atomic256", schema_version=4, world_size=world, runs=runs, output_dir=str(root)))
    return manifest


@pytest.mark.parametrize("world", [32, 64, 128, 256])
def test_applicable_intervals_accepts_scaled_contract(world):
    expected = [d * 256 // world for d in REFERENCE]
    spec = dict(mode="atomic256", world_size=world, contract={"mtbf_s": expected})
    assert applicable_intervals(spec, 1800) == expected


def test_applicable_intervals_rejects_mixed_scales():
    mixed = [REFERENCE[0] * 8, *REFERENCE[1:]]
    spec = dict(mode="atomic256", world_size=32, contract={"mtbf_s": mixed})
    with pytest.raises(ValueError, match="mtbf_s"):
        applicable_intervals(spec, 1800)


@pytest.fixture
def external_contract(tmp_path, monkeypatch):
    # Only the producer's external validation and the printed dry-run probe are fixtures.
    # No copy of the evolving SOFT schema is maintained in this repo.
    producer = tmp_path/"reference-reader"/"experiments"/"e2e_eval"
    producer.mkdir(parents=True)
    (producer/"config.py").write_text("def validate_spec(spec):\n    assert spec['schema_version'] == 4\n")
    (producer/"preflight.py").write_text(
        "def idle_command(job, hosts, count): return ['srun', '--overlap', '-N', count]\n"
        "def select_idle(*args): raise AssertionError('dry-run attempted allocation')\n")
    monkeypatch.setenv("SOFT_REPO", str(producer.parents[1]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("PYTHON", Path(sys.executable).as_posix())


@pytest.mark.parametrize("world", [32, 64, 128])
def test_small_matrix_cli_and_physical_writer(tmp_path, monkeypatch, external_contract, world):
    manifest = reference_manifest(tmp_path/"ref", world)
    output = tmp_path/"matrix"
    args = ["eval-config", "--manifest", str(manifest), "--output-dir", str(output)]
    eval_cli.main(args + ["--world-size", str(world)])
    cfg = read(output/"config.json")
    assert eval_config.generate(manifest, None, None, output, dry=True) == cfg
    assert cfg["world_size"] == world and cfg["cluster"]["nodes"] == world//8
    assert len(cfg["matrix"]) == 2
    decision = NS(plan=NS(policy="fixture"), derivation={"candidates":[]})
    monkeypatch.setattr(eval_run, "DecisionCenter", lambda *a, **kw:NS(precompute_dynamic=lambda *a, **kw:[]))
    def choose(center, state, profile, duration, now, record):
        assert duration == 1800
        record["interval_s"] = duration
        return decision
    monkeypatch.setattr(eval_run, "select_in_window", choose)
    for row in cfg["matrix"]:
        spec = read(row["reference_spec"])
        out = tmp_path/row["run_id"]
        m = measurement_header(spec, row, out)
        m["evidence_identity"] = {"sample_anchors":{}}
        eval_run.measure(FixtureRuntime(spec), spec, row["D"], {"identity":"fixture"}, 1, out, m)
        assert projection_record(spec, row, m, out/"measurements/measurements.json") is m
        assert m["status"] == "ok" and m["progress_highwater"] == spec["train_iters"]
        assert m["policy_interval_s"] == 1800
        assert m["applicable_intervals_s"] == [d*256//world for d in REFERENCE]
        assert [s["window_iterations"] for s in m["stages"]] == spec["contract"]["steady_window"]
        if spec["faults"]:
            assert m["recoveries"][0]["failed_ranks"] == [13]
            assert m["recoveries"][0]["wall_s"] > 0 and m["stages"][1]["t_s"] > 0
            assert m["continuous_policy"] == {"rule":"all_survivors"}
            assert m["stages"][1]["active_gpus"] == world-1
            with pytest.raises(ValueError, match="active_ranks"):
                projection_record(spec, row, dict(m, recoveries=[dict(m["recoveries"][0], active_ranks=[13])]), out)
            with pytest.raises(ValueError, match="continuous_policy"):
                projection_record(spec, row, dict(m, continuous_policy={"rule":"rank_trace","trace_hash":"wrong"}), out)
        with pytest.raises(ValueError, match="intervals"):
            projection_record(spec, row, dict(m, applicable_intervals_s=[1800]), out)

    caches = tmp_path/"cache"
    for directory in ("8b", "256g/8b"):
        save(caches/directory/"cache.json", {"existing":256})
    driver = [sys.executable, "-S", str(SCRIPTS/"run_eval_matrix.py"), "dry-run",
              "--cache-root", str(caches), "--config", str(output/"config.json")]
    result = subprocess.run(driver + ["--world-size", str(world)], capture_output=True,
                            encoding="utf-8", timeout=120, check=True)
    launches = result.stdout.splitlines()
    exports = [line for line in launches if "eval-export-contract" in line]
    trains = [line for line in launches if " supervise " in line]
    assert len(exports) == 1 and len(trains) == 2
    assert all(f"/{world}g/8b" in line for line in exports + trains)
    assert all(f"{world//8}-sorted-idle-nodes" in line for line in trains)
    assert not (caches/f"{world}g").exists()
    assert all(read(caches/d/"cache.json") == {"existing":256} for d in ("8b", "256g/8b"))
    assert {json.loads(line)["world_size"] for line in launches if line.startswith("{")} == {world}


def test_atomic_matrix_forwards_explicit_allocation(tmp_path, external_contract):
    output = tmp_path/"matrix"
    eval_config.generate(reference_manifest(tmp_path/"ref", 32), 32, None, output)
    # Stop at the selection boundary before the launcher can start a Slurm step.
    eval_config.reference_config().with_name("preflight.py").write_text(
        "idle_command = None\n"
        "def select_idle(directory, count, job, hosts):\n"
        "    raise ValueError(f'fixture probe received {count} {job} {hosts}')\n")
    result = subprocess.run(
        [sys.executable, str(SCRIPTS/"run_eval_matrix.py"), "run", "--config", str(output/"config.json"),
         "--cache-root", str(tmp_path/"cache"), "--jobid", "12345", "--nodelist", "node[01-04]"],
        capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    probe, = output.glob("runs/**/preflight/result.json")
    assert read(probe) == {"status": "blocked", "issues": ["fixture probe received 4 12345 node[01-04]"]}


def test_matrix_rejects_inconsistent_size_before_export(tmp_path, monkeypatch, external_contract):
    manifest = reference_manifest(tmp_path/"ref", 32)
    with pytest.raises(ValueError, match="world size"):
        eval_config.generate(manifest, 64, None, tmp_path/"bad", dry=True)
    cfg = eval_config.generate(manifest, None, None, tmp_path/"matrix")
    path = Path(cfg["output_dir"])/"config.json"
    script = str(SCRIPTS/"run_eval_matrix.py")
    args = [script, "export", "--soft-root", os.environ["SOFT_REPO"], "--config", str(path),
            "--cache-root", str(tmp_path/"cache")]
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw:pytest.fail("started an export"))
    monkeypatch.setattr(sys, "argv", args + ["--world-size", "64"])
    with pytest.raises(SystemExit):
        runpy.run_path(script, run_name="__main__")
    monkeypatch.setattr(sys, "argv", args)
    save(path, dict(cfg, cluster=dict(cfg["cluster"], nodes=32)))
    with pytest.raises(SystemExit):
        runpy.run_path(script, run_name="__main__")
    last = cfg["matrix"][-1]
    foreign = dict(read(last["reference_spec"]), world_size=128)
    save(last["reference_spec"], foreign)
    last["reference_hash"] = stable_hash(foreign)
    save(path, cfg)
    with pytest.raises(ValueError, match="world size"):
        runpy.run_path(script, run_name="__main__")


def test_export_isolated_by_world_in_a_shared_cache_root(tmp_path, monkeypatch, external_contract):
    cache = tmp_path/"cache"
    save(cache/"8b"/"cache.json", {"old":True})
    save(cache/"256g"/"8b"/"cache.json", {"world_size":256})
    before = {p:p.read_bytes() for p in cache.rglob("cache.json")}
    destinations = []
    def export(argv, *, check):
        path = Path(argv[argv.index("--cache-dir")+1])
        destinations.append(path)
        if not (path/"cache.json").exists():
            save(path/"cache.json", {"world_size":world})
    monkeypatch.setattr(subprocess, "run", export)
    script = str(SCRIPTS/"run_eval_matrix.py")
    for world in (32, 64, 128, 256):
        manifest = reference_manifest(tmp_path/str(world)/"ref", world)
        cfg = eval_config.generate(manifest, world, "8b", manifest.parent/"matrix")
        monkeypatch.setattr(sys, "argv", [script, "export", "--config", str(Path(cfg["output_dir"])/"config.json"),
                                          "--cache-root", str(cache), "--soft-root", os.environ["SOFT_REPO"]])
        runpy.run_path(script, run_name="__main__")
    assert destinations == [cache/f"{n}g"/"8b" for n in (32,64,128,256)]
    assert all(p.read_bytes() == contents for p, contents in before.items())


@pytest.mark.parametrize("previously_imported", [False, True])
def test_verified_legacy_export_preserves_raw_record(tmp_path, monkeypatch, previously_imported):
    manifest = reference_manifest(tmp_path/"ref", 256)
    spec = read(read(manifest)["runs"][1])
    row = dict(D=1800, run_id="chameleon-8b-single_gpu-atomic256-r0-D1800", reference_hash=stable_hash(spec))
    run = tmp_path/"old"
    raw_path = run/"measurements"/"measurements.json"
    old = measurement_header(spec, row, run)
    old.pop("policy_interval_s")
    old.update(applicable_intervals_s=[1800], status="ok", layout_id="fixture",
               evidence_identity={"synthetic":True}, continuous_policy={"rule":"all_survivors"},
               recoveries=[dict(failed_ranks=[13], active_ranks=[r for r in range(256) if r != 13],
                                interval_s=1800, policy="synthetic")])
    save(raw_path, old)
    original = raw_path.read_bytes()
    save(run/"manifest.json", dict(reference=dict(row, D=600)))
    with pytest.raises(ValueError, match="provenance"):
        projection_record(spec, row, old, raw_path)
    save(run/"manifest.json", dict(reference=row))
    with pytest.raises(ValueError, match="decision"):
        projection_record(spec, row, dict(old, recoveries=[dict(old["recoveries"][0], interval_s=600)]), raw_path)
    group = tmp_path/"group.json"
    save(group, dict(attempts=[str(raw_path)], comparison=[str(raw_path)]))
    imports = manifest.parent/"imports"
    if previously_imported:
        save(imports/"original.json", old)
    def consume(argv, *, check):
        if argv[2] == "import-measurements":
            exported = read(argv[argv.index("--input")+1])
            intervals = exported["applicable_intervals_s"]
            assert intervals == ([d for d in REFERENCE if d != 1800] if previously_imported else REFERENCE)
            assert exported["policy_interval_s"] == 1800 and exported["continuous_policy"] == old["continuous_policy"]
            save(imports/"exported.json", exported)
    monkeypatch.setattr(subprocess, "run", consume)
    for _ in range(2):
        eval_cli.report_groups(tmp_path, manifest, [group], no_plots=True)
    assert read(raw_path.with_name("measurements.scalability.json"))["applicable_intervals_s"] == REFERENCE
    assert raw_path.read_bytes() == original
