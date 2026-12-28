"""CPU-only Mistral contracts, real TP1 metadata, and synthetic commit evidence."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chain_run

from chameleon import chain_run as controller
from chameleon.chain_data import digest, sha, verify_arrays, verify_cache
from chameleon.chain_faults import BURST_V3_SHA256, BURST_V4_SHA256, burst_contract, load_stream, scale_config
from chameleon.chain_report import PHASES, reduce_run
from chameleon.eval_io import read, save
from chameleon.qwen import MistralConfig, QwenStage

SPEC = read(chain_run.REPO / "configs/chain_14b.json")
JOBS = ["--expect-sha", "a" * 40, "--jobid", "10"]
MODELS = {
    "m7b": (64, 32, 4096, 14336, 32768, 1000000, (1, 2, 4, 8)),
    "m12b": (128, 40, 5120, 14336, 131072, 1000000, (1, 4, 8, 16)),
    "m24b": (256, 40, 5120, 32768, 131072, 100000000, (1, 8, 16, 32)),
}


@pytest.mark.parametrize("model,n", [(model, n) for model, m in MODELS.items() for n in m[-1]])
def test_mistral_burst_grid(tmp_path, model, n):
    world, layers, hidden, ffn, vocab, theta, _ = MODELS[model]
    case = f"S{n}"
    args, size, cases = chain_run.parse_args(["primary", "--world-size", str(world), "--model", model,
                                             "--burst-v4", "--only", case, *JOBS])
    assert (size, cases, args.initial_pp) == (world, (case,), 32)
    cfg = scale_config(SPEC, world, model=model, initial_pp=args.initial_pp)
    chain_run.write_sequence(tmp_path, case, cfg)
    assert cfg["sequence_sha256"] == sha(tmp_path / "sequence.json") == BURST_V4_SHA256
    assert cfg["events"] == burst_contract(digest=BURST_V3_SHA256)["scales"][str(world)]["cases"][case]
    assert (cfg["initial_steps"], cfg["train_iters"], cfg["gbs"]) == (6, 15, world*4)
    assert (cfg["tp"], cfg["dp"], cfg["pp"]) == (1, world//32, 32)
    assert (cfg["num_layers"], cfg["hidden_size"], cfg["ffn"], cfg["vocab_size"]) == (layers, hidden, ffn, vocab)
    assert (cfg["rope_theta"], cfg["qk_layernorm"], cfg["eps"], cfg["dropout"]) == (theta, False, 1e-5, .1)
    assert cfg["cache"].endswith(f"/soft_samples_{model}_s1234_n192000_v4")
    assert "cache_sha256" not in cfg and "sums_sha256" not in cfg
    topo = controller.topology(cfg)
    assert topo.config.family == "mistral" and topo.config.rope_theta == theta
    stage = QwenStage(topo.config, ("blocks.0",), "meta", torch.bfloat16)
    attn = stage.blocks["0"].attention
    assert attn.q.weight.shape == (32*128, hidden) and attn.o.weight.shape == (hidden, 32*128)
    assert attn.k.weight.shape == attn.v.weight.shape == (8*128, hidden)
    assert isinstance(attn.q_norm, torch.nn.Identity) and isinstance(attn.k_norm, torch.nn.Identity)
    assert len(list(stage.parameters())) == 9


def test_mistral_pp_and_contract_checks():
    cfg = scale_config(SPEC, 64, model="m7b", initial_pp=16)
    assert (cfg["pp"], cfg["dp"], cfg["gbs"]) == (16, 4, 256)
    for key, value in (("qk_layernorm", True), ("initial_steps", 20), ("train_iters", 29), ("vocab_size", 152576),
                       ("rope_theta", 10000), ("cache", SPEC["cache"]), ("sequence_sha256", BURST_V3_SHA256)):
        with pytest.raises(ValueError):
            load_stream(dict(cfg, **{key: value}), "S1")
    base = ["--burst-v4", "--world-size", "64", "--model", "m7b", "--only", "S1"]
    for args in (base[1:], base[:-2], base + ["--burst-v3"], base + ["--initial-pp", "0"],
                 base + ["--initial-pp", "3"], base + ["--initial-pp", "64"], base[:-1] + ["S16"],
                 base[:4] + ["m12b", "--only", "S1"], ["--initial-pp", "32"], ["--burst-v4", "--only", "S1"]):
        with pytest.raises(SystemExit):
            chain_run.parse_args([*args, *JOBS])


def test_mistral_rope_independent_query_width():
    config = MistralConfig(19, 10, 1, 2, 12, 1, 4, 8, "", 15, 1e-5, dropout=0, rope_theta=1e8)
    model = QwenStage(config, ("blocks.0",), "cpu", torch.float32)
    x = torch.ones(1, 1, 3, 4)
    angle = torch.arange(3)[:, None] * torch.tensor([1., .0001])
    expected = torch.cat((angle.cos()-angle.sin(), angle.cos()+angle.sin()), dim=-1)
    torch.testing.assert_close(model.blocks["0"].attention.rotate(x)[0, 0], expected)
    tokens = torch.randn(1, 3, 10, requires_grad=True)
    model(tokens).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_mistral_export_verified_and_pinned(tmp_path):
    cfg = scale_config(SPEC, 64, model="m7b")
    cfg.update(cache=str(tmp_path), sample_cycle=128, sequence_length=4)
    files = {}
    for name in ("tokens", "labels", "loss_mask", "position_ids", "sample_ids"):
        data = np.arange(128) if name == "sample_ids" else np.ones((128, 4))
        path = tmp_path / (name + ".npy")
        np.save(path, data.astype("<f4" if name == "loss_mask" else "<i8"))
        files[name] = sha(path)
    for name in ("effective.json", "manifest.json", "t0_diff.json", "samples.json"):
        (tmp_path / name).touch()
    manifest = tmp_path / "SHA256SUMS"
    for model in ("14b", "m7b"):
        ref = dict(model_name=model, seed=1234, gbs=128, padded_vocab_size=32768, split="98,1,1")
        save(tmp_path / "cache.json", dict(reference_contract=ref, seq=4, files=files, count=128, batch_sha256=["one"]))
        manifest.write_text("".join(f"{sha(p)}  {p.name}\n" for p in tmp_path.iterdir() if p != manifest))
        if model == "14b":
            with pytest.raises(ValueError, match="sample contract"):
                verify_cache(cfg)
    receipt = verify_cache(cfg)
    assert receipt["cache_sha256"] == sha(tmp_path / "cache.json") and receipt["sums_sha256"] == sha(manifest)
    cfg.update(receipt)
    verify_arrays(cfg)
    np.save(tmp_path / "labels.npy", np.full((128, 4), 32768, dtype="<i8"))
    with pytest.raises(ValueError, match="vocabulary"):
        verify_arrays(cfg)
    with pytest.raises(ValueError, match="checksum"):
        verify_cache(cfg)


@pytest.mark.parametrize("steady", [[3, 3, 3], [5, 3, 3, 3, 3, 3]])
def test_mistral_commit_window_and_replay(tmp_path, monkeypatch, steady):
    cfg = scale_config(SPEC, 64, model="m7b")
    chain_run.write_sequence(tmp_path, "S2", cfg)
    initial = controller.topology(cfg)
    table = {k: cfg[k] for k in ("model", "sequence_id", "sequence_sha256", "initial_steps", "gbs",
                                 "mtti_s", "lr_decay_iters", "budget_gib")}
    table.update(initial_layout=controller.layout(initial), padded_vocab_size=cfg["vocab_size"], initial_pp=32,
                 events=[], planned_faults=1, fault_stream_version=4)
    gbs = cfg["gbs"]
    samples = [[i] for i in range(gbs*15)]
    hashes = [digest(samples[i:i+128]) for i in range(0, len(samples), 128)]
    save(tmp_path / "measurements/shared_samples.json", dict(cache_sha256="fixture", batch_sha256=hashes))
    ready = [dict(worker=w, clock_id="clock", memory_bytes=1, device="cpu", pid=w.rank) for w in initial.ranks]
    rt = SimpleNamespace(ready=ready, state=initial.state, topology=initial, device="cpu", clock=0.)
    durations = [10, 10, 10, 1, 3, 2, 30, 6, 4, *steady]

    def train_step():
        i = rt.state.committed_global_step + 1
        start = rt.clock
        rt.clock += durations[i-1]
        reports = []
        for rank in range(len(rt.topology.ranks)):
            p, s = rt.topology.location(rank)
            batch = rt.topology.micro_batches(rt.state, p) if s == 0 else ()
            reports.append(dict(interval_start_s=start, interval_end_s=rt.clock, compute_start_s=start,
                                loss_global_sum=1., global_sample_count=gbs, learning_rate=1e-5,
                                consumed_samples=[samples[j] for j, in batch]))
        rt.state = replace(rt.state, committed_global_step=i)
        return dict(step_id=i, reports=reports)

    def inject(failure, offset, reference):
        assert failure.committed_global_step == 6 and reference == 2
        assert rt.topology.micro_batches(rt.state, 0)[0] == (6*gbs,)
        return dict(injection_s=rt.clock+offset*reference, actual_offset_s=offset*reference,
                    exit_ready_s=rt.clock+1., prefix_microbatches=1)

    def recover(rt, failure, timing, profile, cache, cfg, parts):
        # A single complete surviving replica for the synthetic timing trace.
        survivors = (initial.ranks[0], *initial.ranks[33:])
        workers = tuple(replace(w, rank=i, generation=1) for i, w in enumerate(survivors))
        rt.state = replace(rt.state, workers=workers, generation=1)
        rt.topology = replace(initial, state=rt.state)
        assert rt.topology.micro_batches(rt.state, 0)[0] == (6*gbs,)
        parts["harness_fault_report_s"] = 0.
        phases = {k: 0. for k in PHASES if k != "recovery_step_wall_s"}
        return dict(policy="dynamic", layout=controller.layout(rt.topology)), phases, [], {}, 0.

    rt.train_step, rt.inject_prefix = train_step, inject
    monkeypatch.setattr(controller, "choose_and_recover", recover)
    monkeypatch.setattr(controller, "_commit_timing", lambda *args: {})
    with (tmp_path / "measurements/events.jsonl").open("w") as stream:
        controller.measure(rt, cfg, table, None, None, stream, hashes)
    report = reduce_run(tmp_path, table)
    assert report["status"] == "ok", report.get("failure_reason")
    assert report["Q0"] == gbs / 2 and report["t0"]["windows"]["from_4"]["n"] == 3
    assert report["t0"]["steps_2_6_s"] == durations[1:6]
    assert len(report["steps"]) == 9 + len(steady)
    assert report["steps"][6]["sample_start"] == 6*gbs
    fault, = report["faults"]
    assert fault["iteration"] == 7 and fault["reference_step_s"] == 2
    assert fault["aftershock_s"] == [6, 4] and fault["t_k"] == steady
    assert fault["high_cv"] == (len(steady) == 6)
    table["initial_steps"] = 20
    assert reduce_run(tmp_path, table)["status"] == "failed"
