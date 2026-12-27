"""Check simultaneous losses and model controls against the same scale contracts."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chain_run

from chameleon.chain_data import sha, verify_cache
from chameleon.chain_faults import BURST_SHA256, BURST_V3_SHA256, resolve_event


class BurstGrid(unittest.TestCase):
    def setUp(self):
        self.spec = chain_run.read(chain_run.REPO / "configs/chain_14b.json")
        self.jobs = ["--expect-sha", "a" * 40, "--jobids", "10,20"]

    def test_only_dimensions_vary_at_fixed_scale(self):
        for world, name in ((64, "S8"), (128, "S16"), (256, "S32")):
            base = chain_run.scale_config(self.spec, world)
            expected = [8*n+i for n in (1,5,9,13)[:world//64] for i in range(8)]
            for model, dimensions in (("8b", (36, 4096, 12288, 32)), ("14b", (40, 5120, 17408, 40)),
                                      ("32b", (64, 5120, 25600, 64))):
                args, size, cases = chain_run.parse_args(["primary", "--world-size", str(world),
                                                         "--only", name, "--model", model, *self.jobs])
                self.assertEqual((size, cases), (world, (name,)))
                cfg = chain_run.scale_config(self.spec, size, model=args.model)
                layers, hidden, ffn, heads = dimensions
                self.assertEqual(cfg, dict(base, model=model, num_layers=layers, hidden_size=hidden,
                                           ffn=ffn, num_heads=heads))
                with tempfile.TemporaryDirectory() as folder:
                    chain_run.write_sequence(Path(folder), name, cfg)
                    self.assertEqual(sha(Path(folder) / "sequence.json"), BURST_SHA256)
                self.assertEqual((cfg["sequence_id"], cfg["sequence_sha256"], cfg["train_iters"]),
                                 (name, BURST_SHA256, 29))
                draw, = cfg["events"]
                self.assertEqual((draw["fault_index"], draw["offset"]), (1, .20239074186485384))
                event = resolve_event(draw, range(world), range(world), world)
                self.assertEqual(event["failed_ranks"], expected)
                self.assertEqual(event["active_victims"], expected)
                with self.assertRaises(ValueError):
                    resolve_event(draw, set(range(world)) - {8}, range(world), world)

    def test_a11_model_controls_use_complete_single_gpu_streams(self):
        for world, name in ((64, "A-11-w64"), (128, "A-11-w128"), (256, "A-11")):
            base = chain_run.scale_config(self.spec, world)
            reference = chain_run.load_stream(base, name)["events"]
            for model in ("8b", "32b"):
                args, size, cases = chain_run.parse_args(["primary", "--world-size", str(world),
                                                         "--only", name, "--model", model, *self.jobs])
                self.assertEqual((args.model, size, cases), (model, world, (name,)))
                cfg = chain_run.scale_config(self.spec, size, model=args.model)
                for key in base.keys() - {"model", "num_layers", "hidden_size", "ffn", "num_heads"}:
                    self.assertEqual(cfg[key], base[key])
                with tempfile.TemporaryDirectory() as folder:
                    chain_run.write_sequence(Path(folder), name, cfg)
                    self.assertEqual(sha(Path(folder) / "sequence.json"), cfg["sequence_sha256"])
                self.assertEqual(cfg["events"], reference)
                self.assertEqual(len(reference), world // 8)
                self.assertTrue(all(e["kind"] == "single_gpu" for e in reference))
                self.assertEqual(cfg["train_iters"], 20 + 9 * (world // 8))
                self.assertEqual(cfg["gbs"], world * 4)
                self.assertEqual(cfg.get("runtime_timeout_s", 900),
                                 2400 if world == 256 and model == "32b" else 900)
                self.assertGreater(chain_run.estimated_minutes(name, world, model),
                                   chain_run.estimated_minutes(f"S{world // 8}", world, model))

    def test_four_independent_bursts_per_scale(self):
        scales = {64: (9, [1, 2, 4, 8]), 128: (17, [1, 4, 8, 16]), 256: (33, [1, 8, 16, 32])}
        for world, (single, counts) in scales.items():
            for model in ("8b", "14b", "32b"):
                for n in counts:
                    case = f"S{n}"
                    with self.subTest(world=world, model=model, case=case), tempfile.TemporaryDirectory() as folder:
                        args, size, cases = chain_run.parse_args(["primary", "--world-size", str(world), "--model",
                                                                 model, "--burst-v3", "--only", case, *self.jobs])
                        self.assertTrue(args.burst_v3)
                        self.assertEqual((size, cases), (world, (case,)))
                        cfg = chain_run.scale_config(self.spec, world, model=model)
                        cfg["sequence_sha256"] = BURST_V3_SHA256
                        chain_run.write_sequence(Path(folder), case, cfg)
                        self.assertEqual(sha(Path(folder) / "sequence.json"), BURST_V3_SHA256)
                        self.assertEqual(cfg["train_iters"], 29)
                        self.assertEqual(cfg["events"], chain_run.load_stream(cfg, case)["events"])
                        draw, = cfg["events"]
                        self.assertEqual((draw["fault_index"], draw["offset"]), (1, .20239074186485384))
                        self.assertEqual(draw["kind"], {1: "single_gpu", 2: "multi_gpu", 4: "multi_gpu",
                                                        8: "node_failure"}.get(n, "multi_node_failure"))
                        event = resolve_event(draw, range(world), range(world), world)
                        targets = [single] if n == 1 else [8 + i % 8 + 32 * (i // 8) for i in range(n)]
                        self.assertEqual(event["failed_ranks"], targets)
                        self.assertEqual(event["cumulative_lost"], n)
                        self.assertEqual(cfg.get("runtime_timeout_s", 900),
                                         2400 if world == 256 and model == "32b" else 900)

    def test_burst_v3_rejects_wrong_scale_unpinned_or_ambiguous_runs(self):
        for args in ([], ["smoke"], ["--only", "A-11"], ["--world-size", "64", "--only", "S16"],
                     ["--world-size", "128", "--only", "S2"], ["--world-size", "256", "--only", "S4"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                chain_run.parse_args([*args, "--burst-v3", *self.jobs])
        cfg = chain_run.scale_config(self.spec, 64)
        cfg["sequence_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "unpinned"):
            chain_run.load_stream(cfg, "S8")

    def test_v2_suite_cannot_be_resumed_as_v3(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            suite = root / "chameleon-chain-w64-old"
            suite.mkdir()
            chain_run.save(suite / "suite.json", dict(commit="a" * 40, world_size=64, cases=["S8"]))
            argv = ["chain_run.py", "--world-size", "64", "--burst-v3", "--only", "S8", "--resume", str(suite),
                    *self.jobs]
            with patch.object(sys, "argv", argv), patch("socket.gethostname", return_value="zz-login02"), \
                    patch.dict("os.environ", TMUX="test"), patch.multiple(chain_run, RUNS=root, check_checkout=lambda _: None,
                                                                        check_space=lambda: None), \
                    self.assertRaisesRegex(ValueError, "same commit, model"):
                chain_run.main()

    def test_default_and_disallowed_cases(self):
        args, _, cases = chain_run.parse_args(self.jobs)
        self.assertEqual((args.model, cases), ("14b", ("A-11", "B-11")))
        for action in (["smoke"], ["primary"], ["--only", "S8"], ["errorbars"], ["--only", "B-11"],
                       ["--world-size", "64", "--only", "A-11-w128"], ["--only", "A-22"],
                       ["--world-size", "64", "--only", "S16"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                chain_run.parse_args([*action, "--model", "32b", *self.jobs])

    def test_resume_must_match_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            suite = root / "chameleon-chain-w256-8b-old"
            suite.mkdir()
            chain_run.save(suite / "suite.json", dict(commit="a" * 40, world_size=256, model="8b", cases=["S32"]))
            argv = ["chain_run.py", "--model", "32b", "--only", "S32", "--resume", str(suite), *self.jobs]
            with patch.object(sys, "argv", argv), patch("socket.gethostname", return_value="zz-login02"), \
                    patch.dict("os.environ", TMUX="test"), patch.multiple(chain_run, RUNS=root, check_space=lambda: None,
                                                                        check_checkout=lambda _: None), \
                    self.assertRaisesRegex(ValueError, "same commit, model"):
                chain_run.main()

    def test_shared_cache_is_always_the_14b_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {}
            for key in ("tokens", "labels", "loss_mask", "position_ids", "sample_ids"):
                path = root / (key + ".npy")
                path.touch()
                files[key] = sha(path)
            for name in ("effective.json", "manifest.json", "t0_diff.json", "samples.json"):
                (root / name).touch()
            cfg = chain_run.scale_config(self.spec, 64, model="32b")
            cfg.update(cache=folder, sample_cycle=128)
            for source in ("14b", "32b"):
                ref = dict(model_name=source, seed=1234, gbs=128, padded_vocab_size=152576, split="98,1,1")
                meta = dict(reference_contract=ref, seq=2048, files=files, count=128, batch_sha256=["one"])
                (root / "cache.json").write_text(json.dumps(meta))
                sums = root / "SHA256SUMS"
                sums.write_text("".join(f"{sha(p)}  {p.name}\n" for p in root.iterdir() if p != sums))
                cfg.update(sums_sha256=sha(sums), cache_sha256=sha(root / "cache.json"))
                if source == "14b":
                    self.assertEqual(verify_cache(cfg)["count"], 128)
                else:
                    with self.assertRaisesRegex(ValueError, "sample contract"):
                        verify_cache(cfg)
