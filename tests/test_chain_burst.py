"""Exercise each fixed simultaneous whole-node loss at all three model sizes."""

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
from chameleon.chain_faults import BURST_SHA256, resolve_event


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

    def test_default_and_disallowed_cases(self):
        args, _, cases = chain_run.parse_args(self.jobs)
        self.assertEqual((args.model, cases), ("14b", ("A-11", "B-11")))
        for action in (["smoke"], ["primary"], ["--only", "S8"], ["errorbars"],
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
