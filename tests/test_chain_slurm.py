"""CPU-only preflight with simulated Slurm and check_idle.py output."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chain_run
from chameleon.chain_slurm import select_nodes


class ChainSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.status = {"10": "RUNNING|1-01:00:00", "20": "RUNNING|01:00:00"}
        self.nodes = {"10": ["z02", "z01"], "20": ["a03", "a02", "a01"]}
        self.busy = set()
        self.probes = []
        self.queries = []
        self.after_probe = {}

    def command(self, argv, **kwargs):
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        if argv[0] == "squeue":
            job, = [v.split("=")[1] for v in argv if v.startswith("--jobs=")]
            self.queries.append(job)
            output = "99|RUNNING|UNLIMITED|12|other\n"  # must never be considered
            if job in self.status:
                output += f"{job}|{self.status[job]}|{len(self.nodes[job])}|hosts{job}\n"
        else:
            self.assertEqual(argv[0], "srun")
            job, = [v.split("=")[1] for v in argv if v.startswith("--jobid=")]
            self.assertIn("hosts" + job, argv)
            self.assertEqual(argv[-2], "--probe")
            self.assertTrue(argv[-1].endswith("/check_idle.py"))
            self.probes.append(job)
            self.status.update(self.after_probe)
            output = "".join(f"{node} {'BUSY' if node in self.busy else 'TRUE_IDLE'}\n"
                             for node in self.nodes[job])
            output += "".join(f"CHAMELEON_IP {node} 10.0.{job}.{int(node[1:])}\n"
                              for node in self.nodes[job] if node != "a14r4n15")
        return subprocess.CompletedProcess(argv, 0, output, "")

    def expand(self, argv, **kwargs):
        self.assertEqual(argv[:3], ["scontrol", "show", "hostnames"])
        return "\n".join(self.nodes[argv[3].removeprefix("hosts")])

    def choose(self, count=2, jobs=("10", "20"), preferred=(), split=False):
        with patch("subprocess.run", side_effect=self.command), \
                patch("subprocess.check_output", side_effect=self.expand), \
                contextlib.redirect_stdout(io.StringIO()):
            return select_nodes(self.root, jobs, count, 3600, preferred, split)

    def test_only_requested_job_even_if_squeue_returns_others(self):
        with self.assertRaises(ValueError):
            self.choose(jobs=("30",))
        self.assertEqual(self.queries, ["30"])
        self.assertEqual(self.probes, [])

    def test_explicit_list_required_and_single_job_compatible(self):
        base = ["smoke", "--expect-sha", "a"*40]
        args, world, _ = chain_run.parse_args(base + ["--jobid", "10"])
        self.assertEqual((args.jobids, world, args.margin_minutes), (["10"], 16, 30))
        args, _, _ = chain_run.parse_args(base + ["--jobids", "20,10", "--split-smoke"])
        self.assertEqual(args.jobids, ["20", "10"])
        for bad in ([], ["--jobid", "10", "--jobids", "20,30"], ["--jobid", "10,20"],
                    ["--jobids", "10,10"], ["--jobids", "10", "--split-smoke"]):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                chain_run.parse_args(base + bad)

    def test_non_running_too_short_and_unknown_never_probed(self):
        for status in ("PENDING|UNLIMITED", "RUNNING|59:59", "RUNNING|NOT_SET"):
            with self.subTest(status=status):
                self.status["10"] = status
                self.assertEqual(list(self.choose()), ["a01", "a02"])
        self.assertEqual(self.probes, ["20"] * 3)

    def test_shortfall_filled_in_priority_order_and_globally_sorted(self):
        self.busy = {"z01", "a01"}
        selected = self.choose()
        self.assertEqual(list(selected), ["a02", "z02"])
        self.assertEqual(selected["z02"]["jobid"], "10")
        self.assertEqual(selected["z02"]["remaining_s"], 90000)
        self.assertEqual(selected["a02"]["jobid"], "20")
        self.assertEqual(selected["a02"]["ip"], "10.0.20.2")
        self.assertEqual(selected["a02"]["remaining_s"], 3600)
        self.nodes["10"].reverse()
        self.nodes["20"].reverse()
        self.assertEqual(list(self.choose()), list(selected))
        self.assertEqual(list(self.choose(jobs=("20", "10"))), ["a02", "a03"])

    def test_busy_and_bad_nodes_excluded_after_probe(self):
        self.nodes["10"].append("a14r4n15")
        self.busy = {"z02"}
        with self.assertRaises(ValueError):
            self.choose(jobs=("10",))
        probe = json.loads((self.root / "preflight/probe.json").read_text())
        self.assertIn("a14r4n15 TRUE_IDLE", probe["jobs"]["10"]["stdout"])

    def test_time_budget_rechecked_after_idle_probe(self):
        self.after_probe["10"] = "RUNNING|59:59"
        self.assertEqual(list(self.choose()), ["a01", "a02"])
        self.assertEqual(self.probes, ["10", "20"])

    def test_previous_nodes_reused_if_still_idle(self):
        self.status["20"] = "RUNNING|UNLIMITED"
        selected = self.choose(preferred=["a03", "a02"])
        self.assertEqual(list(selected), ["a02", "a03"])
        self.assertIsNone(selected["a02"]["remaining_s"])
        self.busy = {"a02"}
        self.assertNotIn("a02", self.choose(preferred=["a03", "a02"]))

    def test_split_smoke_requires_a_node_from_each_allocation(self):
        self.assertEqual(list(self.choose()), ["z01", "z02"])
        self.assertEqual(list(self.choose(split=True)), ["a01", "z01"])
        self.busy = set(self.nodes["10"])
        with self.assertRaises(ValueError):
            self.choose(split=True)

    def test_split_smoke_success_marker_requires_archived_gpu_check(self):
        self.status["20"] = "RUNNING|01:17:00"
        argv = ["chain_run.py", "smoke", "--jobids", "10,20", "--split-smoke", "--expect-sha", "a"*40]

        def launch(root, run, placement):
            self.assertEqual(run["estimate_minutes"], 47)
            chain_run.save(root / "provenance.json", {})
            chain_run.save(root / "chain_summary.json",
                           dict(status="ok", sequence_id="smoke", world_size=16,
                                sequence_sha256=run["sequence_sha256"], faults=run["events"]))
            for path in ("report.md", "faults.csv", "measurements/decision_table.json",
                         "measurements/events.jsonl", "calibration/profile.json"):
                (root / path).touch()
            if evidence:
                (root / "logs/cross-job-nccl.log").write_text("world 136, pair 10")

        with patch.multiple(chain_run, RUNS=self.root, check_checkout=lambda _: None,
                            check_space=lambda: None, verify_cache=lambda _: {}, launch=launch), \
                patch("socket.gethostname", return_value="zz-login02"), patch.dict(os.environ, TMUX="test"), \
                patch("subprocess.run", side_effect=self.command), patch("subprocess.check_output", side_effect=self.expand), \
                patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as output:
            evidence = False
            with self.assertRaisesRegex(ValueError, "cross-job-nccl.log"):
                chain_run.main()
            self.assertNotIn("Verified cross-job smoke", output.getvalue())
            evidence = True
            chain_run.main()
            self.assertTrue(output.getvalue().endswith("SMOKE OK\nVerified cross-job smoke\n"))

    def test_32_nodes_reused_across_commands_and_change_archived(self):
        self.nodes = {"10": [f"z{i:02}" for i in range(1, 14)], "20": [f"a{i:02}" for i in range(1, 23)]}
        runs = []

        def launch(root, run, placement):
            runs.append(root)
            self.assertEqual(len(run["nodes"]), 32)
            for row in placement.values():
                row["step_id"] = "7"
            chain_run.save(root / "provenance.json", dict(nodes=run["nodes"], commit=run["commit"]))
            chain_run.save(root / "chain_summary.json",
                           dict(status="ok", sequence_id=run["sequence_id"], world_size=256,
                                sequence_sha256=run["sequence_sha256"], faults=run["events"]))
            for path in ("report.md", "faults.csv", "measurements/decision_table.json",
                         "measurements/events.jsonl", "calibration/profile.json"):
                (root / path).touch()

        def run(action, jobs):
            argv = ["chain_run.py", *action, "--expect-sha", "a"*40, "--jobids", jobs,
                    "--estimate-minutes", "50", "--margin-minutes", "10"]
            with patch.object(sys, "argv", argv):
                chain_run.main()

        with patch.multiple(chain_run, RUNS=self.root, check_checkout=lambda _: None,
                            check_space=lambda: None, verify_cache=lambda _: {}, launch=launch), \
                patch("socket.gethostname", return_value="zz-login02"), patch.dict(os.environ, TMUX="test"), \
                patch("subprocess.run", side_effect=self.command), patch("subprocess.check_output", side_effect=self.expand), \
                contextlib.redirect_stdout(io.StringIO()):
            run(["t0"], "10,20")
            run(["--only", "A-11"], "20,10")
            self.busy = {"z01"}
            run(["--only", "B-11"], "10,20")
        original, same, changed = runs
        self.assertEqual(chain_run.read(original / "config.json")["nodes"], chain_run.read(same / "config.json")["nodes"])
        with tarfile.open(changed.with_name(changed.name + ".tar.gz")) as archive:
            meta = json.load(archive.extractfile(changed.name + "/provenance.json"))
            report = archive.extractfile(changed.name + "/report.md").read().decode()
        self.assertTrue(meta["baseline"]["nodes_changed"])
        self.assertTrue(meta["previous"]["nodes_changed"])
        self.assertNotIn("z01", meta["slurm"])
        self.assertEqual(meta["slurm"]["a20"]["jobid"], "20")
        self.assertEqual(meta["slurm"]["a20"]["remaining_s"], 3600)
        self.assertEqual(meta["slurm"]["z02"]["step_id"], "7")
        self.assertIn("节点组合有变化", report)


if __name__ == "__main__":
    unittest.main()
