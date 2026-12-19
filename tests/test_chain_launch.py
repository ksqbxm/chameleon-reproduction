"""Exercise Slurm launch and cleanup with local pipes and process doubles only."""
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import launch_chain as launcher
import cross_job_smoke as smoke


class ChainLaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config.json").touch()
        self.placement = {"c": dict(jobid="20", ip="10.0.0.3"),
                          "b": dict(jobid="10", ip="10.0.0.2"),
                          "a": dict(jobid="20", ip="10.0.0.1")}
        self.cfg = dict(nodes=["a", "b", "c"], world_size=24, image="test", cache=str(self.root))
        self.popen = self.enterContext(patch.object(subprocess, "Popen"))
        self.cancel = self.enterContext(patch.object(subprocess, "run"))
        self.enterContext(patch.object(launcher.secrets, "token_hex", return_value="shared-key"))

    def step(self, host, job, number, code=0):
        line = launcher.step_receipt("shared-key", host, job, number)
        proc = Mock(stdout=StringIO(line + "\n"))
        proc.poll.return_value = proc.wait.return_value = code
        return proc

    def test_one_step_per_job_shared_head_and_global_host_order(self):
        self.popen.side_effect = [self.step("a", "20", "0"), self.step("b", "10", "7")]
        launcher.launch(self.root, self.cfg, self.placement)
        self.assertEqual(self.popen.call_count, 2)
        for call, job, subset in zip(self.popen.call_args_list, ("20", "10"), ("a,c", "b")):
            cmd = call.args[0]
            self.assertEqual(cmd[0], "srun")
            self.assertNotIn("--cross-job-smoke", cmd)
            self.assertIn("--jobid=" + job, cmd)
            self.assertIn("--nodelist=" + subset, cmd)
            self.assertEqual(cmd[cmd.index("--node")+1], "10.0.0.1")
            self.assertEqual(cmd[cmd.index("--nodelist")+1], "a,b,c")
            self.assertEqual(call.kwargs["env"]["CHAMELEON_CHAIN_KEY"], "shared-key")
            self.assertEqual(call.kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual([self.placement[h]["step_id"] for h in self.cfg["nodes"]], ["0", "7", "0"])
        self.cancel.assert_not_called()

    def test_cross_job_probe_runs_in_both_containers_and_failure_blocks_agent(self):
        self.cfg.update(sequence_id="smoke", nodes=["a", "b"], world_size=16)
        del self.placement["c"]
        self.popen.side_effect = [self.step("a", "20", "0"), self.step("b", "10", "7")]
        launcher.launch(self.root, self.cfg, self.placement)
        self.cancel.side_effect = subprocess.CalledProcessError(1, "cross_job_smoke.py")
        for index, step in enumerate(self.popen.call_args_list):
            cmd = step.args[0]
            self.assertIn("--cross-job-smoke", cmd)
            argv = cmd[cmd.index(str(launcher.SCRIPT)):] + ["--container"]
            with patch.object(sys, "argv", argv), patch.object(launcher.os, "umask"), \
                    patch.dict(launcher.os.environ, CHAMELEON_NODE_INDEX=str(index)), \
                    self.assertRaises(subprocess.CalledProcessError):
                launcher.main()
            self.assertTrue(self.cancel.call_args.args[0][2].endswith("cross_job_smoke.py"))
            self.assertTrue(self.cancel.call_args.kwargs["check"])
            self.assertNotIn("env", self.cancel.call_args.kwargs)
        self.assertEqual(self.popen.call_count, 2)
        self.popen.side_effect = [self.step("a", "20", "1")]
        self.placement["b"]["jobid"] = "20"
        launcher.launch(self.root, self.cfg, self.placement)
        self.assertNotIn("--cross-job-smoke", self.popen.call_args.args[0])

    def test_local_task_zero_on_second_job_uses_global_node_index(self):
        self.popen.side_effect = [self.step("a", "20", "0"), self.step("b", "10", "7")]
        launcher.launch(self.root, self.cfg, self.placement)
        cmd = self.popen.call_args_list[1].args[0]
        env = dict(SLURMD_NODENAME="b", SLURM_JOB_ID="10", SLURM_STEP_ID="7",
                   SLURM_PROCID="0", CHAMELEON_CHAIN_KEY="shared-key")
        with patch.dict(launcher.os.environ, env), patch.object(launcher.os, "execvp") as execute, \
                patch.object(sys, "argv", cmd[cmd.index(str(launcher.SCRIPT)):]), \
                patch.object(sys, "stdout", new_callable=StringIO) as output:
            launcher.main()
            self.assertEqual(output.getvalue().strip(), launcher.step_receipt("shared-key", "b", "10", "7"))
        command = execute.call_args.args[1]
        self.assertIn("CHAMELEON_NODE_INDEX=1", command)
        self.assertIn("CHAMELEON_CONTROLLER_HOST=10.0.0.1", command)
        self.assertIn("CHAMELEON_CHAIN_KEY", command)

    def test_docker_channel_limit_only_for_256_global_ranks(self):
        args = Mock(jobid="10", node="10.0.0.1", output_dir=self.root, cache_dir=self.root, image="test")
        env = dict(SLURM_JOB_ID="10", SLURM_STEP_ID="7", SLURM_PROCID="1", SLURM_NNODES="2")
        for world in (256, 128, 64, 16):
            hosts = [f"n{i:02d}" for i in range(world // 8)]
            with self.subTest(world=world), patch.dict(launcher.os.environ, env, SLURMD_NODENAME=hosts[-1]), \
                    patch.object(launcher.os, "execvp") as execute:
                launcher.on_node(args, hosts)
                cmd = execute.call_args.args[1]
                flags = [v for k, v in zip(cmd, cmd[1:]) if k == "-e" and v.startswith("NCCL_MAX_NCHANNELS")]
                self.assertEqual(flags, ["NCCL_MAX_NCHANNELS=16"] if world == 256 else [])

    def test_failed_step_cancels_only_running_peer(self):
        peer = self.step("a", "20", "3", code=None)
        failed = self.step("b", "10", "7", code=23)
        stopped = Event()
        peer.wait.side_effect = lambda timeout=None: 1 if stopped.wait(5) else 0
        self.cancel.side_effect = lambda *args, **kwargs: stopped.set()
        self.popen.side_effect = [peer, failed]
        with self.assertRaisesRegex(RuntimeError, "exited 23"):
            launcher.launch(self.root, self.cfg, self.placement)
        self.cancel.assert_called_once_with(["scancel", "--signal=TERM", "20.3"], stdin=subprocess.DEVNULL,
                                            check=True, timeout=10)
        peer.terminate.assert_not_called()
        failed.terminate.assert_not_called()

    def test_untrusted_receipts_never_authorize_scancel(self):
        for line in ("", launcher.step_receipt("wrong-key", "a", "20", "3"),
                     launcher.step_receipt("shared-key", "a", "20", "batch"),
                     launcher.step_receipt("shared-key", "a", "40", "3"),
                     launcher.step_receipt("shared-key", "b", "20", "3")):
            with self.subTest(line=line), patch.object(launcher, "time") as clock:
                clock.monotonic.side_effect = range(0, 100, 10)
                proc = Mock(stdout=StringIO(line))
                proc.wait.return_value = 0
                proc.poll.return_value = None
                confirmed = {}
                with self.assertRaises((ValueError, RuntimeError)):
                    launcher.watch(proc, "20", ["a"], "shared-key", confirmed)
                launcher.cancel_running({"20": proc}, confirmed)
                self.cancel.assert_not_called()
                proc.terminate.assert_called_once_with()


class CollectiveTests(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.dist = self.torch.distributed
        self.log = Mock()
        self.output = self.enterContext(patch.object(sys, "stdout", new_callable=StringIO))
        self.enterContext(patch.dict(sys.modules, {"torch": self.torch, "torch.distributed": self.dist}))
        self.enterContext(patch.object(smoke.cluster, "tcp_store"))

    def test_all_ranks_validate_world_and_only_local_zero_reduce_in_pair(self):
        for rank in range(16):
            self.torch.reset_mock()
            pair = rank in (0, 8)
            self.torch.tensor.return_value.item.side_effect = [136, 10] if pair else [136]
            smoke.worker(rank % 8, rank // 8, "host", 30001, self.log)
            self.torch.cuda.set_device.assert_called_once_with(rank % 8)
            init = self.dist.init_process_group.call_args
            self.assertEqual((init.args[0], init.kwargs["rank"], init.kwargs["world_size"]), ("nccl", rank, 16))
            self.dist.new_group.assert_called_once_with(ranks=[0, 8], backend="nccl", timeout=smoke.TIMEOUT)
            groups = [call.kwargs["group"] for call in self.dist.all_reduce.call_args_list]
            self.assertEqual(groups, [None, self.dist.new_group.return_value] if pair else [None])
            self.assertEqual(self.torch.cuda.synchronize.call_count, 2 * len(groups))
            for call in self.torch.tensor.call_args_list:
                self.assertEqual(call.args[0], [rank+1])
                self.assertEqual(call.kwargs["device"], "cuda")
            self.dist.destroy_process_group.assert_called_once()
        self.log.write_text.assert_called_once()
        self.assertEqual(self.log.write_text.call_args.args[0].count("rank0_elapsed_ms="), 2)
        self.assertEqual(self.output.getvalue(), self.log.write_text.call_args.args[0])

    def test_wrong_sum_fails_on_either_node_without_evidence(self):
        for rank, sums in ((1, [135]), (8, [136, 9])):
            self.torch.tensor.return_value.item.side_effect = sums
            with self.assertRaisesRegex(RuntimeError, f"rank {rank}: expected"):
                smoke.worker(rank % 8, rank // 8, "host", 30001, self.log)
        self.assertEqual(self.dist.destroy_process_group.call_count, 2)
        self.log.write_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
