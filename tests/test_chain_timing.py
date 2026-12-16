"""Synthetic monotonic boundaries, independent of GPU clocks or a live cluster."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon.chain_report import _commit_breakdown
from chameleon.chain_run import _commit_timing, _installation


class RecoveryClockTests(unittest.TestCase):
    def test_controller_validation_does_not_inflate_worker_times(self):
        result = dict(
            joined=[dict(abort_start_s=14, comm_abort_s=1, comm_init_s=2)],
            targets=[dict(move_start_s=18, transfer_s=3, move_timers=dict(
                memory_allocate_s=.25, state_exchange_s=.75, model_rebuild_s=1, optimizer_rebuild_s=1)),
                dict(move_timers=dict(memory_allocate_s=1.5))],
            staged=[dict(group_start_s=23, group_build_s=3)],
            installed=[dict(install_start_s=498, memory_release_s=.25, barrier_start_s=499, barrier_s=1)],
            control_timing=dict(preflight_end_s=12, topology_build_s=.5, dispatch_s=13,
                                transfer_validation_s=1, staged_validation_s=471, install_check_s=501))
        parts = {}
        maxima = _installation(result, parts, 11)
        self.assertEqual(parts["harness_staged_validation_s"], 471)
        self.assertEqual(parts["harness_staged_sync_s"], 1)
        self.assertEqual(parts["memory_allocate_s"], .25)
        self.assertEqual(maxima["memory_allocate_s"], 1.5)
        self.assertEqual(math.fsum(parts.values()), 501 - 11)

    def test_io_appears_once_and_unmeasured_gap_is_preserved(self):
        clock = dict(interval_start_s=0, interval_end_s=20, compute_start_s=16,
                     replay=dict(step_sync_s=.25, update_end_s=19, commit_validation_s=.5))
        timing = dict(injection_s=4, actual_offset_s=3, exit_ready_s=5, detect_s=2, retire_s=.5)
        io = dict(write_s=.25, flush_s=.25, previous_s=.5)
        row = _commit_timing(clock, timing, dict(planning_s=8.9999), io, 15)
        row["worker_max_s"] = {}
        self.assertAlmostEqual(row["residual_s"], .0001)
        self.assertEqual(row["commit_breakdown_s"]["harness_before_prefix_s"], .5)
        self.assertEqual(_commit_breakdown(row, 20)["harness_s"], 3.75)
        row["commit_breakdown_s"]["planning_s"] += 1
        with self.assertRaises(ValueError):
            _commit_breakdown(row, 20)
        self.assertEqual(_commit_breakdown({}, 20), {})
