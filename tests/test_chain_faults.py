"""CPU handoff checks for mapping one frozen draw to a physical target."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chameleon.chain_faults import load_stream, map_fault, resolve_event


class FaultMappingTests(unittest.TestCase):
    def test_soft_handoff_vectors(self):
        # SOFT 5358fc66, docs/handoff_faults_v2.md
        self.assertEqual(map_fault(range(64), "single_gpu", 0.12857020276919962), [9])
        self.assertEqual(map_fault([14, 1, 3, 9], "single_gpu", .5), [9])
        active = [0, 7, 9, 13, 16, 23]
        self.assertEqual(map_fault(active, "node_failure", .5), list(range(16, 24)))
        row = resolve_event({"kind": "node_failure", "u": .5}, active, set(range(24)) - {19}, 24)
        self.assertEqual(row["previously_failed_ranks"], [19])
        self.assertEqual(row["failed_ranks"], [16, 17, 18, 20, 21, 22, 23])
        self.assertEqual(row["active_victims"], [16, 23])
        self.assertEqual(row["idle_victims"], [17, 18, 20, 21, 22])
        self.assertEqual(row["cumulative_lost"], 8)

    def test_smoke_maps_second_draw_against_committed_workers(self):
        first, second = load_stream({"world_size": 16}, "smoke")["events"]
        self.assertEqual(map_fault(range(16), first["kind"], first["u"]), [7])
        self.assertEqual(map_fault(set(range(16)) - {7}, second["kind"], second["u"]), [9])
        self.assertEqual(map_fault([1, 2, 3, 4, *range(8, 16)], second["kind"], second["u"]), [10])

    def test_single_uses_sorted_active_physical_ranks_except_zero(self):
        active = [31, 0, 12, 24, 2]
        self.assertEqual(map_fault(active, "single_gpu", 0.), [2])
        self.assertEqual(map_fault(active, "single_gpu", .5), [24])
        self.assertEqual(map_fault(active, "single_gpu", math.nextafter(1., 0.)), [31])
        self.assertEqual(map_fault([0, 2, 5, 12, 31], "single_gpu", .5), [12])

    def test_node_draw_counts_each_active_node_once_except_node_zero(self):
        active = [0, 6, 8, 9, 10, 29]
        self.assertEqual(map_fault(active, "node_failure", 0.), list(range(8, 16)))
        self.assertEqual(map_fault(active, "node_failure", .5), list(range(24, 32)))

    def test_partial_node_is_not_redrawn_and_losses_are_distinct(self):
        active = {0, 6, 8, 9, 10, 25, 29}
        alive = set(range(32)) - {7, 24, 30}
        draw = dict(fault_index=4, kind="node_failure", u=.75, offset=.4)
        row = resolve_event(draw, active, alive, 32)
        self.assertEqual(row["target_ranks"], list(range(24, 32)))
        self.assertEqual(row["previously_failed_ranks"], [24, 30])
        self.assertEqual(row["failed_ranks"], [25, 26, 27, 28, 29, 31])
        self.assertEqual(row["active_victims"], [25, 29])
        self.assertEqual(row["idle_victims"], [26, 27, 28, 31])
        self.assertEqual(row["active_count_before"], 7)
        self.assertEqual(row["cumulative_lost"], 9)
        self.assertEqual(row["lost_fraction"], 9/32)
        self.assertEqual([row["u"], row["offset"]], [.75, .4])

    def test_invalid_draw_or_empty_pool_stops(self):
        for active, kind, u in [([0], "single_gpu", .5), ([0, 7], "node_failure", .5),
                                ([0, 9], "single_gpu", 1.), ([0, 9], "node_failure", -.1)]:
            with self.subTest(active=active, kind=kind, u=u), self.assertRaises(ValueError):
                map_fault(active, kind, u)


if __name__ == "__main__":
    unittest.main()
