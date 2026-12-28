"""Verify one ownership scan per recovery, including rerouting holes."""

import unittest
from types import SimpleNamespace

from chameleon.runtime import _Topology


class CountedTopology(_Topology):
    calls = 0

    @property
    def module_owners(self):
        self.calls += 1
        return super().module_owners


class StagedOwnershipTests(unittest.TestCase):
    def test_256_minus_32_builds_one_map_for_all_states(self):
        target = CountedTopology()
        layout = [[f"blocks.{i}", f"blocks.{i+1}"] for i in range(0, 64, 2)]
        layout[0].insert(0, "embedding")
        layout[-1].extend(("final_norm", "lm_head"))
        target.layouts = [layout] * 7
        target.pipeline_ranks = [list(range(i, i + 32)) for i in range(0, 224, 32)]
        dense = {f"physical-{255-i}": i for i in range(224)}
        names = {module: [f"{module}.p{i}" for i in range(11 if module.startswith("blocks.") else 1)]
                 for stage in layout for module in stage}
        descriptors = [SimpleNamespace(module_id=module, parameter_name=name, kind=kind)
                       for module, params in names.items() for name in params
                       for kind in ("parameter", "master", "step", "exp_avg", "exp_avg_sq")]
        staged = [dict(worker=SimpleNamespace(worker_id=worker),
                       parameter_names=[name for module in layout[i % 32] for name in names[module]])
                  for worker, i in reversed(dense.items())]
        self.assertEqual(len(descriptors), 3535)
        target.validate_staged_parameters(staged, dense, descriptors)
        self.assertEqual(target.calls, 1)
        staged[0]["parameter_names"].pop()
        with self.assertRaisesRegex(RuntimeError, "parameter ownership"):
            target.validate_staged_parameters(staged, dense, descriptors)

    def test_rerouting_holes_do_not_add_owners(self):
        target = CountedTopology()
        target.layouts = [(["a"], ["b"])] * 2
        target.pipeline_ranks = [(None, 1), (0, 2)]
        required = [SimpleNamespace(module_id=m, parameter_name=m) for m in "ab"]
        staged = [dict(worker=SimpleNamespace(worker_id=i), parameter_names=[m])
                  for i, m in enumerate("abb")]
        target.validate_staged_parameters(staged, {i: i for i in range(3)}, required)
        staged[1]["parameter_names"].append("a")
        with self.assertRaisesRegex(RuntimeError, "parameter ownership"):
            target.validate_staged_parameters(staged, {i: i for i in range(3)}, required)
