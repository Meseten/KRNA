"""Tests for the extended benchmark functions and MO ablations."""
from __future__ import annotations

import unittest

import numpy as np

from krna import MOSKROA
from krna.benchmarks import get_benchmark
from krna.mo_benchmarks import zdt1


class TestExtendedBenchmarks(unittest.TestCase):

    def test_known_optima(self) -> None:
        cases = [
            ("sphere", np.zeros(3), 0.0),
            ("griewank", np.zeros(3), 0.0),
            ("levy", np.ones(3), 0.0),
            ("schwefel", np.full(3, 420.968746359982025), 0.0),
            ("styblinski_tang", np.full(3, -2.903534027771177), 3 * -39.16616570377142),
        ]
        for key, point, expected in cases:
            bench = get_benchmark(key)
            value = float(bench.evaluator(point[np.newaxis, :])[0])
            self.assertAlmostEqual(value, expected, places=4, msg=key)


class TestMOSKROAAblations(unittest.TestCase):

    def test_ablation_toggles_return_valid_front(self) -> None:
        for kwargs in (
            {"use_clamping": False},
            {"use_gradient": False},
        ):
            opt = MOSKROA(
                evaluator=zdt1,
                bounds=(0.0, 1.0),
                dim=4,
                n_agents=8,
                max_iters=3,
                seed=3,
                **kwargs,
            )
            res = opt.optimize()
            self.assertGreater(res["archive_size"], 0)
            self.assertTrue(np.all(np.isfinite(res["pareto_front_fitness"])))


if __name__ == "__main__":
    unittest.main()
