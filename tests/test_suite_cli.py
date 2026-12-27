"""Smoke tests for suites, sensitivity sweep, and CLI entry points."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from krna.benchmarks import execute_ablation_suite, execute_benchmarking_suite
from krna.cli import main
from krna.sensitivity import execute_sensitivity_sweep


class TestBenchmarkSuites(unittest.TestCase):

    def test_benchmark_and_ablation_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = os.path.join(tmp, "logs")
            plots = os.path.join(tmp, "plots")
            execute_benchmarking_suite(
                dim=2,
                n_agents=4,
                max_iters=2,
                num_trials=2,
                output_logs_dir=logs,
                output_plots_dir=plots,
                opponents=["PSO"],
            )
            self.assertTrue(os.path.exists(os.path.join(logs, "benchmark_metrics.csv")))
            self.assertTrue(
                os.path.exists(os.path.join(plots, "convergence_comparison.png"))
            )
            execute_ablation_suite(
                dim=2,
                n_agents=4,
                max_iters=2,
                num_trials=2,
                output_logs_dir=logs,
                output_plots_dir=plots,
            )
            self.assertTrue(os.path.exists(os.path.join(logs, "ablation_metrics.csv")))
            self.assertTrue(
                os.path.exists(os.path.join(plots, "ablation_convergence.png"))
            )

    def test_sensitivity_sweep_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logs = os.path.join(tmp, "logs")
            plots = os.path.join(tmp, "plots")
            execute_sensitivity_sweep(
                benchmark_name="rastrigin",
                dim=2,
                n_agents=4,
                max_iters=2,
                num_trials=1,
                output_logs_dir=logs,
                output_plots_dir=plots,
            )
            self.assertTrue(
                os.path.exists(os.path.join(logs, "sensitivity_rastrigin.csv"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(plots, "sensitivity_heatmap_rastrigin.png"))
            )


class TestCLI(unittest.TestCase):

    def test_no_command_returns_usage_error(self) -> None:
        self.assertEqual(main([]), 1)

    def test_version_exits_cleanly(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            main(["--version"])
        self.assertEqual(ctx.exception.code, 0)

    def test_benchmark_command_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                rc = main(
                    [
                        "benchmark",
                        "--dim",
                        "2",
                        "--agents",
                        "4",
                        "--iters",
                        "2",
                        "--trials",
                        "2",
                    ]
                )
                self.assertEqual(rc, 0)
            finally:
                os.chdir(old_cwd)

    def test_mo_benchmark_command_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                rc = main(
                    [
                        "mo-benchmark",
                        "--dim",
                        "3",
                        "--agents",
                        "8",
                        "--iters",
                        "2",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(
                    os.path.exists(os.path.join(tmp, "results/plots/pareto_fronts.png"))
                )
            finally:
                os.chdir(old_cwd)

    def test_tune_missing_dependency_message(self) -> None:
        import sys

        with mock.patch.dict(
            sys.modules,
            {
                "sklearn": None,
                "sklearn.datasets": None,
                "sklearn.svm": None,
                "krna.ml_tuning": None,
            },
        ):
            self.assertEqual(main(["tune"]), 1)


if __name__ == "__main__":
    unittest.main()
