"""KRNA / Command Line Interface
==============================================================================
Provides the terminal commands for the Kawayan Rhizome Network Algorithm:
``benchmark``, ``ablation``, ``tune``, ``mo-benchmark``, and ``sensitivity``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from krna import __version__


def _positive_int(value: str) -> int:
    """Argparse type that accepts only positive integers."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {parsed}")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser and all subcommands."""
    parser = argparse.ArgumentParser(
        description="KRNA (SKROA) Optimization CLI Framework",
        prog="krna",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run SKROA vs. standard baselines on classical landscapes",
    )
    bench_parser.add_argument("--dim", type=_positive_int, default=10)
    bench_parser.add_argument("--agents", type=_positive_int, default=50)
    bench_parser.add_argument("--iters", type=_positive_int, default=500)
    bench_parser.add_argument("--trials", type=_positive_int, default=15)

    ablation_parser = subparsers.add_parser(
        "ablation",
        help="Run SKROA ablation study: measure each operator's contribution",
    )
    ablation_parser.add_argument("--dim", type=_positive_int, default=10)
    ablation_parser.add_argument("--agents", type=_positive_int, default=50)
    ablation_parser.add_argument("--iters", type=_positive_int, default=500)
    ablation_parser.add_argument("--trials", type=_positive_int, default=15)

    sensitivity_parser = subparsers.add_parser(
        "sensitivity",
        help="Sweep Culm-Abortion and Clamping hyperparameters on one landscape",
    )
    sensitivity_parser.add_argument("--benchmark", default="rastrigin")
    sensitivity_parser.add_argument("--dim", type=_positive_int, default=10)
    sensitivity_parser.add_argument("--agents", type=_positive_int, default=50)
    sensitivity_parser.add_argument("--iters", type=_positive_int, default=300)
    sensitivity_parser.add_argument("--trials", type=_positive_int, default=5)

    tune_parser = subparsers.add_parser(
        "tune",
        help="Run SKROA ML hyperparameter tuner on Breast Cancer SVM",
    )
    tune_parser.add_argument("--agents", type=_positive_int, default=15)
    tune_parser.add_argument("--iters", type=_positive_int, default=20)

    mo_parser = subparsers.add_parser(
        "mo-benchmark",
        help="Run MO-SKROA on multi-objective Pareto fronts (ZDT1, ZDT2)",
    )
    mo_parser.add_argument("--dim", type=_positive_int, default=10)
    mo_parser.add_argument("--agents", type=_positive_int, default=100)
    mo_parser.add_argument("--iters", type=_positive_int, default=250)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the KRNA command line interface.

    Args:
        argv: Optional argument list. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status (0 on success, 1 on usage or missing optional
        dependency errors).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        from krna.benchmarks import execute_benchmarking_suite

        execute_benchmarking_suite(
            dim=args.dim,
            n_agents=args.agents,
            max_iters=args.iters,
            num_trials=args.trials,
        )

    elif args.command == "ablation":
        from krna.benchmarks import execute_ablation_suite

        execute_ablation_suite(
            dim=args.dim,
            n_agents=args.agents,
            max_iters=args.iters,
            num_trials=args.trials,
        )

    elif args.command == "sensitivity":
        from krna.sensitivity import execute_sensitivity_sweep

        execute_sensitivity_sweep(
            benchmark_name=args.benchmark,
            dim=args.dim,
            n_agents=args.agents,
            max_iters=args.iters,
            num_trials=args.trials,
        )

    elif args.command == "tune":
        try:
            from sklearn.datasets import load_breast_cancer
            from sklearn.svm import SVC

            from krna.ml_tuning import SKROAMLTuner
        except ImportError:
            print(
                "[ERROR] The tune command needs scikit-learn. "
                "Install with: pip install 'krna[ml]'",
                file=sys.stderr,
            )
            return 1

        data = load_breast_cancer()
        X, y = data.data, data.target
        X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)

        svm_param_space: dict[str, dict[str, Any]] = {
            "C": {"type": "log_float", "min": 1e-3, "max": 1e3},
            "gamma": {"type": "log_float", "min": 1e-4, "max": 1e1},
            "kernel": {"type": "categorical", "values": ["linear", "rbf", "sigmoid"]},
        }

        tuner = SKROAMLTuner(
            model_class=SVC,
            param_space=svm_param_space,
            X=X,
            y=y,
            n_agents=args.agents,
            max_iters=args.iters,
            verbose=True,
        )
        results = tuner.tune()
        if "best_accuracy_percent" in results:
            score_line = f"Best Accuracy: {results['best_accuracy_percent']:.2f}%"
        else:
            score_line = (
                f"Best {results['score_metric']}: {results['best_score']:.4f}"
            )
        print(
            f"[SUCCESS] {score_line} | "
            f"Hyperparams: {results['best_hyperparams']}"
        )

    elif args.command == "mo-benchmark":
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print(
                "[ERROR] The mo-benchmark command needs matplotlib. "
                "Install with: pip install 'krna[plots]'",
                file=sys.stderr,
            )
            return 1

        from krna.mo_benchmarks import (
            ZDT1_BENCHMARK,
            ZDT2_BENCHMARK,
            zdt1_pareto_front,
            zdt2_pareto_front,
        )
        from krna.mo_metrics import hypervolume_2d, inverted_generational_distance
        from krna.mo_skroa import MOSKROA

        os.makedirs("results/plots", exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        true_fronts = {
            "ZDT1": zdt1_pareto_front(200),
            "ZDT2": zdt2_pareto_front(200),
        }
        for idx, bench in enumerate([ZDT1_BENCHMARK, ZDT2_BENCHMARK]):
            print(f"[INFO] Running MO-SKROA on {bench.name} (D={args.dim})...")
            optimizer = MOSKROA(
                evaluator=bench.evaluator,
                bounds=bench.bounds,
                dim=args.dim,
                n_objectives=bench.n_objectives,
                n_agents=args.agents,
                max_iters=args.iters,
            )
            res = optimizer.optimize()

            pf = res["pareto_front_fitness"]
            axes[idx].scatter(
                pf[:, 0],
                pf[:, 1],
                color="blue",
                alpha=0.7,
                edgecolor="k",
                label="MO-SKROA Discovered Front",
            )
            axes[idx].set_title(f"{bench.name} Pareto Front", fontweight="bold")
            axes[idx].set_xlabel("Objective 1 ($f_1$)", fontsize=11)
            axes[idx].set_ylabel("Objective 2 ($f_2$)", fontsize=11)
            axes[idx].grid(True, linestyle=":", alpha=0.6)
            axes[idx].legend()

            hv = hypervolume_2d(pf, (1.1, 1.1))
            igd = inverted_generational_distance(pf, true_fronts[bench.name])
            print(
                f"  -> Discovered {res['archive_size']} trade-off solutions "
                f"in {res['exec_time_ms']:.2f}ms | HV={hv:.4f} | IGD={igd:.4f}"
            )

        plt.tight_layout()
        plot_path = "results/plots/pareto_fronts.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        print("=" * 80)
        print(f"[SUCCESS] Pareto front visualization saved to: {plot_path}")

    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
