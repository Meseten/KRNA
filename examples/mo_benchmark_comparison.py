"""Compare MO-SKROA, its ablations, and a random baseline on ZDT1/ZDT2.

This reproduces the small 5-trial comparison shown in the README.
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np

from krna.mo_benchmarks import (
    ZDT1_BENCHMARK,
    ZDT2_BENCHMARK,
    zdt1_pareto_front,
    zdt2_pareto_front,
)
from krna.mo_metrics import hypervolume_2d, inverted_generational_distance
from krna.mo_skroa import MOSKROA, Archive

DIM = 10
AGENTS = 50
ITERS = 60
TRIALS = 5
SEEDS = [3000 + t for t in range(TRIALS)]


def random_archive(evaluator, bounds, n_samples, seed):
    rng = np.random.default_rng(seed)
    archive = Archive()
    low, high = bounds
    remaining = n_samples
    while remaining > 0:
        n = min(2000, remaining)
        points = rng.uniform(low, high, size=(n, DIM))
        archive.update(points, evaluator(points))
        remaining -= n
    return archive


def main() -> None:
    rows = []
    for bench, true_front in [
        (ZDT1_BENCHMARK, zdt1_pareto_front(200)),
        (ZDT2_BENCHMARK, zdt2_pareto_front(200)),
    ]:
        print(f"=== {bench.name} ===")
        variants = [
            ("MO-SKROA", {}),
            ("No clamping", {"use_clamping": False}),
            ("No gradient", {"use_gradient": False}),
        ]
        for name, kwargs in variants:
            hv, igd, evals_all, times = [], [], [], []
            for seed in SEEDS:
                t0 = time.time()
                opt = MOSKROA(
                    evaluator=bench.evaluator,
                    bounds=bench.bounds,
                    dim=DIM,
                    n_agents=AGENTS,
                    max_iters=ITERS,
                    seed=seed,
                    **kwargs,
                )
                res = opt.optimize()
                times.append(time.time() - t0)
                pf = res["pareto_front_fitness"]
                hv.append(hypervolume_2d(pf, (1.1, 1.1)))
                igd.append(inverted_generational_distance(pf, true_front))
                evals_all.append(res["total_evals"])
            print(
                f"  {name:12s} HV={np.mean(hv):.4f}±{np.std(hv):.4f} "
                f"IGD={np.mean(igd):.4f}±{np.std(igd):.4f} "
                f"evals={np.mean(evals_all):.0f} t={np.mean(times):.2f}s"
            )
            rows.append([
                bench.name, name, float(np.mean(hv)), float(np.std(hv)),
                float(np.mean(igd)), float(np.std(igd)), float(np.mean(evals_all)),
            ])

        n_samples = int(round(rows[-3][6]))
        hv, igd, times = [], [], []
        for seed in SEEDS:
            t0 = time.time()
            archive = random_archive(bench.evaluator, bench.bounds, n_samples, seed)
            times.append(time.time() - t0)
            pf = archive.fitness
            hv.append(hypervolume_2d(pf, (1.1, 1.1)))
            igd.append(inverted_generational_distance(pf, true_front))
        print(
            f"  {'Random':12s} HV={np.mean(hv):.4f}±{np.std(hv):.4f} "
            f"IGD={np.mean(igd):.4f}±{np.std(igd):.4f} evals={n_samples} "
            f"t={np.mean(times):.2f}s"
        )
        rows.append([
            bench.name, "Random", float(np.mean(hv)), float(np.std(hv)),
            float(np.mean(igd)), float(np.std(igd)), float(n_samples),
        ])

    os.makedirs("results/logs", exist_ok=True)
    with open("results/logs/mo_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Benchmark", "Variant", "HV_mean", "HV_std",
            "IGD_mean", "IGD_std", "Mean_Evals",
        ])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
