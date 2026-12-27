"""Extended suite benchmark + held-out equal-evaluation check."""
import csv
import os
import time

import numpy as np

from krna.benchmarks import (
    get_available_optimizers,
    get_benchmark,
    run_one,
    summarize_comparison,
)

DIM = 10
AGENTS = 50
ITERS = 500
TRIALS = 10
SEEDS = [1000 + t for t in range(TRIALS)]
CLASSIC = ["rastrigin", "ackley", "rosenbrock"]
HELD_OUT = ["sphere", "griewank", "levy", "schwefel", "styblinski_tang"]
ALL = CLASSIC + HELD_OUT


def mean_std(vals):
    return float(np.mean(vals)), float(np.std(vals))


def main():
    os.makedirs("results/logs", exist_ok=True)
    algos = get_available_optimizers()
    print("Available algorithms:", algos, flush=True)
    rows = []
    for key in ALL:
        bench = get_benchmark(key)
        for algo in algos:
            fits, evals, times = [], [], []
            t0 = time.time()
            for seed in SEEDS:
                res = run_one(
                    algo, bench.evaluator, bench.bounds, DIM, AGENTS, ITERS, seed
                )
                fits.append(res["g_best_fit"])
                evals.append(res["total_evals"])
                times.append(res["exec_time_ms"] / 1000.0)
            m, s = mean_std(fits)
            print(
                f"{bench.name:15s} {algo:8s} {m:.6g} ± {s:.6g} "
                f"evals={np.mean(evals):.0f} t={np.mean(times):.2f}s",
                flush=True,
            )
            rows.append([
                bench.name, key, "classic" if key in CLASSIC else "held_out",
                algo, m, s, float(np.mean(evals)), float(np.mean(times)),
            ])
        print(f"--- {bench.name} done in {time.time()-t0:.1f}s", flush=True)

    with open("results/logs/extended_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Benchmark", "Key", "Group", "Algorithm",
            "Mean_Best_Fitness", "Std_Best_Fitness",
            "Mean_Evals", "Mean_Time_s",
        ])
        w.writerows(rows)

    # Held-out equal-evaluation comparison: SKROA 1499 iters vs PSO 3000 iters.
    held_rows = []
    for key in HELD_OUT:
        bench = get_benchmark(key)
        sk_fits, sk_evals = [], []
        pso_fits, pso_evals = [], []
        t0 = time.time()
        for seed in SEEDS:
            r = run_one("SKROA", bench.evaluator, bench.bounds, DIM, AGENTS, 1499, seed)
            sk_fits.append(r["g_best_fit"])
            sk_evals.append(r["total_evals"])
        for seed in SEEDS:
            r = run_one("PSO", bench.evaluator, bench.bounds, DIM, AGENTS, 3000, seed)
            pso_fits.append(r["g_best_fit"])
            pso_evals.append(r["total_evals"])
        summary = summarize_comparison(np.array(sk_fits), np.array(pso_fits))
        m_sk, s_sk = mean_std(sk_fits)
        m_ps, s_ps = mean_std(pso_fits)
        print(
            f"EQ {bench.name:15s} SKROA {m_sk:.6g}±{s_sk:.6g} (evals={np.mean(sk_evals):.0f}) "
            f"PSO {m_ps:.6g}±{s_ps:.6g} (evals={np.mean(pso_evals):.0f}) "
            f"p={summary['p_value']:.4g} r={summary['effect_size_r']:.3f} | {summary['verdict']}",
            flush=True,
        )
        held_rows.append([
            bench.name, m_sk, s_sk, float(np.mean(sk_evals)),
            m_ps, s_ps, float(np.mean(pso_evals)),
            summary["p_value"], summary["effect_size_r"], summary["verdict"],
        ])

    with open("results/logs/heldout_equal_evals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Benchmark", "SKROA_Mean", "SKROA_Std", "SKROA_Evals",
            "PSO_Mean", "PSO_Std", "PSO_Evals",
            "P_Value", "Effect_Size_r", "Verdict",
        ])
        w.writerows(held_rows)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
