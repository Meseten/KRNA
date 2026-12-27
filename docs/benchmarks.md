# Benchmarks

All numbers below come from measured runs. Lower best fitness is better. Full
method details, reproduction snippets, and raw telemetry notes are in the
[GitHub README](https://github.com/Meseten/KRNA#readme).

## Core 3-landscape comparison (30 trials, D=10, 50 agents)

Seeds 1000–1029, iteration-matched (500 iterations each):

| Landscape  | SKROA (mean ± std) | PSO (mean ± std) | Evals SKROA / PSO | Wilcoxon p | r | Verdict |
|------------|-------------------:|-----------------:|------------------:|-----------:|---:|---------|
| Rastrigin  | 7.335 ± 3.417 | 7.368 ± 2.966 | 50,011 / 25,000 | 0.830 | 0.03 | no significant difference |
| Ackley     | 0.00134 ± 0.00032 | 1.3e-07 ± 1.2e-07 | 50,050 / 25,000 | 3.02e-11 | 0.86 | PSO better |
| Rosenbrock | 4.845 ± 1.570 | 4.381 ± 1.983 | 50,042 / 25,000 | 0.830 | 0.03 | no significant difference |

Evaluation-matched (SKROA 1,499 iterations, PSO 3,000 iterations, ~150,000
evaluations each):

| Landscape  | SKROA (mean ± std) | PSO (mean ± std) | Wilcoxon p | r | Verdict |
|------------|-------------------:|-----------------:|-----------:|---:|---------|
| Rastrigin  | 5.354 ± 1.958 | 4.079 ± 1.711 | 9.25e-04 | 0.43 | PSO better |
| Ackley     | 0.000741 ± 0.000117 | 0.0 ± 0.0 | 1.72e-12 | 0.91 | PSO better |
| Rosenbrock | 1.041 ± 1.548 | 2.222 ± 1.099 | 0.00137 | 0.41 | SKROA better |

![SKROA vs PSO comparison](benchmark_comparison.png)

## Extended classic suite and held-out check

10 trials, seeds 1000–1009, D=10, 50 agents, 500 iterations. Data files:
[`extended_benchmark.csv`](extended_benchmark.csv) and
[`heldout_equal_evals.csv`](heldout_equal_evals.csv).

| Landscape | SKROA | PSO | SciPy-DE | CMA-ES |
|-----------|------:|----:|---------:|-------:|
| Rastrigin | 8.632 ± 3.708 | 7.960 ± 3.178 | 3.386 ± 1.751 | 2.985 ± 1.407 |
| Ackley | 0.00140 ± 0.00040 | 1.03e-07 ± 9.9e-08 | 4.44e-16 ± 0 | 1.92e-11 ± 2.6e-12 |
| Rosenbrock | 4.772 ± 1.699 | 3.939 ± 2.079 | 4.79e-07 ± 3.5e-07 | 3.56e-13 ± 1.2e-13 |
| Sphere | 1.37e-06 ± 3.3e-07 | 7.58e-16 ± 8.7e-16 | 0 ± 0 | 4.91e-13 ± 2.7e-13 |
| Griewank | 0.1085 ± 0.194 | 0.1129 ± 0.034 | 0.0879 ± 0.052 | 0.000986 ± 0.0030 |
| Levy | 1.87e-06 ± 8.9e-07 | 0.1728 ± 0.518 | 4.27e-30 ± 1.5e-30 | 3.58e-13 ± 2.0e-13 |
| Schwefel | 1196 ± 224 | 1477 ± 257 | 71.4 ± 58.3 | 391 ± 265 |
| Styblinski-Tang | -352.1 ± 13.9 | -349.3 ± 27.6 | -389.1 ± 1.3 | -386.0 ± 6.9 |

The five held-out functions (`Sphere`, `Griewank`, `Levy`, `Schwefel`,
`Styblinski-Tang`) were not used to pick defaults. Equal-evaluation check
(SKROA 1,499 iterations vs PSO 3,000 iterations, ~150k evaluations each):
SKROA wins Schwefel (p = 0.0257), ties Griewank and Styblinski-Tang, and loses
Sphere and Levy. These are standard classic functions, not the official CEC
data sets.

## Multi-objective ZDT comparison

5 trials, D=10, 50 agents, 60 iterations, seeds 3000–3004. Random search uses
the same evaluation budget. CSV: [`mo_comparison.csv`](mo_comparison.csv).

| Problem | Variant | HV (higher is better) | IGD (lower is better) |
|---------|---------|----------------------:|----------------------:|
| ZDT1 | MO-SKROA | 0.5850 ± 0.0408 | 0.2249 ± 0.0683 |
| ZDT1 | No clamping | 0.5850 ± 0.0408 | 0.2249 ± 0.0683 |
| ZDT1 | No gradient | 0.0119 ± 0.0239 | 1.1816 ± 0.2499 |
| ZDT1 | Random search | 0.0063 ± 0.0127 | 0.9629 ± 0.0957 |
| ZDT2 | MO-SKROA | 0.0649 ± 0.0530 | 0.7117 ± 0.2025 |
| ZDT2 | No clamping | 0.0649 ± 0.0530 | 0.7117 ± 0.2025 |
| ZDT2 | No gradient | 0.0000 ± 0.0000 | 2.0743 ± 0.3508 |
| ZDT2 | Random search | 0.0000 ± 0.0000 | 1.7347 ± 0.2133 |

## ML tuner benchmark

Single small run on breast-cancer SVM (3-fold CV; 30 SKROA candidates, 30
random candidates, 32 grid configs):

| Method | Best CV accuracy | Wall time |
|--------|-----------------:|----------:|
| `SKROAMLTuner` | 98.07% | 2.24 s |
| `RandomizedSearchCV` | 98.07% | 3.14 s |
| `GridSearchCV` | 98.07% | 2.36 s |
