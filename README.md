# SKROA — Sympodial Kawayan Rhizome Optimization Algorithm

[![PyPI version](https://img.shields.io/pypi/v/krna)](https://pypi.org/project/krna/)
[![Python versions](https://img.shields.io/pypi/pyversions/krna)](https://pypi.org/project/krna/)
[![License](https://img.shields.io/pypi/l/krna)](LICENSE)
[![Tests](https://github.com/Meseten/KRNA/actions/workflows/tests.yml/badge.svg)](https://github.com/Meseten/KRNA/actions/workflows/tests.yml)
[![PyPI downloads](https://img.shields.io/pypi/dm/krna)](https://pypi.org/project/krna/)

**KRNA** (`krna` on PyPI) is a gradient-free, swarm-style framework for
continuous optimization, inspired by the growth habit of running bamboo
(kawayan): a biphasic strategy that alternates between wide *exploration*
(rhizome creep via decaying Lévy flights) and focused *exploitation* (vertical
shoot, Adam-scaled bounds-aware finite-difference gradient descent), coupled
by **Rhizome Network** memory (personal-best and global-best attraction with
decaying inertia), and two additional operators:

- **Sympodial Clamping** — crowded agents repel each other with bounded
  distance-based repulsion, which keeps the swarm spread out and delays
  premature convergence.
- **Culm-Abortion** — exploiting agents that stop improving for several
  consecutive steps are pruned and respawned near the current best, using a
  scale-invariant relative improvement threshold.

The package also ships a multi-objective variant (**MO-SKROA**) that maps
Pareto fronts of the ZDT suite with hypervolume/IGD metrics, a baseline PSO
for comparison, benchmark landscapes (Rastrigin, Ackley, Rosenbrock), a
sensitivity-sweep harness, statistical tests (rank-sum, Holm, Friedman), and
a hyperparameter tuner for scikit-learn estimators.

## Installation

```bash
pip install krna
```

Core features need only **NumPy**. Plotting (benchmark/sensitivity harnesses)
adds Matplotlib, the ML tuner adds scikit-learn, and the comparison panel adds
SciPy and CMA-ES:

```bash
pip install "krna[plots]"   # + matplotlib
pip install "krna[ml]"      # + scikit-learn & joblib (implies plots)
pip install "krna[bench]"   # + SciPy differential evolution & CMA-ES
pip install "krna[dev]"     # everything above + build & twine
```

## Quick start

```python
import numpy as np
from krna import SKROA
from krna.benchmarks import rastrigin

optimizer = SKROA(
    evaluator=rastrigin,       # maps (N, D) candidate matrix -> (N,) fitness
    bounds=(-5.12, 5.12),      # same box bounds on every dimension
    dim=10,
    n_agents=50,
    max_iters=500,
    seed=42,                   # fully reproducible runs
)
result = optimizer.optimize()

print("best fitness :", result["g_best_fit"])
print("best position:", result["g_best_pos"])
print("evaluator calls:", result["total_evals"])
# result["convergence_curve"] is a per-iteration history of the best fitness
```

Your evaluator receives a `(n_agents, dim)` float array and must return a
`(n_agents,)` array of **fitness values to minimize**. Batch evaluation like
this keeps the whole swarm vectorized — don't loop over agents in Python if
your objective can be written with NumPy.

### Result and type contracts

Every optimizer returns a `TypedDict` (a plain `dict` at runtime) with a fixed
shape, documented in `krna.types` and checked by the test suite:

| Key | Type | Meaning |
|---|---|---|
| `g_best_pos` | `(dim,)` float array | best coordinates found |
| `g_best_fit` | `float` | best fitness found (lower is better) |
| `convergence_curve` | `(max_iters,)` float array | best fitness after each iteration |
| `exec_time_ms` | `float` | wall-clock time in milliseconds |
| `total_aborts` | `int` | Culm-Abortion respawns (0 for PSO) |
| `total_evals` | `int` | candidate points sent to the evaluator, including gradient probes |

`MOSKROA.optimize()` returns `pareto_front_positions`, `pareto_front_fitness`,
`exec_time_ms`, `archive_size`, and `total_evals`.

The package ships `krna/py.typed` and exports `Bounds`, `Evaluator`,
`OptimizationResult`, `MultiObjectiveResult`, and `MLTuningResult` from the
package root. Calling `optimize()` again on the same optimizer resets the
evaluation counter and returns a fresh run from the current RNG state.

All constructors share one validation layer (`krna._validation`): invalid
bounds, dimensions, budgets, and hyperparameters fail immediately with a
descriptive `ValueError`; a non-callable evaluator raises `TypeError`.

### Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `n_agents` | 50 | swarm size |
| `max_iters` | 1000 | iteration budget |
| `delta_threshold` | `None` | fitness cutoff for the exploit state; `None` uses a quantile that grows from 25% to 75% exploiting across the budget |
| `tau_stagnation` | `1e-4` | relative per-step improvement threshold for Culm-Abortion stagnation |
| `max_stagnation_steps` | 10 | stalled steps tolerated before Culm-Abortion respawns the agent |
| `epsilon_clamp` | `1e-2` | repulsion distance, relative to the domain span |
| `gamma_lr` | `0.05` | initial Adam-scaled gradient learning rate, relative to the domain span (decays to zero quadratically) |
| `levy_scale` | `0.01` | initial Lévy-flight step scale, relative to the domain span (decays over time) |
| `levy_beta` | 1.5 | Lévy-flight stability parameter in `(0, 2]` |
| `inertia_max` / `inertia_min` | 0.9 / 0.4 | linearly decaying swarm velocity inertia |
| `cognitive_weight` / `social_weight` | 1.5 / 1.5 | pull toward personal best / global best |
| `max_exploit_fraction` | `0.1` | cap on the share of the swarm that exploits per iteration (limits gradient-probe cost) |
| `sigma_jitter` | `1e-4` | initial Gaussian jitter on gradient steps (decays to zero over the budget) |
| `seed` | 42 | RNG seed for reproducibility |

## Algorithm standard

SKROA is specified like a standard metaheuristic: a formal problem statement,
pseudocode, complexity bounds, and testable invariants live in
[algorithms/SKROA.md](algorithms/SKROA.md). In short:

- **Problem:** minimize a black-box `f: [low, high]^D -> R` over a common box
  with no gradient information from the user.
- **Iteration cost:** `O(N)` swarm evaluations plus `O(N_exploit * D)`
  finite-difference probes per iteration, where `N_exploit` is capped by
  `max_exploit_fraction`; Sympodial Clamping uses the squared-distance
  identity, `O(N^2 D)` time and `O(N^2 + N D)` memory.
- **Budget accounting:** `total_evals` counts every point passed to the
  evaluator, so iteration budgets and evaluation budgets can both be compared.
- **Determinism:** all stochastic draws come from one seeded
  `numpy.random.Generator`.
- **Bounds contract:** no candidate or probe point is ever evaluated outside
  `[low, high]`; `krna.gradient.bounds_aware_gradient` folds probes inward.
- **Scale invariance:** Culm-Abortion uses relative improvement; gradient
  steps use Adam per-coordinate scaling and decay; clamping distance scales
  with the domain span.
- **Ablation-ready:** each operator can be disabled (`use_biphasic`,
  `use_clamping`, `use_culm_abortion`) to measure its contribution.
- **Same API for all optimizers:** `SKROA`, `PSO`, and `MOSKROA` validate
  inputs identically, respect the same bounds contract, and report comparable
  results (`PSO` includes `total_evals`; `MOSKROA` reports `total_evals` and
  `archive_size`).

## Multi-objective optimization

```python
from krna import MOSKROA
from krna.mo_benchmarks import ZDT1_BENCHMARK

opt = MOSKROA(evaluator=ZDT1_BENCHMARK.evaluator, bounds=(0.0, 1.0), dim=30)
res = opt.optimize()  # res["pareto_front_fitness"] -> (A, 2) objective matrix
```

MO-SKROA maintains a deduplicated non-dominated archive (optionally capped
with crowding-distance pruning); exploiting agents descend along randomly
scalarized gradients (positive and signed weights, to reach both convex and
non-convex front regions). Exploration is kept alive by capping the exploit
set at half the swarm, and Sympodial Clamping uses symmetric distance-based
repulsion with no index bias. Defaults are `n_agents=100`, `max_iters=200`,
`epsilon_clamp=0.05`, `gamma_lr=0.05`, `levy_scale=0.02`, and
`max_archive_size=None`. Ablation flags `use_clamping` and `use_gradient` can
switch off clamping or gradient exploitation.

Quality indicators are built in:

```python
from krna import hypervolume_2d, inverted_generational_distance, zdt1_pareto_front

front = res["pareto_front_fitness"]
print("HV :", hypervolume_2d(front, (1.1, 1.1)))       # higher is better
print("IGD:", inverted_generational_distance(front, zdt1_pareto_front(200)))  # lower is better
```

Small ZDT comparison (5 trials, D=10, 50 agents, 60 iterations, seeds
3000–3004; `examples/mo_benchmark_comparison.py` reproduces it). The random
baseline uses the same evaluation budget as MO-SKROA. Full CSV:
[`docs/mo_comparison.csv`](docs/mo_comparison.csv).

| Problem | Variant | HV (mean ± std, higher is better) | IGD (mean ± std, lower is better) | Mean evals |
|---------|---------|----------------------------------:|----------------------------------:|-----------:|
| ZDT1 | MO-SKROA | 0.5850 ± 0.0408 | 0.2249 ± 0.0683 | 6,656 |
| ZDT1 | No clamping | 0.5850 ± 0.0408 | 0.2249 ± 0.0683 | 6,656 |
| ZDT1 | No gradient | 0.0119 ± 0.0239 | 1.1816 ± 0.2499 | 3,050 |
| ZDT1 | Random search | 0.0063 ± 0.0127 | 0.9629 ± 0.0957 | 6,656 |
| ZDT2 | MO-SKROA | 0.0649 ± 0.0530 | 0.7117 ± 0.2025 | 4,176 |
| ZDT2 | No clamping | 0.0649 ± 0.0530 | 0.7117 ± 0.2025 | 4,176 |
| ZDT2 | No gradient | 0.0000 ± 0.0000 | 2.0743 ± 0.3508 | 3,050 |
| ZDT2 | Random search | 0.0000 ± 0.0000 | 1.7347 ± 0.2133 | 4,176 |

On this small budget MO-SKROA clearly beats random search, and the gradient
step is the main driver: without it, HV collapses. Switching off clamping
gave identical fronts here, so this run does not show a clamping effect.

## Hyperparameter tuning for scikit-learn models

```python
from sklearn.svm import SVC
from sklearn.datasets import load_breast_cancer
from krna.ml_tuning import SKROAMLTuner

data = load_breast_cancer()
space = {
    "C":     {"type": "log_float", "min": 1e-3, "max": 1e3},
    "gamma": {"type": "log_float", "min": 1e-4, "max": 1e1},
    "kernel": {"type": "categorical", "values": ["linear", "rbf", "sigmoid"]},
}
tuner = SKROAMLTuner(model_class=SVC, param_space=space,
                     X=data.data, y=data.target, seed=101)
result = tuner.tune()
print(result["score_metric"], result["best_score"])        # accuracy, 0..1
print(f"CV accuracy: {result['best_accuracy_percent']:.2f}%")
print(result["best_hyperparams"])
print(result["best_estimator"].predict(data.data[:5]))     # refit on all data
```

Supported parameter types: `int`, `float`, `log_float` (requires finite
`min > 0`), `categorical`. The tuner auto-detects classification vs regression
and uses `StratifiedKFold` or `KFold` accordingly (`task=` overrides).
Cross-validation uses **accuracy** for classification and **R²** (`scoring="r2"`)
for regression, so lower optimizer fitness means a better model in the task's
own metric. Invalid hyperparameter combinations receive fitness `1e6`, far
above any valid error, so they are never selected as best.

`tune()` returns `best_score` (the best mean cross-validation score),
`score_metric` (`"accuracy"` or `"r2"`), and `best_estimator` refit on all
data. `best_accuracy_percent` is included only for classification tasks; it
is absent for regression. The tuner also accepts `skroa_kwargs` to override
non-core optimizer settings.

### Tuning a random forest

The same interface works for any scikit-learn estimator — the tuner detects
automatically whether the model accepts a `random_state` argument. Here is a
RandomForestClassifier on the same dataset, mixing integer, log-scaled and
categorical hyperparameters in one search space:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from krna.ml_tuning import SKROAMLTuner

data = load_breast_cancer()
space = {
    "n_estimators": {"type": "int", "min": 25, "max": 400},
    "max_depth":    {"type": "int", "min": 2, "max": 20},
    "max_features": {"type": "categorical", "values": ["sqrt", "log2"]},
    "min_samples_leaf": {"type": "log_float", "min": 1e-3, "max": 0.3},
}

tuner = SKROAMLTuner(model_class=RandomForestClassifier, param_space=space,
                     X=data.data, y=data.target, cv_folds=5,
                     n_agents=20, max_iters=30, seed=101)
result = tuner.tune()
print(result["best_hyperparams"])         # decoded hyperparameter dict
print(result["score_metric"], result["best_score"])
print(f"CV accuracy: {result['best_accuracy_percent']:.2f}%")
```

### Tuning a regressor

For regression targets, pass a regressor and set `task="regression"` (or let
the tuner auto-detect continuous targets). Cross-validation uses R² and the
result has no `best_accuracy_percent` key:

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from krna.ml_tuning import SKROAMLTuner

X, y = make_regression(n_samples=120, n_features=4, noise=0.1, random_state=0)
space = {"alpha": {"type": "log_float", "min": 1e-3, "max": 1e2}}
tuner = SKROAMLTuner(model_class=Ridge, param_space=space,
                     X=X, y=y, task="regression", seed=101)
result = tuner.tune()
print(result["score_metric"])             # "r2"
print("CV R2:", result["best_score"])
print(result["best_hyperparams"])
print(result["best_estimator"].predict(X[:3]))  # refit on all data
assert "best_accuracy_percent" not in result
```

Continuous coordinates are decoded with a **log scale** for `log_float`
parameters, so the swarm explores `min_samples_leaf` between `1e-3` and `0.3`
evenly across orders of magnitude — the same trick RandomizedSearchCV uses.
Candidate models are cross-validated in parallel (`n_jobs=-1`); invalid
combinations score worst instead of crashing the run.

### ML tuner benchmark vs. grid and random search

Small breast-cancer SVM benchmark (3-fold CV, standardized features, 30
SKROA candidate configs, 30 random configs, 32 grid configs; run by
`examples/ml_tuner_benchmark.py`):

| Method | Candidates | Best CV accuracy | Wall time |
|--------|-----------:|-----------------:|----------:|
| `SKROAMLTuner` | 30 | 98.07% | 2.24 s |
| `RandomizedSearchCV` | 30 | 98.07% | 3.14 s |
| `GridSearchCV` | 32 | 98.07% | 2.36 s |

All three reached the same best cross-validation accuracy on this small
task; SKROA matched grid search speed and beat random search slightly. This
is a single-run smoke benchmark, not proof of general superiority.

## Command line

```bash
krna --version             # print the installed version
krna benchmark             # SKROA vs baseline panel on Rastrigin/Ackley/Rosenbrock, CSV + plots
krna ablation              # operator ablation study with Wilcoxon tests
krna sensitivity           # tau_stagnation x epsilon_clamp grid sweep
krna tune                  # SKROA hyperparameter search on an SVM (breast cancer)
krna mo-benchmark          # MO-SKROA on ZDT1/ZDT2 Pareto fronts
```

Each command accepts positive-integer budget flags (`--dim`, `--agents`,
`--iters`, `--trials`). Outputs land in `results/logs/` (CSV telemetry) and
`results/plots/` (convergence curves, 3D surfaces, Pareto fronts, sensitivity
heatmaps).

## Benchmark results

Head-to-head run of the 1.2.0 engine: SKROA vs. baseline PSO on three
classical landscapes — **30 independent trials per algorithm per landscape**
(seeds 1000–1029), D=10, 50 agents, identical seeds for both algorithms.
Statistics are two-sided Wilcoxon rank-sum tests with Cohen's r effect size
(`krna.stats`), reported exactly as the suite prints them.

### Iteration-matched (500 iterations each)

| Landscape  | SKROA best fitness (mean ± std) | PSO best fitness (mean ± std) | Evals SKROA / PSO | Wilcoxon p | Effect size r | Verdict (α=0.05) |
|------------|--------------------------------:|------------------------------:|------------------:|-----------:|--------------:|------------------|
| Rastrigin  | 7.335 ± 3.417                   | 7.368 ± 2.966                 | 50,011 / 25,000   | 0.830      | 0.03          | no significant difference |
| Ackley     | 0.00134 ± 0.00032               | 1.3e-07 ± 1.2e-07             | 50,050 / 25,000   | 3.02e-11   | 0.86          | PSO significantly better |
| Rosenbrock | 4.845 ± 1.570                   | 4.381 ± 1.983                 | 50,042 / 25,000   | 0.830      | 0.03          | no significant difference |

### Evaluation-matched (≈150,000 evaluations each)

SKROA is given 1,499 iterations (about 150,000 evaluations with the 10%
exploit cap) and PSO is given 3,000 iterations (150,000 evaluations).

| Landscape  | SKROA best fitness (mean ± std) | PSO best fitness (mean ± std) | Evals SKROA / PSO | Wilcoxon p | Effect size r | Verdict (α=0.05) |
|------------|--------------------------------:|------------------------------:|------------------:|-----------:|--------------:|------------------|
| Rastrigin  | 5.354 ± 1.958                   | 4.079 ± 1.711                 | 149,826 / 150,000 | 9.25e-04   | 0.43          | PSO significantly better |
| Ackley     | 0.000741 ± 0.000117             | 0.0 ± 0.0                     | 149,947 / 150,000 | 1.72e-12   | 0.91          | PSO significantly better |
| Rosenbrock | 1.041 ± 1.548                   | 2.222 ± 1.099                 | 149,936 / 150,000 | 0.00137    | 0.41          | SKROA significantly better |

![SKROA vs PSO measured comparison: evaluations per run, iteration-matched fitness, and evaluation-matched fitness](docs/benchmark_comparison.png)

The figure is drawn from the same 30-trial CSV rows as the tables. Lower
fitness is better; blue bars are SKROA and red bars are PSO.

Reading the tables honestly:

- **On the iteration-matched budget, SKROA shows no significant difference
  from PSO on Rastrigin and Rosenbrock**, and PSO is significantly better on
  Ackley. The Ackley mean improved from 0.0500 in the earlier 30-trial run to
  0.00134 after the step-size and jitter decay changes.
- **On the evaluation-matched budget, SKROA significantly beats PSO on
  Rosenbrock** (1.041 vs 2.222, p = 0.00137). PSO is still significantly
  better on Rastrigin and Ackley.
- The exploit cap (10% of the swarm by default) cut SKROA's evaluation cost
  from about 150,050 to about 50,000 per 500-iteration run — roughly 2× PSO
  instead of 6×. SKROA is still slower in wall-clock time (~1.4–1.5 s vs
  ~0.15–0.35 s per 500-iteration run; ~4.3–4.6 s vs ~0.9–1.0 s in the
  equal-evaluation run).
- Evals per run are in the CSV (`Mean_Eval_Counts`); the per-trial results
  are reproducible from seeds 1000–1029.

Reproduce the iteration-matched panel with:

```bash
krna benchmark --trials 30          # CSV + plots in results/ (longer run)
```

The evaluation-matched result uses the same `run_one` helper with SKROA's
`max_iters` raised to 1499 and PSO's to 3000:

```python
from krna.benchmarks import get_benchmark, run_one, summarize_comparison

bench = get_benchmark("rastrigin")
kwargs = dict(evaluator=bench.evaluator, bounds=bench.bounds,
              dim=10, n_agents=50)
skroa = [run_one("SKROA", max_iters=1499, seed=1000 + t, **kwargs)["g_best_fit"] for t in range(30)]
pso = [run_one("PSO", max_iters=3000, seed=1000 + t, **kwargs)["g_best_fit"] for t in range(30)]
print(summarize_comparison(skroa, pso))
```

Raw telemetry is written to `results/logs/benchmark_metrics.csv` and
`results/logs/benchmark_equal_evals.csv` (generated locally; `results/` is
gitignored).

### Extended classic suite and held-out check (10 trials)

Seeds 1000–1009, D=10, 50 agents, 500 iterations each. Mean best fitness ± std
(lower is better; bold marks the best result per landscape). These are
standard classic functions, not the official CEC data sets. Committed data:
[`docs/extended_benchmark.csv`](docs/extended_benchmark.csv).

| Landscape | SKROA | PSO | SciPy-DE | CMA-ES |
|-----------|------:|----:|---------:|-------:|
| Rastrigin | 8.632 ± 3.708 | 7.960 ± 3.178 | 3.386 ± 1.751 | **2.985 ± 1.407** |
| Ackley | 0.00140 ± 0.00040 | 1.03e-07 ± 9.9e-08 | **4.44e-16 ± 0** | 1.92e-11 ± 2.6e-12 |
| Rosenbrock | 4.772 ± 1.699 | 3.939 ± 2.079 | 4.79e-07 ± 3.5e-07 | **3.56e-13 ± 1.2e-13** |
| Sphere | 1.37e-06 ± 3.3e-07 | 7.58e-16 ± 8.7e-16 | **0 ± 0** | 4.91e-13 ± 2.7e-13 |
| Griewank | 0.1085 ± 0.194 | 0.1129 ± 0.034 | 0.0879 ± 0.052 | **0.000986 ± 0.0030** |
| Levy | 1.87e-06 ± 8.9e-07 | 0.1728 ± 0.518 | **4.27e-30 ± 1.5e-30** | 3.58e-13 ± 2.0e-13 |
| Schwefel | 1196 ± 224 | 1477 ± 257 | **71.4 ± 58.3** | 391 ± 265 |
| Styblinski-Tang | -352.1 ± 13.9 | -349.3 ± 27.6 | **-389.1 ± 1.3** | -386.0 ± 6.9 |

Held-out equal-evaluation check (5 functions not used to pick defaults; SKROA
1,499 iterations ≈ 150k evals vs PSO 3,000 iterations = 150k evals, seeds
1000–1009; [`docs/heldout_equal_evals.csv`](docs/heldout_equal_evals.csv)):

| Held-out landscape | SKROA (150k) | PSO (150k) | Wilcoxon p | r | Verdict |
|--------------------|-------------:|-----------:|-----------:|---:|---------|
| Sphere | 8.19e-07 ± 4.1e-07 | 6.7e-84 ± 2.0e-83 | 1.83e-04 | 0.84 | PSO better |
| Griewank | 0.0812 ± 0.0286 | 0.0684 ± 0.0206 | 0.345 | 0.21 | no significant difference |
| Levy | 6.06e-07 ± 3.3e-07 | 1.5e-32 ± 0 | 6.39e-05 | 0.89 | PSO better |
| Schwefel | 959.5 ± 272.5 | 1287.1 ± 185.3 | 0.0257 | 0.50 | SKROA better |
| Styblinski-Tang | -352.7 ± 13.9 | -349.3 ± 27.6 | 0.570 | 0.13 | no significant difference |

This held-out check gives evidence that the defaults are not tuned only to the
three README functions: SKROA wins 1, ties 2, and loses 2. SciPy-DE and CMA-ES
are much stronger than SKROA on most of these classic functions, so SKROA is
not a drop-in replacement for them. `examples/extended_benchmark.py`
reproduces the extended tables.

## Use cases: where SKROA fits

SKROA is built for **box-constrained black-box minimization** when:

- the objective is a simulation, model, or metric you can evaluate but not
  differentiate;
- the landscape is smooth enough (or partly smooth) that finite-difference
  gradients help within a limited iteration count;
- dimensions are small to medium (roughly 1–30);
- the budget is counted in iterations or wall time, or evaluator calls are
  cheap enough for the extra gradient probes;
- you need seeded reproducibility, a hard bounds guarantee, and a reported
  evaluation count.

Common uses:

- **Hyperparameter tuning** of scikit-learn models (`SKROAMLTuner`).
- **Engineering design and calibration**: choose parameters for a simulator,
  controller, or physical model to minimize error or cost.
- **Policy and scheduling tuning**: tune weights or thresholds in a decision
  rule, queue policy, or controller.
- **Multi-objective trade-off design** (`MO-SKROA`): map a Pareto front for
  two competing objectives with a capped archive.
- **Teaching and research**: a compact, readable hybrid swarm/memetic
  baseline with ablations, evaluation counting, and statistical tests.

When another optimizer is the better choice:

- **Tight evaluation budgets** where every call is expensive: at D=10 and
  50 agents, SKROA uses about 2× more evaluations per iteration than PSO
  because of gradient probes (the default cap is 10% of the swarm).
- **High-dimensional problems**: finite-difference probes grow with dimension.
- **Very noisy or discontinuous objectives**: gradient estimates can point
  the wrong way. Prefer PSO, Differential Evolution, or CMA-ES.
- **Mature production solvers**: use SciPy, CMA-ES, or a domain solver when
  it already handles the problem class.

No single metaheuristic is best on every problem (the No Free Lunch result).
The tables above show the real position: SKROA is strongest on Rosenbrock and
Schwefel at equal evaluation budgets, ties on Griewank and Styblinski-Tang,
and trails PSO, SciPy-DE, or CMA-ES on several other classic functions. Use it
where its gradient-assisted search fits, not as a universal winner.

## Known gaps

- Performance is mixed: SKROA significantly beats PSO on Rosenbrock and
  Schwefel at equal evaluations, but PSO is still better on Rastrigin, Ackley,
  Sphere, and Levy. SciPy-DE and CMA-ES beat SKROA on most of the extended
  classic suite. SKROA also takes more wall-clock time per run.
- The official CEC benchmark data sets (shifted/rotated functions and their
  definitions) are still not included; the extended suite uses 8 classic
  functions at D=10. The MO comparison is small (5 trials, 60 iterations) and
  found no clamping effect; larger ZDT/CEC-MO studies remain open.
- The ML tuner benchmark is one small dataset and a single run; it is a smoke
  check, not a broad study.
- The docs site builds cleanly locally and the GitHub Pages workflow build
  succeeds, but the deploy job fails until GitHub Pages is enabled in the
  repository settings with source "GitHub Actions".
- Version 1.2.0 is committed, tagged `v1.2.0`, pushed to `main`, and published
  on PyPI (`https://pypi.org/project/krna/1.2.0/`).

## Ablation studies and stronger opponents

Every SKROA operator can be switched off at construction (`use_biphasic`,
`use_clamping`, `use_culm_abortion`), and `krna ablation --trials 30` runs the
full study — full SKROA vs. each crippled variant on every landscape, seeded
identically, tested with the same Wilcoxon machinery
(`results/logs/ablation_metrics.csv`). How the algorithm works under the hood:
[algorithms/SKROA.md](algorithms/SKROA.md).

The benchmark suite can also field **SciPy Differential Evolution** and
**CMA-ES** (install `pip install scipy cma`) alongside PSO:

```bash
krna benchmark --trials 30   # SKROA vs PSO + SciPy-DE + CMA-ES (when installed)
```

Each opponent's CSV row carries its mean evaluation count, so iteration-budget
and evaluation-budget readings are both possible.

## Statistical significance testing

Comparing two metaheuristics by eyeballing mean fitness is not publishable —
differences can be noise. The benchmark suite therefore reports, for every
landscape, a **two-sided Wilcoxon rank-sum test** (Mann-Whitney U) between the
SKROA and PSO final best-fitness samples, with tie correction and continuity
correction, plus **Cohen's r** effect size. Both are implemented in
`krna.stats` with NumPy only and are cross-checked against
`scipy.stats.mannwhitneyu` in the test suite.

Each `benchmark_metrics.csv` row for an opponent carries `P_Value_RankSum`,
`Effect_Size_r`, and a plain-language `Statistical_Verdict`; the console
prints a `[STATS]` line per landscape. Use at least 30 independent runs
(`--trials 30`) for stable estimates.

You can also test your own samples:

```python
from krna import wilcoxon_rank_sum, cohens_r, bonferroni_correct, holm_correct
from krna import friedman_test

result = wilcoxon_rank_sum(fitness_a, fitness_b)  # exact when cheap, else normal
print(result.u_statistic, result.p_value, result.is_significant, result.method)
print("effect size r =", cohens_r(fitness_a, fitness_b))
adjusted = holm_correct([result.p_value, 0.02])       # step-down family-wise control
friedman = friedman_test(score_matrix)                # shape (algorithms, problems)
```

Small samples use the exact permutation rank-sum distribution automatically
(`method="auto"`); larger samples use the continuity-corrected normal
approximation with tie correction. Non-finite values raise `ValueError`.
For multi-problem studies, `holm_correct` and `friedman_test` are provided.

## Methodology and reproducibility

- **Minimization everywhere.** Evaluators map an `(n_agents, dim)` array of
  candidate positions to an `(n_agents,)` array of fitness values; lower is
  better.
- **Seeded runs.** All stochastic operators draw from a NumPy `Generator`
  seeded at construction. Two runs with the same seed produce bit-identical
  convergence curves (verified by test).
- **Bounds are a hard contract.** No point is ever handed to your evaluator
  outside `[low, high]` — gradient probes fold inward at boundaries
  (`krna.gradient`).
- **Exploration/exploitation split.** `delta_threshold=None` uses a quantile
  that grows from 25% to 75% exploiting across the budget, capped to at most
  `max_exploit_fraction` (default 10%) of the swarm. Exploiters combine
  Adam-scaled gradient steps with personal/global-best attraction; explorers
  use decaying Lévy flights plus the same swarm memory. Stalled exploiting
  agents are respawned near the best solution after `max_stagnation_steps`
  non-improving iterations (Culm-Abortion).
- **Fair benchmarking.** SKROA and PSO receive identical iteration budgets,
  swarm sizes, seeds, and evaluation functions per trial. Because SKROA
  counts gradient probes, report evaluation-matched runs too (raise PSO's
  `max_iters` to match SKROA's `total_evals`); see the benchmark tables.

## Documentation site

The docs site is built with MkDocs (`mkdocs.yml`, pages in `docs/`). Build
and check it locally with `python -m mkdocs build --strict`. The
`.github/workflows/docs.yml` workflow builds and deploys it to GitHub Pages
when the repository is pushed to `main` (enable Pages with source "GitHub
Actions" in repository settings). Runnable examples live in `examples/`.

## Running the tests

```bash
python -m unittest discover -s tests -v
python -m ruff check krna tests examples        # lint
python -m mypy krna                             # type check
python -m coverage run -m unittest discover -s tests && python -m coverage report
python -m mkdocs build --strict                # build docs site
```

Coverage is gated at 80% (currently about 93%), and CI runs lint, type
checks, coverage, package build, and the docs build.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, ground rules,
and pull-request checks. Notable changes are recorded in
[CHANGELOG.md](CHANGELOG.md).

## Provenance and licensing

- The package is released under the MIT license — see [LICENSE](LICENSE).
  The copyright notice names only the project author; no third-party code is
  bundled.
- SKROA and MO-SKROA are original implementations. Their building blocks are
  standard published ideas: Mantegna's Lévy-flight algorithm, finite-difference
  gradients, particle-swarm search, and non-dominated sorting.
- Rastrigin, Ackley, Rosenbrock, Sphere, Griewank, Levy, Schwefel,
  Styblinski-Tang, ZDT1, and ZDT2 are standard mathematical test
  functions implemented directly from their published formulas. Mathematical
  formulas and benchmark definitions are not copyrighted code; the NumPy
  implementations here were written for this project.
- `PSO` is a from-scratch implementation of the standard global-best PSO with
  linearly decaying inertia weight. SciPy's `differential_evolution` and the
  `cma` package are optional, unmodified comparisons used only in benchmarks.

## License

MIT — see [LICENSE](LICENSE).
