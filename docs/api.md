# API Reference

## Core optimizers

- `SKROA(evaluator, bounds, dim, n_agents, max_iters, seed=42, ...)`
  - `optimize() -> OptimizationResult`
  - Result keys: `g_best_pos`, `g_best_fit`, `convergence_curve`,
    `exec_time_ms`, `total_aborts`, `total_evals`, `best_agent_history`.
  - Main hyperparameters: `gamma_lr=0.05`, `levy_scale=0.01`,
    `levy_beta=1.5`, `inertia_max=0.9`, `inertia_min=0.4`,
    `cognitive_weight=1.5`, `social_weight=1.5`,
    `max_exploit_fraction=0.1`, `sigma_jitter=1e-4`,
    `epsilon_clamp=0.1`, `tau_stagnation=1e-4`.
  - Ablation flags: `use_biphasic`, `use_clamping`, `use_culm_abortion`.
- `PSO(evaluator, bounds, dim, n_agents, max_iters, seed=42)`
  - Baseline particle swarm optimizer with the same bound contract.
- `MOSKROA(evaluator, bounds, dim, n_agents, max_iters, seed=42, ...)`
  - Multi-objective SKROA with an external Pareto archive.
  - Ablation flags: `use_clamping`, `use_gradient`.
  - Result keys: `pareto_front_positions`, `pareto_front_fitness`,
    `archive_size`, `hypervolume`, `igd`, `convergence_curve`.

## Benchmarking and statistics

- `krna.benchmarks.get_benchmark(name)` returns a `BenchmarkFunction` for
  `rastrigin`, `ackley`, `rosenbrock`, `sphere`, `griewank`, `levy`,
  `schwefel`, and `styblinski_tang`.
- `krna.benchmarks.run_one(...)` runs SKROA, PSO, SciPy-DE, or CMA-ES and
  returns a common result dictionary with `total_evals`.
- `krna.benchmarks.summarize_comparison(...)` returns medians, means,
  Wilcoxon p-value, Cohen's r, and a plain-language verdict.
- `krna.stats` provides `wilcoxon_rank_sum`, `cohens_r`, `holm_correct`,
  `bonferroni_correct`, `friedman_test`, and `chi2_sf`.
- `krna.mo_metrics` provides `hypervolume_2d`, `inverted_generational_distance`,
  `crowding_distances`, and `get_non_dominated_mask`.
- `krna.ml_tuning.SKROAMLTuner` tunes scikit-learn estimators with
  cross-validated fitness.

## Types

Public result dictionaries use `TypedDict` contracts in `krna.types`.
