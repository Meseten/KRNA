# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-27

### Added

- Rhizome Network swarm memory in SKROA: per-agent personal best, global-best
  attraction, linearly decaying inertia, and clamped velocity. Exploiters add
  Adam-scaled, bounds-aware finite-difference gradient descent to the velocity
  with a learning rate that decays quadratically to zero and jitter that decays
  to zero; explorers add decaying Lévy flights with configurable `levy_beta`.
- Adaptive exploration/exploitation split: with `delta_threshold=None`, the
  exploit quantile grows from 25% to 75% across the budget, and the exploiter
  count is capped by `max_exploit_fraction` (default `0.1`) to limit gradient
  probe cost.
- Relative (scale-invariant) Culm-Abortion stagnation threshold; span-scaled
  Sympodial Clamping distance.
- Bounded, distance-based clamping math with tie handling, coincident-agent
  separation, optional symmetric repulsion, and squared-distance memory
  reduction (no `N x N x D` tensor).
- MO-SKROA: signed+positive weighted scalarization, exploit cap, symmetric
  clamping (no index bias), archive deduplication and crowding-distance
  truncation, and NaN rejection.
- `krna.mo_metrics`: `hypervolume_2d`, `inverted_generational_distance`;
  `zdt1_pareto_front`, `zdt2_pareto_front` reference fronts; printed by
  `krna mo-benchmark`.
- Statistics: exact small-sample Mann-Whitney via `method="auto"/"exact"`,
  signed `z_statistic`, direct `cohens_r` computation, `holm_correct`,
  `friedman_test`, and `chi2_sf`.
- ML tuner: `task` auto-detection (StratifiedKFold vs KFold); classification
  scores accuracy and regression scores R² (`scoring="r2"`); `INVALID_FITNESS`
  penalty raised to `1e6` so it stays worse than any valid error; result adds
  `best_score` and `score_metric`, reports `best_accuracy_percent` only for
  classification, and returns `best_estimator` refit on all data; `log_float`
  requires `min > 0`; `skroa_kwargs` override and `verbose`.
- README: 30-trial iteration-matched and evaluation-matched SKROA vs PSO
  tables, committed comparison figure (`docs/benchmark_comparison.png`), use
  cases, and an explicit limitations section.
- Benchmark tests for SciPy-DE evaluation counting and CMA-ES tracking;
  CMA-ES now tracks the all-time best across generations; SciPy-DE counts
  evaluations and records a per-generation convergence curve; PSO no longer
  double-evaluates the initial swarm.
- Extended classic benchmark suite (`sphere`, `griewank`, `levy`, `schwefel`,
  `styblinski_tang`) plus committed extended and held-out equal-evaluation
  tables against PSO, SciPy-DE, and CMA-ES (10 trials, D=10).
- MO-SKROA ablation toggles `use_clamping` and `use_gradient`; 5-trial ZDT1/ZDT2
  comparison against a random-search baseline and both ablations
  (`docs/mo_comparison.csv`, `examples/mo_benchmark_comparison.py`).
- ML tuner benchmark against `RandomizedSearchCV` and `GridSearchCV` on a
  small breast-cancer SVM task (`examples/ml_tuner_benchmark.py`).
- MkDocs documentation site (`mkdocs.yml`, `docs/` pages) with a GitHub Pages
  deploy workflow; `examples/` directory with quickstart, ML tuning, MO
  comparison, and ML benchmark scripts.
- Developer tooling: Ruff lint, mypy type check, and coverage gate (80% fail
  threshold) in `pyproject.toml` and CI; tests for the benchmark/ablation and
  sensitivity suites, CLI paths, extended functions, and MO ablations.

### Fixed

- Non-finite fitness/objective values are rejected by SKROA, PSO, MO-SKROA,
  archive updates, and statistics instead of silently corrupting results.
- Operator validation accepts NumPy scalars and rejects booleans and
  non-integer step counts.
- `requirements.txt` lists the optional SciPy and CMA-ES benchmark packages.

## [1.1.0] - 2026-12-26

### Added

- `krna.types`: public typing contracts (`Evaluator`, `Bounds`,
  `OptimizationResult`, `MultiObjectiveResult`, `MLTuningResult`) and a
  `krna/py.typed` marker; package classifier `Typing :: Typed`.
- Shared validation layer (`krna._validation`) used by SKROA, MO-SKROA, and PSO,
  plus a counting evaluator that resets at the start of each `optimize()` call.
- PSO now validates its configuration, checks evaluator output shapes, and
  reports `total_evals`, matching the SKROA result contract.
- MO-SKROA now validates its configuration and evaluator shape, resets its
  archive between runs, and reports `total_evals`.
- CLI: `--version` flag, `krna sensitivity` command, positive-integer argument
  checking, and clear errors when optional dependencies are missing.
- Packaging extras `krna[bench]` (SciPy, CMA-ES) and `krna[dev]`; project
  changelog URL.
- Algorithm explainer: formal problem statement, complexity table, termination
  rules, and provenance section (`algorithms/SKROA.md`).

### Fixed

- `wilcoxon_rank_sum(..., alpha=...)` now respects `alpha` in
  `RankSumResult.is_significant` (previously hardcoded to 0.05).
- `bonferroni_correct` validates that p-values are finite and in `[0, 1]`.
- Input validation added across operators, gradients, archive updates, ML
  tuner data/folds, benchmark suite budgets, and sensitivity sweeps.
- `SKROA.optimize()` resets its evaluation counter so repeated runs report
  per-run `total_evals` and abort counts as plain Python `int`.

## [1.0.2] - 2026-09-18

### Added

- Ablation-study support: SKROA constructors accept `use_biphasic`,
  `use_clamping`, and `use_culm_abortion` toggles, and `krna ablation`
  (or `execute_ablation_suite`) measures each operator's contribution with
  seed-paired Wilcoxon tests against full SKROA.
- Benchmark opponents beyond PSO: SciPy's `differential_evolution` and CMA-ES
  (via the optional `cma` package) join the panel with the same rank-sum
  reporting; per-algorithm evaluation counts are logged for budget-matched
  comparisons.
- `algorithms/SKROA.md`: operator-by-operator explainer with pseudocode, the
  bamboo metaphor mapping, and honest positioning guidance.
- README badges (PyPI version/downloads, Python versions, license, CI status).

### Fixed

- Naming consistency: SKROA expands to "Sympodial Kawayan Rhizome Optimization
  Algorithm" (KRNA remains the package/Network name) in `pyproject.toml`,
  package docstring, and CLI docstring.

## [1.0.1] - 2026-09-18

### Added

- PyPI publishing via GitHub Actions Trusted Publishing (`.github/workflows/publish.yml`): builds the sdist and wheel and uploads them on version tags (`v*`) using OIDC — no API tokens.
- CI workflow (`.github/workflows/tests.yml`) running the 50-test unittest suite on Python 3.11–3.13 for every push and pull request to `main`.
- README: random forest hyperparameter tuning example (`SKROAMLTuner` with `RandomForestClassifier`).

## [1.0.0] - 2026-09-18

### Added

- Biphasic continuous optimizer `SKROA` (Rhizome Creep exploration via Lévy
  flights, Vertical Shoot exploitation via finite-difference gradients) with
  Sympodial Clamping anti-collision and Culm-Abortion stagnation pruning.
- Multi-objective `MOSKROA` with a non-dominated archive, mapped on the ZDT1/ZDT2
  benchmarks; baseline `PSO` for comparison; Rastrigin/Ackley/Rosenbrock
  landscapes; a parameter sensitivity sweep harness; and an scikit-learn
  hyperparameter tuner (`SKROAMLTuner`).
- Statistical significance testing (`krna.stats`): two-sided Wilcoxon rank-sum
  test with tie correction and continuity correction (cross-checked against
  `scipy.stats.mannwhitneyu`), Cohen's r effect size, and Bonferroni
  correction — all NumPy-only. Benchmark telemetry CSV reports p-values,
  effect sizes, and per-pair verdicts.
- Shared bounds-aware gradient kernel (`krna.gradient`) used by both engines.
- Reproducibility via seeded `np.random.Generator` throughout.
- Public API exports from the `krna` package root; MIT license; PEP 621/639
  packaging with optional extras (`krna[plots]`, `krna[ml]`).
- 50 unit tests covering operators, engines, benchmarks, statistics, and the
  ML tuner.

### Fixed

- Culm-Abortion now counts fitness *regressions* as stagnation (previously an
  agent whose fitness worsened was treated as progressing and never pruned).
- Finite-difference gradient probes stay inside the declared bounds in both
  SKROA and MO-SKROA (shared `krna.gradient` kernel); objectives undefined
  outside the box no longer break exploitation.
- ML tuner no longer crashes with `TypeError` on estimators without a
  `random_state` parameter.
- Sensitivity heatmap no longer crashes on NaN / constant fitness matrices.
- Convergence plot grid sizes to the benchmark list and reports the true
  dimensionality instead of a hardcoded "D=10".
- ZDT benchmarks raise `ValueError` for dimensionality below 2 instead of
  silently dividing by zero.
- Constructors reject invalid configurations (dim/n_agents/max_iters below 1,
  inverted or non-finite bounds); evaluators returning wrong shapes fail
  loudly with an explanatory error.

### Changed

- Core package depends only on NumPy; Matplotlib and scikit-learn are optional
  extras. SciPy was removed as a runtime dependency.
- Repository hygiene: venv, results, build artifacts, and `__pycache__` are no
  longer tracked in git.
