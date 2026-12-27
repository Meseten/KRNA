# SKROA — Algorithm Explainer

**SKROA** = **S**ympodial **K**awayan **R**hizome **O**ptimization **A**lgorithm.
It lives inside the **KRNA** package (**K**awayan **R**hizome **N**etwork
**A**lgorithm), where *kawayan* is Tagalog for **bamboo**. Source of record:
[`krna/skroa.py`](https://github.com/Meseten/KRNA/blob/main/krna/skroa.py), operators in
[`krna/operators.py`](https://github.com/Meseten/KRNA/blob/main/krna/operators.py), shared gradient kernel in
[`krna/gradient.py`](https://github.com/Meseten/KRNA/blob/main/krna/gradient.py).

> What it is: a gradient-free swarm optimizer for box-constrained minimization
> of black-box functions `f: [low, high]^D -> R`. What it is not: a supervised
> learning model — it never trains on data; it *searches*.

## The bamboo metaphor (and what it maps to)

Running bamboo spreads through underground **rhizomes**: it creeps widely
(exploration), sends up vertical **culms** (exploitation), and connects shoots
through a shared root network (swarm memory). A culm that fails gets aborted
and its resources go elsewhere (budget reallocation). Dense groves thin
themselves out (diversity preservation).

| Metaphor | Mechanism | Literature relative |
|---|---|---|
| Rhizome Creep | Decaying Lévy flights (Mantegna, β configurable, default 1.5) | Cuckoo Search, Lévy-PSO |
| Vertical Shoot | Bounds-aware finite-difference gradients adapted with Adam momentum and per-coordinate scaling | Memetic / local-search hybrids |
| Rhizome Network | Personal-best and global-best attraction with decaying inertia and velocity clamp | Particle Swarm Optimization |
| Sympodial Clamping | Bounded pairwise repulsion of crowded agents (span-relative, squared-distance kernel) | PSO repulsion variants |
| Culm-Abortion | Scale-invariant stagnation pruning of exploiters, respawn near the best | Stagnation-restart schemes |

Honest framing: SKROA is a **hybrid swarm/memetic algorithm** with a biphasic
(adaptive-quantile) exploration/exploitation policy. The metaphor names the
mechanisms; the mechanisms are what matter, and every one of them can be
switched off and measured (see [Ablation](#ablation)).

## Problem statement and notation

Given a black-box objective `f: [low, high]^D -> R`, find
`x* = argmin f(x)` using only function evaluations. The evaluator accepts an
`(N, D)` batch and returns `(N,)` fitness values (minimization). Both bounds
are finite and shared by every dimension.

- `T = max_iters` iteration budget; `N = n_agents`; `D = dim`
- `S = high - low` domain span
- `g_t` best position seen up to iteration `t`; `p_i` personal best of agent `i`
- `v_i` swarm velocity; `q_t = 0.25 + 0.5 * t / max(1, T - 1)` exploit quantile

## The loop

```text
initialize N positions uniformly in [low, high], velocities in [-0.1 S, 0.1 S]
evaluate fitness; set p_best = x, g_best = argmin f
for t in 1..T:
    # 1. Biphasic split (adaptive quantile; fixed delta_threshold optional)
    threshold = delta_threshold  or  quantile(fitness, q_t)
    state_i = 1 (exploit) if fitness_i <= threshold else 0 (explore)
    cap exploiters at max_exploit_fraction * N, keeping the lowest-fitness agents

    # 2. Culm-Abortion (relative improvement threshold)
    for exploiting agents with (prev_f - cur_f) < tau * max(|prev_f|, 1):
        stagnation_counter += 1
        if counter >= max_stagnation_steps:
            respawn x_i ~ clip(N(g_best, (0.3 S)^2), low, high)
            state_i = 0; counter = 0; reset velocity and Adam moments

    # 3. Rhizome Network velocity (decaying inertia w)
    v_i = w * v_i + c1 * r1 * (p_i - x_i) + c2 * r2 * (g_best - x_i)

    # 4. State 0: Rhizome Creep
    v_i += levy_flight(scale = levy_scale * S * (1 - 0.8 * t / T), beta = levy_beta)

    # 5. State 1: Vertical Shoot (Adam-scaled gradient)
    grad_i = bounds_aware_gradient(f, x_i, f_i)       # D probes, stays in bounds
    m_i = 0.9 m_i + 0.1 grad_i;  v_adam = 0.999 v_adam + 0.001 grad_i^2
    direction = m_hat / (sqrt(v_hat) + 1e-8)
    v_i -= gamma_lr * S * (1 - t / T)^2 * direction
    v_i += N(0, (sigma_jitter * S * (1 - t / T))^2)

    # 6. Apply velocity, Sympodial Clamping, hard bounds
    v_i = clip(v_i, ±0.1 S)
    x_trial_i = clip(x_i + v_i, low, high)
    # closer-than-epsilon weaker pairs push x_i along u_ij = (x_i-x_j)/(||x_i-x_j||+delta)
    x_trial = sympodial_clamping(x_trial, fitness, epsilon_clamp * S, eta)
    x_trial = clip(x_trial, low, high)

    # 7. Evaluate, update personal/global best, record convergence
    evaluate x_trial; update p_best, g_best
```

Key invariants (enforced in code, verified by tests):

- **Hard bounds contract.** No candidate or gradient probe is ever evaluated
  outside `[low, high]`; gradient probes fold inward at the boundary
  ([`krna/gradient.py`](https://github.com/Meseten/KRNA/blob/main/krna/gradient.py)).
- **Reproducibility.** Every stochastic draw comes from one seeded
  `np.random.Generator`; same seed and configuration give a bit-identical
  convergence curve.
- **Scale invariance.** Relative Culm-Abortion threshold, Adam per-coordinate
  gradient scaling, and span-relative clamping distance make behavior stable
  across objective scales.
- **Vectorization.** Gradients, Lévy steps, swarm memory, and clamping are
  computed for the whole swarm as array ops — no per-agent Python loops.

## Complexity

| Step | Time per iteration | Space |
|---|---|---|
| Swarm evaluation | `O(N)` evaluator calls | `O(N D)` |
| Biphasic split | `O(N)` | `O(N)` |
| Culm-Abortion | `O(N)` + respawn draws | `O(N D)` |
| Rhizome Network | `O(N D)` | `O(N D)` |
| Rhizome Creep (Lévy) | `O(N D)` draws | `O(N D)` |
| Vertical Shoot (gradient) | `O(N_exploit * D)` evaluator calls | `O(N_exploit D^2)` |
| Sympodial Clamping | `O(N^2 D)` | `O(N^2 + N D)` |

Evaluation counting covers every batch: swarm evaluations and gradient probes.
The result reports `total_evals` so papers can compare at equal evaluation
budgets as well as equal iteration budgets.

## Termination and invariants

- The loop runs exactly `max_iters` iterations (fixed budget, no hidden early
  stop). Exploration and exploitation both occur every iteration: the exploit
  quantile is bounded to `[0.25, 0.75]` when `delta_threshold=None`, and the
  exploiter count is capped by `max_exploit_fraction` (default 10%).
- `convergence_curve[t]` is the best fitness observed through iteration `t`.
- Non-finite fitness values raise `ValueError`.
- Invalid configuration (non-positive `dim`/`n_agents`/`max_iters`, inverted or
  non-finite bounds, negative/non-finite hyperparameters, invalid `levy_beta`
  or inertia ordering) raises `ValueError` before any evaluation; a
  non-callable evaluator raises `TypeError`; an evaluator returning the wrong
  shape raises `ValueError` at evaluation time.
- Calling `optimize()` more than once resets the evaluation counter and starts
  from the current RNG state.

## Hyperparameters

| Parameter | Default | Role |
|---|---|---|
| `n_agents` | 50 | swarm size |
| `max_iters` | 1000 | iteration budget |
| `delta_threshold` | `None` | exploit cutoff; `None` = growing quantile (25% to 75%) |
| `tau_stagnation` | `1e-4` | relative improvement threshold for Culm-Abortion |
| `max_stagnation_steps` | 10 | stalled steps tolerated before respawn |
| `epsilon_clamp` | `1e-2` | repulsion trigger distance (× domain span) |
| `gamma_lr` | 0.05 | initial Adam-scaled gradient step (× domain span), decays quadratically |
| `levy_scale` | 0.01 | initial Lévy step scale (× domain span) |
| `levy_beta` | 1.5 | Lévy stability parameter in `(0, 2]` |
| `inertia_max` / `inertia_min` | 0.9 / 0.4 | linearly decaying inertia |
| `cognitive_weight` / `social_weight` | 1.5 / 1.5 | personal-best / global-best pull |
| `max_exploit_fraction` | 0.1 | max share of swarm exploiting per iteration (limits gradient probes) |
| `sigma_jitter` | `1e-4` | initial Gaussian jitter (× domain span), decays to zero |
| `seed` | 42 | RNG seed |

## Ablation

Each operator can be disabled at construction to measure its contribution:

```python
SKROA(..., use_biphasic=False)       # whole swarm explores via Lévy flights
SKROA(..., use_clamping=False)       # no anti-collision repulsion
SKROA(..., use_culm_abortion=False)  # stalled exploiters are never pruned
```

Run the full study — all variants × all landscapes × N seeds, Wilcoxon-tested
against full SKROA — with:

```bash
krna ablation --trials 30
```

Results land in `results/logs/ablation_metrics.csv` and
`results/plots/ablation_convergence.png`. All variants share per-trial seeds,
so comparisons are paired at the seed level.

## Multi-objective and ML tuning

- **MO-SKROA** ([`krna/mo_skroa.py`](https://github.com/Meseten/KRNA/blob/main/krna/mo_skroa.py)) maintains a
  deduplicated non-dominated archive (optional crowding-distance cap). It
  scalarizes objectives with random positive and signed weights to reach
  convex and non-convex front regions; non-dominated agents exploit, capped at
  half the swarm; crowding-distance selection chooses which ones. Sympodial
  Clamping uses symmetric distance-based repulsion (no index or rank bias).
  Quality is measured by `hypervolume_2d` and `inverted_generational_distance`
  ([`krna/mo_metrics.py`](https://github.com/Meseten/KRNA/blob/main/krna/mo_metrics.py)).
- **SKROAMLTuner** ([`krna/ml_tuning.py`](https://github.com/Meseten/KRNA/blob/main/krna/ml_tuning.py)) maps SKROA's
  continuous `[0, 1]^D` coordinates onto int / float / log_float / categorical
  hyperparameters of any scikit-learn estimator and minimizes `1 - CV score`
  (accuracy for classification, R² for regression). It auto-selects stratified
  or plain K-fold CV, gives invalid combinations the penalty fitness `1e6`,
  reports `best_accuracy_percent` only for classification, and returns a
  refitted `best_estimator` together with `best_score` and `score_metric`.

## Provenance and licensing

This implementation is original code released under the MIT license. The
operators implement published standard mathematics: Mantegna's Lévy-flight
algorithm, finite-difference gradients, Adam gradient adaptation, particle
swarm memory, pairwise repulsion, and stagnation restart. Rastrigin, Ackley,
Rosenbrock, ZDT1, and ZDT2 are standard benchmark formulas implemented from
their definitions. No third-party source code is copied into the package.

## Positioning (read this before citing SKROA)

Closest relatives: **PSO** (shared swarm memory skeleton — shipped as
[`krna/baselines.PSO`](https://github.com/Meseten/KRNA/blob/main/krna/baselines.py)), Differential Evolution,
CMA-ES, and the broader memetic-algorithm family. Bamboo-inspired metaphor
neighbors exist in the literature (e.g., BFGO, Bamboo Forest Growth
Optimization).

See the README benchmark table for the current measured comparison. SKROA pays
extra finite-difference evaluations per exploiting agent, so compare both
iteration budgets and `total_evals` budgets. Before claiming SKROA as a
contribution in academic work, run:

1. `krna benchmark` against the full opponent panel (PSO, SciPy DE, CMA-ES);
2. `krna ablation` to isolate which operators earn their keep;
3. problem classes where exploration-heavy budgets plausibly pay off
   (rugged, noisy, or expensive objectives).

If it does not win somewhere, the honest positioning is a well-engineered,
reproducible, statistically transparent optimization framework — which is the
reason this package exists.
