"""
KRNA - Kawayan Rhizome Network Algorithm
========================================
KRNA is the package; SKROA (Sympodial Kawayan Rhizome Optimization Algorithm)
is its core engine. SKROA is a biphasic continuous optimization framework:
Rhizome Creep (decaying Lévy-flight exploration) alternates with Vertical
Shoot (Adam-scaled gradient-guided exploitation), combined with Rhizome
Network memory (personal and global best attraction) and Sympodial Clamping
anti-collision and Culm-Abortion stagnation pruning.

Quick start (single-objective)::

    from krna import SKROA
    from krna.benchmarks import rastrigin

    optimizer = SKROA(
        evaluator=rastrigin,       # (N, D) positions -> (N,) fitness
        bounds=(-5.12, 5.12),
        dim=10,
        n_agents=50,
        max_iters=500,
    )
    result = optimizer.optimize()
    print(result["g_best_fit"], result["g_best_pos"])

Optional modules::

    from krna.mo_skroa import MOSKROA          # multi-objective optimization
    from krna.ml_tuning import SKROAMLTuner   # pip install krna[ml]
"""

from krna.baselines import PSO
from krna.mo_benchmarks import (
    zdt1_pareto_front,
    zdt2_pareto_front,
)
from krna.mo_metrics import hypervolume_2d, inverted_generational_distance
from krna.mo_skroa import MOSKROA, Archive, crowding_distances, get_non_dominated_mask
from krna.operators import (
    apply_culm_abortion,
    apply_sympodial_clamping,
    levy_flight_step,
)
from krna.skroa import SKROA
from krna.stats import (
    FriedmanResult,
    RankSumResult,
    bonferroni_correct,
    chi2_sf,
    cohens_r,
    friedman_test,
    holm_correct,
    wilcoxon_rank_sum,
)
from krna.types import (
    Bounds,
    Evaluator,
    MLTuningResult,
    MultiObjectiveResult,
    OptimizationResult,
)

__version__ = "1.2.0"

__all__ = [
    "MOSKROA",
    "PSO",
    "SKROA",
    "Archive",
    "Bounds",
    "Evaluator",
    "FriedmanResult",
    "MLTuningResult",
    "MultiObjectiveResult",
    "OptimizationResult",
    "RankSumResult",
    "__version__",
    "apply_culm_abortion",
    "apply_sympodial_clamping",
    "bonferroni_correct",
    "chi2_sf",
    "cohens_r",
    "crowding_distances",
    "friedman_test",
    "get_non_dominated_mask",
    "holm_correct",
    "hypervolume_2d",
    "inverted_generational_distance",
    "levy_flight_step",
    "wilcoxon_rank_sum",
    "zdt1_pareto_front",
    "zdt2_pareto_front",
]
