"""
KRNA / MO-SKROA and ML Tuner Verification Suite
================================================
Tests for non-dominated sorting, archive integrity, ZDT benchmarks,
and the continuous-to-hyperparameter mapper.
"""

from __future__ import annotations

import unittest

import numpy as np

from krna import (
    MOSKROA,
    Archive,
    crowding_distances,
    get_non_dominated_mask,
    hypervolume_2d,
    inverted_generational_distance,
    zdt1_pareto_front,
    zdt2_pareto_front,
)
from krna.ml_tuning import INVALID_FITNESS, HyperparameterMapper
from krna.mo_benchmarks import zdt1, zdt2


class TestNonDominatedMask(unittest.TestCase):

    def test_identifies_dominated_points(self) -> None:
        # Point 1 is dominated by point 0 (worse in both objectives)
        F = np.array([
            [1.0, 1.0],
            [2.0, 2.0],
            [0.5, 3.0],  # trade-off: non-dominated
        ])
        mask = get_non_dominated_mask(F)
        self.assertTrue(mask[0])
        self.assertFalse(mask[1])
        self.assertTrue(mask[2])

    def test_all_equal_points_are_all_non_dominated(self) -> None:
        F = np.ones((4, 2))
        self.assertTrue(np.all(get_non_dominated_mask(F)))

    def test_rejects_non_2d_input(self) -> None:
        with self.assertRaises(ValueError):
            get_non_dominated_mask(np.ones(4))


class TestArchive(unittest.TestCase):

    def test_archive_grows_and_prunes(self) -> None:
        archive = Archive()
        archive.update(
            np.array([[0.0], [1.0]]),
            np.array([[0.0, 1.0], [1.0, 0.0]]),
        )
        self.assertEqual(len(archive.positions), 2)

        # A dominated point must not enter the archive
        archive.update(np.array([[0.5]]), np.array([[1.0, 1.0]]))
        self.assertEqual(len(archive.positions), 2)

        # A dominating point evicts everything it beats
        archive.update(np.array([[9.0]]), np.array([[0.0, 0.0]]))
        self.assertEqual(len(archive.positions), 1)
        np.testing.assert_allclose(archive.fitness[0], [0.0, 0.0])

    def test_archive_shapes_stay_2d(self) -> None:
        archive = Archive()
        archive.update(np.zeros((3, 2)), np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]]))
        self.assertEqual(archive.positions.shape, (3, 2))
        self.assertEqual(archive.fitness.shape, (3, 2))

    def test_archive_deduplicates_equal_objectives(self) -> None:
        archive = Archive()
        archive.update(np.zeros((3, 2)), np.ones((3, 2)))
        self.assertEqual(archive.fitness.shape, (1, 2))

    def test_archive_max_size_truncates(self) -> None:
        archive = Archive(max_size=2)
        fitness = np.array([[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]])
        archive.update(np.zeros((4, 2)), fitness)
        self.assertEqual(archive.fitness.shape[0], 2)

    def test_archive_rejects_mismatched_rows(self) -> None:
        archive = Archive()
        with self.assertRaises(ValueError):
            archive.update(np.zeros((3, 2)), np.zeros((2, 2)))

    def test_archive_rejects_non_finite_values(self) -> None:
        archive = Archive()
        with self.assertRaises(ValueError):
            archive.update(np.zeros((1, 2)), np.array([[0.0, np.nan]]))

    def test_crowding_distances_marks_boundaries(self) -> None:
        dist = crowding_distances(np.array([[0.0, 4.0], [1.0, 3.0], [4.0, 0.0]]))
        self.assertTrue(np.isinf(dist[0]) and np.isinf(dist[2]))
        self.assertTrue(np.isfinite(dist[1]))


class TestZDTBenchmarks(unittest.TestCase):

    def test_zdt1_known_front_values(self) -> None:
        # On the front (g=1): f2 = 1 - sqrt(f1); x_i = 0 for i >= 2
        X = np.array([[0.0, 0.0], [0.25, 0.0], [1.0, 0.0]])
        F = zdt1(X)
        np.testing.assert_allclose(F[:, 0], [0.0, 0.25, 1.0], atol=1e-12)
        np.testing.assert_allclose(F[:, 1], [1.0, 0.5, 0.0], atol=1e-12)

    def test_zdt2_known_front_values(self) -> None:
        # On the front (g=1): f2 = 1 - f1^2; x_i = 0 for i >= 2
        X = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
        F = zdt2(X)
        np.testing.assert_allclose(F[:, 1], [1.0, 0.75, 0.0], atol=1e-12)

    def test_zdt_rejects_dim_below_two(self) -> None:
        with self.assertRaises(ValueError):
            zdt1(np.zeros(1))
        with self.assertRaises(ValueError):
            zdt2(np.zeros(1))


class TestMOSKROAEngine(unittest.TestCase):

    def test_produces_finite_pareto_front(self) -> None:
        opt = MOSKROA(
            evaluator=zdt1,
            bounds=(0.0, 1.0),
            dim=8,
            n_agents=40,
            max_iters=30,
            seed=5,
        )
        res = opt.optimize()
        pf = res["pareto_front_fitness"]
        self.assertGreater(res["archive_size"], 0)
        self.assertEqual(pf.shape[1], 2)
        self.assertTrue(np.all(np.isfinite(pf)))
        self.assertTrue(np.all(pf >= 0.0))
        # Front must actually span objective 1
        self.assertGreater(pf[:, 0].max() - pf[:, 0].min(), 0.1)
        self.assertGreater(res["total_evals"], 0)

    def test_rejects_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            MOSKROA(evaluator=zdt1, bounds=(0.0, 1.0), dim=4, n_objectives=1)
        with self.assertRaises(ValueError):
            MOSKROA(evaluator=zdt1, bounds=(1.0, 0.0), dim=4)
        with self.assertRaises(ValueError):
            MOSKROA(evaluator=zdt1, bounds=(0.0, 1.0), dim=4, levy_scale=-0.1)

    def test_evaluator_shape_mismatch_rejected(self) -> None:
        opt = MOSKROA(
            evaluator=lambda X: np.zeros((X.shape[0], 3)),
            bounds=(0.0, 1.0),
            dim=4,
            n_agents=5,
            max_iters=2,
            seed=1,
        )
        with self.assertRaises(ValueError):
            opt.optimize()


class TestMOMetrics(unittest.TestCase):

    def test_hypervolume_known_rectangle(self) -> None:
        # One point (1, 2) with reference (3, 4) dominates a 2 x 2 square.
        self.assertAlmostEqual(hypervolume_2d(np.array([[1.0, 2.0]]), (3.0, 4.0)), 4.0)
        self.assertEqual(hypervolume_2d(np.array([[5.0, 5.0]]), (3.0, 4.0)), 0.0)

    def test_hypervolume_of_two_point_front(self) -> None:
        front = np.array([[0.0, 0.5], [0.5, 0.0]])
        self.assertAlmostEqual(hypervolume_2d(front, (1.0, 1.0)), 0.75)

    def test_igd_zero_for_identical_front(self) -> None:
        front = zdt1_pareto_front(50)
        self.assertAlmostEqual(inverted_generational_distance(front, front), 0.0)

    def test_zdt_front_shapes(self) -> None:
        self.assertEqual(zdt1_pareto_front(10).shape, (10, 2))
        self.assertEqual(zdt2_pareto_front(10).shape, (10, 2))


class TestMLTunerEvaluator(unittest.TestCase):

    def test_evaluate_single_tolerates_estimators_without_random_state(self) -> None:
        """
        The tuner must not crash with TypeError for model classes that do not
        accept random_state. The dummy model lacks fit/predict, so CV scoring
        fails and the documented penalty fitness (INVALID_FITNESS) is returned.
        """
        from krna.ml_tuning import SKROAMLTuner

        class NoRandomState:
            def __init__(self, C: float = 1.0):
                self.C = C

        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 1))
        y = (X[:, 0] > 0).astype(int)
        tuner = SKROAMLTuner(
            model_class=NoRandomState,
            param_space={"C": {"type": "log_float", "min": 1e-2, "max": 1e2}},
            X=X,
            y=y,
            cv_folds=2,
            n_agents=3,
            max_iters=1,
            seed=0,
        )
        self.assertEqual(
            tuner._evaluate_single(np.array([0.5])), INVALID_FITNESS
        )


class TestMLTunerConfiguration(unittest.TestCase):

    def test_task_autodetect_and_kwargs_guard(self) -> None:
        from krna.ml_tuning import SKROAMLTuner

        class Dummy:
            def __init__(self, C: float = 1.0):
                self.C = C

        rng = np.random.default_rng(0)
        X = rng.normal(size=(12, 2))
        y_reg = X[:, 0] + rng.normal(size=12)
        tuner = SKROAMLTuner(
            model_class=Dummy,
            param_space={"C": {"type": "float", "min": 0.1, "max": 1.0}},
            X=X,
            y=y_reg,
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            seed=0,
        )
        self.assertEqual(tuner.task, "regression")
        self.assertEqual(tuner.scoring, "r2")
        tuner_clf = SKROAMLTuner(
            model_class=Dummy,
            param_space={"C": {"type": "float", "min": 0.1, "max": 1.0}},
            X=X,
            y=np.array([0, 1] * 6),
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            seed=0,
            task="classification",
        )
        self.assertEqual(tuner_clf.task, "classification")
        self.assertEqual(tuner_clf.scoring, "accuracy")
        with self.assertRaises(ValueError):
            SKROAMLTuner(
                model_class=Dummy,
                param_space={"C": {"type": "float", "min": 0.1, "max": 1.0}},
                X=X,
                y=y_reg,
                cv_folds=2,
                task="banana",
            )
        with self.assertRaises(ValueError):
            SKROAMLTuner(
                model_class=Dummy,
                param_space={"C": {"type": "float", "min": 0.1, "max": 1.0}},
                X=X,
                y=y_reg,
                cv_folds=2,
                skroa_kwargs={"dim": 3},
            )


class TestMLTunerScoringAndResults(unittest.TestCase):

    @staticmethod
    def _regression_data() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 2))
        y = 2.0 * X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=30)
        return X, y

    @staticmethod
    def _classification_data() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 2))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        return X, y

    def test_regression_objective_uses_r2_scoring(self) -> None:
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import cross_val_score

        from krna.ml_tuning import SKROAMLTuner

        X, y = self._regression_data()
        tuner = SKROAMLTuner(
            model_class=Ridge,
            param_space={"alpha": {"type": "log_float", "min": 1e-2, "max": 10.0}},
            X=X,
            y=y,
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            n_jobs=1,
            seed=7,
        )
        self.assertEqual(tuner.task, "regression")
        coords = np.array([0.5])
        params = tuner.mapper.decode(coords)
        model = Ridge(**params, random_state=tuner.seed)
        expected = 1.0 - float(
            np.mean(cross_val_score(model, X, y, cv=tuner.cv, scoring="r2"))
        )
        self.assertAlmostEqual(tuner._evaluate_single(coords), expected)

    def test_classification_objective_uses_accuracy_scoring(self) -> None:
        from sklearn.model_selection import cross_val_score
        from sklearn.tree import DecisionTreeClassifier

        from krna.ml_tuning import SKROAMLTuner

        X, y = self._classification_data()
        tuner = SKROAMLTuner(
            model_class=DecisionTreeClassifier,
            param_space={"max_depth": {"type": "int", "min": 1, "max": 4}},
            X=X,
            y=y,
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            n_jobs=1,
            seed=7,
        )
        coords = np.array([0.5])
        params = tuner.mapper.decode(coords)
        model = DecisionTreeClassifier(**params, random_state=tuner.seed)
        expected = 1.0 - float(
            np.mean(cross_val_score(model, X, y, cv=tuner.cv, scoring="accuracy"))
        )
        self.assertAlmostEqual(tuner._evaluate_single(coords), expected)

    def test_regression_result_omits_accuracy_and_returns_refit_estimator(self) -> None:
        from sklearn.linear_model import Ridge

        from krna.ml_tuning import SKROAMLTuner

        X, y = self._regression_data()
        tuner = SKROAMLTuner(
            model_class=Ridge,
            param_space={"alpha": {"type": "log_float", "min": 1e-3, "max": 10.0}},
            X=X,
            y=y,
            task="regression",
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            n_jobs=1,
            seed=0,
        )
        result = tuner.tune()
        self.assertEqual(result["score_metric"], "r2")
        self.assertNotIn("best_accuracy_percent", result)
        self.assertTrue(np.isfinite(result["best_score"]))
        estimator = result["best_estimator"]
        self.assertEqual(estimator.predict(X).shape, y.shape)
        self.assertTrue(hasattr(estimator, "coef_"))

    def test_classification_result_reports_accuracy_percent(self) -> None:
        from sklearn.tree import DecisionTreeClassifier

        from krna.ml_tuning import SKROAMLTuner

        X, y = self._classification_data()
        tuner = SKROAMLTuner(
            model_class=DecisionTreeClassifier,
            param_space={"max_depth": {"type": "int", "min": 1, "max": 4}},
            X=X,
            y=y,
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            n_jobs=1,
            seed=0,
        )
        result = tuner.tune()
        self.assertEqual(result["score_metric"], "accuracy")
        self.assertIn("best_accuracy_percent", result)
        self.assertAlmostEqual(
            result["best_accuracy_percent"], result["best_score"] * 100.0
        )
        self.assertEqual(result["best_estimator"].predict(X).shape, y.shape)

    def test_invalid_combination_gets_penalty_for_regression(self) -> None:
        from krna.ml_tuning import SKROAMLTuner

        class Broken:
            def __init__(self, alpha: float = 1.0):
                self.alpha = alpha

        X, y = self._regression_data()
        tuner = SKROAMLTuner(
            model_class=Broken,
            param_space={"alpha": {"type": "log_float", "min": 1e-2, "max": 10.0}},
            X=X,
            y=y,
            task="regression",
            cv_folds=2,
            n_agents=2,
            max_iters=1,
            n_jobs=1,
            seed=0,
        )
        self.assertGreater(INVALID_FITNESS, 1.0)
        self.assertEqual(
            tuner._evaluate_single(np.array([0.5])), INVALID_FITNESS
        )


class TestHyperparameterMapper(unittest.TestCase):

    def test_decode_linear_and_log_scales(self) -> None:
        mapper = HyperparameterMapper({
            "alpha": {"type": "float", "min": 0.0, "max": 1.0},
            "C": {"type": "log_float", "min": 1e-3, "max": 1e3},
        })
        params = mapper.decode(np.array([0.5, 0.5]))
        self.assertAlmostEqual(params["alpha"], 0.5)
        self.assertAlmostEqual(params["C"], 1.0, places=9)  # midpoint of log scale

    def test_decode_categorical_with_edge_value(self) -> None:
        mapper = HyperparameterMapper({
            "kernel": {"type": "categorical", "values": ["a", "b", "c"]},
        })
        self.assertEqual(mapper.decode(np.array([0.0]))["kernel"], "a")
        self.assertEqual(mapper.decode(np.array([0.99]))["kernel"], "c")
        self.assertEqual(mapper.decode(np.array([1.0]))["kernel"], "c")  # edge clamp

    def test_decode_int_respects_bounds(self) -> None:
        mapper = HyperparameterMapper({
            "degree": {"type": "int", "min": 2, "max": 5},
        })
        for v in np.linspace(0.0, 1.0, 11):
            d = mapper.decode(np.array([v]))["degree"]
            self.assertTrue(2 <= d <= 5)
        self.assertEqual(mapper.decode(np.array([0.0]))["degree"], 2)
        self.assertEqual(mapper.decode(np.array([1.0]))["degree"], 5)

    def test_invalid_space_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HyperparameterMapper({})  # empty space
        with self.assertRaises(ValueError):
            HyperparameterMapper({"C": {"type": "log_float", "min": 10.0, "max": 1.0}})
        with self.assertRaises(ValueError):
            HyperparameterMapper({"C": {"type": "log_float", "min": 0.0, "max": 1.0}})
        with self.assertRaises(ValueError):
            HyperparameterMapper({"k": {"type": "categorical", "values": []}})
        with self.assertRaises(ValueError):
            HyperparameterMapper({"x": {"type": "banana"}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
