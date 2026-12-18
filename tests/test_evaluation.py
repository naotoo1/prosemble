"""Statistics for comparing classifiers over several datasets."""

import numpy as np
import pytest
from scipy import stats

from prosemble.core.evaluation import (
    compare_to_reference, confusion_matrix, corrected_resampled_ttest, evaluate,
    expected_calibration_error, friedman_test,
    holm_correction, nemenyi_critical_difference, rank_methods,
    selective_accuracy,
)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.6, 0.95, size=(20, 1))
    # Method 0 is best, method 3 worst, with noise.
    return base + np.array([0.04, 0.02, 0.0, -0.03]) + rng.normal(0, 0.01, size=(20, 4))


class TestRanks:

    def test_best_gets_rank_one_and_ties_share(self):
        ranks = rank_methods([[0.9, 0.8, 0.8], [0.5, 0.7, 0.6]])
        np.testing.assert_array_equal(ranks, [[1.0, 2.5, 2.5], [3.0, 1.0, 2.0]])

    def test_losses_rank_the_smallest_first(self):
        np.testing.assert_array_equal(
            rank_methods([[0.2, 0.5], [0.9, 0.1]], higher_is_better=False), [[1, 2], [2, 1]])

    @pytest.mark.parametrize('bad', [[[0.5, 0.6]], [[0.5], [0.6]], [[0.5, np.nan], [0.1, 0.2]]])
    def test_invalid_tables(self, bad):
        with pytest.raises(ValueError):
            rank_methods(bad)


class TestFriedman:

    def test_matches_scipy_without_ties(self, table):
        result = friedman_test(table)
        reference = stats.friedmanchisquare(*table.T)
        assert result.statistic == pytest.approx(reference.statistic, rel=1e-10)
        assert result.p_value == pytest.approx(reference.pvalue, rel=1e-8)

    def test_iman_davenport_formula(self, table):
        result = friedman_test(table)
        n, k = table.shape
        f = (n - 1) * result.statistic / (n * (k - 1) - result.statistic)
        assert result.iman_davenport == pytest.approx(f)
        assert result.iman_davenport_p_value == pytest.approx(stats.f.sf(f, k - 1, (k - 1) * (n - 1)))

    def test_detects_a_consistent_ordering_and_not_noise(self, table):
        assert friedman_test(table).p_value < 1e-6
        assert np.all(np.diff(friedman_test(table).mean_ranks) > 0)
        noise = np.random.default_rng(1).uniform(size=(20, 4))
        assert friedman_test(noise).p_value > 0.01

    def test_perfect_agreement(self):
        scores = np.tile([0.9, 0.8, 0.7], (6, 1))
        result = friedman_test(scores)
        np.testing.assert_array_equal(result.mean_ranks, [1, 2, 3])
        assert result.iman_davenport == np.inf and result.iman_davenport_p_value == 0.0


class TestNemenyi:

    @pytest.mark.parametrize('k, q', [(2, 1.960), (3, 2.343), (4, 2.569), (5, 2.728),
                                      (6, 2.850), (8, 3.031), (10, 3.164)])
    def test_critical_values_of_demsar_2006(self, k, q):
        """Table 5(a) of Demšar (2006): q at alpha = 0.05."""
        n = 14
        cd = nemenyi_critical_difference(k, n)
        assert cd == pytest.approx(q * np.sqrt(k * (k + 1) / (6 * n)), abs=2e-3)

    def test_shrinks_with_more_datasets(self):
        assert nemenyi_critical_difference(5, 40) < nemenyi_critical_difference(5, 10)

    def test_invalid(self):
        with pytest.raises(ValueError):
            nemenyi_critical_difference(1, 10)


class TestHolm:

    def test_known_example(self):
        np.testing.assert_allclose(holm_correction([0.01, 0.04, 0.03, 0.005]),
                                   [0.03, 0.06, 0.06, 0.02])

    def test_is_monotone_and_capped(self):
        adjusted = holm_correction([0.5, 0.9, 0.2])
        assert np.all(adjusted <= 1.0)
        order = np.argsort([0.5, 0.9, 0.2])
        assert np.all(np.diff(adjusted[order]) >= 0)


class TestCompareToReference:

    def test_orientation_counts_and_correction(self, table):
        results = compare_to_reference(table, reference=0)
        assert [r.method for r in results] == [1, 2, 3]
        for r in results:
            assert r.mean_difference > 0
            assert r.wins + r.ties + r.losses == 20
            assert r.holm_p_value >= r.p_value
        assert results[-1].holm_p_value < 0.001

    def test_matches_scipy_wilcoxon(self, table):
        r = compare_to_reference(table, reference=1)[0]
        expected = stats.wilcoxon(table[:, 1] - table[:, 0], zero_method='pratt').pvalue
        assert r.p_value == pytest.approx(expected)

    def test_losses(self, table):
        results = compare_to_reference(1.0 - table, reference=0, higher_is_better=False)
        assert all(r.mean_difference > 0 for r in results)

    def test_identical_methods(self):
        scores = np.tile([[0.8, 0.8]], (5, 1))
        r = compare_to_reference(scores, reference=0)[0]
        assert (r.p_value, r.ties) == (1.0, 5)


class TestProbabilityMeasures:

    def test_ece_is_zero_for_calibrated_and_large_for_overconfident(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.5, 1.0, size=20000)
        y = (rng.uniform(size=20000) < p).astype(int)        # class 1 correct with probability p
        proba = np.stack([1 - p, p], axis=1)
        assert expected_calibration_error(proba, np.where(y == 1, 1, 0)) < 0.02
        sharp = np.stack([np.zeros_like(p), np.ones_like(p)], axis=1)
        assert expected_calibration_error(sharp, y) == pytest.approx(1 - y.mean(), abs=1e-9)

    def test_selective_accuracy(self):
        proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.55, 0.45]])
        y = np.array([0, 1, 1, 1])
        assert selective_accuracy(proba, y, 1.0) == pytest.approx(0.5)
        assert selective_accuracy(proba, y, 0.5) == pytest.approx(1.0)
        with pytest.raises(ValueError):
            selective_accuracy(proba, y, 0.0)


class TestConfusionMatrix:

    def test_hand_computed_example(self):
        y_true = ['a', 'a', 'a', 'b', 'b', 'c']
        y_pred = ['a', 'a', 'b', 'b', 'c', 'c']
        cm = confusion_matrix(y_true, y_pred)
        assert cm.labels.tolist() == ['a', 'b', 'c']
        assert cm.matrix.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
        np.testing.assert_allclose(cm.normalized, [[2 / 3, 1 / 3, 0], [0, 0.5, 0.5], [0, 0, 1]])
        np.testing.assert_allclose(cm.recall, [2 / 3, 0.5, 1])
        np.testing.assert_allclose(cm.precision, [1, 0.5, 0.5])
        np.testing.assert_allclose(cm.f1, [0.8, 0.5, 2 / 3])
        assert cm.support.tolist() == [3, 2, 1] and cm.predicted.tolist() == [2, 2, 2]
        assert cm.accuracy == pytest.approx(4 / 6)
        assert cm.balanced_accuracy == pytest.approx((2 / 3 + 0.5 + 1) / 3)
        assert cm.summary() == {'accuracy': cm.accuracy,
                                'balanced_accuracy': cm.balanced_accuracy, 'n': 6}

    @pytest.mark.parametrize('relabel', [
        lambda y: y,                                   # 0 .. k-1
        lambda y: 3 * y + 5,                           # integers that do not start at 0
        lambda y: np.where(y == 0, -1, y),             # a negative label
        lambda y: np.array(['n%02d' % v for v in y]),  # strings
    ])
    def test_matches_scikit_learn_for_any_kind_of_label(self, relabel):
        from sklearn import metrics
        rng = np.random.default_rng(0)
        for k in (2, 3, 7):
            for _ in range(10):
                truth = rng.integers(0, k, 120)
                guess = np.where(rng.random(120) < 0.6, truth, rng.integers(0, k, 120))
                truth[:k], guess[:k] = np.arange(k), np.arange(k)   # every class occurs
                a, b = relabel(truth), relabel(guess)
                cm = confusion_matrix(a, b)
                np.testing.assert_array_equal(cm.matrix, metrics.confusion_matrix(a, b))
                np.testing.assert_allclose(cm.recall, metrics.recall_score(a, b, average=None))
                np.testing.assert_allclose(cm.precision, metrics.precision_score(a, b, average=None))
                np.testing.assert_allclose(cm.f1, metrics.f1_score(a, b, average=None))
                assert cm.accuracy == pytest.approx(metrics.accuracy_score(a, b))
                assert cm.balanced_accuracy == pytest.approx(metrics.balanced_accuracy_score(a, b))

    def test_undefined_scores_are_nan_not_zero(self):
        # class 2 has no samples and is predicted once; class 1 is never predicted
        cm = confusion_matrix([0, 0, 1, 1], [0, 0, 0, 2], labels=[0, 1, 2])
        assert cm.matrix.tolist() == [[2, 0, 0], [1, 0, 1], [0, 0, 0]]
        np.testing.assert_array_equal(np.isnan(cm.recall), [False, False, True])
        np.testing.assert_array_equal(np.isnan(cm.precision), [False, True, False])
        np.testing.assert_array_equal(np.isnan(cm.normalized), [[False] * 3, [False] * 3, [True] * 3])
        assert cm.precision[2] == 0.0 and cm.recall[1] == 0.0
        # the mean recall runs over the two classes that have samples
        assert cm.balanced_accuracy == pytest.approx((1.0 + 0.0) / 2)
        absent = confusion_matrix([0, 0], [0, 0], labels=[0, 1])
        assert np.isnan(absent.f1[1]) and absent.accuracy == 1.0

    def test_labels_fix_the_order(self):
        cm = confusion_matrix(['lo', 'hi', 'hi'], ['lo', 'lo', 'hi'],
                              labels=['lo', 'hi'], class_names=['low', 'high'])
        assert cm.matrix.tolist() == [[1, 0], [1, 1]]
        assert cm.class_names == ('low', 'high')

    @pytest.mark.parametrize('y_true, y_pred, kwargs', [
        ([0, 1, 2], [0, 1, 1], {'labels': [0, 1]}),          # a sample would be dropped
        ([0, 1], [0, 3], {'labels': [0, 1]}),
        ([0, 1], ['0', '1'], {}),                            # 1 and '1' never match
        ([0.0, np.nan], [0.0, 1.0], {}),
        ([0, 1, 1], [0, 1], {}),
        ([0, 1], [0, 1], {'labels': [0, 1, 1]}),
        ([0, 1], [0, 1], {'class_names': ['only one']}),
    ])
    def test_inputs_that_would_give_wrong_counts_are_rejected(self, y_true, y_pred, kwargs):
        with pytest.raises(ValueError):
            confusion_matrix(y_true, y_pred, **kwargs)


@pytest.fixture(scope='module')
def flowers():
    """Iris with the class labels 10, 20 and 30."""
    from prosemble.datasets import load_iris_jax
    data = load_iris_jax()
    return np.asarray(data.input_data), 10 * (np.asarray(data.labels) + 1)


class TestEvaluate:

    def test_is_the_confusion_matrix_of_the_predictions(self, flowers):
        from prosemble.models import GLVQ
        X, names = flowers
        model = GLVQ(n_prototypes_per_class=1, max_iter=30, random_seed=0).fit(X, names)
        result = evaluate(model, X, names)
        expected = confusion_matrix(names, np.asarray(model.predict(X)))
        np.testing.assert_array_equal(result.matrix, expected.matrix)
        assert result.labels.tolist() == [10, 20, 30]
        assert result.n == 150 and 0.8 < result.accuracy <= 1.0

    def test_keeps_a_class_that_is_absent_from_the_data(self, flowers):
        from prosemble.models import GLVQ
        X, names = flowers
        model = GLVQ(n_prototypes_per_class=1, max_iter=30, random_seed=0).fit(X, names)
        part = names != 10
        result = evaluate(model, X[part], names[part])
        assert result.labels.tolist() == [10, 20, 30]
        assert result.support.tolist() == [0, 50, 50]
        assert np.isnan(result.recall[0])
        # the absent class does not pull the mean recall down
        assert result.balanced_accuracy == pytest.approx(np.mean(result.recall[1:]))

    def test_pipeline(self, flowers):
        from prosemble.models import GLVQ
        from prosemble.core.pipeline import Pipeline, StandardScaler
        X, names = flowers
        pipe = Pipeline([('scale', StandardScaler()),
                         ('model', GLVQ(n_prototypes_per_class=1, max_iter=30, random_seed=0))])
        pipe.fit(X, names)
        result = evaluate(pipe, X, names)
        assert result.accuracy == pytest.approx(np.mean(np.asarray(pipe.predict(X)) == names))


class TestConfusionMatrixJax:
    """The helper for labels 0 .. n-1 must not return zeros for other labels."""

    def test_counts_and_jit(self):
        import jax
        from prosemble.core.utils import confusion_matrix_jax
        rng = np.random.default_rng(1)
        truth, guess = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
        expected = confusion_matrix(truth, guess, labels=[0, 1, 2, 3]).matrix
        np.testing.assert_array_equal(np.asarray(confusion_matrix_jax(truth, guess, 4)), expected)
        np.testing.assert_array_equal(
            np.asarray(confusion_matrix_jax(truth.astype(np.float32), guess.astype(np.float32), 4)),
            expected)
        jitted = jax.jit(lambda a, b: confusion_matrix_jax(a, b, 4))
        np.testing.assert_array_equal(np.asarray(jitted(truth, guess)), expected)

    @pytest.mark.parametrize('y_true, y_pred', [
        ([5, 7, 9], [5, 7, 9]),
        ([0, 1, 2], [0, 1, 3]),
        ([-1, 1], [1, 1]),
        (['a', 'b'], ['a', 'b']),
        ([0.5, 1.0], [0.0, 1.0]),
    ])
    def test_labels_outside_the_range_are_an_error(self, y_true, y_pred):
        from prosemble.core.utils import confusion_matrix_jax
        with pytest.raises(ValueError, match='evaluation.confusion_matrix'):
            confusion_matrix_jax(np.asarray(y_true), np.asarray(y_pred), 3)


# ---------------------------------------------------------------------------
# Corrected resampled t-test
# ---------------------------------------------------------------------------

class TestCorrectedResampledTTest:
    a = np.array([0.95, 0.93, 0.96, 0.94, 0.95])
    b = np.array([0.93, 0.92, 0.95, 0.94, 0.92])

    def test_value_by_hand(self):
        # d = (.02, .01, .01, 0, .03): mean 0.014, variance 0.00013
        result = corrected_resampled_ttest(self.a, self.b, n_train=80, n_test=20)
        std_error = np.sqrt((1 / 5 + 20 / 80) * 0.00013)
        assert result.mean_difference == pytest.approx(0.014)
        assert result.std_error == pytest.approx(std_error)
        assert result.statistic == pytest.approx(0.014 / std_error)
        assert result.df == 4
        assert result.p_value == pytest.approx(2 * stats.t.sf(0.014 / std_error, 4))

    def test_is_the_paired_t_test_with_a_larger_variance(self):
        paired = stats.ttest_rel(self.a, self.b)
        result = corrected_resampled_ttest(self.a, self.b, n_train=80, n_test=20)
        shrink = np.sqrt((1 / 5) / (1 / 5 + 20 / 80))
        assert result.statistic == pytest.approx(paired.statistic * shrink)
        assert result.p_value > paired.pvalue
        # the correction vanishes with the share of test samples
        nearly = corrected_resampled_ttest(self.a, self.b, n_train=1e12, n_test=1)
        assert nearly.statistic == pytest.approx(paired.statistic)
        assert nearly.p_value == pytest.approx(paired.pvalue)

    def test_sign_follows_the_order_of_the_classifiers(self):
        forward = corrected_resampled_ttest(self.a, self.b, 80, 20)
        backward = corrected_resampled_ttest(self.b, self.a, 80, 20)
        assert backward.statistic == pytest.approx(-forward.statistic)
        assert backward.p_value == pytest.approx(forward.p_value)

    def test_equal_differences_have_no_variance(self):
        same = corrected_resampled_ttest(self.a, self.a, 80, 20)
        assert (same.statistic, same.p_value) == (0.0, 1.0)
        exact = np.array([0.25, 0.5, 0.75])          # 0.25 can be added without rounding
        shifted = corrected_resampled_ttest(exact + 0.25, exact, 80, 20)
        assert (shifted.statistic, shifted.p_value) == (np.inf, 0.0)

    @pytest.mark.parametrize('a, b, n_train, n_test, message', [
        ([0.9, 0.8], [0.9], 80, 20, 'equal length'),
        ([0.9], [0.8], 80, 20, 'at least two splits'),
        ([0.9, np.nan], [0.8, 0.7], 80, 20, 'NaN'),
        ([0.9, 0.8], [0.8, 0.7], 0, 20, 'must be positive'),
    ])
    def test_unusable_input_is_refused(self, a, b, n_train, n_test, message):
        with pytest.raises(ValueError, match=message):
            corrected_resampled_ttest(a, b, n_train, n_test)
