"""Tests for Iterated Relevance Matrix Analysis."""

import io
import warnings

import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

from prosemble.core import ProgressBar, plot_irma_directions
from prosemble.core.model_selection import GridSearchCV, clone, cross_val_score
from prosemble.core.utils import balanced_accuracy_score_jax
from prosemble.models import GMLVQ, GRLVQ, IRMA, OCGMLVQ, WGMLVQ
from prosemble.models.irma import balanced_accuracy_chance_test

matplotlib.use('Agg')


def _blocks(n=400, d=6, seed=0, separation=2.5):
    """Two classes and a feature that is informative but redundant.

    Feature 1 is feature 0 plus noise. The best discriminant is feature 0
    alone (the inverse covariance applied to the mean difference is
    (1, 0)), yet feature 1 separates the classes by itself as well. The
    other features are noise.
    """
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, d))
    X[:, 0] += separation * y
    X[:, 1] = X[:, 0] + 0.7 * X[:, 1]
    X = (X - X.mean(0)) / X.std(0)
    return X.astype(np.float32), y


@pytest.fixture(scope='module')
def fitted():
    X, y = _blocks()
    return X, y, IRMA(max_rounds=4, max_iter=500).fit(X, y)


class TestChanceTest:
    def test_moments_match_permutations(self):
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], [60, 25, 15])
        pred = rng.choice(3, size=100, p=[0.6, 0.3, 0.1])
        scores = [balanced_accuracy_chance_test(rng.permutation(y), pred)[0] for _ in range(4000)]
        assert np.mean(scores) == pytest.approx(1 / 3, abs=0.005)
        # the p-value of a score one empirical standard deviation above chance
        target = np.mean(scores) + np.std(scores)
        yy = min((rng.permutation(y) for _ in range(500)),
                 key=lambda v: abs(balanced_accuracy_chance_test(v, pred)[0] - target))
        assert balanced_accuracy_chance_test(yy, pred)[1] == pytest.approx(0.16, abs=0.03)

    def test_rejects_at_the_nominal_rate(self):
        rng = np.random.default_rng(1)
        y = np.repeat([0, 1], [150, 50])
        p = [balanced_accuracy_chance_test(y, rng.choice(2, size=200, p=[.7, .3]))[1]
             for _ in range(2000)]
        assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.02)

    def test_error_rate_under_cross_validation(self):
        """Pooled predictions of overlapping training sets: too many rejections without n_folds."""
        rng = np.random.default_rng(2)
        y, folds = np.repeat([0, 1], 30), np.tile(np.arange(5), 12)
        plain, corrected = [], []
        for _ in range(1500):
            X, pred = rng.normal(size=(60, 5)), np.empty(60, int)
            for k in range(5):
                a, b = folds != k, folds == k
                means = np.stack([X[a & (y == c)].mean(0) for c in (0, 1)])
                pred[b] = ((X[b][:, None] - means) ** 2).sum(-1).argmin(1)
            plain.append(balanced_accuracy_chance_test(y, pred)[1] < 0.05)
            corrected.append(balanced_accuracy_chance_test(y, pred, n_folds=5)[1] < 0.05)
        assert np.mean(plain) > 0.065
        assert np.mean(corrected) <= 0.05

    def test_one_predicted_class_is_chance(self):
        score, p = balanced_accuracy_chance_test([0, 0, 1, 1, 1], [1] * 5)
        assert score == 0.5
        assert p == 1.0

    def test_perfect_predictions(self):
        y = np.repeat([0, 1, 2], 20)
        score, p = balanced_accuracy_chance_test(y, y)
        assert score == 1.0
        assert p < 1e-10


class TestDirections:
    def test_orthonormal(self, fitted):
        V = np.asarray(fitted[2].directions_)
        np.testing.assert_allclose(V @ V.T, np.eye(len(V)), atol=1e-5)

    def test_finds_what_one_gmlvq_leaves_out(self, fitted):
        model = fitted[2]
        kept = np.asarray(model.round_p_values_) < model.alpha
        assert kept[:2].all()
        assert float(model.round_accuracies_[1]) > 0.7
        first, second = np.asarray(model.round_relevances_)[:2]
        assert first[0] > 0.6 and first[1] < 0.3             # looks irrelevant at first
        assert np.argmax(second) == 1                        # and is found next

    def test_stops_when_only_noise_is_left(self):
        # With isotropic noise all class information lies in one direction.
        rng = np.random.default_rng(3)
        y = np.repeat([0, 1], 300)
        X = rng.normal(size=(600, 5))
        X[:, 0] += 3 * y
        model = IRMA(max_iter=300).fit(X.astype(np.float32), y)
        assert len(model.directions_) < 5
        assert abs(float(model.directions_[0, 0])) > 0.95
        assert float(model.direction_weights_[0]) == pytest.approx(
            np.max(np.asarray(model.direction_weights_)))

    def test_no_class_information_warns(self):
        rng = np.random.default_rng(5)
        X, y = rng.normal(size=(100, 4)).astype(np.float32), np.repeat([0, 1], 50)
        with pytest.warns(RuntimeWarning, match='not significantly better than chance'):
            model = IRMA(max_iter=30).fit(X, y)
        assert len(model.round_accuracies_) == 1
        assert float(model.direction_weights_.sum()) == pytest.approx(1.0)

    def test_does_not_run_past_the_number_of_features(self):
        X, y = _blocks(d=3)
        model = IRMA(max_rounds=10, alpha=0.999).fit(X, y)
        assert len(model.directions_) <= 3

    def test_no_round_above_chance_still_gives_a_metric(self):
        """All kept rounds at or below chance: equal weights, not a division by zero."""
        rng = np.random.default_rng(11)
        for _ in range(4):
            X, y = rng.normal(size=(60, 4)).astype(np.float32), np.repeat([0, 1], 30)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model = IRMA(max_rounds=3, alpha=0.999999, max_iter=20).fit(X, y)
            assert np.isfinite(np.asarray(model.direction_weights_)).all()
            assert float(model.direction_weights_.sum()) == pytest.approx(1.0, abs=1e-5)
            assert np.isfinite(np.asarray(model.lambda_matrix)).all()
            assert np.isfinite(np.asarray(model.prototypes_)).all()
            assert set(np.unique(np.asarray(model.predict(X)))) <= {0, 1}

    def test_relevance_rows_sum_to_one(self, fitted):
        rows = np.asarray(fitted[2].round_relevances_)
        assert (rows >= 0).all()
        np.testing.assert_allclose(rows.sum(1), 1.0, rtol=1e-5)

    def test_spread_is_that_of_separate_fits(self):
        """Round 1 of every fold is an ordinary GMLVQ on that fold's training set."""
        from sklearn.model_selection import StratifiedKFold
        from prosemble.models.irma import _projector, _RoundGMLVQ
        X, y = _blocks(n=200)
        model = IRMA(max_rounds=1, max_iter=50, random_seed=3).fit(X, y)
        trainer = _RoundGMLVQ(max_iter=50, random_seed=3, prototypes_initializer='class_conditional_mean')
        trainer._projector = _projector(np.zeros((6, 0)))
        rows = []
        for a, _ in StratifiedKFold(5, shuffle=True, random_state=3).split(X, y):
            lam = np.asarray(trainer.fit(X[a], y[a]).lambda_matrix, dtype=float)
            rows.append(np.diag(lam) / np.trace(lam))
        np.testing.assert_allclose(np.asarray(model.round_relevances_std_[0]), np.std(rows, axis=0, ddof=1), atol=1e-6)


class TestMetric:
    def test_lambda_is_the_weighted_sum(self, fitted):
        model = fitted[2]
        V, a = np.asarray(model.directions_), np.asarray(model.direction_weights_)
        np.testing.assert_allclose(np.asarray(model.lambda_matrix), V.T @ np.diag(a) @ V, atol=1e-5)
        assert float(jnp.trace(model.lambda_matrix)) == pytest.approx(1.0, abs=1e-5)

    def test_weights_are_proportional_to_the_excess_over_chance(self, fitted):
        model = fitted[2]
        excess = np.asarray(model.round_accuracies_)[np.asarray(model.direction_rounds_)] - 0.5
        np.testing.assert_allclose(np.asarray(model.direction_weights_), excess / excess.sum(), rtol=1e-4)

    @pytest.mark.parametrize('settings', [{}, {'directions_per_round': 2}, {'directions_per_round': 0.9}])
    def test_combined_relevances(self, settings):
        X, y = _blocks(n=200)
        model = IRMA(max_rounds=2, max_iter=50, **settings).fit(X, y)
        np.testing.assert_allclose(np.asarray(model.relevances_), np.diag(np.asarray(model.lambda_matrix)), atol=1e-6)
        assert float(model.relevances_.sum()) == pytest.approx(1.0, abs=1e-5)
        assert np.isfinite(np.asarray(model.relevances_std_)).all()

    def test_combined_accuracy_of_one_round(self):
        """With one direction: GLVQ on the coordinate along each fold's own direction."""
        from sklearn.metrics import balanced_accuracy_score
        from sklearn.model_selection import StratifiedKFold
        from prosemble.models.irma import _projector, _RoundGMLVQ
        X, y = _blocks(n=200, separation=1.2)
        model = IRMA(max_rounds=1, max_iter=50, random_seed=3).fit(X, y)
        start = dict(max_iter=50, random_seed=3, prototypes_initializer='class_conditional_mean')
        trainer = _RoundGMLVQ(**start)
        trainer._projector = _projector(np.zeros((6, 0)))
        predicted = np.empty(200, int)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=3).split(X, y):
            omega = np.asarray(trainer.fit(X[a], y[a]).omega_, dtype=float)
            v = np.linalg.eigh(omega @ omega.T)[1][:, -1].astype(np.float32)
            fixed = GMLVQ(freeze_params=['omega'], latent_dim=1, **start)
            init = GMLVQ._init_state
            def given(self, X_, y_, key, v=v):
                state, params, labels = init(self, X_, y_, key)
                return state, {**params, 'omega': jnp.asarray(v[:, None])}, labels
            fixed._init_state = given.__get__(fixed)
            predicted[b] = np.asarray(fixed.fit(X[a], y[a]).predict(X[b]))
        assert float(model.combined_accuracy_) == pytest.approx(balanced_accuracy_score(y, predicted), abs=0.006)

    def test_combined_accuracy_without_information_is_chance(self):
        rng = np.random.default_rng(4)
        scores = []
        for _ in range(12):
            X, y = rng.normal(size=(80, 5)).astype(np.float32), np.repeat([0, 1], 40)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')               # "not better than chance", as intended
                scores.append(float(IRMA(max_rounds=2, max_iter=20).fit(X, y).combined_accuracy_))
        assert np.mean(scores) == pytest.approx(0.5, abs=0.06)

    def test_combined_spread_of_one_round(self):
        """With one round and one direction it is the spread of v^2 over the folds."""
        from sklearn.model_selection import StratifiedKFold
        from prosemble.models.irma import _projector, _RoundGMLVQ
        X, y = _blocks(n=200)
        model = IRMA(max_rounds=1, max_iter=50, random_seed=3).fit(X, y)
        trainer = _RoundGMLVQ(max_iter=50, random_seed=3, prototypes_initializer='class_conditional_mean')
        trainer._projector = _projector(np.zeros((6, 0)))
        rows = []
        for a, _ in StratifiedKFold(5, shuffle=True, random_state=3).split(X, y):
            omega = np.asarray(trainer.fit(X[a], y[a]).omega_, dtype=float)
            rows.append(np.linalg.eigh(omega @ omega.T)[1][:, -1] ** 2)
        np.testing.assert_allclose(np.asarray(model.relevances_std_), np.std(rows, axis=0, ddof=1), atol=1e-6)

    def test_distance_is_euclidean_in_weighted_coordinates(self, fitted):
        X, _, model = fitted
        scale = jnp.sqrt(model.direction_weights_)
        Z, W = model.transform(X[:20]) * scale, model.transform(model.prototypes_) * scale
        expected = jnp.sum((Z[:, None] - W[None]) ** 2, axis=2)
        np.testing.assert_allclose(np.asarray(model._compute_distances_for_rejection(jnp.asarray(X[:20]))),
                                   np.asarray(expected), rtol=1e-3, atol=1e-5)

    def test_predicts(self, fitted):
        X, y, model = fitted
        assert balanced_accuracy_score_jax(y, model.predict(X)) > 0.85

    def test_resume_keeps_the_metric(self):
        X, y = _blocks(n=200)
        model = IRMA(max_rounds=2, max_iter=20).fit(X, y)
        before, prototypes = np.asarray(model.omega_), np.asarray(model.prototypes_)
        model.fit(X, y, resume=True)
        np.testing.assert_array_equal(np.asarray(model.omega_), before)
        assert not np.allclose(np.asarray(model.prototypes_), prototypes)


def _nuisance(n=300, seed=0):
    """Feature 0 separates the classes best, feature 1 less well; the rest is noise."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, 5))
    X[:, 0] += 4.0 * y
    X[:, 1] += 2.0 * y
    X = (X - X.mean(0)) / X.std(0)
    return X.astype(np.float32), y


@pytest.fixture(scope='module')
def blocked():
    X, y = _nuisance()
    return X, y, IRMA(max_rounds=2, max_iter=100).fit(X, y, initial_directions=[[1, 0, 0, 0, 0]])


class TestInitialDirections:
    def test_without_them_the_best_feature_leads(self):
        X, y = _nuisance()
        assert int(np.argmax(np.asarray(IRMA(max_rounds=1, max_iter=100).fit(X, y).round_relevances_[0]))) == 0

    def test_the_blocked_direction_is_never_used(self, blocked):
        X, _, model = blocked
        np.testing.assert_allclose(np.asarray(model.round_relevances_)[:, 0], 0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(model.directions_)[:, 0], 0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(model.lambda_matrix)[0], 0, atol=1e-6)
        assert int(np.argmax(np.asarray(model.round_relevances_[0]))) == 1
        np.testing.assert_allclose(np.asarray(model.blocked_directions_), [[1, 0, 0, 0, 0]], atol=1e-6)

    def test_predictions_do_not_depend_on_it(self, blocked):
        """Whatever happens along the blocked direction, the answers stay the same."""
        X, _, model = blocked
        changed = np.array(X)
        changed[:, 0] = np.random.default_rng(1).normal(size=len(X)) * 50
        for classifier in (model, model.round_model(1)):
            np.testing.assert_array_equal(np.asarray(classifier.predict(changed)), np.asarray(classifier.predict(X)))
        np.testing.assert_allclose(np.asarray(model.transform(changed)), np.asarray(model.transform(X)), atol=1e-3)

    def test_the_span_counts_not_the_vectors(self):
        X, y = _nuisance()
        a = IRMA(max_rounds=1, max_iter=40).fit(X, y, initial_directions=[[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]])
        b = IRMA(max_rounds=1, max_iter=40).fit(X, y, initial_directions=[[3, 0, 0, 0, 0], [-2, 0, 5, 0, 0]])
        np.testing.assert_allclose(np.asarray(a.round_relevances_), np.asarray(b.round_relevances_), atol=1e-6)
        np.testing.assert_allclose(np.asarray(a.round_relevances_)[0, [0, 2]], 0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(a.blocked_directions_) @ np.asarray(b.directions_).T, 0, atol=1e-5)
        basis = np.asarray(IRMA(max_rounds=1, max_iter=5).fit(
            X, y, initial_directions=[[-2, 0, 0, 0, 0], [0, 0, -3, 0, 0]]).blocked_directions_)
        np.testing.assert_allclose(np.sort(basis.max(axis=1)), 1, atol=1e-6)     # largest entry positive

    def test_the_span_counts_for_oblique_directions_too(self):
        X, y = _nuisance()
        u, v = np.array([1.0, 0.5, -0.3, 0.2, 0.0]), np.array([0.0, 0.2, 1.0, -0.4, 0.3])
        a = IRMA(max_rounds=2, max_iter=40).fit(X, y, initial_directions=[u, v])
        b = IRMA(max_rounds=2, max_iter=40).fit(X, y, initial_directions=[7 * u - 3 * v, 0.01 * u + 2 * v])
        np.testing.assert_allclose(np.asarray(a.round_relevances_), np.asarray(b.round_relevances_), atol=1e-4)
        np.testing.assert_allclose(np.asarray(a.relevances_), np.asarray(b.relevances_), atol=1e-4)
        np.testing.assert_allclose(np.asarray(a.round_accuracies_), np.asarray(b.round_accuracies_), atol=1e-6)
        np.testing.assert_allclose(np.asarray(a.directions_) @ np.stack([u, v]).T, 0, atol=1e-5)

    def test_rounds_end_when_the_rest_of_the_space_is_used(self):
        X, y = _nuisance()
        model = IRMA(max_rounds=10, alpha=0.999, max_iter=20).fit(X, y, initial_directions=np.eye(5)[:3])
        assert len(model.directions_) <= 2
        np.testing.assert_allclose(np.asarray(model.directions_)[:, :3], 0, atol=1e-6)

    def test_directions_of_another_irma(self):
        """Remove what tells two sites apart, then look for the classes."""
        rng = np.random.default_rng(2)
        site, y = np.tile([0, 1], 150), np.repeat([0, 1], 150)
        X = rng.normal(size=(300, 5))
        X[:, 0] += 3 * site                        # the device shifts feature 0
        X[:, 1] += 2 * y
        X = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
        sites = IRMA(max_rounds=1, max_iter=100).fit(X, site)
        model = IRMA(max_rounds=1, max_iter=100).fit(X, y, initial_directions=sites.directions_)
        assert abs(float(np.asarray(sites.directions_)[0] @ np.asarray(model.directions_)[0])) < 1e-5
        assert balanced_accuracy_score_jax(site, sites.predict(X)) > 0.85
        assert balanced_accuracy_score_jax(y, model.predict(X)) > 0.75

    def test_saved_and_plotted(self, blocked, tmp_path):
        X, y, model = blocked
        path = str(tmp_path / 'irma.npz')
        model.save(path)
        np.testing.assert_allclose(np.asarray(IRMA.load(path).blocked_directions_),
                                   np.asarray(model.blocked_directions_))
        labels = [t.get_text() for t in plot_irma_directions(model, X, y).axes[0].texts if 'blocked' in t.get_text()]
        assert labels[0] == 'blocked: 1 given'
        assert labels[1:] == ['blocked: 1 given + direction 1'] * (len(model.directions_) - 1)

    @pytest.mark.parametrize('directions, message', [
        ([[1, 0, 0]], 'shape'), ([[0, 0, 0, 0, 0]], 'independent'),
        ([[1, 0, 0, 0, 0], [2, 0, 0, 0, 0]], 'independent'), (np.eye(5), 'whole space'),
        ([[np.nan, 0, 0, 0, 0]], 'finite')])
    def test_invalid(self, directions, message):
        X, y = _nuisance(n=60)
        with pytest.raises(ValueError, match=message):
            IRMA(max_iter=5).fit(X, y, initial_directions=directions)

    def test_not_with_resume(self, blocked):
        X, y, model = blocked
        with pytest.raises(ValueError, match='resume'):
            model.fit(X, y, resume=True, initial_directions=[[0, 1, 0, 0, 0]])


class TestMinAccuracy:
    def test_ends_the_rounds_earlier(self):
        X, y = _blocks()
        plain = IRMA(max_rounds=4, max_iter=500).fit(X, y)
        second = float(plain.round_accuracies_[1])
        assert len(plain.round_relevances_) >= 2
        strict = IRMA(max_rounds=4, max_iter=500, min_accuracy=second + 0.01).fit(X, y)
        assert len(strict.round_relevances_) == 1
        np.testing.assert_allclose(np.asarray(strict.round_accuracies_), np.asarray(plain.round_accuracies_)[:2])
        lenient = IRMA(max_rounds=4, max_iter=500, min_accuracy=second - 0.01).fit(X, y)
        assert len(lenient.round_relevances_) == len(plain.round_relevances_)

    def test_first_round_below_it_warns(self):
        X, y = _blocks(n=200)
        with pytest.warns(RuntimeWarning, match='not above min_accuracy'):
            model = IRMA(max_iter=30, min_accuracy=0.999).fit(X, y)
        assert len(model.round_relevances_) == 1

    @pytest.mark.parametrize('value', [-0.1, 1.0, 1.5])
    def test_invalid(self, value):
        with pytest.raises(ValueError, match='min_accuracy'):
            IRMA(min_accuracy=value)

    def test_kept_by_clone(self):
        assert clone(IRMA(min_accuracy=0.6)).min_accuracy == 0.6


class TestRoundModel:
    """round_model(r) is the GMLVQ that was trained in round r."""

    @pytest.mark.parametrize('per_class', [1, 2])
    def test_same_as_training_the_round_again(self, per_class):
        from prosemble.models.irma import _projector, _RoundGMLVQ
        rng = np.random.default_rng(0)
        y = np.repeat(np.array([2, 5, 9]), 50)                        # labels are not 0..C-1
        X = (rng.normal(size=(3, 6)) * 1.5)[np.repeat(np.arange(3), 50)] + rng.normal(size=(150, 6))
        X = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
        model = IRMA(max_rounds=3, max_iter=40, n_prototypes_per_class=per_class).fit(X, y)
        for r in range(1, len(model.round_omegas_) + 1):
            trainer = _RoundGMLVQ(max_iter=40, n_prototypes_per_class=per_class,
                                  prototypes_initializer=model.prototypes_initializer)
            trainer._projector = _projector(np.asarray(model.directions_, dtype=float)[:r - 1].T)
            again, stored = trainer.fit(X, y), model.round_model(r)
            np.testing.assert_allclose(np.asarray(stored.prototypes_), np.asarray(again.prototypes_), atol=1e-4)
            np.testing.assert_array_equal(np.asarray(stored.predict(X)), np.asarray(again.predict(X)))
            np.testing.assert_allclose(np.diag(np.asarray(stored.lambda_matrix)),
                                       np.asarray(model.round_relevances_[r - 1]), atol=1e-5)
            blocked = np.asarray(model.directions_)[:r - 1]
            np.testing.assert_allclose(blocked @ np.asarray(stored.omega_), 0, atol=1e-5)

    def test_after_loading(self, fitted, tmp_path):
        X, _, model = fitted
        path = str(tmp_path / 'irma.npz')
        model.save(path)
        for m in (model, IRMA.load(path)):
            np.testing.assert_array_equal(np.asarray(m.round_model(2).predict(X)),
                                          np.asarray(model.round_model(2).predict(X)))

    @pytest.mark.parametrize('number', [0, 99, -1, 1.0, True])
    def test_invalid_number(self, fitted, number):
        with pytest.raises(ValueError, match='rounds that were kept'):
            fitted[2].round_model(number)


class TestMultiClass:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(0)
        centres = rng.normal(size=(4, 8)) * 2
        y = np.repeat(np.array([2, 3, 5, 9]), 60)            # labels are not 0..C-1
        X = centres[np.repeat(np.arange(4), 60)] + rng.normal(size=(240, 8))
        return ((X - X.mean(0)) / X.std(0)).astype(np.float32), y

    def test_several_directions_share_the_weight_of_their_round(self, data):
        X, y = data
        model = IRMA(max_rounds=2, directions_per_round=2).fit(X, y)
        a, r = np.asarray(model.direction_weights_), np.asarray(model.direction_rounds_)
        assert list(r[:2]) == [0, 0]
        assert a[0] > a[1] > 0                               # by eigenvalue
        assert set(np.unique(np.asarray(model.predict(X)))) <= {2, 3, 5, 9}
        assert np.mean(np.asarray(model.predict(X)) == y) > 0.9

    def test_share_of_the_trace(self, data):
        X, y = data
        few = IRMA(max_rounds=1, directions_per_round=0.3).fit(X, y)
        many = IRMA(max_rounds=1, directions_per_round=0.99).fit(X, y)
        assert len(few.directions_) < len(many.directions_)


class TestInterface:
    def test_save_and_load(self, fitted, tmp_path):
        X, _, model = fitted
        path = str(tmp_path / 'irma.npz')
        model.save(path)
        loaded = IRMA.load(path)
        np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))
        np.testing.assert_allclose(np.asarray(loaded.transform(X)), np.asarray(model.transform(X)))
        np.testing.assert_allclose(np.asarray(loaded.round_relevances_), np.asarray(model.round_relevances_))
        assert loaded.alpha == model.alpha

    def test_clone_keeps_settings(self):
        copy = clone(IRMA(max_rounds=3, alpha=0.01, cv=3, directions_per_round=0.9, lr=0.02))
        assert (copy.max_rounds, copy.alpha, copy.cv, copy.directions_per_round, copy.lr) == (3, 0.01, 3, 0.9, 0.02)

    def test_grid_search(self):
        X, y = _blocks(n=120)
        search = GridSearchCV(IRMA(max_iter=20, cv=2), {'max_rounds': [1, 2]}, cv=2,
                              scoring='balanced_accuracy').fit(X, y)
        assert search.best_params_['max_rounds'] in (1, 2)

    def test_unused_beta_is_reported_once_as_irma(self):
        X, y = _blocks(n=120)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            IRMA(beta=2.0, max_iter=5, max_rounds=2, cv=2).fit(X, y)
        found = [str(w.message) for w in record if 'beta=2.0 has no effect' in str(w.message)]
        assert len(found) == 1 and ' in IRMA ' in found[0]

    def test_seed_changes_folds_not_directions(self):
        X, y = _blocks(n=200)
        a, b = (IRMA(max_rounds=1, random_seed=s).fit(X, y) for s in (0, 1))
        np.testing.assert_allclose(np.asarray(a.directions_), np.asarray(b.directions_), atol=1e-5)

    def test_weights_and_balanced_classes(self):
        X, y = _blocks(n=200)
        model = IRMA(max_rounds=1, max_iter=20, class_weight='balanced').fit(X, y)
        assert model.directions_.shape == (1, 6)
        model = IRMA(max_rounds=1, max_iter=20).fit(X, y, sample_weight=np.ones(len(y)))
        assert model.directions_.shape == (1, 6)

    def test_is_a_gmlvq(self, fitted):
        assert isinstance(fitted[2], GMLVQ)

    def test_fit_transform(self):
        X, y = _blocks(n=120)
        model = IRMA(max_rounds=2, max_iter=20)
        Z = model.fit_transform(X, y)
        np.testing.assert_allclose(np.asarray(Z), np.asarray(X @ np.asarray(model.directions_).T), atol=1e-4)

    @pytest.mark.parametrize('settings', [
        {'max_rounds': 0}, {'directions_per_round': 0}, {'directions_per_round': 1.5},
        {'directions_per_round': True}, {'alpha': 0.0}, {'alpha': 1.0}, {'cv': 1}])
    def test_invalid_settings(self, settings):
        with pytest.raises(ValueError):
            IRMA(**settings)

    def test_needs_two_classes_and_two_samples(self):
        X = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
        with pytest.raises(ValueError, match='two classes'):
            IRMA().fit(X, np.zeros(10, int))
        with pytest.raises(ValueError, match='two samples'):
            IRMA().fit(X, np.r_[np.zeros(9, int), 1])

    def test_unfitted(self):
        with pytest.raises(ValueError):
            IRMA().transform(np.zeros((2, 3)))


class TestBalancedAccuracy:
    def test_counts_every_class_equally(self):
        assert balanced_accuracy_score_jax(jnp.array([0, 0, 0, 1]), jnp.array([0, 0, 0, 0])) == 0.5

    def test_as_a_scorer(self):
        X, y = _blocks(n=200)
        scores = cross_val_score(GMLVQ(max_iter=20), X, y, cv=2, scoring='balanced_accuracy')
        assert ((scores >= 0) & (scores <= 1)).all()


@pytest.mark.parametrize('per_class', [1, 2])
def test_onnx_export_predicts_the_same_labels(per_class, tmp_path):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    X, y = _blocks(n=200)
    model = IRMA(max_rounds=3, max_iter=50, n_prototypes_per_class=per_class).fit(X, y)
    path = str(tmp_path / 'irma.onnx')
    model.export_onnx(batch_size=len(X), path=path)
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    labels, = session.run(None, {session.get_inputs()[0].name: X})
    np.testing.assert_array_equal(labels, np.asarray(model.predict(X)))


class TestPlot:
    @staticmethod
    def _rows(fig):
        return [t.get_text() for t in fig.axes[0].texts if t.get_text().startswith('round')]

    @staticmethod
    def _blocked(fig):
        return [t.get_text() for t in fig.axes[0].texts if 'blocked' in t.get_text()]

    def test_one_row_per_direction_and_the_rejected_round(self, fitted):
        X, y, model = fitted
        fig = plot_irma_directions(model, X, y, class_names=['a', 'b'])
        samples, cells, accuracy = fig.axes
        assert self._rows(fig) == [f'round {i + 1}' for i in range(len(model.directions_))]
        assert self._blocked(fig)[:3] == ['nothing blocked', 'blocked: direction 1', 'blocked: directions 1\u20132'][:len(model.directions_)]
        assert len(cells.patches) == model.directions_.size + 6       # 6 features, all shown, and their combination
        rejected = len(model.round_accuracies_) > len(model.round_relevances_)
        assert any('stop' in t.get_text() for t in accuracy.texts) == rejected
        assert [t.get_text() for t in fig.legends[0].get_texts()] == ['a', 'b']

    def test_last_class_is_drawn_on_the_right(self, fitted):
        X, y, model = fitted
        for labels in (y, 1 - y):                                     # the sign of a direction is arbitrary
            lines = [ln for ln in plot_irma_directions(model, X, labels).axes[0].lines if len(ln.get_xdata()) > 2]
            first, second = (np.average(ln.get_xdata(), weights=0.44 - ln.get_ydata()) for ln in lines[:2])
            assert first < second

    def test_numbers_are_the_relevances_of_the_rounds(self, fitted):
        X, y, model = fitted
        cells = plot_irma_directions(model, X, y).axes[1]
        names = [label.get_text() for label in cells.get_xticklabels()]
        share = np.asarray(model.round_relevances_)
        numbers = [t for t in cells.texts if t.get_gid() == 'relevance']
        assert len(numbers) == share.size == len([t for t in cells.texts if t.get_gid() == 'spread'])
        for t in numbers:
            col, row = (int(round(v)) for v in t.get_position())
            assert float(t.get_text()) == pytest.approx(100 * share[row, int(names[col].split()[-1])], abs=0.0501)

    def test_combined_axis_is_the_decision_of_predict(self):
        """Two prototypes: the difference of the distances is linear along the plotted axis."""
        X, y = _blocks(n=200)
        model = IRMA(max_rounds=2, max_iter=50).fit(X, y)
        d = np.asarray(model._compute_distances_for_rejection(jnp.asarray(X)), dtype=float)
        scale = np.asarray(model.directions_, dtype=float).T * np.sqrt(np.asarray(model.direction_weights_, dtype=float))
        W = np.asarray(model.prototypes_, dtype=float) @ scale
        position = X @ scale @ (W[1] - W[0])
        assert np.corrcoef(d[:, 0] - d[:, 1], position)[0, 1] == pytest.approx(1.0, abs=1e-5)
        # and it is what the last pair of curves shows
        lines = [ln for ln in plot_irma_directions(model, X, y).axes[0].lines if len(ln.get_xdata()) > 2]
        z = (position - position.mean()) / position.std()
        assert len(lines) == 2 * (len(model.directions_) + 1)
        for c, ln in zip((0, 1), lines[-2:]):
            height = ln.get_ydata().max() - ln.get_ydata()
            assert np.average(ln.get_xdata(), weights=height) == pytest.approx(z[y == c].mean(), abs=0.03)

    def test_combined_row_is_the_metric_of_predict(self, fitted):
        X, y, model = fitted
        cells = plot_irma_directions(model, X, y).axes[1]
        names = [label.get_text() for label in cells.get_xticklabels()]
        diagonal = np.diag(np.asarray(model.lambda_matrix))
        row = [t for t in cells.texts if t.get_gid() == 'combined']
        assert len(row) == 6
        for t in row:
            feature = int(names[int(round(t.get_position()[0]))].split()[-1])
            assert float(t.get_text()) == pytest.approx(100 * diagonal[feature], abs=0.0501)

    def test_many_classes_and_directions_per_round(self):
        rng = np.random.default_rng(0)
        y = np.repeat(np.arange(5), 40)
        X = (rng.normal(size=(5, 15)) * 2)[y] + rng.normal(size=(200, 15))
        model = IRMA(max_rounds=2, directions_per_round=2, max_iter=30).fit(X.astype(np.float32), y)
        fig = plot_irma_directions(model, X, y, n_features=7)
        assert self._rows(fig)[:2] == ['round 1 (1)', 'round 1 (2)']
        assert self._blocked(fig)[2:] == ['blocked: directions 1\u20132'] * 2
        assert len(fig.axes[1].get_xticks()) == 8                    # 7 features and the sum of the rest
        assert fig.axes[1].get_xticklabels()[-1].get_text() == '8 others'
        rows = {}
        for t in fig.axes[1].texts:                                   # one row of numbers per round
            if t.get_gid() != 'relevance':
                continue
            rows.setdefault(t.get_position()[1], []).append(float(t.get_text()))
        assert sorted(rows) == pytest.approx([0.41, 2.41])                             # centred on its two directions
        for row in rows.values():
            assert len(row) == 8
            assert sum(row) == pytest.approx(100, abs=0.5)
        assert not fig.legends                                        # classes are named in the rows

    def test_invalid_input(self, fitted):
        X, y, model = fitted
        with pytest.raises(ValueError, match='fitted IRMA'):
            plot_irma_directions(IRMA(), X, y)
        with pytest.raises(ValueError, match='samples'):
            plot_irma_directions(model, X, y[:-1])
        with pytest.raises(ValueError, match='class_names'):
            plot_irma_directions(model, X, y, class_names=['a'])
        with pytest.raises(ValueError, match='feature_names'):
            plot_irma_directions(model, X, y, feature_names=['a'])


class TestEstimator:
    """IRMA(estimator=...) runs the rounds with the model given."""

    def test_a_gmlvq_estimator_is_the_same_as_the_settings(self):
        X, y = _blocks(n=200)
        plain = IRMA(max_rounds=3, max_iter=60, lr=0.02).fit(X, y)
        given = IRMA(max_rounds=3, estimator=GMLVQ(max_iter=60, lr=0.02)).fit(X, y)
        assert type(given) is IRMA and given.estimator is None
        for name in ('directions_', 'round_accuracies_', 'relevances_', 'prototypes_', 'omega_'):
            np.testing.assert_array_equal(np.asarray(getattr(given, name)), np.asarray(getattr(plain, name)))
        assert clone(given).get_params() == clone(plain).get_params()

    @pytest.mark.parametrize('build, error, message', [
        (lambda: IRMA(max_iter=50, estimator=GMLVQ(max_iter=300)), ValueError, 'given twice'),
        (lambda: IRMA(estimator=GMLVQ(latent_dim=2)), ValueError, 'latent_dim'),
        (lambda: IRMA(n_prototypes_per_class=2, estimator=OCGMLVQ()), TypeError, 'not a setting of OCGMLVQ'),
        (lambda: IRMA(estimator=OCGMLVQ(latent_dim=2)), ValueError, 'latent_dim'),
        (lambda: IRMA(estimator=GRLVQ()), ValueError, 'cannot run with GRLVQ'),
        (lambda: IRMA(estimator=WGMLVQ(latent_dim=2)), ValueError, 'latent_dim'),
        (lambda: IRMA(estimator=WGMLVQ(normalize_metric=True)), ValueError, 'hold the scale'),
        (lambda: IRMA().set_params(estimator=OCGMLVQ()), TypeError, 'runs with GMLVQ'),
    ])
    def test_refused(self, build, error, message):
        with pytest.raises(error, match=message):
            build()


def _outliers(n=240, n_out=120, d=6, seed=0):
    """Normal samples and two kinds of outliers with labels of their own.

    Outliers of label 7 spread four times further along feature 0, those
    of label 9 are shifted along feature 1. The other features are noise.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + n_out, d))
    X[n:n + n_out // 2, 0] *= 4
    X[n + n_out // 2:, 1] += 3
    y = np.r_[np.full(n, 5), np.full(n_out // 2, 7), np.full(n_out - n_out // 2, 9)]
    return X.astype(np.float32), y


# Long enough for the map of each round to converge (about 250 steps here);
# with fewer the rounds pass on what an unfinished map left out.
_CONVERGED = dict(lr=0.05, max_iter=300)


@pytest.fixture(scope='module')
def one_class():
    X, y = _outliers()
    return X, y, IRMA(estimator=OCGMLVQ(n_prototypes=1, **_CONVERGED)).fit(X, y)


class TestOneClass:
    """IRMA(estimator=OCGMLVQ(...)): what tells labelled outliers from the normal class."""

    def test_finds_the_features_of_the_outliers(self, one_class):
        X, y, model = one_class
        assert isinstance(model, IRMA) and isinstance(model, OCGMLVQ)
        assert len(model.directions_) == 2                              # the outliers differ in a plane
        assert {int(np.argmax(np.abs(v))) for v in np.asarray(model.directions_)} == {0, 1}
        assert float(model.round_p_values_[-1]) >= model.alpha          # the third round was at chance
        relevances = np.asarray(model.relevances_)
        assert relevances[:2].sum() > 0.9 and relevances[2:].max() < 0.05
        assert set(np.unique(np.asarray(model.predict(X)))) <= {5, 7, 9}
        assert float(model.combined_accuracy_) > 0.7

    def test_outliers_are_needed(self):
        X, y = _outliers()
        for labels in (np.full(len(y), 5), np.r_[np.full(len(y) - 1, 5), 7]):
            with pytest.raises(ValueError, match='labelled outliers'):
                IRMA(estimator=OCGMLVQ(n_prototypes=1)).fit(X, labels)

    def test_outliers_inside_the_normal_region_need_prototypes_for_its_groups(self):
        # The normal class has two groups along feature 2, the outliers lie
        # between them: one prototype cannot see that, four can.
        rng = np.random.default_rng(1)
        X = rng.normal(size=(450, 6))
        X[:300, 2] += rng.choice([-3, 3], 300)
        X[300:, 2] *= 0.5
        X = X.astype(np.float32)
        y = np.r_[np.zeros(300, int), np.ones(150, int)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            one = IRMA(estimator=OCGMLVQ(n_prototypes=1, **_CONVERGED), max_rounds=2).fit(X, y)
        four = IRMA(estimator=OCGMLVQ(n_prototypes=4, **_CONVERGED), max_rounds=2).fit(X, y)
        assert float(one.round_p_values_[0]) >= one.alpha
        assert float(four.round_p_values_[0]) < four.alpha
        assert int(np.argmax(np.abs(np.asarray(four.directions_)[0]))) == 2

    def test_round_map_is_blocked_scaled_and_its_radii_start_in_it(self):
        from prosemble.models.irma import _projector, _RoundOCGMLVQ
        X, y = _outliers()
        blocked = np.eye(X.shape[1])[:, :2]
        trainer = _RoundOCGMLVQ(n_prototypes=2, target_label=5, max_iter=1)
        trainer._projector = _projector(blocked)
        _, params, _ = trainer._init_state(jnp.asarray(X), jnp.asarray(y), trainer.key)
        omega = np.asarray(params['omega'])
        np.testing.assert_allclose(blocked.T @ omega, 0, atol=1e-6)
        assert np.sum(omega ** 2) == pytest.approx(X.shape[1], rel=1e-5)      # OCGMLVQ's scale
        normal = X[y == 5]
        d = np.sum(((normal[:, None] - np.asarray(params['prototypes'])[None]) @ omega) ** 2, axis=2)
        near = d.argmin(1)
        mean = [d[near == k, k].mean() for k in range(2)]
        np.testing.assert_allclose(np.asarray(params['radii']) ** 2, mean, rtol=1e-4)

    def test_round_model(self, one_class):
        X, y, model = one_class
        first = model.round_model(1)
        assert type(first) is OCGMLVQ
        np.testing.assert_array_equal(np.asarray(first.thetas_), np.asarray(model.round_thetas_[0]))
        blocked = np.asarray(model.directions_)[:1]
        np.testing.assert_allclose(blocked @ np.asarray(model.round_model(2).omega_), 0, atol=1e-5)
        accuracy = balanced_accuracy_chance_test((y != 5).astype(int),
                                                 (np.asarray(first.predict(X)) != 5).astype(int))[0]
        assert accuracy > 0.6

    def test_save_load_and_clone(self, one_class, tmp_path):
        X, y, model = one_class
        path = str(tmp_path / 'oc.npz')
        model.save(path)
        loaded = IRMA.load(path)
        assert type(loaded) is type(model)
        np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))
        np.testing.assert_array_equal(np.asarray(loaded.decision_function(X)), np.asarray(model.decision_function(X)))
        np.testing.assert_array_equal(np.asarray(loaded.round_model(2).predict(X)),
                                      np.asarray(model.round_model(2).predict(X)))
        copy = clone(model)
        assert type(copy) is type(model) and copy.get_params() == model.get_params()
        assert copy.n_prototypes == 1 and repr(copy).startswith('IRMA(estimator=OCGMLVQ(')

    def test_onnx(self, one_class, tmp_path):
        pytest.importorskip('onnx')
        onnxruntime = pytest.importorskip('onnxruntime')
        from prosemble.core.onnx_export import export_onnx
        X, _, model = one_class
        export_onnx(model, path=str(tmp_path / 'oc.onnx'), batch_size=len(X))
        session = onnxruntime.InferenceSession(str(tmp_path / 'oc.onnx'))
        labels = session.run(None, {session.get_inputs()[0].name: X})[0]
        np.testing.assert_array_equal(labels.ravel(), np.asarray(model.predict(X)))

    def test_plot_shows_normal_against_outlier(self, one_class):
        X, y, model = one_class
        fig = plot_irma_directions(model, X, y)
        assert [t.get_text() for t in fig.legends[0].get_texts()] == ['normal', 'outlier']
        assert fig.axes[2].get_xticks()[0] == pytest.approx(0.5)         # chance for two groups
        # a direction points to neither group: the relevance cells are grey
        cells = [p.get_facecolor()[:3] for p in fig.axes[1].patches]
        assert all(max(c) - min(c) < 0.02 for c in cells)


@pytest.fixture(scope='module')
def wasserstein():
    X, y = _blocks()
    model = IRMA(max_rounds=4, estimator=WGMLVQ(max_iter=500, lr=0.02))
    return X, y, model.fit(X, y)


class TestWasserstein:
    """IRMA(estimator=WGMLVQ(...)): prototypes with variances."""

    def test_finds_what_one_model_leaves_out(self, wasserstein):
        X, y, model = wasserstein
        assert isinstance(model, IRMA) and isinstance(model, WGMLVQ)
        relevances = np.asarray(model.round_relevances_)
        assert relevances[0].argmax() == 0 and relevances[1].argmax() == 1   # feature 1 is redundant
        assert float(model.round_p_values_[1]) < model.alpha
        assert float(model.combined_accuracy_) > 0.85
        V = np.asarray(model.directions_)
        np.testing.assert_allclose(V @ V.T, np.eye(len(V)), atol=1e-5)

    def test_the_distance_ignores_the_directions_found(self, wasserstein):
        X, _, model = wasserstein
        second = model.round_model(2)
        first_direction = np.asarray(model.directions_)[0]
        moved = X + 3.0 * np.random.default_rng(0).normal(size=(len(X), 1)) * first_direction
        np.testing.assert_allclose(np.asarray(second._compute_distances_for_rejection(moved)),
                                   np.asarray(second._compute_distances_for_rejection(X)), rtol=1e-4)

    def test_scale_and_distance(self, wasserstein):
        X, _, model = wasserstein
        d = X.shape[1]
        for omega in [*np.asarray(model.round_omegas_), np.asarray(model.omega_)]:
            assert np.sum(omega ** 2) == pytest.approx(d, rel=1e-4)
        np.testing.assert_allclose(np.diag(np.asarray(model.lambda_matrix)) / d,
                                   np.asarray(model.relevances_), atol=1e-5)
        # sum_i a_i ((x - mu)^T v_i)^2, scaled, plus the variances
        diff = X[:, None] - np.asarray(model.prototypes_)[None]
        along = (diff @ np.asarray(model.directions_).T) ** 2 @ np.asarray(model.direction_weights_)
        expected = d * along + np.asarray(model.prototype_variances_).sum(1)
        np.testing.assert_allclose(np.asarray(model._compute_distances_for_rejection(X)), expected, rtol=1e-3)
        np.testing.assert_array_equal(np.asarray(model.predict(X)), expected.argmin(1))

    def test_no_class_information_warns(self):
        rng = np.random.default_rng(3)
        X, y = rng.normal(size=(200, 5)).astype(np.float32), np.arange(200) % 2
        with pytest.warns(RuntimeWarning, match='not significantly better than chance'):
            IRMA(estimator=WGMLVQ(max_iter=50)).fit(X, y)

    def test_round_model(self, wasserstein):
        X, _, model = wasserstein
        first = model.round_model(1)
        assert type(first) is WGMLVQ
        np.testing.assert_array_equal(np.asarray(first.prototype_variances_),
                                      np.asarray(model.round_variances_[0]))
        # nothing is blocked in the first round: the trainer of the rounds gives the same model
        from prosemble.models.irma import _projector, _RoundWGMLVQ
        X, y, _ = wasserstein
        trainer = _RoundWGMLVQ(max_iter=500, lr=0.02, prototypes_initializer='class_conditional_mean')
        trainer._projector = _projector(np.zeros((X.shape[1], 0)))
        trainer.fit(X, y)
        np.testing.assert_array_equal(np.asarray(trainer.predict(X)), np.asarray(first.predict(X)))

    def test_save_load_clone_and_resume(self, wasserstein, tmp_path):
        X, y, model = wasserstein
        path = str(tmp_path / 'w.npz')
        model.save(path)
        loaded = IRMA.load(path)
        assert type(loaded) is type(model)
        for one, other in ((loaded, model), (loaded.round_model(2), model.round_model(2))):
            np.testing.assert_array_equal(np.asarray(one._compute_distances_for_rejection(X)),
                                          np.asarray(other._compute_distances_for_rejection(X)))
        loaded.fit(X, y, resume=True)
        np.testing.assert_allclose(np.asarray(loaded.omega_), np.asarray(model.omega_), atol=1e-6)
        copy = clone(model)
        assert type(copy) is type(model) and copy.get_params() == model.get_params()
        assert repr(copy).startswith('IRMA(estimator=WGMLVQ(')

    def test_onnx(self, wasserstein, tmp_path):
        pytest.importorskip('onnx')
        onnxruntime = pytest.importorskip('onnxruntime')
        X, _, model = wasserstein
        path = str(tmp_path / 'w.onnx')
        model.export_onnx(batch_size=len(X), path=path)
        session = onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider'])
        labels = session.run(None, {session.get_inputs()[0].name: X})[0]
        np.testing.assert_array_equal(labels.ravel(), np.asarray(model.predict(X)))

    def test_plot(self, wasserstein):
        X, y, model = wasserstein
        axes = plot_irma_directions(model, X, y).axes
        assert any(t.get_text().startswith('WGMLVQ') for t in axes[0].texts)


@pytest.mark.parametrize('family', [GMLVQ, OCGMLVQ, WGMLVQ])
def test_progress_bar_names_irma(family):
    X, y = _blocks(n=80)
    out = io.StringIO()
    estimator = family(max_iter=5, callbacks=[ProgressBar('lines', out)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        IRMA(max_rounds=1, estimator=estimator).fit(X, y)
    assert out.getvalue().startswith('IRMA ')
