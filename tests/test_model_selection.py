"""Tests for clone, cross_val_score, and GridSearchCV."""

import pytest
import jax.numpy as jnp
import numpy as np

from prosemble.core.model_selection import (
    GridSearchCV, StratifiedKFold, clone, cross_val_score, mutation_validation_score,
    nested_cross_val_score)
from prosemble.core.pipeline import Pipeline, StandardScaler, PCA
from prosemble.core.pipeline import NotFittedError
from prosemble.models import CBC, FCM, GLVQ, OCGLVQ, RSLVQ


@pytest.fixture(scope="module")
def iris_data():
    from prosemble.datasets import load_iris_jax
    ds = load_iris_jax()
    return ds.input_data, ds.labels


# --- clone ---

class TestClone:
    def test_clone_glvq(self):
        from prosemble.models import GLVQ
        model = GLVQ(n_prototypes_per_class=2, max_iter=50, lr=0.05)
        model2 = clone(model)
        assert isinstance(model2, GLVQ)
        assert model2.n_prototypes_per_class == 2
        assert model2.lr == 0.05
        assert model2 is not model

    def test_clone_fcm(self):
        from prosemble.models import FCM
        model = FCM(n_clusters=4, max_iter=80)
        model2 = clone(model)
        assert isinstance(model2, FCM)
        assert model2.n_clusters == 4
        assert model2.max_iter == 80

    def test_clone_with_override(self):
        from prosemble.models import GLVQ
        model = GLVQ(n_prototypes_per_class=1, lr=0.01)
        model2 = clone(model, lr=0.05)
        assert model2.lr == 0.05
        assert model.lr == 0.01  # original unchanged

    def test_clone_pipeline(self):
        from prosemble.models import GLVQ
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', GLVQ(n_prototypes_per_class=1, max_iter=30)),
        ])
        pipe2 = clone(pipe)
        assert isinstance(pipe2, Pipeline)
        assert pipe2 is not pipe
        assert pipe2.steps[1][1] is not pipe.steps[1][1]

    def test_clone_no_get_params_raises(self):
        class Bare:
            pass
        with pytest.raises(TypeError, match="get_params"):
            clone(Bare())


# --- cross_val_score ---

class TestCrossValScore:
    def test_basic_supervised(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        scores = cross_val_score(
            GLVQ(n_prototypes_per_class=1, max_iter=30, lr=0.01),
            X, y, cv=3,
        )
        assert scores.shape == (3,)
        assert jnp.all(scores >= 0.0)
        assert jnp.all(scores <= 1.0)

    def test_returns_jax_array(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        scores = cross_val_score(
            GLVQ(n_prototypes_per_class=1, max_iter=20, lr=0.01),
            X, y, cv=3,
        )
        assert isinstance(scores, jnp.ndarray)

    def test_different_cv_values(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        model = GLVQ(n_prototypes_per_class=1, max_iter=20, lr=0.01)
        scores_3 = cross_val_score(model, X, y, cv=3)
        scores_5 = cross_val_score(model, X, y, cv=5)
        assert scores_3.shape == (3,)
        assert scores_5.shape == (5,)

    def test_custom_scorer(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data

        def my_scorer(y_true, y_pred):
            return float(jnp.mean(y_true == y_pred))

        scores = cross_val_score(
            GLVQ(n_prototypes_per_class=1, max_iter=20, lr=0.01),
            X, y, cv=3, scoring=my_scorer,
        )
        assert scores.shape == (3,)

    def test_reproducible(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        model = GLVQ(n_prototypes_per_class=1, max_iter=20, lr=0.01)
        scores1 = cross_val_score(model, X, y, cv=3, random_seed=42)
        scores2 = cross_val_score(model, X, y, cv=3, random_seed=42)
        np.testing.assert_allclose(scores1, scores2, atol=1e-5)


# --- GridSearchCV ---

class TestGridSearchCV:
    def test_basic_supervised(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        gs = GridSearchCV(
            GLVQ(max_iter=20),
            {'n_prototypes_per_class': [1, 2], 'lr': [0.01, 0.05]},
            cv=3,
        )
        gs.fit(X, y)
        assert gs.best_params_ is not None
        assert gs.best_score_ > 0.0

    def test_best_estimator_predicts(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        gs = GridSearchCV(
            GLVQ(max_iter=20),
            {'lr': [0.01, 0.05]},
            cv=3,
        )
        gs.fit(X, y)
        preds = gs.predict(X)
        assert preds.shape == (X.shape[0],)

    def test_cv_results_structure(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        gs = GridSearchCV(
            GLVQ(max_iter=20),
            {'lr': [0.01, 0.05]},
            cv=3,
        )
        gs.fit(X, y)
        assert 'params' in gs.cv_results_
        assert 'mean_score' in gs.cv_results_
        assert 'std_score' in gs.cv_results_
        assert 'fold_scores' in gs.cv_results_
        assert 'rank' in gs.cv_results_
        assert len(gs.cv_results_['params']) == 2

    def test_ranking(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        gs = GridSearchCV(
            GLVQ(max_iter=20),
            {'lr': [0.01, 0.05]},
            cv=3,
        )
        gs.fit(X, y)
        ranks = gs.cv_results_['rank']
        assert 1 in ranks
        assert 2 in ranks

    def test_refit_false(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        gs = GridSearchCV(
            GLVQ(max_iter=20),
            {'lr': [0.01, 0.05]},
            cv=3,
            refit=False,
        )
        gs.fit(X, y)
        assert gs.best_params_ is not None
        assert gs.best_estimator_ is None
        with pytest.raises(NotFittedError):
            gs.predict(X)

    def test_pipeline_grid_search(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', GLVQ(n_prototypes_per_class=1, max_iter=20)),
        ])
        gs = GridSearchCV(
            pipe,
            {'model__lr': [0.01, 0.05]},
            cv=3,
        )
        gs.fit(X, y)
        assert gs.best_params_ is not None
        preds = gs.predict(X)
        assert preds.shape == (X.shape[0],)

    def test_single_param_value(self, iris_data):
        from prosemble.models import GLVQ
        X, y = iris_data
        gs = GridSearchCV(
            GLVQ(max_iter=20),
            {'lr': [0.01]},
            cv=3,
        )
        gs.fit(X, y)
        assert gs.best_params_ == {'lr': 0.01}

    def test_predict_before_fit_raises(self):
        from prosemble.models import GLVQ
        gs = GridSearchCV(GLVQ(), {'lr': [0.01]}, cv=3)
        with pytest.raises(NotFittedError):
            gs.predict(jnp.array([[1.0, 2.0]]))

    def test_repr(self):
        from prosemble.models import GLVQ
        gs = GridSearchCV(GLVQ(), {'lr': [0.01, 0.05]}, cv=3)
        r = repr(gs)
        assert 'GridSearchCV' in r
        assert 'GLVQ' in r


class TestScoresThatAreNaN:

    def _search(self, scores):
        """A grid search whose settings get the given scores."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 2)).astype('float32')
        y = np.repeat([0, 1], 15)
        values = iter([s for s in scores for _ in range(2)])
        return GridSearchCV(
            GLVQ(max_iter=1), {'lr': [0.01 * (i + 1) for i in range(len(scores))]},
            cv=2, scoring=lambda y_true, y_pred: next(values)), X, y

    @pytest.mark.parametrize('scores', [
        [0.5, np.nan, 0.9], [np.nan, 0.9, 0.5], [0.9, np.nan, np.nan, 0.95]])
    def test_nan_is_ranked_last(self, scores):
        search, X, y = self._search(scores)
        with pytest.warns(RuntimeWarning, match='is NaN'):
            search.fit(X, y)
        assert search.best_score_ == pytest.approx(np.nanmax(scores))
        rank = np.array(search.cv_results_['rank'])
        assert rank[np.nanargmax(scores)] == 1
        assert rank[np.isnan(scores)].min() > rank[~np.isnan(scores)].max()

    def test_no_choice_without_a_score(self):
        search, X, y = self._search([np.nan, np.nan])
        with pytest.raises(ValueError, match='every parameter setting is NaN'):
            search.fit(X, y)


class TestNegLogLoss:
    """``scoring='neg_log_loss'`` scores the probability of the true class."""

    @pytest.fixture
    def data(self, iris_data):
        # labels that are neither 0..K-1 nor in the order of the samples
        X, y = iris_data
        return X, np.array([7, 2, 5])[np.asarray(y)]

    @pytest.mark.parametrize('pipeline', [False, True])
    def test_is_the_mean_log_probability_of_the_true_class(self, data, pipeline):
        X, y = data
        model = RSLVQ(max_iter=5)
        if pipeline:
            model = Pipeline([('scale', StandardScaler()), ('model', model)])
        folds = list(StratifiedKFold(3).split(X, y))
        scores = cross_val_score(model, X, y, cv=folds, scoring='neg_log_loss')
        for score, (train, test) in zip(scores, folds):
            proba = np.asarray(clone(model).fit(X[train], y[train]).predict_proba(X[test]))
            column = {2: 0, 5: 1, 7: 2}                 # the classes in sorted order
            expected = np.mean([np.log(row[column[label]]) for row, label in zip(proba, y[test])])
            assert score == pytest.approx(expected, rel=1e-5)
            assert score < 0

    @pytest.mark.parametrize('dtype', ['float32', 'float64'])
    def test_a_probability_of_zero_counts_as_the_machine_epsilon(self, dtype):
        class Certain:
            """Gives the first class the probability 1."""
            classes_ = np.array([0, 1])

            def get_params(self, deep=True):
                return {}

            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                return np.tile(np.array([1, 0], dtype=dtype), (len(X), 1))

        X, y = np.zeros((4, 1)), np.array([0, 1, 0, 1])
        score = cross_val_score(Certain(), X, y, cv=[([0, 1], [2, 3])], scoring='neg_log_loss')
        assert score[0] == pytest.approx(np.log(np.finfo(dtype).eps) / 2)

    def test_searches_choose_by_it(self, data):
        X, y = data
        grid = {'sigma': [0.5, 5.0]}
        common = dict(cv=StratifiedKFold(3), scoring='neg_log_loss')
        search = GridSearchCV(RSLVQ(max_iter=5), grid, **common).fit(X, y)
        means = [float(cross_val_score(RSLVQ(max_iter=5, sigma=s), X, y, **common).mean())
                 for s in grid['sigma']]
        assert search.cv_results_['mean_score'] == pytest.approx(means)
        assert search.best_params_ == {'sigma': grid['sigma'][int(np.argmax(means))]}

        folds = list(StratifiedKFold(2).split(X, y))
        nested = nested_cross_val_score(RSLVQ(max_iter=5), {'sigma': [0.5]}, X, y, outer_cv=folds,
                                        inner_cv=StratifiedKFold(2), scoring='neg_log_loss')
        outer = cross_val_score(RSLVQ(max_iter=5, sigma=0.5), X, y, cv=folds,
                                scoring='neg_log_loss')
        np.testing.assert_array_equal(nested.scores, outer)

    def test_a_model_without_class_probabilities_is_refused(self, data):
        X, y = data[0], np.searchsorted([2, 5, 7], data[1])
        for model, message in (
                (OCGLVQ(max_iter=2), 'one column for each class'),
                (CBC(n_classes=3, max_iter=2), 'sum to 1'),
                (FCM(n_clusters=3, max_iter=2), 'needs a classifier')):
            with pytest.raises(ValueError, match=message):
                cross_val_score(model, X, y, cv=2, scoring='neg_log_loss')

    def test_a_class_without_training_samples_is_an_error(self, data):
        X, y = data
        split = [(np.flatnonzero(y != 5), np.flatnonzero(y == 5))]
        with pytest.raises(ValueError, match=r'no sample of class \[5\].*StratifiedKFold'):
            cross_val_score(GLVQ(max_iter=2), X, y, cv=split, scoring='neg_log_loss')

    def test_mutation_validation_needs_a_score_of_labels(self, data):
        with pytest.raises(ValueError, match='predicted labels'):
            mutation_validation_score(GLVQ(max_iter=2), *data, scoring='neg_log_loss')
