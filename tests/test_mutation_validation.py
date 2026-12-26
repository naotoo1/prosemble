"""Mutation validation: the label mutation and the score."""

import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.model_selection import (
    MutationValidationResult, mutate_labels, mutation_validation_score)
from prosemble.models import GLVQ


class NearestMean:
    """Nearest class mean: its decision does not follow single labels."""

    def get_params(self, deep=False):
        return {}

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([X[y == c].mean(0) for c in self.classes_])
        return self

    def predict(self, X):
        d = ((np.asarray(X, dtype=float)[:, None, :] - self.means_[None]) ** 2).sum(-1)
        return self.classes_[d.argmin(1)]


class Memoriser:
    """Nearest training sample: it reproduces every label it was given."""

    def get_params(self, deep=False):
        return {}

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, dtype=float), np.asarray(y)
        return self

    def predict(self, X):
        d = ((np.asarray(X, dtype=float)[:, None, :] - self.X_[None]) ** 2).sum(-1)
        return self.y_[d.argmin(1)]


def _blobs(n_per_class=50, seed=0):
    """Two classes far apart; the samples of the classes alternate."""
    rng = np.random.default_rng(seed)
    X = np.empty((2 * n_per_class, 2))
    X[0::2] = rng.normal(size=(n_per_class, 2)) + [-10.0, 0.0]
    X[1::2] = rng.normal(size=(n_per_class, 2)) + [10.0, 0.0]
    y = np.tile([0, 1], n_per_class)
    return X, y


class TestMutateLabels:
    def test_unique_changes_the_asked_share_and_nothing_else(self):
        y = np.repeat([0, 1, 2], [40, 35, 28])                  # n = 103
        mutated = mutate_labels(y, 0.2, distribution='global', random_seed=3)
        assert (mutated != y).sum() == int(np.ceil(0.2 * 103))
        assert set(mutated) <= {0, 1, 2}
        assert y.tolist() == np.repeat([0, 1, 2], [40, 35, 28]).tolist()    # the input is kept

    def test_balanced_takes_from_each_class_in_proportion(self):
        y = np.repeat([0, 1, 2], [60, 30, 10])
        mutated = mutate_labels(y, 0.2, distribution='balanced')
        changed = mutated != y
        assert [int(changed[y == c].sum()) for c in (0, 1, 2)] == [12, 6, 2]

    def test_uniform_takes_the_same_number_from_each_class(self):
        y = np.repeat([0, 1, 2], [60, 30, 10])
        mutated = mutate_labels(y, 0.2, distribution='uniform')
        changed = mutated != y
        assert [int(changed[y == c].sum()) for c in (0, 1, 2)] == [7, 7, 7]    # round(20 / 3)

    def test_uniform_refuses_more_labels_than_a_class_has(self):
        y = np.repeat([0, 1], [95, 5])
        with pytest.raises(ValueError, match="has only 5 samples"):
            mutate_labels(y, 0.5, distribution='uniform')

    def test_unique_draws_the_other_classes_equally(self):
        y = np.zeros(6000, dtype=int)
        y[:3000] = np.tile([1, 2, 3], 1000)
        mutated = mutate_labels(y, 0.5, distribution='global', random_seed=0)
        new = mutated[(mutated != y) & (y == 0)]
        shares = np.bincount(new, minlength=4)[1:] / len(new)
        assert len(new) > 1000
        np.testing.assert_allclose(shares, 1 / 3, atol=0.04)

    def test_next_takes_the_label_of_the_next_sample(self):
        alternating = np.tile([0, 1], 50)
        mutated = mutate_labels(alternating, 0.2, distribution='global', method='next')
        changed = np.flatnonzero(mutated != alternating)
        assert len(changed) == 20                                # every next label differs
        assert (mutated[changed] == alternating[(changed + 1) % 100]).all()

        by_class = np.repeat([0, 1], 50)                         # only samples 49 and 99 can change
        mutated = mutate_labels(by_class, 0.5, distribution='global', method='next')
        assert set(np.flatnonzero(mutated != by_class)) <= {49, 99}

    def test_seed_and_label_values(self):
        y = np.array(['cat', 'dog', 'owl'] * 20)
        first = mutate_labels(y, 0.3, random_seed=1)
        assert (first == mutate_labels(y, 0.3, random_seed=1)).all()
        assert (first != mutate_labels(y, 0.3, random_seed=2)).any()
        assert set(first) <= {'cat', 'dog', 'owl'} and first.dtype == y.dtype

    @pytest.mark.parametrize('kwargs, match', [
        (dict(ratio=0.6), 'ratio'),
        (dict(ratio=-0.1), 'ratio'),
        (dict(distribution='classwise'), 'distribution'),
        (dict(method='swap'), 'method'),
    ])
    def test_invalid_parameters(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            mutate_labels(np.tile([0, 1], 10), **kwargs)

    def test_needs_two_classes(self):
        with pytest.raises(ValueError, match='two classes'):
            mutate_labels(np.zeros(10, dtype=int))


class TestMutationValidationScore:
    def test_score_is_built_from_the_three_scores(self):
        X, y = _blobs()
        X[:10] += [10.0, 0.0]                                    # some overlap, so that TA < 1
        result = mutation_validation_score(NearestMean(), X, y, ratio=0.3, random_seed=5)
        assert isinstance(result, MutationValidationResult)

        mutated = mutate_labels(y, 0.3, random_seed=5)
        assert (result.mutated_labels == mutated).all()
        on_original = NearestMean().fit(X, y).predict(X)
        on_mutated = NearestMean().fit(X, mutated).predict(X)
        ta, rmta, mta = (on_original == y).mean(), (on_mutated == y).mean(), (on_mutated == mutated).mean()
        assert ta < 1
        assert (result.training_score, result.robust_mutation_score, result.mutation_score) == \
            pytest.approx((ta, rmta, mta))
        assert result.score == pytest.approx((1 - 2 * 0.3) * rmta + ta - mta + 0.3)
        assert result.ratio == 0.3 and result.n_mutated == (mutated != y).sum()

    def test_a_model_that_ignores_the_changed_labels_scores_one(self):
        X, y = _blobs()
        result = mutation_validation_score(NearestMean(), X, y, ratio=0.2)
        assert result.training_score == 1.0 and result.robust_mutation_score == 1.0
        assert result.mutation_score == pytest.approx(0.8)       # TA - MTA equals the ratio
        assert result.score == pytest.approx(1.0)

    def test_a_model_that_learns_the_changed_labels_scores_lower(self):
        X, y = _blobs()
        result = mutation_validation_score(Memoriser(), X, y, ratio=0.2)
        assert result.training_score == 1.0 and result.mutation_score == 1.0
        assert result.robust_mutation_score == pytest.approx(0.8)
        assert result.score == pytest.approx(0.6 * 0.8 + 0.2)    # 0.68

    def test_returns_the_model_of_the_original_labels_and_keeps_the_given_one(self):
        X, y = _blobs()
        given = NearestMean()
        result = mutation_validation_score(given, X, y)
        assert not hasattr(given, 'means_')
        assert result.estimator is not given
        expected = NearestMean().fit(X, y)
        np.testing.assert_allclose(result.estimator.means_, expected.means_, rtol=1e-6)   # X is passed as float32

    def test_the_scorer_is_used_for_all_three_scores(self):
        X, y = _blobs()
        calls = []

        def scorer(y_true, y_pred):
            calls.append(np.asarray(y_true))
            return 0.5

        result = mutation_validation_score(NearestMean(), X, y, ratio=0.2, scoring=scorer)
        assert len(calls) == 3
        assert (calls[0] == y).all() and (calls[1] == y).all()
        assert (calls[2] == result.mutated_labels).all()
        assert result.score == pytest.approx(0.6 * 0.5 + 0.5 - 0.5 + 0.2)

    def test_with_a_prototype_model(self):
        X, y = _blobs(n_per_class=30)
        result = mutation_validation_score(
            GLVQ(n_prototypes_per_class=1, max_iter=30, lr=0.05),
            jnp.asarray(X, dtype=jnp.float32), jnp.asarray(y), ratio=0.2)
        predicted = np.asarray(result.estimator.predict(jnp.asarray(X, dtype=jnp.float32)))
        assert result.training_score == pytest.approx((predicted == y).mean())
        assert result.training_score == 1.0
        assert result.score == pytest.approx(
            0.6 * result.robust_mutation_score + result.training_score - result.mutation_score + 0.2)
        assert result.score > 0.9                                # one prototype per class cannot learn the mutants

    def test_invalid_input(self):
        X, y = _blobs()
        with pytest.raises(ValueError, match='ratio'):
            mutation_validation_score(NearestMean(), X, y, ratio=0.7)
        with pytest.raises(ValueError, match='shape'):
            mutation_validation_score(NearestMean(), X, y[:-1])
        with pytest.raises(ValueError, match='scoring'):
            mutation_validation_score(NearestMean(), X, y, scoring='f1')
