"""Tests for non-gradient LVQ models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.models.lvq1 import LVQ1
from prosemble.models.lvq21 import LVQ21
from prosemble.models.median_lvq import MedianLVQ


@pytest.fixture
def separable_2d():
    X = jnp.array([
        [0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [-0.1, 0.2],
        [1.0, 1.0], [1.1, 1.1], [1.2, 1.0], [0.9, 1.2],
    ])
    y = jnp.array([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


@pytest.fixture
def iris_data():
    from sklearn.datasets import load_iris
    data = load_iris()
    return jnp.array(data.data, dtype=jnp.float32), jnp.array(data.target, dtype=jnp.int32)


class TestLVQ1:
    def test_fit_predict(self, separable_2d):
        X, y = separable_2d
        model = LVQ1(n_prototypes_per_class=1, max_iter=50, lr=0.1)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (8,)

    def test_returns_self(self, separable_2d):
        X, y = separable_2d
        model = LVQ1(n_prototypes_per_class=1, max_iter=10, lr=0.1)
        result = model.fit(X, y)
        assert result is model

    def test_prototypes_shape(self, separable_2d):
        X, y = separable_2d
        model = LVQ1(n_prototypes_per_class=2, max_iter=10, lr=0.1)
        model.fit(X, y)
        assert model.prototypes_.shape == (4, 2)

    def test_accuracy(self, separable_2d):
        X, y = separable_2d
        model = LVQ1(n_prototypes_per_class=1, max_iter=100, lr=0.1)
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy >= 0.75

    def test_iris(self, iris_data):
        X, y = iris_data
        model = LVQ1(n_prototypes_per_class=1, max_iter=100, lr=0.01)
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy > 0.6


class TestLVQ21:
    def test_fit_predict(self, separable_2d):
        X, y = separable_2d
        model = LVQ21(n_prototypes_per_class=1, max_iter=50, lr=0.1)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (8,)

    def test_loss_tracked(self, separable_2d):
        X, y = separable_2d
        model = LVQ21(n_prototypes_per_class=1, max_iter=20, lr=0.1)
        model.fit(X, y)
        assert model.loss_history_ is not None
        assert len(model.loss_history_) > 0

    def test_accuracy(self, separable_2d):
        X, y = separable_2d
        model = LVQ21(n_prototypes_per_class=1, max_iter=100, lr=0.1)
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy >= 0.75


class TestMedianLVQ:
    def test_fit_predict(self, separable_2d):
        X, y = separable_2d
        model = MedianLVQ(n_prototypes_per_class=1, max_iter=10, sigma=0.1)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (8,)

    def test_prototypes_are_data_points(self, separable_2d):
        X, y = separable_2d
        model = MedianLVQ(n_prototypes_per_class=1, max_iter=10, sigma=0.1)
        model.fit(X, y)
        # Each prototype should be an actual data point
        for i in range(model.prototypes_.shape[0]):
            proto = model.prototypes_[i]
            dists = jnp.sum((X - proto) ** 2, axis=1)
            assert jnp.min(dists) < 1e-8


def _median_cost_terms(model, X, y):
    """ln g_i for the fitted model, computed from the definition."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    P = np.asarray(model.prototypes_, dtype=np.float64)
    labels = np.asarray(model.classes_)[np.asarray(model.prototype_labels_)]
    d = ((X[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    same = y[:, None] == labels[None, :]
    dp = np.where(same, d, np.inf).min(1)
    dm = np.where(same, np.inf, d).min(1)
    z = (dm - dp) / (dp + dm)
    return np.log(1.0 / (1.0 + np.exp(-z / model.sigma)) + 1.0)


class TestMedianLVQGEM:
    """The generalised EM scheme of Nebel & Villmann (2014)."""

    @pytest.fixture
    def scaled_iris(self, iris_data):
        X, y = iris_data
        X = (X - X.mean(0)) / X.std(0)
        return X, y

    def test_sigma_required(self, separable_2d):
        X, y = separable_2d
        with pytest.raises(ValueError, match='sigma'):
            MedianLVQ(max_iter=2).fit(X, y)

    @pytest.mark.parametrize('sigma', [0, -0.1, float('nan'), 'a'])
    def test_bad_sigma_refused(self, separable_2d, sigma):
        X, y = separable_2d
        with pytest.raises(ValueError, match='sigma'):
            MedianLVQ(max_iter=2, sigma=sigma).fit(X, y)

    def test_cost_is_the_papers_and_never_decreases(self, scaled_iris):
        X, y = scaled_iris
        model = MedianLVQ(n_prototypes_per_class=3, max_iter=30,
                          sigma=0.1).fit(X, y)
        history = np.asarray(model.loss_history_)
        assert np.all(np.diff(history) <= 1e-5)
        expected = -np.log(np.exp(_median_cost_terms(model, X, y)).sum())
        np.testing.assert_allclose(model.loss_, expected, rtol=1e-5)
        np.testing.assert_allclose(history[-1], expected, rtol=1e-5)

    def test_prototypes_are_distinct_points_of_their_class(self, scaled_iris):
        X, y = scaled_iris
        model = MedianLVQ(n_prototypes_per_class=3, max_iter=30,
                          sigma=0.1).fit(X, y)
        P = np.asarray(model.prototypes_)
        labels = np.asarray(model.prototype_labels_)
        assert len({tuple(p) for p in P}) == len(P)
        Xn, yn = np.asarray(X), np.asarray(y)
        for p, c in zip(P, labels):
            assert np.any(np.all(Xn[yn == c] == p, axis=1))

    def test_no_single_move_raises_the_bound_at_the_end(self, scaled_iris):
        """When training stops, the gM-step has nothing left to improve."""
        X, y = scaled_iris
        model = MedianLVQ(n_prototypes_per_class=2, max_iter=50,
                          sigma=0.2).fit(X, y)
        assert model.n_iter_ < 50
        log_g = _median_cost_terms(model, X, y)
        gamma = np.exp(log_g) / np.exp(log_g).sum()
        current = float(gamma @ log_g)
        Xn, yn = np.asarray(X), np.asarray(y)
        P = np.asarray(model.prototypes_)
        for k, c in enumerate(np.asarray(model.prototype_labels_)):
            for x in Xn[yn == c]:
                model.prototypes_ = jnp.asarray(P).at[k].set(x)
                assert gamma @ _median_cost_terms(model, X, y) <= current + 1e-5
        model.prototypes_ = jnp.asarray(P)

    def test_sigma_survives_save_and_load(self, separable_2d, tmp_path):
        X, y = separable_2d
        model = MedianLVQ(max_iter=3, sigma=0.25).fit(X, y)
        path = str(tmp_path / 'median.npz')
        model.save(path)
        loaded = MedianLVQ.load(path)
        assert loaded.sigma == 0.25
        np.testing.assert_array_equal(np.asarray(loaded.predict(X)),
                                      np.asarray(model.predict(X)))
