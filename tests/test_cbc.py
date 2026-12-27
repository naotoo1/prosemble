"""Tests for Classification-By-Components (CBC)."""

import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.models.cbc import CBC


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


class TestCBC:
    def test_fit_predict(self, separable_2d):
        X, y = separable_2d
        model = CBC(
            n_components=4, n_classes=2, sigma=0.5,
            max_iter=50, lr=0.05,
        )
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (8,)

    def test_predict_proba_shape(self, separable_2d):
        X, y = separable_2d
        model = CBC(
            n_components=4, n_classes=2, sigma=0.5,
            max_iter=30, lr=0.05,
        )
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (8, 2)

    def test_components_and_reasonings(self, separable_2d):
        X, y = separable_2d
        model = CBC(
            n_components=3, n_classes=2, sigma=0.5,
            max_iter=20, lr=0.05,
        )
        model.fit(X, y)
        assert model.components_.shape == (3, 2)
        assert model.reasonings_.shape == (3, 2, 2)

    def test_loss_decreases(self, separable_2d):
        X, y = separable_2d
        model = CBC(
            n_components=4, n_classes=2, sigma=0.5,
            max_iter=50, lr=0.05,
        )
        model.fit(X, y)
        assert model.loss_history_[-1] <= model.loss_history_[0]

    def test_iris(self, iris_data):
        X, y = iris_data
        model = CBC(
            n_components=6, n_classes=3, sigma=2.0,
            max_iter=100, lr=0.01,
        )
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy > 0.5


class TestNumberOfClasses:
    """The reasoning matrices have one column for each class in ``y``."""

    SETTINGS = dict(n_components=6, max_iter=60, lr=0.05)

    @pytest.mark.parametrize('labels', [(0, 1, 2), (-3, 4, 9)])
    def test_default_takes_the_classes_from_y(self, iris_data, labels):
        X, y = iris_data
        labels = np.asarray(labels)[np.asarray(y)]
        model = CBC(**self.SETTINGS).fit(X, labels)
        given = CBC(n_classes=3, **self.SETTINGS).fit(X, labels)
        assert model.reasonings_.shape == (6, 3, 2)
        np.testing.assert_array_equal(model.predict_proba(X), given.predict_proba(X))
        assert set(np.asarray(model.predict(X)).tolist()) == set(labels.tolist())
        assert model.get_params()['n_classes'] is None

    @pytest.mark.parametrize('n_classes', [1, 2, 4])
    def test_another_number_than_in_y_is_an_error(self, iris_data, n_classes):
        X, y = iris_data
        model = CBC(n_classes=3, **self.SETTINGS).fit(X, y)
        before = np.asarray(model.predict(X))
        model.set_params(n_classes=n_classes)
        with pytest.raises(ValueError, match='y holds 3 classes'):
            model.fit(X, y)
        np.testing.assert_array_equal(model.predict(X), before)

    def test_refit_on_other_classes(self, iris_data):
        X, y = iris_data
        model = CBC(**self.SETTINGS).fit(X, y)
        model.fit(X[:100], y[:100])
        fresh = CBC(**self.SETTINGS).fit(X[:100], y[:100])
        assert model.reasonings_.shape == (6, 2, 2)
        np.testing.assert_array_equal(model.predict_proba(X), fresh.predict_proba(X))

    def test_training_goes_on_after_load(self, iris_data, tmp_path):
        X, y = iris_data
        model = CBC(**self.SETTINGS).fit(X, y)
        model.save(str(tmp_path / 'cbc.npz'))
        loaded = CBC.load(str(tmp_path / 'cbc.npz'))
        assert loaded.n_classes is None
        np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
        loaded.partial_fit(X, y)
        model.partial_fit(X, y)
        np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X), rtol=1e-5)

    def test_initializer_of_another_shape_is_an_error(self, iris_data):
        X, y = iris_data
        model = CBC(reasonings_initializer=lambda n, c, key: jnp.full((n, 2, 2), 0.5),
                    **self.SETTINGS)
        with pytest.raises(ValueError, match=r'\(6, 3, 2\)'):
            model.fit(X, y)
