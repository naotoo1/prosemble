"""
Comprehensive test suite for all 19 JAX clustering models.

Tests cover:
- Basic functionality (fit, predict)
- Reproducibility
- Device compatibility (CPU/GPU)
"""

import pytest
import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from prosemble.models import (
        FCM, PCM, PFCM, HCM, FPCM,
        IPCM, IPCM2, AFCM,
        KFCM, KPCM, KAFCM, KFPCM, KPFCM,
        KIPCM, KIPCM2,
        BGPC, NPC, SOM, KNN,
    )
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    # Define dummy classes to avoid NameError when JAX not available
    FCM = PCM = PFCM = HCM = FPCM = None
    IPCM = IPCM2 = AFCM = None
    KFCM = KPCM = KAFCM = KFPCM = KPFCM = None
    KIPCM = KIPCM2 = None
    BGPC = NPC = SOM = KNN = None
    jax = jnp = None

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not installed")


@pytest.fixture
def simple_data():
    """Simple 2-cluster data."""
    return jnp.array([
        [1.0, 2.0], [1.5, 1.8], [1.2, 2.1],
        [8.0, 9.0], [8.5, 8.8], [8.2, 9.1]
    ])


@pytest.fixture
def iris_data():
    """Iris dataset."""
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    return jnp.array(X, dtype=jnp.float32), y


# Standard clustering models (use random_seed)
STANDARD_MODELS = [
    (FCM, {'n_clusters': 2, 'fuzzifier': 2.0}),
    (PCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'k': 1.0}),
    (PFCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'eta': 2.0, 'a': 1.0, 'b': 1.0, 'k': 1.0}),
    (HCM, {'n_clusters': 2}),
    (FPCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'eta': 2.0}),
    (IPCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'tipifier': 2.0, 'k': 1.0}),
    (IPCM2, {'n_clusters': 2, 'fuzzifier': 2.0, 'tipifier': 2.0}),
    (AFCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'a': 1.0, 'b': 1.0, 'k': 1.0}),
    (KFCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'sigma': 1.0}),
    (KPCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'k': 1.0, 'sigma': 1.0}),
    (KAFCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'a': 1.0, 'b': 1.0, 'k': 1.0, 'sigma': 1.0}),
    (KFPCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'eta': 2.0, 'sigma': 1.0}),
    (KPFCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'eta': 2.0, 'a': 1.0, 'b': 1.0, 'k': 1.0, 'sigma': 1.0}),
    (KIPCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'tipifier': 2.0, 'sigma': 1.0}),
    (KIPCM2, {'n_clusters': 2, 'fuzzifier': 2.0, 'tipifier': 2.0, 'sigma': 1.0}),
]


class TestStandardModels:
    """Test standard clustering models."""

    @pytest.mark.parametrize("model_class,params", STANDARD_MODELS)
    def test_fit_predict(self, model_class, params, simple_data):
        """Test fit and predict on simple data."""
        model = model_class(**params, random_seed=42)
        model.fit(simple_data)

        assert hasattr(model, 'centroids_')
        assert model.n_iter_ > 0

        labels = model.predict(simple_data)
        assert labels.shape == (len(simple_data),)
        assert jnp.all(labels >= 0)

    @pytest.mark.parametrize("model_class,params", STANDARD_MODELS)
    def test_reproducibility(self, model_class, params, simple_data):
        """Test same seed gives same results."""
        model1 = model_class(**params, random_seed=42)
        model1.fit(simple_data)

        model2 = model_class(**params, random_seed=42)
        model2.fit(simple_data)

        np.testing.assert_allclose(model1.centroids_, model2.centroids_, rtol=1e-5)


class TestBGPC:
    """Test BGPC model (uses random_state)."""

    def test_fit_predict(self, simple_data):
        """Test BGPC fit and predict."""
        model = BGPC(n_clusters=2, max_iter=10, random_state=42)
        model.fit(simple_data)

        assert hasattr(model, 'centroids_')
        assert model.n_iter_ > 0

        labels = model.predict(simple_data)
        assert labels.shape == (len(simple_data),)

    def test_parameter_decay(self, simple_data):
        """Test beta parameter decays."""
        model = BGPC(n_clusters=2, max_iter=10, beta_init=0.1, beta_final=0.01, random_state=42,
                     full_schedule=True)
        model.fit(simple_data)

        assert model.beta_ == pytest.approx(0.01)


class TestSOM:
    """Test SOM model (uses random_state)."""

    def test_fit_transform(self, simple_data):
        """Test SOM fit and transform."""
        model = SOM(grid_size=3, max_iter=100, random_state=42)
        model.fit(simple_data)

        assert hasattr(model, 'som_')
        assert model.n_iter_ > 0

        coords = model.transform(simple_data)
        assert coords.shape == (len(simple_data), 2)

    def test_grid_structure(self, simple_data):
        """Test SOM maintains grid structure."""
        grid_size = 3
        model = SOM(grid_size=grid_size, max_iter=100, random_state=42)
        model.fit(simple_data)

        assert model.som_.shape == (grid_size, grid_size, simple_data.shape[1])


    @staticmethod
    def _votes(model, X, y):
        """Majority label of each unit, computed apart from the model:
        dict (row, col) -> label; a tie goes to the smaller label."""
        votes = {}
        for (r, c), label in zip(np.asarray(model.transform(X)).tolist(), y):
            votes.setdefault((r, c), []).append(label)
        return {unit: min(set(v), key=lambda l: (-v.count(l), l))
                for unit, v in votes.items()}

    def test_units_take_the_majority_label(self, iris_data):
        """fit_label_map gives each unit the label most of its samples carry
        and leaves the units without samples unlabelled (it gave 0 for all)."""
        X, y = iris_data
        model = SOM(grid_size=5, max_iter=500, random_state=0).fit(X)
        model.fit_label_map(y)
        votes = self._votes(model, X, y)
        label_map = np.asarray(model.label_map_)
        for r in range(5):
            for c in range(5):
                assert label_map[r, c] == votes.get((r, c), -1)
        assert len(np.unique(np.asarray(model.predict(X)))) == 3
        assert np.mean(np.asarray(model.predict(X)) == y) > 0.9

    def test_predict_uses_the_nearest_labelled_unit(self, iris_data):
        """A sample whose own unit is unlabelled gets the label of the
        nearest labelled unit."""
        X, y = iris_data
        model = SOM(grid_size=10, max_iter=500, random_state=0).fit(X)
        model.fit_label_map(y)
        label_map = np.asarray(model.label_map_).ravel()
        units = np.asarray(model.som_).reshape(100, -1)
        assert (label_map == -1).any()
        labelled = np.flatnonzero(label_map >= 0)
        d = ((np.asarray(X)[:, None, :] - units[labelled][None]) ** 2).sum(-1)
        expected = label_map[labelled][d.argmin(1)]
        np.testing.assert_array_equal(np.asarray(model.predict(X)), expected)

    def test_labels_from_other_samples_and_original_values(self, iris_data):
        """fit_label_map(y, X) labels the units with other samples, and
        predict returns the labels as given."""
        X, y = iris_data
        names = np.array(['setosa', 'versicolor', 'virginica'])[y]
        model = SOM(grid_size=4, max_iter=300, random_state=0).fit(X[::2])
        model.fit_label_map(names[1::2], X[1::2])
        votes = self._votes(model, X[1::2], names[1::2])
        label_map = np.asarray(model.label_map_)
        for (r, c), name in votes.items():
            assert model.classes_[label_map[r, c]] == name
        predicted = model.predict(X)
        assert predicted.dtype == names.dtype
        assert set(predicted.tolist()) <= set(names.tolist())

    def test_fitting_again_uses_the_new_map(self, iris_data):
        """transform and predict of a model fitted twice agree with a new
        model fitted once (they used the first map), and the old label map
        is dropped."""
        X, y = iris_data
        other = X[::-1] * 3.0 + 5.0
        model = SOM(grid_size=4, max_iter=200, random_state=0).fit(X)
        model.fit_label_map(y)
        model.predict(X)
        model.transform(X)
        model.fit(other)
        with pytest.raises(ValueError, match="fit_label_map"):
            model.predict(other)
        fresh = SOM(grid_size=4, max_iter=200, random_state=0).fit(other)
        np.testing.assert_array_equal(
            np.asarray(model.transform(X)), np.asarray(fresh.transform(X)))
        model.fit_label_map(y[::-1])
        fresh.fit_label_map(y[::-1])
        np.testing.assert_array_equal(
            np.asarray(model.predict(X)), np.asarray(fresh.predict(X)))

    def test_label_map_needs_one_label_per_sample(self, iris_data):
        X, y = iris_data
        model = SOM(grid_size=3, max_iter=50, random_state=0)
        with pytest.raises(ValueError, match="fit"):
            model.fit_label_map(y)
        model.fit(X)
        with pytest.raises(ValueError, match="150 samples"):
            model.fit_label_map(y[:-1])
        with pytest.raises(ValueError, match="shape"):
            model.fit_label_map(y[:10], X[:10, :2])

    @pytest.mark.parametrize("sigma, radius", [(0.0, 0), (1.0, 1), (2.5, 3)])
    def test_sigma_is_the_first_neighbourhood_radius(self, iris_data, sigma, radius):
        """The first step moves the units within ceil(sigma) grid steps of
        the best matching unit and no other (sigma was ignored before)."""
        X, _ = iris_data
        model = SOM(grid_size=7, max_iter=1, sigma=sigma, random_state=0)
        start = np.asarray(model._initialize_som(X.shape[1], 7, jax.random.PRNGKey(0)))
        moved = np.any(np.asarray(model.fit(X).som_) != start, axis=2)
        rows, cols = np.indices((7, 7))
        assert any(
            np.array_equal(moved, np.abs(rows - r) + np.abs(cols - c) <= radius)
            for r in range(7) for c in range(7)
        )

    def test_grid_size_is_kept_as_given(self, iris_data):
        """Without grid_size each fit sizes the grid for its data; the first
        fit used to overwrite grid_size, so later fits kept its size."""
        X, _ = iris_data
        model = SOM(max_iter=20, random_state=0)
        model.fit(X[:30])
        assert model.grid_size is None and model.grid_size_ == 5
        model.fit(X)
        assert model.grid_size is None and model.grid_size_ == 7
        assert model.som_.shape[:2] == (7, 7)

    def test_sigma_must_not_be_negative(self, simple_data):
        with pytest.raises(ValueError, match="sigma"):
            SOM(grid_size=2, max_iter=5, sigma=-1.0).fit(simple_data)


class TestNPC:
    """Test NPC supervised model."""

    def test_fit_predict(self, iris_data):
        """Test NPC fit and predict."""
        X, y = iris_data

        model = NPC(n_classes=3)
        model.fit(X, y)

        y_pred = model.predict(X)
        assert y_pred.shape == y.shape

        accuracy = jnp.mean(y_pred == y)
        assert accuracy > 0.5

    def test_fitting_again_uses_the_new_prototypes(self, iris_data):
        """predict_proba and get_distance_space of an NPC fitted a second
        time equal those of a new NPC (they used the first prototypes)."""
        X, y = iris_data
        X2 = X * 3.0 + 5.0
        model = NPC(n_classes=3).fit(X, y)
        model.predict_proba(X2)
        model.get_distance_space(X2)
        model.fit(X2, y)
        fresh = NPC(n_classes=3).fit(X2, y)
        for name in ("predict", "predict_proba", "get_distance_space"):
            np.testing.assert_array_equal(
                np.asarray(getattr(model, name)(X2)),
                np.asarray(getattr(fresh, name)(X2)))


class TestKNN:
    """Test KNN supervised model."""

    def test_fit_predict(self, iris_data):
        """Test KNN fit and predict."""
        X, y = iris_data

        model = KNN(n_neighbors=5)
        model.fit(X, y)

        y_pred = model.predict(X)
        assert y_pred.shape == y.shape

        accuracy = jnp.mean(y_pred == y)
        assert accuracy > 0.8

    def test_different_k_values(self, iris_data):
        """Test different k values."""
        X, y = iris_data

        for k in [1, 3, 5]:
            model = KNN(n_neighbors=k)
            model.fit(X, y)

            y_pred = model.predict(X)
            assert y_pred.shape == y.shape

    def test_fitting_again_uses_the_new_data(self, iris_data):
        """A KNN fitted a second time predicts as a new KNN fitted once on
        the new data; it went on using the first training data."""
        X, y = iris_data
        X2, y2 = X[::-1] * 3.0 + 5.0, 2 - y[::-1]
        methods = ("predict", "get_proba", "predict_proba", "distance_space")
        model = KNN(n_neighbors=3).fit(X, y)
        for name in methods:
            getattr(model, name)(X2)
        model.fit(X2, y2)
        fresh = KNN(n_neighbors=3).fit(X2, y2)
        for name in methods:
            np.testing.assert_array_equal(
                np.asarray(getattr(model, name)(X2)),
                np.asarray(getattr(fresh, name)(X2)))
        assert np.mean(np.asarray(model.predict(X2)) == y2) > 0.9

    def test_a_changed_n_neighbors_takes_effect(self, iris_data):
        """After a call, setting n_neighbors gives what a new KNN with that
        value gives (the first value stayed in use)."""
        X, y = iris_data
        model = KNN(n_neighbors=1).fit(X, y)
        model.predict_proba(X)
        model.get_proba(X)
        model.n_neighbors = 15
        fresh = KNN(n_neighbors=15).fit(X, y)
        for name in ("predict_proba", "get_proba"):
            np.testing.assert_array_equal(
                np.asarray(getattr(model, name)(X)),
                np.asarray(getattr(fresh, name)(X)))


class TestFCMExtended:
    """Extended FCM tests."""

    def test_membership_properties(self, simple_data):
        """Test membership matrix properties."""
        model = FCM(n_clusters=2, random_seed=42)
        model.fit(simple_data)
        U = model.U_

        assert jnp.all(U >= 0) and jnp.all(U <= 1)
        np.testing.assert_allclose(jnp.sum(U, axis=1), 1.0, rtol=1e-5)

    def test_objective_decreases(self, simple_data):
        """Test objective decreases."""
        model = FCM(n_clusters=2, max_iter=50, random_seed=42)
        model.fit(simple_data)

        objectives = model.get_objective_history()
        assert objectives[0] > objectives[-1]


class TestKernelModels:
    """Test kernel models."""

    @pytest.mark.parametrize("model_class,params", [
        (KFCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'sigma': 1.0}),
        (KPCM, {'n_clusters': 2, 'fuzzifier': 2.0, 'k': 1.0, 'sigma': 1.0}),
    ])
    def test_kernel_clustering(self, model_class, params, simple_data):
        """Test kernel models work correctly."""
        model = model_class(**params, random_seed=42)
        model.fit(simple_data)

        labels = model.predict(simple_data)
        assert labels.shape == (len(simple_data),)


class TestDeviceCompatibility:
    """Test CPU/GPU compatibility."""

    @pytest.mark.parametrize("model_class,params", STANDARD_MODELS[:3])
    def test_cpu_device(self, model_class, params, simple_data):
        """Test models work on CPU."""
        with jax.default_device(jax.devices('cpu')[0]):
            model = model_class(**params, random_seed=42)
            model.fit(simple_data)

            labels = model.predict(simple_data)
            assert labels.shape == (len(simple_data),)

    @pytest.mark.parametrize("model_class,params", STANDARD_MODELS[:2])
    def test_gpu_device_if_available(self, model_class, params, simple_data):
        """Test models work on GPU if available."""
        try:
            gpu_devices = jax.devices('gpu')
            if len(gpu_devices) == 0:
                pytest.skip("No GPU available")
        except RuntimeError:
            pytest.skip("No GPU backend available")

        with jax.default_device(gpu_devices[0]):
            X_gpu = jax.device_put(simple_data, gpu_devices[0])
            model = model_class(**params, random_seed=42)
            model.fit(X_gpu)

            labels = model.predict(X_gpu)
            assert labels.shape == (len(simple_data),)


class TestParameterValidation:
    """Test parameter validation."""

    def test_fcm_invalid_params(self):
        """Test FCM parameter validation."""
        with pytest.raises(ValueError):
            FCM(n_clusters=1)

        with pytest.raises(ValueError):
            FCM(n_clusters=2, fuzzifier=1.0)

    def test_pcm_invalid_params(self):
        """Test PCM parameter validation."""
        with pytest.raises(ValueError):
            PCM(n_clusters=2, k=0)

    def test_knn_invalid_params(self):
        """Test KNN parameter validation."""
        # KNN doesn't validate n_neighbors in __init__
        # Just test that it can be created
        model = KNN(n_neighbors=5)
        assert model.n_neighbors == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
