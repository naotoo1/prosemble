"""Tests for prosemble.core.serialization — unified save/load."""

import functools
import json
import os
import tempfile

import pytest
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt

from prosemble.models import GLVQ, NeuralGas, FCM
from prosemble.core.distance import (
    lpnorm_distance_matrix, manhattan_distance_matrix, squared_euclidean_distance_matrix)


@pytest.fixture
def iris_data():
    """Small synthetic classification dataset."""
    np.random.seed(42)
    X = np.random.randn(30, 4).astype(np.float32)
    y = np.array([0]*10 + [1]*10 + [2]*10)
    return jnp.array(X), jnp.array(y)


@pytest.fixture
def cluster_data():
    """Small synthetic clustering dataset."""
    np.random.seed(42)
    X = np.random.randn(30, 4).astype(np.float32)
    return jnp.array(X)


class TestSupervisedSaveLoad:

    def test_glvq_roundtrip(self, iris_data, tmp_path):
        X, y = iris_data
        model = GLVQ(n_prototypes_per_class=1, max_iter=3, random_seed=42)
        model.fit(X, y)
        preds_before = model.predict(X)

        path = str(tmp_path / "glvq.npz")
        model.save(path)

        loaded = GLVQ.load(path)
        preds_after = loaded.predict(X)

        npt.assert_array_equal(preds_before, preds_after)
        npt.assert_array_almost_equal(
            np.asarray(model.prototypes_),
            np.asarray(loaded.prototypes_),
        )

    def test_metadata_preserved(self, iris_data, tmp_path):
        X, y = iris_data
        model = GLVQ(n_prototypes_per_class=1, max_iter=3, random_seed=42)
        model.fit(X, y)

        path = str(tmp_path / "glvq_meta.npz")
        model.save(path)
        loaded = GLVQ.load(path)

        assert loaded.n_iter_ is not None
        assert loaded.loss_ is not None
        assert loaded.n_classes_ == model.n_classes_

    def test_quantized_save(self, iris_data, tmp_path):
        X, y = iris_data
        model = GLVQ(n_prototypes_per_class=1, max_iter=3, random_seed=42)
        model.fit(X, y)

        path = str(tmp_path / "glvq_q.npz")
        model.save(path, quantize='float16')

        # Model in memory should be unchanged
        assert model.prototypes_.dtype == jnp.float32

        loaded = GLVQ.load(path)
        assert loaded._quantized_dtype == 'float16'


class TestUnsupervisedSaveLoad:

    def test_neural_gas_roundtrip(self, cluster_data, tmp_path):
        X = cluster_data
        model = NeuralGas(n_prototypes=3, max_iter=3, random_seed=42)
        model.fit(X)
        preds_before = model.predict(X)

        path = str(tmp_path / "ng.npz")
        model.save(path)

        loaded = NeuralGas.load(path)
        preds_after = loaded.predict(X)

        npt.assert_array_equal(preds_before, preds_after)

    def test_metadata_preserved(self, cluster_data, tmp_path):
        X = cluster_data
        model = NeuralGas(n_prototypes=3, max_iter=3, random_seed=42)
        model.fit(X)

        path = str(tmp_path / "ng_meta.npz")
        model.save(path)
        loaded = NeuralGas.load(path)

        assert loaded.n_iter_ is not None
        assert loaded.loss_ is not None


class TestFuzzySaveLoad:

    def test_fcm_roundtrip(self, cluster_data, tmp_path):
        X = cluster_data
        model = FCM(n_clusters=3, max_iter=10, random_seed=42)
        model.fit(X)
        preds_before = model.predict(X)

        path = str(tmp_path / "fcm.npz")
        model.save(path)

        loaded = FCM.load(path)
        preds_after = loaded.predict(X)

        npt.assert_array_equal(preds_before, preds_after)

    def test_metadata_preserved(self, cluster_data, tmp_path):
        X = cluster_data
        model = FCM(n_clusters=3, max_iter=10, random_seed=42)
        model.fit(X)

        path = str(tmp_path / "fcm_meta.npz")
        model.save(path)
        loaded = FCM.load(path)

        assert loaded.n_iter_ is not None
        assert loaded.objective_ is not None


class TestSchemaVersion:

    def test_schema_version_in_metadata(self, iris_data, tmp_path):
        import json
        X, y = iris_data
        model = GLVQ(n_prototypes_per_class=1, max_iter=3, random_seed=42)
        model.fit(X, y)

        path = str(tmp_path / "versioned.npz")
        model.save(path)

        data = np.load(path, allow_pickle=False)
        metadata = json.loads(str(data['__metadata__']))
        assert metadata['schema_version'] == 1


class TestRegistryLoad:

    def test_load_unknown_class_raises(self, tmp_path):
        """Load should raise for unknown model class."""
        import json
        path = str(tmp_path / "bad.npz")
        np.savez_compressed(
            path,
            __metadata__=np.array(json.dumps({
                'class_name': 'NonExistentModel',
                'module': 'fake',
                'hyperparams': {},
                'fitted_array_names': [],
                'quantized_dtype': None,
            })),
        )
        with pytest.raises(ValueError, match="Unknown model class"):
            GLVQ.load(path)


# ---------------------------------------------------------------------------
# The distance a model was trained with comes back with it
# ---------------------------------------------------------------------------

def _wine_like():
    """Features on very different scales, so that the distance matters."""
    rng = np.random.default_rng(0)
    y = np.arange(120) % 3
    X = rng.normal(size=(120, 5)) * np.array([1.0, 4.0, 0.2, 2.0, 8.0]) + y[:, None]
    return X.astype(np.float32), y


def _module_level_distance(X, Y, scale=1.0):
    return scale * manhattan_distance_matrix(X, Y)


class TestSavedDistance:

    @pytest.mark.parametrize('distance', [
        manhattan_distance_matrix,
        functools.partial(lpnorm_distance_matrix, p=1),
    ], ids=['function', 'partial'])
    def test_classifier_predicts_the_same_after_load(self, tmp_path, distance):
        X, y = _wine_like()
        model = GLVQ(max_iter=20, distance_fn=distance).fit(X, y)
        expected = np.asarray(model.predict(X))
        path = str(tmp_path / 'model.npz')
        model.save(path)
        assert np.array_equal(np.asarray(GLVQ.load(path).predict(X)), expected)

    def test_the_distance_decides_the_predictions(self, tmp_path):
        # what 2.5.0 did on load: the same prototypes with the default distance
        X, y = _wine_like()
        model = GLVQ(max_iter=20, distance_fn=manhattan_distance_matrix).fit(X, y)
        path = str(tmp_path / 'model.npz')
        model.save(path)
        other = GLVQ.load(path, distance_fn=squared_euclidean_distance_matrix)
        assert not np.array_equal(np.asarray(other.predict(X)), np.asarray(model.predict(X)))

    @pytest.mark.parametrize('cls, settings', [(NeuralGas, {'n_prototypes': 4}),
                                               (FCM, {'n_clusters': 3})])
    def test_clustering_keeps_its_distance(self, tmp_path, cls, settings):
        X, _ = _wine_like()
        model = cls(max_iter=10, distance_fn=manhattan_distance_matrix, **settings).fit(X)
        model.save(str(tmp_path / 'model.npz'))
        loaded = cls.load(str(tmp_path / 'model.npz'))
        assert loaded.distance_fn is manhattan_distance_matrix
        assert np.array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))

    @pytest.mark.parametrize('distance', [
        _module_level_distance,
        functools.partial(_module_level_distance, scale=0.5),
        lambda A, B: manhattan_distance_matrix(A, B),
    ], ids=['own-function', 'partial-of-own-function', 'lambda'])
    def test_a_function_of_the_user_must_be_given_again(self, tmp_path, distance):
        X, y = _wine_like()
        model = GLVQ(max_iter=20, distance_fn=distance).fit(X, y)
        path = str(tmp_path / 'model.npz')
        with pytest.warns(UserWarning, match=r'GLVQ.load\(path, distance_fn=...\)'):
            model.save(path)
        with pytest.raises(ValueError, match=r'not in the file. Give it to load'):
            GLVQ.load(path)
        loaded = GLVQ.load(path, distance_fn=distance)
        assert np.array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))

    @pytest.mark.parametrize('reference', [
        {'module': 'os', 'name': 'system'},
        {'module': 'prosemble.core.serialization', 'name': 'importlib'},
        {'module': 'prosemble.core.distance', 'name': 'jnp.linalg.norm'},
        {'module': 'prosemble.core.distance', 'name': 'jnp'},
    ], ids=['other-module', 'module-outside-the-list', 'dotted-name', 'imported-name'])
    def test_a_file_cannot_name_code_outside_the_distances(self, tmp_path, reference):
        # a model file from somebody else must not decide what Python imports
        X, y = _wine_like()
        model = GLVQ(max_iter=5, distance_fn=manhattan_distance_matrix).fit(X, y)
        path = str(tmp_path / 'model.npz')
        model.save(path)
        with np.load(path, allow_pickle=False) as stored:
            content = {name: stored[name] for name in stored.files}
        metadata = json.loads(str(content['__metadata__']))
        metadata['functions'] = {'distance_fn': reference}
        content['__metadata__'] = np.array(json.dumps(metadata))
        np.savez_compressed(path, **content)
        with pytest.raises(ValueError, match='so it is not imported'):
            GLVQ.load(path)

    def test_a_file_of_an_earlier_version_can_be_given_its_distance(self, tmp_path):
        X, y = _wine_like()
        model = GLVQ(max_iter=20, distance_fn=manhattan_distance_matrix).fit(X, y)
        path = str(tmp_path / 'model.npz')
        model.save(path)
        with np.load(path, allow_pickle=False) as stored:          # as 2.5.0 wrote it
            content = {name: stored[name] for name in stored.files}
        metadata = json.loads(str(content['__metadata__']))
        del metadata['functions']
        content['__metadata__'] = np.array(json.dumps(metadata))
        np.savez_compressed(path, **content)

        loaded = GLVQ.load(path, distance_fn=manhattan_distance_matrix)
        assert np.array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))
        with pytest.raises(ValueError, match=r"load\(\) takes \['distance_fn', 'similarity_fn', 'transfer_fn'\]"):
            GLVQ.load(path, distance=manhattan_distance_matrix)
