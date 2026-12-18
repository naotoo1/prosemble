"""Input that would give a wrong result without notice is refused."""

import importlib
import inspect
import pkgutil
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import prosemble.models
from prosemble.datasets import load_iris_jax
from prosemble.models import FCM, GLVQ, OCGLVQ, NeuralGas


@pytest.fixture(scope='module')
def iris():
    data = load_iris_jax()
    return np.asarray(data.input_data, dtype=np.float32), np.asarray(data.labels)


def with_nan(X, row=5, column=2, value=np.nan):
    X = X.copy()
    X[row, column] = value
    return X


# ---------------------------------------------------------------------------
# NaN and infinite values, in every model class
# ---------------------------------------------------------------------------

REQUIRED = {'n_clusters': 3, 'n_prototypes': 4, 'input_dim': 4, 'latent_dim': 2,
            'manifold': None}


def model_classes():
    found = {}
    for info in pkgutil.walk_packages(prosemble.models.__path__, 'prosemble.models.'):
        module = importlib.import_module(info.name)
        for name, value in list(vars(module).items()):
            if (inspect.isclass(value) and value.__module__ == module.__name__
                    and hasattr(value, 'fit') and hasattr(value, 'get_params')
                    and not name.startswith('_') and not inspect.isabstract(value)):
                found[name] = value
    return [found[name] for name in sorted(found)]


@pytest.mark.parametrize('cls', model_classes(), ids=lambda cls: cls.__name__)
def test_no_model_trains_on_data_with_a_nan(cls, iris):
    X, y = iris
    parameters = inspect.signature(cls.__init__).parameters
    given = {name: REQUIRED[name] for name, parameter in parameters.items()
             if name in REQUIRED and parameter.default is parameter.empty}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = cls(**given)
    arguments = (with_nan(X), y) if 'y' in inspect.signature(model.fit).parameters else (
        with_nan(X),)
    with pytest.raises(ValueError, match='X contains NaN or Inf values: 1 in total, '
                                         'the first at row 5, column 2'):
        model.fit(*arguments)


@pytest.mark.parametrize('method', ['predict', 'predict_proba'])
@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_a_fitted_classifier_does_not_answer_for_a_nan(iris, method, value):
    X, y = iris
    model = GLVQ(max_iter=5).fit(X, y)
    with pytest.raises(ValueError, match='the first at row 0, column 3'):
        getattr(model, method)(with_nan(X[:4], 0, 3, value))


@pytest.mark.parametrize('cls, settings', [(NeuralGas, {'n_prototypes': 3}),
                                           (FCM, {'n_clusters': 3})])
def test_a_fitted_clustering_does_not_answer_for_a_nan(iris, cls, settings):
    X, _ = iris
    model = cls(max_iter=5, **settings).fit(X)
    with pytest.raises(ValueError, match='X contains NaN or Inf values'):
        model.predict(with_nan(X[:4], 1, 0))


def test_validation_data_with_a_nan_are_refused(iris):
    X, y = iris
    with pytest.raises(ValueError, match='the X of validation_data contains NaN'):
        GLVQ(max_iter=5).fit(X, y, validation_data=(with_nan(X), y))


def test_the_check_leaves_usual_input_alone(iris):
    X, y = iris
    model = GLVQ(max_iter=5).fit(X, y)
    expected = np.asarray(model.predict(X[:6]))
    assert np.array_equal(np.asarray(model.predict(X[:6].tolist())), expected)
    assert np.array_equal(np.asarray(model.predict(jnp.asarray(X[:6]))), expected)
    # inside a compiled function the values are not known when the check runs
    assert np.array_equal(np.asarray(jax.jit(model.predict)(jnp.asarray(X[:6]))), expected)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_labels_that_are_not_whole_numbers_are_not_cut_off(iris):
    X, y = iris
    halves = y + 0.5 * (np.arange(len(y)) % 2)          # six different values
    with pytest.raises(ValueError, match='not whole numbers, such as 0.5'):
        GLVQ(max_iter=5).fit(X, halves)
    with pytest.raises(ValueError, match='not whole numbers'):
        GLVQ(max_iter=5).fit(X, y, validation_data=(X, halves))


def test_whole_numbers_stored_as_floats_are_labels(iris):
    X, y = iris
    as_float = GLVQ(max_iter=5).fit(X, y.astype(np.float64) * 10)
    as_int = GLVQ(max_iter=5).fit(X, y * 10)
    assert np.asarray(as_float.classes_).tolist() == [0, 10, 20]
    assert np.array_equal(np.asarray(as_float.prototypes_), np.asarray(as_int.prototypes_))


@pytest.mark.parametrize('labels, message', [
    (lambda y: y[:-8], 'X has 150 samples, y has 142 labels'),
    (lambda y: y[:, None], r'y must be one-dimensional.*got shape \(150, 1\)'),
    (lambda y: np.array(['a', 'b', 'c'])[y], 'y must hold integer class labels'),
    (lambda y: np.where(np.arange(150) == 3, np.nan, y), 'y contains NaN or Inf'),
    (lambda y: np.zeros_like(y), r'y holds one class only \(label 0\); GLVQ needs'),
], ids=['length', 'two-dimensional', 'text', 'nan', 'one-class'])
def test_unusable_labels_are_refused(iris, labels, message):
    X, y = iris
    with pytest.raises(ValueError, match=message):
        GLVQ(max_iter=5).fit(X, labels(y))


def test_a_one_class_model_is_trained_on_its_class_alone(iris):
    X, y = iris
    model = OCGLVQ(max_iter=5).fit(X[y == 0], y[y == 0])
    assert np.asarray(model.predict(X[:5])).shape == (5,)


# ---------------------------------------------------------------------------
# Sample weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('weights, message', [
    (lambda w: np.where(np.arange(150) < 10, -1.0, w), r'negative values \(10 of 150\)'),
    (lambda w: np.where(np.arange(150) == 3, np.nan, w), 'sample_weight contains NaN or Inf'),
    (lambda w: w[:100], r'sample_weight must have shape \(150,\)'),
    (lambda w: 0 * w, 'sample_weight is zero for every sample'),
], ids=['negative', 'nan', 'length', 'all-zero'])
def test_unusable_sample_weights_are_refused(iris, weights, message):
    X, y = iris
    with pytest.raises(ValueError, match=message):
        GLVQ(max_iter=5).fit(X, y, sample_weight=weights(np.ones(150)))
