"""Models with equal settings share a compiled training loop, others never do."""

import functools
import gc
import inspect
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from prosemble import models
from prosemble.core import compiled
from prosemble.core.activations import sigmoid_beta
from prosemble.core.compiled import compiled_call
from prosemble.core.distance import squared_euclidean_distance_matrix
from prosemble.models import BGPC, FCM, GLVQ, LVQMLN, NPC, OCGLVQ, RSLVQ, SOM, DKKohonenSOM
from prosemble.models.base import FuzzyClusteringBase
from prosemble.models.prototype_base import SupervisedPrototypeModel, UnsupervisedPrototypeModel

rng = np.random.default_rng(1)
y = np.repeat([0, 1, 2], 10)
X = (rng.normal(size=(30, 16)) + y[:, None]).astype(np.float32)
circle = rng.uniform(-0.5, 0.5, size=30) + y
ROTATIONS = np.stack([np.cos(circle), -np.sin(circle), np.sin(circle), np.cos(circle)],
                     axis=1).astype(np.float32)

BASES = (SupervisedPrototypeModel, UnsupervisedPrototypeModel, FuzzyClusteringBase)
# These have no compiled loop, or one that is compiled in every fit
NOT_SHARED = {'LVQ1', 'LVQ21', 'MedianLVQ', 'GrowingNeuralGas', 'RiemannianNeuralGas',
              'OCDKRSLVQ', 'OCWRSLVQ', 'OCRiemannianRSLVQ'}
SHARED = [c for name, c in inspect.getmembers(models, inspect.isclass)
          if issubclass(c, BASES) and not inspect.isabstract(c) and c not in BASES
          and not name.startswith('_') and name not in NOT_SHARED]


@pytest.fixture(autouse=True)
def nothing_kept(monkeypatch):
    for name in ('_functions', '_refused'):
        monkeypatch.setattr(compiled, name, type(compiled._functions)())


def _fit(cls, **settings):
    accepted = cls._constructor_parameters() if hasattr(cls, '_constructor_parameters') \
        else inspect.signature(cls).parameters
    data, labels = X, y
    settings = {'max_iter': 2, **settings}
    if 'manifold' in accepted:
        from prosemble.core.manifolds import SO
        data = ROTATIONS
        settings.setdefault('manifold', SO(2))
        if 'use_scan' in accepted:
            settings.setdefault('use_scan', True)
    if 'input_shape' in accepted:
        settings.setdefault('input_shape', (4, 4, 1))
    if 'n_clusters' in accepted:
        settings.setdefault('n_clusters', 3)
    elif 'grid_height' in accepted:
        settings = {'grid_height': 2, 'grid_width': 2, **settings}
    elif accepted.get('n_prototypes') is inspect.Parameter.empty:
        settings.setdefault('n_prototypes', 4)
    if 'target_label' in accepted:
        labels = (y == 1).astype(int)
    model = cls(**settings)
    return model.fit(data) if 'n_clusters' in accepted or \
        isinstance(model, UnsupervisedPrototypeModel) else model.fit(data, labels)


def _results(model):
    return [np.asarray(value) for name, value in sorted(vars(model).items())
            if name.endswith('_') and isinstance(value, jax.Array)]


def _assert_same(a, b):
    a, b = _results(a), _results(b)
    assert len(a) == len(b) > 0
    for one, other in zip(a, b):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize('cls', SHARED, ids=lambda c: c.__name__)
def test_a_second_model_uses_the_compiled_functions_of_the_first(cls):
    first = _fit(cls)
    kept = set(compiled._functions)
    assert kept
    second = _fit(cls)
    assert set(compiled._functions) == kept
    _assert_same(first, second)


@pytest.mark.parametrize('cls, settings', [
    (GLVQ, [{'margin': 0.0}, {'margin': 0.4}]),
    (GLVQ, [{'beta': beta, 'transfer_fn': sigmoid_beta} for beta in (1.0, 8.0)]),
    (GLVQ, [{'lr': 0.01}, {'lr': 0.1}]),
    (GLVQ, [{'max_iter': 2}, {'max_iter': 5}]),
    (GLVQ, [{'optimizer': optax.sgd(0.01)}, {'optimizer': optax.sgd(0.1)}]),
    (GLVQ, [{'lr_scheduler': 'exponential_decay', 'lr_scheduler_kwargs': {'decay_rate': rate}}
            for rate in (0.9, 0.1)]),
    (RSLVQ, [{'sigma': 0.5}, {'sigma': 2.0}]),
    (LVQMLN, [{'hidden_sizes': [4]}, {'hidden_sizes': [5]}]),
    (OCGLVQ, [{'target_label': 0}, {'target_label': 1}]),
    (FCM, [{'fuzzifier': 2.0}, {'fuzzifier': 1.5}]),
    (BGPC, [{'beta_init': 20.0, 'beta_final': 10.0, 'alpha_init': alpha}
            for alpha in (1.0, 0.5)]),
    (DKKohonenSOM, [{'kernel_sigma': 1.0}, {'kernel_sigma': 5.0}]),
], ids=lambda value: value.__name__ if inspect.isclass(value) else str(list(value[0])[-1]))
def test_a_setting_that_differs_is_not_shared(cls, settings):
    """The model fitted second gives what it gives when it is fitted alone."""
    settings = [{'max_iter': 5, **one} for one in settings]
    together = [_fit(cls, **one) for one in settings]
    alone = []
    for one in settings:
        compiled._functions.clear()
        alone.append(_fit(cls, **one))
    for a, b in zip(together, alone):
        _assert_same(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(*map(_results, alone)))


def test_an_attribute_set_on_a_fitted_model_is_used():
    changed = _fit(GLVQ, max_iter=5)
    changed.margin = 0.4
    _assert_same(changed.fit(X, y), _fit(GLVQ, max_iter=5, margin=0.4))


def test_functions_of_the_user_are_not_shared():
    """What they read cannot be compared."""
    scale = [1.0]

    def distance(A, B):
        return scale[0] * jnp.sum((A[:, None] - B[None]) ** 2, axis=2)

    _fit(GLVQ, distance_fn=distance)
    scale[0] = 0.1
    changed = _fit(GLVQ, distance_fn=distance)
    compiled._functions.clear()
    _assert_same(changed, _fit(GLVQ, distance_fn=distance))

    class Mine(GLVQ):
        pass

    # ``wraps`` gives a function the name and the module of a library function
    named_like_ours = functools.wraps(squared_euclidean_distance_matrix)(distance)
    for model in (Mine(), GLVQ(distance_fn=named_like_ours), GLVQ(distance_fn=jax.jit(distance)),
                  GLVQ(distance_fn=functools.partial(distance)),
                  GLVQ(optimizer=optax.sgd(lambda step: scale[0]))):
        assert compiled._shared_key(model) is None
    assert compiled._shared_key(GLVQ(distance_fn=squared_euclidean_distance_matrix)) is not None


def test_only_what_is_visible_in_python_is_compared():
    """A sharding, for example, holds its mesh in C++ and looks empty."""
    sharding = NamedSharding(Mesh(np.array(jax.devices()[:1]), ('x',)), PartitionSpec('x'))
    for value in (sharding, jax.devices()[0], np.random.default_rng(0), object(), {1, 2}):
        model = GLVQ()
        model.setting = value
        assert compiled._shared_key(model) is None


def test_a_method_replaced_at_run_time_is_used(monkeypatch):
    before = _fit(GLVQ)
    original = GLVQ._compute_loss
    monkeypatch.setattr(GLVQ, '_compute_loss',
                        lambda self, *args, **kwargs: 2 * original(self, *args, **kwargs))
    after = _fit(GLVQ)
    np.testing.assert_allclose(after.loss_history_[0], 2 * before.loss_history_[0], rtol=1e-5)


class _Model:
    """A class that counts as one of the library."""
    __module__ = 'prosemble.models.example'

    def __init__(self, factor, result):
        self.factor, self.result_ = factor, result

    def uses_the_setting(self, x):
        return self.factor * x

    def uses_a_result(self, x):
        return self.result_ * x

    def uses_the_dictionary(self, x):
        return vars(self).get('result_', 0) * x


def test_a_function_that_reads_a_result_is_compiled_for_its_model():
    a, b = _Model(2.0, 3.0), _Model(2.0, 5.0)
    for method, expected in ((_Model.uses_the_setting, (2, 2)), (_Model.uses_a_result, (3, 5)),
                             (_Model.uses_the_dictionary, (3, 5))):
        assert tuple(float(compiled_call(method, model, None, tuple, (1.0,)))
                     for model in (a, b)) == expected


def test_the_number_of_kept_functions_is_bounded(monkeypatch):
    monkeypatch.setattr(compiled, 'MAX_KEPT', 2)
    first = _fit(GLVQ, margin=0.0)
    for margin in (0.1, 0.2, 0.3):
        _fit(GLVQ, margin=margin)
    assert len(compiled._functions) == 2
    _assert_same(first, _fit(GLVQ, margin=0.0))


@pytest.mark.parametrize('cls', [GLVQ, FCM])
def test_a_compiled_function_does_not_keep_the_model(cls):
    model = weakref.ref(_fit(cls))
    gc.collect()
    assert model() is None


def test_compiled_functions_can_be_released():
    before = _fit(GLVQ)
    jax.clear_caches()
    _assert_same(before, _fit(GLVQ))


@pytest.mark.parametrize('cls, settings', [
    (SOM, {'grid_size': 3, 'max_iter': 2}), (NPC, {'n_classes': 3})])
def test_methods_that_read_no_setting_are_compiled_once(cls, settings):
    method = getattr(cls, '_training_step' if cls is SOM else '_predict_labels')
    model = cls(**settings)
    fit = (lambda m: m.fit(X)) if cls is SOM else (lambda m: m.fit(X, y))
    fit(model)
    compiled_before = method._cache_size()
    fit(cls(**settings))
    assert method._cache_size() == compiled_before > 0
