"""A fitted model that is fitted again trains like a new one.

The training loops are compiled once per model object. Whatever they read
from the object while they are traced becomes a constant of the compiled
function, so settings and data-dependent values of the first fit could
silently be used in the next one.
"""

import inspect

import jax
import numpy as np
import pytest

import prosemble.models as models
from prosemble.core.manifolds import SO
from prosemble.models.base import FuzzyClusteringBase, _DISPLAY_SETTINGS
from prosemble.models.prototype_base import SupervisedPrototypeModel


def _classes_of(base):
    return sorted(
        (c for _, c in inspect.getmembers(models, inspect.isclass)
         if issubclass(c, base) and not inspect.isabstract(c)
         and c is not base and not c.__name__.startswith('_')),
        key=lambda c: c.__name__)


CLUSTERING = _classes_of(FuzzyClusteringBase)
# LVQ1, LVQ21 and MedianLVQ train with their own update rule
SUPERVISED = [c for c in _classes_of(SupervisedPrototypeModel)
              if c.__name__ not in ('LVQ1', 'LVQ21', 'MedianLVQ')]

CHANGED = {'fuzzifier': 1.4, 'eta': 3.0, 'tipifier': 3.0, 'k': 2.5, 'a': 3.0,
           'b': 3.0, 'sigma': 2.5, 'max_iter': 2, 'epsilon': 1e-1}


@pytest.fixture(scope='module')
def blobs():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0, 0], [3, 0, 1], [0, 3, -1]])
    return np.concatenate(
        [c + rng.normal(size=(20, 3)) for c in centres]).astype(np.float32)


@pytest.mark.parametrize('cls', CLUSTERING, ids=lambda c: c.__name__)
def test_clustering_uses_the_changed_setting(cls, blobs):
    settings = [n for n in CHANGED if n in cls._constructor_parameters()]
    assert 'max_iter' in settings and 'epsilon' in settings
    reused = cls(n_clusters=3, max_iter=15).fit(blobs)
    first = np.asarray(reused.centroids_)
    for name in settings:
        reused.set_params(**{name: CHANGED[name]})
    reused.fit(blobs)
    fresh = cls(n_clusters=3, **{n: CHANGED[n] for n in settings}).fit(blobs)
    np.testing.assert_array_equal(reused.centroids_, fresh.centroids_)
    np.testing.assert_array_equal(reused.predict(blobs), fresh.predict(blobs))
    assert int(reused.n_iter_) == int(fresh.n_iter_)
    assert not np.allclose(first, fresh.centroids_)


@pytest.mark.parametrize('cls', CLUSTERING, ids=lambda c: c.__name__)
def test_every_setting_is_part_of_the_key(cls):
    """A setting missing from the key would be ignored after a first fit."""
    names = set(cls._constructor_parameters()) - _DISPLAY_SETTINGS
    model = cls(n_clusters=3)
    before = model._settings_key()
    hash(before)
    for name in names:
        saved = getattr(model, name)
        setattr(model, name, object())
        assert model._settings_key() != before, name
        setattr(model, name, saved)
    assert model._settings_key() == before


def _data(cls):
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2], 10)
    if 'manifold' in cls._constructor_parameters():
        t = rng.uniform(-0.5, 0.5, size=30) + y
        X = np.stack([np.cos(t), -np.sin(t), np.sin(t), np.cos(t)], axis=1)
        return X.astype(np.float32), y, {'manifold': SO(2)}
    X = rng.normal(size=(30, 16)) + y[:, None]
    return X.astype(np.float32), y, {}


class _Traced(Exception):
    """Raised in place of the compiled training."""


@pytest.mark.parametrize('cls', SUPERVISED, ids=lambda c: c.__name__)
def test_values_of_a_fit_are_part_of_the_key(cls):
    """Every value set in ``fit`` that the compiled loop reads is in its key,
    unless the loop is compiled in every fit."""
    X, y, settings = _data(cls)
    accepted = cls._constructor_parameters()
    if 'prototype_prior' in accepted:
        settings['prototype_prior'] = True
    if 'use_scan' in accepted:
        settings['use_scan'] = True
    if 'target_label' in accepted:
        y = (y == 1).astype(int)
    if 'input_shape' in accepted:
        settings['input_shape'] = (4, 4, 1)

    read = set()

    class Watched(cls):
        watching = False

        def __getattribute__(self, name):
            if type(self).watching and name in object.__getattribute__(self, '__dict__'):
                read.add(name)
            return super().__getattribute__(name)

        def _fit_scan(self, *args):
            if not self._compile_every_fit:
                type(self).watching = True
                try:
                    jax.eval_shape(self._scan_epochs, *args)
                finally:
                    type(self).watching = False
            raise _Traced

    model = Watched(**settings)
    constructed = dict(vars(model))
    with pytest.raises(_Traced):
        model.fit(X, y)
    # the optimizer is built from the settings and the number of epochs
    allowed = {'_active_optimizer', *cls._fit_constant_names}
    set_in_fit = {name for name in read - allowed
                  if name not in constructed or constructed[name] is not vars(model)[name]}
    assert not set_in_fit


def _refit_and_new(cls, first, second, **settings):
    refitted = cls(**settings).fit(*first).fit(*second)
    return refitted, cls(**settings).fit(*second)


@pytest.mark.parametrize('cls', [models.OCGLVQ, models.OCGLVQ_NG, models.SVQOCC],
                         ids=lambda c: c.__name__)
def test_target_label_of_the_second_fit_is_used(cls):
    """Without ``target_label`` the largest class is the target."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(size=(40, 2)), 4 + rng.normal(size=(20, 2))])
    y = np.repeat([0, 1], [40, 20])
    refitted, new = _refit_and_new(cls, (X, y), (X, 1 - y), n_prototypes=2, max_iter=30)
    np.testing.assert_array_equal(refitted.prototypes_, new.prototypes_)
    np.testing.assert_array_equal(refitted.predict(X), new.predict(X))
    assert np.mean(np.asarray(refitted.predict(X)) == 1 - y) > 0.8


@pytest.mark.parametrize('cls', [models.OCDKRSLVQ, models.OCWRSLVQ],
                         ids=lambda c: c.__name__)
def test_reference_of_the_second_fit_is_used(cls):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(40, 3))
    refitted, new = _refit_and_new(cls, (A,), (20 + 5 * A[::-1],), max_iter=30)
    np.testing.assert_array_equal(refitted.prototypes_, new.prototypes_)
    np.testing.assert_array_equal(refitted.bias_, new.bias_)


def test_prior_of_the_second_fit_is_used():
    X, y, settings = _data(models.RiemannianRSLVQ)
    order = np.random.default_rng(3).permutation(len(y))
    refitted, new = _refit_and_new(
        models.RiemannianRSLVQ, (X, y), (X, y[order]), max_iter=10,
        prototype_prior=True, use_scan=True, **settings)
    np.testing.assert_array_equal(refitted.prototypes_, new.prototypes_)


def test_refit_on_data_of_the_same_shape_is_not_compiled_again():
    """Only a changed constant costs a new compilation."""
    X, y, _ = _data(models.GLVQ)
    model = models.GLVQ(max_iter=3).fit(X, y)
    constants = model._fit_constants()
    model.fit(X[::-1], y[::-1])
    assert model._fit_constants() == constants


def test_bgpc_predicts_with_the_last_fit():
    rng = np.random.default_rng(0)
    first = rng.normal(size=(40, 2)).astype('float32')
    second = (first * 4 + 10).astype('float32')
    model = models.BGPC(n_clusters=2, random_state=0, beta_final=0.05)
    model.fit(first)
    for answer in (model.predict, model.predict_proba, model.get_typicality):
        answer(second)
    model.fit(second)
    fresh = models.BGPC(n_clusters=2, random_state=0, beta_final=0.05)
    fresh.fit(second)
    for name in ('predict', 'predict_proba', 'get_typicality'):
        np.testing.assert_array_equal(
            getattr(model, name)(second), getattr(fresh, name)(second))
    model.max_iter = 1
    assert model.fit(second).n_iter_ == 1


@pytest.mark.parametrize('name', ['PCM', 'PFCM'])
def test_a_random_start_is_repeated(name):
    X = np.random.default_rng(0).normal(size=(60, 3)).astype('float32')
    model = getattr(models, name)(
        n_clusters=3, random_seed=0, init_method='random', max_iter=3)
    first = np.asarray(model.fit(X).centroids_)
    np.testing.assert_array_equal(model.fit(X).centroids_, first)


def test_sng_trains_with_its_distance():
    """With one prototype per class SNG has the cost of GLVQ, for any
    distance."""
    from prosemble.core.distance import manhattan_distance_matrix
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(c, 1.0, size=(30, 2)) for c in (-1.0, 1.0)]).astype('float32')
    y = np.repeat([0, 1], 30)
    start = {}
    for name in ('GLVQ', 'SNG'):
        for distance in (None, manhattan_distance_matrix):
            model = getattr(models, name)(
                n_prototypes_per_class=1, max_iter=2, random_seed=0,
                distance_fn=distance)
            model.fit(X, y)
            start[name, distance is None] = float(model.loss_history_[0])
    assert start['SNG', False] == pytest.approx(start['GLVQ', False], abs=1e-6)
    assert start['SNG', True] == pytest.approx(start['GLVQ', True], abs=1e-6)
    assert abs(start['SNG', False] - start['SNG', True]) > 1e-2
