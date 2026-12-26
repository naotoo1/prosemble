"""The maps train with their own distance and report another ``distance_fn``."""

import warnings

import numpy as np
import pytest

from prosemble import models
from prosemble.core.distance import (
    manhattan_distance_matrix, squared_euclidean_distance_matrix)

MAPS = {
    'KohonenSOM': dict(grid_height=2, grid_width=2),
    'HeskesSOM': dict(grid_height=2, grid_width=2),
    'NeuralGas': dict(n_prototypes=4),
    'GrowingNeuralGas': dict(max_nodes=5, insert_interval=20),
    'DKKohonenSOM': dict(grid_height=2, grid_width=2),
    'DKHeskesSOM': dict(grid_height=2, grid_width=2),
    'DKNeuralGas': dict(n_prototypes=4),
}


@pytest.fixture(scope='module')
def X():
    return np.random.default_rng(0).normal(size=(40, 3)).astype('float32')


def build(name, **settings):
    return getattr(models, name)(max_iter=3, **MAPS[name], **settings)


@pytest.mark.parametrize('name', MAPS)
def test_another_distance_is_reported_and_leaves_the_training_alone(name, X):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        default = build(name).fit(X)
        build(name, distance_fn=squared_euclidean_distance_matrix, strict_distance=True).fit(X)
    with pytest.warns(UserWarning, match='manhattan_distance_matrix is used only') as caught:
        other = build(name, distance_fn=manhattan_distance_matrix).fit(X)
    assert caught[0].filename == __file__
    np.testing.assert_array_equal(default.prototypes_, other.prototypes_)


@pytest.mark.parametrize('name', MAPS)
def test_strict_distance_refuses_another_distance(name, X):
    model = build(name, distance_fn=manhattan_distance_matrix, strict_distance=True)
    with pytest.raises(ValueError, match='strict_distance=False'):
        model.fit(X)


@pytest.mark.parametrize('name', MAPS)
def test_strict_distance_is_saved(name, X, tmp_path):
    cls = getattr(models, name)
    for strict in (True, False):
        build(name, strict_distance=strict).fit(X).save(str(tmp_path / 'm.npz'))
        assert cls.load(str(tmp_path / 'm.npz')).strict_distance is strict
