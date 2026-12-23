"""Callbacks, patience and restore_best of the topology models, the export of
RiemannianNeuralGas and the NaN check of the models outside the common bases."""

import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.callbacks import Callback
from prosemble.core.manifolds import SPD, HyperbolicPoincare
from prosemble.models import (
    BGPC, KIPCM, KIPCM2, KNN, NPC, SOM, DKHeskesSOM, DKKohonenSOM, DKNeuralGas,
    GrowingNeuralGas, HeskesSOM, KohonenSOM, NeuralGas, OCAlignmentDensity,
    RiemannianNeuralGas)


@pytest.fixture(scope='module')
def X():
    return np.random.default_rng(0).normal(size=(60, 2)).astype(np.float32)


@pytest.fixture(scope='module')
def spd():
    A = np.random.default_rng(0).normal(size=(30, 3, 3))
    return (A @ A.transpose(0, 2, 1) + 3 * np.eye(3)).astype(np.float32)


class Recorder(Callback):
    def __init__(self):
        self.starts, self.ends, self.epochs = 0, [], []

    def on_fit_start(self, model, X):
        self.starts += 1

    def on_iteration_end(self, model, info):
        self.epochs.append(info)

    def on_fit_end(self, model, info):
        self.ends.append(info)


# epsilon=0 switches the convergence test off, so every model runs max_iter epochs
TOPOLOGY = {
    'NeuralGas': lambda **kw: NeuralGas(4, epsilon=0, **kw),
    'DKNeuralGas': lambda **kw: DKNeuralGas(4, epsilon=0, **kw),
    'GrowingNeuralGas': lambda **kw: GrowingNeuralGas(
        max_nodes=10, insert_interval=30, epsilon=0, **kw),
    'KohonenSOM': lambda **kw: KohonenSOM(2, 2, epsilon=0, **kw),
    'HeskesSOM': lambda **kw: HeskesSOM(2, 2, epsilon=0, **kw),
    'DKKohonenSOM': lambda **kw: DKKohonenSOM(2, 2, epsilon=0, **kw),
    'DKHeskesSOM': lambda **kw: DKHeskesSOM(2, 2, epsilon=0, **kw),
    'RiemannianNeuralGas': lambda **kw: RiemannianNeuralGas(SPD(3), 3, epsilon=0, **kw),
}


def data_for(name, X, spd):
    return spd if name == 'RiemannianNeuralGas' else X


@pytest.mark.parametrize('name', TOPOLOGY)
def test_callbacks_are_called_once_per_epoch(name, X, spd):
    recorder = Recorder()
    model = TOPOLOGY[name](max_iter=6, callbacks=[recorder]).fit(data_for(name, X, spd))
    assert model.n_iter_ == 6
    assert recorder.starts == 1 and len(recorder.ends) == 1
    assert [info['iteration'] for info in recorder.epochs] == list(range(6))
    np.testing.assert_allclose([info['loss'] for info in recorder.epochs],
                               np.asarray(model.loss_history_), rtol=1e-6)
    assert all(info['max_iter'] == 6 for info in recorder.epochs)
    np.testing.assert_array_equal(recorder.ends[0]['prototypes'], model.prototypes_)
    # after the last epoch the callbacks see the prototypes the model ends with
    np.testing.assert_array_equal(recorder.epochs[-1]['prototypes'], model.prototypes_)


@pytest.mark.parametrize('name', TOPOLOGY)
def test_a_callback_does_not_change_training(name, X, spd):
    data = data_for(name, X, spd)
    # the callback makes the default (scan) settings take the Python loop
    plain = TOPOLOGY[name](max_iter=6, use_scan=False).fit(data) \
        if name not in ('GrowingNeuralGas', 'RiemannianNeuralGas') \
        else TOPOLOGY[name](max_iter=6).fit(data)
    watched = TOPOLOGY[name](max_iter=6, callbacks=[Callback()]).fit(data)
    np.testing.assert_array_equal(watched.prototypes_, plain.prototypes_)
    np.testing.assert_array_equal(watched.loss_history_, plain.loss_history_)


def stopping_epoch(history, patience):
    """Number of epochs after which ``patience`` stops, or None."""
    for t in range(patience, len(history)):
        if min(history[t - patience + 1:t + 1]) >= min(history[:t - patience + 1]):
            return t + 1
    return None


PATIENCE = {
    'NeuralGas': (lambda **kw: NeuralGas(4, use_scan=False, epsilon=0, **kw), 60, 2),
    'GrowingNeuralGas': (lambda **kw: GrowingNeuralGas(
        max_nodes=10, insert_interval=30, epsilon=0, **kw), 40, 2),
    'RiemannianNeuralGas': (lambda **kw: RiemannianNeuralGas(
        SPD(3), 3, epsilon=0, **kw), 30, 1),
}


@pytest.mark.parametrize('name', PATIENCE)
def test_patience_stops_training(name, X, spd):
    make, max_iter, patience = PATIENCE[name]
    data = data_for(name, X, spd)
    full = np.asarray(make(max_iter=max_iter).fit(data).loss_history_)
    expected = stopping_epoch(list(full), patience)
    assert expected is not None and expected < max_iter
    model = make(max_iter=max_iter, patience=patience).fit(data)
    assert model.n_iter_ == expected
    np.testing.assert_array_equal(model.loss_history_, full[:expected])


@pytest.mark.parametrize('name', PATIENCE)
def test_restore_best_returns_the_prototypes_of_the_lowest_loss(name, X, spd):
    make, max_iter, _ = PATIENCE[name]
    recorder = Recorder()
    model = make(max_iter=max_iter, restore_best=True,
                 callbacks=[recorder]).fit(data_for(name, X, spd))
    history = np.asarray(model.loss_history_)
    best = int(np.argmin(history))
    assert model.best_loss_ == pytest.approx(float(history[best]), rel=1e-6)
    if name == 'GrowingNeuralGas':
        # its loss is the error made while the epoch ran: the network after it
        assert best < len(history) - 1
        expected = recorder.epochs[best]['prototypes']
    else:
        # the energy of an epoch is that of the prototypes it starts from
        assert best > 0
        expected = recorder.epochs[best - 1]['prototypes']
    np.testing.assert_array_equal(model.prototypes_, expected)
    if name == 'GrowingNeuralGas':
        assert model.edges_.shape == (len(expected), len(expected))
    np.testing.assert_array_equal(recorder.ends[0]['prototypes'], model.prototypes_)


def test_kohonen_restore_best_pairs_prototypes_with_their_loss(X):
    model = KohonenSOM(2, 2, max_iter=30, epsilon=0, lr_init=0.9,
                       restore_best=True).fit(X)
    distances = ((X[:, None, :] - np.asarray(model.prototypes_)[None]) ** 2).sum(-1)
    assert distances.min(axis=1).mean() == pytest.approx(model.best_loss_, rel=1e-5)


@pytest.mark.parametrize('cls', [KIPCM, KIPCM2])
def test_kipcm_patience_stops_a_phase(cls, X):
    # with two clusters the objective stops falling long before the centroids
    # settle; with three KIPCM lowers it until the end
    full = cls(n_clusters=2, max_iter=50).fit(X)
    stopped = cls(n_clusters=2, max_iter=50, patience=3).fit(X)
    assert len(stopped.objective_history_) < len(full.objective_history_)


def test_kipcm2_restore_best(X):
    full = KIPCM2(n_clusters=3, max_iter=50).fit(X)
    model = KIPCM2(n_clusters=3, max_iter=50, restore_best=True).fit(X)
    history = np.asarray(model.objective_history_)
    assert model.best_loss_ == pytest.approx(float(history.min()))
    assert model.objective_ == model.best_loss_
    assert model.best_loss_ < full.objective_


def ball_points():
    """Points in the whole Poincare disc, where the Euclidean nearest
    prototype is often not the geodesic one."""
    rng = np.random.default_rng(0)
    angle, radius = rng.uniform(0, 2 * np.pi, 80), rng.uniform(0, 0.95, 80)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1).astype(np.float32)


@pytest.mark.parametrize('manifold, data', [
    (SPD(3), 'spd'),
    (HyperbolicPoincare(2), 'ball'),
])
def test_riemannian_neural_gas_export_predict(manifold, data, spd):
    points = spd if data == 'spd' else ball_points()
    model = RiemannianNeuralGas(manifold, 6, max_iter=5).fit(points)
    exported = model.export_predict(batch_size=len(points))
    np.testing.assert_array_equal(np.asarray(exported.call(jnp.asarray(points))),
                                  np.asarray(model.predict(points)))


def with_nan(X):
    X = np.array(X, copy=True)
    X[3, 1] = np.nan
    return X


@pytest.fixture(scope='module')
def series():
    t = np.linspace(0, 1, 12)
    rng = np.random.default_rng(0)
    return np.array([np.sin(6 * t + rng.uniform(0, 0.5)) + 0.1 * rng.normal(size=12)
                     for _ in range(8)], dtype=np.float32)


FIT = {
    'KNN': lambda X, y: KNN(n_neighbors=3).fit(X, y),
    'NPC': lambda X, y: NPC(n_classes=2).fit(X, y),
    'SOM': lambda X, y: SOM(grid_size=3, max_iter=3).fit(X),
    'OCAlignmentDensity': lambda X, y: OCAlignmentDensity(
        n_prototypes=2, max_iter=3).fit(X),
}


@pytest.mark.parametrize('name', FIT)
def test_fit_refuses_nan(name, X, series):
    data = series if name == 'OCAlignmentDensity' else X
    y = (X[:, 0] > 0).astype(np.int32)
    with pytest.raises(ValueError, match='X contains NaN or Inf values'):
        FIT[name](with_nan(data), y)


@pytest.mark.parametrize('name', ['KNN', 'NPC', 'BGPC', 'OCAlignmentDensity'])
def test_predict_refuses_nan(name, X, series):
    y = (X[:, 0] > 0).astype(np.int32)
    if name == 'BGPC':
        model = BGPC(n_clusters=2, max_iter=5).fit(X)
    elif name == 'OCAlignmentDensity':
        model, X = FIT[name](series, None), series
    else:
        model = FIT[name](X, y)
    with pytest.raises(ValueError, match='X contains NaN or Inf values'):
        model.predict(with_nan(X))
