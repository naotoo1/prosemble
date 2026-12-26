"""``restore_best`` and ``patience`` of the RSLVQ models with neighbourhood
cooperation.

The neighbourhood range shrinks in every step, and with it the loss of a
sample that is still misclassified grows, whatever the prototypes do. The
epochs are therefore compared by the loss at one range, the final one.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.callbacks import Callback
from prosemble.models import LMRSLVQ_NG, MRSLVQ_NG, RSLVQ_NG

MODELS = pytest.mark.parametrize('cls', [RSLVQ_NG, MRSLVQ_NG, LMRSLVQ_NG],
                                 ids=lambda c: c.__name__)


@pytest.fixture(scope='module')
def overlap():
    """Two classes that no model separates."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (150, 2)), rng.normal(1.5, 1, (150, 2))])
    return X.astype(np.float32), np.repeat([0, 1], 150)


class Epochs(Callback):
    def __init__(self):
        self.params = []

    def on_iteration_end(self, model, info):
        self.params.append(jax.tree.map(jnp.array, info['params']))
        self.labels = info['prototype_labels']


def _loss_at_final_range(model, params, labels, X, y):
    return float(model._compute_loss(
        {**params, 'gamma': jnp.float32(model.gamma_final)},
        jnp.asarray(X), jnp.asarray(y), labels))


@MODELS
@pytest.mark.parametrize('batch_size', [None, 100])
def test_restore_best_keeps_the_epoch_with_the_lowest_final_range_loss(
        cls, batch_size, overlap):
    X, y = overlap
    epochs = Epochs()
    model = cls(n_prototypes_per_class=3, max_iter=40, restore_best=True, batch_size=batch_size,
                convergence_epochs=None, callbacks=[epochs]).fit(X, y)
    losses = [_loss_at_final_range(model, p, epochs.labels, X, y) for p in epochs.params]
    # without batches the loss of an epoch belongs to the parameters before
    # its step, that is after the step of the epoch before
    expected = losses if batch_size else losses[:-1]
    assert model.best_loss_ == pytest.approx(min(expected), rel=1e-4)
    np.testing.assert_allclose(
        model.prototypes_, epochs.params[int(np.argmin(expected))]['prototypes'], rtol=1e-5)


@pytest.mark.parametrize('cls', [RSLVQ_NG, MRSLVQ_NG], ids=lambda c: c.__name__)
def test_restore_best_does_not_go_back_to_an_untrained_epoch(cls, overlap):
    X, y = overlap
    settings = dict(n_prototypes_per_class=3, max_iter=100, random_seed=0)
    last = np.mean(np.asarray(cls(**settings).fit(X, y).predict(X)) == y)
    best = np.mean(np.asarray(cls(restore_best=True, **settings).fit(X, y).predict(X)) == y)
    assert best > last - 0.02


@MODELS
def test_validation_loss_is_measured_at_the_final_range(cls, overlap):
    X, y = overlap
    epochs = Epochs()
    model = cls(n_prototypes_per_class=2, max_iter=10, convergence_epochs=None,
                callbacks=[epochs]).fit(X[::2], y[::2], validation_data=(X[1::2], y[1::2]))
    expected = [_loss_at_final_range(model, p, epochs.labels, X[1::2], y[1::2])
                for p in epochs.params]
    np.testing.assert_allclose(model.val_loss_history_, expected, rtol=1e-4)


def test_patience_outlasts_the_shrinking_range(overlap):
    X, y = overlap
    model = RSLVQ_NG(n_prototypes_per_class=3, max_iter=100, patience=20,
                     convergence_epochs=None).fit(X, y)
    history = np.asarray(model.loss_history_)
    # the recorded loss was lowest early; it is not what ends the training
    assert model.n_iter_ > int(history.argmin()) + 1 + 20


def test_training_itself_is_unchanged(overlap):
    X, y = overlap
    settings = dict(n_prototypes_per_class=2, max_iter=15, convergence_epochs=None, use_scan=False)
    plain = RSLVQ_NG(**settings).fit(X, y)
    watched = RSLVQ_NG(patience=15, **settings).fit(X, y)
    np.testing.assert_array_equal(plain.loss_history_, watched.loss_history_)
    np.testing.assert_array_equal(plain.prototypes_, watched.prototypes_)
