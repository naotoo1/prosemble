"""What training leaves behind: the best epoch, a resumed model, mini-batches.

Four defects found in the audit of December 2026:

* ``restore_best`` gave back the prototypes of the best epoch with the
  metric, relevances or backbone of the last one;
* resuming GRLVQ or SRNG applied the softmax to the relevances twice;
* the compiled mini-batch loop filled the last batch with the first rows of
  the data, which then counted twice in every epoch;
* sample weights were applied inside each mini-batch, so a batch counted
  the same whatever its weights, and at batch size 1 not at all.
"""

import numpy as np
import pytest

from prosemble.core.callbacks import Callback
from prosemble.models import GLVQ, GMLVQ, GRLVQ, SRNG


def two_classes(n=120, d=4, shift=1.5, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, d)) + y[:, None] * ([shift] + [0.0] * (d - 1))
    return X.astype(np.float32), y


class Recorder(Callback):
    def __init__(self):
        self.epochs = []

    def on_iteration_end(self, model, info):
        self.epochs.append((info.get('val_loss'),
                            {k: np.asarray(v) for k, v in info['params'].items()}))


@pytest.mark.parametrize('cls, learned', [(GMLVQ, 'omega'), (GRLVQ, 'relevances')])
def test_restore_best_restores_the_metric_of_the_best_epoch(cls, learned):
    X, y = two_classes()
    recorder = Recorder()
    model = cls(max_iter=40, lr=0.3, restore_best=True, patience=40, callbacks=[recorder])
    model.fit(X[::2], y[::2], validation_data=(X[1::2], y[1::2]))
    losses = [float(loss) for loss, _ in recorder.epochs]
    best = recorder.epochs[int(np.argmin(losses))][1]
    last = recorder.epochs[-1][1]
    assert not np.allclose(best[learned], last[learned], atol=1e-4)  # the choice matters

    np.testing.assert_allclose(np.asarray(model.prototypes_), best['prototypes'], atol=1e-6)
    if learned == 'omega':
        np.testing.assert_allclose(np.asarray(model.omega_), best['omega'], atol=1e-6)
    else:
        expected = np.exp(best['relevances'] - best['relevances'].max())
        np.testing.assert_allclose(np.asarray(model.relevances_), expected / expected.sum(), atol=1e-6)


def test_without_validation_data_the_restored_model_has_the_lowest_recorded_loss():
    """The recorded training loss of an epoch is that of the parameters
    before its step; those are the ones to restore."""
    import jax.numpy as jnp
    X, y = two_classes(n=60, d=2, shift=1.0)
    model = GLVQ(max_iter=30, lr=0.5, restore_best=True, patience=30, use_scan=False).fit(X, y)
    history = np.asarray(model.loss_history_)
    loss = float(model._compute_loss({'prototypes': model.prototypes_}, jnp.asarray(X),
                                     jnp.asarray(y), model.prototype_labels_))
    np.testing.assert_allclose(loss, history.min(), rtol=1e-5)


@pytest.mark.parametrize('cls', [GRLVQ, SRNG])
def test_resuming_keeps_the_relevances(cls):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 40)
    X = (rng.normal(size=(80, 4)) + y[:, None] * [3.0, 0, 0, 0]).astype(np.float32)
    model = cls(max_iter=60, lr=0.1).fit(X, y)
    trained = np.asarray(model.relevances_)
    assert trained.max() > 0.6  # one feature carries the classes

    # a few more steps on the same data move the relevances a little;
    # the second softmax spread them to about a quarter each
    for _ in range(5):
        model.partial_fit(X, y)
    np.testing.assert_allclose(np.asarray(model.relevances_), trained, atol=0.05)


@pytest.mark.parametrize('batch_size', [32, 64])
def test_a_batch_larger_than_the_data_is_the_full_batch(batch_size):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 10)
    X = (rng.normal(size=(20, 2)) + 3 * y[:, None]).astype(np.float32)
    start = np.array([[0.0, 0.0], [3.0, 3.0]], np.float32)

    def prototypes(X, y, **settings):
        model = GLVQ(max_iter=50, lr=0.05, epsilon=0.0, **settings)
        return np.asarray(model.fit(X, y, initial_prototypes=start, initial_labels=[0, 1]).prototypes_)

    full = prototypes(X, y)
    np.testing.assert_allclose(prototypes(X, y, batch_size=batch_size), full, atol=1e-5)
    # no row counts more than another, so their order does not matter
    np.testing.assert_allclose(prototypes(X[::-1].copy(), y[::-1].copy(), batch_size=batch_size),
                               full, atol=1e-5)


def test_compiled_mini_batches_use_every_row_once_per_epoch():
    """20 rows in batches of 16 are one batch of 16 and one of 4. All rows
    have the loss -0.8 except row 0 with +0.8, so at a vanishing learning
    rate the loss of the first epoch tells how often and in which batch
    that row was used: once in the batch of 16 or once in the batch of 4.
    Filling the last batch with the first rows used it twice."""
    A, B = [0.5, 0.0], [1.5, 0.0]
    X = np.array([A] + [A] * 10 + [B] * 9, np.float32)
    y = np.array([1] + [0] * 10 + [1] * 9)
    start = np.array([[0.0, 0.0], [2.0, 0.0]], np.float32)

    def first_loss(**settings):
        model = GLVQ(max_iter=1, lr=1e-12, **settings)
        return float(model.fit(X, y, initial_prototypes=start, initial_labels=[0, 1]).loss_history_[0])

    np.testing.assert_allclose(first_loss(), -0.8 + 1.6 / 20, atol=1e-6)
    seen = set()
    for seed in range(8):
        share = (first_loss(batch_size=16, random_seed=seed) + 0.8) / 1.6
        in_large, in_small = abs(share - 1 / 32) < 1e-5, abs(share - 1 / 8) < 1e-5
        assert in_large or in_small, share
        seen.add(in_large)
    assert seen == {True, False}  # both places occur over the seeds


def test_rows_of_weight_zero_do_not_count_at_batch_size_one():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    X = (rng.normal(size=(40, 2)) + 2 * y[:, None]).astype(np.float32)
    weights = np.ones(40)
    weights[::4] = 0.0
    spoiled = X.copy()
    spoiled[::4] = 1e3
    start = np.array([[0.0, 0.0], [2.0, 2.0]], np.float32)

    def prototypes(X):
        model = GLVQ(max_iter=10, lr=0.05, batch_size=1, epsilon=0.0)
        return np.asarray(model.fit(X, y, sample_weight=weights, initial_prototypes=start,
                                    initial_labels=[0, 1]).prototypes_)

    np.testing.assert_array_equal(prototypes(spoiled), prototypes(X))
