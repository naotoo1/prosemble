"""``ema_decay`` and ``lookahead``: what the returned model is.

``ema_decay`` follows Kingma and Ba (2015), section 7.2: the running
average ``a_t = b * a_{t-1} + (1 - b) * theta_t`` starts at zero and is
divided by ``1 - b**t``, which makes it a weighted mean of the parameters
seen in training. ``lookahead`` follows Algorithm 1 of Zhang, Lucas,
Hinton and Ba (2019): after ``k`` updates of the fast weights the slow
weights move by ``alpha * (fast - slow)``.

Before December 2026 the average started at the initial parameters, a
lookahead training shorter than ``k`` epochs returned the initial model,
both counted epochs where the papers count updates, and both combined the
neighbourhood range of the neural gas models and left subspace bases that
were no longer orthonormal.
"""

import numpy as np
import pytest

from prosemble.core.callbacks import Callback
from prosemble.models import GLVQ, GTLVQ, SRNG


def three_classes(n=90, d=4, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    centres = np.array([[0, 0, 0, 0], [2, 0, 1, 0], [0, 2, 0, 1]], dtype=float)
    X = rng.normal(size=(n, d)) + centres[y][:, :d]
    return X.astype(np.float32), y


class Recorder(Callback):
    """Keeps the prototypes after every update of a full-batch training."""

    def __init__(self):
        self.prototypes = []

    def on_iteration_end(self, model, info):
        self.prototypes.append(np.asarray(info['params']['prototypes']))
        return None


START = np.array([[0.5, 0.2, 0.0, 0.0],
                  [1.0, 0.5, 0.5, 0.0],
                  [0.2, 1.0, 0.0, 0.5]], dtype=np.float32)


@pytest.mark.parametrize('decay', [0.5, 0.9, 0.999])
def test_average_is_the_weighted_mean_of_the_trained_parameters(decay):
    X, y = three_classes()
    recorder = Recorder()
    model = GLVQ(max_iter=12, lr=0.05, epsilon=0.0, ema_decay=decay,
                 callbacks=[recorder])
    model.fit(X, y)
    steps = np.stack(recorder.prototypes)
    t = len(steps)
    assert t == 12
    weights = decay ** np.arange(t - 1, -1, -1.0)
    expected = np.tensordot(weights, steps, axes=1) / weights.sum()
    np.testing.assert_allclose(model.prototypes_, expected, atol=2e-5)


def test_long_average_does_not_return_the_start():
    """With decay 0.999 and 12 updates the old average was 98.8 % start."""
    X, y = three_classes()
    plain = GLVQ(max_iter=12, lr=0.05, epsilon=0.0).fit(X, y, initial_prototypes=START)
    ema = GLVQ(max_iter=12, lr=0.05, epsilon=0.0, ema_decay=0.999)
    ema.fit(X, y, initial_prototypes=START)
    moved = np.linalg.norm(ema.prototypes_ - START)
    full = np.linalg.norm(np.asarray(plain.prototypes_) - START)
    assert moved > 0.3 * full


def test_short_lookahead_takes_in_the_updates_made():
    """Five updates with k = 6: one closing outer step, not the start."""
    X, y = three_classes()
    plain = GLVQ(max_iter=5, lr=0.05, epsilon=0.0).fit(X, y, initial_prototypes=START)
    model = GLVQ(max_iter=5, lr=0.05, epsilon=0.0,
                 lookahead={'sync_period': 6, 'slow_step_size': 0.5})
    model.fit(X, y, initial_prototypes=START)
    expected = START + 0.5 * (np.asarray(plain.prototypes_) - START)
    np.testing.assert_allclose(model.prototypes_, expected, atol=1e-5)


def test_lookahead_round_follows_the_printed_update():
    """k updates, then slow <- slow + alpha * (fast - slow)."""
    X, y = three_classes()
    plain = GLVQ(max_iter=6, lr=0.05, epsilon=0.0).fit(X, y, initial_prototypes=START)
    model = GLVQ(max_iter=6, lr=0.05, epsilon=0.0,
                 lookahead={'sync_period': 6, 'slow_step_size': 0.8})
    model.fit(X, y, initial_prototypes=START)
    expected = START + 0.8 * (np.asarray(plain.prototypes_) - START)
    np.testing.assert_allclose(model.prototypes_, expected, atol=1e-5)


def test_lookahead_counts_updates_in_mini_batches():
    """24 rows in batches of 4 are six updates: one round in one epoch."""
    X, y = three_classes(n=24)
    settings = dict(max_iter=1, lr=0.05, epsilon=0.0, batch_size=4,
                    use_scan=False, random_seed=3)
    plain = GLVQ(**settings).fit(X, y, initial_prototypes=START)
    model = GLVQ(lookahead={'sync_period': 6, 'slow_step_size': 0.5}, **settings)
    model.fit(X, y, initial_prototypes=START)
    expected = START + 0.5 * (np.asarray(plain.prototypes_) - START)
    np.testing.assert_allclose(model.prototypes_, expected, atol=1e-5)


def test_average_counts_updates_in_mini_batches():
    """One epoch of six updates is averaged over six parameter sets.

    Counted per epoch, the corrected average of one epoch would be the
    last parameters themselves.
    """
    X, y = three_classes(n=24)
    settings = dict(max_iter=1, lr=0.05, epsilon=0.0, batch_size=4,
                    use_scan=False, random_seed=3)
    plain = GLVQ(**settings).fit(X, y, initial_prototypes=START)
    ema = GLVQ(ema_decay=0.9, **settings).fit(X, y, initial_prototypes=START)
    last = np.asarray(plain.prototypes_)
    gap = np.linalg.norm(np.asarray(ema.prototypes_) - last)
    assert gap > 0.05 * np.linalg.norm(last - START)
    # and it lies between the start and the last parameters, off the start
    assert np.linalg.norm(np.asarray(ema.prototypes_) - START) > 0.3 * np.linalg.norm(last - START)


@pytest.mark.parametrize('option', [
    dict(ema_decay=0.99),
    dict(lookahead={'sync_period': 6, 'slow_step_size': 0.5}),
])
def test_neighbourhood_range_follows_its_schedule(option):
    """The range is not trained; averaging it would undo its decay."""
    X, y = three_classes()
    plain = SRNG(max_iter=30, lr=0.05, epsilon=0.0).fit(X, y)
    model = SRNG(max_iter=30, lr=0.05, epsilon=0.0, **option).fit(X, y)
    assert model.gamma_ == pytest.approx(plain.gamma_, rel=1e-5)


@pytest.mark.parametrize('option', [
    dict(ema_decay=0.9),
    dict(lookahead={'sync_period': 6, 'slow_step_size': 0.5}),
    dict(lookahead={'sync_period': 7, 'slow_step_size': 0.5}),
])
def test_subspace_bases_stay_orthonormal(option):
    X, y = three_classes()
    model = GTLVQ(subspace_dim=2, max_iter=30, lr=0.05, epsilon=0.0, **option)
    model.fit(X, y)
    for basis in np.asarray(model.omegas_):
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-5)
