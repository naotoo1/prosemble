"""Training options that silently did something else than documented.

lbfgs, freeze_params, schedules with mini-batches, gradient accumulation,
the optimizer state after load, the saved training settings, mixed
precision and gradient checkpointing.
"""

import os
import tempfile
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

from prosemble.core.activations import sigmoid_beta
from prosemble.core.callbacks import Callback
from prosemble.models import (
    GLVQ, GMLVQ, ImageGLVQ, OCWRSLVQ, SiameseGLVQ,
)


@pytest.fixture(scope='module')
def wine():
    X, y = load_wine(return_X_y=True)
    return StandardScaler().fit_transform(X).astype(np.float32), y


def _accuracy(model, X, y):
    return float(np.mean(np.asarray(model.predict(X)) == y))


@pytest.mark.parametrize('kw', [
    {}, {'use_scan': False}, {'batch_size': 32},
])
def test_lbfgs_trains(wine, kw):
    X, y = wine
    model = GLVQ(optimizer='lbfgs', max_iter=30, random_seed=0, **kw).fit(X, y)
    assert np.isfinite(model.loss_)
    assert _accuracy(model, X, y) > 0.9


def test_lbfgs_keeps_frozen_entries(wine):
    X, y = wine
    # omega starts at the identity
    model = GMLVQ(optimizer='lbfgs', max_iter=20, random_seed=0,
                  freeze_params=['omega']).fit(X, y)
    np.testing.assert_array_equal(np.asarray(model.omega_), np.eye(X.shape[1]))
    assert _accuracy(model, X, y) > 0.9


class _Moves(Callback):
    def __init__(self):
        self.previous, self.moves = None, []

    def on_iteration_end(self, model, info):
        prototypes = np.asarray(info['prototypes'])
        if self.previous is not None:
            self.moves.append(float(np.abs(prototypes - self.previous).max()))
        self.previous = prototypes


def test_schedule_spans_all_minibatch_updates(wine):
    # 178 rows in batches of 16 are 12 updates an epoch; a cosine decay
    # of max_iter updates reached zero in the second epoch.
    X, y = wine
    moves = _Moves()
    GLVQ(max_iter=20, lr_scheduler='cosine_decay', batch_size=16,
         callbacks=[moves], random_seed=0).fit(X, y)
    assert moves.moves[len(moves.moves) // 2] > 1e-3


def test_accumulation_needs_batch_size(wine):
    X, y = wine
    with pytest.raises(ValueError, match='batch_size'):
        GLVQ(gradient_accumulation_steps=4).fit(X, y)


def test_resume_after_changing_frozen_group(wine):
    X, y = wine
    model = GMLVQ(max_iter=30, freeze_params=['omega'], random_seed=0).fit(X, y)
    model.set_params(freeze_params=['prototypes'])
    prototypes, omega = np.asarray(model.prototypes_), np.asarray(model.omega_)
    model.fit(X, y, resume=True)
    np.testing.assert_array_equal(np.asarray(model.prototypes_), prototypes)
    assert not np.allclose(np.asarray(model.omega_), omega)


def _save_load(model):
    path = os.path.join(tempfile.mkdtemp(), 'model.npz')
    model.save(path)
    return type(model).load(path)


def test_one_class_soft_model_resumes_after_load():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4)).astype(np.float32)
    y = (np.arange(80) % 4 == 0).astype(int)
    model = OCWRSLVQ(n_prototypes=2, target_label=0, max_iter=5,
                     random_seed=0).fit(X, y)
    loaded = _save_load(model)
    loaded.fit(X, y, resume=True)
    assert np.isfinite(loaded.loss_)


def test_save_keeps_training_settings(wine):
    X, y = wine
    model = GMLVQ(max_iter=5, optimizer='sgd', batch_size=32,
                  freeze_params=['omega'], transfer_fn=sigmoid_beta,
                  lr_scheduler='exponential_decay',
                  lr_scheduler_kwargs={'decay_rate': 0.9},
                  class_weight={0: 1.0, 1: 2.0, 2: 1.0}).fit(X, y)
    loaded = _save_load(model)
    for name in ('optimizer', 'batch_size', 'freeze_params', 'lr_scheduler',
                 'lr_scheduler_kwargs', 'class_weight'):
        assert getattr(loaded, name) == getattr(model, name), name
    assert loaded.transfer_fn is sigmoid_beta
    omega = np.asarray(loaded.omega_)
    loaded.partial_fit(X, y)
    np.testing.assert_array_equal(np.asarray(loaded.omega_), omega)


def test_glvq_mu_of_zero_distances_in_float16():
    from prosemble.core.losses import glvq_mu
    zero = jnp.zeros(3, jnp.float16)
    assert np.all(np.asarray(glvq_mu(zero, zero)) == 0)


def test_float16_trains_when_distances_are_tiny():
    # latent_dim=2 at initialisation puts samples and prototypes at
    # distances that are zero in float16.
    rng = np.random.default_rng(0)
    y = np.arange(48) % 3
    X = rng.normal(size=(48, 6)).astype(np.float32)
    X[y == 1] += 1.5
    X[y == 2] -= 1.5
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        model = SiameseGLVQ(latent_dim=2, max_iter=6, random_seed=0,
                            mixed_precision='float16').fit(X, y)
    assert np.isfinite(model.loss_)


@pytest.mark.parametrize('dtype', ['bfloat16', 'float16'])
def test_image_model_with_mixed_precision(dtype):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 64)).astype(np.float32)
    y = np.arange(32) % 2
    model = ImageGLVQ(input_shape=(8, 8, 1), max_iter=3,
                      random_seed=0, mixed_precision=dtype).fit(X, y)
    assert np.isfinite(model.loss_)


def test_checkpointing_lowers_memory_of_a_deep_network():
    # Measured with JAX 0.12.1. With JAX 0.10.2 XLA keeps the recomputed
    # values as well, and the memory of the segments is higher on a CPU.
    if tuple(int(v) for v in jax.__version__.split('.')[:2]) < (0, 12):
        pytest.skip('checkpointed segments save memory from JAX 0.12')
    rng = np.random.default_rng(0)
    X = jnp.asarray(rng.normal(size=(4000, 50)), jnp.float32)
    y = jnp.asarray(np.arange(4000) % 2)
    model = SiameseGLVQ(hidden_sizes=[256] * 16, latent_dim=2, max_iter=1)
    _, params, labels = model._init_state(X, y, jax.random.PRNGKey(0))

    def temp_bytes(active):
        model.gradient_checkpointing = active
        step = jax.jit(lambda p: model._value_and_grad_fn(p, X, y, labels))
        analysis = step.lower(params).compile().memory_analysis()
        if analysis is None:
            pytest.skip('no memory analysis on this backend')
        return analysis.temp_size_in_bytes

    assert temp_bytes(True) < 0.8 * temp_bytes(False)
