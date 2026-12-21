"""``normalize_metric``: the opt-in fixed scale of the learned matrices.

With the option, every matrix keeps the sum of its squared entries at
min(rows, columns), its value for the identity start, through every way of
training; without it, training is unchanged. Only the matrices are rescaled.
"""

import numpy as np
import pytest

import prosemble.models as models
from prosemble.models.prototype_base import _with_metric_scale_held

MATRIX_MODELS = [
    'GMLVQ', 'LGMLVQ', 'WGMLVQ', 'SMNG', 'SLNG', 'SCMNG',
    'MRSLVQ', 'LMRSLVQ', 'MRSLVQ_NG', 'LMRSLVQ_NG', 'DKMRSLVQ', 'DKLMRSLVQ',
    'WMRSLVQ', 'WLMRSLVQ', 'MCELVQ_NG', 'LCELVQ_NG',
    'OCMRSLVQ', 'OCLMRSLVQ', 'OCMRSLVQ_NG', 'OCLMRSLVQ_NG',
    'SVQOCC_M', 'SVQOCC_LM',
]


@pytest.fixture(scope='module')
def three_classes():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0, 0, 0, 0], [3, 1, 0, 0, 0], [0, 3, 1, 0, 0]])
    X = np.concatenate([c + rng.normal(size=(20, 5)) for c in centres])
    y = np.repeat([0, 1, 2], 20)
    return X.astype(np.float32), y


def _traces(model):
    """Sum of squared entries of each fitted matrix, and the target."""
    arrays = model._get_fitted_arrays()
    key = 'omegas_' if 'omegas_' in arrays else 'omega_'
    omegas = np.asarray(arrays[key]).reshape((-1,) + arrays[key].shape[-2:])
    return (omegas ** 2).sum(axis=(1, 2)), min(omegas.shape[1:])


@pytest.mark.parametrize('name', MATRIX_MODELS)
def test_scale_is_held_only_with_the_option(name, three_classes):
    X, y = three_classes
    cls = getattr(models, name)

    held = cls(max_iter=30, lr=0.05, normalize_metric=True).fit(X, y)
    traces, target = _traces(held)
    np.testing.assert_allclose(traces, target, rtol=1e-5)

    free = cls(max_iter=30, lr=0.05).fit(X, y)
    traces, target = _traces(free)
    assert np.max(np.abs(traces - target)) > 1e-3 * target


@pytest.mark.parametrize('name', ['GMLVQ', 'OCLMRSLVQ'])
@pytest.mark.parametrize('settings', [
    {'use_scan': False},
    {'batch_size': 16},
    {'batch_size': 16, 'use_scan': False},
    {'lookahead': {'sync_period': 4, 'slow_step_size': 0.5}},
    {'ema_decay': 0.9},
], ids=['python-loop', 'mini-batch', 'mini-batch-python', 'lookahead', 'ema'])
def test_scale_is_held_in_every_training_loop(name, settings, three_classes):
    X, y = three_classes
    model = getattr(models, name)(max_iter=20, lr=0.05, normalize_metric=True,
                                  **settings).fit(X, y)
    traces, target = _traces(model)
    np.testing.assert_allclose(traces, target, rtol=1e-5)


def test_scale_is_held_by_partial_fit(three_classes):
    X, y = three_classes
    model = models.LGMLVQ(max_iter=1, lr=0.5, normalize_metric=True).fit(X, y)
    for _ in range(5):
        model.partial_fit(X, y)
    traces, target = _traces(model)
    np.testing.assert_allclose(traces, target, rtol=1e-5)


def test_only_the_matrices_are_rescaled():
    rng = np.random.default_rng(1)
    params = {'prototypes': rng.normal(size=(3, 4)),
              'log_variances': rng.normal(size=(3, 4)),
              'omega': 2.0 * rng.normal(size=(4, 2)),
              'omegas': rng.normal(size=(3, 4, 4))}
    out = _with_metric_scale_held(params)
    np.testing.assert_array_equal(out['prototypes'], params['prototypes'])
    np.testing.assert_array_equal(out['log_variances'], params['log_variances'])
    np.testing.assert_allclose((np.asarray(out['omega']) ** 2).sum(), 2, rtol=1e-6)
    np.testing.assert_allclose((np.asarray(out['omegas']) ** 2).sum(axis=(1, 2)),
                               [4, 4, 4], rtol=1e-6)
    # Rescaling keeps the direction of each matrix
    ratio = np.asarray(out['omega']) / params['omega']
    np.testing.assert_allclose(ratio, ratio.flat[0], rtol=1e-6)


def test_setting_survives_save_load_and_clone(three_classes, tmp_path):
    from prosemble.core.model_selection import clone

    X, y = three_classes
    model = models.MRSLVQ(max_iter=5, normalize_metric=True).fit(X, y)
    path = str(tmp_path / 'model')
    model.save(path)
    loaded = models.MRSLVQ.load(path)
    assert loaded.normalize_metric is True
    assert clone(model).normalize_metric is True
