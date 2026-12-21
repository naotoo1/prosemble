"""``normalize_metric``: the fixed scale of the learned matrices.

With the option, every matrix keeps the sum of its squared entries at
min(rows, columns), its value for the identity start, through every way of
training; without it, training is unchanged. Only the matrices are rescaled.
The option is off by default, except in SVQOCC_M and SVQOCC_LM, whose
matrices otherwise shrink to zero.
"""

import json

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

    free = cls(max_iter=30, lr=0.05, normalize_metric=False).fit(X, y)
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


@pytest.fixture(scope='module')
def normal_and_outliers():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(120, 4)).astype(np.float32)
    outliers = (rng.normal(size=(40, 4)) + 4).astype(np.float32)
    X = np.vstack([normal, outliers])
    y = np.r_[np.zeros(120, int), np.ones(40, int)]
    return X, y, normal, outliers


@pytest.mark.parametrize('name', ['SVQOCC_M', 'SVQOCC_LM'])
def test_svqocc_matrix_models_keep_rejecting_outliers_in_long_training(
        name, normal_and_outliers):
    # Without the fixed scale the matrices of SVQOCC_LM reach zero in 3000
    # steps of the Brier cost; every distance is then zero and every
    # outlier is accepted.
    X, y, normal, outliers = normal_and_outliers
    model = getattr(models, name)(n_prototypes=2, target_label=0, max_iter=3000,
                                  lr=0.05, cost_function='brier',
                                  random_seed=0).fit(X, y)
    traces, target = _traces(model)
    np.testing.assert_allclose(traces, target, rtol=1e-5)
    assert np.mean(np.asarray(model.predict(normal)) == 0) > 0.9
    assert np.mean(np.asarray(model.predict(outliers)) == 0) < 0.2


@pytest.mark.parametrize('name', ['SVQOCC_M', 'SVQOCC_LM'])
def test_svqocc_files_without_the_setting_load_with_the_old_default(
        name, normal_and_outliers, tmp_path):
    X, y, _, _ = normal_and_outliers
    cls = getattr(models, name)
    path = str(tmp_path / 'model.npz')

    cls(n_prototypes=2, target_label=0, max_iter=3).fit(X, y).save(path)
    assert cls.load(path).normalize_metric is True

    cls(n_prototypes=2, target_label=0, max_iter=3,
        normalize_metric=False).fit(X, y).save(path)
    data = dict(np.load(path, allow_pickle=False))
    metadata = json.loads(str(data['__metadata__']))
    del metadata['training_settings']           # as written by version 2.5.0
    data['__metadata__'] = np.array(json.dumps(metadata))
    old = str(tmp_path / 'old.npz')
    np.savez_compressed(old, **data)
    assert cls.load(old).normalize_metric is False
