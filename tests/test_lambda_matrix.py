"""``lambda_matrix`` is the matrix of the distance the model computes.

Distances are ``||Omega^T (x - w)||^2`` for Omega of shape (d, l), so the
matrix of the quadratic form is ``Omega Omega^T`` of shape (d, d).
"""

import inspect

import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

import prosemble.models as models
from prosemble.core import plot_relevance_matrix

matplotlib.use('Agg')

GLOBAL_MATRIX = [
    'GMLVQ', 'SMNG', 'MCELVQ_NG', 'MRSLVQ', 'MRSLVQ_NG', 'WGMLVQ',
    'SiameseGMLVQ', 'ImageGMLVQ', 'RiemannianSMNG',
    'OCGMLVQ', 'OCGMLVQ_NG', 'OCMRSLVQ', 'OCMRSLVQ_NG', 'SVQOCC_M',
]
FITTED = ['GMLVQ', 'SMNG', 'MCELVQ_NG', 'MRSLVQ', 'MRSLVQ_NG']


def _unfitted(name):
    cls = getattr(models, name)
    required = {
        'manifold': lambda: __import__('prosemble.core.manifolds', fromlist=['SO']).SO(3),
    }
    kwargs = {}
    for key, p in inspect.signature(cls.__init__).parameters.items():
        if p.default is inspect.Parameter.empty and key in required:
            kwargs[key] = required[key]()
    return cls(**kwargs)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(5, 5))
    X = np.concatenate([rng.normal(size=(40, 5)) + m
                        for m in (np.zeros(5), np.array([2., -1., 0., 1., 0.]))]) @ mix
    X = (X - X.mean(0)) / X.std(0)
    return jnp.asarray(X, dtype=jnp.float32), jnp.repeat(jnp.arange(2), 40)


@pytest.mark.parametrize('name', GLOBAL_MATRIX)
def test_shape_and_value(name):
    """(d, d) and equal to Omega Omega^T for a rectangular, non-symmetric Omega."""
    model = _unfitted(name)
    omega = jnp.asarray(np.random.default_rng(1).normal(size=(5, 2)), dtype=jnp.float32)
    model.omega_ = omega
    lam = model.relevance_matrix() if name == 'RiemannianSMNG' else model.lambda_matrix
    assert lam.shape == (5, 5)
    np.testing.assert_allclose(np.asarray(lam), np.asarray(omega @ omega.T), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('latent_dim', [None, 2])
@pytest.mark.parametrize('name', FITTED)
def test_quadratic_form_is_the_model_distance(name, latent_dim, data):
    X, y = data
    model = getattr(models, name)(latent_dim=latent_dim, max_iter=30, lr=0.05).fit(X, y)
    omega = np.asarray(model.omega_)
    if latent_dim is None:                     # otherwise the test could not fail
        assert np.linalg.norm(omega - omega.T) > 1e-2 * np.linalg.norm(omega)
    diff = np.asarray(X)[:, None, :] - np.asarray(model.prototypes_)[None]
    expected = np.sum((diff @ omega) ** 2, axis=2)
    quadratic = np.einsum('npd,de,npe->np', diff, np.asarray(model.lambda_matrix), diff)
    np.testing.assert_allclose(quadratic, expected, rtol=1e-3, atol=1e-4)


def test_plot_relevance_matrix_draws_lambda(data):
    X, y = data
    model = models.GMLVQ(max_iter=10, lr=0.05).fit(X, y)
    fig = plot_relevance_matrix(model)
    image = fig.axes[0].images[0].get_array()
    np.testing.assert_allclose(np.asarray(image), np.asarray(model.lambda_matrix), rtol=1e-6)


def test_plot_relevance_matrix_rejects_local_metrics(data):
    X, y = data
    model = models.DKLMRSLVQ(max_iter=3).fit(X, y)
    with pytest.raises(ValueError, match='one per prototype'):
        plot_relevance_matrix(model)
