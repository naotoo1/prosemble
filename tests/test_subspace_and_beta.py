"""Settings that silently made a model useless or did nothing.

A tangent subspace as large as its space makes every tangent distance 0;
``beta`` without a transfer function that uses it has no effect.
"""

import warnings

import jax
import numpy as np
import pytest

from prosemble.core.activations import sigmoid_beta
from prosemble.core.manifolds import SO
import prosemble.models as pm


def _blobs(n=48, d=6, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[y == 1] += 1.5
    X[y == 2] -= 1.5
    return X, y


def _one_class(n=48, d=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)).astype(np.float32), (np.arange(n) % 4 == 0).astype(int)


# (class, constructor settings, data, dimension of the space of the basis)
def _cases():
    X, y = _blobs()
    Xo, yo = _one_class()
    keys = jax.random.split(jax.random.PRNGKey(0), 24)
    Xr = np.asarray(jax.vmap(SO(3).random_point)(keys)).reshape(24, -1)
    yr = np.arange(24) % 2
    rng = np.random.default_rng(0)
    Xi = rng.normal(size=(32, 64)).astype(np.float32)
    yi = np.arange(32) % 2
    one_class = dict(n_prototypes=2, target_label=0)
    return [
        ('GTLVQ', {}, X, y, 6),
        ('STNG', {}, X, y, 6),
        ('TCELVQ_NG', {}, X, y, 6),
        ('OCGTLVQ', one_class, Xo, yo, 4),
        ('OCGTLVQ_NG', one_class, Xo, yo, 4),
        ('SVQOCC_T', one_class, Xo, yo, 4),
        ('SiameseGTLVQ', dict(latent_dim=3), X, y, 3),
        ('ImageGTLVQ', dict(input_shape=(8, 8, 1), latent_dim=3), Xi, yi, 3),
        ('RiemannianSTNG', dict(manifold=SO(3), n_prototypes_per_class=1), Xr, yr, 9),
    ]


@pytest.mark.parametrize('name, kwargs, X, y, space', _cases(),
                         ids=[c[0] for c in _cases()])
def test_subspace_as_large_as_the_space_is_refused(name, kwargs, X, y, space):
    cls = getattr(pm, name)
    with pytest.raises(ValueError, match='subspace_dim'):
        cls(subspace_dim=space, max_iter=2, **kwargs).fit(X, y)
    model = cls(subspace_dim=space - 1, max_iter=2, **kwargs).fit(X, y)
    assert model.omegas_.shape[-1] == space - 1


@pytest.mark.parametrize('make', [
    lambda: pm.GLVQ(beta=2.0, max_iter=2),
    lambda: pm.IRMA(beta=2.0, max_iter=2, max_rounds=1, cv=2),
], ids=['GLVQ', 'IRMA: fit calls the base fit'])
def test_beta_without_transfer_warns_at_the_callers_line(make):
    X, y = _blobs()
    with pytest.warns(UserWarning, match='beta=2.0 has no effect') as record:
        make().fit(X, y)
    assert {w.filename for w in record if 'beta' in str(w.message)} == {__file__}


@pytest.mark.parametrize('make', [
    lambda: pm.GLVQ(max_iter=2),
    lambda: pm.GLVQ(beta=2.0, transfer_fn=sigmoid_beta, max_iter=2),
    lambda: pm.OCGLVQ(beta=2.0, n_prototypes=2, target_label=0, max_iter=2),
], ids=['default beta', 'with sigmoid', 'one-class score'])
def test_beta_that_acts_does_not_warn(make):
    model = make()
    X, y = _one_class() if isinstance(model, pm.OCGLVQ) else _blobs()
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        model.fit(X, y)
