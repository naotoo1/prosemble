"""Restricted tangent distance.

[RTD] Saralajew, Villmann (2016), Restricted Tangent Distances for Local
      Data Dissimilarities, Machine Learning Reports 02/2016. The tangent
      distance, eq. (1), is the distance of v to the whole affine subspace
      w + W theta. The restricted one, eq. (4), minimises over theta in a
      box D = [-c, c]^r only. For W^T W = I its minimiser, eq. (6), is the
      unrestricted solution theta_hat = W^T (v - w), eq. (3), with every
      coefficient clipped to [-c, c].
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from prosemble.core.distance import tangent_residual
from prosemble.core.manifolds import SO, SPD, Grassmannian, HyperbolicPoincare
from prosemble.models import (
    GTLVQ, OCGTLVQ, OCGTLVQ_NG, STNG, SVQOCC_T, TCELVQ_NG, ImageGTLVQ,
    RiemannianSRNG, RiemannianSTNG, SiameseGTLVQ,
)


def orthonormal(rng, d, s):
    return np.linalg.qr(rng.normal(size=(d, s)))[0]


def test_without_a_bound_the_residual_is_the_orthogonal_projection():
    """[RTD] eqs. (1) and (3)."""
    rng = np.random.default_rng(0)
    diff, W = rng.normal(size=(4, 3, 6)), np.stack([orthonormal(rng, 6, 2) for _ in range(3)])
    expected = np.stack([[(np.eye(6) - W[j] @ W[j].T) @ diff[i, j] for j in range(3)] for i in range(4)])
    np.testing.assert_allclose(np.asarray(tangent_residual(jnp.asarray(diff), jnp.asarray(W))),
                               expected, atol=1e-5)


@pytest.mark.parametrize('bound', [0.1, 0.7, 3.0])
def test_restricted_distance_is_the_minimum_over_the_box(bound):
    """[RTD] eq. (4) solved numerically against the closed form of eq. (6)."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        v, w, W = rng.normal(size=5), rng.normal(size=5), orthonormal(rng, 5, 2)
        numeric = minimize(lambda theta: np.sum((v - w - W @ theta) ** 2), np.zeros(2),
                           bounds=[(-bound, bound)] * 2, method='L-BFGS-B', tol=1e-14)
        residual = tangent_residual(jnp.asarray((v - w)[None, None]), jnp.asarray(W[None]), bound)
        np.testing.assert_allclose(float(jnp.sum(residual ** 2)), numeric.fun, rtol=1e-4, atol=1e-6)


def test_a_sample_far_along_the_subspace_is_no_longer_at_distance_zero():
    """The unrestricted distance of a point on the line through the
    prototype is zero however far it is; the restricted one is the squared
    distance to the end of the segment."""
    W = jnp.asarray([[[1.0], [0.0]]])
    diff = jnp.asarray([[[5.0, 0.0]]])
    assert float(jnp.sum(tangent_residual(diff, W) ** 2)) == 0.0
    np.testing.assert_allclose(float(jnp.sum(tangent_residual(diff, W, 1.5) ** 2)), 3.5 ** 2, rtol=1e-6)


def blobs(seed, n=20):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0, 0.0, 0.0], [3.0, 0.5, 0.0, 1.0], [1.0, 3.0, 2.0, 0.0]])
    X = np.concatenate([c + rng.normal(size=(n, 4)) * [2.0, 0.3, 0.3, 0.3] for c in centres])
    return X.astype(np.float32), np.repeat(np.arange(3), n)


def test_gtlvq_classifies_with_the_restricted_distance():
    X, y = blobs(2)
    model = GTLVQ(subspace_dim=2, subspace_bound=0.5, max_iter=10, random_seed=0).fit(X, y)
    W, O = np.asarray(model.prototypes_, np.float64), np.asarray(model.omegas_, np.float64)
    diff = X.astype(np.float64)[:, None, :] - W[None]
    theta = np.clip(np.einsum('npd,pds->nps', diff, O), -0.5, 0.5)
    distances = ((diff - np.einsum('nps,pds->npd', theta, O)) ** 2).sum(-1)
    assert (np.abs(np.einsum('npd,pds->nps', diff, O)) > 0.5).any()
    np.testing.assert_allclose(np.asarray(model._compute_distances_for_rejection(jnp.asarray(X))),
                               distances, rtol=1e-3, atol=1e-4)
    labels = np.asarray(model.prototype_labels_)[distances.argmin(1)]
    np.testing.assert_array_equal(np.asarray(model.predict(X)), labels)


def test_default_bound_follows_the_manifold_and_bad_values_are_refused():
    assert GTLVQ().subspace_bound is None
    assert RiemannianSTNG(manifold=HyperbolicPoincare(2)).subspace_bound == 1.0
    assert RiemannianSTNG(manifold=HyperbolicPoincare(2), subspace_bound=None).subspace_bound is None
    for manifold in (SO(3), SPD(3), Grassmannian(4, 2)):
        assert RiemannianSTNG(manifold=manifold).subspace_bound is None
    assert RiemannianSTNG(manifold=SPD(3), subspace_bound=2).subspace_bound == 2.0
    for bad in (0, -1.0, float('inf'), 'wide', True):
        with pytest.raises(ValueError, match='subspace_bound'):
            GTLVQ(subspace_bound=bad)
        with pytest.raises(ValueError, match='subspace_bound'):
            RiemannianSTNG(manifold=SPD(3), subspace_bound=bad)
    with pytest.raises(ValueError, match='subspace_bound'):
        GTLVQ(subspace_bound='auto')


def tree_samples(per_node, seed, step=1.2, branch=3, depth=4):
    """Samples around the nodes of a tree in the Poincare disk; the class of
    a node is its subtree at depth 2 (9 classes)."""
    import jax
    manifold = HyperbolicPoincare(2)
    nodes = []

    def add(d, lo, hi, cls):
        theta, r = (lo + hi) / 2, np.tanh(d * step / 2)
        if d >= 2:
            nodes.append((np.array([r * np.cos(theta), r * np.sin(theta)]), cls))
        if d < depth:
            width = (hi - lo) / branch
            for i in range(branch):
                add(d + 1, lo + i * width, lo + (i + 1) * width, cls if d >= 2 else cls * branch + i)

    for c in range(branch):
        add(1, c * 2 * np.pi / branch, (c + 1) * 2 * np.pi / branch, c)
    exp = jax.jit(manifold.exp_map)
    rng = np.random.default_rng(seed)
    X, y = [], []
    for point, cls in nodes:
        scale = (1 - point @ point) / 2
        for _ in range(per_node):
            v = rng.normal(size=2) * scale
            X.append(np.asarray(exp(jnp.asarray(point, jnp.float32), jnp.asarray(v, jnp.float32))))
            y.append(cls)
    return np.array(X, np.float32), np.array(y, np.int32)


def test_bound_keeps_the_tangent_model_accurate_on_a_hierarchy_in_the_ball():
    """Classes of a tree vary along the radial direction, in which a
    prototype sees all other classes. The default bound in the ball keeps
    each subspace near its prototype; the bounded model is as accurate as
    the unbounded one and as the model without a subspace."""
    manifold = HyperbolicPoincare(2)
    X, y = tree_samples(6, seed=1)
    Xt, yt = tree_samples(10, seed=2)
    settings = dict(manifold=manifold, n_prototypes_per_class=1, max_iter=200, lr=0.05, random_seed=0)

    def accuracy(model):
        return float(np.mean(np.asarray(model.fit(X, y).predict(Xt)) == yt))

    unbounded = accuracy(RiemannianSTNG(subspace_bound=None, **settings))
    bounded = accuracy(RiemannianSTNG(**settings))
    plain = accuracy(RiemannianSRNG(**settings))
    assert bounded > unbounded - 0.03
    assert bounded > plain - 0.03


def test_bound_is_kept_on_save_and_load_and_old_files_stay_unbounded(tmp_path):
    X, y = tree_samples(2, seed=3)
    manifold = HyperbolicPoincare(2)
    path = str(tmp_path / 'model.npz')

    model = RiemannianSTNG(manifold=manifold, max_iter=5, subspace_bound=0.7).fit(X, y)
    model.save(path)
    loaded = RiemannianSTNG.load(path)
    assert loaded.subspace_bound == 0.7
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(model.predict(X)))

    old = RiemannianSTNG(manifold=manifold, max_iter=5, subspace_bound=None).fit(X, y)
    old.save(path)
    data = dict(np.load(path, allow_pickle=False))
    metadata = json.loads(str(data['__metadata__']))
    del metadata['hyperparams']['subspace_bound']
    data['__metadata__'] = np.array(json.dumps(metadata))
    legacy = str(tmp_path / 'legacy.npz')
    np.savez_compressed(legacy, **data)
    loaded = RiemannianSTNG.load(legacy)
    assert loaded.subspace_bound is None
    np.testing.assert_array_equal(np.asarray(loaded.predict(X)), np.asarray(old.predict(X)))

    Xe, ye = blobs(4)
    euclidean = GTLVQ(subspace_dim=2, subspace_bound=0.5, max_iter=5).fit(Xe, ye)
    euclidean.save(path)
    loaded = GTLVQ.load(path)
    assert loaded.subspace_bound == 0.5
    np.testing.assert_array_equal(np.asarray(loaded.predict(Xe)), np.asarray(euclidean.predict(Xe)))


def one_class(seed):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(size=(40, 4)), rng.normal(size=(20, 4)) + 5.0])
    return X.astype(np.float32), np.array([1] * 40 + [0] * 20)


def images(seed):
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(2), 20)
    return (rng.normal(size=(40, 64)) + y[:, None]).astype(np.float32), y


EUCLIDEAN_TANGENT_MODELS = {
    'STNG': (lambda **kw: STNG(subspace_dim=2, max_iter=10, random_seed=0, **kw), blobs),
    'TCELVQ_NG': (lambda **kw: TCELVQ_NG(subspace_dim=2, max_iter=10, random_seed=0, **kw), blobs),
    'OCGTLVQ': (lambda **kw: OCGTLVQ(subspace_dim=2, max_iter=10, random_seed=0, **kw), one_class),
    'OCGTLVQ_NG': (lambda **kw: OCGTLVQ_NG(subspace_dim=2, max_iter=10, random_seed=0, **kw), one_class),
    'SVQOCC_T': (lambda **kw: SVQOCC_T(subspace_dim=2, max_iter=10, random_seed=0, **kw), one_class),
    'SiameseGTLVQ': (lambda **kw: SiameseGTLVQ(hidden_sizes=[8], latent_dim=3, subspace_dim=2,
                                               max_iter=10, random_seed=0, **kw), blobs),
    'ImageGTLVQ': (lambda **kw: ImageGTLVQ(input_shape=(8, 8, 1), channels=[4], kernel_sizes=[3],
                                           latent_dim=3, subspace_dim=2, max_iter=10,
                                           random_seed=0, **kw), images),
}


def output(model, X):
    if hasattr(model, 'decision_function'):
        return np.asarray(model.decision_function(X))
    return np.asarray(model.predict(X))


@pytest.mark.parametrize('name', sorted(EUCLIDEAN_TANGENT_MODELS))
def test_euclidean_tangent_models_train_and_predict_with_the_bound(name, tmp_path):
    """The other tangent models share the distance of GTLVQ. No bound is
    the default and leaves the model as it was: a bound that no coefficient
    reaches gives the same model. A small bound changes what is learned,
    and the bound travels with the saved model."""
    make, data = EUCLIDEAN_TANGENT_MODELS[name]
    X, y = data(5)
    assert make().subspace_bound is None

    plain = make().fit(X, y)
    never_reached = make(subspace_bound=1e6).fit(X, y)
    np.testing.assert_allclose(np.asarray(never_reached.prototypes_), np.asarray(plain.prototypes_), atol=1e-5)
    np.testing.assert_allclose(output(never_reached, X), output(plain, X), atol=1e-5)

    bounded = make(subspace_bound=0.01).fit(X, y)
    assert bounded.subspace_bound == 0.01
    assert not np.allclose(np.asarray(bounded.prototypes_), np.asarray(plain.prototypes_), atol=1e-4)

    path = str(tmp_path / 'model.npz')
    bounded.save(path)
    loaded = type(bounded).load(path)
    assert loaded.subspace_bound == 0.01
    np.testing.assert_allclose(output(loaded, X), output(bounded, X), atol=1e-6)


def test_positional_arguments_keep_their_meaning():
    """subspace_bound and tangent_norm stand behind the arguments the
    models had before, so a call with positional arguments means what it
    meant before the options existed."""
    assert GTLVQ(2, 5.0).beta == 5.0 and GTLVQ(2, 5.0).subspace_bound is None
    assert STNG(2, 5.0).beta == 5.0 and STNG(2, 5.0).subspace_bound is None
    model = RiemannianSTNG(SPD(3), 2, 5.0)
    assert model.beta == 5.0 and model.subspace_bound is None

    import inspect
    import prosemble.models as models
    found = 0
    for name in models.__all__:
        cls = getattr(models, name)
        if not inspect.isclass(cls):
            continue
        order = list(inspect.signature(cls.__init__).parameters)
        for option in ('tangent_norm', 'subspace_bound'):
            if option in order:
                found += 1
                assert order.index(option) > order.index('devices'), (name, option)
    # 14 classes with tangent_norm, 11 with subspace_bound in their own
    # signature (OCGTLVQ_NG hands it on to OCGTLVQ)
    assert found == 25
