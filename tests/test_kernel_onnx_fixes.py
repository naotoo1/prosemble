"""Gaussian kernel winners far from the prototypes, the DKHeskesSOM update,
the ONNX decision of IPCM and IPCM2, and a jit-safe diversity penalty."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine

from prosemble.core.activations import sigmoid_beta
from prosemble.core.manifolds import SO
from prosemble.core.regularization import prototype_diversity_loss
from prosemble.models import (
    DKGLVQ, DKGLVQ_NG, DKGRLVQ, DKGRLVQ_NG, GLVQ, HeskesSOM, IPCM, IPCM2,
    OCDKGLVQ, OCDKGLVQ_NG, OCDKGRLVQ, RiemannianDKGLVQ,
)
from prosemble.models.dk_heskes_som import DKHeskesSOM


def _standardised(X):
    X = np.asarray(X, dtype=np.float64)
    return ((X - X.mean(0)) / X.std(0)).astype(np.float32)


@pytest.fixture(scope='module')
def iris():
    X, y = load_iris(return_X_y=True)
    return _standardised(X), y


def _far_beyond_class(X, y, label, factor=10.0, n=20, seed=0):
    """Points ``factor`` times the data scale beyond the mean of a class."""
    centre = X[y == label].mean(0)
    direction = centre - X.mean(0)
    noise = np.random.default_rng(seed).normal(size=(n, X.shape[1]))
    return (centre + factor * direction + noise).astype(np.float32)


def _onnx_predict(model, X):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    session = ort.InferenceSession(
        model.export_onnx(batch_size=-1).SerializeToString())
    return session.run(None, {'X': np.asarray(X, dtype=np.float32)})[0]


def _exponents(model, X):
    """s_k = sum_j lambda_j (x_j - w_kj)^2 / 2 sigma_k^2, in float64."""
    W = np.asarray(model.prototypes_, dtype=np.float64)
    sigmas = np.maximum(np.asarray(model.sigmas_, dtype=np.float64),
                        model.sigma_min)
    lam = np.ones(W.shape[1])
    if getattr(model, 'relevances_', None) is not None:
        r = np.asarray(model.relevances_, dtype=np.float64)
        lam = np.exp(r - r.max()) / np.exp(r - r.max()).sum()
    sq = ((np.asarray(X, np.float64)[:, None, :] - W[None]) ** 2 * lam).sum(2)
    return sq / (2.0 * sigmas ** 2)


# ---------------------------------------------------------------------------
# 1. Gaussian kernel distance rounds to 2 far from all prototypes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('cls', [DKGLVQ, DKGRLVQ, DKGLVQ_NG, DKGRLVQ_NG])
def test_far_points_go_to_the_nearest_prototype_in_the_kernel(iris, cls):
    X, y = iris
    model = cls(n_prototypes_per_class=2, max_iter=30).fit(X, y)
    far = _far_beyond_class(X, y, label=2)

    # the kernel distances of the far points are all 2.0 in float32
    distances = np.asarray(model._compute_distances_for_rejection(far))
    assert np.all(distances == 2.0) or cls in (DKGRLVQ, DKGRLVQ_NG)

    exponents = _exponents(model, far)
    expected = np.asarray(model.prototype_labels_)[exponents.argmin(1)]
    assert np.all(expected == 2)
    np.testing.assert_array_equal(np.asarray(model.predict(far)), expected)
    np.testing.assert_array_equal(_onnx_predict(model, far), expected)
    # the confidence of the reject option is still computed from the
    # distances, and the reject decision follows predict
    rejected = model.predict_with_rejection(far, threshold=-1.0)
    np.testing.assert_array_equal(np.asarray(rejected), expected)

    wins = np.asarray(model.prototype_win_ratios(far, expected))
    nearest = exponents.argmin(1)
    np.testing.assert_allclose(
        wins, np.bincount(nearest, minlength=len(wins)) / len(far))


def test_far_points_onnx_with_reject_option(iris):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from prosemble.core.onnx_export import export_onnx
    X, y = iris
    model = DKGLVQ(n_prototypes_per_class=2, max_iter=30).fit(X, y)
    far = _far_beyond_class(X, y, label=2)
    onnx_model = export_onnx(model, batch_size=-1, reject_threshold=-1.0)
    session = ort.InferenceSession(onnx_model.SerializeToString())
    predictions, confidence = session.run(None, {'X': far})
    np.testing.assert_array_equal(predictions, np.asarray(model.predict(far)))
    np.testing.assert_allclose(confidence, np.asarray(model.confidence(far)),
                               atol=1e-6)


@pytest.mark.parametrize('cls', [OCDKGLVQ, OCDKGRLVQ, OCDKGLVQ_NG])
def test_one_class_kernel_uses_threshold_of_nearest_prototype(iris, cls):
    X, y = iris
    model = cls(n_prototypes=3, target_label=1, max_iter=20).fit(X, y)
    W = np.asarray(model.prototypes_)
    thetas = np.asarray(model.thetas_, dtype=np.float64)
    noise = np.random.default_rng(1).normal(size=(10, W.shape[1]))
    # far beyond a prototype other than the first, so that the nearest
    # prototype and its threshold are not those of the first one
    for k in range(1, len(W)):
        direction = (W[k] - W.mean(0)) / np.linalg.norm(W[k] - W.mean(0))
        # ten times the scale of the (standardised) data from prototype k
        far = (W[k] + 10.0 * np.sqrt(W.shape[1]) * direction + 0.1 * noise
               ).astype(np.float32)
        exponents = _exponents(model, far)
        nearest = exponents.argmin(1)
        if np.all(nearest == k) and thetas[k] != thetas[0]:
            break
    else:
        pytest.fail('no prototype other than the first is nearest')

    d = 2.0 * (1.0 - np.exp(-exponents[np.arange(len(far)), nearest]))
    theta = thetas[nearest]
    mu = (d - theta) / (d + theta + 1e-10)
    expected = 1.0 - 1.0 / (1.0 + np.exp(-model.beta * mu))
    np.testing.assert_allclose(
        np.asarray(model.decision_function(far)), expected, atol=1e-6)
    np.testing.assert_array_equal(
        _onnx_predict(model, far), np.asarray(model.predict(far)))


def test_one_class_kernel_ng_ranks_on_the_exponent(iris):
    X, y = iris
    model = OCDKGLVQ_NG(n_prototypes=3, target_label=1, max_iter=5).fit(X, y)
    # one bandwidth for all prototypes: far away, the order of the
    # exponents is then that of the Euclidean distances
    model.sigmas_ = jnp.ones_like(model.sigmas_)
    W = np.asarray(model.prototypes_)
    # beyond the outermost prototype other than the first
    k = 1 + np.argmax(np.linalg.norm(W[1:] - W.mean(0), axis=1))
    direction = (W[k] - W.mean(0)) / np.linalg.norm(W[k] - W.mean(0))
    far = (W[k] + 10.0 * np.sqrt(W.shape[1]) * direction
           ).astype(np.float32)[None]
    params = {'prototypes': model.prototypes_, 'sigmas': model.sigmas_,
              'radii': model.radii_, 'gamma': jnp.asarray(0.5)}
    y_far = jnp.asarray([model._non_target_label])
    loss = float(model._compute_loss(params, jnp.asarray(far), y_far, None))

    exponents = _exponents(model, far)[0]
    ranks = np.argsort(np.argsort(exponents))
    h = np.exp(-ranks / (0.5 + 1e-10))
    h = h / (h.sum() + 1e-10)
    theta = np.asarray(model._recover_thetas(params), dtype=np.float64)
    d = 2.0 * (1.0 - np.exp(-exponents))
    mu = -(d - theta) / (d + theta + 1e-10)
    transfer = model.transfer_fn or sigmoid_beta
    cost = np.asarray(transfer(jnp.asarray(mu + model.margin), model.beta))
    assert ranks[0] != 0
    assert loss == pytest.approx(float(np.sum(h * cost)), rel=1e-5)


def test_riemannian_kernel_winner_when_the_kernel_saturates():
    manifold = SO(3)
    keys = jax.random.split(jax.random.PRNGKey(0), 20)
    X = jnp.stack([manifold.random_point(k) for k in keys]).reshape(20, -1)
    y = jnp.array([0] * 10 + [1] * 10)
    model = RiemannianDKGLVQ(
        manifold=manifold, n_prototypes_per_class=2, max_iter=3).fit(X, y)
    keys = jax.random.split(jax.random.PRNGKey(1), 20)
    X = jnp.stack([manifold.random_point(k) for k in keys]).reshape(20, -1)
    # bandwidths so narrow that every kernel distance rounds to 2
    model.sigmas_ = jnp.full(model.prototypes_.shape[0], 0.01)
    assert np.all(np.asarray(model._compute_distances_for_rejection(X)) == 2.0)

    W = model.prototypes_.reshape(-1, 3, 3)
    geodesic = np.array([[float(manifold.distance(x.reshape(3, 3), w))
                          for w in W] for x in X])
    expected = np.asarray(model.prototype_labels_)[geodesic.argmin(1)]
    assert len(np.unique(expected)) == 2
    np.testing.assert_array_equal(np.asarray(model.predict(X)), expected)


# ---------------------------------------------------------------------------
# 2. DKHeskesSOM follows the gradient of the kernel distance
# ---------------------------------------------------------------------------

def _heskes_weights(model, X):
    grid = model._grid_positions
    grid_sq = jnp.sum((grid[:, None] - grid[None]) ** 2, axis=2)
    h = jnp.exp(-grid_sq / (2.0 * model.sigma_final ** 2))
    d = model._kernel_distances(X, model.prototypes_)
    return np.asarray(h[:, jnp.argmin(d @ h, axis=1)].T, dtype=np.float64)


@pytest.mark.parametrize('use_scan', [True, False])
def test_dk_heskes_som_prototypes_are_stationary_for_kernel_energy(
        iris, use_scan):
    X, _ = iris
    model = DKHeskesSOM(grid_height=3, grid_width=3, kernel_sigma=1.0,
                        sigma_init=0.5, sigma_final=0.5, max_iter=200,
                        epsilon=0.0, use_scan=use_scan).fit(X)
    W = np.asarray(model.prototypes_, dtype=np.float64)
    Xd = X.astype(np.float64)
    h = _heskes_weights(model, X)
    kappa = np.exp(-((Xd[:, None] - W[None]) ** 2).sum(2) / 2.0)
    # batch gradient of the kernel Heskes energy, up to the factor 2/sigma^2:
    # sum_x h(k, c*(x)) kappa(x, w_k) (x - w_k) = 0 at the fixed point
    weights = h * kappa
    residual = weights.T @ Xd - weights.sum(0)[:, None] * W
    scale = weights.T @ np.abs(Xd) + weights.sum(0)[:, None] * np.abs(W)
    assert np.max(np.abs(residual) / scale) < 1e-4


def test_dk_heskes_som_wide_kernel_is_heskes_som(iris):
    X, _ = iris
    kwargs = dict(grid_height=3, grid_width=3, max_iter=30)
    heskes = HeskesSOM(**kwargs).fit(X)
    kernel = DKHeskesSOM(kernel_sigma=100.0, **kwargs).fit(X)
    np.testing.assert_allclose(np.asarray(kernel.prototypes_),
                               np.asarray(heskes.prototypes_), atol=1e-3)


def test_dk_heskes_som_keeps_a_prototype_without_weight():
    model = DKHeskesSOM(grid_height=1, grid_width=2, kernel_sigma=0.1)
    X = jnp.zeros((4, 2))
    prototypes = jnp.array([[0.1, 0.0], [50.0, 50.0]])
    h_weights = jnp.array([[1.0, 0.0]] * 4)
    new = np.asarray(model._batch_update(X, prototypes, h_weights))
    np.testing.assert_allclose(new, [[0.0, 0.0], [50.0, 50.0]])


# ---------------------------------------------------------------------------
# 3. ONNX export of IPCM and IPCM2 reproduces predict
# ---------------------------------------------------------------------------

def _datasets():
    rng = np.random.default_rng(0)
    return {
        'iris': _standardised(load_iris(return_X_y=True)[0]),
        'wine': _standardised(load_wine(return_X_y=True)[0]),
        'random': _standardised(rng.normal(size=(200, 5))),
    }


@pytest.mark.parametrize('cls', [IPCM, IPCM2])
@pytest.mark.parametrize('kwargs', [{}, {'fuzzifier': 1.5, 'tipifier': 3.0}])
def test_ipcm_onnx_equals_predict(cls, kwargs):
    for name, X in _datasets().items():
        model = cls(n_clusters=3, max_iter=50, **kwargs).fit(X)
        np.testing.assert_array_equal(
            _onnx_predict(model, X), np.asarray(model.predict(X)),
            err_msg=name)


# ---------------------------------------------------------------------------
# 4. prototype_diversity_loss under jit
# ---------------------------------------------------------------------------

def _diversity_per_class(prototypes, labels, sigma_div):
    """The penalty summed class by class (the former implementation)."""
    prototypes = jnp.asarray(prototypes)
    total = 0.0
    for c in np.unique(labels):
        W = prototypes[np.asarray(labels) == c]
        if len(W) < 2:
            continue
        sq = jnp.sum((W[:, None] - W[None]) ** 2, axis=2)
        K = jnp.exp(-sq / (2.0 * sigma_div ** 2)) + 1e-6 * jnp.eye(len(W))
        total = total - jnp.linalg.slogdet(K)[1]
    return float(total)


@pytest.mark.parametrize('labels', [
    [0, 0, 1, 1, 2, 2],
    [0, 0, 0, 1, 1, 2],          # unequal sizes, one class of one prototype
    [2, 0, 1, 0, 2, 2, 1],       # interleaved
    [0, 1, 2],                   # one prototype per class
])
@pytest.mark.parametrize('sigma_div', [0.5, 2.0])
def test_diversity_loss_under_jit_equals_per_class_sum(labels, sigma_div):
    labels = np.asarray(labels)
    W = jax.random.normal(jax.random.PRNGKey(3), (len(labels), 4))
    value = jax.jit(prototype_diversity_loss, static_argnums=2)(
        W, jnp.asarray(labels), sigma_div)
    assert float(value) == pytest.approx(
        _diversity_per_class(W, labels, sigma_div), rel=1e-5, abs=1e-6)


def test_glvq_with_diversity_penalty_trains_in_compiled_loop(iris):
    X, y = iris

    class DiverseGLVQ(GLVQ):
        def _compute_loss(self, params, X, y, proto_labels):
            return super()._compute_loss(params, X, y, proto_labels) + (
                0.01 * prototype_diversity_loss(
                    params['prototypes'], proto_labels))

    model = DiverseGLVQ(n_prototypes_per_class=2, max_iter=20,
                        use_scan=True).fit(X, y)
    assert np.isfinite(model.loss_)
    assert np.mean(np.asarray(model.predict(X)) == y) > 0.8


def test_dk_kohonen_som_bmu_of_far_samples(iris):
    # With one bandwidth the nearest unit in the kernel distance is the
    # nearest unit in the Euclidean distance; far from the map the kernel
    # distance rounds to 2 for every unit and the first unit won.
    from prosemble.models import DKKohonenSOM
    X, _ = iris
    model = DKKohonenSOM(grid_height=3, grid_width=3, kernel_sigma=0.5,
                         max_iter=10, random_seed=0).fit(X)
    far = X[::15] * 10.0
    prototypes = np.asarray(model.prototypes_)
    nearest = ((far[:, None, :] - prototypes[None]) ** 2).sum(-1).argmin(1)
    assert np.any(nearest != 0)
    np.testing.assert_array_equal(
        np.asarray(model.bmu_map(far)),
        np.asarray(model._grid_positions)[nearest])
