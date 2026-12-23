"""Nearest prototype of the exponential kernel models far from the
prototypes, where the distances round to the same number or overflow."""

import jax.numpy as jnp
import numpy as np
import pytest

import prosemble.models as models
from prosemble.core.kernel import (
    exponential_kernel_distance_squared, exponential_kernel_winner_score,
)
from prosemble.core.manifolds import SPD


def _nearest(X, W, omega_hat):
    """Nearest prototype in extended precision, without the common term,
    and the gap to the second nearest relative to the terms."""
    X, W, O = (np.asarray(a, dtype=np.longdouble) for a in (X, W, omega_hat))
    a = np.sum((W @ O) ** 2, axis=1)[None, :]
    b = (X @ O) @ (W @ O).T
    g = np.exp(a) - 2 * np.exp(b)
    order = np.sort(g, axis=1)
    scale = np.exp(np.maximum(a, b)).max(axis=1)
    return np.argmin(g, axis=1), (order[:, 1] - order[:, 0]) / scale


def _data(classes=(0, 1, 2)):
    rng = np.random.default_rng(0)
    centres = np.array([[2.0, 0.0, 0.5], [-1.0, 2.0, 0.0], [-1.0, -2.0, -0.5]])
    X = np.concatenate([rng.normal(c, 0.5, size=(30, 3)) for c in centres])
    y = np.repeat(np.asarray(classes), 30)
    far = rng.normal(size=(200, 3))
    far *= np.repeat([3.0, 30.0, 60.0, 200.0], 50)[:, None] / np.linalg.norm(
        far, axis=1, keepdims=True)
    return X.astype('float32'), y, far.astype('float32')


def _fitted(name, **kwargs):
    X, y, far = _data()
    kwargs = {'max_iter': 20, 'random_seed': 0, 'omega_hat_scale': 0.3, **kwargs}
    if name.startswith('OC'):
        model = getattr(models, name)(n_prototypes=4, target_label=0, **kwargs)
        model.fit(X, (y != 0).astype(int))
    else:
        model = getattr(models, name)(n_prototypes_per_class=2, **kwargs)
        model.fit(X, y)
    return model, far


@pytest.mark.parametrize('scale', [0.01, 0.3, 1.0, 5.0])
def test_score_has_the_order_of_the_distance(scale):
    rng = np.random.default_rng(1)
    W = rng.normal(size=(12, 4)).astype('float32')
    X = (rng.normal(size=(400, 4))
         * np.exp(rng.uniform(-3, 4, size=(400, 1)))).astype('float32')
    omega = (scale * np.eye(4) + 0.1 * scale * rng.normal(size=(4, 4))).astype('float32')
    score = np.asarray(exponential_kernel_winner_score(X, W, omega))
    assert np.isfinite(score).all()
    nearest, gap = _nearest(X, W, omega)
    clear = gap > 1e-4
    assert clear.sum() > 20
    np.testing.assert_array_equal(score.argmin(1)[clear], nearest[clear])


@pytest.mark.parametrize('name', ['DKGMLVQ', 'DKGMLVQ_NG'])
def test_far_samples_go_to_the_nearest_prototype(name):
    model, far = _fitted(name)
    distances = np.asarray(exponential_kernel_distance_squared(
        far, model.prototypes_, model.omega_hat_))
    tied = ~(np.sum(distances == distances.min(1, keepdims=True), axis=1) == 1)
    assert tied.sum() > 50           # the case under test
    nearest, gap = _nearest(far, model.prototypes_, model.omega_hat_)
    clear = gap > 1e-4
    labels = np.asarray(model.prototype_labels_)[nearest]
    np.testing.assert_array_equal(np.asarray(model.predict(far))[clear], labels[clear])
    ratios = np.asarray(model.prototype_win_ratios(far[clear], labels[clear]))
    np.testing.assert_allclose(
        ratios, np.bincount(nearest[clear], minlength=len(ratios)) / clear.sum(), atol=1e-6)


@pytest.mark.parametrize('name', ['OCDKGMLVQ', 'OCDKGMLVQ_NG'])
def test_one_class_uses_the_threshold_of_the_nearest_prototype(name):
    model, far = _fitted(name)
    nearest, gap = _nearest(far, model.prototypes_, model.omega_hat_)
    idx, _ = model._nearest_kernel_distance(
        model.prototypes_, model.omega_hat_, jnp.asarray(far))
    np.testing.assert_array_equal(np.asarray(idx)[gap > 1e-4], nearest[gap > 1e-4])
    score = np.asarray(model.decision_function(far))
    assert np.isfinite(score).all()
    assert (score[-50:] < 1e-3).all()


@pytest.mark.parametrize('name', ['DKGMLVQ', 'DKGMLVQ_NG', 'OCDKGMLVQ', 'OCDKGMLVQ_NG'])
def test_onnx_takes_the_same_winner(name):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    model, far = _fitted(name)
    session = ort.InferenceSession(
        model.export_onnx(batch_size=-1).SerializeToString())
    X = np.concatenate([_data()[0], far])
    out = session.run(None, {'X': X})[0]
    np.testing.assert_array_equal(out, np.asarray(model.predict(X)))


def test_labels_are_decoded():
    X, _, far = _data()
    y = np.repeat([10, 5, 7], 30)
    model = models.DKGMLVQ(max_iter=5, random_seed=0)
    model.fit(X, y)
    assert set(np.asarray(model.predict(far))) <= {5, 7, 10}


@pytest.mark.parametrize('name', [
    'RiemannianDKGMLVQ', 'RiemannianDKMSMNG', 'RiemannianDKMSLNG',
    'RiemannianDKMSTNG'])
def test_far_points_of_the_riemannian_models(name):
    """Beyond an exponent of 20 every distance is e^20 - 1."""
    rng = np.random.default_rng(0)
    centres = [np.diag([4.0, 1.0]), np.diag([1.0, 4.0])]
    X = np.stack([c * np.exp(0.2 * rng.normal()) for c in centres for _ in range(15)])
    y = np.repeat([1, 0], 15)
    model = getattr(models, name)(
        manifold=SPD(2), n_prototypes_per_class=1, max_iter=5, random_seed=0,
        omega_hat_scale=1.0)
    model.fit(X.reshape(30, 4).astype('float32'), y)
    far = np.stack([np.diag([np.exp(s * 6.0), np.exp(-s * 6.0)]) for s in (1.0, -1.0)])
    far = jnp.asarray(far.reshape(2, 4), dtype=jnp.float32)
    exponent = np.asarray(model._tangent_exponent(far))
    assert (exponent > 20.0).all()
    labels = np.asarray(model.prototype_labels_)[exponent.argmin(1)]
    np.testing.assert_array_equal(model.predict(far), labels)
    assert set(labels) == {0, 1}
