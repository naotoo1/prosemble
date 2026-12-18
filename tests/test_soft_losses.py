"""The soft costs are exact, and keep their gradient, for any distance.

The reference values are computed in float64 with numpy from the
definitions, without any constant added inside a logarithm.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.losses import nllr_loss, ng_rslvq_loss, rslvq_loss

PROTO_LABELS = np.array([0, 0, 1, 1])
TARGETS = np.array([0, 1, 0])


def _distances(gap):
    """Three samples; the third lies `gap` nearer to the wrong class."""
    return np.array([
        [1.0, 2.0, 9.0, 12.0],
        [8.0, 6.0, 0.5, 3.0],
        [gap + 2.0, gap + 5.0, 2.0, 4.0],
    ])


def _logsumexp(a, axis=1):
    top = a.max(axis=axis, keepdims=True)
    return (top + np.log(np.exp(a - top).sum(axis=axis, keepdims=True))).squeeze(axis)


def _reference_rslvq(d, sigma, log_rank_weight=0.0):
    logits = -d.astype(np.float64) / (2.0 * sigma ** 2) + log_rank_weight
    same = TARGETS[:, None] == PROTO_LABELS[None, :]
    correct = _logsumexp(np.where(same, logits, -np.inf))
    return float(np.mean(_logsumexp(logits) - correct))


def _call(loss, d, **kwargs):
    return loss(jnp.asarray(d, jnp.float32), jnp.asarray(TARGETS),
                jnp.asarray(PROTO_LABELS), **kwargs)


@pytest.mark.parametrize('gap', [1.0, 60.0, 1e3, 1e5])
@pytest.mark.parametrize('sigma', [0.5, 1.0])
def test_rslvq_cost_is_exact_at_any_distance(gap, sigma):
    d = _distances(gap)
    np.testing.assert_allclose(
        _call(rslvq_loss, d, sigma=sigma), _reference_rslvq(d, sigma), rtol=1e-5)


def test_rslvq_keeps_the_gradient_of_a_sample_far_on_the_wrong_side():
    """d(cost)/d(distance) is 1/(2 sigma^2 n) times the share of the
    prototype among those of the correct class, minus its share among all.
    The third sample has distances (202, 205, 2, 4) and class 0."""
    grad = jax.grad(lambda d: _call(rslvq_loss, d, sigma=1.0))(
        jnp.asarray(_distances(200.0), jnp.float32))
    np.testing.assert_allclose(grad[2, 0], 0.5 / 3 / (1 + np.exp(-1.5)), rtol=1e-3)
    np.testing.assert_allclose(grad[2, 2], -0.5 / 3 / (1 + np.exp(-1.0)), rtol=1e-3)


@pytest.mark.parametrize('gap', [1.0, 60.0, 1e3])
def test_likelihood_ratio_cost_is_exact_where_the_wrong_class_has_weight(gap):
    """With P(wrong) far above the bound 1e-10 the cost is the plain ratio."""
    d = _distances(gap)[2:]
    logits = -d / 2.0
    same = TARGETS[2:, None] == PROTO_LABELS[None, :]
    expected = float(np.mean(_logsumexp(np.where(same, -np.inf, logits))
                             - _logsumexp(np.where(same, logits, -np.inf))))
    got = nllr_loss(jnp.asarray(d, jnp.float32), jnp.asarray(TARGETS[2:]),
                    jnp.asarray(PROTO_LABELS))
    np.testing.assert_allclose(got, expected, rtol=1e-5)
    grad = jax.grad(lambda x: nllr_loss(x, jnp.asarray(TARGETS[2:]),
                                        jnp.asarray(PROTO_LABELS)))(
        jnp.asarray(d, jnp.float32))
    assert abs(float(grad[0, 0])) > 0.1


def test_likelihood_ratio_cost_is_bounded_for_a_well_classified_sample():
    """The ratio may not grow without end: its logarithm stops at log(1e10)."""
    d = jnp.asarray([[0.0, 1.0, 500.0, 600.0]])
    value = nllr_loss(d, jnp.asarray([0]), jnp.asarray(PROTO_LABELS))
    np.testing.assert_allclose(value, -np.log(1e10), rtol=1e-5)


@pytest.mark.parametrize('gamma', [0.01, 0.5, 5.0])
@pytest.mark.parametrize('gap', [1.0, 60.0, 1e3])
def test_neural_gas_cost_is_exact_for_any_range(gamma, gap):
    d = _distances(gap)
    ranks = np.argsort(np.argsort(d, axis=1), axis=1)
    expected = _reference_rslvq(d, 1.0, log_rank_weight=-ranks / gamma)
    np.testing.assert_allclose(
        _call(ng_rslvq_loss, d, sigma=1.0, gamma=gamma), expected, rtol=1e-5)


def test_neural_gas_cost_is_the_rslvq_cost_for_a_large_range():
    d = _distances(3.0)
    np.testing.assert_allclose(
        _call(ng_rslvq_loss, d, sigma=1.0, gamma=1e6),
        _call(rslvq_loss, d, sigma=1.0), rtol=1e-5)


def test_neural_gas_cost_updates_only_misclassified_samples_for_a_small_range():
    grad = jax.grad(lambda d: _call(ng_rslvq_loss, d, sigma=1.0, gamma=0.01))(
        jnp.asarray(_distances(50.0), jnp.float32))
    np.testing.assert_allclose(grad[:2], 0.0, atol=1e-6)
    np.testing.assert_allclose(grad[2], [0.5 / 3, 0.0, -0.5 / 3, 0.0], atol=1e-6)


def test_costs_are_finite_when_every_prototype_has_the_class_of_the_sample():
    d = jnp.asarray([[1.0, 2.0]])
    for loss in (rslvq_loss, nllr_loss, ng_rslvq_loss):
        value, grad = jax.value_and_grad(
            lambda x: loss(x, jnp.asarray([0]), jnp.asarray([0, 0])))(d)
        assert np.isfinite(value) and np.all(np.isfinite(grad))


def test_matrix_rslvq_trains_on_unscaled_features():
    """Distances of the unscaled breast cancer data are of the order 1e5.
    With the capped logarithm the cost was flat there and training stopped
    after two epochs at the accuracy of the larger class."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from prosemble.models import MRSLVQ

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X.astype(np.float32), y, test_size=0.3, stratify=y, random_state=0)
    model = MRSLVQ(n_prototypes_per_class=2, max_iter=150, lr=0.01,
                   random_seed=0).fit(X_train, y_train)
    assert model.loss_history_[0] > 100.0
    assert model.loss_history_[int(model.n_iter_) - 1] < 0.5 * model.loss_history_[0]
    assert np.mean(np.asarray(model.predict(X_test)) == y_test) > 0.85
