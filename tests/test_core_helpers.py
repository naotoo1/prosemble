"""Helper functions of prosemble.core that the guide shows to users."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.competitions import knnc
from prosemble.core.curriculum import apply_curriculum_to_loss, curriculum_weights
from prosemble.core.data import padded_batches
from prosemble.core.optimizers import hypergradient_descent
from prosemble.core.regularization import (
    prototype_diversity_loss, prototype_diversity_loss_vectorized,
)
from prosemble.core.similarities import cosine_similarity_matrix


class TestKnnc:
    distances = jnp.asarray([[0.1, 0.2, 0.3, 5.0, 6.0],
                             [9.0, 8.0, 0.1, 0.2, 0.3]])
    labels = jnp.asarray([0, 0, 2, 2, 2])

    def test_number_of_classes_is_taken_from_the_labels(self):
        votes = knnc(self.distances, self.labels, k=3)
        np.testing.assert_array_equal(votes, [0, 2])
        np.testing.assert_array_equal(
            votes, knnc(self.distances, self.labels, k=3, n_classes=3))

    def test_compiled_code_is_told_to_give_the_number_of_classes(self):
        with pytest.raises(ValueError, match='n_classes'):
            jax.jit(lambda d, l: knnc(d, l, k=3))(self.distances, self.labels)
        compiled = jax.jit(lambda d, l: knnc(d, l, k=3, n_classes=3))
        np.testing.assert_array_equal(compiled(self.distances, self.labels), [0, 2])


def test_padded_batches_start_over_when_the_batch_is_larger_than_the_data():
    X = jnp.arange(6.0).reshape(3, 2)
    y = jnp.asarray([0, 1, 2])
    X_batches, y_batches = padded_batches(X, y, batch_size=8)
    assert X_batches.shape == (1, 8, 2)
    np.testing.assert_array_equal(y_batches[0], [0, 1, 2, 0, 1, 2, 0, 1])
    np.testing.assert_array_equal(X_batches[0, :, 0], [0, 2, 4, 0, 2, 4, 0, 2])


class TestDiversity:
    prototypes = jnp.asarray([[0.0, 0.0], [1.0, 0.5], [4.0, 4.0],
                              [4.5, 3.0], [3.0, 5.0]])
    labels = jnp.asarray([0, 0, 1, 1, 1])

    def _reference(self, sigma):
        w = np.asarray(self.prototypes, np.float64)
        total = 0.0
        for c in (0, 1):
            wc = w[np.asarray(self.labels) == c]
            sq = ((wc[:, None] - wc[None]) ** 2).sum(-1)
            kernel = np.exp(-sq / (2 * sigma ** 2)) + 1e-6 * np.eye(len(wc))
            total -= np.linalg.slogdet(kernel)[1]
        return total

    @pytest.mark.parametrize('sigma', [0.5, 2.0])
    def test_penalty_is_the_sum_of_the_class_log_determinants(self, sigma):
        value = prototype_diversity_loss(self.prototypes, self.labels, sigma_div=sigma)
        np.testing.assert_allclose(value, self._reference(sigma), rtol=1e-4)
        np.testing.assert_allclose(
            value,
            prototype_diversity_loss_vectorized(
                self.prototypes, self.labels, sigma_div=sigma,
                n_classes=2, max_protos_per_class=3),
            rtol=1e-4)

    def test_gradient_pushes_prototypes_of_a_class_apart(self):
        grad = jax.grad(lambda w: prototype_diversity_loss(w, self.labels))(self.prototypes)
        assert np.all(np.isfinite(grad))
        apart = self.prototypes[0] - self.prototypes[1]
        assert float(jnp.dot(-grad[0], apart)) > 0


class TestCurriculum:
    # GLVQ mu values lie between -1 and 1
    losses = jnp.asarray([-0.9, -0.6, -0.2, 0.1, 0.6])

    @pytest.mark.parametrize('mode', ['soft', 'linear'])
    @pytest.mark.parametrize('threshold', [-0.5, 0.0, 0.3])
    def test_weights_lie_in_0_1_and_fall_with_the_loss(self, mode, threshold):
        weights = np.asarray(curriculum_weights(self.losses, threshold, mode=mode))
        assert np.all((weights >= 0) & (weights <= 1))
        assert np.all(np.diff(weights) <= 0)
        np.testing.assert_array_equal(
            weights[np.asarray(self.losses) <= threshold], 1.0)

    def test_width_sets_the_scale_of_the_fall(self):
        weights = curriculum_weights(self.losses, -0.5, mode='soft', width=2.0)
        np.testing.assert_allclose(
            weights, np.exp(-np.maximum(np.asarray(self.losses) + 0.5, 0) / 2.0),
            rtol=1e-5)

    def test_weighted_loss_of_signed_losses_is_a_weighted_mean(self):
        value = float(apply_curriculum_to_loss(self.losses, iteration=0, max_iter=100))
        assert float(self.losses.min()) <= value <= float(self.losses.max())

    def test_schedule_is_used(self):
        losses = jnp.linspace(0.1, 2.0, 40)
        kwargs = dict(iteration=50, max_iter=100, init_percentile=0.1, mode='hard')
        linear = float(apply_curriculum_to_loss(losses, schedule='linear', **kwargs))
        exponential = float(apply_curriculum_to_loss(losses, schedule='exponential', **kwargs))
        # the exponential schedule has admitted fewer samples half-way
        assert exponential < linear
        with pytest.raises(ValueError, match='schedule'):
            apply_curriculum_to_loss(losses, schedule='step', **kwargs)


def test_hypergradient_descent_refuses_an_inner_optimizer_it_does_not_have():
    with pytest.raises(ValueError, match='sgd'):
        hypergradient_descent(inner_optimizer='adam')


def test_cosine_similarity_has_a_gradient_at_a_zero_row():
    X = jnp.asarray([[0.0, 0.0], [1.0, 2.0]])
    Y = jnp.asarray([[1.0, 0.0]])
    grad = jax.grad(lambda x: jnp.sum(cosine_similarity_matrix(x, Y)))(X)
    assert np.all(np.isfinite(grad))
    np.testing.assert_allclose(
        cosine_similarity_matrix(X, Y)[:, 0], [0.0, 1 / np.sqrt(5)], rtol=1e-6)
