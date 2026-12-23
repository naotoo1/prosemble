"""The thresholds of the SVQOCC variants start in the distance of the model.

A sample is accepted when its distance is below the threshold, so both have
to be measured alike. The relevance weights sum to 1: with d features the
Euclidean distance is d times the weighted one, and thresholds of that size
accept everything and get no gradient. The same holds for a matrix that maps
to a space of few dimensions.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.distance import tangent_residual
from prosemble.models import SVQOCC_LM, SVQOCC_M, SVQOCC_R, SVQOCC_T

MODELS = pytest.mark.parametrize('cls, settings', [
    (SVQOCC_R, {}), (SVQOCC_T, {}),
    (SVQOCC_M, {'latent_dim': 3}), (SVQOCC_LM, {'latent_dim': 3}),
], ids=['R', 'T', 'M', 'LM'])


@pytest.fixture(scope='module')
def shifted():
    """Outliers differ from the targets in 3 of 20 features."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 20))
    y = np.repeat([1, 0], [120, 80])
    X[y == 0, :3] += 4
    return jnp.asarray(X, dtype=jnp.float32), jnp.asarray(y)


@MODELS
def test_thresholds_start_at_the_mean_distance_of_the_targets(cls, settings, shifted):
    X, y = shifted
    model = cls(n_prototypes=3, target_label=1, **settings)
    _, params, _ = model._init_state(X, y, model.key)
    diff = X[y == 1][:, None, :] - params['prototypes'][None, :, :]
    if cls is SVQOCC_R:
        distances = jnp.sum(jax.nn.softmax(params['relevances']) * diff ** 2, axis=2)
    elif cls is SVQOCC_M:
        distances = jnp.sum((diff @ params['omega']) ** 2, axis=2)
    elif cls is SVQOCC_LM:
        distances = jnp.sum(jnp.einsum('nkd,kdl->nkl', diff, params['omegas']) ** 2, axis=2)
    else:
        residual = tangent_residual(diff, params['omegas'], model.subspace_bound)
        distances = jnp.sum(residual ** 2, axis=2)
    np.testing.assert_allclose(params['thetas'], distances.mean(axis=0), rtol=1e-5)


@MODELS
@pytest.mark.parametrize('cost_function', ['contrastive', 'brier', 'cross_entropy'])
def test_outliers_are_told_apart_in_many_dimensions(cls, settings, cost_function, shifted):
    X, y = shifted
    train, test = np.arange(0, 200, 2), np.arange(1, 200, 2)
    model = cls(n_prototypes=3, target_label=1, cost_function=cost_function,
                max_iter=200, **settings).fit(X[train], y[train])
    predicted, truth = np.asarray(model.predict(X[test])), np.asarray(y[test])
    assert np.mean(predicted[truth == 1] == 1) > 0.7
    assert np.mean(predicted[truth == 0] == 0) > 0.7
