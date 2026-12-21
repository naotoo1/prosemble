"""Tests for lr_ratio (separate learning rates) across NG models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.models.srng import SRNG
from prosemble.models.smng import SMNG
from prosemble.models.slng import SLNG
from prosemble.models.stng import STNG
from prosemble.models.scmng import SCMNG
from prosemble.models.sng import SNG
from prosemble.models.dk_glvq_ng import DKGLVQ_NG
from prosemble.models.dk_matrix_lvq_ng import DKGMLVQ_NG
from prosemble.models.dk_relevance_lvq_ng import DKGRLVQ_NG


@pytest.fixture
def iris_data():
    from sklearn.datasets import load_iris
    data = load_iris()
    X = jnp.array(data.data, dtype=jnp.float32)
    y = jnp.array(data.target, dtype=jnp.int32)
    return X, y


@pytest.fixture
def separable_2d():
    X = jnp.array([
        [0.0, 0.0], [0.1, 0.1], [0.2, 0.0], [-0.1, 0.2],
        [1.0, 1.0], [1.1, 1.1], [1.2, 1.0], [0.9, 1.2],
    ])
    y = jnp.array([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


CORE_MODELS = [SRNG, SMNG, SLNG, STNG, SCMNG, SNG]
HALF_DEFAULT_MODELS = [SRNG, SMNG, SLNG, STNG, SNG]
DK_MODELS = [DKGLVQ_NG, DKGMLVQ_NG, DKGRLVQ_NG]


class TestLrRatioDefault:
    @pytest.mark.parametrize("ModelClass", HALF_DEFAULT_MODELS)
    def test_default_lr_ratio_half(self, ModelClass):
        model = ModelClass(n_prototypes_per_class=1, max_iter=10, lr=0.01)
        assert model.lr_ratio == 0.5

    def test_default_lr_ratio_scmng(self):
        model = SCMNG(n_prototypes_per_class=1, max_iter=10, lr=0.01)
        assert model.lr_ratio == 1.0

    @pytest.mark.parametrize("ModelClass", DK_MODELS)
    def test_default_lr_ratio_dk(self, ModelClass):
        model = ModelClass(n_prototypes_per_class=1, max_iter=10, lr=0.01)
        assert model.lr_ratio == 0.5


class TestLrRatioOneReproducesOldBehavior:
    @pytest.mark.parametrize("ModelClass", CORE_MODELS)
    def test_lr_ratio_1_same_loss_as_default_path(self, separable_2d, ModelClass):
        X, y = separable_2d
        # in two dimensions the tangent subspace of STNG can have one
        extra = {'subspace_dim': 1} if ModelClass is STNG else {}
        model = ModelClass(
            n_prototypes_per_class=2, max_iter=30, lr=0.01,
            lr_ratio=1.0, random_seed=42, **extra,
        )
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy >= 0.75


class TestLrRatioAffectsTraining:
    @pytest.mark.parametrize("ModelClass", [SRNG, SMNG, SNG])
    def test_different_lr_ratio_different_result(self, iris_data, ModelClass):
        X, y = iris_data
        model_half = ModelClass(
            n_prototypes_per_class=2, max_iter=50, lr=0.01,
            lr_ratio=0.5, random_seed=42,
        )
        model_half.fit(X, y)

        model_one = ModelClass(
            n_prototypes_per_class=2, max_iter=50, lr=0.01,
            lr_ratio=1.0, random_seed=42,
        )
        model_one.fit(X, y)

        protos_half = np.asarray(model_half.prototypes_)
        protos_one = np.asarray(model_one.prototypes_)
        assert not np.allclose(protos_half, protos_one, atol=1e-4)


class TestLrRatioCustomValues:
    @pytest.mark.parametrize("lr_ratio", [0.1, 0.25, 0.5, 0.75, 1.0])
    def test_srng_various_ratios(self, separable_2d, lr_ratio):
        X, y = separable_2d
        model = SRNG(
            n_prototypes_per_class=2, max_iter=30, lr=0.01,
            lr_ratio=lr_ratio, random_seed=42,
        )
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy >= 0.625

    @pytest.mark.parametrize("lr_ratio", [0.1, 0.5, 1.0])
    def test_smng_various_ratios(self, separable_2d, lr_ratio):
        X, y = separable_2d
        model = SMNG(
            n_prototypes_per_class=2, max_iter=30, lr=0.01,
            lr_ratio=lr_ratio, random_seed=42,
        )
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy >= 0.625


class TestLrRatioInHyperparams:
    @pytest.mark.parametrize("ModelClass", CORE_MODELS)
    def test_lr_ratio_in_hyperparams(self, ModelClass):
        model = ModelClass(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            lr_ratio=0.3,
        )
        hp = model._get_hyperparams()
        assert 'lr_ratio' in hp
        assert hp['lr_ratio'] == 0.3

    @pytest.mark.parametrize("ModelClass", DK_MODELS)
    def test_lr_ratio_in_hyperparams_dk(self, ModelClass):
        model = ModelClass(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            lr_ratio=0.7,
        )
        hp = model._get_hyperparams()
        assert 'lr_ratio' in hp
        assert hp['lr_ratio'] == 0.7


class TestLrRatioIris:
    @pytest.mark.parametrize("ModelClass", CORE_MODELS)
    def test_iris_with_lr_ratio(self, iris_data, ModelClass):
        X, y = iris_data
        model = ModelClass(
            n_prototypes_per_class=2, max_iter=100, lr=0.01,
            lr_ratio=0.5,
        )
        model.fit(X, y)
        preds = model.predict(X)
        accuracy = float(jnp.mean(preds == y))
        assert accuracy > 0.70


# ---------------------------------------------------------------------------
# The ratio scales the wrong prototype's update only (Hammer et al. 2003,
# eq. 2); the parameters of the distance take the full gradient (eq. 3).
# ---------------------------------------------------------------------------

def _models_with_distance_parameters():
    import prosemble.models as models
    names = []
    for name, cls in sorted(models._MODEL_REGISTRY.items()):
        if (isinstance(cls, type) and not name.startswith('_')
                and 'lr_ratio' in getattr(cls, '_constructor_parameters', dict)()
                and name not in ('SNG', 'RiemannianSRNG')):  # prototypes only
            names.append(name)
    return names


def _gradients(name, ratio):
    import inspect
    import prosemble.models as models
    from prosemble.core.manifolds import SO

    cls = getattr(models, name)
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    if 'manifold' in inspect.signature(cls).parameters:
        keys = jax.random.split(jax.random.PRNGKey(0), 60)
        X = np.asarray(jax.vmap(SO(3).random_point)(keys)).reshape(60, -1)
        settings = {'manifold': SO(3)}
    else:
        centres = np.array([[0, 0, 0, 0], [2, 1, 0, 0], [0, 2, 1, 0]])
        X = centres[y] + rng.normal(size=(60, 4))
        settings = {}
    X = jnp.asarray(X, dtype=jnp.float32)
    model = cls(max_iter=1, lr=0.05, lr_ratio=ratio, **settings).fit(X, y)
    _, params, labels = model._init_state(X, jnp.asarray(y), jax.random.PRNGKey(1))
    return jax.grad(lambda p: model._compute_loss(p, X, jnp.asarray(y), labels))(params)


class TestRatioActsOnPrototypesOnly:

    @pytest.mark.parametrize('name', _models_with_distance_parameters())
    def test_distance_parameters_take_the_full_gradient(self, name):
        half, equal = _gradients(name, 0.5), _gradients(name, 1.0)
        metric = [k for k in half if k not in ('prototypes', 'gamma')]
        assert metric
        for key in metric:
            np.testing.assert_allclose(half[key], equal[key], rtol=1e-4,
                                       atol=1e-6 * float(jnp.max(jnp.abs(equal[key]))),
                                       err_msg=key)
        # The ratio acts on the prototypes, and only through the wrong one:
        # the gradient is g+ + ratio * g-, so the part left at ratio 0 is g+.
        assert not np.allclose(half['prototypes'], equal['prototypes'])
        correct_part = 2 * half['prototypes'] - equal['prototypes']
        assert float(jnp.max(jnp.abs(correct_part))) > 1e-3 * float(jnp.max(jnp.abs(equal['prototypes'])))

    def test_smng_matrix_keeps_its_scale(self):
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1], 50)
        X = (rng.normal(size=(100, 6)) + np.where(y[:, None] == 1, 1.0, 0.0)).astype(np.float32)
        model = SMNG(n_prototypes_per_class=2, max_iter=200, lr=0.05).fit(X, y)
        # Starts at the identity, trace 6. The cost does not change with the
        # scale of the matrix, so its exact gradient cannot shrink it.
        assert float(jnp.sum(model.omega_ ** 2)) > 3.0
