"""Every output of a classifier uses the distance the model was trained with.

A model with a learned metric, a backbone, a kernel or a manifold measures
distances in its own way. ``predict`` did; the class probabilities, the win
ratios, the confidence of the reject option and the exported function used
the plain distance of the base class, and GRLVQ and SRNG predicted without
their relevances.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.models import GRLVQ, SRNG
from prosemble.models.prototype_base import SupervisedPrototypeModel

from .test_save_load_all_models import fitted, model_classes

# CBC decides by reasoning over classless components, not by a nearest
# prototype, so there is no winner to compare with.
NOT_NEAREST_PROTOTYPE = {'CBC', 'ImageCBC'}


def classifiers():
    return [cls for cls in model_classes()
            if issubclass(cls, SupervisedPrototypeModel)
            and not hasattr(cls, 'decision_function')
            and cls.__name__ not in NOT_NEAREST_PROTOTYPE]


@pytest.mark.parametrize('cls', classifiers(), ids=lambda cls: cls.__name__)
def test_probabilities_win_ratios_and_confidence_follow_predict(cls):
    model, X, fit_with = fitted(cls)
    y = np.asarray(fit_with[1])
    classes = np.asarray(model.classes_)
    predicted = np.asarray(model.predict(X))
    labels = np.asarray(model.prototype_labels_)

    # the recipes use one prototype per class, so the nearest prototype in
    # the trained distance decides, for the soft models too
    distances = np.asarray(model._compute_distances_for_rejection(jnp.asarray(X, dtype=jnp.float32)))
    np.testing.assert_array_equal(classes[labels[distances.argmin(1)]], predicted)

    # a sample at the same distance from two classes has no winner to agree on
    by_class = np.sort(np.stack([distances[:, labels == c].min(1) for c in range(len(classes))], 1), 1)
    decided = by_class[:, 1] - by_class[:, 0] > 1e-6 * (1.0 + by_class[:, 0])

    proba = np.asarray(model.predict_proba(X))
    np.testing.assert_array_equal(classes[proba.argmax(1)][decided], predicted[decided])

    wins = np.asarray(model.prototype_win_ratios(X, y))
    np.testing.assert_allclose(wins.sum(), np.mean(predicted == y), atol=1e-6)

    if hasattr(model, 'confidence'):
        assert (np.asarray(model.confidence(X))[decided] > 0).all()


@pytest.mark.parametrize('name', [
    'GLVQ', 'GRLVQ', 'GMLVQ', 'LGMLVQ', 'GTLVQ', 'SMNG', 'SCMNG', 'TCELVQ_NG',
    'MRSLVQ', 'DKGMLVQ', 'DKMRSLVQ', 'WGMLVQ', 'WMRSLVQ', 'SiameseGMLVQ',
    'ImageGLVQ', 'LVQMLN', 'PLVQ', 'RiemannianSMNG', 'RiemannianDKGMLVQ',
    'RiemannianMRSLVQ',
])
def test_the_exported_function_predicts_like_the_model(name):
    cls = next(c for c in classifiers() if c.__name__ == name)
    model, X, _ = fitted(cls)
    exported = model.export_predict(batch_size=len(X))
    np.testing.assert_array_equal(
        np.asarray(exported.call(np.asarray(X, dtype=np.float32))),
        np.asarray(model.predict(X)))


@pytest.mark.parametrize('cls', [GRLVQ, SRNG])
def test_relevance_models_predict_with_their_relevances(cls):
    """With all relevance on the first feature the second one must not
    count, however large it is."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    model = cls(max_iter=3, random_seed=0).fit(X, y)
    model.prototypes_ = jnp.asarray([[-1.0, 50.0], [1.0, -50.0]])
    model.prototype_labels_ = jnp.asarray([0, 1])
    model.relevances_ = jnp.asarray([1.0, 0.0])
    np.testing.assert_array_equal(np.asarray(model.predict(X)), y)
    np.testing.assert_array_equal(np.asarray(model.predict_proba(X)).argmax(1), y)
