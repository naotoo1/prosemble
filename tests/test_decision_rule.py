"""decision_rule of the soft prototype classifiers: the label of the
nearest prototype or of the largest class posterior."""

import jax.numpy as jnp
import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

from prosemble.core.manifolds import SO

from prosemble.models import (
    DKRSLVQ, LMRSLVQ, LMRSLVQ_NG, MRSLVQ, MRSLVQ_NG, RSLVQ, RSLVQ_NG, SLVQ,
    WRSLVQ, DKMRSLVQ, DKLMRSLVQ, WMRSLVQ, WLMRSLVQ, SoftDTWRSLVQ,
    SoftDTWMRSLVQ, RiemannianRSLVQ, RiemannianMRSLVQ,
)

CLASSIC = [RSLVQ, SLVQ, MRSLVQ, LMRSLVQ, RSLVQ_NG, MRSLVQ_NG, LMRSLVQ_NG]
NEWER = [DKRSLVQ, DKMRSLVQ, DKLMRSLVQ, WRSLVQ, WMRSLVQ, WLMRSLVQ,
         SoftDTWRSLVQ, SoftDTWMRSLVQ, RiemannianRSLVQ, RiemannianMRSLVQ]

# A sample between two prototypes of class 0 and one of class 1: the
# single class-1 prototype is the nearest, but the two class-0 components
# together hold most of the posterior (about 0.65 with sigma = 1).
BORDER = np.array([[0.05, 0.0]], dtype=np.float32)


def border_model(decision_rule):
    X = np.array([[-1, 0.6], [-1, -0.6], [1.2, 0], [5, 5]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    model = RSLVQ(sigma=1.0, n_prototypes_per_class=2, max_iter=1,
                  decision_rule=decision_rule).fit(X, y)
    model.prototypes_ = jnp.asarray(X)
    model.prototype_labels_ = jnp.asarray(y)
    return model


def wine():
    X, y = load_wine(return_X_y=True)
    return StandardScaler().fit_transform(X).astype(np.float32), y


def test_the_two_rules_differ_at_a_class_border():
    nearest, posterior = border_model('nearest'), border_model('posterior')
    assert nearest.predict_proba(BORDER)[0, 0] > 0.6
    assert int(nearest.predict(BORDER)[0]) == 1
    assert int(posterior.predict(BORDER)[0]) == 0
    np.testing.assert_array_equal(nearest.predict_proba(BORDER),
                                  posterior.predict_proba(BORDER))


def test_rejection_keeps_the_label_of_predict():
    # nearest: the label is 1, whose posterior (about 0.35) is below 0.5
    assert int(border_model('nearest').predict_with_rejection(
        BORDER, confidence=0.5)[0]) == -1
    assert int(border_model('posterior').predict_with_rejection(
        BORDER, confidence=0.5)[0]) == 0


def test_each_family_keeps_its_rule_as_default():
    for cls in CLASSIC:
        assert cls().decision_rule == 'nearest', cls.__name__
    for cls in NEWER:
        kwargs = {'manifold': SO(3)} if 'Riemannian' in cls.__name__ else {}
        assert cls(**kwargs).decision_rule == 'posterior', cls.__name__


def test_an_unknown_rule_is_refused():
    with pytest.raises(ValueError, match='decision_rule'):
        RSLVQ(decision_rule='bayes')
    with pytest.raises(ValueError, match='decision_rule'):
        DKRSLVQ(decision_rule='bayes')


@pytest.mark.parametrize('cls', [DKRSLVQ, WRSLVQ, DKMRSLVQ],
                         ids=lambda c: c.__name__)
def test_newer_models_give_the_nearest_prototype_on_request(cls):
    X, y = wine()
    model = cls(n_prototypes_per_class=3, max_iter=20, random_seed=0,
                decision_rule='nearest').fit(X, y)
    distances = model._compute_distances_for_rejection(jnp.asarray(X))
    nearest = model.classes_[np.asarray(
        model.prototype_labels_)[np.argmin(np.asarray(distances), axis=1)]]
    np.testing.assert_array_equal(model.predict(X), nearest)
    accepted = model.predict_with_rejection(X, confidence=0.6)
    keep = np.asarray(accepted) != -1
    np.testing.assert_array_equal(np.asarray(accepted)[keep],
                                  np.asarray(model.predict(X))[keep])


@pytest.mark.parametrize('cls', [MRSLVQ, RSLVQ_NG], ids=lambda c: c.__name__)
def test_posterior_rule_is_the_arg_max_of_predict_proba(cls):
    X, y = wine()
    model = cls(n_prototypes_per_class=3, max_iter=20, random_seed=0,
                decision_rule='posterior').fit(X, y + 10)
    np.testing.assert_array_equal(
        model.predict(X), model.classes_[np.argmax(model.predict_proba(X), 1)])


def test_the_rule_is_saved_and_loaded(tmp_path):
    model = border_model('posterior')
    path = str(tmp_path / 'model.npz')
    model.save(path)
    loaded = RSLVQ.load(path)
    assert loaded.decision_rule == 'posterior'
    assert int(loaded.predict(BORDER)[0]) == 0
    assert type(model)(**model.get_params()).decision_rule == 'posterior'


def test_exported_function_follows_the_rule():
    model = border_model('posterior')
    exported = model.export_predict(batch_size=1)
    assert int(exported.call(jnp.asarray(BORDER))[0]) == 0


@pytest.mark.parametrize('rule', ['nearest', 'posterior'])
def test_onnx_follows_the_rule_and_rejects_like_the_model(rule):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from prosemble.core.onnx_export import export_onnx
    model = border_model(rule)
    for threshold in (None, 0.5):
        session = ort.InferenceSession(export_onnx(
            model, batch_size=-1, reject_threshold=threshold).SerializeToString())
        out = session.run(None, {'X': BORDER})
        expected = (model.predict(BORDER) if threshold is None
                    else model.predict_with_rejection(BORDER, confidence=threshold))
        np.testing.assert_array_equal(out[0], np.asarray(expected))
        if threshold is not None:
            label = int(np.asarray(model.predict(BORDER))[0])
            np.testing.assert_allclose(
                out[1], np.asarray(model.predict_proba(BORDER))[:, label],
                rtol=1e-5)
