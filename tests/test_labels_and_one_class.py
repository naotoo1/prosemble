"""Labels other than 0..C-1, and training steps of the one-class models."""

import numpy as np
import pytest

from prosemble.core.manifolds import SPD
from prosemble.models import (
    CBC, GLVQ, GMLVQ, KNN, NPC, OCDKRSLVQ, OCGLVQ, OCRiemannianRSLVQ, OCWRSLVQ, RSLVQ, SVQOCC)


@pytest.fixture(scope='module')
def two_groups():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(size=(50, 2)), 6 + rng.normal(size=(50, 2))])
    return X.astype(np.float32), np.repeat([0, 1], 50)


# --- labels -----------------------------------------------------------------

@pytest.mark.parametrize('cls', [OCGLVQ, SVQOCC, OCDKRSLVQ], ids=lambda c: c.__name__)
@pytest.mark.parametrize('target, other', [(1, 0), (1, -1), (5, 7)])
def test_exported_one_class_model_returns_the_labels_of_predict(
        cls, target, other, two_groups):
    X, y = two_groups
    labels = np.where(y == 0, target, other)
    model = cls(n_prototypes=2, target_label=target, max_iter=40).fit(X, labels)
    predicted = np.asarray(model.predict(X))
    assert set(predicted.tolist()) == {target, other}
    np.testing.assert_array_equal(
        model.export_predict(batch_size=len(X)).call(X), predicted)


@pytest.mark.parametrize('classes', [(0, 1), (3, 8)])
def test_unseen_labels_are_refused_whatever_the_classes(classes, two_groups):
    X, y = two_groups
    labels = np.asarray(classes)[y]
    wrong = labels.copy()
    wrong[0] = 9
    with pytest.raises(ValueError, match='not seen during fit'):
        RSLVQ(max_iter=2).fit(X, labels, validation_data=(X, wrong))
    model = RSLVQ(max_iter=2).fit(X, labels)
    with pytest.raises(ValueError, match='not seen during fit'):
        model.partial_fit(X, wrong)
    model.partial_fit(X, labels)


def test_knn_probabilities_follow_the_labels():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 2)).astype(np.float32), rng.integers(0, 3, 60)
    labels = np.array([-4, 2, 9])[y]
    model = KNN(n_neighbors=7).fit(X, labels)
    proba = np.asarray(model.predict_proba(X))
    np.testing.assert_array_equal(model.classes_, [-4, 2, 9])
    np.testing.assert_array_equal(proba, KNN(n_neighbors=7).fit(X, y).predict_proba(X))
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(model.classes_)[proba.argmax(1)], model.predict(X))


def test_knn_with_fewer_samples_than_neighbours(two_groups):
    X, y = two_groups
    model = KNN(n_neighbors=30).fit(X[40:60], y[40:60])       # ten samples of each class
    np.testing.assert_array_equal(model.predict_proba(X[:3]), np.full((3, 2), 0.5))


@pytest.mark.parametrize('kept', [(0, 2), (0, 1), (2,)])
@pytest.mark.parametrize('cls', [CBC, GLVQ, GMLVQ, RSLVQ], ids=lambda c: c.__name__)
@pytest.mark.parametrize('labels', [(0, 1, 2), (3, 5, 8)])
def test_resumed_training_keeps_the_classes_of_the_model(cls, kept, labels):
    """Data without one of the classes leaves every prototype its class."""
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 30)
    X = (rng.normal(size=(90, 2)) + 5 * np.array([[0, 0], [1, 0], [0, 1]])[y]).astype(np.float32)
    y_given = np.asarray(labels)[y]
    model = cls(max_iter=60, lr=0.05).fit(X, y_given)
    before = np.asarray(model.predict(X))
    rows = np.isin(y, kept)
    model.set_params(max_iter=1, lr=1e-6)                     # hardly moves the prototypes
    model.fit(X[rows], y_given[rows], resume=True)
    np.testing.assert_array_equal(model.classes_, labels)
    np.testing.assert_array_equal(model.predict(X), before)
    assert model.predict_proba(X).shape == (90, 3)


def test_resumed_training_refuses_a_new_label(two_groups):
    X, y = two_groups
    model = GLVQ(max_iter=2).fit(X, y)
    before = np.asarray(model.predict(X))
    with pytest.raises(ValueError, match='not seen during fit'):
        model.fit(X, np.where(np.arange(100) < 5, 7, y), resume=True)
    np.testing.assert_array_equal(model.predict(X), before)


def test_npc_never_predicts_a_class_without_samples():
    rng = np.random.default_rng(0)
    # the origin, where an empty class used to have its prototype, is
    # nearer to most samples than their own class mean
    X = np.concatenate([rng.normal(3, 2, (40, 2)), rng.normal(-3, 2, (40, 2))]).astype(np.float32)
    y = np.repeat([0, 1], 40)
    three, two = NPC(n_classes=3).fit(X, y), NPC(n_classes=2).fit(X, y)
    np.testing.assert_array_equal(three.predict(X), two.predict(X))
    proba = np.asarray(three.predict_proba(X))
    np.testing.assert_allclose(proba[:, :2], two.predict_proba(X), rtol=1e-6)
    assert (proba[:, 2] == 0).all()


def test_npc_refuses_labels_it_has_no_class_for(two_groups):
    X, y = two_groups
    with pytest.raises(ValueError, match=r'also holds \[5, 7\]'):
        NPC(n_classes=3).fit(X, np.array([5, 7])[y])


# --- training steps of the one-class models ----------------------------------

@pytest.mark.parametrize('batch_size', [None, 25])
def test_svqocc_range_reaches_its_final_value_after_max_iter_epochs(batch_size, two_groups):
    X, y = two_groups
    settings = dict(n_prototypes=6, lambda_final=0.1, target_label=0,
                    batch_size=batch_size, convergence_epochs=None)
    model = SVQOCC(max_iter=20, **settings).fit(X, y)
    assert model.lambda_ == pytest.approx(0.1, rel=1e-3)
    # half of the epochs: half of the way on the logarithmic scale
    half = SVQOCC(max_iter=20, **settings)
    _, params, _ = half._init_state(X, y, half.key)
    updates = 10 * (1 if batch_size is None else 4)
    assert 3.0 * half._lambda_decay ** updates == pytest.approx(np.sqrt(3.0 * 0.1), rel=1e-3)


@pytest.mark.parametrize('cls', [OCDKRSLVQ, OCWRSLVQ], ids=lambda c: c.__name__)
@pytest.mark.parametrize('target, other', [(0, 1), (1, 0), (4, 2)])
def test_partial_fit_does_not_depend_on_the_label_values(cls, target, other, two_groups):
    X, y = two_groups
    base = cls(n_prototypes=2, target_label=0, max_iter=30).fit(X, y)
    named = np.where(y == 0, target, other)
    model = cls(n_prototypes=2, target_label=target, max_iter=30).fit(X, named)
    before = np.asarray(model.prototypes_)
    for m, labels in ((base, y), (model, named)):
        m.partial_fit(X, labels).partial_fit(X, labels)
    assert np.isfinite(model.loss_) and not np.array_equal(before, model.prototypes_)
    np.testing.assert_array_equal(model.prototypes_, base.prototypes_)
    np.testing.assert_array_equal(model.predict(X), np.where(np.asarray(base.predict(X)) == 0, target, other))


def test_partial_fit_goes_on_where_fit_ended(two_groups):
    """Many updates on the same distribution keep the fitted density."""
    X = two_groups[0][:50]
    model = OCDKRSLVQ(n_prototypes=2, max_iter=300).fit(X)
    before = np.asarray(model.score_samples(X))
    for _ in range(50):
        model.partial_fit(X)
    after = np.asarray(model.score_samples(X))
    assert np.corrcoef(before, after)[0, 1] > 0.95
    assert np.mean(np.asarray(model.predict(X)) == 0) > 0.8


def test_partial_fit_of_a_loaded_model_steps_in_the_same_unit(two_groups, tmp_path):
    X = 100 * two_groups[0][:50]
    model = OCDKRSLVQ(n_prototypes=2, max_iter=50, optimizer='sgd').fit(X)
    model.save(tmp_path / 'model.npz')
    loaded = OCDKRSLVQ.load(tmp_path / 'model.npz')
    model.partial_fit(X)
    loaded.partial_fit(X)
    np.testing.assert_allclose(loaded.prototypes_, model.prototypes_, rtol=1e-4)


def test_partial_fit_refuses_outliers_without_prototypes_for_them(two_groups):
    X, y = two_groups
    model = OCDKRSLVQ(n_prototypes=2, max_iter=5).fit(X[:50])
    with pytest.raises(ValueError, match='without any'):
        model.partial_fit(X, y)


def test_partial_fit_on_a_manifold():
    A = np.random.default_rng(0).normal(size=(40, 2, 2)) * 0.4
    X = (np.eye(2) + A @ A.transpose(0, 2, 1)).reshape(40, 4).astype(np.float32)
    model = OCRiemannianRSLVQ(SPD(2), n_prototypes=2, target_label=1, max_iter=10).fit(X, np.ones(40, int))
    model.partial_fit(X, np.ones(40, int))
    assert np.isfinite(model.loss_)
    assert (np.linalg.eigvalsh(np.asarray(model.prototypes_).reshape(-1, 2, 2)) > 0).all()
