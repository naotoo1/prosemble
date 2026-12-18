"""Where the tools meet the models: export, studies, cross-validation, files."""

import functools
import inspect
import json
from pathlib import Path

import numpy as np
import optax
import pytest

import prosemble.models as models
from prosemble.core.distance import (
    manhattan_distance_matrix, squared_euclidean_distance_matrix,
)
from prosemble.core.evaluation import compare_to_reference
from prosemble.core.manifolds import SO, SPD
from prosemble.core.model_selection import cross_val_score
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.core.reproducibility import _plain
from prosemble.core.study import Study, StudyChangedError
from prosemble.models import DKRSLVQ, GLVQ
from prosemble.models.soft_mixin import SoftAssignmentMixin


@pytest.fixture(scope='module')
def two_groups():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (40, 2)), rng.normal(4, 1, (40, 2))].astype(np.float32)
    return X, np.r_[np.full(40, 3), np.full(40, 7)]


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name, settings', [
    ('GLVQ', {}),
    ('GMLVQ', {}),
    ('CBC', {'n_components': 4, 'n_classes': 2}),
    ('PLVQ', {}),
])
def test_onnx_returns_the_labels_of_predict(name, settings, two_groups):
    pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from prosemble.core.onnx_export import export_onnx

    X, y = two_groups                                    # the classes are 3 and 7
    model = getattr(models, name)(max_iter=10, **settings).fit(X, y)
    exported = export_onnx(model, batch_size=-1)
    session = ort.InferenceSession(exported.SerializeToString())
    out = session.run(None, {session.get_inputs()[0].name: X})[0]

    np.testing.assert_array_equal(out, np.asarray(model.predict(X)))
    assert set(np.unique(out)) <= {3, 7}


def test_onnx_refuses_what_it_cannot_reproduce(two_groups):
    pytest.importorskip('onnx')
    from prosemble.core.onnx_export import export_onnx

    X, y = two_groups
    for name in ('WGMLVQ', 'WGRLVQ'):                    # distance has a variance term
        model = getattr(models, name)(max_iter=5).fit(X, y)
        with pytest.raises(NotImplementedError, match='variance'):
            export_onnx(model, batch_size=-1)

    import jax
    keys = jax.random.split(jax.random.PRNGKey(0), 20)
    rotations = np.stack([np.asarray(SO(3).random_point(k)) for k in keys]).reshape(20, 9)
    model = models.RiemannianSRNG(manifold=SO(3), max_iter=3).fit(rotations, np.repeat([0, 1], 10))
    with pytest.raises(ValueError, match='reject_threshold'):
        export_onnx(model, batch_size=-1, reject_threshold=0.2)


# ---------------------------------------------------------------------------
# What a study and a run record see of a setting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('one, other', [
    (lambda: optax.adam(1e-3), lambda: optax.adam(0.5)),
    (lambda: optax.adam(1e-3), lambda: optax.sgd(1e-3)),
    (lambda: optax.exponential_decay(0.1, 10, 0.9), lambda: optax.exponential_decay(0.1, 10, 0.5)),
    (lambda: functools.partial(squared_euclidean_distance_matrix),
     lambda: functools.partial(manhattan_distance_matrix)),
    (lambda: functools.partial(np.clip, a_min=0.0), lambda: functools.partial(np.clip, a_min=1.0)),
    (lambda: SPD(3), lambda: SPD(4)),
])
def test_description_tells_settings_apart(one, other):
    assert _plain(one()) != _plain(other())
    # ... and is the same for the same setting built twice, with nothing in
    # it that depends on the process, such as an address in memory
    assert _plain(one()) == _plain(one())
    assert ' at 0x' not in json.dumps(_plain(one()))


def test_plain_function_is_still_its_name():
    assert _plain(squared_euclidean_distance_matrix) == \
        'prosemble.core.distance.squared_euclidean_distance_matrix'


def test_study_notices_another_optimizer(two_groups, tmp_path):
    X, y = two_groups
    study = lambda optimizer: Study(
        'optimizers', str(tmp_path), datasets={'d': (X, y)}, cv=3,
        models={'glvq': GLVQ(max_iter=5, optimizer=optimizer)},
    )
    assert study(optax.sgd(1e-3)).run()['trained'] == 3
    assert study(optax.sgd(1e-3)).run()['reused'] == 3
    with pytest.raises(StudyChangedError):
        study(optax.adam(0.5)).run()


# ---------------------------------------------------------------------------
# Soft models in the tools that ask whether a model takes labels
# ---------------------------------------------------------------------------

def _soft_classes():
    return sorted(
        (cls for cls in vars(models).values()
         if inspect.isclass(cls) and issubclass(cls, SoftAssignmentMixin)),
        key=lambda cls: cls.__name__,
    )


def test_every_soft_model_declares_y():
    classes = _soft_classes()
    assert len(classes) >= 8
    for cls in classes:
        assert 'y' in inspect.signature(cls.fit).parameters, cls.__name__


def test_soft_model_in_cross_validation_and_pipeline(two_groups):
    X, y = two_groups
    scores = cross_val_score(DKRSLVQ(max_iter=5), X, y, cv=3)
    assert len(scores) == 3 and np.all(np.asarray(scores) > 0.5)

    pipeline = Pipeline([('scale', StandardScaler()), ('model', DKRSLVQ(max_iter=5))]).fit(X, y)
    assert set(np.unique(np.asarray(pipeline.predict(X)))) <= {3, 7}


# ---------------------------------------------------------------------------
# Smaller points
# ---------------------------------------------------------------------------

def test_reference_counted_from_the_end():
    scores = np.random.default_rng(1).normal(size=(12, 4))
    last, minus_one = compare_to_reference(scores, reference=3), compare_to_reference(scores, reference=-1)
    assert [r.method for r in minus_one] == [0, 1, 2]
    assert minus_one == last


def test_load_takes_a_path_object(two_groups, tmp_path):
    X, y = two_groups
    model = GLVQ(max_iter=5).fit(X, y)
    path = Path(tmp_path) / 'model.npz'
    model.save(path)
    np.testing.assert_array_equal(GLVQ.load(path).predict(X), model.predict(X))
