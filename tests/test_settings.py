"""The settings a model reports, clones and takes are the settings it trains with."""

import importlib
import inspect
import pkgutil
import warnings

import numpy as np
import pytest
from sklearn.base import clone as sklearn_clone
from sklearn.neighbors import KNeighborsClassifier

import prosemble.models
from prosemble.core.callbacks import Callback
from prosemble.core.model_selection import GridSearchCV, StratifiedKFold, clone, cross_val_score
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import (
    BGPC, CBC, GLVQ, GMLVQ, KNN, NPC, SOM, KMeansPlusPlus, OCGLVQ_NG)


@pytest.fixture(scope='module')
def iris():
    data = load_iris_jax()
    return np.asarray(data.input_data, dtype=np.float32), np.asarray(data.labels)


def glvq(**settings):
    settings = {'max_iter': 8, 'lr': 0.01, 'prototypes_initializer': 'stratified_random',
                **settings}
    return GLVQ(**settings)


def trained(model, data):
    return np.asarray(model.fit(*data).prototypes_)


# ---------------------------------------------------------------------------
# Every model class
# ---------------------------------------------------------------------------

REQUIRED = {'n_clusters': 3, 'n_prototypes': 4, 'input_dim': 4, 'latent_dim': 2,
            'manifold': None}


def model_classes():
    found = {}
    for info in pkgutil.walk_packages(prosemble.models.__path__, 'prosemble.models.'):
        module = importlib.import_module(info.name)
        for name, value in list(vars(module).items()):
            if (inspect.isclass(value) and value.__module__ == module.__name__
                    and hasattr(value, '_constructor_parameters')
                    and not name.startswith('_') and not inspect.isabstract(value)):
                found[name] = value
    return [found[name] for name in sorted(found)]


@pytest.mark.parametrize('cls', model_classes(), ids=lambda cls: cls.__name__)
def test_every_setting_can_be_read_back_and_builds_the_model_again(cls):
    parameters = inspect.signature(cls.__init__).parameters
    given = {name: REQUIRED[name] for name, parameter in parameters.items()
             if name in REQUIRED and parameter.default is parameter.empty}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = cls(**given)
        settings = model.get_params()
        # a setting that is not kept under its name would be reported with its default
        assert [name for name in settings if not hasattr(model, name)] == []
        copy = clone(model)
        # scikit-learn's clone requires every setting to be kept as given
        sklearn_copy = sklearn_clone(model)
        model.set_params(**{name: settings[name] for name in list(settings)[:1]})
    assert type(copy) is cls
    assert sorted(copy.get_params()) == sorted(settings)
    assert type(sklearn_copy) is cls


def test_every_registered_model_reports_its_settings():
    from prosemble.models import _MODEL_REGISTRY
    covered = {cls.__name__ for cls in model_classes()}
    registered = {name for name, cls in _MODEL_REGISTRY.items()
                  if isinstance(cls, type) and not name.startswith('_')}
    assert sorted(registered - covered) == []


# ---------------------------------------------------------------------------
# Cloning
# ---------------------------------------------------------------------------

def test_clone_trains_with_the_optimizer_of_the_original(iris):
    original = glvq(optimizer='sgd')
    assert original.get_params()['optimizer'] == 'sgd'
    with_sgd = trained(glvq(optimizer='sgd'), iris)
    assert np.array_equal(trained(clone(original), iris), with_sgd)
    assert not np.array_equal(with_sgd, trained(glvq(optimizer='adam'), iris))


def test_clone_refuses_a_name_that_is_not_a_setting():
    with pytest.raises(ValueError, match=r"\['lrr'\] are not parameters of GMLVQ"):
        clone(GMLVQ(), lrr=0.5)


def test_clone_keeps_the_callbacks(iris):
    class Count(Callback):
        epochs = 0

        def on_iteration_end(self, model, info):
            self.epochs += 1

    counter = Count()
    clone(glvq(callbacks=[counter])).fit(*iris)
    assert counter.epochs == 8


def test_clone_keeps_what_only_some_models_take():
    def similarity(distances, variance=1.0):
        return -distances

    copy = clone(CBC(n_classes=3, similarity_fn=similarity))
    assert copy.n_classes == 3
    assert copy._similarity_fn is similarity


def test_models_that_rename_a_setting_can_be_cross_validated(iris):
    X, y = iris
    model = OCGLVQ_NG(n_prototypes=2, target_label=0, max_iter=5)
    assert 'n_prototypes_per_class' not in model.get_params()
    assert clone(model, n_prototypes=3).n_prototypes == 3
    assert len(cross_val_score(model, X, y, cv=3)) == 3


# ---------------------------------------------------------------------------
# set_params
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('change', [
    {'lr': 0.1}, {'random_seed': 7}, {'optimizer': 'sgd'},
    {'lr_scheduler': 'exponential_decay',
     'lr_scheduler_kwargs': {'transition_steps': 2, 'decay_rate': 0.5}},
], ids=lambda change: next(iter(change)))
def test_set_params_trains_like_a_model_built_with_the_setting(iris, change):
    expected = trained(glvq(**change), iris)
    assert not np.array_equal(expected, trained(glvq(), iris))
    assert np.array_equal(trained(glvq().set_params(**change), iris), expected)


def test_a_setting_of_a_pipeline_step_reaches_the_training(iris):
    def pipeline(**settings):
        return Pipeline([('scale', StandardScaler()), ('model', glvq(**settings))])

    for change in ({'lr': 0.1}, {'random_seed': 7}):
        nested = {f'model__{name}': value for name, value in change.items()}
        expected = trained_step(pipeline(**change), iris)
        assert not np.array_equal(expected, trained_step(pipeline(), iris))
        assert np.array_equal(trained_step(clone(pipeline(), **nested), iris), expected)
        assert np.array_equal(trained_step(pipeline().set_params(**nested), iris), expected)


def trained_step(pipeline, data):
    return np.asarray(pipeline.fit(*data).steps[-1][1].prototypes_)


def test_set_params_keeps_the_fitted_model(iris):
    X, y = iris
    model = glvq().fit(X, y)
    prototypes, predicted = np.asarray(model.prototypes_), np.asarray(model.predict(X))
    model.set_params(max_iter=3, lr=0.05)
    assert (model.max_iter, model.lr) == (3, 0.05)
    assert np.array_equal(np.asarray(model.prototypes_), prototypes)
    assert np.array_equal(np.asarray(model.predict(X)), predicted)
    assert model.fit(X, y).n_iter_ == 3


def test_a_refused_setting_leaves_the_model_as_it_was(iris):
    X, y = iris
    model = glvq().fit(X, y)
    predicted = np.asarray(model.predict(X))
    with pytest.raises(ValueError, match='lr must be > 0'):
        model.set_params(max_iter=3, lr=-1.0)
    with pytest.raises(ValueError, match="Invalid parameter 'learning_rate'"):
        model.set_params(learning_rate=0.1)
    assert (model.max_iter, model.lr) == (8, 0.01)
    assert np.array_equal(np.asarray(model.predict(X)), predicted)


# ---------------------------------------------------------------------------
# freeze_params
# ---------------------------------------------------------------------------

def test_a_misspelled_name_in_freeze_params_is_an_error(iris):
    with pytest.raises(ValueError, match=r"\['omgea'\].*\['omega', 'prototypes'\]"):
        GMLVQ(max_iter=3, freeze_params=['omgea']).fit(*iris)
    with pytest.raises(ValueError, match=r"\['omega'\], which GLVQ does not train"):
        GLVQ(max_iter=3, freeze_params=['omega']).fit(*iris)
    frozen = GMLVQ(max_iter=3, freeze_params=['omega']).fit(*iris)
    assert np.array_equal(np.asarray(frozen.omega_), np.eye(4, dtype=np.float32))


# ---------------------------------------------------------------------------
# The simple models
# ---------------------------------------------------------------------------

SIMPLE = {
    KNN: ({'n_neighbors': 3}, {'n_neighbors': 9}),
    NPC: ({'n_classes': 3, 'tol': 0.9}, {'max_iter': 3}),
    SOM: ({'grid_size': 3, 'max_iter': 20, 'random_state': 0}, {'max_iter': 30}),
    BGPC: ({'n_clusters': 3, 'random_state': 0}, {'max_iter': 5}),
    KMeansPlusPlus: ({'n_clusters': 3, 'random_seed': 0}, {'n_clusters': 4}),
}


@pytest.mark.parametrize('cls', SIMPLE, ids=lambda cls: cls.__name__)
def test_a_simple_model_takes_new_settings_like_a_new_one(cls, iris):
    X, y = iris
    settings, changed = SIMPLE[cls]
    data = (X, y) if cls in (KNN, NPC) else (X,)
    model = cls(**settings).fit(*data)
    fitted = {name: value for name, value in vars(model).items() if name.endswith('_')}
    model.set_params(**changed)
    assert all(vars(model)[name] is value for name, value in fitted.items())
    for copy in (clone(model), sklearn_clone(model)):
        assert copy.get_params() == {**cls(**settings).get_params(), **changed}
    fresh = cls(**{**settings, **changed}).fit(*data)
    model.fit(*data)
    for name in fitted:
        np.testing.assert_array_equal(vars(model)[name], vars(fresh)[name], err_msg=name)


def test_knn_in_cross_validation_and_search(iris):
    X, y = iris
    folds = list(StratifiedKFold(5).split(X, y))
    found = cross_val_score(KNN(n_neighbors=5), X, y, cv=folds)
    known = [KNeighborsClassifier(5, algorithm='brute').fit(X[a], y[a]).score(X[b], y[b])
             for a, b in folds]
    np.testing.assert_allclose(found, known, atol=1e-6)
    search = GridSearchCV(KNN(), {'n_neighbors': [1, 9, 100]}, cv=folds).fit(X, y)
    assert search.best_params_['n_neighbors'] in (1, 9)


def test_som_in_cross_validation_without_labels(iris):
    X, _ = iris

    def quantisation(model, X_test):
        units = np.asarray(model.som_).reshape(-1, X_test.shape[1])
        return -np.mean(((np.asarray(X_test)[:, None] - units) ** 2).sum(-1).min(1))

    scores = cross_val_score(SOM(grid_size=3, max_iter=20, random_state=0), X, cv=3,
                             scoring=quantisation)
    assert scores.shape == (3,) and np.isfinite(np.asarray(scores)).all()
