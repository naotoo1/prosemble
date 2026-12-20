"""A loaded model answers like the model that was saved, for every model class."""

import importlib
import inspect
import json
import pkgutil
import warnings

import jax
import numpy as np
import pytest

import prosemble.models
from prosemble.core.manifolds import SO
from prosemble.models import (
    GLVQ, LVQMLN, KohonenSOM, SupervisedPrototypeModel,
)


def model_classes():
    found = {}
    for info in pkgutil.walk_packages(prosemble.models.__path__, 'prosemble.models.'):
        module = importlib.import_module(info.name)
        for name, value in list(vars(module).items()):
            if (inspect.isclass(value) and value.__module__ == module.__name__
                    and hasattr(value, 'fit') and hasattr(value, 'save')
                    and not name.startswith('_') and not inspect.isabstract(value)
                    and value is not SupervisedPrototypeModel):
                found[name] = value
    return [found[name] for name in sorted(found)]


def fitted(cls, n=48):
    """A small fitted model of *cls* on data of the kind it is made for.

    Returns the model, the data and what ``fit`` was called with.
    """
    rng = np.random.default_rng(0)
    name = cls.__name__
    accepted = set(cls._constructor_parameters()) if hasattr(cls, '_constructor_parameters') \
        else set(inspect.signature(cls.__init__).parameters)
    settings = dict(max_iter=6, random_seed=0, n_prototypes_per_class=1, n_prototypes=4,
                    n_clusters=3, n_classes=3, input_dim=6, latent_dim=2,
                    grid_height=3, grid_width=3,
                    # a tangent subspace must be smaller than its space
                    # (latent_dim=2 for the Siamese and Image models)
                    subspace_dim=1)
    if name == 'MedianLVQ':
        settings.update(sigma=0.1)   # has no default
    y = np.arange(n) % 3
    if name.startswith('SoftDTW') or 'Alignment' in name:
        t = np.linspace(0, 1, 12)
        X = np.stack([np.sin(2 * np.pi * (1 + i % 2) * t) + 0.1 * rng.normal(size=12)
                      for i in range(n)])
        y = np.arange(n) % 2
        settings.update(n_prototypes=2)
    elif 'manifold' in accepted:
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        X = np.asarray(jax.vmap(SO(3).random_point)(keys))
        if name != 'RiemannianNeuralGas':
            X = X.reshape(n, -1)
        y = np.arange(n) % 2
        settings.update(manifold=SO(3), n_prototypes=2, target_label=0)
    elif 'input_shape' in accepted:
        X = rng.normal(size=(n, 64))
        y = np.arange(n) % 2
        settings.update(input_shape=(8, 8, 1), n_classes=2)
    elif name.startswith(('OC', 'SVQOCC')):
        X = rng.normal(size=(n, 4))
        y = (np.arange(n) % 4 == 0).astype(int)
        settings.update(n_prototypes=2, target_label=0)
    else:
        X = rng.normal(size=(n, 6))
        X[y == 1] += 1.5
        X[y == 2] -= 1.5
    X = np.asarray(X, dtype=np.float32)
    model = cls(**{key: value for key, value in settings.items() if key in accepted})
    supervised = issubclass(cls, SupervisedPrototypeModel) \
        or 'y' in inspect.signature(model.fit).parameters
    fit_with = (X, y) if supervised else (X,)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(*fit_with)
    return model, X, fit_with


def _or_error(call):
    try:
        return call()
    except Exception as error:                    # noqa: BLE001
        return f'{type(error).__name__}: {str(error)[:60]}'


NOT_AN_ANSWER = {'fit', 'partial_fit', 'fit_predict', 'fit_transform', 'save', 'load', 'score'}


def answers(model, X):
    """What a model says about ``X`` and about itself.

    The result of every public method that needs nothing but ``X``, every
    property, and every fitted attribute, public or private (``name_``,
    ``_name_``): a model may compute with a private form of a parameter,
    and whether a last-bit difference there reaches the predictions
    depends on the machine. A method that does not take this ``X`` (one
    that expects points of the latent space, for example) answers with
    its error, which has to be the same after loading.
    """
    found = {}
    for name in dir(model):
        if name.startswith('_') or name in NOT_AN_ANSWER:
            continue
        if isinstance(inspect.getattr_static(type(model), name, None), property):
            found[f'property {name}'] = _or_error(lambda: getattr(model, name))
            continue
        method = getattr(model, name)
        if not callable(method):
            continue
        parameters = list(inspect.signature(method).parameters.values())
        if not parameters or parameters[0].name != 'X' or any(
                parameter.default is parameter.empty
                and parameter.kind in (parameter.POSITIONAL_ONLY,
                                       parameter.POSITIONAL_OR_KEYWORD)
                for parameter in parameters[1:]):
            continue
        found[f'{name}(X)'] = _or_error(lambda: method(X))
    for name, value in vars(model).items():
        if name.endswith('_') and not name.startswith('__') and value is not None:
            found[name] = value
    return found


def same(a, b):
    leaves_a, leaves_b = jax.tree.leaves(a), jax.tree.leaves(b)
    if len(leaves_a) != len(leaves_b):
        return False
    for x, y in zip(leaves_a, leaves_b):
        if isinstance(x, str) or isinstance(y, str):
            if x != y:
                return False
            continue
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
            return False
    return True


@pytest.mark.parametrize('cls', model_classes(), ids=lambda cls: cls.__name__)
def test_a_loaded_model_answers_like_the_saved_one(cls, tmp_path):
    model, X, _ = fitted(cls)
    before = answers(model, X)
    assert before, 'nothing to compare'
    path = str(tmp_path / 'model.npz')
    model.save(path)
    after = answers(cls.load(path), X)

    after.pop('saved_with_', None)          # only a loaded model has it
    assert sorted(after) == sorted(before)
    differing = [name for name in before if not same(before[name], after[name])]
    assert not differing
    # the comparison is about answers, not about errors that are alike
    assert not isinstance(before['predict(X)'], str)


def resumable_classes():
    return [cls for cls in model_classes()
            if 'resume' in inspect.signature(cls.fit).parameters]


@pytest.mark.parametrize('cls', resumable_classes(), ids=lambda cls: cls.__name__)
def test_training_goes_on_after_load_as_it_would_have_in_memory(cls, tmp_path):
    # what training continues from is in the file: the parameters, the
    # network, the state of the optimizer, the decay of the neighbourhood
    model, X, fit_with = fitted(cls)
    path = str(tmp_path / 'model.npz')
    model.save(path)
    loaded = cls.load(path)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(*fit_with, resume=True)
        loaded.fit(*fit_with, resume=True)
    in_memory, after_load = answers(model, X), answers(loaded, X)
    after_load.pop('saved_with_', None)
    assert sorted(after_load) == sorted(in_memory)
    differing = [name for name in in_memory
                 if not same(in_memory[name], after_load[name])]
    assert not differing


@pytest.mark.parametrize('cls', model_classes(), ids=lambda cls: cls.__name__)
def test_a_quantized_model_answers_and_its_file_gives_the_same_model(cls, tmp_path):
    # int8 changes the parameters most of the three formats. The models
    # are too small and too briefly trained to ask that the predictions
    # stay; what has to hold for every class is that the rounded
    # parameters are used the same way in memory and from a file.
    model, X, _ = fitted(cls)
    trained = answers(model, X)
    path = str(tmp_path / 'model.npz')
    model.save(path, quantize='int8')
    loaded = cls.load(path)
    model.quantize('int8')
    in_memory, from_file = answers(model, X), answers(loaded, X)

    assert in_memory['property quantized_dtype'] == 'int8'
    became_errors = [name for name in in_memory
                     if name != 'property quantized_dtype'
                     and isinstance(in_memory[name], str)
                     and not isinstance(trained[name], str)]
    assert not became_errors
    from_file.pop('saved_with_', None)
    assert sorted(from_file) == sorted(in_memory)
    differing = [name for name in in_memory
                 if not same(in_memory[name], from_file[name])]
    assert not differing


def _rewrite_metadata(path, change):
    with np.load(path, allow_pickle=False) as stored:
        content = {name: stored[name] for name in stored.files}
    metadata = json.loads(str(content['__metadata__']))
    change(metadata, content)
    content['__metadata__'] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **content)


def test_a_map_saved_with_its_number_of_prototypes_is_loaded(tmp_path):
    # as 2.5.0 wrote it: load stopped at a setting the constructor does not take
    model, X, _ = fitted(KohonenSOM)
    path = str(tmp_path / 'model.npz')
    model.save(path)
    _rewrite_metadata(path, lambda metadata, content:
                      metadata['hyperparams'].update(n_prototypes=9))
    loaded = KohonenSOM.load(path)
    assert same(loaded.predict(X), model.predict(X))


def test_a_file_without_the_network_is_refused_when_it_is_loaded(tmp_path):
    # as 2.5.0 wrote it: load returned a model that could not predict
    model, _, _ = fitted(LVQMLN)
    path = str(tmp_path / 'model.npz')
    model.save(path)

    def as_before(metadata, content):
        for name in metadata.pop('fitted_other_names'):
            del content[name]

    _rewrite_metadata(path, as_before)
    with pytest.raises(ValueError, match='does not hold everything a LVQMLN needs'):
        LVQMLN.load(path)


def test_settings_given_as_numpy_numbers_can_be_saved(tmp_path):
    model, X, _ = fitted(GLVQ)
    model.set_params(lr=np.float32(0.01), margin=np.float64(0.25))
    path = str(tmp_path / 'model.npz')
    model.save(path)
    loaded = GLVQ.load(path)
    assert (loaded.lr, loaded.margin) == (pytest.approx(0.01), 0.25)
    assert same(loaded.predict(X), model.predict(X))
