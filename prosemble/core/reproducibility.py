"""Records of a run: fingerprints of parameters and data, the environment, comparison of two models.

A fingerprint is the SHA-256 of an array's name, data type, shape and
bytes. Two fitted models have the same fingerprint exactly if their
parameters are bit-identical, which is what the same seed on the same
machine and versions gives. On another processor the last digits of
floating-point results can differ: the fingerprints then differ although
the models agree for every practical purpose, and :func:`compare_models`
reports by how much.

:func:`run_record` collects what is needed to repeat a run or to explain a
difference: package versions and platform, the model's settings and seed,
fingerprints of its parameters, of the data and of the splits.
"""

from __future__ import annotations

import hashlib
import functools
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata as _metadata
from typing import NamedTuple

import numpy as np

__all__ = [
    'fingerprint_arrays', 'model_fingerprint', 'data_fingerprint', 'file_fingerprint',
    'split_fingerprint', 'run_record', 'save_run_record', 'load_run_record',
    'compare_models', 'ModelComparison',
]

#: Version of the layout of a run record.
RECORD_VERSION = 1

_PACKAGES = ('prosemble', 'jax', 'jaxlib', 'numpy', 'optax', 'chex', 'scipy', 'scikit-learn')


def _array_digest(name, array):
    """SHA-256 object of one named array in a canonical form."""
    array = np.asarray(array)
    if array.dtype == object:
        raise TypeError(f"array {name!r} has data type object, which has no fixed bytes")
    if array.dtype.byteorder == '>':                      # the same numbers on any machine
        array = array.astype(array.dtype.newbyteorder('<'))
    header = json.dumps([str(name), array.dtype.str, list(array.shape)]).encode()
    digest = hashlib.sha256()
    digest.update(len(header).to_bytes(8, 'little'))
    digest.update(header)
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest


def fingerprint_arrays(arrays) -> str:
    """Fingerprint of named arrays.

    Names, data types, shapes and values all count; the order in which the
    arrays are given does not. ``float32`` and ``float64`` copies of the
    same numbers have different fingerprints.

    Parameters
    ----------
    arrays : dict
        Maps names to arrays.

    Returns
    -------
    str
        ``'sha256:'`` followed by 64 hexadecimal digits.

    Examples
    --------
    >>> fingerprint_arrays({'w': np.zeros(3)}) == fingerprint_arrays({'w': np.zeros(3)})
    True
    """
    if not isinstance(arrays, dict):
        raise TypeError("arrays must be a dict that maps names to arrays")
    total = hashlib.sha256()
    for name in sorted(arrays, key=str):
        total.update(_array_digest(name, arrays[name]).digest())
    return 'sha256:' + total.hexdigest()


def _fitted_arrays(model):
    if not hasattr(model, '_get_fitted_arrays'):
        raise TypeError(f"{type(model).__name__} does not expose its fitted arrays")
    arrays = {name: np.asarray(value) for name, value in model._get_fitted_arrays().items()}
    if not arrays:
        raise ValueError(f"{type(model).__name__} is not fitted")
    return arrays


def model_fingerprint(model) -> str:
    """Fingerprint of the fitted parameters of a model.

    Covers every array that :meth:`save` stores (prototypes, metric,
    loss history, ...). Two models have the same fingerprint exactly if
    all of these are bit-identical.

    Parameters
    ----------
    model : fitted prosemble model

    Returns
    -------
    str
        ``'sha256:...'``

    Examples
    --------
    >>> a = GLVQ(random_seed=0).fit(X, y)
    >>> b = GLVQ(random_seed=0).fit(X, y)
    >>> model_fingerprint(a) == model_fingerprint(b)
    True
    """
    return fingerprint_arrays(_fitted_arrays(model))


def data_fingerprint(X, y=None) -> str:
    """Fingerprint of a data set as it is passed to a model.

    The arrays are hashed as they are: the same numbers in another data
    type, or the same samples in another order, are a different data set.

    Parameters
    ----------
    X : array
    y : array, optional

    Returns
    -------
    str
        ``'sha256:...'``
    """
    arrays = {'X': X} if y is None else {'X': X, 'y': y}
    return fingerprint_arrays(arrays)


def file_fingerprint(path, expected=None) -> str:
    """SHA-256 of a file, to pin the data a result was computed from.

    The value is that of ``sha256sum`` and of other tools, so the file can
    be checked without this library.

    Parameters
    ----------
    path : str or path
    expected : str, optional
        Fingerprint the file must have, with or without the ``'sha256:'``
        prefix. A different file raises a ``ValueError``.

    Returns
    -------
    str
        ``'sha256:...'``

    Examples
    --------
    >>> file_fingerprint('measurements.csv', expected='sha256:9f86d0...')
    """
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    found = 'sha256:' + digest.hexdigest()
    if expected is not None:
        wanted = str(expected).lower()
        wanted = wanted if wanted.startswith('sha256:') else 'sha256:' + wanted
        if wanted != found:
            raise ValueError(f"{path} is not the expected file: its fingerprint is {found}, "
                             f"expected {wanted}")
    return found


def split_fingerprint(splits) -> str:
    """Fingerprint of train/test splits.

    Parameters
    ----------
    splits : iterable of (train, test) index arrays
        For a single split, a list with one pair. The order of the splits
        and of the indices within them counts.

    Returns
    -------
    str
        ``'sha256:...'``
    """
    arrays = {}
    for number, pair in enumerate(splits):
        try:
            train, test = pair
        except (TypeError, ValueError):
            raise ValueError(f"split {number} is not a (train, test) pair of index arrays") from None
        for part, index in (('train', train), ('test', test)):
            index = np.asarray(index)
            if index.ndim != 1 or not np.issubdtype(index.dtype, np.integer):
                raise ValueError(f"split {number}: {part} must be a 1-D array of integer indices")
            arrays[f'{number:08d}/{part}'] = index.astype('<i8')
    if not arrays:
        raise ValueError("no splits were given")
    return fingerprint_arrays(arrays)


def _processor():
    try:
        with open('/proc/cpuinfo') as file:
            for line in file:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _environment():
    import jax

    packages = {}
    for name in _PACKAGES:
        try:
            packages[name] = _metadata.version(name)
        except _metadata.PackageNotFoundError:
            packages[name] = None
    return {
        'python': platform.python_version(),
        'implementation': sys.implementation.name,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': _processor(),
        'packages': packages,
        'jax_backend': jax.default_backend(),
        'jax_enable_x64': bool(jax.config.jax_enable_x64),
    }


def _describe(array):
    array = np.asarray(array)
    return {'shape': list(array.shape), 'dtype': str(array.dtype)}


def _name(function):
    target = getattr(function, '__wrapped__', function)          # a compiled function: the function
    name = getattr(target, '__qualname__', None) or getattr(target, '__name__', None)
    if not name:
        return None
    module = getattr(target, '__module__', None)                 # by name, not by address in memory
    return f'{module}.{name}' if module else name


def _closure(function):
    """The values a function was built with: ``adam(0.001)`` and
    ``adam(0.5)`` have one name and differ only here."""
    target = getattr(function, '__wrapped__', function)
    code, cells = getattr(target, '__code__', None), getattr(target, '__closure__', None)
    if code is None or not cells:
        return {}
    contents = {}
    for variable, cell in zip(code.co_freevars, cells):
        try:
            contents[variable] = cell.cell_contents
        except ValueError:                                       # not yet filled
            pass
    return contents


def _named(value, seen=()):
    """What stands in a record for a value that is not JSON."""
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        return {**_describe(value), 'fingerprint': fingerprint_arrays({'value': value})}
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    if id(value) in seen:                                        # an object that contains itself
        return _name(value) or f'{type(value).__module__}.{type(value).__qualname__} object'
    inside = (*seen, id(value))
    if isinstance(value, functools.partial):
        return {'partial': _plain(value.func, inside),
                'args': _plain(list(value.args), inside),
                'keywords': _plain(dict(value.keywords), inside)}
    name = _name(value) if callable(value) else None
    if name:
        closure = _closure(value)
        if not closure:
            return name
        return {'function': name, 'closure': _plain(closure, inside)}
    described = f'{type(value).__module__}.{type(value).__qualname__} object'
    try:
        attributes = {key: item for key, item in vars(value).items() if not key.startswith('_')}
    except TypeError:                                            # no attributes to read
        return described
    return {'object': described[:-len(' object')], 'attributes': _plain(attributes, inside)}


def _plain(value, seen=()):
    """The value as JSON: functions by their name and what they were built
    with, objects by their attributes, arrays by their fingerprint."""
    return json.loads(json.dumps(value, default=lambda item: _named(item, seen)))


def run_record(model, X=None, y=None, *, splits=None, files=None, extra=None) -> dict:
    """Everything needed to repeat a run, or to explain why a repeat differs.

    Parameters
    ----------
    model : fitted prosemble model
    X : array, optional
        The data the model was fitted on, as it was passed to ``fit``.
    y : array, optional
        Its labels.
    splits : iterable of (train, test) index arrays, optional
        The splits used, for example ``list(cv.split(X, y))``.
    files : str, path or list of them, optional
        Data files to pin by their SHA-256.
    extra : dict, optional
        Anything else worth keeping (scores, a description), stored as
        JSON.

    Returns
    -------
    dict
        With the keys

        - ``'record_version'``, ``'created'`` (UTC);
        - ``'environment'``: Python, platform, processor, package versions,
          JAX backend and precision;
        - ``'model'``: class, all settings of the constructor (the seed
          among them; functions by their name and the values
          they were built with, arrays by their fingerprint), the fingerprint of all fitted arrays together and
          of each one, with shape and data type;
        - ``'data'`` (with ``X``): shape, data type and fingerprint of
          ``X`` and ``y``, their joint fingerprint, and the number of
          samples of each class;
        - ``'splits'`` (with ``splits``): their number and fingerprint;
        - ``'files'`` (with ``files``): the fingerprint of each;
        - ``'extra'``.

        Nothing identifies the user or the computer's name.

    Examples
    --------
    >>> model = GMLVQ(random_seed=0).fit(X, y)
    >>> record = run_record(model, X, y, extra={'accuracy': 0.97})
    >>> save_run_record(record, 'results/run1.json')
    >>> record['model']['fingerprint']
    'sha256:...'
    """
    arrays = _fitted_arrays(model)
    hyperparameters = model.get_params(deep=False) if hasattr(model, 'get_params') else (
        model._get_hyperparams() if hasattr(model, '_get_hyperparams') else {})
    record = {
        'record_version': RECORD_VERSION,
        'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'environment': _environment(),
        'model': {
            'class': type(model).__name__,
            'module': type(model).__module__,
            'hyperparameters': _plain(hyperparameters),
            'fingerprint': fingerprint_arrays(arrays),
            'arrays': {name: {**_describe(value), 'fingerprint': fingerprint_arrays({name: value})}
                       for name, value in sorted(arrays.items())},
        },
    }
    if y is not None and X is None:
        raise ValueError("y was given without X")
    if X is not None:
        data = {'X': {**_describe(X), 'fingerprint': fingerprint_arrays({'X': X})},
                'fingerprint': data_fingerprint(X, y)}
        if y is not None:
            labels = np.asarray(y)
            if len(labels) != len(np.asarray(X)):
                raise ValueError(f"X has {len(np.asarray(X))} samples and y has {len(labels)}")
            values, counts = np.unique(labels, return_counts=True)
            data['y'] = {**_describe(labels), 'fingerprint': fingerprint_arrays({'y': labels}),
                         'class_counts': {str(v): int(c) for v, c in zip(values.tolist(), counts)}}
        record['data'] = data
    if splits is not None:
        splits = [(np.asarray(train), np.asarray(test)) for train, test in splits]
        record['splits'] = {'n_splits': len(splits), 'fingerprint': split_fingerprint(splits)}
    if files is not None:
        paths = [files] if isinstance(files, (str, bytes)) or hasattr(files, '__fspath__') else list(files)
        record['files'] = {str(path): file_fingerprint(path) for path in paths}
    if extra is not None:
        if not isinstance(extra, dict):
            raise TypeError("extra must be a dict")
        record['extra'] = _plain(extra)
    return record


def save_run_record(record, path) -> None:
    """Write a run record as JSON.

    Parameters
    ----------
    record : dict
        From :func:`run_record`.
    path : str or path
    """
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(record, file, indent=2, sort_keys=True)
        file.write('\n')


def load_run_record(path) -> dict:
    """Read a run record written by :func:`save_run_record`."""
    with open(path, encoding='utf-8') as file:
        return json.load(file)


class ModelComparison(NamedTuple):
    """Result of :func:`compare_models`.

    Attributes
    ----------
    identical : bool
        All fitted arrays are bit-identical: the fingerprints are equal.
    max_difference : float
        Largest absolute difference between corresponding values of the
        parameters, over all arrays; 0.0 if ``identical``.
    differences : dict
        Largest absolute difference of each array.
    agreement : float or None
        Share of the samples of ``X`` that both models predict alike; None
        without ``X``.
    """

    identical: bool
    max_difference: float
    differences: dict
    agreement: float | None


def compare_models(a, b, X=None, ignore=('loss_history_',)) -> ModelComparison:
    """How far two fitted models are apart.

    A fingerprint says whether two models are the same to the last bit. A
    run repeated on another machine usually is not, and what matters then
    is whether the parameters agree to a few digits and the predictions
    agree. This compares the fitted arrays value by value.

    The order of the prototypes counts: two models that hold the same
    prototypes in another order are reported as different.

    Parameters
    ----------
    a, b : fitted prosemble models
        Of the same class and settings, so that their arrays correspond;
        they can come from :meth:`load`.
    X : array, optional
        Samples on which to compare the predictions.
    ignore : sequence of str
        Fitted arrays to leave out of ``max_difference`` and
        ``differences``. Default: ``('loss_history_',)``, since the course
        of the loss is a record of the training, not a parameter.
        ``identical`` always covers all arrays.

    Returns
    -------
    ModelComparison
        ``identical``, ``max_difference``, ``differences``, ``agreement``.

    Examples
    --------
    >>> here = GMLVQ(random_seed=0).fit(X, y)
    >>> there = GMLVQ.load('from_the_other_machine.npz')
    >>> result = compare_models(here, there, X)
    >>> result.identical, result.max_difference, result.agreement
    (False, 3.1e-06, 1.0)
    """
    first, second = _fitted_arrays(a), _fitted_arrays(b)
    if set(first) != set(second):
        only = sorted(set(first) ^ set(second))
        raise ValueError(f"the models do not have the same fitted arrays: {only} in one only")
    differences = {}
    for name in sorted(first):
        u, v = first[name], second[name]
        if u.shape != v.shape:
            raise ValueError(f"{name} has shape {u.shape} in one model and {v.shape} in the other")
        if name in ignore:
            continue
        if u.size == 0:
            differences[name] = 0.0
        elif np.issubdtype(u.dtype, np.number) and np.issubdtype(v.dtype, np.number):
            gap = np.abs(u.astype(np.float64) - v.astype(np.float64))
            both_missing = np.isnan(u.astype(np.float64)) & np.isnan(v.astype(np.float64))
            gap = np.where(both_missing, 0.0, gap)
            differences[name] = float('inf') if np.isnan(gap).any() else float(gap.max())
        else:
            differences[name] = 0.0 if np.array_equal(u, v) else float('inf')
    agreement = None
    if X is not None:
        agreement = float(np.mean(np.asarray(a.predict(X)) == np.asarray(b.predict(X))))
    return ModelComparison(
        identical=fingerprint_arrays(first) == fingerprint_arrays(second),
        max_difference=max(differences.values(), default=0.0),
        differences=differences,
        agreement=agreement,
    )
