"""
Unified save/load serialization for all prosemble model families.

Provides :class:`SerializationMixin` — a mixin that consolidates the
save/load logic previously duplicated across ``SupervisedPrototypeModel``,
``UnsupervisedPrototypeModel``, and ``FuzzyClusteringBase``.

Model-family-specific differences are handled via hook methods that
subclasses override.
"""

from __future__ import annotations

import os
import functools
import importlib
import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from prosemble.core.quantization import _decode

#: Current schema version stamped into new save files.
_SCHEMA_VERSION = 1


def _versions() -> dict:
    """Versions of the packages a saved model was produced with."""
    from importlib import metadata

    found = {}
    for name in ('prosemble', 'jax', 'jaxlib', 'numpy', 'optax'):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


#: Modules whose functions a saved model may name. ``load`` imports from
#: these and from nowhere else, so that a model file cannot make Python
#: import or call anything that is not a distance of this package.
_FUNCTION_MODULES = (
    'prosemble.core.distance',
    'prosemble.core.kernel',
    'prosemble.core.similarities',
    'prosemble.core.activations',
)


_PLAIN_TYPES = (type(None), bool, int, float, str)


def _plain(value):
    """Whether *value* is a number, a string, a bool, None or a list of those."""
    if type(value) in (list, tuple):
        return all(_plain(entry) for entry in value)
    return type(value) in _PLAIN_TYPES


def _package_function(module, name):
    """The function *name* of *module* if a saved model may name it, else None."""
    if module not in _FUNCTION_MODULES or not isinstance(name, str) \
            or not name.isidentifier() or name.startswith('_'):
        return None
    found = getattr(importlib.import_module(module), name, None)
    if not callable(found) or getattr(found, '__module__', None) != module:
        return None
    return found


def _described(function):
    """Module and name of a function, for messages."""
    if isinstance(function, functools.partial):
        return f"functools.partial({_described(function.func)}, ...)"
    name = getattr(function, '__qualname__', None) or getattr(function, '__name__', None)
    module = getattr(function, '__module__', None)
    return f"{module}.{name}" if module and name else repr(function)


def _function_reference(function):
    """What is written to the file for a function.

    A distance, kernel or similarity function of this package is stored by
    module and name, and a ``functools.partial`` of one with plain
    arguments (numbers, strings, lists of them) with its arguments.
    Anything else, a function of the user included, is stored as
    ``{'not_saved': description}``: the file then holds its name only, and
    the function has to be given to ``load``.
    """
    inner, partial = function, None
    if isinstance(function, functools.partial):
        inner = function.func
        if _plain(list(function.args)) and all(
                isinstance(k, str) and _plain(v) for k, v in function.keywords.items()):
            partial = {'args': list(function.args), 'keywords': dict(function.keywords)}
        else:
            return {'not_saved': _described(function)}
    module = getattr(inner, '__module__', None)
    name = getattr(inner, '__name__', None)
    if module is not None and _package_function(module, name) is inner:
        reference = {'module': module, 'name': name}
        if partial is not None:
            reference['partial'] = json.loads(json.dumps(partial))
        return reference
    return {'not_saved': _described(function)}


def _find_function(reference, setting, class_name):
    """The function a file refers to. ``ValueError`` if it has to be given."""
    give = f"Give it to load: {class_name}.load(path, {setting}=...)"
    if not isinstance(reference, dict) or 'not_saved' in reference \
            or 'cannot_be_found' in reference:
        described = reference.get('not_saved', reference.get('cannot_be_found')) \
            if isinstance(reference, dict) else reference
        raise ValueError(
            f"this {class_name} was trained with {setting}={described}, which is "
            f"not a function of prosemble and is therefore not in the file. {give}")
    module, name = reference.get('module'), reference.get('name')
    function = _package_function(module, name)
    if function is None:
        raise ValueError(
            f"this {class_name} names {setting}={module}.{name}, which is not a "
            f"distance, kernel, similarity or activation function of prosemble, "
            f"so it is not imported. {give}")
    if 'partial' in reference:
        partial = reference['partial']
        args, keywords = partial.get('args', []), partial.get('keywords', {})
        if not _plain(args) or not isinstance(keywords, dict) \
                or not all(isinstance(k, str) and _plain(v) for k, v in keywords.items()):
            raise ValueError(
                f"this {class_name} names arguments of {setting} that are not plain "
                f"numbers or strings. {give}")
        function = functools.partial(function, *args, **keywords)
    return function


#: Prefix, in the file, of fitted attributes that the hooks of a model class
#: do not name: they are stored as they are found on the model.
_FITTED_PREFIX = '__fitted__.'
_QUANTIZED_PREFIX = '__quantized__.'
_QUANTIZED_PARTS = ('codes', 'low', 'high', 'scale')
_PRIVATE_PREFIX = '__private__.'


def _is_number(value):
    """A Python or NumPy number or bool, not an array."""
    if isinstance(value, (bool, int, float)):
        return True
    return isinstance(value, np.generic) and value.dtype.kind in 'biuf'


def _is_numeric_array(value):
    return isinstance(value, (np.ndarray, jax.Array)) and value.dtype.kind in 'biufc'


def _quantized_parts(data, metadata):
    """The stored parts of the quantized parameters of a file, by attribute.

    Files of prosemble 2.5.0 and earlier hold the codes under the name of
    the attribute itself: float16 arrays, int8 arrays with one scale each
    under ``__scale__<name>``, and bfloat16 arrays as arrays of two untyped
    bytes.
    """
    dtype = metadata.get('quantized_dtype')
    if not dtype:
        return {}
    if 'quantized' in metadata:
        return {name: {part: data[f'{_QUANTIZED_PREFIX}{name}.{part}']
                       for part in parts if part in _QUANTIZED_PARTS}
                for name, parts in metadata['quantized'].items() if _fitted_name(name)}
    found = {}
    for name in metadata.get('fitted_array_names', []):
        codes = data[name]
        if dtype == 'int8' and f'__scale__{name}' in data.files:
            found[name] = {'codes': codes, 'scale': data[f'__scale__{name}']}
        elif dtype == 'float16' and codes.dtype == np.float16:
            found[name] = {'codes': codes}
        elif dtype == 'bfloat16' and codes.dtype.kind == 'V' and codes.dtype.itemsize == 2:
            found[name] = {'codes': codes.view(np.uint16)}
    return found


def _tree_arrays(name, tree):
    """The arrays of a nested structure, keyed by where they are in it.

    ``tree`` is an array or lists, tuples and dicts of arrays, such as the
    weights of a network: ``[(W0, b0), (W1, b1)]`` gives the keys
    ``name.list0.tuple0``, ``name.list0.tuple1``, ``name.list1.tuple0``
    and ``name.list1.tuple1``. Each array comes with ``'jax'`` or
    ``'numpy'``, the kind it is restored as. Returns ``None`` if the
    structure holds anything else than numbers, or a dict key that is not a
    plain name: such an attribute is not written.
    """
    found = {}

    def walk(node, path):
        if isinstance(node, dict):
            if not node:
                return False
            for key, value in node.items():
                if not isinstance(key, str) or not key.isidentifier():
                    return False
                if not walk(value, f'{path}.key-{key}'):
                    return False
            return True
        if type(node) in (list, tuple):
            if not node:
                return False
            kind = 'tuple' if type(node) is tuple else 'list'
            return all(walk(value, f'{path}.{kind}{index}')
                       for index, value in enumerate(node))
        if _is_numeric_array(node) or _is_number(node):
            found[path] = (np.asarray(node), 'jax' if isinstance(node, jax.Array) else 'numpy')
            return True
        return False

    return found if walk(tree, name) else None


def _tree_from_arrays(name, arrays):
    """Build the structure that ``_tree_arrays`` took apart.

    ``arrays`` maps the keys to ``(array, kind)``. A NumPy array stays one,
    so that 64-bit values are not rounded to 32 bits.
    """
    def restored(pair):
        value, kind = pair
        return jnp.asarray(value) if kind == 'jax' else np.asarray(value)

    entries = []
    for key, value in arrays.items():
        if key == name:
            return restored(value)
        if key.startswith(name + '.'):
            entries.append((key[len(name) + 1:].split('.'), value))

    def build(items):
        if len(items) == 1 and not items[0][0]:
            return restored(items[0][1])
        children = {}
        for parts, value in items:
            if not parts:
                raise ValueError(f"the saved structure of {name} is not consistent")
            children.setdefault(parts[0], []).append((parts[1:], value))
        heads = list(children)
        if all(head.startswith('key-') for head in heads):
            return {head[4:]: build(children[head]) for head in heads}
        for kind in ('list', 'tuple'):
            if all(head.startswith(kind) and head[len(kind):].isdigit() for head in heads):
                wanted = [f'{kind}{index}' for index in range(len(heads))]
                if sorted(wanted) != sorted(heads):
                    break
                built = [build(children[head]) for head in wanted]
                return tuple(built) if kind == 'tuple' else built
        raise ValueError(f"the saved structure of {name} is not consistent")

    return build(entries) if entries else None


class _NotStorable(Exception):
    """A setting that cannot be written as plain data."""


def _encode_setting(value):
    """A training setting as plain JSON data, or ``_NotStorable``.

    Numbers, strings, booleans, None, lists and dictionaries of them are
    kept. A dictionary with integer keys (``class_weight``, the boundaries
    of a piecewise schedule) is written as a list of pairs, because JSON
    keys are strings. Functions and objects (a pre-built optimizer, a
    schedule function, callbacks) are not storable.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) in _PLAIN_TYPES:
        return value
    if type(value) in (list, tuple):
        return [_encode_setting(entry) for entry in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: _encode_setting(entry) for key, entry in value.items()}
        if all(isinstance(key, (int, np.integer)) and not isinstance(key, bool)
               for key in value):
            return {_INT_KEYS: [[int(key), _encode_setting(entry)]
                                for key, entry in value.items()]}
    raise _NotStorable(repr(value))


def _decode_setting(value):
    """The inverse of :func:`_encode_setting`."""
    if isinstance(value, list):
        return [_decode_setting(entry) for entry in value]
    if isinstance(value, dict):
        if set(value) == {_INT_KEYS}:
            return {int(key): _decode_setting(entry) for key, entry in value[_INT_KEYS]}
        return {key: _decode_setting(entry) for key, entry in value.items()}
    return value


_INT_KEYS = '__int_keys__'


def _fitted_name(name):
    """Whether *name* is how a fitted attribute is called: ``prototypes_``."""
    return (isinstance(name, str) and name.isidentifier()
            and name.endswith('_') and not name.startswith('_'))


def _json_value(value):
    """NumPy and JAX numbers and arrays, for ``json.dumps``."""
    if isinstance(value, (np.generic, np.ndarray, jax.Array)):
        return np.asarray(value).tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class SerializationMixin:
    """Mixin providing unified save/load for all model families.

    Subclasses customise behaviour by overriding the hook methods below.
    The ``_get_fitted_arrays`` / ``_set_fitted_arrays`` interface used by
    36+ model subclasses is **not** changed.
    """

    # ------------------------------------------------------------------
    # Hooks — override in subclasses
    # ------------------------------------------------------------------

    def _get_save_metadata(self) -> dict:
        """Return model-family-specific metadata fields.

        Returned dict is merged into the JSON metadata blob.
        Override in each base class (Supervised, Unsupervised, Fuzzy).
        """
        return {}

    def _restore_metadata(self, metadata: dict) -> None:
        """Restore model-family-specific fields from *metadata*.

        Called after the model is constructed and fitted arrays are set.
        """

    def _save_optimizer_state(self, arrays: dict, metadata: dict) -> None:
        """Serialize optimizer state into *arrays* / *metadata*.

        Only ``SupervisedPrototypeModel`` overrides this.
        """

    def _load_optimizer_state(self, data, metadata: dict) -> None:
        """Restore optimizer state from *data* and *metadata*.

        Only ``SupervisedPrototypeModel`` overrides this.
        """

    #: Settings that are functions and that predictions depend on. They are
    #: saved by their name and found again by ``load``.
    _saved_functions = ('distance_fn', 'similarity_fn', 'transfer_fn')

    #: Of these, the ones that steer training only: a model loads without
    #: them, with a warning, when they are not in the file.
    _training_functions = ('transfer_fn',)

    #: Settings that steer training only. They are written as plain data
    #: when they are plain data, so that training continued after ``load``
    #: runs with them. ``callbacks`` (objects) and ``devices`` (hardware of
    #: the machine) are never written; a pre-built optimizer or a schedule
    #: function cannot be, and ``save`` says so.
    _saved_settings = ('optimizer', 'lr_scheduler', 'lr_scheduler_kwargs',
                       'batch_size', 'patience', 'restore_best', 'class_weight',
                       'freeze_params', 'ema_decay', 'lookahead',
                       'gradient_accumulation_steps', 'gradient_checkpointing',
                       'use_scan', 'normalize_metric')

    #: Settings whose default has changed, with the value they had before.
    #: A file that does not hold such a setting was written before it was
    #: saved, so the model was trained with the old value, and ``load``
    #: builds it with that value rather than with the new default.
    _former_defaults = {}

    #: Private attributes that belong to the state of a fitted model: how
    #: far the neighbourhood range has decayed and by which factor it goes
    #: on (training continues from there), and parameters a model computes
    #: with in another form than its public attribute shows. They are
    #: written as they are, for the models that have them, so that a loaded
    #: model computes with the very numbers of the saved one.
    _saved_private = ('_gamma_init_actual', '_gamma_decay',
                      '_lambda_init_actual', '_lambda_decay', '_log_variances_')

    @classmethod
    def _pre_load_construct(cls, hyperparams: dict, metadata: dict) -> dict:
        """Modify *hyperparams* before model construction.

        Riemannian models override this to reconstruct the manifold object
        and remove manifold-specific keys from the dict.

        Must return the (possibly modified) hyperparams dict.
        """
        return hyperparams

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, path: str, quantize: str | None = None) -> None:
        """Save fitted model to an NPZ file.

        Parameters
        ----------
        path : str
            File path (``.npz`` extension added if not present).
        quantize : str, optional
            Write the parameters in a smaller storage format:
            ``'float16'``, ``'bfloat16'`` or ``'int8'`` (see
            :class:`~prosemble.core.quantization.QuantizationMixin` for
            what each of them rounds to). The model in memory is
            unchanged. A model that was quantized with ``quantize()`` is
            written in its format without this argument.

            A quantized file is meant for predicting. It does not hold
            the state of the optimizer, which would be larger than the
            quantized parameters; ``fit(resume=True)`` on a model loaded
            from it starts the optimizer anew.


        The file also holds the training settings (optimizer, schedule,
        ``batch_size``, ``freeze_params``, ...) and ``transfer_fn``, so
        that ``fit(resume=True)`` and ``partial_fit`` after ``load``
        train as the saved model did. A setting that is not plain data,
        such as an optax optimizer object, cannot be written: a warning
        names it, and the loaded model uses the default in its place.
        """
        self._check_fitted()

        quantized_dtype, quantized_parts = self._quantized_for_file(quantize)

        arrays = self._get_fitted_arrays()
        hyperparams = self._get_hyperparams()

        metadata = {
            'schema_version': _SCHEMA_VERSION,
            'class_name': type(self).__name__,
            'module': type(self).__module__,
            'hyperparams': hyperparams,
            'fitted_array_names': list(arrays.keys()),
            'quantized_dtype': quantized_dtype,
            'versions': _versions(),
        }

        # Functions the predictions depend on, by name
        accepted = getattr(type(self), '_constructor_parameters', dict)()
        functions = {}
        for name in self._saved_functions:
            function = getattr(self, name, None)
            if name not in accepted or function is None:
                continue
            functions[name] = _function_reference(function)
            if 'not_saved' in functions[name]:
                warnings.warn(
                    f"{name}={functions[name]['not_saved']} is not a function of "
                    f"prosemble, so the saved model holds its name only: give it "
                    f"again when the model is loaded, "
                    f"{type(self).__name__}.load(path, {name}=...).",
                    UserWarning, stacklevel=2)
        metadata['functions'] = functions

        # Training settings, as plain data
        settings, not_storable = {}, []
        for name in self._saved_settings:
            if name not in accepted or name in hyperparams or not hasattr(self, name):
                continue
            try:
                settings[name] = _encode_setting(getattr(self, name))
            except _NotStorable:
                not_storable.append(name)
        if not_storable:
            warnings.warn(
                f"{', '.join(not_storable)} of this {type(self).__name__} "
                f"{'is' if len(not_storable) == 1 else 'are'} not plain data and "
                f"not written to the file. Predictions do not depend on "
                f"{'it' if len(not_storable) == 1 else 'them'}; to train the "
                f"loaded model further with the same setting, set it again "
                f"with set_params.", UserWarning, stacklevel=2)
        metadata['training_settings'] = settings

        # Merge family-specific metadata
        metadata.update(self._get_save_metadata())

        # Fitted attributes that the hooks above do not name (the weights of
        # a network, a history, a scalar): written as they are found, so
        # that a loaded model has all that the trained one had.
        scalars, others = {}, {}
        for name, value in vars(self).items():
            if not _fitted_name(name) or value is None or name in arrays \
                    or name in metadata:
                continue
            if _is_number(value):
                scalars[name] = value.item() if isinstance(value, np.generic) else value
            else:
                leaves = _tree_arrays(_FITTED_PREFIX + name, value)
                if leaves:
                    others.update(leaves)
        metadata['fitted_scalars'] = scalars
        metadata['fitted_other_names'] = {key: kind for key, (_, kind) in others.items()}

        # Private state, see _saved_private. A private array is the exact
        # form of a parameter; a quantized file holds the rounded parameter
        # and the model loaded from it derives the private form from that.
        private_scalars, private_arrays = {}, {}
        for name in self._saved_private:
            value = vars(self).get(name)
            if _is_number(value):
                private_scalars[name] = value.item() if isinstance(value, np.generic) else value
            elif _is_numeric_array(value) and quantized_dtype is None:
                private_arrays[_PRIVATE_PREFIX + name] = (
                    np.asarray(value), 'jax' if isinstance(value, jax.Array) else 'numpy')
        metadata['private_scalars'] = private_scalars
        metadata['private_array_names'] = {key: kind
                                           for key, (_, kind) in private_arrays.items()}

        # Quantized parameters are written as their stored parts, in place
        # of the float32 array. The names stay in the lists above: load()
        # puts the decoded array where the float32 array would have been.
        quantized_arrays = {}
        for name, parts in quantized_parts.items():
            arrays.pop(name, None)
            others.pop(_FITTED_PREFIX + name, None)
            for part, value in parts.items():
                quantized_arrays[f'{_QUANTIZED_PREFIX}{name}.{part}'] = value
        metadata['quantized'] = {name: sorted(parts)
                                 for name, parts in quantized_parts.items()}

        # Optimizer state (supervised only); not part of a quantized file
        if quantized_dtype is None:
            self._save_optimizer_state(arrays, metadata)

        save_dict = {'__metadata__': np.array(json.dumps(metadata, default=_json_value))}
        save_dict.update(arrays)
        save_dict.update({key: value for key, (value, _) in others.items()})
        save_dict.update({key: value for key, (value, _) in private_arrays.items()})
        save_dict.update(quantized_arrays)
        np.savez_compressed(path, **save_dict)

    @classmethod
    def load(cls, path: str, **functions):
        """Load a fitted model from an NPZ file.

        Parameters
        ----------
        path : str
            Path to the ``.npz`` file.
        **functions
            ``distance_fn`` (and ``similarity_fn`` for CBC) to use, and
            ``transfer_fn`` for further training. A
            distance, kernel or similarity function of prosemble is found
            again from the file, also as a ``functools.partial`` with plain
            arguments. A function of your own is not in the file and has to
            be given here; so does the distance of a model saved with
            prosemble 2.5.0 or earlier, whose file does not name it and is
            otherwise loaded with the default distance.

        Returns
        -------
        model
            Reconstructed fitted model.

        Raises
        ------
        ValueError
            If the model was trained with a function that is not in the
            file and that is not given. A model is never loaded with
            another distance than the one it was trained with without
            notice, and loading a file never imports code from outside
            prosemble.
        """
        from prosemble.models import _MODEL_REGISTRY

        path = os.fspath(path)
        if not path.endswith('.npz'):
            path = path + '.npz'

        data = np.load(path, allow_pickle=False)
        metadata = json.loads(str(data['__metadata__']))

        class_name = metadata['class_name']
        if class_name not in _MODEL_REGISTRY:
            raise ValueError(f"Unknown model class: {class_name}")

        model_cls = _MODEL_REGISTRY[class_name]
        hyperparams = dict(metadata['hyperparams'])

        # Allow subclasses to modify hyperparams (e.g. manifold reconstruction)
        hyperparams = model_cls._pre_load_construct(hyperparams, metadata)

        # Functions the predictions depend on
        unknown = sorted(set(functions) - set(model_cls._saved_functions))
        if unknown:
            raise ValueError(
                f"load() takes {list(model_cls._saved_functions)} besides the path, "
                f"got {unknown}")
        for name, reference in metadata.get('functions', {}).items():
            if name in functions:
                continue
            if name in model_cls._training_functions and isinstance(reference, dict) \
                    and 'not_saved' in reference:
                # Predictions do not depend on it: load without it, and say so.
                warnings.warn(
                    f"this {class_name} was trained with {name}="
                    f"{reference['not_saved']}, which is not in the file; the "
                    f"loaded model predicts as the saved one, but further training "
                    f"uses the default unless you give it: "
                    f"{class_name}.load(path, {name}=...).", UserWarning, stacklevel=2)
                continue
            hyperparams[name] = _find_function(reference, name, class_name)
        hyperparams.update(functions)

        # Training settings (files written by 2.5.0 and earlier have none)
        accepted = getattr(model_cls, '_constructor_parameters', dict)()
        saved_settings = metadata.get('training_settings', {})
        for name, value in saved_settings.items():
            if name in model_cls._saved_settings and name in accepted \
                    and name not in hyperparams:
                hyperparams[name] = _decode_setting(value)
        for name, value in model_cls._former_defaults.items():
            if name not in saved_settings and name not in hyperparams:
                hyperparams[name] = value

        model = model_cls(**hyperparams)

        # Quantized parameters: decoded to float32 before anything is set
        quantized_dtype = metadata.get('quantized_dtype')
        quantized_parts = _quantized_parts(data, metadata)
        decoded = {name: _decode(parts, quantized_dtype)
                   for name, parts in quantized_parts.items()}

        # Restore fitted arrays
        arrays = {name: decoded[name] if name in decoded else data[name]
                  for name in metadata['fitted_array_names']}
        model._set_fitted_arrays(arrays)

        # Restore family-specific metadata
        model._restore_metadata(metadata)
        model.saved_with_ = metadata.get('versions')

        # Fitted attributes stored as they were found; what the hooks of
        # the class restored is left as it is.
        for name, value in metadata.get('fitted_scalars', {}).items():
            if _fitted_name(name) and _is_number(value) \
                    and getattr(model, name, None) is None:
                setattr(model, name, value)
        stored = {}
        for key, kind in metadata.get('fitted_other_names', {}).items():
            if key.startswith(_FITTED_PREFIX):
                name = key[len(_FITTED_PREFIX):]
                stored[key] = (decoded[name] if name in decoded else data[key], kind)
        for name in dict.fromkeys(
                key[len(_FITTED_PREFIX):].split('.')[0] for key in stored):
            if _fitted_name(name) and getattr(model, name, None) is None:
                setattr(model, name, _tree_from_arrays(_FITTED_PREFIX + name, stored))

        # Private state, after the hooks: they derive some of it from the
        # public attributes, which gives it back to within rounding only.
        for name, value in metadata.get('private_scalars', {}).items():
            if name in model_cls._saved_private and _is_number(value):
                setattr(model, name, value)
        for key, kind in metadata.get('private_array_names', {}).items():
            name = key[len(_PRIVATE_PREFIX):]
            if key.startswith(_PRIVATE_PREFIX) and name in model_cls._saved_private:
                setattr(model, name,
                        jnp.asarray(data[key]) if kind == 'jax' else data[key])

        # The parameters hold the decoded numbers; the model remembers the
        # stored parts, so that saving it again writes the same file.
        quantizable = set(model._get_quantizable_attrs())
        quantized_parts = {name: parts for name, parts in quantized_parts.items()
                           if name in quantizable}
        if quantized_parts:
            model._set_quantized(quantized_dtype, quantized_parts)

        # A file that lacks what the model needs to predict is refused here,
        # not at the first prediction.
        from prosemble.models.base import NotFittedError
        try:
            model._check_fitted()
        except NotFittedError:
            written_by = (metadata.get('versions') or {}).get('prosemble')
            raise ValueError(
                f"{path} does not hold everything a {class_name} needs to predict. "
                f"It was written by "
                f"{'prosemble ' + written_by if written_by else 'an earlier version of prosemble'}"
                f", which did not store all fitted parts of this model, so it cannot "
                f"be restored from this file: train the model again and save it with "
                f"this version.") from None

        # Restore optimizer state (supervised only)
        model._load_optimizer_state(data, metadata)

        return model
