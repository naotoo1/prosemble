"""
Unified save/load serialization for all prosemble model families.

Provides :class:`SerializationMixin` — a mixin that consolidates the
save/load logic previously duplicated across ``SupervisedPrototypeModel``,
``UnsupervisedPrototypeModel``, and ``FuzzyClusteringBase``.

Model-family-specific differences are handled via hook methods that
subclasses override.
"""

from __future__ import annotations

import functools
import importlib
import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np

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
            f"distance, kernel or similarity function of prosemble, so it is not "
            f"imported. {give}")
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
    _saved_functions = ('distance_fn', 'similarity_fn')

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
            Quantize before saving: ``'float16'``, ``'bfloat16'``, or
            ``'int8'``.  The model in memory is unchanged.
        """
        self._check_fitted()

        # Temporarily quantize if requested
        originals: dict = {}
        if quantize is not None and not self.is_quantized:
            for attr in self._get_quantizable_attrs():
                originals[attr] = getattr(self, attr)
            self.quantize(quantize)

        arrays = self._get_fitted_arrays()
        hyperparams = self._get_hyperparams()

        metadata = {
            'schema_version': _SCHEMA_VERSION,
            'class_name': type(self).__name__,
            'module': type(self).__module__,
            'hyperparams': hyperparams,
            'fitted_array_names': list(arrays.keys()),
            'quantized_dtype': self.quantized_dtype,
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

        # Merge family-specific metadata
        metadata.update(self._get_save_metadata())

        # int8 scale factors
        if self.quantized_dtype == 'int8' and hasattr(self, '_int8_scales'):
            for attr, scale in self._int8_scales.items():
                arrays[f'__scale__{attr}'] = np.asarray(scale)
            metadata['int8_scale_keys'] = list(self._int8_scales.keys())

        # Optimizer state (supervised only)
        self._save_optimizer_state(arrays, metadata)

        save_dict = {'__metadata__': np.array(json.dumps(metadata))}
        save_dict.update(arrays)
        np.savez_compressed(path, **save_dict)

        # Restore originals (no precision loss in memory)
        if originals:
            for attr, val in originals.items():
                setattr(self, attr, val)
            self._quantized_dtype = None
            if hasattr(self, '_int8_scales'):
                self._int8_scales = {}

    @classmethod
    def load(cls, path: str, **functions):
        """Load a fitted model from an NPZ file.

        Parameters
        ----------
        path : str
            Path to the ``.npz`` file.
        **functions
            ``distance_fn`` (and ``similarity_fn`` for CBC) to use. A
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
            if name not in functions:
                hyperparams[name] = _find_function(reference, name, class_name)
        hyperparams.update(functions)

        model = model_cls(**hyperparams)

        # Restore fitted arrays
        arrays = {name: data[name] for name in metadata['fitted_array_names']}
        model._set_fitted_arrays(arrays)

        # Restore family-specific metadata
        model._restore_metadata(metadata)
        model.saved_with_ = metadata.get('versions')

        # Restore quantization state
        q_dtype = metadata.get('quantized_dtype')
        if q_dtype:
            model._quantized_dtype = q_dtype
            if q_dtype == 'int8':
                model._int8_scales = {}
                for attr in metadata.get('int8_scale_keys', []):
                    scale_key = f'__scale__{attr}'
                    if scale_key in data:
                        model._int8_scales[attr] = jnp.asarray(data[scale_key])

        # Restore optimizer state (supervised only)
        model._load_optimizer_state(data, metadata)

        return model
