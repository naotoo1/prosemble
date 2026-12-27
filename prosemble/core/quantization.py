"""Mixins shared by the model base classes.

:class:`MetadataCollectorMixin` gives every model its settings interface
(``get_params``, ``set_params``). :class:`QuantizationMixin` stores the
parameters of a fitted model with fewer bits (``quantize``,
``save(path, quantize=...)``).
"""

import inspect

import jax.numpy as jnp
import numpy as np


class MetadataCollectorMixin:
    """Mixin that auto-collects _hyperparams and _fitted_array_names from MRO.

    Any base class that declares per-class ``_hyperparams`` and
    ``_fitted_array_names`` tuples can inherit this mixin to get
    ``_all_hyperparams`` and ``_all_fitted_array_names`` aggregated
    automatically across the entire class hierarchy.
    """

    _hyperparams: tuple[str, ...] = ()
    _fitted_array_names: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        all_hp: list[str] = []
        all_fa: list[str] = []
        for klass in reversed(cls.__mro__):
            for name in getattr(klass, '_hyperparams', ()):
                if name not in all_hp:
                    all_hp.append(name)
            for name in getattr(klass, '_fitted_array_names', ()):
                if name not in all_fa:
                    all_fa.append(name)
        cls._all_hyperparams = tuple(all_hp)
        cls._all_fitted_array_names = tuple(all_fa)

    @classmethod
    def _constructor_parameters(cls):
        """Names and defaults of the settings the constructor accepts.

        These are the parameters of ``__init__`` and, as long as an
        ``__init__`` takes ``**kwargs`` and hands them on, those of the next
        ``__init__`` in the method resolution order. A constructor without
        ``**kwargs`` ends the chain: what its parents accept beyond it
        cannot be given to this class.
        """
        found = {}
        for klass in cls.__mro__:
            init = klass.__dict__.get('__init__')
            if init is None or klass is object:
                continue
            hands_on = False
            for name, parameter in inspect.signature(init).parameters.items():
                if name == 'self' or parameter.kind == parameter.VAR_POSITIONAL:
                    continue
                if parameter.kind == parameter.VAR_KEYWORD:
                    hands_on = True
                elif name not in found:
                    found[name] = parameter.default
            if not hands_on:
                break
        return found

    def get_params(self, deep=True):
        """Get parameters for this estimator.

        The settings the constructor accepts, with their current values:
        ``type(model)(**model.get_params())`` builds an equal, unfitted
        model.

        Parameters
        ----------
        deep : bool, default=True
            Ignored (present for sklearn compatibility).

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        return {name: getattr(self, name, default)
                for name, default in self._constructor_parameters().items()}

    def set_params(self, **params):
        """Change settings of this estimator.

        The constructor is run again with the current settings and the
        changed ones, so a changed setting is checked like a constructor
        argument and everything built from the settings (the optimizer, the
        random key) is built anew: ``model.set_params(lr=0.1)`` trains like
        a model constructed with ``lr=0.1``. What was fitted is kept.

        Parameters
        ----------
        **params
            Estimator parameters to set.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            For a name that is not a parameter of the estimator. A value
            the constructor refuses raises what the constructor raises. In
            both cases the estimator is left unchanged.
        """
        valid = self.get_params()
        for key in params:
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter '{key}' for {type(self).__name__}. "
                    f"Valid parameters: {sorted(valid.keys())}"
                )
        if not params:
            return self

        settings = {**valid, **params}
        before = dict(vars(self))
        try:
            type(self).__init__(self, **settings)
        except Exception:
            vars(self).clear()
            vars(self).update(before)
            raise
        now = vars(self)
        for name, old in before.items():
            # what fit() has stored: absent after construction, or reset by it
            if name not in now or (old is not None and name not in settings
                                   and (now[name] is None or name.endswith('_'))):
                now[name] = old
        return self


_INT8_STEPS = 255
_FORMATS = ('float16', 'bfloat16', 'int8')


def _encode(value, dtype, name='array'):
    """The stored parts of a float array in the storage format ``dtype``.

    ``'int8'``
        ``codes`` (int8), ``low`` and ``high`` (float32). The values are
        placed on 256 evenly spaced levels between the smallest and the
        largest value. Arrays with two or more axes get their own ``low``
        and ``high`` for every index of the last axis, so that every
        feature of a set of prototypes is stored on its own scale.
    ``'float16'``
        ``codes`` (float16).
    ``'bfloat16'``
        ``codes`` (the 16 bits of each bfloat16 number as uint16, which is
        a type a NumPy file can hold).

    Raises
    ------
    ValueError
        If the array holds a value that is not finite, or one the format
        cannot hold.
    """
    value = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} holds values that are not finite, so it cannot "
                         f"be quantized.")
    if dtype == 'int8':
        axes = tuple(range(value.ndim - 1)) if value.ndim >= 2 else None
        low = value.min(axis=axes, keepdims=True)
        high = value.max(axis=axes, keepdims=True)
        span = high.astype(np.float64) - low
        level = np.round((value.astype(np.float64) - low)
                         / np.where(span > 0, span, 1.0) * _INT8_STEPS)
        return {'codes': (level - 128).astype(np.int8), 'low': low, 'high': high}
    with np.errstate(over='ignore'):
        codes = value.astype(np.float16 if dtype == 'float16' else jnp.bfloat16)
    if not np.all(np.isfinite(codes.astype(np.float32))):
        raise ValueError(
            f"{name} holds values up to {float(np.max(np.abs(value))):.6g} in size, "
            f"which {dtype} cannot hold"
            + (" (its largest number is 65504). Use 'int8' or 'bfloat16'."
               if dtype == 'float16' else ". Use 'int8'."))
    return {'codes': codes.view(np.uint16) if dtype == 'bfloat16' else codes}


def _decode(parts, dtype):
    """The float32 array that the stored ``parts`` stand for."""
    codes = np.asarray(parts['codes'])
    if dtype == 'int8':
        if 'scale' in parts:          # files of prosemble 2.5.0 and earlier
            return codes.astype(np.float32) * np.asarray(parts['scale'], dtype=np.float32)
        low = np.asarray(parts['low'], dtype=np.float64)
        high = np.asarray(parts['high'], dtype=np.float64)
        share = (codes.astype(np.float64) + 128) / _INT8_STEPS
        return (low + (high - low) * share).astype(np.float32)
    if dtype == 'bfloat16':
        codes = codes.view(jnp.bfloat16)
    return codes.astype(np.float32)


class QuantizationMixin:
    """Storing the parameters of a fitted model with fewer bits.

    Quantizing rounds the parameters to the numbers a smaller storage
    format can hold. It is a matter of storage only: the parameters of a
    quantized model are float32 arrays that hold the rounded numbers, and
    every prediction is computed in float32. A model quantized in memory
    therefore predicts exactly like the model loaded from a quantized
    file, which makes it possible to check what the rounding costs before
    a file is handed on.

    The formats and what they round to:

    ``'int8'``
        256 evenly spaced levels between the smallest and the largest
        value. A stored number differs from the trained one by at most
        ``(largest - smallest) / 510`` (plus the rounding of float32
        itself), and the smallest and the largest value are kept exactly,
        so no number leaves the range of the trained ones: what was
        positive stays positive. Prototypes, matrices and every
        other array with two or more axes are stored feature by feature
        (one pair of smallest and largest value per index of the last
        axis), so a feature measured in thousands does not take the
        precision away from one measured in tenths, and shifting the data
        by a constant does not change what is lost.
    ``'float16'``
        Half precision: the relative error of a stored number is at most
        ``2**-11`` (0.05 %); numbers below ``6e-5`` in size are stored to
        within ``3e-8``. Numbers above 65504 in size cannot be stored;
        asking for it raises an error.
    ``'bfloat16'``
        The range of float32 with a relative error of at most ``2**-8``
        (0.4 %).

    The relative error of the two float formats is relative to the size of
    a number, not to the spread of the data: for prototypes far from the
    origin (temperatures in kelvin, years) ``'int8'`` keeps more.

    Subclasses override ``_get_quantizable_attrs`` to name the fitted
    attributes that are stored this way.
    """

    def _get_quantizable_attrs(self) -> list[str]:
        """Return attribute names of quantizable parameters.

        Subclasses override to return e.g. ``['centroids_']`` or
        ``['prototypes_']``. Default returns empty list.
        """
        return []

    def _check_format(self, dtype):
        if dtype not in _FORMATS:
            raise ValueError(
                f"dtype must be one of {list(_FORMATS)}, got '{dtype}'")

    def _encoded(self, dtype):
        """The stored parts of every quantizable parameter the model has."""
        parts = {}
        for name in self._get_quantizable_attrs():
            value = getattr(self, name, None)
            if value is not None and np.size(value) > 0:
                parts[name] = _encode(value, dtype, name)
        return parts

    def _quantized(self):
        """``(format, stored parts)`` if the parameters are quantized now.

        The parameters count as quantized as long as they are the numbers
        the stored parts stand for. Parameters that were changed after
        ``quantize()``, by further training for example, are not.
        """
        dtype = getattr(self, '_quantized_dtype', None)
        parts = getattr(self, '_quantized_parts', None)
        if dtype is None or not parts:
            return None, {}
        for name, stored in parts.items():
            value = getattr(self, name, None)
            if value is None or not np.array_equal(np.asarray(value), _decode(stored, dtype)):
                return None, {}
        return dtype, parts

    def _quantized_for_file(self, dtype=None):
        """``(format, stored parts)`` to write to a file.

        Without ``dtype`` the model is written as it is: quantized if it
        is, in full otherwise. With ``dtype`` the stored parts are those of
        that format; the model in memory is not touched.
        """
        current, parts = self._quantized()
        if dtype is None or dtype == current:
            return current, parts
        self._check_format(dtype)
        return dtype, self._encoded(dtype)

    def _set_quantized(self, dtype, parts):
        """Put the numbers of the stored parts into the parameters."""
        for name, stored in parts.items():
            value = _decode(stored, dtype)
            current = getattr(self, name, None)
            if current is None or not np.array_equal(np.asarray(current), value):
                setattr(self, name, jnp.asarray(value))
        self._quantized_dtype = dtype
        self._quantized_parts = parts

    def quantize(self, dtype='float16'):
        """Round the parameters to the numbers a storage format can hold.

        The parameters stay float32 arrays and now hold the rounded
        numbers, so the model predicts as a model loaded from a file
        written with ``save(path, quantize=dtype)`` does: compare its
        predictions with those of the trained model to see what the
        format costs. ``save`` writes a quantized model in the small
        format.

        Parameters
        ----------
        dtype : str
            ``'float16'``, ``'bfloat16'`` or ``'int8'``.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            For an unknown format, and for parameters the format cannot
            hold (numbers above 65504 in size with ``'float16'``). The
            model is left unchanged.
        """
        self._check_fitted()
        self._check_format(dtype)
        self._set_quantized(dtype, self._encoded(dtype))
        # What a model derives from its parameters (another form of them
        # that it computes with) is derived again, the way load() does it.
        self._set_fitted_arrays(self._get_fitted_arrays())
        return self

    def dequantize(self):
        """Treat the model as an ordinary float32 model again.

        The parameters keep their rounded numbers: what quantizing took
        away does not come back. From here on ``save`` writes the model in
        full.

        Returns
        -------
        self
        """
        self._check_fitted()
        self._quantized_dtype = None
        self._quantized_parts = {}
        return self

    @property
    def is_quantized(self) -> bool:
        """Whether the parameters hold the rounded numbers of a storage format."""
        return self._quantized()[0] is not None

    @property
    def quantized_dtype(self) -> str | None:
        """The storage format the parameters are rounded to, or None."""
        return self._quantized()[0]
