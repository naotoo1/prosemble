"""Shared mixins for model base classes."""

import inspect

import jax.numpy as jnp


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
            # what fit() has stored: absent after construction, or reset to None by it
            if name not in now or (now[name] is None and old is not None
                                   and name not in settings):
                now[name] = old
        return self


class QuantizationMixin:
    """Mixin for quantizing/dequantizing fitted model parameters.

    Supports float16, bfloat16, and int8 (with per-tensor scale factors).

    Subclasses override ``_get_quantizable_attrs`` to declare which
    fitted attributes are eligible for quantization.
    """

    _VALID_DTYPES = {
        'float16': jnp.float16,
        'bfloat16': jnp.bfloat16,
        'int8': 'int8',
    }

    def _get_quantizable_attrs(self) -> list[str]:
        """Return attribute names of quantizable parameters.

        Subclasses override to return e.g. ``['centroids_']`` or
        ``['prototypes_']``. Default returns empty list.
        """
        return []

    def quantize(self, dtype='float16'):
        """Quantize model parameters to lower precision.

        Post-training quantization for smaller model size and faster inference.

        Parameters
        ----------
        dtype : str
            Target precision: 'float16', 'bfloat16', or 'int8'.

        Returns
        -------
        self
        """
        self._check_fitted()
        if dtype not in self._VALID_DTYPES:
            raise ValueError(
                f"dtype must be one of {list(self._VALID_DTYPES.keys())}, got '{dtype}'"
            )

        if dtype == 'int8':
            self._quantize_int8()
        else:
            target = self._VALID_DTYPES[dtype]
            self._quantize_float(target)

        self._quantized_dtype = dtype
        return self

    def dequantize(self):
        """Restore model parameters to float32.

        Returns
        -------
        self
        """
        self._check_fitted()
        if not hasattr(self, '_quantized_dtype') or self._quantized_dtype is None:
            return self

        if self._quantized_dtype == 'int8':
            self._dequantize_int8()
        else:
            self._dequantize_float()

        self._quantized_dtype = None
        return self

    @property
    def is_quantized(self) -> bool:
        """Whether model parameters are currently quantized."""
        return getattr(self, '_quantized_dtype', None) is not None

    @property
    def quantized_dtype(self) -> str | None:
        """Current quantization dtype, or None if not quantized."""
        return getattr(self, '_quantized_dtype', None)

    def _quantize_float(self, target_dtype):
        """Convert parameters to float16/bfloat16."""
        for attr in self._get_quantizable_attrs():
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, val.astype(target_dtype))

    def _quantize_int8(self):
        """Quantize parameters to int8 with per-tensor scale factors."""
        self._int8_scales = {}
        for attr in self._get_quantizable_attrs():
            val = getattr(self, attr)
            if val is not None:
                val_f32 = val.astype(jnp.float32)
                abs_max = jnp.max(jnp.abs(val_f32))
                scale = abs_max / 127.0
                quantized = jnp.round(val_f32 / (scale + 1e-10)).astype(jnp.int8)
                setattr(self, attr, quantized)
                self._int8_scales[attr] = scale

    def _dequantize_float(self):
        """Restore float16/bfloat16 parameters to float32."""
        for attr in self._get_quantizable_attrs():
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, val.astype(jnp.float32))

    def _dequantize_int8(self):
        """Restore int8 parameters to float32 using stored scales."""
        scales = getattr(self, '_int8_scales', {})
        for attr in self._get_quantizable_attrs():
            val = getattr(self, attr)
            if val is not None and attr in scales:
                setattr(self, attr, val.astype(jnp.float32) * scales[attr])
        self._int8_scales = {}
