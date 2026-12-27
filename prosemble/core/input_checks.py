"""
Checks of the data given to a model.

A model that is handed a NaN, labels that are not whole numbers or weights
below zero can still compute something, and the result looks like any
other. The functions here stop such input with a message that names what
is wrong and where.
"""

import contextvars
import functools
import inspect
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from prosemble.core.progress import default_progress_bar


def check_finite(X, name='X'):
    """Raise ``ValueError`` if ``X`` holds NaN or infinite values.

    Parameters
    ----------
    X : array-like
        Anything else than an array of floating point numbers is passed
        without a check, and so is an array that is being traced by JAX.
    name : str
        How the array is called in the message.
    """
    if X is None or isinstance(X, jax.core.Tracer):
        return
    if isinstance(X, jax.Array):
        if not jnp.issubdtype(X.dtype, jnp.inexact) or bool(jnp.all(jnp.isfinite(X))):
            return
        values = np.asarray(X)
    else:
        try:
            values = np.asarray(X)
        except (TypeError, ValueError):
            return
        if values.dtype.kind not in 'fc' or np.isfinite(values).all():
            return
    bad = np.argwhere(~np.isfinite(values))
    first = bad[0]
    if values.ndim == 2:
        place = f"row {first[0]}, column {first[1]}"
    else:
        place = f"position {tuple(int(index) for index in first)}"
    raise ValueError(
        f"{name} contains NaN or Inf values: {len(bad)} in total, the first at {place}. "
        "Remove or replace them before giving the data to the model.")


def class_labels(y, name='y', n_samples=None):
    """The labels as a one-dimensional int32 array, checked.

    Raises ``ValueError`` for labels that are not one per sample, that are
    not whole numbers (they would be cut off) or that are not numbers.
    """
    if isinstance(y, jax.core.Tracer):
        return jnp.asarray(y, dtype=jnp.int32)
    values = np.asarray(y)
    if values.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, one label per sample; got shape {values.shape}")
    if n_samples is not None and len(values) != n_samples:
        raise ValueError(f"X has {n_samples} samples, {name} has {len(values)} labels")
    kind = values.dtype.kind
    if kind == 'f':
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN or Inf values")
        fractional = values[values != np.round(values)]
        if fractional.size:
            raise ValueError(
                f"{name} holds labels that are not whole numbers, such as "
                f"{float(fractional[0])}. Class labels must be integers; they are not "
                "rounded for you.")
    elif kind not in 'iub':
        raise ValueError(
            f"{name} must hold integer class labels, got dtype {values.dtype}. Map "
            "other labels to integers first, for example with "
            "numpy.unique(y, return_inverse=True).")
    return jnp.asarray(values, dtype=jnp.int32)


def sample_weights(weights, n_samples):
    """The weights as a float32 array, checked: one per sample, finite, not negative."""
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (n_samples,):
        raise ValueError(
            f"sample_weight must have shape ({n_samples},), one weight per sample; "
            f"got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("sample_weight contains NaN or Inf values")
    if (values < 0).any():
        raise ValueError(
            f"sample_weight contains negative values ({int((values < 0).sum())} of "
            f"{n_samples}); a weight says how much a sample counts and cannot be below 0")
    if not values.sum() > 0:
        raise ValueError("sample_weight is zero for every sample")
    return jnp.asarray(values, dtype=jnp.float32)


#: The models whose ``X`` has been checked by a call that is still running,
#: per thread and per task, so that a method that calls another method of
#: the same model does not check the same array again.
_checked = contextvars.ContextVar('prosemble_checked_models', default=frozenset())



def check_subspace_dim(subspace_dim, space_dim, space='the data'):
    """Refuse a tangent subspace that fills the whole space.

    The tangent distance is the squared norm of the part of a difference
    that lies outside the span of the basis :math:`\\Omega`. A basis of
    ``space_dim`` or more directions spans the whole space, so that part
    is zero for every difference: all distances are 0 and the model
    cannot tell the classes apart.

    Parameters
    ----------
    subspace_dim : int
        Number of basis directions per prototype.
    space_dim : int
        Dimension of the space the basis lives in.
    space : str
        Name of that space, for the message.

    Raises
    ------
    ValueError
        If ``subspace_dim >= space_dim``.
    """
    if subspace_dim >= space_dim:
        raise ValueError(
            f"subspace_dim={subspace_dim} must be smaller than the dimension "
            f"of {space} ({space_dim}): a subspace of {subspace_dim} directions "
            f"spans all of it, so every tangent distance is 0.")


_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def caller_stacklevel():
    """``stacklevel`` for a warning raised here that names the user's line.

    Counts the frames from the function that calls ``warnings.warn`` up to
    the first one outside prosemble, so the warning points at the user's
    call however many wrappers and ``super()`` calls lie in between.
    """
    frame, level = sys._getframe(1), 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    return level


def is_outermost(model):
    """Whether the running method was called by the user, not by another model."""
    return _checked.get() <= {id(model)}


def _checks_X(method):
    """Wrap a method so that its ``X`` is checked once, by the outermost call."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        running = _checked.get()
        if id(self) in running:
            return method(self, *args, **kwargs)
        check_finite(args[0] if args else kwargs.get('X'))
        token = _checked.set(running | {id(self)})
        try:
            if method.__name__ == 'fit':
                with default_progress_bar(self):
                    return method(self, *args, **kwargs)
            return method(self, *args, **kwargs)
        finally:
            _checked.reset(token)

    wrapper._checks_input = True
    return wrapper


class InputCheckMixin:
    """Check ``X`` in every public method of a model that takes it first.

    ``fit``, ``predict``, ``predict_proba``, ``transform`` and all other
    public methods whose first argument is called ``X`` refuse NaN and
    infinite values, in every model class, without a line in the class.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Looked up through the MRO, so that a method that comes from a mixin
        # is covered too; one that is wrapped already is left alone.
        for name in dir(cls):
            if name.startswith('_'):
                continue
            method = inspect.getattr_static(cls, name, None)
            if not inspect.isfunction(method) or getattr(method, '_checks_input', False):
                continue
            parameters = list(inspect.signature(method).parameters)
            if len(parameters) > 1 and parameters[1] == 'X':
                setattr(cls, name, _checks_X(method))
