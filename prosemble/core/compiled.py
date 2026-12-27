"""Compiled training loops, shared by models with the same settings.

A training loop reads the settings of its model while JAX traces it, and they
become constants of the compiled function. Two models can use one compiled
function if everything it read is equal. :func:`compiled_call` compares all
attributes of the models for this, by value, and hands the traced function a
view of the model that holds the compared attributes only. If it reads another
one, or if an attribute cannot be compared (a function or a class that does not
come from the library, a callback that draws), the function is compiled for the
one model alone.

The most recently used functions are kept, so their number, and with it the
memory they take, is bounded. ``jax.clear_caches()`` releases them.
"""

import functools
import sys
import threading
import types
import weakref
from collections import OrderedDict

import jax
import numpy as np

__all__ = ['compiled_call']

#: Compiled functions that are kept.
MAX_KEPT = 64

#: Attributes that a compiled function never reads. The names of results end
#: with an underscore, see ``_is_hidden``.
_NOT_READ = frozenset((
    'key', 'random_seed', 'callbacks', '_callbacks', '_settings_token',
    '_opt_state', '_saved_opt_leaves'))

_TRUSTED = frozenset(('prosemble', 'jax', 'jaxlib', 'optax', 'numpy'))
_LARGEST_ARRAY = 1 << 16        # values; a larger array is not compared


class _NotShared(Exception):
    """A compiled function depends on something that was not compared."""


class _Same:
    """An object as a key: equal only to itself."""

    __slots__ = ('value',)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, _Same) and self.value is other.value


class _Key:
    """A long key whose hash is calculated once.

    Equal keys are replaced by one object (``_only_one``), so that they need
    not be compared entry by entry in every call.
    """

    __slots__ = ('value', 'hash', '__weakref__')

    def __init__(self, value):
        self.value, self.hash = value, hash(value)

    def __hash__(self):
        return self.hash

    def __eq__(self, other):
        return self is other or (isinstance(other, _Key) and self.hash == other.hash
                                 and self.value == other.value)


class _Traced:
    """The model as a static argument: read when the function is traced."""

    __slots__ = ('get',)

    def __init__(self, get):
        self.get = get

    def __hash__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, _Traced)


# --- Comparing attributes ---

def _is_trusted(module):
    return isinstance(module, str) and module.partition('.')[0] in _TRUSTED


@functools.lru_cache(maxsize=None)
def _holds_all_in_dict(kind):
    """True for a class written in Python whose objects have no hidden state.

    The objects of JAX and NumPy can hold theirs in C++.
    """
    return all(base.__module__.partition('.')[0] in ('prosemble', 'optax')
               and not vars(base).get('__slots__') for base in kind.__mro__[:-1])


def _token(value, model, within=()):
    """A stand-in for ``value``: equal ones give the same compiled function.

    ``within`` holds the functions whose closures lead to ``value``.
    """
    kind = type(value)

    def tokens(values):
        return tuple(_token(item, model, within) for item in values)

    if value is None or kind in (bool, int, float, complex, str, bytes):
        return kind, repr(value)                 # 1, 1.0 and True are not the same
    if value is model or isinstance(value, jax.core.Tracer):
        raise _NotShared
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        if value.size > _LARGEST_ARRAY or value.dtype == object:
            raise _NotShared
        where = str(value.sharding) if isinstance(value, jax.Array) else None
        return (kind, value.shape, str(value.dtype), getattr(value, 'weak_type', False),
                where, np.asarray(value).tobytes())
    if kind in (list, tuple) or (isinstance(value, tuple) and _is_trusted(kind.__module__)):
        return kind, tokens(value)
    if kind is dict:
        return kind, tokens(value), tokens(value.values())
    if kind is functools.partial:
        return kind, tokens((value.func, value.args, value.keywords))
    if kind is types.MethodType:
        return kind, tokens((value.__self__, value.__func__))
    if isinstance(value, np.dtype):
        return np.dtype, str(value)
    if _is_trusted(getattr(value, '__module__', None)) and callable(value) \
            and hasattr(value, '__qualname__'):
        return _function_token(value, model, within)
    if _holds_all_in_dict(kind):
        return kind, tokens((dict(vars(value)),))
    raise _NotShared


def _function_token(function, model, within):
    # ``functools.wraps`` copies the name of the module, but not the globals
    if type(function) is types.FunctionType \
            and not _is_trusted(function.__globals__.get('__name__')):
        raise _NotShared
    module, name = function.__module__, function.__qualname__
    found = sys.modules.get(module)
    for part in name.split('.'):
        found = getattr(found, part, None)
    if found is function:
        return module, name, _Same(function)
    if type(function) is not types.FunctionType:
        raise _NotShared
    for depth, outer in enumerate(within):
        if outer is function:                    # a function that calls itself
            return 'recursion', depth
    # A function made inside another one: its code and the values it closes over
    within = (*within, function)
    return (module, function.__code__, *(
        _token(part, model, within) for part in (
            [cell.cell_contents for cell in function.__closure__ or ()],
            function.__defaults__, function.__kwdefaults__, vars(function))))


def _attributes(model):
    return object.__getattribute__(model, '__dict__')


def _definition(kind):
    """The functions of a class, so that one replaced at run time counts."""
    return tuple((name, _Same(value)) for base in kind.__mro__ if base is not object
                 for name, value in vars(base).items() if callable(value))


@functools.lru_cache(maxsize=None)
def _is_hidden(kind, name):
    """True for an attribute of the class ``kind`` that is not compared."""
    return name in _NOT_READ or (
        name.endswith('_') and not name.endswith('__')
        and name not in getattr(kind, '_fit_constant_names', ()))


def _shared_key(model):
    """What the compiled functions of ``model`` depend on, None if unknown."""
    kind = getattr(type(model), '_viewed', type(model))
    if not _is_trusted(kind.__module__):
        return None
    try:
        return _only_one(_Key((kind, _definition(kind), tuple(
            (name, _token(value, model))
            for name, value in sorted(_attributes(model).items())
            if not _is_hidden(kind, name)))))
    except Exception:           # whatever cannot be compared is not shared
        return None


# --- The view of a model ---

@functools.lru_cache(maxsize=None)
def _view_class(kind):
    def __getattribute__(self, name):
        if name == '__dict__' or (name != '_callbacks' and _is_hidden(kind, name)):
            raise _NotShared(name)
        return kind.__getattribute__(self, name)

    def __setattr__(self, name, value):
        raise _NotShared(name)

    return type(kind.__name__, (kind,), {
        '__module__': kind.__module__, '__doc__': kind.__doc__, '_viewed': kind,
        '__getattribute__': __getattribute__, '__setattr__': __setattr__})


def _is_view(model):
    return hasattr(type(model), '_viewed')


def _view(model, shared):
    """``model`` with the compared attributes; reading another one raises."""
    if _is_view(model):
        return model
    if _shared_key(model) != shared:        # changed since it was compared
        raise _NotShared
    kind = type(model)
    view = object.__new__(_view_class(kind))
    _attributes(view).update((name, value) for name, value in _attributes(model).items()
                             if not _is_hidden(kind, name))
    # A function that reports to a progress bar is not shared: here there is none
    _attributes(view)['_callbacks'] = []
    return view


# --- Compiled functions ---

_lock = threading.Lock()
_functions = OrderedDict()                 # key -> compiled function
_refused = OrderedDict()                   # keys whose function read a hidden attribute
_known = weakref.WeakKeyDictionary()       # model -> what _known_key found for it
_all_keys = weakref.WeakValueDictionary()  # hash of a shared key -> the key


def _only_one(key):
    with _lock:
        other = _all_keys.setdefault(key.hash, key)
    return other if other == key else key


def _known_key(model):
    """``_shared_key``, determined again only if an attribute was replaced."""
    now = vars(model)
    if model in _known:
        number, before, shared = _known[model]
        if shared is None:
            return None
        if number == len(now) and all(now.get(name, _known) is value for name, value in before):
            return shared
    shared = _shared_key(model)
    # What cannot be compared may lead back to the model: do not keep it
    before = () if shared is None else tuple(
        (name, value) for name, value in now.items() if not _is_hidden(type(model), name))
    _known[model] = len(now), before, shared
    return shared


def _keep(store, key, value):
    with _lock:
        value = store.setdefault(key, value)
        store.move_to_end(key)
        while len(store) > MAX_KEPT:
            store.popitem(last=False)
    return value


def _run(key, method, get_model, args, kwargs):
    function = _functions.get(key)
    if function is None:
        function = jax.jit(lambda traced, *args, **kwargs: method(traced.get(), *args, **kwargs),
                           static_argnums=0)
    traced = _Traced(get_model)
    try:
        return _keep(_functions, key, function)(traced, *args, **kwargs)
    finally:
        traced.get = None                  # JAX keeps this object, not the model


def _signature(args, kwargs):
    leaves, structure = jax.tree.flatten((args, kwargs))
    return structure, tuple((getattr(leaf, 'shape', None), getattr(leaf, 'dtype', type(leaf)),
                             getattr(leaf, 'weak_type', None)) for leaf in leaves)


def compiled_call(method, model, interval, own_key, args, kwargs=None, *, settle=False):
    """Call ``method(model, *args)`` as a compiled function.

    Parameters
    ----------
    method : function
        A method of the class; it may read attributes of the model but not
        set them.
    model : object
        The model.
    interval : int or None
        Epochs between two reports to a progress bar. Only a function that
        sends none (``None``) can be shared.
    own_key : callable
        Returns what the function depends on when it is compiled for this
        model alone, as a tuple.
    args, kwargs
        The arrays, or pytrees of arrays, to call it with.
    settle : bool, default=False
        Compare the attributes again only if one of them was replaced, for
        methods called in every iteration.
    """
    kwargs = kwargs or {}
    signature = _signature(args, kwargs)
    shared = None
    if interval is None:
        shared = (_known_key if settle and not _is_view(model) else _shared_key)(model)
    if shared is not None:
        key = (method, shared, signature)
        if key not in _refused:
            try:
                return _run(key, method, lambda: _view(model, shared), args, kwargs)
            except _NotShared:
                if _is_view(model):
                    raise
                with _lock:
                    _functions.pop(key, None)
                _keep(_refused, key, True)
    key = (_Same(model), method, interval, own_key(), signature)
    return _run(key, method, lambda: model, args, kwargs)
