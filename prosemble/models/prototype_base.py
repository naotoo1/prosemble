"""Base classes for supervised and unsupervised prototype-based models.

SupervisedPrototypeModel: Base for GLVQ, GMLVQ, LVQ, CBC, etc.
UnsupervisedPrototypeModel: Base for NeuralGas, GrowingNeuralGas, KohonenSOM.

Both follow prosemble's established patterns:
- NamedTuple state for JIT compatibility
- Dual training paths (lax.scan vs Python loops, which also serve callbacks)
- save/load via NPZ serialization
- Callback system for visualization/monitoring
"""

import functools
import inspect
import copy
import itertools
import json
import math
import warnings
from abc import ABC, abstractmethod
from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import jit, lax
from functools import partial

from prosemble.models.base import NotFittedError
from prosemble.core.quantization import MetadataCollectorMixin, QuantizationMixin
from prosemble.core.serialization import SerializationMixin
from prosemble.core.input_checks import (
    InputCheckMixin, caller_stacklevel, check_finite, class_labels, sample_weights)
from prosemble.core.compiled import compiled_call
from prosemble.core.progress import (
    ProgressBar, end_of_scan, needs_python_loop, report_interval, scan_epochs)
from prosemble.core.reject import RejectOptionMixin
from prosemble.core.distance import squared_euclidean_distance_matrix
from prosemble.core.competitions import wtac
from prosemble.core.pooling import stratified_min_pooling
from prosemble.core.initializers import (
    stratified_selection_init,
    stratified_mean_init,
    stratified_noise_init,
    class_conditional_mean_init,
    random_normal_init,
    uniform_init,
    zeros_init,
    ones_init,
    fill_value_init,
    literal_init,
)


# --- Prototype initializer registry ---

_PROTOTYPE_INITIALIZER_REGISTRY = {
    # Class-aware initializers (use training data + labels)
    'stratified_random': lambda X, y, n, key, **kw: stratified_selection_init(X, y, n, key),
    'class_mean': lambda X, y, n, key, **kw: stratified_mean_init(X, y),
    'class_conditional_mean': lambda X, y, n, key, **kw: class_conditional_mean_init(X, y, n),
    'stratified_noise': lambda X, y, n, key, **kw: stratified_noise_init(
        X, y, n, key, noise_std=kw.get('noise_std', 0.1)
    ),
    # Dimension-aware initializers (don't use data/labels)
    'random_normal': lambda X, y, n, key, **kw: (
        random_normal_init(
            _total_prototypes(y, n), X.shape[1], key,
            mean=kw.get('mean', 0.0), std=kw.get('std', 1.0),
        ),
        _generate_proto_labels(y, n),
    ),
    'uniform': lambda X, y, n, key, **kw: (
        uniform_init(
            _total_prototypes(y, n), X.shape[1], key,
            low=kw.get('low', 0.0), high=kw.get('high', 1.0),
        ),
        _generate_proto_labels(y, n),
    ),
    'zeros': lambda X, y, n, key, **kw: (
        zeros_init(_total_prototypes(y, n), X.shape[1]),
        _generate_proto_labels(y, n),
    ),
    'ones': lambda X, y, n, key, **kw: (
        ones_init(_total_prototypes(y, n), X.shape[1]),
        _generate_proto_labels(y, n),
    ),
    'fill_value': lambda X, y, n, key, **kw: (
        fill_value_init(_total_prototypes(y, n), X.shape[1],
                        value=kw.get('value', 0.0)),
        _generate_proto_labels(y, n),
    ),
}


def _total_prototypes(y, n_per_class):
    """Compute total number of prototypes from labels and per-class count."""
    classes = jnp.unique(y)
    if isinstance(n_per_class, dict):
        return sum(n_per_class[int(c)] for c in classes)
    elif isinstance(n_per_class, (list, tuple)):
        return sum(n_per_class[int(c)] for c in classes)
    return len(classes) * n_per_class


def _generate_proto_labels(y, n_per_class):
    """Generate prototype labels for dimension-aware initializers."""
    classes = jnp.unique(y)
    all_labels = []
    for c in classes:
        c_int = int(c)
        if isinstance(n_per_class, dict):
            n = n_per_class[c_int]
        elif isinstance(n_per_class, (list, tuple)):
            n = n_per_class[c_int]
        else:
            n = n_per_class
        all_labels.append(jnp.full(n, c, dtype=y.dtype))
    return jnp.concatenate(all_labels, axis=0)


# --- JIT-compiled inference functions ---

@partial(jit, static_argnums=(3,))
def _predict_supervised_jit(X, prototypes, proto_labels, distance_fn):
    """JIT-compiled supervised prediction pipeline."""
    distances = distance_fn(X, prototypes)
    return wtac(distances, proto_labels)


@partial(jit, static_argnums=(3, 4))
def _predict_proba_supervised_jit(X, prototypes, proto_labels, distance_fn, n_classes):
    """JIT-compiled supervised probability prediction."""
    distances = distance_fn(X, prototypes)
    class_dists = stratified_min_pooling(distances, proto_labels, n_classes)
    return jax.nn.softmax(-class_dists, axis=1)


@partial(jit, static_argnums=(2,))
def _predict_unsupervised_jit(X, prototypes, distance_fn):
    """JIT-compiled unsupervised prediction (BMU assignment)."""
    distances = distance_fn(X, prototypes)
    return jnp.argmin(distances, axis=1)


@partial(jit, static_argnums=(2,))
def _transform_unsupervised_jit(X, prototypes, distance_fn):
    """JIT-compiled unsupervised distance transform."""
    return distance_fn(X, prototypes)


#: Named optimizers whose optax implementation needs a float learning rate.
_OPTIMIZERS_WITHOUT_SCHEDULE_SUPPORT = frozenset({'sm3', 'rprop'})


# --- Label decoding for predict() ---

def _decode_predictions(predict):
    """Wrap a ``predict`` method so it returns the original class labels.

    Models work internally with labels encoded as ``0..n_classes-1``. The
    wrapper decodes the output of the outermost ``predict`` call only, so a
    subclass that delegates to ``super().predict()`` is decoded once.
    """
    if getattr(predict, '_decodes_labels', False):
        return predict

    @functools.wraps(predict)
    def wrapper(self, *args, **kwargs):
        depth = getattr(self, '_predict_depth', 0)
        self._predict_depth = depth + 1
        try:
            out = predict(self, *args, **kwargs)
        finally:
            self._predict_depth = depth
        return self._decode_y(out) if depth == 0 else out

    wrapper._decodes_labels = True
    return wrapper


def _noisy_sgd(optax, lr, seed):
    """``optax.noisy_sgd`` with a key from the model's seed.

    Recent optax versions warn when no key is given and will require one.
    """
    seed = int(seed) if seed is not None else 0
    try:
        return optax.noisy_sgd(lr, key=seed)
    except TypeError:  # optax versions before the ``key`` argument
        return optax.noisy_sgd(lr, seed=seed)


#: The named learning rate schedules and the keywords each takes in
#: ``lr_scheduler_kwargs``. ``gamma`` is another name of ``decay_rate``.
_SCHEDULE_KEYWORDS = {
    'exponential_decay': ('decay_rate', 'gamma', 'transition_steps'),
    'cosine_decay': ('decay_steps',),
    'warmup_cosine_decay': (
        'init_value', 'peak_value', 'warmup_steps', 'decay_steps', 'end_value'),
    'warmup_exponential_decay': (
        'init_value', 'peak_value', 'warmup_steps', 'transition_steps',
        'decay_rate', 'gamma'),
    'warmup_constant': ('init_value', 'peak_value', 'warmup_steps'),
    'polynomial': ('end_value', 'power', 'transition_steps'),
    'linear': ('end_value', 'transition_steps'),
    'piecewise_constant': ('boundaries_and_scales',),
    'sgdr': ('cosine_kwargs',),
}


# --- Divergence guard for the training loops ---

def _all_finite(tree):
    """True when every leaf of a parameter tree is finite; usable under jit."""
    leaves = [jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(tree)]
    return jnp.all(jnp.stack(leaves)) if leaves else jnp.array(True)


_all_finite_jit = jax.jit(_all_finite)


class _DivergenceGuard:
    """Stop a Python training loop at the first non-finite loss or update.

    ``check(loss, params, new_params)`` is called once per step with the
    loss measured at ``params`` and the parameters after the update. It
    remembers the finite parameters with the lowest loss and returns True
    when the loss or the update is not finite. Then the loop stops and the
    model keeps ``best_params``: just before a numerical blow-up the loss
    is often already rising, so the last finite iterate is a poor model.
    """

    def __init__(self, params):
        self.best_params = params
        self.best_loss = float('inf')
        self.diverged = False

    def check(self, loss, params, new_params):
        loss = float(loss)
        update_ok = bool(_all_finite_jit(new_params))
        # In mini-batch training ``params`` are the parameters after the
        # epoch, whose mean loss can be finite when they are not.
        params_ok = update_ok or params is not new_params
        if math.isfinite(loss) and loss < self.best_loss and params_ok:
            self.best_loss, self.best_params = loss, params
        self.diverged = not (math.isfinite(loss) and update_ok)
        return self.diverged


# --- Supervised Base ---


def scan_iterations(loss_history, max_iter, epsilon):
    """Number of iterations that a ``lax.scan`` training run needed.

    The first iteration whose loss changed by less than ``epsilon`` from
    the one before, counting from one, or ``max_iter`` if none did. A run
    of a single iteration has no change to measure and needed that one.
    """
    if loss_history.shape[0] < 2:
        return int(loss_history.shape[0])
    converged = jnp.abs(jnp.diff(loss_history)) < epsilon
    return int(jnp.where(jnp.any(converged), jnp.argmax(converged) + 2, max_iter))

class SupervisedState(NamedTuple):
    """Base state for gradient-based supervised models.

    Subclasses extend this with model-specific fields (e.g., omega, relevances).
    """
    prototypes: jnp.ndarray      # (n_protos, n_features)
    opt_state: object             # optax optimizer state
    loss: jnp.ndarray             # scalar
    iteration: int
    converged: bool


# One number per construction of a model. Where a compiled training loop
# belongs to one model object the number is part of its key, so a model whose
# settings were changed (``set_params`` runs the constructor again) is compiled
# anew instead of training with its earlier settings.
_SETTINGS_TOKENS = itertools.count()

# The parameters that hold the matrices of a learned distance: one matrix
# (``omega``) or one per prototype (``omegas``).
_METRIC_KEYS = ('omega', 'omegas')


def _with_metric_scale_held(params):
    """Rescale each matrix so that the sum of its squared entries is
    min(rows, columns).

    That sum is trace(Omega^T Omega), the trace of the matrix Lambda of the
    distance, and min(rows, columns) is its value for the identity matrix
    the models start from. Only the shape of the distance is left to the
    training, not its overall scale. A matrix of zeros stays zero.
    """
    out = dict(params)
    for key in _METRIC_KEYS:
        if key not in out:
            continue
        omega = out[key]
        target = min(omega.shape[-2], omega.shape[-1])
        squared = jnp.sum(omega ** 2, axis=(-2, -1), keepdims=True)
        tiny = jnp.finfo(omega.dtype).tiny
        out[key] = omega * jnp.sqrt(target / jnp.maximum(squared, tiny))
    return out


class ScanTrainState(NamedTuple):
    """State for lax.scan-based supervised training loop."""
    params: dict                  # trainable parameters dict
    opt_state: object             # optax optimizer state
    loss: jnp.ndarray             # current loss (scalar)
    prev_loss: jnp.ndarray        # previous iteration loss
    converged: jnp.ndarray        # boolean convergence flag
    diverged: jnp.ndarray         # a loss or an update was not finite
    best_params: dict             # finite parameters with the lowest loss
    best_loss: jnp.ndarray        # their loss
    quiet: jnp.ndarray            # epochs in a row whose loss changed by less than epsilon
    n_iter: jnp.ndarray           # epochs run before training stopped


class SupervisedPrototypeModel(RejectOptionMixin, SerializationMixin, MetadataCollectorMixin,
                               InputCheckMixin, QuantizationMixin, ABC):
    """Base class for supervised prototype-based learning models.

    Provides the fit/predict/save/load infrastructure. Subclasses implement:
    - _init_state(X, y, key) -> state NamedTuple
    - _compute_loss(params, X, y, proto_labels) -> scalar
    - _post_update(params) -> params  (optional, for constraints like normalization)

    Parameters
    ----------
    n_prototypes_per_class : int
        Number of prototypes per class.
    max_iter : int
        Maximum training iterations.
    lr : float
        Learning rate.
    epsilon : float
        Convergence threshold on loss change.
    random_seed : int
        Random seed for reproducibility.
    distance_fn : callable, optional
        Distance function (default: squared Euclidean).
    optimizer : str or optax optimizer, optional
        Optimizer name or optax GradientTransformation. Default: 'adam'.
        The names are those of ``_build_optimizer`` ('adam', 'sgd',
        'adamw', 'rmsprop', 'lbfgs', ...). 'lbfgs' (limited-memory BFGS
        with a line search) is given the loss and a function to evaluate
        it at every update, in every training loop; with mini-batches
        its line search sees one batch at a time.
    transfer_fn : callable, optional
        Transfer function for loss shaping (default: identity).
    margin : float
        Margin for loss computation.
    callbacks : list, optional
        List of Callback objects, called after every epoch. Training then
        runs in the Python loop, full batch or with mini-batches as set by
        ``batch_size``. In a terminal or a notebook ``fit`` adds a progress
        bar, which does not need that loop; ``[]`` switches it off.
    use_scan : bool
        If True (default), use jax.lax.scan for training (faster, JIT-compiled,
        but runs all max_iter iterations even after convergence).
        If False, use a Python for-loop with true early stopping (no wasted
        compute after convergence, but slower per iteration).
        The Python loop is also used automatically when ``patience``,
        ``restore_best``, ``class_weight``, ``ema_decay``, ``lookahead``,
        ``callbacks`` (other than a progress bar), ``sample_weight`` or
        ``validation_data`` is given,
        because the scan loop does not implement them.
    batch_size : int, optional
        Mini-batch size. If None (default), use full-batch training.
        When set, each epoch iterates over shuffled mini-batches of this size.
    patience : int, optional
        Early stopping: training ends when the monitored loss (the
        validation loss if ``validation_data`` is given, the training loss
        otherwise) has not fallen more than ``epsilon`` below its best
        earlier value for this many epochs in a row. None (default)
        switches early stopping off.
    convergence_epochs : int or None
        Training counts as converged, and ends, when the training loss has
        changed by less than ``epsilon`` in each of this many epochs in a
        row. Default 5. A single small change can occur by chance while the
        loss is still falling; 1 gives the rule of versions up to 2.5.0,
        which ended training there. None never ends training for
        convergence: all ``max_iter`` epochs are run unless ``patience``
        ends them.
    restore_best : bool
        If True, restore the parameters that achieved the lowest loss
        (or validation loss if validation data is provided). Default: False.
    class_weight : dict or 'balanced', optional
        Weights for each class. Dict maps class label to weight, e.g.
        {0: 1.0, 1: 2.0, 2: 1.5}. 'balanced' auto-computes weights
        inversely proportional to class frequencies. Default: None (uniform).
    gradient_accumulation_steps : int, optional
        Accumulate gradients over this many steps before applying an update.
        Effective batch size = batch_size * gradient_accumulation_steps.
        Needs ``batch_size``: in full-batch training every step sees the
        same data, so accumulation would only divide the number of updates
        and a ValueError is raised. Default: None (no accumulation).
    ema_decay : float, optional
        Decay ``b`` of an exponential moving average of the parameters
        (0 < b < 1). After every update of the optimizer the average is
        ``a = b * a + (1 - b) * params``, started at zero; the fitted
        model holds ``a / (1 - b**t)`` after ``t`` updates, a weighted
        mean of the parameters seen in training in which the update made
        ``j`` updates ago has the weight ``b**j`` (Kingma and Ba, 2015,
        section 7.2). Entries that follow a schedule (the neighbourhood
        range of the neural gas models) keep their last value, and the
        constraints of the model are restored on the mean.
        Typical values: 0.999, 0.9999. Default: None (no EMA).
    freeze_params : list of str, optional
        List of parameter group names to freeze (zero gradients).
        E.g. ['backbone'] to freeze the backbone and only train prototypes.
        The frozen entries keep their values with every optimizer,
        'lbfgs' included, in ``fit``, ``fit(resume=True)`` and
        ``partial_fit``, also after ``load``.
        Default: None (all parameters trainable).
    lookahead : dict, optional
        Enable lookahead (Zhang, Lucas, Hinton and Ba, 2019). Dict with keys:
        - 'sync_period': int (default 6) — sync every k updates
        - 'slow_step_size': float (default 0.5) — interpolation factor
        Default: None (no lookahead).
        An update is one step of the optimizer: an epoch in full-batch
        training, a mini-batch otherwise. At a sync the slow weights move
        by ``slow_step_size * (fast - slow)`` and the fast weights start
        again from them; the fitted model holds the slow weights. When
        training ends between two syncs, the updates made since the last
        one are taken in with one more sync.
    lr_scheduler : str or optax.Schedule, optional
        Learning rate schedule. Supported strings: 'exponential_decay',
        'cosine_decay', 'warmup_cosine_decay', 'warmup_exponential_decay',
        'warmup_constant', 'polynomial', 'linear', 'piecewise_constant',
        'sgdr'. Or pass a custom optax.Schedule. The schedule replaces the
        constant learning rate of the chosen optimizer, so ``optimizer``
        must be given by name. Default: None.
        A schedule counts optimizer updates. Its length (``decay_steps``
        or ``transition_steps``) defaults to the number of updates of the
        training: ``max_iter`` in full-batch training,
        ``max_iter * ceil(n / batch_size) / gradient_accumulation_steps``
        with mini-batches.
    lr_scheduler_kwargs : dict, optional
        Keyword arguments passed to the learning rate scheduler
        (e.g. ``decay_rate``, ``transition_steps``). Default: None.
    prototypes_initializer : str or callable, optional
        How to initialize prototypes. Supported strings: 'stratified_random'
        (default), 'class_mean', 'class_conditional_mean', 'stratified_noise',
        'random_normal', 'uniform', 'zeros', 'ones', 'fill_value'.
        Or pass a callable ``(X, y, n_per_class, key) -> (protos, labels)``.
    mixed_precision : str or None, optional
        Compute dtype for mixed precision training. 'float16' or 'bfloat16'.
        The parameters (kept in float32) and the data are cast to this type
        for the forward and backward pass, which can save time and memory
        on a GPU; the gradients update the float32 parameters. The ratio
        of the GLVQ-type losses is formed in float32 (see
        :func:`prosemble.core.losses.glvq_mu`). With float16 the loss is
        multiplied by 2**15 before differentiation so that small gradients
        do not underflow; if a gradient overflows with that factor, the
        step is computed once more without it. Default: None (disabled).
    gradient_checkpointing : bool, optional
        If True, the layers of the network of a model with a backbone
        (Siamese, Image, LVQMLN, PLVQ) are run in segments of about
        sqrt(L) of its L layers under ``jax.checkpoint``: only the inputs
        of the segments are kept for the backward pass, and the
        activations inside a segment are computed again. This trades
        compute for memory and pays off for deep networks (for 16 layers
        of width 512 the peak of temporary memory halved on a CPU with
        JAX 0.12.1, while with JAX 0.10.2 it rose); a network of one or
        two layers gains nothing. Models without a network are not
        affected. Default: False.
    devices : list of jax.Device or None, optional
        Devices for data-parallel training. Data is sharded across devices
        along the batch dimension; params and optimizer state are replicated.
        When using mini-batch training, ``batch_size`` must be divisible by
        the number of devices. Default: None (single-device).
    """

    def __init__(
        self,
        n_prototypes_per_class: int = 1,
        max_iter: int = 100,
        lr: float = 0.01,
        epsilon: float = 1e-6,
        random_seed: int = 42,
        distance_fn=None,
        optimizer='adam',
        transfer_fn=None,
        margin: float = 0.0,
        callbacks: list = None,
        use_scan: bool = True,
        batch_size: int | None = None,
        lr_scheduler=None,
        lr_scheduler_kwargs: dict | None = None,
        prototypes_initializer=None,
        patience: int | None = None,
        convergence_epochs: int | None = 5,
        restore_best: bool = False,
        class_weight=None,
        gradient_accumulation_steps: int | None = None,
        ema_decay: float | None = None,
        freeze_params: list | None = None,
        lookahead: dict | None = None,
        mixed_precision: str | None = None,
        gradient_checkpointing: bool = False,
        devices: list | None = None,
    ):
        if isinstance(n_prototypes_per_class, dict):
            for cls, cnt in n_prototypes_per_class.items():
                if cnt < 1:
                    raise ValueError(
                        f"n_prototypes_per_class for class {cls} must be >= 1, got {cnt}"
                    )
        elif isinstance(n_prototypes_per_class, (list, tuple)):
            for i, cnt in enumerate(n_prototypes_per_class):
                if cnt < 1:
                    raise ValueError(
                        f"n_prototypes_per_class for class {i} must be >= 1, got {cnt}"
                    )
        elif n_prototypes_per_class < 1:
            raise ValueError(
                f"n_prototypes_per_class must be >= 1, got {n_prototypes_per_class}"
            )
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr}")

        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        for name, value in (('patience', patience), ('convergence_epochs', convergence_epochs)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                                      or value < 1):
                raise ValueError(f"{name} must be an integer >= 1 or None, got {value!r}")

        self.n_prototypes_per_class = n_prototypes_per_class
        self.max_iter = max_iter
        self.lr = lr
        self.epsilon = epsilon
        self.random_seed = random_seed
        self.margin = margin
        self.batch_size = batch_size
        self.key = jax.random.PRNGKey(random_seed)

        # Distance function
        if distance_fn is None:
            distance_fn = squared_euclidean_distance_matrix
        self.distance_fn = distance_fn

        # Transfer function
        if transfer_fn is None:
            from prosemble.core.activations import identity
            transfer_fn = identity
        self.transfer_fn = transfer_fn

        # Optimizer (the learning rate is the schedule when one is given)
        self._schedule_steps = max_iter
        self.optimizer = optimizer
        self._optimizer_spec = optimizer
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs
        if lr_scheduler is not None:
            self._optimizer = self._apply_lr_scheduler(optimizer, lr_scheduler)
        else:
            self._optimizer = self._build_optimizer(optimizer, lr)

        # Lookahead config (applied in Python training loops)
        self.lookahead = lookahead

        # Gradient accumulation
        self.gradient_accumulation_steps = gradient_accumulation_steps
        if gradient_accumulation_steps is not None and gradient_accumulation_steps > 1:
            self._optimizer = optax.MultiSteps(
                self._optimizer, every_k_schedule=gradient_accumulation_steps
            )

        # Parameter freezing (applied in fit() when param keys are known)
        self.freeze_params = freeze_params

        # EMA
        self.ema_decay = ema_decay

        # Mixed precision
        if mixed_precision is not None and mixed_precision not in ('float16', 'bfloat16'):
            raise ValueError(
                f"mixed_precision must be 'float16', 'bfloat16', or None, "
                f"got {mixed_precision!r}"
            )
        self.mixed_precision = mixed_precision
        self._mp_dtype = jnp.dtype(mixed_precision) if mixed_precision else None
        self._loss_scale = 2**15 if mixed_precision == 'float16' else 1.0

        # Gradient checkpointing (remat)
        self.gradient_checkpointing = gradient_checkpointing

        # Multi-device data parallelism
        self.devices = devices
        self._mesh = None

        # Default active optimizer (may be wrapped with masking in fit())
        self._active_optimizer = self._optimizer

        # Prototype initializer
        self.prototypes_initializer = prototypes_initializer

        self._settings_token = next(_SETTINGS_TOKENS)

        # Early stopping and convergence
        self.patience = patience
        self.convergence_epochs = convergence_epochs
        self.restore_best = restore_best

        # Class weighting
        self.class_weight = class_weight

        # Callbacks
        self.callbacks = callbacks
        self._callbacks = list(callbacks or [])

        # Training mode
        self.use_scan = use_scan

        # Fitted attributes
        self.prototypes_ = None
        self.prototype_labels_ = None
        self.classes_ = None
        self.n_classes_ = None
        self.n_iter_ = None
        self.loss_ = None
        self.loss_history_ = None
        self.val_loss_history_ = None
        self.best_loss_ = None

    _base_repr_fields = ('n_prototypes_per_class', 'max_iter', 'lr', 'epsilon')

    def __repr__(self) -> str:
        cls = type(self).__name__
        base = ', '.join(f'{k}={getattr(self, k)!r}' for k in self._base_repr_fields)
        extra = ', '.join(f'{k}={getattr(self, k)!r}' for k in self._all_hyperparams)
        parts = f'{base}, {extra}' if extra else base
        return f'{cls}({parts})'

    def _build_optimizer(self, optimizer, lr):
        """Create optax optimizer from spec.

        Supports string names or pre-built optax GradientTransformations.

        String options (25 optimizers):
            adam, adamw, adamax, adamaxw, adan, adabelief, adadelta,
            adafactor, adagrad, amsgrad, fromage, lamb, lars, lion,
            novograd, radam, rmsprop, rprop, sgd, sign_sgd, signum,
            sm3, yogi, noisy_sgd, lbfgs.
        """
        import optax
        if optimizer == 'dpsgd':
            raise ValueError(
                "optimizer='dpsgd' is not supported: differentially private "
                "SGD clips the gradient of each training example, and the "
                "training loops compute the gradient of the mean loss.")
        if isinstance(optimizer, str):
            optimizers = {
                # Adam family
                'adam': optax.adam,
                'adamw': optax.adamw,
                'adamax': optax.adamax,
                'adamaxw': optax.adamaxw,
                'adan': optax.adan,
                'adabelief': optax.adabelief,
                'amsgrad': optax.amsgrad,
                'radam': optax.radam,
                'lamb': optax.lamb,
                'lion': optax.lion,
                'novograd': optax.novograd,
                # SGD family
                'sgd': optax.sgd,
                'sign_sgd': optax.sign_sgd,
                'signum': optax.signum,
                'noisy_sgd': lambda lr: _noisy_sgd(optax, lr, self.random_seed),
                'lars': optax.lars,
                # Adaptive
                'rmsprop': optax.rmsprop,
                'adagrad': optax.adagrad,
                'adadelta': lambda lr: optax.adadelta(learning_rate=lr),
                'adafactor': lambda lr: optax.adafactor(learning_rate=lr),
                'sm3': optax.sm3,
                'yogi': optax.yogi,
                'rprop': optax.rprop,
                'fromage': optax.fromage,
                # Special
                'lbfgs': optax.lbfgs,
            }
            if optimizer in optimizers:
                return optimizers[optimizer](lr)
            raise ValueError(
                f"Unknown optimizer '{optimizer}'. "
                f"Options: {', '.join(sorted(optimizers))}."
            )
        # Assume it's already an optax GradientTransformation
        return optimizer

    def _apply_lr_scheduler(self, optimizer, scheduler):
        """Build the optimizer with a learning rate schedule.

        The schedule replaces the constant learning rate of the optimizer
        named by ``optimizer``, so the optimizer's own update rule
        (momentum, adaptive scaling, weight decay, ...) is preserved.

        Parameters
        ----------
        optimizer : str
            Optimizer name (see ``_build_optimizer``).
        scheduler : optax.Schedule or str
            Learning rate schedule. String options:
            - 'exponential_decay': exponential decay
            - 'cosine_decay': cosine annealing to 0
            - 'warmup_cosine_decay': linear warmup then cosine decay
            - 'warmup_exponential_decay': linear warmup then exponential decay
            - 'warmup_constant': linear warmup then constant
            - 'polynomial': polynomial decay
            - 'linear': linear decay
            - 'piecewise_constant': step-wise constant schedule
            - 'sgdr': cosine annealing with warm restarts
            Or pass a custom optax.Schedule directly.

        Returns
        -------
        optax.GradientTransformation

        Raises
        ------
        ValueError
            If ``optimizer`` is a pre-built optax transformation. Its
            learning rate is already fixed, so a schedule cannot be applied;
            build the optimizer with the schedule instead. Also raised for
            the named optimizers that only take a constant learning rate
            ('sm3', 'rprop').
        """
        if not isinstance(optimizer, str):
            raise ValueError(
                "lr_scheduler cannot be combined with a pre-built optax "
                "optimizer, because its learning rate is already fixed. "
                "Pass the optimizer by name (e.g. optimizer='adam'), or build "
                "it with the schedule yourself, e.g. "
                "optax.adam(learning_rate=schedule), and leave "
                "lr_scheduler=None."
            )
        if optimizer in _OPTIMIZERS_WITHOUT_SCHEDULE_SUPPORT:
            raise ValueError(
                f"optimizer '{optimizer}' only accepts a constant learning "
                "rate, so lr_scheduler cannot be used with it."
            )
        if isinstance(scheduler, str):
            # The default length of a schedule is the number of optimizer
            # updates of the training, which fit() sets once it knows the
            # number of rows (max_iter in full-batch training).
            built = {}

            def schedule_fn(count):
                steps = self._schedule_steps
                if steps not in built:
                    built[steps] = self._build_schedule(
                        scheduler, self.lr_scheduler_kwargs or {}, steps)
                return built[steps](count)
        else:
            schedule_fn = scheduler
        return self._build_optimizer(optimizer, schedule_fn)

    def _build_schedule(self, name, kw, steps=None):
        """Build an optax schedule from a string name and kwargs.

        ``steps`` is the default length (``decay_steps``,
        ``transition_steps``): the number of optimizer updates of the
        training, ``max_iter`` when not given.
        """
        import optax
        lr = self.lr
        steps = self.max_iter if steps is None else steps
        accepted = _SCHEDULE_KEYWORDS.get(name, tuple(kw))
        unknown = sorted(set(kw) - set(accepted))
        if unknown:
            raise ValueError(
                f"lr_scheduler_kwargs of '{name}' does not take "
                f"{', '.join(map(repr, unknown))}. It takes: "
                f"{', '.join(accepted)}.")
        if name == 'exponential_decay':
            return optax.exponential_decay(
                init_value=lr,
                transition_steps=kw.get('transition_steps', 1),
                decay_rate=kw.get('gamma', kw.get('decay_rate', 0.99)),
            )
        elif name == 'cosine_decay':
            return optax.cosine_decay_schedule(
                init_value=lr,
                decay_steps=kw.get('decay_steps', steps),
            )
        elif name == 'warmup_cosine_decay':
            return optax.warmup_cosine_decay_schedule(
                init_value=kw.get('init_value', 0.0),
                peak_value=kw.get('peak_value', lr),
                warmup_steps=kw.get('warmup_steps', 10),
                decay_steps=kw.get('decay_steps', steps),
                end_value=kw.get('end_value', 0.0),
            )
        elif name == 'warmup_exponential_decay':
            return optax.warmup_exponential_decay_schedule(
                init_value=kw.get('init_value', 0.0),
                peak_value=kw.get('peak_value', lr),
                warmup_steps=kw.get('warmup_steps', 10),
                transition_steps=kw.get('transition_steps', 1),
                decay_rate=kw.get('gamma', kw.get('decay_rate', 0.99)),
            )
        elif name == 'warmup_constant':
            return optax.warmup_constant_schedule(
                init_value=kw.get('init_value', 0.0),
                peak_value=kw.get('peak_value', lr),
                warmup_steps=kw.get('warmup_steps', 10),
            )
        elif name == 'polynomial':
            return optax.polynomial_schedule(
                init_value=lr,
                end_value=kw.get('end_value', 0.0),
                power=kw.get('power', 1.0),
                transition_steps=kw.get('transition_steps', steps),
            )
        elif name == 'linear':
            return optax.linear_schedule(
                init_value=lr,
                end_value=kw.get('end_value', 0.0),
                transition_steps=kw.get('transition_steps', steps),
            )
        elif name == 'piecewise_constant':
            return optax.piecewise_constant_schedule(
                init_value=lr,
                boundaries_and_scales=kw.get('boundaries_and_scales', {}),
            )
        elif name == 'sgdr':
            # Cosine annealing with warm restarts
            return optax.sgdr_schedule(
                cosine_kwargs=kw.get('cosine_kwargs', [
                    {'init_value': 0.0, 'peak_value': lr, 'warmup_steps': 0,
                     'decay_steps': steps, 'end_value': 0.0}
                ]),
            )
        else:
            raise ValueError(
                f"Unknown scheduler '{name}'. Options: "
                f"{', '.join(_SCHEDULE_KEYWORDS)}, "
                "or pass a custom optax.Schedule."
            )

    # --- Settings that a model's own training does not read ---

    def _refuse_unused_settings(self, used):
        """Raise a ValueError naming every constructor setting outside
        ``used`` whose value differs from its default.

        For models with their own update rule (LVQ1, LVQ21, MedianLVQ),
        which accept the settings of the gradient-trained models but do
        not read them: a setting that changes nothing is refused rather
        than ignored. Checked in ``fit``, so values given to
        ``set_params`` are caught as well.
        """
        defaults = type(self)()
        given = []
        for name in type(self)._constructor_parameters():
            # use_scan chooses between the loops of gradient training;
            # these models always run their own loop, which either value
            # allows
            if name in used or name == 'use_scan':
                continue
            value = getattr(self, name, None)
            default = getattr(defaults, name, None)
            if value is default:
                continue
            try:
                if bool(value == default):
                    continue
            except Exception:
                pass
            shown = (getattr(value, '__name__', None) if callable(value)
                     else None) or repr(value)
            given.append(f'{name}={shown}')
        if given:
            raise ValueError(
                f"{type(self).__name__} trains with its own update rule and "
                f"does not use {', '.join(given)}. It uses only "
                f"{', '.join(sorted(used))}."
            )

    # --- Class label encoding ---

    #: When True, class labels are encoded to ``0..n_classes-1`` in ``fit``
    #: and decoded back in ``predict``. One-class models, whose labels mean
    #: target / non-target rather than classes, turn this off.
    _encode_labels = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Resolve through the MRO so a predict() supplied by a mixin is
        # wrapped too; an inherited, already-wrapped predict is left alone.
        predict = getattr(cls, 'predict', None)
        if predict is not None and not getattr(predict, '_decodes_labels', False):
            cls.predict = _decode_predictions(predict)

    def _prepare_labels(self, y, n_samples=None):
        """Record the classes seen in ``fit`` and return encoded labels.

        Sets ``classes_`` (sorted original labels) and ``n_classes_``.
        The returned labels are indices into ``classes_``, which is what
        the losses, pooling and one-hot code throughout the library expect.

        Labels that are not one whole number per sample are refused, and so
        is a single class for a classifier, which has nothing to separate.
        """
        y = class_labels(y, 'y', n_samples)
        classes = jnp.unique(y)
        if self._encode_labels and len(classes) < 2:
            raise ValueError(
                f"y holds one class only (label {int(classes[0])}); "
                f"{type(self).__name__} needs samples of at least two classes")
        self.classes_ = classes
        self.n_classes_ = int(len(classes))
        self._labels_are_indices = bool(
            jnp.array_equal(classes, jnp.arange(len(classes)))
        )
        if not self._encode_labels or self._labels_are_indices:
            return y
        return jnp.searchsorted(classes, y).astype(jnp.int32)

    def _encode_y(self, y):
        """Encode labels with the classes recorded by ``fit``."""
        y = class_labels(y, 'y')
        if not self._encode_labels or self.classes_ is None:
            return y
        idx = jnp.clip(jnp.searchsorted(self.classes_, y), 0, len(self.classes_) - 1)
        unseen = self.classes_[idx] != y
        if bool(jnp.any(unseen)):
            bad = sorted(set(np.asarray(y[unseen]).tolist()))
            raise ValueError(
                f"y contains labels not seen during fit: {bad}. "
                f"Known classes: {np.asarray(self.classes_).tolist()}"
            )
        return idx.astype(jnp.int32)

    def _decode_y(self, labels):
        """Map encoded labels (indices into ``classes_``) back to originals."""
        if (
            not self._encode_labels
            or self.classes_ is None
            or getattr(self, '_labels_are_indices', True)
        ):
            return labels
        return self.classes_[labels]

    def _init_prototypes(self, X, y, n_per_class, key):
        """Initialize prototypes using the configured initializer.

        Dispatches to the user-selected initializer (string name or callable).
        If no initializer was set, defaults to 'stratified_random'.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data.
        y : array of shape (n_samples,)
            Training labels.
        n_per_class : int, list, or dict
            Number of prototypes per class.
        key : jax.random.PRNGKey
            Random key.

        Returns
        -------
        prototypes : array of shape (n_prototypes, n_features)
        prototype_labels : array of shape (n_prototypes,)
        """
        init = self.prototypes_initializer
        if init is None:
            return stratified_selection_init(X, y, n_per_class, key)
        if isinstance(init, str):
            if init not in _PROTOTYPE_INITIALIZER_REGISTRY:
                valid = ', '.join(sorted(_PROTOTYPE_INITIALIZER_REGISTRY))
                raise ValueError(
                    f"Unknown prototypes_initializer '{init}'. "
                    f"Options: {valid}, or pass a callable."
                )
            return _PROTOTYPE_INITIALIZER_REGISTRY[init](X, y, n_per_class, key)
        # Callable initializer — call with standard signature
        return init(X, y, n_per_class, key)

    def _init_state(self, X, y, key):
        """Initialize model state. Subclasses override this.

        Parameters
        ----------
        X : array of shape (n, d)
        y : array of shape (n,)
        key : JAX PRNGKey

        Returns
        -------
        state : NamedTuple
            Initial model state.
        params : dict
            Dictionary of trainable parameters.
        proto_labels : array
            Labels for each prototype.
        """
        n_classes = int(jnp.max(y)) + 1
        key1, key2 = jax.random.split(key)
        prototypes, proto_labels = self._init_prototypes(
            X, y, self.n_prototypes_per_class, key1
        )
        params = {'prototypes': prototypes}
        opt_state = self._optimizer.init(params)
        state = SupervisedState(
            prototypes=prototypes,
            opt_state=opt_state,
            loss=jnp.array(float('inf')),
            iteration=0,
            converged=False,
        )
        return state, params, proto_labels

    def _compute_loss(self, params, X, y, proto_labels):
        """Compute differentiable loss. Subclasses override this.

        Parameters
        ----------
        params : dict
            Trainable parameters (must include 'prototypes').
        X : array of shape (n, d)
        y : array of shape (n,)
        proto_labels : array of shape (n_protos,)

        Returns
        -------
        scalar loss
        """
        raise NotImplementedError("Subclasses must implement _compute_loss")

    def _compute_loss_mp(self, params, X, y, proto_labels):
        """Mixed precision: the loss computed in 16 bits, scaled.

        The parameters and the data are cast to the 16-bit type, so the
        distances, the network and the loss are computed in it; the
        gradients come back to the float32 parameters, which the optimizer
        updates in float32.
        """
        params_mp = jax.tree.map(lambda p: p.astype(self._mp_dtype), params)
        X_mp = X.astype(self._mp_dtype) if jnp.issubdtype(X.dtype, jnp.floating) else X
        loss = self._compute_loss(params_mp, X_mp, y, proto_labels)
        return loss.astype(jnp.float32) * self._loss_scale

    # True where ``beta`` also shapes the output, not only the transfer
    # function (the one-class models: their score is a sigmoid of slope beta)
    _beta_acts_without_transfer = False

    def _check_training_labels(self, y, resume):
        """Check the labels given to ``fit``; models that need more override it."""

    def _warn_if_beta_is_ignored(self):
        """Warn when ``beta`` was set but no transfer function uses it.

        ``beta`` is the slope of the transfer functions ``sigmoid_beta``
        and ``swish_beta``. With the default identity transfer it has no
        effect in the models that use it only there.
        """
        from prosemble.core.activations import identity

        if self._beta_acts_without_transfer or self.transfer_fn is not identity:
            return
        default = self._constructor_parameters().get('beta', inspect.Parameter.empty)
        if default is inspect.Parameter.empty or not hasattr(self, 'beta'):
            return
        if self.beta != default:
            warnings.warn(
                f"beta={self.beta} has no effect in {type(self).__name__} with "
                f"the identity transfer function: beta is the slope of "
                f"transfer_fn=sigmoid_beta or swish_beta "
                f"(from prosemble.core.activations).",
                UserWarning, stacklevel=caller_stacklevel())

    def _value_and_grad_fn(self, params, X, y, proto_labels):
        """Compute loss and gradients.

        Supports optional mixed precision, gradient checkpointing and
        custom VJP rules.

        With ``mixed_precision='float16'`` the loss is multiplied by
        2**15 before differentiation, so that small gradients do not
        underflow in 16 bits, and the gradients are divided by it again.
        If a gradient overflows with that factor, the step is computed
        once more without it (the dynamic loss scaling of mixed-precision
        training, reduced to two levels).

        With ``gradient_checkpointing`` the layers of the network of the
        models with a backbone are run in checkpointed segments (see
        :func:`prosemble.models.lvqmln.checkpoint_layers`).
        """
        from prosemble.models.lvqmln import checkpoint_layers

        custom = getattr(self, '_use_custom_vjp', False)
        if custom:
            loss_fn = self._custom_vjp_loss
        elif self._mp_dtype is not None:
            loss_fn = self._compute_loss_mp
        else:
            loss_fn = self._compute_loss

        with checkpoint_layers(self.gradient_checkpointing and not custom):
            loss, grads = jax.value_and_grad(loss_fn)(params, X, y, proto_labels)

            if self._mp_dtype is not None and not custom:
                loss = loss / self._loss_scale
                grads = jax.tree.map(lambda g: g / self._loss_scale, grads)
                if self._loss_scale != 1.0:
                    finite = jnp.all(jnp.asarray(
                        [jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads)]))

                    def unscaled(_):
                        def fn(p, X, y, labels):
                            p16 = jax.tree.map(lambda v: v.astype(self._mp_dtype), p)
                            X16 = X.astype(self._mp_dtype) \
                                if jnp.issubdtype(X.dtype, jnp.floating) else X
                            return self._compute_loss(p16, X16, y, labels).astype(jnp.float32)
                        return jax.value_and_grad(fn)(params, X, y, proto_labels)

                    loss, grads = jax.lax.cond(
                        finite, lambda _: (loss, grads), unscaled, None)

        return loss, grads

    def _freeze(self, optimizer, params):
        """Exclude the ``freeze_params`` entries of *params* from optimisation.

        ``optax.masked`` on its own does not freeze anything: it applies
        the optimizer to the selected entries and passes the others
        through unchanged, so the update of an excluded entry is its raw
        gradient, which ``optax.apply_updates`` then adds to the
        parameter. The excluded entries are therefore set to zero
        explicitly.
        """
        if self.freeze_params is None:
            return optimizer
        import optax
        frozen = set(self.freeze_params)
        unknown = sorted(frozen - set(params))
        if unknown:
            raise ValueError(
                f"freeze_params names {unknown}, which {type(self).__name__} does "
                f"not train. Its parameters are {sorted(params)}.")
        if isinstance(optimizer, optax.GradientTransformationExtraArgs) \
                and self._optimizer_spec == 'lbfgs':
            # The line search evaluates the loss at whole parameter sets, so
            # the optimizer has to see all of them: the gradients of the
            # frozen entries are set to zero first. L-BFGS then never moves
            # them, since their gradient differences and steps stay zero.
            return optax.chain(
                optax.masked(optax.set_to_zero(), {k: k in frozen for k in params}),
                optimizer,
            )
        return optax.chain(
            optax.masked(optimizer, {k: k not in frozen for k in params}),
            optax.masked(optax.set_to_zero(), {k: k in frozen for k in params}),
        )

    def _opt_update(self, grads, opt_state, params, loss, X, y, proto_labels):
        """One update of the optimizer.

        Optimizers that take extra arguments (the line search of
        ``'lbfgs'``) receive the loss, its gradient and the loss as a
        function of the parameters on the same rows; the others ignore them.
        """
        import optax
        optimizer = self._active_optimizer
        if isinstance(optimizer, optax.GradientTransformationExtraArgs):
            return optimizer.update(
                grads, opt_state, params, value=loss, grad=grads,
                value_fn=lambda p: self._compute_loss(p, X, y, proto_labels))
        return optimizer.update(grads, opt_state, params)

    def _matching_opt_state(self, fresh):
        """The stored optimizer state when it fits the optimizer in use.

        The state of the last training is reused when it has the structure
        and the array shapes of ``fresh``, the state of the optimizer about
        to be used. A loaded model holds the arrays of the saved state; they
        are put into the structure of ``fresh`` when they match it. Otherwise
        (another optimizer, other frozen parameters) training starts from
        ``fresh``.
        """
        def same(a_leaves, b_leaves):
            return len(a_leaves) == len(b_leaves) and all(
                jnp.shape(a) == jnp.shape(b) and jnp.result_type(a) == jnp.result_type(b)
                for a, b in zip(a_leaves, b_leaves))

        fresh_leaves, treedef = jax.tree.flatten(fresh)
        saved = getattr(self, '_opt_state', None)
        if saved is not None:
            saved_leaves, saved_def = jax.tree.flatten(saved)
            if saved_def == treedef and same(saved_leaves, fresh_leaves):
                return saved
        leaves = getattr(self, '_saved_opt_leaves', None)
        if leaves is not None and same(leaves, fresh_leaves):
            return jax.tree.unflatten(treedef, leaves)
        return fresh

    def _post_update(self, params):
        """Apply constraints after gradient update (e.g., normalize relevances).

        Default: no-op. Subclasses override as needed.
        """
        return params

    def _settled(self, params):
        """Parameters after an update: the model's own constraints, then,
        for a model built with ``normalize_metric=True``, the fixed scale
        of its matrices."""
        params = self._post_update(params)
        if getattr(self, 'normalize_metric', False):
            params = _with_metric_scale_held(params)
        return params

    def _custom_vjp_loss(self, params, X, y, proto_labels):
        """Compute loss with custom VJP rule.

        Override this method and set ``self._use_custom_vjp = True`` in
        ``__init__`` to use a custom backward pass via ``@jax.custom_vjp``.

        Default: None (uses standard autodiff on ``_compute_loss``).
        """
        return None

    def _get_weighted_data(self, X, y, sample_weight, key):
        """Apply sample weighting via weighted resampling.

        Resamples the training data with replacement, where each sample's
        probability is proportional to its weight. This is exact for
        stochastic optimization and works with any loss function.
        """
        if sample_weight is None:
            return X, y
        n = X.shape[0]
        probs = sample_weight / jnp.sum(sample_weight)
        indices = jax.random.choice(key, n, shape=(n,), replace=True, p=probs)
        return X[indices], y[indices]

    def _compute_val_loss(self, params, proto_labels):
        """Compute validation loss (no gradients)."""
        if self._val_data is None:
            return None
        X_val, y_val = self._val_data
        return float(self._compute_loss(
            self._at_compared_range(params), X_val, y_val, proto_labels))

    #: True for a model whose loss changes its scale with the neighbourhood
    #: range, so that the losses of two epochs do not say which one is better.
    _compare_at_final_range = False

    def _at_compared_range(self, params):
        """The parameters with the range at which epochs are compared."""
        if not self._compare_at_final_range:
            return params
        return {**params, 'gamma': jnp.asarray(self.gamma_final, params['gamma'].dtype)}

    def _epoch_comparison(self, proto_labels):
        """The training loss by which ``patience`` and ``restore_best``
        compare epochs, or None when the loss of the training step serves."""
        if (not self._compare_at_final_range or self._val_data is not None
                or not (self.restore_best or self.patience is not None)):
            return None
        return jit(lambda params, X, y: self._compute_loss(
            self._at_compared_range(params), X, y, proto_labels))

    def _constrained(self, params, last):
        """Bring combined parameters back to what the model can use.

        An average or an interpolation of parameter sets need not keep the
        constraints of the model (orthonormal bases, points on a manifold,
        bounds), and it must not touch the entries that are not trained by
        the optimizer but follow a schedule (the neighbourhood range of the
        neural gas models). Those entries, the ones named in
        ``freeze_params``, are taken from *last*; the constraints are
        restored with the model's own ``_post_update``.
        """
        state = {k: last[k] for k in (self.freeze_params or ()) if k in last}
        out = self._settled({**params, **state})
        return {**out, **state}

    def _init_lookahead(self, params):
        """Slow weights of lookahead, equal to the initial parameters."""
        self._lookahead_open = 0
        if self.lookahead is None:
            return None
        return jax.tree.map(lambda x: x.copy(), params)

    def _lookahead_sync(self, slow_params, fast_params):
        """Outer update: slow <- slow + alpha * (fast - slow)."""
        alpha = self.lookahead.get('slow_step_size', 0.5)
        new_slow = jax.tree.map(
            lambda s, f: s + alpha * (f - s), slow_params, fast_params
        )
        self._lookahead_open = 0
        return self._constrained(new_slow, fast_params)

    def _update_lookahead(self, slow_params, fast_params):
        """Count one update of the fast weights; synchronise every k-th.

        After ``sync_period`` updates the slow weights move towards the
        fast ones and the fast weights start again from the slow ones.
        """
        if slow_params is None:
            return None, fast_params
        self._lookahead_open += 1
        if self._lookahead_open < self.lookahead.get('sync_period', 6):
            return slow_params, fast_params
        new_slow = self._lookahead_sync(slow_params, fast_params)
        return new_slow, new_slow  # fast resets to slow

    def _final_lookahead(self, slow_params, fast_params):
        """Slow weights to return when training ends.

        If training stops between two synchronisations, the updates made
        since the last one are taken in with one more outer update, so
        that no update is thrown away and a training shorter than
        ``sync_period`` does not return the initial parameters.
        """
        if slow_params is None or self._lookahead_open == 0:
            return slow_params
        return self._lookahead_sync(slow_params, fast_params)

    def _init_ema(self, params):
        """Running average of the parameters, started at zero."""
        self._ema_count = 0
        if self.ema_decay is None:
            return None
        return jax.tree.map(jnp.zeros_like, params)

    def _update_ema(self, ema_params, params):
        """average <- decay * average + (1 - decay) * params."""
        if ema_params is None:
            return None
        decay = self.ema_decay
        self._ema_count += 1
        return jax.tree.map(
            lambda ema, p: decay * ema + (1.0 - decay) * p,
            ema_params, params,
        )

    def _final_ema(self, ema_params, params):
        """The average with its start at zero corrected.

        After t updates the running average that started at zero holds
        the weights (1 - decay) * decay**(t - i) on the parameters of
        update i, which sum to 1 - decay**t. Dividing by that sum gives a
        weighted mean of the parameters seen in training, with no weight
        on the initial ones.
        """
        if ema_params is None or self._ema_count == 0:
            return None
        norm = 1.0 - self.ema_decay ** self._ema_count
        mean = jax.tree.map(lambda e: e / norm, ema_params)
        return self._constrained(mean, params)

    def _check_patience(self, loss_history, patience):
        """True if none of the last `patience` epochs improved on the best before.

        An epoch improves if its loss is more than ``epsilon`` below the
        lowest loss of all epochs before the last `patience`.
        """
        if len(loss_history) <= patience:
            return False
        best = min(loss_history[:-patience])
        return all(loss >= best - self.epsilon for loss in loss_history[-patience:])

    def _check_converged(self, loss_history):
        """True if the loss changed by less than epsilon in each of the last epochs.

        The number of epochs is ``convergence_epochs``; None never converges.
        """
        epochs = self.convergence_epochs
        if epochs is None or len(loss_history) <= epochs:
            return False
        recent = loss_history[-(epochs + 1):]
        return all(abs(b - a) < self.epsilon for a, b in zip(recent, recent[1:]))

    def _quiet_epochs(self, quiet, loss, prev_loss):
        """Scan loops: length of the run of quiet epochs, and whether it is long enough."""
        quiet = jnp.where(jnp.abs(loss - prev_loss) < self.epsilon, quiet + 1, 0)
        if self.convergence_epochs is None:
            return quiet, jnp.array(False)
        return quiet, quiet >= self.convergence_epochs

    def _store_results(self, params, proto_labels, loss_history, n_iter, **kwargs):
        """Gather the parameters onto one device, then store the fitted attributes.

        After multi-device training the parameters are replicated across the
        mesh. ``_extract_results`` and its overrides in subclasses read learned
        quantities (metric matrices, widths, thresholds) from ``params``, so
        they must receive single-device arrays; otherwise prediction fails with
        incompatible devices.
        """
        if self._mesh is not None:
            from prosemble.core.distributed import unshard_params
            params = unshard_params(params)
            proto_labels = jax.device_put(proto_labels, jax.devices()[0])
            if kwargs.get('best_params') is not None:
                kwargs['best_params'] = unshard_params(kwargs['best_params'])
        # The subclasses read their learned quantities (metric, relevances,
        # widths, thresholds, backbone) from ``params``. With restore_best
        # they must all come from the best epoch, not the prototypes alone.
        if self.restore_best and kwargs.get('best_params') is not None:
            params = kwargs['best_params']
        self._extract_results(params, proto_labels, loss_history, n_iter, **kwargs)

    def _extract_results(self, params, proto_labels, loss_history, n_iter,
                         opt_state=None, **kwargs):
        """Store final results as fitted attributes."""
        best_params = kwargs.get('best_params')
        best_loss = kwargs.get('best_loss')
        val_loss_history = kwargs.get('val_loss_history')

        if self.restore_best and best_params is not None:
            params = best_params

        # Unshard params back to single device after multi-device training
        if self._mesh is not None:
            from prosemble.core.distributed import unshard_params
            params = unshard_params(params)
            proto_labels = jax.device_put(proto_labels, jax.devices()[0])

        self.prototypes_ = params['prototypes']
        self.prototype_labels_ = proto_labels
        self.loss_ = float(loss_history[-1]) if len(loss_history) > 0 else None
        self.loss_history_ = jnp.array(loss_history)
        self.n_iter_ = n_iter
        if opt_state is not None:
            self._opt_state = opt_state
            self._saved_opt_leaves = None
        if val_loss_history is not None:
            self.val_loss_history_ = jnp.array(val_loss_history)
        if best_loss is not None:
            self.best_loss_ = best_loss

    def fit(self, X, y, initial_prototypes=None, initial_labels=None,
            validation_data=None, sample_weight=None, resume=False) -> Self:
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target labels.
        initial_prototypes : array-like, optional
            Initial prototype positions. For warm-starting from another model.
        initial_labels : array-like, optional
            Labels for initial_prototypes. Required when initial_prototypes
            have a different number than what n_prototypes_per_class produces.
        validation_data : tuple of (X_val, y_val), optional
            Validation data for monitoring. When provided with restore_best=True,
            the model restores params with the lowest validation loss.
        sample_weight : array-like of shape (n_samples,), optional
            Per-sample weights for the loss function.
        resume : bool, default=False
            If True, resume training from the model's current fitted state.
            Uses current prototypes (and other fitted params) as starting point
            with a fresh optimizer. Cannot be combined with initial_prototypes.
            ``y`` need not hold every class of the model; a label the model
            was not fitted with is an error.

        Returns
        -------
        self
        """
        if resume and initial_prototypes is not None:
            raise ValueError("Cannot use both resume=True and initial_prototypes")

        X = jnp.asarray(X, dtype=jnp.float32)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")

        # Record classes and encode labels to 0..n_classes-1. Resumed training
        # keeps the classes of the model, whose prototypes carry their codes.
        n_samples = X.shape[0]
        if resume and self._encode_labels:
            self._check_fitted()
            y = self._encode_y(class_labels(y, 'y', n_samples))
        else:
            y = self._prepare_labels(y, n_samples)
        self._warn_if_beta_is_ignored()
        self._check_training_labels(y, resume)

        # Multi-device sharding setup
        if self.devices is not None:
            from prosemble.core.distributed import create_mesh, shard_data
            self._mesh = create_mesh(self.devices)
            n_devices = len(self.devices)
            if self.batch_size is not None and self.batch_size % n_devices != 0:
                raise ValueError(
                    f"batch_size ({self.batch_size}) must be divisible by "
                    f"number of devices ({n_devices}) for data parallelism."
                )
            X, y = shard_data(X, y, self._mesh)

        # Compute sample weights from class_weight if provided
        if sample_weight is not None:
            self._sample_weight = sample_weights(sample_weight, n_samples)
        elif self.class_weight is not None:
            self._sample_weight = self._compute_sample_weights(y)
        else:
            self._sample_weight = None

        # Validation data
        if validation_data is not None:
            X_val, y_val = validation_data
            check_finite(X_val, 'the X of validation_data')
            self._val_data = (
                jnp.asarray(X_val, dtype=jnp.float32),
                self._encode_y(y_val),
            )
        else:
            self._val_data = None

        # Gradient accumulation averages the gradients of several
        # mini-batches; in full-batch training every step sees the same data,
        # and the loss would stay unchanged between the rare updates.
        if self.gradient_accumulation_steps is not None \
                and self.gradient_accumulation_steps > 1 and self.batch_size is None:
            raise ValueError(
                "gradient_accumulation_steps averages the gradients of several "
                "mini-batches and needs batch_size. Without batch_size every "
                "step sees all the data, so accumulating gives one update every "
                f"{self.gradient_accumulation_steps} epochs and nothing else.")

        # Length of the learning-rate schedules: optimizer updates, not epochs
        n_rows = X.shape[0]
        per_epoch = 1 if self.batch_size is None or self.batch_size >= n_rows \
            else -(-n_rows // self.batch_size)
        updates = self.max_iter * per_epoch
        accumulate = self.gradient_accumulation_steps or 1
        self._schedule_steps = max(-(-updates // accumulate), 1)

        # Initialize
        if resume:
            self._check_fitted()
            params = {'prototypes': self.prototypes_}
            proto_labels = self.prototype_labels_
            params = self._get_resume_params(params)
        else:
            state, params, proto_labels = self._init_state(X, y, self.key)
            if initial_prototypes is not None:
                params['prototypes'] = jnp.asarray(initial_prototypes, dtype=jnp.float32)
                if initial_labels is not None:
                    proto_labels = self._encode_y(initial_labels)

        # Apply parameter freezing if requested
        optimizer = self._freeze(self._optimizer, params)

        # Store active optimizer (possibly with masking)
        self._active_optimizer = optimizer

        # Reuse optimizer state on resume, otherwise initialize fresh
        opt_state = self._active_optimizer.init(params)
        if resume:
            opt_state = self._matching_opt_state(opt_state)

        # Replicate params and optimizer state across devices
        if self._mesh is not None:
            from prosemble.core.distributed import replicate_params, replicate_opt_state
            params = replicate_params(params, self._mesh)
            opt_state = replicate_opt_state(opt_state, self._mesh)

        return self._fit_loop(X, y, params, opt_state, proto_labels)

    def partial_fit(self, X, y) -> Self:
        """Perform a single gradient update on the given data.

        For incremental/online learning. The model must already be fitted
        via ``fit()``. Optimizer state is preserved across calls. An update
        that is not finite is not applied: the model stays as it was and a
        ``RuntimeWarning`` is given.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data batch.
        y : array-like of shape (n_samples,)
            Target labels.

        Returns
        -------
        self
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        y = self._encode_y(y)

        # Shard data if multi-device
        if self._mesh is not None:
            from prosemble.core.distributed import shard_data, replicate_params, replicate_opt_state
            X, y = shard_data(X, y, self._mesh)

        # Build params from fitted state
        params = self._get_resume_params({'prototypes': self.prototypes_})
        proto_labels = self.prototype_labels_

        # The optimizer of the last fit, or, for a model that was loaded or
        # whose settings were changed, the optimizer of its settings with
        # the frozen parameters excluded
        if getattr(self, '_active_optimizer', None) is None \
                or self._active_optimizer is self._optimizer:
            self._active_optimizer = self._freeze(self._optimizer, params)
        self._opt_state = self._matching_opt_state(
            self._active_optimizer.init(params))

        # Replicate params, optimizer state, and proto_labels for multi-device
        if self._mesh is not None:
            params = replicate_params(params, self._mesh)
            self._opt_state = replicate_opt_state(self._opt_state, self._mesh)
            proto_labels = replicate_params({'_': proto_labels}, self._mesh)['_']

        # Single gradient step
        loss, grads = self._value_and_grad_fn(params, X, y, proto_labels)
        updates, opt_state = self._opt_update(
            grads, self._opt_state, params, loss, X, y, proto_labels)
        new_params = self._settled(optax.apply_updates(params, updates))
        self._saved_opt_leaves = None
        if math.isfinite(float(loss)) and bool(_all_finite_jit(new_params)):
            params, self._opt_state = new_params, opt_state
        else:
            warnings.warn(
                f'{type(self).__name__}: the loss or the update of this '
                'partial_fit is not finite; the model is unchanged. A '
                'smaller lr usually avoids this.',
                RuntimeWarning, stacklevel=2)
            return self

        # Store updated params
        self._store_results(
            params, proto_labels, [float(loss)], self.n_iter_ + 1,
            opt_state=self._opt_state,
        )
        return self

    def _get_resume_params(self, params):
        """Build params dict from fitted state for resume.

        Default returns just prototypes. Subclasses with additional learnable
        parameters (omega, relevances, backbone, etc.) should override to add
        their parameters to the dict.

        Parameters
        ----------
        params : dict
            Dict with 'prototypes' already set from self.prototypes_.

        Returns
        -------
        dict
            Updated params dict.
        """
        return params

    def _compute_sample_weights(self, y):
        """Compute per-sample weights from class_weight spec."""
        n_samples = len(y)
        classes = jnp.unique(y)
        n_classes = len(classes)

        if self.class_weight == 'balanced':
            # Inversely proportional to class frequency
            weight_map = {}
            for c in classes:
                c_int = int(c)
                n_c = int(jnp.sum(y == c))
                weight_map[c_int] = n_samples / (n_classes * n_c)
        elif isinstance(self.class_weight, dict):
            weight_map = self._class_weight_for_encoded()
        else:
            raise ValueError(
                f"class_weight must be 'balanced' or dict, got {type(self.class_weight)}"
            )

        weights = jnp.ones(n_samples, dtype=jnp.float32)
        for c, w in weight_map.items():
            weights = jnp.where(y == c, w, weights)
        return weights

    def _class_weight_for_encoded(self):
        """Return ``class_weight`` re-keyed by encoded class index."""
        if not isinstance(self.class_weight, dict):
            return self.class_weight
        if not self._encode_labels or getattr(self, '_labels_are_indices', True):
            return self.class_weight
        classes = np.asarray(self.classes_).tolist()
        return {
            classes.index(int(c)): w
            for c, w in self.class_weight.items() if int(c) in classes
        }

    def _training_step_scan(self, state, X, y, proto_labels):
        """One training step of the lax.scan loop (compiled as part of it)."""
        params, opt_state, loss, prev_loss, converged = state[:5]
        diverged, best_params, best_loss, quiet, n_iter = state[5:]

        # Compute loss and gradients
        loss_val, grads = self._value_and_grad_fn(params, X, y, proto_labels)

        # Apply optimizer update
        updates, new_opt_state = self._opt_update(
            grads, opt_state, params, loss_val, X, y, proto_labels)
        new_params = optax.apply_updates(params, updates)

        # Apply constraints
        new_params = self._settled(new_params)

        # Check convergence
        quiet, long_enough = self._quiet_epochs(quiet, loss_val, prev_loss)
        has_converged = converged | long_enough

        # Divergence guard: remember the finite parameters with the lowest
        # loss, and stop at the first non-finite loss or update.
        stopped = converged | diverged
        loss_ok = jnp.isfinite(loss_val)
        step_ok = loss_ok & _all_finite(new_params)
        improved = ~stopped & loss_ok & (loss_val < best_loss)
        best_params = jax.tree.map(
            lambda cur, best: jnp.where(improved, cur, best), params, best_params)
        best_loss = jnp.where(improved, loss_val, best_loss)
        halt = stopped | ~step_ok

        # Freeze params when converged or diverged (keep old values)
        frozen_params = jax.tree.map(
            lambda new, old: jnp.where(halt, old, new),
            new_params, params
        )
        frozen_opt_state = jax.tree.map(
            lambda new, old: jnp.where(halt, old, new),
            new_opt_state, opt_state
        )
        frozen_loss = jnp.where(stopped | ~loss_ok, loss, loss_val)

        new_state = ScanTrainState(
            params=frozen_params,
            opt_state=frozen_opt_state,
            loss=frozen_loss,
            prev_loss=loss_val,
            converged=has_converged,
            diverged=diverged | (~converged & ~step_ok),
            best_params=best_params,
            best_loss=best_loss,
            quiet=quiet,
            n_iter=n_iter + jnp.where(stopped, 0, 1),
        )
        return new_state, frozen_loss

    def _fit_scan(self, X, y, params, opt_state, proto_labels):
        """Scan-based training loop (JIT-compiled, no callbacks but a progress bar)."""
        if self._compile_every_fit:
            loop = jit(lambda *args: self._scan_epochs(*args))
            return loop(X, y, params, opt_state, proto_labels)
        return compiled_call(
            type(self)._scan_epochs, self, report_interval(self._callbacks, self.max_iter),
            self._fit_constants, (X, y, params, opt_state, proto_labels))

    #: Numbers a fit takes from the training data and the loss or the update
    #: rule reads. They become constants of the compiled loop.
    _fit_constant_names = ('_target_label', '_gamma_decay', '_lambda_decay',
                           'n_classes_', '_n_features')

    #: True for a model whose loss reads arrays taken from the training data.
    #: Its loop is compiled in every fit and released afterwards.
    _compile_every_fit = False

    def _fit_constants(self):
        """The settings and data-dependent numbers the loop is compiled with."""
        values = (getattr(self, name, None) for name in self._fit_constant_names)
        return (self._settings_token, report_interval(self._callbacks, self.max_iter),
                *(v.item() if hasattr(v, 'item') else v for v in values))

    def _scan_epochs(self, X, y, params, opt_state, proto_labels):
        """All epochs of a fit as one ``lax.scan``."""
        initial_state = ScanTrainState(
            params=params,
            opt_state=opt_state,
            loss=jnp.array(float('inf')),
            prev_loss=jnp.array(float('inf')),
            converged=jnp.array(False),
            diverged=jnp.array(False),
            best_params=params,
            best_loss=jnp.array(float('inf')),
            quiet=jnp.array(0),
            n_iter=jnp.array(0),
        )

        def scan_fn(state, _):
            return self._training_step_scan(state, X, y, proto_labels)

        final_state, loss_history = scan_epochs(
            self, scan_fn, initial_state, None, length=self.max_iter,
            report=self._scan_report,
            accuracy=self._scan_accuracy(X, y, proto_labels),
        )
        return final_state, loss_history

    @staticmethod
    def _scan_report(state, loss):
        """What a compiled loop tells the progress bar after an epoch."""
        return loss, jnp.where(state.diverged, 2, jnp.where(state.converged, 1, 0))

    _divergence_hint = ''

    def _warn_diverged(self):
        """Warn that training stopped at a non-finite loss or update."""
        warnings.warn(
            f'{type(self).__name__}: training diverged (the loss or a parameter '
            'update became non-finite) and was stopped; the model keeps the '
            'parameters with the lowest training loss. A smaller lr usually '
            'avoids this.' + (' ' + self._divergence_hint if self._divergence_hint else ''),
            RuntimeWarning, stacklevel=4)

    def _scan_result_params(self, final_state):
        """Parameters to keep after a scan loop: the best finite ones if it diverged."""
        if bool(final_state.diverged):
            self._warn_diverged()
            return final_state.best_params
        return final_state.params

    def _needs_python_loop(self):
        """True if an option is set that only the Python loops implement."""
        return (
            self._sample_weight is not None
            or self._val_data is not None
            or self.patience is not None
            or self.restore_best
            or self.ema_decay is not None
            or self.lookahead is not None
            or needs_python_loop(self._callbacks)
        )

    def _fit_loop(self, X, y, params, opt_state, proto_labels):
        """Training loop. Routes based on use_scan and batch_size.

        The scan loops are a fixed compiled graph and do not implement
        sample weighting, validation monitoring, patience, best-parameter
        restoring, EMA, lookahead or callbacks other than a progress bar.
        When any of those is requested the Python loop is used, so the option takes effect:
        the full-batch loop without ``batch_size``, the mini-batch loop
        with it.
        """
        for callback in self._callbacks:
            if (self._predicts_during_training and isinstance(callback, ProgressBar)
                    and callback.accuracy):
                callback._accuracy_of = lambda params: self._training_accuracy(
                    *self._where_the_data_are(params, X), y, proto_labels)
        use_scan = self.use_scan and not self._needs_python_loop()
        if not use_scan:
            if self.batch_size is not None:
                return self._fit_minibatch_python(X, y, params, opt_state, proto_labels)
            return self._fit_loop_python(X, y, params, opt_state, proto_labels)
        fit_scan = (self._fit_loop_scan if self.batch_size is None
                    else self._fit_minibatch_scan)
        self._notify_fit_start(X)
        fit_scan(X, y, params, opt_state, proto_labels)
        if self._callbacks:
            self._notify_end(self._get_resume_params({'prototypes': self.prototypes_}),
                             proto_labels, self.n_iter_ - 1, [self.loss_])
        return self

    def _fit_loop_scan(self, X, y, params, opt_state, proto_labels):
        """lax.scan training: JIT-compiled, runs all max_iter iterations."""
        final_state, loss_history = self._fit_scan(
            X, y, params, opt_state, proto_labels
        )

        n_iter = final_state.n_iter

        self._store_results(
            self._scan_result_params(final_state), proto_labels,
            loss_history.tolist(), int(n_iter),
            opt_state=final_state.opt_state,
        )
        end_of_scan(self, self._scan_report(final_state, None)[1])
        return self

    def _fit_loop_python(self, X, y, params, opt_state, proto_labels):
        """Python for-loop training: true early stopping, no wasted compute."""
        self._notify_fit_start(X)
        loss_history = []
        val_loss_history = []
        best_params = None
        best_loss = float('inf')
        patience = self.patience
        compared = self._epoch_comparison(proto_labels)
        monitor_history = []
        key = self.key
        ema_params = self._init_ema(params)
        slow_params = self._init_lookahead(params)
        guard = _DivergenceGuard(params)

        for i in range(self.max_iter):
            # Apply sample weighting via resampling
            if self._sample_weight is not None:
                key, subkey = jax.random.split(key)
                X_step, y_step = self._get_weighted_data(
                    X, y, self._sample_weight, subkey
                )
            else:
                X_step, y_step = X, y

            loss_val, grads = self._value_and_grad_fn(
                params, X_step, y_step, proto_labels
            )
            updates, new_opt_state = self._opt_update(
                grads, opt_state, params, loss_val, X_step, y_step, proto_labels)
            new_params = self._settled(optax.apply_updates(params, updates))
            if guard.check(loss_val, params, new_params):
                if math.isfinite(float(loss_val)):
                    loss_history.append(float(loss_val))
                break
            loss_history.append(float(loss_val))
            loss_params = params  # the training loss was computed at these
            params, opt_state = new_params, new_opt_state
            slow_params, params = self._update_lookahead(slow_params, params)
            ema_params = self._update_ema(ema_params, params)

            # Validation loss
            val_loss = self._compute_val_loss(params, proto_labels)
            if val_loss is not None:
                val_loss_history.append(val_loss)

            # Track best model (use val loss if available, else train loss).
            # The validation loss is that of the parameters after the step,
            # the training loss that of the parameters before it.
            if val_loss is not None:
                monitor_loss = val_loss
            elif compared is not None:
                monitor_loss = float(compared(loss_params, X_step, y_step))
            else:
                monitor_loss = float(loss_val)
            monitor_history.append(monitor_loss)
            if monitor_loss < best_loss:
                best_loss = monitor_loss
                if self.restore_best:
                    best_params = jax.tree.map(
                        lambda x: x.copy(),
                        params if val_loss is not None else loss_params)

            self._notify_epoch(params, proto_labels, i, loss_val, val_loss)

            # Early stopping
            if patience is not None and self._check_patience(monitor_history, patience):
                break
            if self._check_converged(loss_history):
                break

        # Lookahead returns its slow weights.
        slow_params = self._final_lookahead(slow_params, params)
        final_params = slow_params if slow_params is not None else params
        ema_final = self._final_ema(ema_params, params)
        if ema_final is not None and not (self.restore_best and best_params is not None):
            final_params = ema_final
        if guard.diverged:
            self._warn_diverged()
            final_params = guard.best_params

        self._store_results(
            final_params, proto_labels, loss_history, i + 1,
            opt_state=opt_state,
            val_loss_history=val_loss_history or None,
            best_params=best_params,
            best_loss=best_loss,
        )
        self._notify_end(final_params, proto_labels, i, loss_history)
        return self

    def _fit_minibatch_scan(self, X, y, params, opt_state, proto_labels):
        """Mini-batch training with lax.scan (JIT-compiled).

        Outer scan over epochs, inner scan over mini-batches.
        Per-epoch shuffling uses jax.random.fold_in for deterministic keys.
        """
        n_samples = X.shape[0]
        batch_size = self.batch_size
        # Every row is used once per epoch, as in the Python loop: full
        # batches first, then one smaller batch with the rows that are left
        # (all rows, if batch_size is larger than the data).
        n_full = n_samples // batch_size
        n_in_full = n_full * batch_size
        n_rest = n_samples - n_in_full

        base_key = self.key

        initial_state = ScanTrainState(
            params=params,
            opt_state=opt_state,
            loss=jnp.array(float('inf')),
            prev_loss=jnp.array(float('inf')),
            converged=jnp.array(False),
            diverged=jnp.array(False),
            best_params=params,
            best_loss=jnp.array(float('inf')),
            quiet=jnp.array(0),
            n_iter=jnp.array(0),
        )

        @partial(jit, static_argnums=())
        def _run_scan(initial_state, X_pad, y_pad):
            def epoch_fn(state, epoch_idx):
                # Per-epoch shuffle
                key = jax.random.fold_in(base_key, epoch_idx)
                perm = jax.random.permutation(key, n_samples)
                X_shuffled = X_pad[perm]
                y_shuffled = y_pad[perm]

                # Inner scan over mini-batches
                def batch_step(carry, batch_data):
                    params_b, opt_state_b = carry
                    X_b, y_b = batch_data
                    loss_val, grads = self._value_and_grad_fn(
                        params_b, X_b, y_b, proto_labels
                    )
                    updates, new_opt = self._opt_update(
                        grads, opt_state_b, params_b, loss_val, X_b, y_b, proto_labels)
                    new_params = optax.apply_updates(params_b, updates)
                    new_params = self._settled(new_params)
                    return (new_params, new_opt), loss_val

                carry = (state.params, state.opt_state)
                batch_losses = []
                if n_full:
                    carry, full_losses = lax.scan(
                        batch_step, carry,
                        (X_shuffled[:n_in_full].reshape(n_full, batch_size, -1),
                         y_shuffled[:n_in_full].reshape(n_full, batch_size)),
                    )
                    batch_losses.append(full_losses)
                if n_rest:
                    carry, rest_loss = batch_step(
                        carry, (X_shuffled[n_in_full:], y_shuffled[n_in_full:]))
                    batch_losses.append(rest_loss[None])
                new_params, new_opt_state = carry
                epoch_loss = jnp.mean(jnp.concatenate(batch_losses))

                # Convergence + freeze
                quiet, long_enough = self._quiet_epochs(
                    state.quiet, epoch_loss, state.prev_loss)
                has_converged = state.converged | long_enough
                # Divergence guard, per epoch: the mean loss of an epoch is
                # credited to the parameters at its end.
                stopped = state.converged | state.diverged
                epoch_ok = jnp.isfinite(epoch_loss) & _all_finite(new_params)
                improved = ~stopped & epoch_ok & (epoch_loss < state.best_loss)
                best_params = jax.tree.map(
                    lambda cur, best: jnp.where(improved, cur, best),
                    new_params, state.best_params,
                )
                halt = stopped | ~epoch_ok
                frozen_params = jax.tree.map(
                    lambda new, old: jnp.where(halt, old, new),
                    new_params, state.params,
                )
                frozen_opt = jax.tree.map(
                    lambda new, old: jnp.where(halt, old, new),
                    new_opt_state, state.opt_state,
                )
                frozen_loss = jnp.where(halt, state.loss, epoch_loss)

                new_state = ScanTrainState(
                    params=frozen_params,
                    opt_state=frozen_opt,
                    loss=frozen_loss,
                    prev_loss=epoch_loss,
                    converged=has_converged,
                    diverged=state.diverged | (~state.converged & ~epoch_ok),
                    best_params=best_params,
                    best_loss=jnp.where(improved, epoch_loss, state.best_loss),
                    quiet=quiet,
                    n_iter=state.n_iter + jnp.where(stopped, 0, 1),
                )
                return new_state, frozen_loss

            return scan_epochs(
                self, epoch_fn, initial_state, jnp.arange(self.max_iter),
                report=self._scan_report,
                accuracy=self._scan_accuracy(X_pad, y_pad, proto_labels))

        final_state, loss_history = _run_scan(initial_state, X, y)

        n_iter = final_state.n_iter

        self._store_results(
            self._scan_result_params(final_state), proto_labels,
            loss_history.tolist(), int(n_iter),
            opt_state=final_state.opt_state,
        )
        end_of_scan(self, self._scan_report(final_state, None)[1])
        return self

    def _fit_minibatch_python(self, X, y, params, opt_state, proto_labels):
        """Mini-batch training with Python for-loop (true early stopping)."""
        self._notify_fit_start(X)
        n_samples = X.shape[0]
        batch_size = self.batch_size
        key = self.key
        loss_history = []
        val_loss_history = []
        best_params = None
        best_loss = float('inf')
        patience = self.patience
        compared = self._epoch_comparison(proto_labels)
        monitor_history = []
        sw = self._sample_weight
        ema_params = self._init_ema(params)
        slow_params = self._init_lookahead(params)
        guard = _DivergenceGuard(params)

        for epoch in range(self.max_iter):
            key, subkey = jax.random.split(key)
            if sw is not None:
                # Sample weighting by resampling, as in the full-batch loop:
                # the rows of the epoch are drawn with probability
                # proportional to their weight over the whole data set.
                # Drawing inside each batch would give every batch the same
                # say whatever its weights, and no effect at batch size 1.
                X_shuffled, y_shuffled = self._get_weighted_data(
                    X, y, sw, subkey)
            else:
                perm = jax.random.permutation(subkey, n_samples)
                X_shuffled = X[perm]
                y_shuffled = y[perm]

            epoch_losses = []
            state_before = opt_state
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                loss_val, grads = self._value_and_grad_fn(
                    params, X_batch, y_batch, proto_labels
                )
                epoch_losses.append(float(loss_val))

                updates, opt_state = self._opt_update(
                    grads, opt_state, params, loss_val, X_batch, y_batch, proto_labels)
                params = optax.apply_updates(params, updates)
                params = self._settled(params)
                # Lookahead and the running average count updates of the
                # parameters, not epochs.
                slow_params, params = self._update_lookahead(
                    slow_params, params)
                ema_params = self._update_ema(ema_params, params)

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            if guard.check(avg_loss, params, params):
                # the moments of a non-finite gradient are not finite either
                opt_state = state_before
                break
            loss_history.append(avg_loss)

            # Validation loss
            val_loss = self._compute_val_loss(params, proto_labels)
            if val_loss is not None:
                val_loss_history.append(val_loss)

            # Track best model
            if val_loss is not None:
                monitor_loss = val_loss
            elif compared is not None:
                monitor_loss = float(compared(params, X_shuffled, y_shuffled))
            else:
                monitor_loss = avg_loss
            monitor_history.append(monitor_loss)
            if monitor_loss < best_loss:
                best_loss = monitor_loss
                if self.restore_best:
                    best_params = jax.tree.map(lambda x: x.copy(), params)

            self._notify_epoch(params, proto_labels, epoch, avg_loss, val_loss)

            # Early stopping
            if patience is not None and self._check_patience(monitor_history, patience):
                break
            if self._check_converged(loss_history):
                break

        slow_params = self._final_lookahead(slow_params, params)
        final_params = slow_params if slow_params is not None else params
        ema_final = self._final_ema(ema_params, params)
        if ema_final is not None and not (self.restore_best and best_params is not None):
            final_params = ema_final
        if guard.diverged:
            self._warn_diverged()
            final_params = guard.best_params

        self._store_results(
            final_params, proto_labels, loss_history, epoch + 1,
            opt_state=opt_state,
            val_loss_history=val_loss_history or None,
            best_params=best_params,
            best_loss=best_loss,
        )
        self._notify_end(final_params, proto_labels, epoch, loss_history)
        return self

    def _build_info(self, params, proto_labels, iteration, loss_val):
        """Build info dict for callbacks."""
        return {
            'prototypes': self._info_prototypes(params),
            'prototype_labels': proto_labels,
            'params': params,
            'iteration': iteration,
            'loss': float(loss_val),
            'max_iter': self.max_iter,
        }

    def _info_prototypes(self, params):
        """The array that callbacks receive as ``info['prototypes']``."""
        return params['prototypes']

    def _notify_epoch(self, params, proto_labels, iteration, loss_val, val_loss):
        """Tell the callbacks that an epoch has ended."""
        if not self._callbacks:
            return
        info = self._build_info(params, proto_labels, iteration, loss_val)
        if val_loss is not None:
            info['val_loss'] = val_loss
        self._notify_iteration(info)

    def _notify_end(self, final_params, proto_labels, iteration, loss_history):
        """Tell the callbacks that training has ended."""
        if not self._callbacks:
            return
        self._notify_fit_end(self._build_info(
            final_params, proto_labels, iteration,
            loss_history[-1] if loss_history else float('nan')))

    def _snapshot(self, params, proto_labels):
        """A fitted copy of this model that holds ``params``.

        For use during training, when the fitted attributes of the model
        itself are not set yet: the copy can ``predict``. The model is not
        changed.
        """
        snapshot = copy.copy(self)
        snapshot._callbacks = []
        snapshot._store_results(params, proto_labels, [], 0)
        return snapshot

    #: False for a model whose ``predict`` needs a quantity that ``fit`` sets
    #: after the training; the progress bar then shows no accuracy.
    _predicts_during_training = True

    def _scan_accuracy(self, X, y, proto_labels):
        """What a compiled loop calculates for the progress bar, or None."""
        if not self._predicts_during_training:
            return None
        return lambda state: self._training_accuracy(state.params, X, y, proto_labels)

    def _where_the_data_are(self, params, X):
        """``params`` on all devices of the training: the final ones are on a
        single device, while ``X`` is still spread over all of them."""
        if self._mesh is not None:
            from prosemble.core.distributed import replicate_params
            params = replicate_params(params, self._mesh)
        return params, X

    def _training_accuracy(self, params, X, y, proto_labels):
        """Share of the samples that the model with ``params`` predicts right.

        For the progress bar, on the data as the training loop holds them
        and also inside that loop when it is compiled.
        """
        snapshot = copy.copy(self)
        snapshot._callbacks = []
        snapshot._mesh = None               # the arrays stay where they are
        snapshot._encode_labels = False     # y holds indices, so predict them
        snapshot._store_results(params, proto_labels, [], 0)
        predict = inspect.unwrap(type(self).predict)
        n_samples, size = X.shape[0], self.batch_size
        if size is None or size >= n_samples:
            predicted = predict(snapshot, X)
        else:
            # as little memory as the training: one batch after the other
            size = min(max(size, 1024), n_samples)
            whole = n_samples - n_samples % size
            predicted = lax.map(lambda batch: predict(snapshot, batch),
                                X[:whole].reshape(-1, size, *X.shape[1:])).reshape(-1)
            if whole < n_samples:
                predicted = jnp.concatenate([predicted, predict(snapshot, X[whole:])])
        target = getattr(self, '_target_label', None)
        if target is not None:              # one class against all others
            return jnp.mean((predicted == target) == (y == target))
        return jnp.mean(predicted == y)

    def _get_quantizable_attrs(self) -> list[str]:
        """Return list of attr names for quantizable parameters.

        Subclasses override to add model-specific parameters (omega, relevances, etc.).
        """
        attrs = []
        if self.prototypes_ is not None:
            attrs.append('prototypes_')
        return attrs

    def predict(self, X):
        """Predict class labels via Winner-Takes-All Competition.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        labels : array of shape (n_samples,)
            Predicted labels, as the original values passed to ``fit``.
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return self._nearest_prototype_class(X)

    predict = _decode_predictions(predict)

    def _nearest_prototype_class(self, X):
        """Class index (into ``classes_``) of the nearest prototype in the
        distance of the trained model, for a float32 array ``X``."""
        if self._has_trained_distance():
            return wtac(self._compute_distances_for_rejection(X),
                        self.prototype_labels_)
        return _predict_supervised_jit(
            X, self.prototypes_, self.prototype_labels_, self.distance_fn
        )

    def _has_trained_distance(self):
        """Whether the model measures distances in its own way (a learned
        metric, a backbone, a kernel, a manifold), through
        ``_compute_distances_for_rejection``, instead of with
        ``distance_fn`` alone."""
        return (type(self)._compute_distances_for_rejection
                is not RejectOptionMixin._compute_distances_for_rejection)

    def predict_proba(self, X):
        """Predict class probabilities via softmin of distances.

        The distances are those of the trained model (its learned metric,
        backbone, kernel or manifold), the same that ``predict`` uses.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        proba : array of shape (n_samples, n_classes)
            Columns follow the order of ``classes_``.
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        if self._has_trained_distance():
            class_dists = stratified_min_pooling(
                self._compute_distances_for_rejection(X),
                self.prototype_labels_, self.n_classes_)
            return jax.nn.softmax(-class_dists, axis=1)
        return _predict_proba_supervised_jit(
            X, self.prototypes_, self.prototype_labels_,
            self.distance_fn, self.n_classes_
        )

    def prototype_win_ratios(self, X, y):
        """Compute how often each prototype wins on correctly classified samples.

        For each sample, find the closest prototype. A prototype "wins" when it
        is the nearest prototype and its label matches the sample label. The win
        ratio is the fraction of total samples each prototype wins on.
        "Nearest" is meant in the distance of the trained model.

        Useful for identifying "dead" prototypes that never win, which may
        be candidates for removal or reinitialization.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        win_ratios : array of shape (n_prototypes,)
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        y = self._encode_y(y)
        distances = self._compute_distances_for_rejection(X)
        nearest = jnp.argmin(distances, axis=1)
        nearest_labels = self.prototype_labels_[nearest]
        correct = (nearest_labels == y)
        n_protos = self.prototypes_.shape[0]
        wins = jnp.zeros(n_protos)
        for j in range(n_protos):
            wins = wins.at[j].set(jnp.sum((nearest == j) & correct))
        return wins / len(X)

    def _n_input_features(self):
        """Number of features of one input row. Differs from the width of
        the prototypes when they live in a latent space or are stored as
        images."""
        input_shape = getattr(self, 'input_shape', None)
        if input_shape is not None:
            return int(np.prod(input_shape))
        backbone = getattr(self, 'backbone_params_', None)
        if backbone is not None and not isinstance(backbone, dict):
            return int(np.asarray(backbone[0][0]).shape[0])
        return int(np.prod(self.prototypes_.shape[1:]))

    def export_predict(self, batch_size=1):
        """Export JIT-compiled predict function for deployment.

        Returns a jax.export.Exported object that can be serialized
        with `exported.serialize()` and later deserialized with
        `jax.export.deserialize()` for inference without the model.
        The exported function is the model's own ``predict``, with its
        learned metric, backbone, kernel or manifold.

        Parameters
        ----------
        batch_size : int
            Fixed input batch size for the exported function.

        Returns
        -------
        exported : jax.export.Exported
            Portable compiled prediction function.

        Examples
        --------
        >>> model.fit(X_train, y_train)
        >>> exported = model.export_predict(batch_size=32)
        >>> blob = exported.serialize()  # bytes
        >>> # Later, without the model:
        >>> loaded = jax.export.deserialize(blob)
        >>> preds = loaded.call(X_batch)
        """
        from jax import export as jax_export

        self._check_fitted()
        n_features = self._n_input_features()

        decoded = np.asarray(self._decode_y(np.arange(self.n_classes_)))
        if decoded.dtype.kind not in 'iufb':
            raise ValueError(
                "export_predict returns class labels as numbers; the labels "
                f"of this model are {decoded.dtype}. Fit with numeric labels "
                "to export it."
            )
        classes = jnp.asarray(decoded)

        @jit
        def predict_fn(X):
            # the model's own predict, so the exported function answers as
            # the model does; the inner call returns indices into classes_
            depth = getattr(self, '_predict_depth', 0)
            self._predict_depth = depth + 1
            try:
                encoded = self.predict(X)
            finally:
                self._predict_depth = depth
            # a model that keeps the labels as given has no indices to map
            return classes[encoded] if self._encode_labels else encoded

        input_spec = jax.ShapeDtypeStruct(
            (batch_size, n_features), jnp.float32
        )
        return jax_export.export(predict_fn)(input_spec)

    def export_onnx(self, batch_size=1, opset_version=17, path=None,
                    reject_threshold=None):
        """Export predict function to ONNX format.

        Parameters
        ----------
        batch_size : int
            Fixed input batch size. Use -1 for dynamic batch.
        opset_version : int
            ONNX opset version. Default: 17.
        path : str, optional
            If provided, save ONNX model to this file path.
        reject_threshold : float, optional
            If given, the exported model also outputs a confidence and
            labels a sample -1 when its confidence is below this value,
            as ``predict_with_rejection`` does. See
            :func:`prosemble.core.onnx_export.export_onnx`.

        Returns
        -------
        onnx.ModelProto
            The exported ONNX model.

        Raises
        ------
        NotImplementedError
            If the model's distance function is not supported.
        ValueError
            If ``reject_threshold`` is given for a model without a
            reject option in ONNX.
        """
        from prosemble.core.onnx_export import export_onnx
        return export_onnx(self, batch_size, opset_version, path,
                           reject_threshold=reject_threshold)

    def _check_fitted(self):
        if self.prototypes_ is None:
            raise NotFittedError("Model not fitted yet. Call fit() first.")

    # --- Serialization ---

    def _get_hyperparams(self):
        params = {
            'n_prototypes_per_class': self.n_prototypes_per_class,
            'max_iter': self.max_iter,
            'lr': self.lr,
            'epsilon': self.epsilon,
            'convergence_epochs': self.convergence_epochs,
            'random_seed': self.random_seed,
            'margin': self.margin,
            'mixed_precision': self.mixed_precision,
            'prototypes_initializer': self.prototypes_initializer if isinstance(
                self.prototypes_initializer, str
            ) else None,
        }
        for name in self._all_hyperparams:
            val = getattr(self, name)
            params[name] = float(val) if hasattr(val, 'item') else val
        return params

    def _get_fitted_arrays(self):
        arrays = {}
        if self.prototypes_ is not None:
            arrays['prototypes_'] = np.asarray(self.prototypes_)
        if self.prototype_labels_ is not None:
            arrays['prototype_labels_'] = np.asarray(self.prototype_labels_)
        if self.loss_history_ is not None:
            arrays['loss_history_'] = np.asarray(self.loss_history_)
        for name in self._all_fitted_array_names:
            val = getattr(self, name, None)
            if val is not None:
                arrays[name] = np.asarray(val)
        return arrays

    def _set_fitted_arrays(self, arrays):
        if 'prototypes_' in arrays:
            self.prototypes_ = jnp.asarray(arrays['prototypes_'])
        if 'prototype_labels_' in arrays:
            self.prototype_labels_ = jnp.asarray(arrays['prototype_labels_'])
        if 'loss_history_' in arrays:
            self.loss_history_ = jnp.asarray(arrays['loss_history_'])
        for name in self._all_fitted_array_names:
            if name in arrays:
                setattr(self, name, jnp.asarray(arrays[name]))

    # --- SerializationMixin hooks ---

    def _get_save_metadata(self):
        return {
            'n_iter_': self.n_iter_,
            'loss_': self.loss_,
            'n_classes_': self.n_classes_,
            'classes_': (
                np.asarray(self.classes_).tolist()
                if self.classes_ is not None else None
            ),
        }

    def _restore_metadata(self, metadata):
        self.n_iter_ = metadata.get('n_iter_')
        self.loss_ = metadata.get('loss_')
        self.n_classes_ = metadata.get('n_classes_')
        saved_classes = metadata.get('classes_')
        if saved_classes is not None:
            self.classes_ = jnp.asarray(saved_classes, dtype=jnp.int32)
        elif self.prototype_labels_ is not None:
            # File saved before classes_ was stored: prototype labels hold the
            # original class values, so recover the classes and encode them.
            self.classes_ = jnp.unique(self.prototype_labels_)
            if self._encode_labels:
                self.prototype_labels_ = jnp.searchsorted(
                    self.classes_, self.prototype_labels_
                ).astype(self.prototype_labels_.dtype)
        if self.classes_ is not None:
            self._labels_are_indices = bool(jnp.array_equal(
                self.classes_, jnp.arange(len(self.classes_))
            ))

    def _save_optimizer_state(self, arrays, metadata):
        if hasattr(self, '_opt_state') and self._opt_state is not None:
            opt_leaves = jax.tree.leaves(self._opt_state)
            for i, leaf in enumerate(opt_leaves):
                arrays[f'__opt_state_{i}__'] = np.asarray(leaf)
            metadata['opt_state_n_leaves'] = len(opt_leaves)

    def _load_optimizer_state(self, data, metadata):
        n_leaves = metadata.get('opt_state_n_leaves')
        if n_leaves is not None and n_leaves > 0:
            saved_leaves = [
                jnp.asarray(data[f'__opt_state_{i}__'])
                for i in range(n_leaves)
            ]
            # Put into the structure of the optimizer when training goes on
            # (some models wrap the optimizer during fit).
            self._saved_opt_leaves = saved_leaves
            self._opt_state = None

    # --- Callback notifications ---

    def _notify_fit_start(self, X):
        for cb in self._callbacks:
            cb.on_fit_start(self, X)

    def _notify_iteration(self, info):
        for cb in self._callbacks:
            cb.on_iteration_end(self, info)

    def _notify_fit_end(self, info):
        for cb in self._callbacks:
            cb.on_fit_end(self, info)


# --- Unsupervised Base ---

class UnsupervisedPrototypeModel(SerializationMixin, MetadataCollectorMixin, InputCheckMixin,
                                 QuantizationMixin, ABC):
    """Base class for unsupervised prototype-based topology models.

    For NeuralGas, GrowingNeuralGas, KohonenSOM.

    Parameters
    ----------
    n_prototypes : int
        Number of prototypes/nodes.
    max_iter : int
        Maximum training iterations.
    lr : float
        Initial learning rate.
    epsilon : float
        Convergence threshold.
    random_seed : int
        Random seed.
    distance_fn : callable, optional
        Distance function.
    callbacks : list, optional
        Callback objects. Each one is called with ``on_fit_start(model, X)``
        before training, ``on_iteration_end(model, info)`` after every
        epoch and ``on_fit_end(model, info)`` at the end. ``info`` holds
        ``prototypes``, ``iteration`` (counted from 0), ``loss`` (the loss
        recorded for that epoch in ``loss_history_``) and ``max_iter``.
        In a terminal or a notebook ``fit`` adds a progress bar; ``[]``
        switches it off.
        Callbacks make the model train in the Python loop.
    use_scan : bool
        If True (default), use jax.lax.scan for training (faster, JIT-compiled,
        but runs all max_iter iterations even after convergence).
        If False, use a Python for-loop with true early stopping.
        ``patience``, ``restore_best`` and callbacks always use the Python
        loop.
    patience : int, optional
        Stop when none of the last ``patience`` epochs recorded a loss below
        the lowest one before them. Default: None.
    restore_best : bool
        If True, end with the prototypes of the lowest loss in
        ``loss_history_``; that loss is kept in ``best_loss_``.
        Default: False.
    """

    def __init__(
        self,
        n_prototypes: int,
        max_iter: int = 100,
        lr: float = 0.01,
        epsilon: float = 1e-6,
        random_seed: int = 42,
        distance_fn=None,
        callbacks: list = None,
        use_scan: bool = True,
        patience: int = None,
        restore_best: bool = False,
    ):
        if n_prototypes < 1:
            raise ValueError(f"n_prototypes must be >= 1, got {n_prototypes}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if patience is not None and patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")

        self.n_prototypes = n_prototypes
        self.max_iter = max_iter
        self.lr = lr
        self.epsilon = epsilon
        self.random_seed = random_seed
        self.key = jax.random.PRNGKey(random_seed)

        if distance_fn is None:
            distance_fn = squared_euclidean_distance_matrix
        self.distance_fn = distance_fn

        self.callbacks = callbacks
        self._callbacks = list(callbacks or [])
        self.use_scan = use_scan
        self.patience = patience
        self.restore_best = restore_best

        # Fitted attributes
        self.prototypes_ = None
        self.n_iter_ = None
        self.loss_ = None
        self.loss_history_ = None
        self.best_loss_ = None

    _base_repr_fields = ('n_prototypes', 'max_iter', 'lr', 'epsilon')

    def __repr__(self) -> str:
        cls = type(self).__name__
        base = ', '.join(f'{k}={getattr(self, k)!r}' for k in self._base_repr_fields)
        extra = ', '.join(f'{k}={getattr(self, k)!r}' for k in self._all_hyperparams)
        parts = f'{base}, {extra}' if extra else base
        return f'{cls}({parts})'

    def _check_fitted(self):
        if self.prototypes_ is None:
            raise NotFittedError("Model not fitted yet. Call fit() first.")

    @abstractmethod
    def fit(self, X):
        """Fit the model to data X."""
        ...

    def _check_patience(self, objective_history, patience):
        """Check if training should stop due to lack of improvement."""
        if len(objective_history) <= patience:
            return False
        best = min(objective_history[:-patience])
        recent = objective_history[-patience:]
        return all(r >= best for r in recent)

    #: The distance of the training step, as named in the message below
    _training_distance = 'the squared Euclidean distance'

    def _check_distance_fn(self):
        """Report a ``distance_fn`` that the training does not use.

        A warning, or a ValueError with ``strict_distance=True``.
        """
        if self.distance_fn is squared_euclidean_distance_matrix:
            return
        name = getattr(self.distance_fn, '__name__', None) or repr(self.distance_fn)
        message = (
            f"{type(self).__name__} trains with {self._training_distance}; "
            f"distance_fn={name} is used only to assign samples afterwards "
            "(predict, transform and export), so a sample can go to another "
            "prototype than in training.")
        if self.strict_distance:
            raise ValueError(
                message + " Leave distance_fn out, or set strict_distance=False.")
        warnings.warn(
            message + " strict_distance=True makes this an error.",
            UserWarning, stacklevel=caller_stacklevel())

    def _get_quantizable_attrs(self) -> list[str]:
        """Return list of attr names for quantizable parameters."""
        attrs = []
        if self.prototypes_ is not None:
            attrs.append('prototypes_')
        return attrs

    def predict(self, X):
        """Assign each sample to closest prototype (BMU)."""
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return _predict_unsupervised_jit(X, self.prototypes_, self.distance_fn)

    def transform(self, X):
        """Return distance matrix to all prototypes."""
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return _transform_unsupervised_jit(X, self.prototypes_, self.distance_fn)

    def export_predict(self, batch_size=1):
        """Export JIT-compiled predict function for deployment.

        Parameters
        ----------
        batch_size : int
            Fixed input batch size.

        Returns
        -------
        exported : jax.export.Exported
        """
        from jax import export as jax_export

        self._check_fitted()
        n_features = self.prototypes_.shape[1]
        prototypes = self.prototypes_
        distance_fn = self.distance_fn

        @jit
        def predict_fn(X):
            distances = distance_fn(X, prototypes)
            return jnp.argmin(distances, axis=1)

        input_spec = jax.ShapeDtypeStruct(
            (batch_size, n_features), jnp.float32
        )
        return jax_export.export(predict_fn)(input_spec)

    def export_onnx(self, batch_size=1, opset_version=17, path=None):
        """Export predict function to ONNX format.

        Parameters
        ----------
        batch_size : int
            Fixed input batch size. Use -1 for dynamic batch.
        opset_version : int
            ONNX opset version. Default: 17.
        path : str, optional
            If provided, save ONNX model to this file path.

        Returns
        -------
        onnx.ModelProto
        """
        from prosemble.core.onnx_export import export_onnx
        return export_onnx(self, batch_size, opset_version, path)

    # --- Serialization ---

    def _get_hyperparams(self):
        params = {
            'n_prototypes': self.n_prototypes,
            'max_iter': self.max_iter,
            'lr': self.lr,
            'epsilon': self.epsilon,
            'random_seed': self.random_seed,
        }
        if getattr(self, 'strict_distance', False):
            params['strict_distance'] = True
        for name in self._all_hyperparams:
            val = getattr(self, name)
            params[name] = float(val) if hasattr(val, 'item') else val
        return params

    def _get_fitted_arrays(self):
        arrays = {}
        if self.prototypes_ is not None:
            arrays['prototypes_'] = np.asarray(self.prototypes_)
        if self.loss_history_ is not None:
            arrays['loss_history_'] = np.asarray(self.loss_history_)
        for name in self._all_fitted_array_names:
            val = getattr(self, name, None)
            if val is not None:
                arrays[name] = np.asarray(val)
        return arrays

    def _set_fitted_arrays(self, arrays):
        if 'prototypes_' in arrays:
            self.prototypes_ = jnp.asarray(arrays['prototypes_'])
        if 'loss_history_' in arrays:
            self.loss_history_ = jnp.asarray(arrays['loss_history_'])
        for name in self._all_fitted_array_names:
            if name in arrays:
                setattr(self, name, jnp.asarray(arrays[name]))

    # --- SerializationMixin hooks ---

    def _get_save_metadata(self):
        return {
            'n_iter_': self.n_iter_,
            'loss_': self.loss_,
        }

    def _restore_metadata(self, metadata):
        self.n_iter_ = metadata.get('n_iter_')
        self.loss_ = metadata.get('loss_')

    # --- Callback notifications ---

    def _notify_fit_start(self, X):
        for cb in self._callbacks:
            cb.on_fit_start(self, X)

    def _notify_iteration(self, info):
        for cb in self._callbacks:
            cb.on_iteration_end(self, info)

    def _notify_fit_end(self, info):
        for cb in self._callbacks:
            cb.on_fit_end(self, info)

    def _trace_key(self):
        """The settings a compiled training loop was built with.

        The loops read the settings while they are traced. This key goes
        with a compiled loop, so a setting changed with ``set_params``
        compiles the loop again.
        """
        return tuple(
            (name, value.item() if hasattr(value, 'item') else value)
            for name, value in sorted(self._get_hyperparams().items()))

    def _compiled_scan(self, *args):
        """Call ``_fit_scan`` as a compiled function."""
        return compiled_call(
            type(self)._fit_scan, self, report_interval(self._callbacks, self.max_iter),
            self._trace_key, args)

    @staticmethod
    def _scan_report(state, output):
        """What a compiled loop tells the progress bar after an epoch."""
        return state.loss, state.converged

    def _python_loop_needed(self):
        """True when training has to run one epoch at a time in Python.

        Callbacks, ``patience`` and ``restore_best`` act between epochs,
        which the compiled ``lax.scan`` loop does not stop at. A progress
        bar gets reports from inside that loop.
        """
        return needs_python_loop(self._callbacks) or self.patience is not None or self.restore_best

    def _build_info(self, prototypes, iteration, loss):
        """Info dict for the callbacks."""
        return {
            'prototypes': prototypes,
            'iteration': int(iteration),
            'loss': float(loss),
            'max_iter': self.max_iter,
        }

    def _notify_epoch(self, prototypes, iteration, loss):
        """Tell the callbacks that an epoch has ended."""
        if self._callbacks:
            self._notify_iteration(self._build_info(prototypes, iteration, loss))

    def _notify_end(self, prototypes, iteration, loss):
        """Tell the callbacks that training has ended."""
        if self._callbacks:
            self._notify_fit_end(self._build_info(prototypes, iteration, loss))

    def _notify_scan_end(self, final_state):
        """Tell a progress bar that a compiled training has ended."""
        end_of_scan(self, final_state.converged)
        self._notify_end(self.prototypes_, self.n_iter_ - 1, self.loss_)
