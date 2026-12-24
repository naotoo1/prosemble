"""
Neural Gas algorithm.

Topology-preserving unsupervised learning with rank-based
neighborhood adaptation and exponential decay.

References
----------
.. [1] Martinetz, T. M., Berkovich, S. G., & Schulten, K. J. (1993).
       "Neural-gas" network for vector quantization and its application
       to time-series prediction. IEEE Trans. Neural Networks.
"""

from typing import NamedTuple
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, lax

from prosemble.models.prototype_base import UnsupervisedPrototypeModel, scan_iterations
from prosemble.core.distance import squared_euclidean_distance_matrix
from prosemble.core.progress import scan_epochs


class NGState(NamedTuple):
    """State for Neural Gas lax.scan loop."""
    prototypes: jnp.ndarray
    loss: jnp.ndarray
    prev_loss: jnp.ndarray
    converged: jnp.ndarray
    iteration: jnp.ndarray


class NeuralGas(UnsupervisedPrototypeModel):
    """Neural Gas.

    Every sample :math:`x` moves every prototype towards it, by a share
    that falls with the rank of the prototype among all prototypes ordered
    by their distance to :math:`x` [1]_:

    .. math::

        w_k \\leftarrow w_k + \\varepsilon \\cdot h_\\lambda(\\text{rank}_k)
        \\cdot (x - w_k), \\qquad
        h_\\lambda(\\text{rank}) = \\exp(-\\text{rank} / \\lambda)

    Both :math:`\\varepsilon` and :math:`\\lambda` decay exponentially during training.

    Parameters
    ----------
    lr_init : float
        Initial learning rate.
    lr_final : float
        Final learning rate.
    lambda_init : float, optional
        Initial neighborhood range. Default: n_prototypes / 2.
    lambda_final : float
        Final neighborhood range.
    n_prototypes : int
        Number of prototypes/nodes.
    max_iter : int
        Maximum training iterations.
    lr : float
        Not used. The step size is set by ``lr_init`` and ``lr_final``.
    epsilon : float
        Training ends when the sum of :math:`h_\\lambda(\\text{rank}_k)\\, d(x, w_k)`
        over all samples and prototypes (the energy without its
        normalisation) changes by less than this from one epoch to the
        next.
    random_seed : int
        Random seed.
    distance_fn : callable, optional
        Distance that ``predict``, ``transform`` and the exported model
        assign samples with. Default: squared Euclidean, the distance of the
        training. The training does not use another one: its update moves
        the prototypes towards a mean, which belongs to the squared Euclidean
        distance. ``fit`` gives a warning for another function.
    callbacks : list, optional
        Callback objects. Each is called with ``on_fit_start(model, X)``,
        with ``on_iteration_end(model, info)`` after every epoch and with
        ``on_fit_end(model, info)``; ``info`` holds ``prototypes``,
        ``iteration`` (from 0), ``loss`` and ``max_iter``.
    use_scan : bool
        If True (default), use jax.lax.scan for training (faster, JIT-compiled,
        but runs all max_iter iterations even after convergence).
        If False, use a Python for-loop with true early stopping.
        ``patience``, ``restore_best`` and callbacks always use the Python
        loop.
    patience : int, optional
        Stop when none of the last ``patience`` epochs recorded an energy
        (``loss_history_``) below the lowest one before them. Default: None.
    restore_best : bool
        If True, end with the prototypes of the lowest energy in
        ``loss_history_``, the prototypes an epoch started from, and keep
        that energy in ``best_loss_``. The range :math:`\\lambda` shrinks
        during training, so this compares energies of different ranges.
        Default: False.
    update : {'online', 'batch'}
        ``'online'`` (default) is the update of the reference: every
        sample moves the prototypes once, and the step size and the
        neighbourhood range decay from their initial to their final value
        with every sample. The samples of an epoch are presented in a new
        random order, each once. ``'batch'`` takes one step per epoch
        along the mean of the weighted differences of all samples, with
        the step size and the range decaying per epoch.
    strict_distance : bool
        If True, ``fit`` raises a ValueError for a ``distance_fn`` other than
        the squared Euclidean one, instead of the warning. Default: False.

    Attributes
    ----------
    prototypes_ : array of shape (n_prototypes, n_features)
        Learned prototypes.
    loss_history_ : array
        Neural gas energy at the start of every epoch,
        :math:`\\frac{1}{2C(\\lambda)}` times the mean over the samples of
        :math:`\\sum_k h_\\lambda(\\text{rank}_k)\\, d(x, w_k)` with
        :math:`C(\\lambda) = \\sum_{k=0}^{N-1} h_\\lambda(k)` and the squared
        distance :math:`d`. The range :math:`\\lambda` shrinks during
        training, so the values of different epochs belong to different
        energies.

    References
    ----------
    .. [1] Martinetz, T. M., Berkovich, S. G., & Schulten, K. J. (1993).
           "Neural-gas" network for vector quantization and its application
           to time-series prediction. IEEE Trans. Neural Networks.
    """

    def __init__(self, n_prototypes, lr_init=0.5, lr_final=0.01,
                 lambda_init=None, lambda_final=0.01,
                 max_iter=100, lr=0.01, epsilon=1e-6, random_seed=42,
                 distance_fn=None, callbacks=None, use_scan=True,
                 patience=None, restore_best=False, update='online',
                 strict_distance=False):
        if update not in ('batch', 'online'):
            raise ValueError(
                f"update must be 'batch' or 'online', got {update!r}."
            )
        super().__init__(
            n_prototypes=n_prototypes, max_iter=max_iter, lr=lr,
            epsilon=epsilon, random_seed=random_seed, distance_fn=distance_fn,
            callbacks=callbacks, use_scan=use_scan, patience=patience,
            restore_best=restore_best,
        )
        self.strict_distance = strict_distance
        self.lr_init = lr_init
        self.lr_final = lr_final
        self.lambda_init = lambda_init  # defaults to n_prototypes/2
        self.lambda_final = lambda_final
        self.update = update

    def _distances(self, X, prototypes):
        """Squared distances that rank the prototypes, shape (n, p)."""
        return squared_euclidean_distance_matrix(X, prototypes)

    @staticmethod
    def _neighbourhood(distances, lam):
        """h(k) = exp(-k / lam), with k the rank of each prototype by distance."""
        order = jnp.argsort(distances, axis=-1)
        ranks = jnp.argsort(order, axis=-1).astype(distances.dtype)
        return jnp.exp(-ranks / lam)

    def _step_weights(self, distances, lam):
        """Share of the step towards a sample that each prototype takes."""
        return self._neighbourhood(distances, lam)

    @staticmethod
    def _energy(h, distances, lam):
        """Neural gas energy for the given squared distances.

        .. math::
            E = \\frac{1}{2 C(\\lambda)} \\frac{1}{n} \\sum_x \\sum_k
                h_\\lambda(\\text{rank}_k(x)) \\, d(x, w_k),
            \\qquad C(\\lambda) = \\sum_{k=0}^{N-1} h_\\lambda(k)

        with the mean over the samples in place of the integral over the
        data density.
        """
        n_prototypes = distances.shape[-1]
        normaliser = jnp.sum(jnp.exp(-jnp.arange(n_prototypes) / lam))
        return jnp.mean(jnp.sum(h * distances, axis=-1)) / (2.0 * normaliser)

    def _schedule(self, frac, lambda_init):
        lr_t = self.lr_init * (self.lr_final / self.lr_init) ** frac
        lam_t = lambda_init * (self.lambda_final / lambda_init) ** frac
        return lr_t, lam_t

    def _online_epoch(self, prototypes, X, order, first_step, total_steps,
                      lambda_init):
        """One pass over the data, one prototype update per sample."""
        def adapt(carry, index):
            prototypes, step = carry
            frac = step / jnp.maximum(total_steps - 1, 1)
            lr_t, lam_t = self._schedule(frac, lambda_init)
            x = X[index]
            distances = self._distances(x[None, :], prototypes)[0]
            weights = self._step_weights(distances, lam_t)
            prototypes = prototypes + lr_t * weights[:, None] * (x[None, :] - prototypes)
            return (prototypes, step + 1), None

        (prototypes, _), _ = lax.scan(adapt, (prototypes, first_step), order)
        return prototypes

    def _epoch(self, prototypes, X, t, key, lambda_init):
        """One epoch from ``prototypes``.

        Returns the new prototypes, the energy of the prototypes the epoch
        started from, and the same sum without its normalisation, which
        the stopping test compares.
        """
        n_samples = X.shape[0]
        total_steps = self.max_iter * n_samples
        online = self.update == 'online'
        if online:
            # step size and range decay with every sample presented
            frac = t * n_samples / max(total_steps - 1, 1)
        else:
            frac = t / max(self.max_iter - 1, 1)
        lr_t, lam_t = self._schedule(frac, lambda_init)

        distances = self._distances(X, prototypes)
        h = self._neighbourhood(distances, lam_t)
        energy = self._energy(h, distances, lam_t)
        total = jnp.sum(h * distances)

        if online:
            order = jax.random.permutation(key, n_samples)
            new_prototypes = self._online_epoch(
                prototypes, X, order, t * n_samples, total_steps, lambda_init)
        else:
            diffs = X[:, None, :] - prototypes[None, :, :]
            weights = self._step_weights(distances, lam_t)
            new_prototypes = prototypes + lr_t * jnp.mean(
                weights[:, :, None] * diffs, axis=0)
        return new_prototypes, energy, total

    def _ng_step(self, state, X, lambda_init, key):
        """One epoch of the ``lax.scan`` loop."""
        new_prototypes, energy, total = self._epoch(
            state.prototypes, X, state.iteration, key, lambda_init)

        # Convergence, on the sum without its normalisation
        has_converged = state.converged | (
            jnp.abs(total - state.prev_loss) < self.epsilon
        )
        frozen_prototypes = jnp.where(
            state.converged, state.prototypes, new_prototypes)
        frozen_energy = jnp.where(state.converged, state.loss, energy)
        frozen_total = jnp.where(state.converged, state.prev_loss, total)

        new_state = NGState(
            prototypes=frozen_prototypes,
            loss=frozen_energy,
            prev_loss=frozen_total,
            converged=has_converged,
            iteration=state.iteration + 1,
        )
        return new_state, (frozen_energy, frozen_total)

    @partial(jit, static_argnums=(0, 1))
    def _fit_scan(self, trace_key, X, prototypes, lambda_init, keys):
        """Scan-based training loop."""
        initial_state = NGState(
            prototypes=prototypes,
            loss=jnp.array(float('inf')),
            prev_loss=jnp.array(float('inf')),
            converged=jnp.array(False),
            iteration=jnp.array(0),
        )

        def scan_fn(state, key):
            return self._ng_step(state, X, lambda_init, key)

        final_state, (loss_history, totals) = scan_epochs(
            self, scan_fn, initial_state, keys, report=self._scan_report)
        return final_state, loss_history, totals

    def fit(self, X):
        """Fit Neural Gas."""
        self._check_distance_fn()
        X = jnp.asarray(X, dtype=jnp.float32)
        n_samples = X.shape[0]

        key = self.key
        indices = jax.random.choice(key, n_samples, (self.n_prototypes,), replace=False)
        prototypes = X[indices]
        # one key per epoch for the order of the samples
        keys = jax.random.split(jax.random.fold_in(key, 1), self.max_iter)

        lambda_init_val = self.lambda_init if self.lambda_init else self.n_prototypes / 2.0

        if self.use_scan and not self._python_loop_needed():
            return self._fit_with_scan(X, prototypes, lambda_init_val, keys)
        else:
            return self._fit_with_python_loop(X, prototypes, lambda_init_val, keys)

    def _fit_with_scan(self, X, prototypes, lambda_init_val, keys):
        """lax.scan training: JIT-compiled, runs all max_iter iterations."""
        lambda_init = jnp.array(lambda_init_val, dtype=jnp.float32)
        self._notify_fit_start(X)
        final_state, loss_history, totals = self._fit_scan(
            self._trace_key(), X, prototypes, lambda_init, keys)

        n_iter = scan_iterations(totals, self.max_iter, self.epsilon)

        self.prototypes_ = final_state.prototypes
        self.n_iter_ = int(n_iter)
        self.loss_ = float(final_state.loss)
        self.loss_history_ = loss_history
        self._notify_scan_end(final_state)
        return self

    def _fit_with_python_loop(self, X, prototypes, lambda_init_val, keys):
        """Python for-loop training: true early stopping, no wasted compute."""
        lambda_init = jnp.array(lambda_init_val, dtype=jnp.float32)
        # a new function in every fit: the settings are read when it is traced
        epoch = jax.jit(lambda *args: self._epoch(*args))
        loss_history = []
        # the stopping test keeps the scale it always had: the sum over all
        # samples, without the normalisation of the recorded energy
        totals = []
        best_loss = None
        best_prototypes = None
        self._notify_fit_start(X)

        for t in range(self.max_iter):
            start = prototypes
            prototypes, energy, total = epoch(
                prototypes, X, jnp.asarray(t), keys[t], lambda_init)
            loss_history.append(float(energy))
            totals.append(float(total))

            # the energy of an epoch is that of the prototypes it started from
            if self.restore_best and (best_loss is None or loss_history[-1] < best_loss):
                best_loss = loss_history[-1]
                best_prototypes = start

            self._notify_epoch(prototypes, t, loss_history[-1])

            if t > 0 and abs(totals[-1] - totals[-2]) < self.epsilon:
                break
            if self.patience is not None and self._check_patience(loss_history, self.patience):
                break

        if self.restore_best and best_prototypes is not None:
            prototypes = best_prototypes
            self.best_loss_ = best_loss

        self.prototypes_ = prototypes
        self.n_iter_ = t + 1
        self.loss_ = loss_history[-1]
        self.loss_history_ = jnp.array(loss_history)
        self._notify_end(
            prototypes, t,
            best_loss if best_prototypes is not None else loss_history[-1])
        return self

    def _get_hyperparams(self):
        hp = super()._get_hyperparams()
        hp.update({
            'lr_init': self.lr_init,
            'lr_final': self.lr_final,
            'lambda_final': self.lambda_final,
            'update': self.update,
        })
        if self.lambda_init is not None:
            hp['lambda_init'] = self.lambda_init
        return hp
