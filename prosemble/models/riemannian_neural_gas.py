"""
Riemannian Neural Gas (RNG).

Generalizes the Neural Gas algorithm to Riemannian manifolds by
replacing Euclidean distance with geodesic distance and using
exponential/logarithmic maps for prototype updates:

.. math::

    w_i^{\\text{new}} \\leftarrow \\text{Exp}_{w_i}\\bigl(\\varepsilon \\cdot h_\\lambda(k_i(x, W)) \\cdot \\text{Log}_{w_i}(x)\\bigr)

where :math:`\\text{Exp}` and :math:`\\text{Log}` are the Riemannian exponential and
logarithmic maps, and :math:`h_\\lambda(k) = \\exp(-k/\\lambda)` is the rank-based
neighborhood function.

The algorithm learns prototypes that lie on the manifold, respecting
its intrinsic geometry and curvature. After training, the prototypes
are connected to a graph: two of them are neighbours when they are the
closest and the second closest prototype of some sample [3]_.

References
----------
.. [1] Schwarz, L., Psenickova, M., Villmann, T., & Rohrbein, F. (2026).
       Topology-Preserving Prototype Learning on Riemannian Manifolds.
       ESANN 2026.
.. [2] Martinetz, T., Berkovich, S., & Schulten, K. (1993).
       Neural-gas network for vector quantization. IEEE Trans. NN.
.. [3] Martinetz, T., & Schulten, K. (1994). Topology representing
       networks. Neural Networks, 7(3), 507-522.
"""

import jax
import jax.numpy as jnp
import numpy as np

from prosemble.models.prototype_base import UnsupervisedPrototypeModel
from prosemble.core.protocols import Manifold


class RiemannianNeuralGas(UnsupervisedPrototypeModel):
    """Riemannian Neural Gas.

    Learns prototypes on a Riemannian manifold using geodesic distances
    and exponential/logarithmic maps for updates.

    Parameters
    ----------
    manifold : Manifold
        Manifold instance (SO, SPD, Grassmannian or HyperbolicPoincare
        from ``prosemble.core.manifolds``). Must satisfy the
        :class:`~prosemble.core.protocols.Manifold` protocol.
    n_prototypes : int
        Number of prototypes/nodes.
    lr_init : float
        Initial learning rate. Default: 0.3.
    lr_final : float
        Final learning rate. Default: 0.01.
    lambda_init : float, optional
        Initial neighborhood range. Default: n_prototypes / 2.
    lambda_final : float
        Final neighborhood range. Default: 0.01.
    tau : float
        Safety factor for injectivity radius bound. Default: 0.9.
    max_iter : int
        Maximum training iterations.
    lr : float
        Not used. The step size is set by ``lr_init`` and ``lr_final``.
    epsilon : float
        Training ends when the sum of :math:`h_\\lambda(k_i)\\, d^2(x, w_i)`
        over all samples and prototypes (the energy without its
        normalisation) changes by less than this from one epoch to the
        next.
    random_seed : int
        Random seed.
    distance_fn : callable, optional
        Distance function.
    callbacks : list, optional
        Callback objects. Each is called with ``on_fit_start(model, X)``,
        with ``on_iteration_end(model, info)`` after every epoch and with
        ``on_fit_end(model, info)``; ``info`` holds ``prototypes``,
        ``iteration`` (from 0), ``loss`` and ``max_iter``.
    patience : int, optional
        Stop when none of the last ``patience`` epochs recorded an energy
        (``loss_history_``) below the lowest one before them. Default: None.
    restore_best : bool
        If True, end with the prototypes of the lowest energy in
        ``loss_history_``, the prototypes the epoch started from, and keep
        that energy in ``best_loss_``. The range :math:`\\lambda` shrinks
        during training, so this compares energies of different ranges.
        Default: False.
    update : {'online', 'batch'}
        ``'online'`` (default) is the update of the reference: every
        sample moves the prototypes once, and the step size and the
        neighbourhood range decay from their initial to their final value
        with every sample. The samples of an epoch are presented in a new
        random order, each once. ``'batch'`` takes one step per epoch
        along the mean of the weighted tangent vectors of all samples,
        with the step size and the range decaying per epoch.

    Attributes
    ----------
    prototypes_ : array of shape ``(n_prototypes, *point_shape)``
        Prototypes on the manifold.
    adjacency_ : boolean array of shape (n_prototypes, n_prototypes)
        Neighbourhood graph of the prototypes for the training data, see
        :meth:`topology`.
    loss_history_ : array
        Neural gas energy at the start of every epoch,
        :math:`\\frac{1}{2C(\\lambda)}` times the mean over the samples of
        :math:`\\sum_i h_\\lambda(k_i)\\, d^2(x, w_i)` with
        :math:`C(\\lambda) = \\sum_{k=0}^{N-1} h_\\lambda(k)`. The range
        :math:`\\lambda` shrinks during training, so the values of
        different epochs belong to different energies.
    """

    def __init__(self, manifold: Manifold, n_prototypes, lr_init=0.3, lr_final=0.01,
                 lambda_init=None, lambda_final=0.01,
                 tau=0.9, max_iter=100, lr=0.01, epsilon=1e-6,
                 random_seed=42, distance_fn=None, callbacks=None,
                 patience=None, restore_best=False, update='online'):
        if update not in ('batch', 'online'):
            raise ValueError(
                f"update must be 'batch' or 'online', got {update!r}."
            )
        super().__init__(
            n_prototypes=n_prototypes, max_iter=max_iter, lr=lr,
            epsilon=epsilon, random_seed=random_seed, distance_fn=distance_fn,
            callbacks=callbacks, use_scan=False, patience=patience,
            restore_best=restore_best,
        )
        self.manifold = manifold
        self.lr_init = lr_init
        self.lr_final = lr_final
        self.lambda_init = lambda_init
        self.lambda_final = lambda_final
        self.tau = tau
        self.update = update
        self.adjacency_ = None

    def _compute_distance_matrix(self, X, prototypes):
        """Compute pairwise geodesic distance matrix.

        Parameters
        ----------
        X : array of shape (n_samples, *point_shape)
        prototypes : array of shape (n_prototypes, *point_shape)

        Returns
        -------
        distances : array of shape (n_samples, n_prototypes)
        """
        def dist_one(x, w):
            return self.manifold.distance_squared(x, w)

        # vmap over prototypes, then over samples
        dist_to_all = jax.vmap(dist_one, in_axes=(None, 0))
        dist_matrix = jax.vmap(dist_to_all, in_axes=(0, None))
        return dist_matrix(X, prototypes)

    def _compute_updates(self, X, prototypes, h):
        """Compute rank-weighted tangent vectors for each prototype.

        Parameters
        ----------
        X : array of shape (n_samples, *point_shape)
        prototypes : array of shape (n_prototypes, *point_shape)
        h : array of shape (n_samples, n_prototypes) — cooperation weights

        Returns
        -------
        tangent_updates : array of shape (n_prototypes, *point_shape)
        """
        def log_one(w, x):
            return self.manifold.log_map(w, x)

        # For each prototype, compute log maps from all data points
        def update_one_proto(w, h_col):
            # log_map(w, x_i) for all x_i: (n_samples, *point_shape)
            tangents = jax.vmap(log_one, in_axes=(None, 0))(w, X)
            # Weighted mean of tangent vectors (points may be vectors or
            # matrices, so the weights are given as many axes as needed)
            weighted = h_col.reshape((-1,) + (1,) * (tangents.ndim - 1)) * tangents
            return jnp.mean(weighted, axis=0)

        # vmap over prototypes
        return jax.vmap(update_one_proto)(prototypes, h.T)

    def _apply_updates(self, prototypes, tangent_updates, lr):
        """Apply exponential map to move prototypes along tangent vectors.

        Includes safety bound to stay within injectivity radius (Eq. 7).

        Parameters
        ----------
        prototypes : array of shape (n_prototypes, *point_shape)
        tangent_updates : array of shape (n_prototypes, *point_shape)
        lr : float

        Returns
        -------
        new_prototypes : array of shape (n_prototypes, *point_shape)
        """
        def step_one(w, v):
            scaled_v = lr * v

            # Safety bound (Eq. 7): clip to injectivity radius, with the
            # length of the step measured in the metric of the manifold
            inj = self.manifold.injectivity_radius(w)
            v_norm = self.manifold.tangent_norm(w, scaled_v)
            scale = jnp.where(
                v_norm > self.tau * inj,
                self.tau * inj / (v_norm + 1e-10),
                1.0
            )
            safe_v = scaled_v * scale

            # Exponential map: move on manifold
            w_new = self.manifold.exp_map(w, safe_v)
            # Project to ensure manifold membership
            return self.manifold.project(w_new)

        return jax.vmap(step_one)(prototypes, tangent_updates)

    @staticmethod
    def _neighbourhood(distances, lam):
        """h(k) = exp(-k / lam), with k the rank of each prototype by distance."""
        order = jnp.argsort(distances, axis=-1)
        ranks = jnp.argsort(order, axis=-1).astype(distances.dtype)
        return jnp.exp(-ranks / lam)

    @staticmethod
    def _energy(h, distances, lam):
        """Neural gas energy for the given squared distances.

        .. math::
            E = \\frac{1}{2 C(\\lambda)} \\frac{1}{n} \\sum_x \\sum_i
                h_\\lambda(k_i(x)) \\, d^2(x, w_i),
            \\qquad C(\\lambda) = \\sum_{k=0}^{N-1} h_\\lambda(k)

        with the mean over the samples in place of the integral over the
        data density.
        """
        n_prototypes = distances.shape[-1]
        normaliser = jnp.sum(jnp.exp(-jnp.arange(n_prototypes) / lam))
        return jnp.mean(jnp.sum(h * distances, axis=-1)) / (2.0 * normaliser)

    def _online_epoch(self, prototypes, X, order, first_step, total_steps,
                      lambda_init):
        """One pass over the data, one prototype update per sample."""
        def adapt(carry, index):
            prototypes, step = carry
            frac = step / jnp.maximum(total_steps - 1, 1)
            lr_t = self.lr_init * (self.lr_final / self.lr_init) ** frac
            lam_t = lambda_init * (self.lambda_final / lambda_init) ** frac
            x = X[index]
            distances = jax.vmap(
                lambda w: self.manifold.distance_squared(x, w))(prototypes)
            h = self._neighbourhood(distances, lam_t)
            tangents = jax.vmap(
                lambda w: self.manifold.log_map(w, x))(prototypes)
            tangents = h.reshape((-1,) + (1,) * (tangents.ndim - 1)) * tangents
            prototypes = self._apply_updates(prototypes, tangents, lr_t)
            return (prototypes, step + 1), None

        (prototypes, _), _ = jax.lax.scan(
            adapt, (prototypes, first_step), order)
        return prototypes

    def fit(self, X):
        """Fit Riemannian Neural Gas.

        Parameters
        ----------
        X : array of shape ``(n_samples, *point_shape)``
            Data points on the manifold.

        Returns
        -------
        self
        """
        X = jnp.asarray(X, dtype=jnp.float32)
        n_samples = X.shape[0]

        # Initialize prototypes from data
        key = self.key
        indices = jax.random.choice(key, n_samples,
                                    (self.n_prototypes,), replace=False)
        prototypes = X[indices]

        lambda_init_val = (self.lambda_init if self.lambda_init
                           else self.n_prototypes / 2.0)
        online = self.update == 'online'
        total_steps = self.max_iter * n_samples
        online_epoch = jax.jit(self._online_epoch) if online else None

        loss_history = []
        # the stopping test keeps the scale it always had: the sum over all
        # samples, without the normalisation of the recorded energy
        unnormalised = []
        best_loss = None
        best_prototypes = None
        self._notify_fit_start(X)

        for t in range(self.max_iter):
            if online:
                # step size and range decay with every sample presented
                frac = t * n_samples / max(total_steps - 1, 1)
            else:
                frac = t / max(self.max_iter - 1, 1)
            lr_t = self.lr_init * (self.lr_final / self.lr_init) ** frac
            lam_t = lambda_init_val * (self.lambda_final / lambda_init_val) ** frac

            # Squared geodesic distances: (n_samples, n_prototypes)
            distances = self._compute_distance_matrix(X, prototypes)
            h = self._neighbourhood(distances, lam_t)

            # Energy of the prototypes this epoch starts from
            loss_history.append(float(self._energy(h, distances, lam_t)))
            unnormalised.append(float(jnp.sum(h * distances)))
            if self.restore_best and (best_loss is None or loss_history[-1] < best_loss):
                best_loss = loss_history[-1]
                best_prototypes = prototypes

            if online:
                key, subkey = jax.random.split(key)
                order = jax.random.permutation(subkey, n_samples)
                prototypes = online_epoch(
                    prototypes, X, order, jnp.asarray(t * n_samples),
                    total_steps, lambda_init_val)
            else:
                tangent_updates = self._compute_updates(X, prototypes, h)
                prototypes = self._apply_updates(
                    prototypes, tangent_updates, lr_t)

            self._notify_epoch(prototypes, t, loss_history[-1])

            # Convergence check
            if t > 0 and abs(unnormalised[-1] - unnormalised[-2]) < self.epsilon:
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
        self.adjacency_ = self.topology(X)
        self._notify_end(
            prototypes, t,
            best_loss if best_prototypes is not None else loss_history[-1])
        return self

    def topology(self, X):
        """Neighbourhood graph of the prototypes for the data ``X``.

        Two prototypes are connected when, for at least one sample, they
        are the closest and the second closest prototype in geodesic
        distance. This is the rule of the topology representing network,
        applied to the trained prototypes: their cells then share a
        border inside the data.

        Parameters
        ----------
        X : array of shape ``(n_samples, *point_shape)``

        Returns
        -------
        adjacency : boolean array of shape (n_prototypes, n_prototypes)
            Symmetric, with ``False`` on the diagonal.
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        adjacency = np.zeros((self.n_prototypes, self.n_prototypes), dtype=bool)
        if self.n_prototypes > 1:
            distances = self._compute_distance_matrix(X, self.prototypes_)
            order = np.asarray(jnp.argsort(distances, axis=1))
            adjacency[order[:, 0], order[:, 1]] = True
            adjacency[order[:, 1], order[:, 0]] = True
        return jnp.asarray(adjacency)

    def predict(self, X):
        """Assign each point to the nearest prototype (BMU).

        Parameters
        ----------
        X : array of shape ``(n_samples, *point_shape)``

        Returns
        -------
        labels : array of shape (n_samples,)
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        distances = self._compute_distance_matrix(X, self.prototypes_)
        return jnp.argmin(distances, axis=1)

    def export_predict(self, batch_size=1):
        """Export the JIT-compiled :meth:`predict` for deployment.

        The exported function takes points of the shape of the prototypes,
        ``(batch_size, *point_shape)``, and assigns each to the prototype
        of the smallest geodesic distance, as :meth:`predict` does.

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
        prototypes = self.prototypes_

        @jax.jit
        def predict_fn(X):
            return jnp.argmin(self._compute_distance_matrix(X, prototypes), axis=1)

        input_spec = jax.ShapeDtypeStruct(
            (batch_size,) + tuple(prototypes.shape[1:]), jnp.float32)
        return jax_export.export(predict_fn)(input_spec)

    def transform(self, X):
        """Compute geodesic distance matrix to all prototypes.

        Parameters
        ----------
        X : array of shape ``(n_samples, *point_shape)``

        Returns
        -------
        distances : array of shape (n_samples, n_prototypes)
            Geodesic distances (not squared).
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return jnp.sqrt(self._compute_distance_matrix(X, self.prototypes_))

    def _get_hyperparams(self):
        hp = super()._get_hyperparams()
        hp.update({
            'lr_init': self.lr_init,
            'lr_final': self.lr_final,
            'lambda_final': self.lambda_final,
            'tau': self.tau,
            'update': self.update,
        })
        if self.lambda_init is not None:
            hp['lambda_init'] = self.lambda_init
        # Store manifold type and params for reconstruction
        manifold = self.manifold
        hp['manifold_type'] = type(manifold).__name__
        if hasattr(manifold, 'n'):
            hp['manifold_n'] = manifold.n
        if hasattr(manifold, 'k'):
            hp['manifold_k'] = manifold.k
        if hasattr(manifold, 'd'):
            hp['manifold_d'] = manifold.d
        return hp

    def _get_fitted_arrays(self):
        arrays = {}
        if self.prototypes_ is not None:
            arrays['prototypes_'] = np.asarray(self.prototypes_)
        if self.loss_history_ is not None:
            arrays['loss_history_'] = np.asarray(self.loss_history_)
        if self.adjacency_ is not None:
            arrays['adjacency_'] = np.asarray(self.adjacency_)
        return arrays

    def _set_fitted_arrays(self, arrays):
        if 'prototypes_' in arrays:
            self.prototypes_ = jnp.asarray(arrays['prototypes_'])
        if 'loss_history_' in arrays:
            self.loss_history_ = jnp.asarray(arrays['loss_history_'])
        if 'adjacency_' in arrays:
            self.adjacency_ = jnp.asarray(arrays['adjacency_'], dtype=bool)

    @classmethod
    def _reconstruct_manifold(cls, hp):
        """Reconstruct manifold from saved hyperparameters."""
        from prosemble.core.manifolds import SO, SPD, Grassmannian, HyperbolicPoincare
        mtype = hp.get('manifold_type', '')
        if mtype == 'SO':
            return SO(int(hp['manifold_n']))
        elif mtype == 'SPD':
            return SPD(int(hp['manifold_n']))
        elif mtype == 'Grassmannian':
            return Grassmannian(int(hp['manifold_n']), int(hp['manifold_k']))
        elif mtype == 'HyperbolicPoincare':
            return HyperbolicPoincare(int(hp['manifold_d']))
        else:
            raise ValueError(f"Unknown manifold type: {mtype}")

    @classmethod
    def _pre_load_construct(cls, hyperparams, metadata):
        manifold = cls._reconstruct_manifold(hyperparams)
        hyperparams.pop('manifold_type', None)
        hyperparams.pop('manifold_n', None)
        hyperparams.pop('manifold_k', None)
        hyperparams.pop('manifold_d', None)
        hyperparams['manifold'] = manifold
        return hyperparams
