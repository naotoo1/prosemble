"""
JAX implementation of Basic Graded Possibilistic Clustering (BGPC)

This is a GPU-accelerated implementation using JAX.
"""

# Author: Nana Abeka Otoo <abekaotoo@gmail.com>
# License: MIT

import warnings
from typing import NamedTuple, Self

import chex
import jax
import jax.numpy as jnp
from jax import lax

from prosemble.core.input_checks import InputCheckMixin
from prosemble.core.quantization import MetadataCollectorMixin
from prosemble.models.base import compiled_per_settings, warn_coincident_centroids


def _squared_distances(X, centroids):
    """From the differences: beta is small, so the rounding of
    ``|x|^2 + |y|^2 - 2 x.y`` would show for data far from the origin."""
    return jnp.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)


class BGPCState(NamedTuple):
    """State for BGPC optimization loop"""
    centroids: chex.Array
    U: chex.Array
    V: chex.Array
    iteration: int
    converged: bool
    alpha: float
    beta: float


class BGPC(MetadataCollectorMixin, InputCheckMixin):
    """
    Basic Graded Possibilistic Clustering (BGPC) with JAX

    The memberships lie between those of probabilistic clustering, which sum
    to one over the clusters, and those of possibilistic clustering, which
    are free. The possibility level :math:`\\alpha \\in (0, 1]` sets where:
    :math:`\\alpha = 1` is the probabilistic (maximum entropy) model, and
    :math:`\\alpha \\to 0` approaches the possibilistic one.

    Each iteration :math:`t = 1, \\dots, T` (``max_iter``):

    1. Width :math:`\\beta = \\beta_i (\\beta_f / \\beta_i)^{t/T}`
    2. Free memberships :math:`v_{jk} = \\exp(-\\|x_k - y_j\\|^2 / \\beta)`
    3. Memberships :math:`u_{jk} = v_{jk} / Z_k` with

       .. math::

           Z_k = \\begin{cases}
               \\left(\\sum_j v_{jk}^{1/\\alpha}\\right)^{\\alpha}
                   & \\text{if } \\sum_j v_{jk}^{1/\\alpha} > 1 \\\\
               \\left(\\sum_j v_{jk}^{\\alpha}\\right)^{1/\\alpha}
                   & \\text{if } \\sum_j v_{jk}^{\\alpha} < 1 \\\\
               1 & \\text{otherwise}
           \\end{cases}

    4. Centroids :math:`y_j = \\sum_k u_{jk} x_k / \\sum_k u_{jk}`

    The training stops once the centroids move by no more than ``tol``.

    By default this is the basic algorithm of Masulli and Rovetta (2006),
    with a fixed :math:`\\alpha`, their normalisation and their exponential
    schedule of :math:`\\beta`. They leave the stopping rule open; ``tol`` is
    the one used here. The squared Euclidean distance is the one of
    Abdullatif et al. (2017).

    The default values are taken from experiments in the two papers:
    ``beta_init=0.1`` and ``beta_final=0.005`` from 2006, on data in the unit
    square and with a linear decay, and ``alpha_init=0.7`` from 2017, with
    another normalisation.

    Two options change the basic algorithm:

    * ``alpha_final`` lets :math:`\\alpha` move linearly,
      :math:`\\alpha = \\alpha_i + (\\alpha_f - \\alpha_i)\\, t/T`. The 2006
      paper describes this as a variation that starts at
      :math:`\\alpha_i = 1`, for example ``alpha_init=1.0, alpha_final=0.7``.
    * ``full_schedule=True`` runs all iterations, so that the schedules
      always reach their final values. This is an option of this library.

    Notes
    -----
    :math:`\\beta` is compared with squared distances, so it depends on the
    scale of the data. The defaults are meant for features scaled to [0, 1].

    A sample between two clusters gets lower memberships in both as
    :math:`\\alpha` falls. A sample far from every cluster can still have a
    membership close to 1 in the nearest one, so the memberships do not
    detect outliers.

    References
    ----------
    Masulli, F., & Rovetta, S. (2006). Soft transition from probabilistic to
    possibilistic fuzzy clustering. IEEE Transactions on Fuzzy Systems,
    14(4), 516-527.

    Abdullatif, A., Masulli, F., Rovetta, S., & Cabri, A. (2017). Graded
    possibilistic clustering of non-stationary data streams. WILF 2016,
    LNAI 10147, 139-150.

    Parameters
    ----------
    n_clusters : int
        Number of clusters
    max_iter : int, default=100
        Largest number of iterations, over which the schedules run
    tol : float, default=1e-4
        Training stops once the centroids move by no more than this. The
        schedules may then not have reached their final values; ``alpha_``
        and ``beta_`` hold the values reached.
    alpha_init : float, default=0.7
        Possibility level, in (0, 1]; with ``alpha_final`` the one at the start
    beta_init : float, default=0.1
        Width of the free memberships at the start, in squared distances
    beta_final : float, default=0.005
        Width of the free memberships after ``max_iter`` iterations. Not above
        ``beta_init``: with a growing width the centroids run together (a warning is given).
    init : str, default='fcm'
        Initialization method: 'random', 'fcm', or 'kmeans++'
    random_state : int, optional
        Random seed for reproducibility
    alpha_final : float, optional
        Possibility level after ``max_iter`` iterations, in (0, 1]. Default:
        None, :math:`\\alpha` stays at ``alpha_init``.
    full_schedule : bool, default=False
        Run all ``max_iter`` iterations, whatever ``tol`` is

    Attributes
    ----------
    centroids_ : array of shape (n_clusters, n_features)
        Cluster centroids
    U_ : array of shape (n_samples, n_clusters)
        Memberships of the last iteration
    V_ : array of shape (n_samples, n_clusters)
        Free memberships of the last iteration
    alpha_ : float
        Possibility level of the last iteration, used by ``predict_proba``
    beta_ : float
        Width of the last iteration, used by ``predict_proba``
    n_iter_ : int
        Number of iterations run
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 100,
        tol: float = 1e-4,
        alpha_init: float = 0.7,
        beta_init: float = 0.1,
        beta_final: float = 0.005,
        init: str = 'fcm',
        random_state: int | None = None,
        alpha_final: float | None = None,
        full_schedule: bool = False,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_init = alpha_init
        self.beta_init = beta_init
        self.beta_final = beta_final
        self.init = init
        self.random_state = random_state
        self.alpha_final = alpha_final
        self.full_schedule = full_schedule
        self._check_schedules()

        # Fitted attributes
        self.centroids_ = None
        self.U_ = None
        self.V_ = None
        self.n_iter_ = 0
        self.alpha_ = None
        self.beta_ = None

    def _settings_key(self):
        """The settings that the compiled methods read, see
        :func:`~prosemble.models.base.compiled_per_settings`."""
        return (self.n_clusters, self.max_iter, self.tol, self.alpha_init,
                self.beta_init, self.beta_final, self.alpha_final,
                self.full_schedule)

    def _check_schedules(self):
        """Refuse schedules for which the memberships are not defined."""
        for name in ('alpha_init', 'alpha_final'):
            value = getattr(self, name)
            if name == 'alpha_final' and value is None:
                continue
            if not 0 < value <= 1:
                raise ValueError(
                    f"{name} must be above 0 and at most 1, got {value}. "
                    "1 is probabilistic, values close to 0 are possibilistic.")
        for name in ('beta_init', 'beta_final'):
            if not 0 < getattr(self, name) < float('inf'):
                raise ValueError(
                    f"{name} must be a positive number, got {getattr(self, name)}")
        if self.beta_final > self.beta_init:
            warnings.warn(
                f"beta_final={self.beta_final} is above beta_init={self.beta_init}. "
                "The width should fall during training; when it grows the "
                "centroids run together.", UserWarning, stacklevel=3)

    def _schedules(self, iteration):
        """The values of alpha and beta in iteration 1, ..., ``max_iter``."""
        ratio = iteration / self.max_iter
        alpha_final = self.alpha_init if self.alpha_final is None else self.alpha_final
        alpha = self.alpha_init + (alpha_final - self.alpha_init) * ratio
        beta = self.beta_init * jnp.power(self.beta_final / self.beta_init, ratio)
        return alpha, beta

    @staticmethod
    def _log_memberships(X, centroids, alpha, beta):
        """Logarithms of the free memberships and of the memberships.

        In logarithms, as the free memberships of a sample far from all
        centroids round to zero.
        """
        log_v = -_squared_distances(X, centroids) / beta
        log_upper = jax.nn.logsumexp(log_v / alpha, axis=1, keepdims=True)
        log_lower = jax.nn.logsumexp(log_v * alpha, axis=1, keepdims=True)
        log_z = jnp.where(
            log_upper > 0, alpha * log_upper,
            jnp.where(log_lower < 0, log_lower / alpha, 0.0))
        return log_v, log_v - log_z

    @staticmethod
    def _compute_centroids(X, log_u):
        """Mean of the samples, weighted with the memberships.

        The weights of a cluster are divided by the largest one, which
        cancels in the mean and keeps the sum away from zero.
        """
        weights = jnp.exp(log_u - jnp.max(log_u, axis=0, keepdims=True))
        return (weights.T @ X) / jnp.sum(weights, axis=0)[:, None]

    @compiled_per_settings
    def _initialize_centroids_random(self, X: chex.Array, key: chex.PRNGKey) -> chex.Array:
        """Random initialization"""
        n_samples = X.shape[0]
        indices = jax.random.choice(key, n_samples, shape=(self.n_clusters,), replace=False)
        return X[indices]

    def _initialize_centroids_kmeanspp(self, X: chex.Array, key: chex.PRNGKey) -> chex.Array:
        """K-means++ initialization"""
        from prosemble.core.initializers import kmeans_plusplus_centroids
        return kmeans_plusplus_centroids(X, self.n_clusters, key)

    def _initialize_centroids_fcm(self, X: chex.Array) -> chex.Array:
        """Initialize using FCM (requires importing FCM)"""
        from .fcm import FCM

        random_seed = self.random_state if self.random_state is not None else 42
        fcm = FCM(
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            random_seed=random_seed
        )
        fcm.fit(X)
        return fcm.centroids_

    def _initialize_centroids(self, X: chex.Array, key: chex.PRNGKey) -> chex.Array:
        """Initialize centroids based on init method"""
        if self.init == 'random':
            return self._initialize_centroids_random(X, key)
        elif self.init == 'kmeans++':
            return self._initialize_centroids_kmeanspp(X, key)
        elif self.init == 'fcm':
            return self._initialize_centroids_fcm(X)
        else:
            raise ValueError(f"Unknown init method: {self.init}")

    @compiled_per_settings
    def _check_convergence(self, centroids_old: chex.Array, centroids_new: chex.Array) -> bool:
        """Check if centroids have converged"""
        diff = jnp.linalg.norm(centroids_new - centroids_old)
        return diff <= self.tol

    @compiled_per_settings
    def _iteration_step(self, state: BGPCState, X: chex.Array) -> BGPCState:
        """Single iteration of BGPC"""
        iteration = state.iteration + 1
        alpha, beta = self._schedules(iteration)
        log_v, log_u = self._log_memberships(X, state.centroids, alpha, beta)
        centroids_new = self._compute_centroids(X, log_u)

        converged = jnp.logical_and(
            not self.full_schedule,
            self._check_convergence(state.centroids, centroids_new))

        return BGPCState(
            centroids=centroids_new,
            U=jnp.exp(log_u),
            V=jnp.exp(log_v),
            iteration=iteration,
            converged=converged,
            alpha=alpha,
            beta=beta
        )

    @compiled_per_settings
    def _optimize(self, X: chex.Array, initial_centroids: chex.Array) -> BGPCState:
        """Run BGPC optimization loop"""
        # Initialize state
        n_samples = X.shape[0]
        initial_V = jnp.zeros((n_samples, self.n_clusters))
        initial_U = jnp.ones((n_samples, self.n_clusters)) / self.n_clusters

        initial_state = BGPCState(
            centroids=initial_centroids,
            U=initial_U,
            V=initial_V,
            iteration=0,
            converged=False,
            alpha=self.alpha_init,
            beta=self.beta_init
        )

        # Optimization loop
        def cond_fn(state):
            return jnp.logical_and(
                state.iteration < self.max_iter,
                jnp.logical_not(state.converged)
            )

        def body_fn(state):
            return self._iteration_step(state, X)

        final_state = lax.while_loop(cond_fn, body_fn, initial_state)
        return final_state

    def fit(self, X: chex.Array) -> Self:
        """
        Fit BGPC model to data

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data

        Returns
        -------
        self
        """
        self._check_schedules()
        X = jnp.asarray(X)

        # Initialize random key
        if self.random_state is not None:
            key = jax.random.PRNGKey(self.random_state)
        else:
            key = jax.random.PRNGKey(0)

        # Initialize centroids
        initial_centroids = self._initialize_centroids(X, key)

        # Run optimization
        final_state = self._optimize(X, initial_centroids)

        # Store results
        self.centroids_ = final_state.centroids
        self.U_ = final_state.U
        self.V_ = final_state.V
        self.n_iter_ = int(final_state.iteration)
        self.alpha_ = float(final_state.alpha)
        self.beta_ = float(final_state.beta)
        warn_coincident_centroids(self, X)

        return self

    @compiled_per_settings
    def _predict_labels(self, X: chex.Array, centroids: chex.Array) -> chex.Array:
        """Predict cluster labels (hard assignment)"""
        D_sq = _squared_distances(X, centroids)
        labels = jnp.argmin(D_sq, axis=1)
        return labels

    def predict(self, X: chex.Array) -> chex.Array:
        """
        Predict cluster labels for samples

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict

        Returns
        -------
        labels : array of shape (n_samples,)
            Cluster labels
        """
        if self.centroids_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return self._predict_labels(X, self.centroids_)

    @compiled_per_settings
    def _predict_proba(self, X: chex.Array, centroids: chex.Array,
                       alpha: float, beta: float) -> chex.Array:
        """Memberships of new data"""
        _, log_u = self._log_memberships(X, centroids, alpha, beta)
        return jnp.exp(log_u)

    def predict_proba(self, X: chex.Array) -> chex.Array:
        """
        Memberships of the samples, with the last ``alpha_`` and ``beta_``

        The memberships of a sample sum to one only for ``alpha_ = 1``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict

        Returns
        -------
        U : array of shape (n_samples, n_clusters)
            Memberships
        """
        if self.centroids_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return self._predict_proba(
            X, self.centroids_, self.alpha_, self.beta_)

    @compiled_per_settings
    def _get_typicality(self, X: chex.Array, centroids: chex.Array,
                        beta: float) -> chex.Array:
        """Free memberships of new data"""
        return jnp.exp(-_squared_distances(X, centroids) / beta)

    def get_typicality(self, X: chex.Array) -> chex.Array:
        """
        Typicality of the samples: the free memberships
        :math:`\\exp(-\\|x - y_j\\|^2 / \\beta)`, with the last ``beta_``

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to compute typicality for

        Returns
        -------
        V : array of shape (n_samples, n_clusters)
            Typicality values
        """
        if self.centroids_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return self._get_typicality(X, self.centroids_, self.beta_)
