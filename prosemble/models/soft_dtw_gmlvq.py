"""
Soft-DTW Generalized Matrix LVQ (SoftDTWGMLVQ).

GMLVQ for multivariate time series. The distance between a series and a
prototype series is the soft-DTW divergence after a learned map
:math:`\\Omega` over the channels,

.. math::

    D(x, w) = D_\\gamma(\\Omega^T x, \\Omega^T w),

where :math:`\\Omega^T x` maps every time point of :math:`x`. The ground
cost of the alignment is :math:`(x_t - w_s)^T \\Lambda (x_t - w_s)` with
:math:`\\Lambda = \\Omega \\Omega^T`. Training minimises the GLVQ cost

.. math::

    \\mu(x) = \\frac{D^+ - D^-}{D^+ + D^-},

with :math:`D^+` the divergence to the closest prototype of the sample's
class and :math:`D^-` to the closest of another class.

References
----------
.. [1] Sato, A., & Yamada, K. (1995). Generalized Learning Vector
       Quantization. NIPS.
.. [2] Schneider, P., Biehl, M., & Hammer, B. (2009). Adaptive Relevance
       Matrices in Learning Vector Quantization. Neural Computation,
       21(12), 3532-3561.
.. [3] Cuturi, M., & Blondel, M. (2017). Soft-DTW: a Differentiable Loss
       Function for Time-Series. Proceedings of the 34th International
       Conference on Machine Learning, PMLR 70, 894-903.
.. [4] Blondel, M., Mensch, A., & Vert, J.-P. (2021). Differentiable
       Divergences Between Time Series. Proceedings of the 24th
       International Conference on Artificial Intelligence and
       Statistics, PMLR 130, 3853-3861.
"""

import jax.numpy as jnp

from prosemble.core.initializers import identity_omega_init
from prosemble.core.losses import glvq_loss_with_transfer
from prosemble.core.soft_dtw import soft_dtw_divergence_matrix
from prosemble.models.matrix_lvq import GMLVQ
from prosemble.models.prototype_base import SupervisedState


class SoftDTWGMLVQ(GMLVQ):
    """Soft-DTW Generalized Matrix LVQ.

    Prototypes are time series. A sample is compared with a prototype by
    the soft-DTW divergence of the two series after the map
    :math:`\\Omega` over the channels: soft-DTW aligns them in time, and
    :math:`\\Lambda = \\Omega \\Omega^T` weighs the channels and their
    combinations. The prototypes and :math:`\\Omega` are trained together
    on the GLVQ cost, and a sample gets the class of the closest
    prototype.

    The GLVQ cost has every channel in its denominator
    :math:`D^+ + D^-`, so a channel on which all prototypes agree still
    costs: training moves the weight of :math:`\\Lambda` to the channels
    that tell the classes apart, and :math:`\\Lambda` tends to low rank,
    as in :class:`GMLVQ`. This is what makes its relevances fit for
    :class:`~prosemble.models.irma.IRMA`
    (``IRMA(estimator=SoftDTWGMLVQ(...))``). A likelihood cost, as in
    :class:`SoftDTWMRSLVQ`, does not have this property: there a channel
    on which all prototypes agree adds the same amount to every score and
    cancels in the class posteriors.

    The scale of :math:`\\Omega` would also scale the ground cost and so
    change the meaning of ``gamma``. The map is therefore used normalised
    to :math:`\\operatorname{tr} \\Lambda = C`, the number of channels:
    at initialisation :math:`\\Lambda = I`, and training only
    redistributes weight between the channels.

    The combination of the GLVQ cost, the soft-DTW divergence and a
    matrix over the channels is not taken from a single paper; the
    references of the module give its parts.

    Parameters
    ----------
    latent_dim : int, optional
        Number of columns of :math:`\\Omega`. A value below the number of
        channels restricts :math:`\\Lambda` to that rank. Default: the
        number of channels.
    gamma : float
        Smoothing of soft-DTW. Default: 0.1.
    band : float, optional
        Sakoe-Chiba band as a fraction of the series length.
        Default: None (no band).
    n_channels : int
        Number of channels. A sample of length :math:`T` with :math:`C`
        channels is a row of :math:`T \\cdot C` values, time-major.
        Default: 1.
    beta, n_prototypes_per_class, max_iter, lr, epsilon, random_seed, \
optimizer, transfer_fn, margin, callbacks, use_scan, batch_size, \
lr_scheduler, lr_scheduler_kwargs, prototypes_initializer, patience, \
convergence_epochs, restore_best, class_weight, \
gradient_accumulation_steps, ema_decay, freeze_params, lookahead, \
mixed_precision, gradient_checkpointing, devices
        As in :class:`GMLVQ`.

    Attributes
    ----------
    prototypes_ : array of shape (n_prototypes, length * n_channels)
        Learned prototype series.
    omega_ : array of shape (n_channels, latent_dim)
        Learned map :math:`\\Omega`, normalised to
        :math:`\\operatorname{tr} \\Lambda = C`.

    See Also
    --------
    SoftDTWMRSLVQ : The same distance with a likelihood cost.
    GMLVQ : The same cost with the squared distance of feature vectors.
    """

    _hyperparams = ('gamma', 'band', 'n_channels')

    def __init__(self, latent_dim=None, gamma=0.1, band=None, n_channels=1,
                 beta=10.0, n_prototypes_per_class=1, max_iter=100, lr=0.01,
                 epsilon=1e-6, random_seed=42, optimizer='adam',
                 transfer_fn=None, margin=0.0, callbacks=None, use_scan=True,
                 batch_size=None, lr_scheduler=None, lr_scheduler_kwargs=None,
                 prototypes_initializer=None, patience=None, convergence_epochs=5,
                 restore_best=False, class_weight=None,
                 gradient_accumulation_steps=None, ema_decay=None,
                 freeze_params=None, lookahead=None, mixed_precision=None,
                 gradient_checkpointing=False, devices=None):
        super().__init__(
            latent_dim=latent_dim, beta=beta,
            n_prototypes_per_class=n_prototypes_per_class,
            max_iter=max_iter, lr=lr, epsilon=epsilon,
            random_seed=random_seed, optimizer=optimizer,
            transfer_fn=transfer_fn, margin=margin,
            callbacks=callbacks, use_scan=use_scan, batch_size=batch_size,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            prototypes_initializer=prototypes_initializer,
            patience=patience, convergence_epochs=convergence_epochs,
            restore_best=restore_best, class_weight=class_weight,
            gradient_accumulation_steps=gradient_accumulation_steps,
            ema_decay=ema_decay, freeze_params=freeze_params,
            lookahead=lookahead, mixed_precision=mixed_precision,
            gradient_checkpointing=gradient_checkpointing, devices=devices,
        )
        if not (isinstance(gamma, (int, float)) and gamma > 0):
            raise ValueError(f"gamma must be a positive number, got {gamma!r}")
        if band is not None and not (isinstance(band, (int, float)) and 0 < band <= 1):
            raise ValueError(f"band must be None or a number in (0, 1], got {band!r}")
        if not (isinstance(n_channels, int) and n_channels > 0):
            raise ValueError(f"n_channels must be a positive integer, got {n_channels!r}")
        self.gamma = gamma
        self.band = band
        self.n_channels = n_channels

    def _series(self, X):
        """Rows of ``X`` as series of shape (n, length, channels)."""
        if X.shape[1] % self.n_channels:
            raise ValueError(
                f"{X.shape[1]} values per sample is not a multiple of "
                f"n_channels={self.n_channels}")
        return X.reshape(X.shape[0], -1, self.n_channels)

    def _normalised_map(self, omega):
        """Scale ``omega`` to :math:`\\operatorname{tr} \\Lambda = C`."""
        squared = jnp.sum(omega ** 2)
        return omega * jnp.sqrt(self.n_channels / jnp.maximum(squared, 1e-12))

    def _divergence_matrix(self, prototypes, omega, X):
        """Soft-DTW divergence between the mapped rows of ``X`` and prototypes."""
        omega = self._normalised_map(omega)
        return soft_dtw_divergence_matrix(
            self._series(X) @ omega, self._series(prototypes) @ omega,
            self.gamma, self.band)

    def _init_state(self, X, y, key):
        prototypes, proto_labels = self._init_prototypes(
            X, y, self.n_prototypes_per_class, key)
        omega = identity_omega_init(self.n_channels, self.latent_dim or self.n_channels)
        params = {'prototypes': prototypes, 'omega': omega}
        state = SupervisedState(
            prototypes=prototypes,
            opt_state=self._optimizer.init(params),
            loss=jnp.array(float('inf')),
            iteration=0,
            converged=False,
        )
        return state, params, proto_labels

    def _compute_loss(self, params, X, y, proto_labels):
        # The divergence is non-negative; clipping removes rounding below 0,
        # which would let mu leave [-1, 1].
        distances = jnp.maximum(
            self._divergence_matrix(params['prototypes'], params['omega'], X), 0.0)
        return glvq_loss_with_transfer(
            distances, y, proto_labels,
            transfer_fn=self.transfer_fn, margin=self.margin, beta=self.beta)

    def _extract_results(self, params, proto_labels, loss_history, n_iter, **kwargs):
        super()._extract_results(params, proto_labels, loss_history, n_iter, **kwargs)
        self.omega_ = self._normalised_map(params['omega'])

    def divergences(self, X):
        """Soft-DTW divergence from each sample to each prototype, after the map.

        Parameters
        ----------
        X : array-like of shape (n_samples, length * n_channels)

        Returns
        -------
        D : array of shape (n_samples, n_prototypes)
        """
        self._check_fitted()
        X = jnp.asarray(X, dtype=jnp.float32)
        return self._divergence_matrix(self.prototypes_, self.omega_, X)

    def _compute_distances_for_rejection(self, X):
        return self.divergences(X)

    def predict(self, X):
        """Class of the closest prototype under the mapped soft-DTW divergence."""
        return self.prototype_labels_[jnp.argmin(self.divergences(X), axis=1)]

    @property
    def channel_relevances(self):
        """Relevance of each channel: the diagonal of :math:`\\Lambda` divided by C.

        Non-negative and summing to one; shape (n_channels,).
        """
        return jnp.diagonal(self.lambda_matrix) / self.n_channels
