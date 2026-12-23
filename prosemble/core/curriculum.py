"""Curriculum learning (self-paced learning) for prototype-based models.

Implements the self-paced learning framework (Kumar et al. 2010) adapted
for LVQ models. Samples are presented in order of difficulty — easy
samples first, hard samples later.

For LVQ, sample difficulty is measured by the absolute value of the
mu-ratio: ``|mu(x)|`` close to 0 means the sample is on the decision
boundary (hard), while ``|mu(x)| >> 0`` means it is far from the boundary
(easy).

Usage
-----
Curriculum learning is applied via sample masking in the loss function.
At each training step, a difficulty threshold lambda_t determines which
samples participate. The threshold increases over training to gradually
include harder samples.

References
----------
.. [1] Kumar, M. P., Packer, B., & Koller, D. (2010). Self-paced
       learning for latent variable models. NeurIPS.
.. [2] Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009).
       Curriculum learning. ICML.
"""

import jax
import jax.numpy as jnp


def curriculum_weights(per_sample_loss, threshold, mode='hard', width=None):
    """Compute per-sample curriculum weights based on loss magnitude.

    The weights choose the samples of a step and are constants for the
    gradient. If they were differentiated too, raising the loss of a hard
    sample would lower its weight, and a gradient step could increase it.

    Parameters
    ----------
    per_sample_loss : array of shape (n_samples,)
        Per-sample loss values (e.g., from GLVQ mu-ratio).
    threshold : float
        Difficulty threshold lambda_t. Samples with loss below this
        threshold are included. Increases over training.
    mode : {'hard', 'soft', 'linear'}, default='hard'
        Weight assignment mode:

        - ``'hard'``: binary weights (0 or 1); a sample is either in or out.
        - ``'soft'``: weight 1 up to the threshold, exponential decay above,
          ``w_i = exp(-max(loss_i - threshold, 0) / width)``.
        - ``'linear'``: weight 1 up to the threshold, linear ramp-down above,
          ``w_i = clip(1 - (loss_i - threshold) / width, 0, 1)``.
    width : float, optional
        Scale over which the weight falls off above the threshold in the
        ``'soft'`` and ``'linear'`` modes. Default: ``|threshold|``. Give
        it for losses that can be negative, such as the GLVQ mu, where
        the threshold passes through zero and its size says nothing about
        the spread of the losses.

    Returns
    -------
    weights : array of shape (n_samples,)
        Per-sample weights in [0, 1]. Weights sum is used to normalize
        the loss.
    """
    per_sample_loss = jax.lax.stop_gradient(per_sample_loss)
    threshold = jax.lax.stop_gradient(threshold)
    if mode == 'hard':
        return jnp.where(per_sample_loss <= threshold, 1.0, 0.0)
    # The fall-off needs a positive scale: with the signed threshold a
    # negative one turned the decay into growth.
    scale = (jnp.abs(threshold) if width is None else width) + 1e-10
    excess = jnp.maximum(per_sample_loss - threshold, 0.0)
    if mode == 'soft':
        return jnp.exp(-excess / scale)
    elif mode == 'linear':
        return jnp.clip(1.0 - excess / scale, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown curriculum mode '{mode}'. Use 'hard', 'soft', or 'linear'.")


def curriculum_threshold(iteration, max_iter, init_threshold=0.3,
                         final_threshold=None, schedule='linear'):
    """Compute the difficulty threshold at a given training iteration.

    The threshold increases over training: initially only easy samples
    are included, and harder samples are gradually added.

    Parameters
    ----------
    iteration : int or array
        Current training iteration.
    max_iter : int
        Maximum number of iterations.
    init_threshold : float
        Initial threshold (fraction of max loss to include). At the
        start, only samples with loss < init_threshold * max_loss are
        included. Default: 0.3.
    final_threshold : float, optional
        Final threshold. Default: None (uses a large value to include
        all samples by end of training).
    schedule : str, {'linear', 'exponential', 'cosine'}
        How the threshold grows over training:
        - 'linear': lambda_t = init + (final - init) * t / T
        - 'exponential': lambda_t = init * (final / init) ^ (t / T)
        - 'cosine': cosine annealing from init to final.
        Default: 'linear'.

    Returns
    -------
    threshold : float
        Difficulty threshold at the current iteration.
    """
    if final_threshold is None:
        final_threshold = 100.0  # Effectively include all samples

    progress = jnp.clip(iteration / jnp.maximum(max_iter - 1, 1), 0.0, 1.0)

    if schedule == 'linear':
        return init_threshold + (final_threshold - init_threshold) * progress
    elif schedule == 'exponential':
        # Avoid log(0): ensure init > 0
        log_ratio = jnp.log(final_threshold / (init_threshold + 1e-10))
        return init_threshold * jnp.exp(log_ratio * progress)
    elif schedule == 'cosine':
        # Cosine annealing: starts slow, accelerates, then slows
        cosine_factor = 0.5 * (1.0 - jnp.cos(jnp.pi * progress))
        return init_threshold + (final_threshold - init_threshold) * cosine_factor
    else:
        raise ValueError(
            f"Unknown schedule '{schedule}'. Use 'linear', 'exponential', or 'cosine'."
        )


def apply_curriculum_to_loss(per_sample_losses, iteration, max_iter,
                             init_percentile=0.3, schedule='linear',
                             mode='soft', width=None):
    """Full curriculum pipeline: compute threshold and weighted loss.

    Convenience function that combines threshold scheduling and weight
    computation. Use inside ``_compute_loss`` to add curriculum learning
    to any model.

    Parameters
    ----------
    per_sample_losses : array of shape (n_samples,)
        Per-sample loss values.
    iteration : int or array
        Current training step.
    max_iter : int
        Total training steps.
    init_percentile : float
        Initial fraction of samples to include (by loss quantile).
        Default: 0.3 (include the easiest 30% of samples initially).
    schedule : {'linear', 'exponential', 'cosine'}
        How the included fraction grows from ``init_percentile`` to 1,
        as in :func:`curriculum_threshold`. Default: 'linear'.
    mode : str
        Weighting mode. Default: 'soft'.
    width : float, optional
        Scale of the fall-off above the threshold, passed to
        :func:`curriculum_weights`. Default: the size of the threshold.

    Returns
    -------
    weighted_loss : scalar
        Curriculum-weighted mean loss.
    """
    # Estimate threshold from loss statistics
    # Use quantile of current losses as adaptive threshold
    sorted_losses = jnp.sort(per_sample_losses)
    n = per_sample_losses.shape[0]

    # Start with init_percentile fraction, end with all samples
    include_frac = curriculum_threshold(
        iteration, max_iter, init_threshold=init_percentile,
        final_threshold=1.0, schedule=schedule,
    )

    # Convert fraction to threshold via quantile
    idx = jnp.clip((include_frac * n).astype(jnp.int32), 0, n - 1)
    threshold = sorted_losses[idx]

    weights = curriculum_weights(per_sample_losses, threshold, mode=mode,
                                 width=width)

    # Weighted mean loss (avoid division by zero)
    total_weight = jnp.sum(weights)
    weighted_loss = jnp.sum(weights * per_sample_losses) / (total_weight + 1e-10)

    return weighted_loss
