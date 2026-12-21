"""
Loss functions for prototype-based learning.

All loss functions are differentiable by jax.grad and JIT-compatible.
They use jnp.where masking (not boolean indexing) for d+/d- extraction.
"""

import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

from .activations import identity


# --- Helpers ---

@jit
def _get_dp_dm(distances, target_labels, prototype_labels):
    """Extract d+ (min same-class) and d- (min different-class) distances.

    Parameters
    ----------
    distances : array of shape (n, p)
        Distance from each sample to each prototype.
    target_labels : array of shape (n,)
        True labels.
    prototype_labels : array of shape (p,)
        Prototype labels.

    Returns
    -------
    dp : array of shape (n,)
        Distance to closest same-class prototype.
    dm : array of shape (n,)
        Distance to closest different-class prototype.
    """
    # same_class[i, j] = True if sample i and prototype j share label
    same_class = (target_labels[:, None] == prototype_labels[None, :])
    diff_class = ~same_class

    INF = jnp.finfo(distances.dtype).max
    dp = jnp.min(jnp.where(same_class, distances, INF), axis=1)
    dm = jnp.min(jnp.where(diff_class, distances, INF), axis=1)
    return dp, dm


@jit
def _get_dp_dm_with_indices(distances, target_labels, prototype_labels):
    """Extract d+/d- with winner indices.

    Returns
    -------
    dp, dm : arrays of shape (n,)
    wp, wm : arrays of shape (n,) — indices of winning prototypes
    """
    same_class = (target_labels[:, None] == prototype_labels[None, :])
    diff_class = ~same_class

    INF = jnp.finfo(distances.dtype).max
    d_same = jnp.where(same_class, distances, INF)
    d_diff = jnp.where(diff_class, distances, INF)

    dp = jnp.min(d_same, axis=1)
    dm = jnp.min(d_diff, axis=1)
    wp = jnp.argmin(d_same, axis=1)
    wm = jnp.argmin(d_diff, axis=1)
    return dp, dm, wp, wm


def glvq_mu(d_a, d_b, eps=1e-10):
    r"""The relative distance difference :math:`(d_a - d_b) / (d_a + d_b)`.

    The GLVQ classifier function :math:`\mu`, with ``eps`` added to the
    denominator so that two zero distances give 0. It is computed in at
    least float32: under ``mixed_precision='float16'`` the distances come
    in 16 bits, where ``eps = 1e-10`` rounds to 0 and two zero distances
    would give 0/0. For float32 and float64 inputs nothing changes.
    """
    dtype = jnp.promote_types(jnp.result_type(d_a, d_b), jnp.float32)
    d_a = jnp.asarray(d_a, dtype)
    d_b = jnp.asarray(d_b, dtype)
    return (d_a - d_b) / (d_a + d_b + eps)


# --- GLVQ Loss ---

@jit
def glvq_loss(distances, target_labels, prototype_labels,
              margin=0.0):
    r"""Generalized LVQ loss.

    :math:`\mu_i = \frac{d^+_i - d^-_i}{d^+_i + d^-_i}`

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)
    margin : float
        Margin added to mu before transfer.

    Returns
    -------
    scalar
        Mean loss over samples.
    """
    dp, dm = _get_dp_dm(distances, target_labels, prototype_labels)
    mu = glvq_mu(dp, dm)
    return jnp.mean(mu + margin)


def glvq_loss_with_transfer(distances, target_labels, prototype_labels,
                            transfer_fn=identity, margin=0.0, beta=10.0):
    r"""GLVQ loss with configurable transfer function.

    :math:`\text{loss} = \text{mean}(f(\mu + \text{margin}, \beta))`

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)
    transfer_fn : callable
        Activation function (identity, sigmoid_beta, swish_beta).
    margin : float
    beta : float
        Transfer function parameter.

    Returns
    -------
    scalar
    """
    dp, dm = _get_dp_dm(distances, target_labels, prototype_labels)
    mu = glvq_mu(dp, dm)
    return jnp.mean(transfer_fn(mu + margin, beta))


# --- LVQ1 / LVQ2.1 Losses ---

@jit
def lvq1_loss(distances, target_labels, prototype_labels):
    """LVQ1 loss: d+ when correct, -d- when wrong.

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)

    Returns
    -------
    scalar
    """
    dp, dm = _get_dp_dm(distances, target_labels, prototype_labels)
    # When d+ < d- (correct): loss = d+ (want to minimize)
    # When d+ > d- (wrong): loss = -d- (want to push away)
    mu = jnp.where(dp <= dm, dp, -dm)
    return jnp.mean(mu)


@jit
def lvq21_loss(distances, target_labels, prototype_labels):
    """LVQ2.1 loss: d+ - d- (unnormalized).

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)

    Returns
    -------
    scalar
    """
    dp, dm = _get_dp_dm(distances, target_labels, prototype_labels)
    return jnp.mean(dp - dm)


# --- Probabilistic Losses ---

_MASKED = -1e30          # logit of a prototype that is left out of a sum


def _masked_logsumexp(logits, mask):
    """log of the sum of exp(logits) over the prototypes where mask is True.

    Computed without leaving the log domain, so the result is exact however
    small the sum is, and its gradient is the softmax over the selected
    prototypes. A row without a selected prototype gives a large negative
    number with zero gradient.
    """
    return jax.scipy.special.logsumexp(jnp.where(mask, logits, _MASKED), axis=1)


@jit
def nllr_loss(distances, target_labels, prototype_labels, sigma=1.0):
    r"""Negative Log-Likelihood Ratio loss (for SLVQ).

    :math:`\text{loss} = -\log\left(P(\text{correct}) / (P(\text{wrong}) + 10^{-10})\right)`

    :math:`\log P(\text{correct})` is computed in the log domain, so a sample
    far on the wrong side keeps its full gradient. The constant in the
    denominator bounds the ratio from above: a sample whose wrong-class
    probability is far below it no longer contributes, which keeps this
    otherwise unbounded cost from pushing the classes apart without end.

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)
    sigma : float
        Bandwidth of Gaussian mixture.

    Returns
    -------
    scalar
    """
    logits = -distances / (2.0 * sigma ** 2)
    same_class = (target_labels[:, None] == prototype_labels[None, :])
    log_all = jax.scipy.special.logsumexp(logits, axis=1)
    log_correct = _masked_logsumexp(logits, same_class) - log_all
    log_wrong = _masked_logsumexp(logits, ~same_class) - log_all
    bounded_log_wrong = jnp.logaddexp(log_wrong, jnp.log(1e-10))
    return jnp.mean(bounded_log_wrong - log_correct)


@jit
def rslvq_loss(distances, target_labels, prototype_labels, sigma=1.0):
    r"""Robust Soft LVQ loss (for RSLVQ).

    :math:`\text{loss} = -\log P(\text{correct} \mid x)`, the negative
    logarithm of the posterior of the correct class under the Gaussian
    mixture. It is computed in the log domain: the value is exact for any
    distance, and a sample far on the wrong side keeps its full gradient.

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)
    sigma : float

    Returns
    -------
    scalar
    """
    logits = -distances / (2.0 * sigma ** 2)
    same_class = (target_labels[:, None] == prototype_labels[None, :])
    log_correct = _masked_logsumexp(logits, same_class)
    log_all = jax.scipy.special.logsumexp(logits, axis=1)
    return jnp.mean(log_all - log_correct)


@jit
def ng_rslvq_loss(distances, target_labels, prototype_labels, sigma=1.0, gamma=1.0):
    r"""RSLVQ loss with Neural Gas rank-based neighborhood cooperation.

    Combines Gaussian mixture prototype probabilities with NG rank weights
    to create a neighborhood-cooperative probabilistic assignment.

    Gaussian: :math:`p(k|x) = \exp(-d_k / 2\sigma^2) / \sum_j \exp(-d_j / 2\sigma^2)`

    NG weights: :math:`h_k = \exp(-\text{rank}_k / \gamma) / \sum_j \exp(-\text{rank}_j / \gamma)`

    Combined: :math:`w_k = p(k|x) \cdot h_k / \sum_j p(j|x) \cdot h_j`

    The loss is :math:`-\log(\sum_{k \in \text{correct}} w_k)`, computed in
    the log domain from :math:`\log w_k = -d_k / 2\sigma^2 - \text{rank}_k / \gamma`
    up to a constant, so it is exact for any distance and any
    :math:`\gamma`. For large :math:`\gamma` the rank weights are equal and
    the loss is the RSLVQ loss. For small :math:`\gamma` the weight goes to
    the nearest prototype alone: a sample whose nearest prototype has the
    wrong class then pulls its best-ranked correct prototype and pushes the
    nearest one.

    Parameters
    ----------
    distances : array of shape (n, p)
        Squared distances from samples to prototypes.
    target_labels : array of shape (n,)
        True class labels for samples.
    prototype_labels : array of shape (p,)
        Class labels assigned to prototypes.
    sigma : float
        Bandwidth of Gaussian mixture.
    gamma : float
        Neural Gas neighborhood range.

    Returns
    -------
    scalar
        Mean negative log-likelihood with NG cooperation.
    """
    # NG ranks over all prototypes (double argsort); no gradient passes them
    order = jnp.argsort(distances, axis=1)
    ranks = jnp.argsort(order, axis=1).astype(distances.dtype)

    # log of the combined weight, up to the normalising constant
    log_weights = -distances / (2.0 * sigma ** 2) - ranks / (gamma + 1e-10)

    same_class = (target_labels[:, None] == prototype_labels[None, :])
    log_correct = _masked_logsumexp(log_weights, same_class)
    log_all = jax.scipy.special.logsumexp(log_weights, axis=1)
    return jnp.mean(log_all - log_correct)


@jit
def likelihood_ratio_loss(logits, target_labels, prototype_labels):
    """Negative log-likelihood ratio of a labelled mixture.

    With component scores :math:`f_k(x) = \\log P(k) + \\log p(x|k)`, up
    to a constant shared by all components,

    .. math::

        \\text{loss} = -\\frac{1}{n} \\sum_i \\log
        \\frac{\\sum_{k: c(k) = y_i} e^{f_k(x_i)}}{\\sum_k e^{f_k(x_i)}}
        = -\\frac{1}{n} \\sum_i \\log P(y_i | x_i).

    This is the robust soft LVQ cost written for arbitrary component
    scores, so priors, variances and normalising terms may differ between
    components. It is evaluated with log-sum-exp and needs no clipping.

    Parameters
    ----------
    logits : array of shape (n, p)
        Component scores :math:`f_k(x_i)`.
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)

    Returns
    -------
    scalar
    """
    same_class = target_labels[:, None] == prototype_labels[None, :]
    correct = jax.scipy.special.logsumexp(
        jnp.where(same_class, logits, -jnp.inf), axis=1)
    whole = jax.scipy.special.logsumexp(logits, axis=1)
    return -jnp.mean(correct - whole)


def class_log_posterior(logits, prototype_labels, n_classes):
    """Log class posteriors :math:`\\log P(c | x)` of a labelled mixture.

    Parameters
    ----------
    logits : array of shape (n, p)
        Component scores :math:`\\log P(k) + \\log p(x|k)` up to a shared
        constant.
    prototype_labels : array of shape (p,)
    n_classes : int

    Returns
    -------
    array of shape (n, n_classes)

    Notes
    -----
    The posterior does not change when the same constant is subtracted
    from every logit of a sample. The largest logit is subtracted first:
    otherwise each log-sum is carried at the magnitude of the logits,
    and for logits of size 2000, as calibration with a small temperature
    gives, float32 keeps steps of 1.2e-4 there, which the difference of
    the two log-sums returns as an error of that size.
    """
    shift = jax.lax.stop_gradient(jnp.max(logits, axis=1, keepdims=True))
    logits = logits - jnp.where(jnp.isfinite(shift), shift, 0.0)
    member = prototype_labels[:, None] == jnp.arange(n_classes)[None, :]
    per_class = jax.scipy.special.logsumexp(
        jnp.where(member[None, :, :], logits[:, :, None], -jnp.inf), axis=1)
    return per_class - jax.scipy.special.logsumexp(logits, axis=1, keepdims=True)


def gaussian_mixture_class_proba(distances, prototype_labels, n_classes, sigma):
    r"""Class posteriors of a labelled Gaussian mixture with one shared width.

    .. math::

        P(c \mid x) = \frac{\sum_{k: c(k) = c} \exp(-d_k / 2\sigma^2)}
                          {\sum_j \exp(-d_j / 2\sigma^2)}

    This is the posterior that the robust soft LVQ cost
    (:func:`rslvq_loss`) is the log-likelihood of.

    Parameters
    ----------
    distances : array of shape (n, p)
        Squared distances :math:`d_k` from the samples to the prototypes.
    prototype_labels : array of shape (p,)
    n_classes : int
    sigma : float

    Returns
    -------
    array of shape (n, n_classes)
    """
    logits = -distances / (2.0 * sigma ** 2)
    return jnp.exp(class_log_posterior(logits, prototype_labels, n_classes))


# --- Cross-Entropy LVQ Loss ---

@partial(jit, static_argnums=(3,))
def cross_entropy_lvq_loss(distances, target_labels, prototype_labels, n_classes):
    """Cross-entropy LVQ loss (for CELVQ).

    1. Min distances per class via masking
    2. Negate to get logits (closer = higher)
    3. Cross-entropy against true labels

    Parameters
    ----------
    distances : array of shape (n, p)
    target_labels : array of shape (n,)
    prototype_labels : array of shape (p,)
    n_classes : int

    Returns
    -------
    scalar
    """
    from .pooling import stratified_min_pooling
    class_dists = stratified_min_pooling(distances, prototype_labels, n_classes)
    logits = -class_dists  # negate: smaller distance = larger logit
    # Numerically stable cross-entropy
    log_probs = jax.nn.log_softmax(logits, axis=1)
    target_one_hot = jax.nn.one_hot(target_labels, n_classes)
    return -jnp.mean(jnp.sum(target_one_hot * log_probs, axis=1))


# --- Margin Loss (for CBC) ---

@jit
def margin_loss(y_pred, y_true_one_hot, margin=0.3):
    r"""Margin loss for CBC.

    :math:`\text{loss} = \text{ReLU}(\max(\text{wrong}) - \text{correct} + \text{margin})`

    Parameters
    ----------
    y_pred : array of shape (n, n_classes)
        Predicted class probabilities.
    y_true_one_hot : array of shape (n, n_classes)
        One-hot encoded true labels.
    margin : float

    Returns
    -------
    scalar
    """
    correct = jnp.sum(y_true_one_hot * y_pred, axis=-1)
    wrong_max = jnp.max(y_pred - y_true_one_hot * 1e9, axis=-1)
    return jnp.mean(jax.nn.relu(wrong_max - correct + margin))


# --- Neural Gas Energy ---

@jit
def neural_gas_energy(distances, lam):
    r"""Neural Gas energy function.

    .. math::

        E = \sum_k h(\text{rank}_k, \lambda) \cdot d(x, w_k), \quad
        h(\text{rank}, \lambda) = \exp(-\text{rank} / \lambda)

    Parameters
    ----------
    distances : array of shape (n, p)
    lam : float
        Neighborhood range parameter.

    Returns
    -------
    scalar
    """
    # Rank prototypes by distance for each sample
    order = jnp.argsort(distances, axis=1)
    ranks = jnp.argsort(order, axis=1).astype(jnp.float32)
    h = jnp.exp(-ranks / lam)
    return jnp.sum(h * distances)


# Need jax import for cross_entropy_lvq_loss
import jax
