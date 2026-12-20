"""
Which label a soft prototype classifier returns.

A soft model holds a labelled mixture with one component per prototype
and the class posterior

.. math::

    P(c \\mid x) = \\frac{\\sum_{k: c(k) = c} e^{f_k(x)}}{\\sum_j e^{f_j(x)}},
    \\qquad f_k(x) = -\\frac{d(x, w_k)}{2\\sigma^2}.

It can name a class in two ways:

- ``'nearest'``: the class of the nearest prototype in the trained
  distance, :math:`c(\\arg\\min_k d(x, w_k))`. This is the nearest
  prototype classifier for which Seo and Obermayer (Soft learning vector
  quantization, Neural Computation, 2003) derive RSLVQ.
- ``'posterior'``: the class with the largest posterior,
  :math:`\\arg\\max_c P(c \\mid x)`, which sums all components of a class.

With one prototype per class and one shared width the two agree. With
several prototypes per class they can differ near the class borders,
where the components of one class together outweigh the single nearest
component of another.

``predict_proba`` is the posterior under either rule: the nearest
prototype rule has no probability of its own. With ``'posterior'``,
``predict`` equals the arg max of ``predict_proba``; with ``'nearest'``
it can differ from it near the borders. ``predict_with_rejection`` keeps
the label of ``predict`` and rejects it when the posterior of that
label is below the threshold, so every accepted label is the label of
``predict``.
"""

import jax.numpy as jnp

DECISION_RULES = ('nearest', 'posterior')


def check_decision_rule(decision_rule):
    """Return ``decision_rule`` if it is one of :data:`DECISION_RULES`."""
    if decision_rule not in DECISION_RULES:
        raise ValueError(
            "decision_rule must be 'nearest' or 'posterior', "
            f"got {decision_rule!r}"
        )
    return decision_rule


class DecisionRuleMixin:
    """``predict`` and ``predict_with_rejection`` by ``decision_rule``.

    Place it before the prototype base class in the bases. The model
    stores ``decision_rule`` and provides ``predict_proba``;
    :meth:`_decision_posterior` and the base class's
    ``_nearest_prototype_class`` can be overridden.
    """

    _hyperparams = ('decision_rule',)

    def _decision_posterior(self, X):
        """Class posteriors whose arg max is the ``'posterior'`` label."""
        return self.predict_proba(X)

    def _decision_classes(self, X):
        """Class indices (into ``classes_``) under ``decision_rule``."""
        if check_decision_rule(self.decision_rule) == 'posterior':
            return jnp.argmax(self._decision_posterior(X), axis=1)
        return self._nearest_prototype_class(X)

    def predict(self, X):
        """Predict class labels by ``decision_rule``.

        ``'nearest'`` gives the label of the nearest prototype,
        ``'posterior'`` the class with the largest posterior
        :math:`P(c \\mid x)`; see ``prosemble.models.decision_rule``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        labels : array of shape (n_samples,)
        """
        self._check_fitted()
        return self._decision_classes(jnp.asarray(X, dtype=jnp.float32))

    def predict_with_rejection(self, X, confidence=None):
        """Predict, labelling samples with a low posterior as -1.

        The label is that of :meth:`predict`; it is rejected when the
        posterior of that label (as ``predict_proba`` gives it) is below
        the threshold.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        confidence : float, optional
            Minimum posterior. Defaults to ``rejection_confidence``.

        Returns
        -------
        labels : array of shape (n_samples,)
            Predicted labels, or -1 for rejected samples.
        """
        self._check_fitted()
        threshold = (confidence if confidence is not None
                     else self.rejection_confidence)
        if threshold is None:
            return self.predict(X)
        X = jnp.asarray(X, dtype=jnp.float32)
        classes = self._decision_classes(X)
        proba = self.predict_proba(X)
        of_label = jnp.take_along_axis(proba, classes[:, None], axis=1)[:, 0]
        return jnp.where(of_label >= threshold, self._decode_y(classes), -1)
