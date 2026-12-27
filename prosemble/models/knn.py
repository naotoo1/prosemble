"""
JAX implementation of K-Nearest Neighbors (KNN)

This is a GPU-accelerated implementation using JAX.
"""

# Author: Nana Abeka Otoo <abekaotoo@gmail.com>
# License: MIT

from typing import Self
from functools import partial

import chex
import jax
import jax.numpy as jnp
from jax import jit

from prosemble.core.distance import batch_squared_euclidean
from prosemble.core.input_checks import InputCheckMixin
from prosemble.core.quantization import MetadataCollectorMixin


# The compiled functions take the training data and the settings as
# arguments. Read from ``self`` inside a compiled function, they would be
# kept from its first call, and a model fitted again, or given another
# ``n_neighbors``, would go on predicting from the old ones.

@partial(jit, static_argnums=(3,))
def _nearest_labels(X, X_train, y_train, n_neighbors):
    """Labels of the ``n_neighbors`` nearest training samples, (n, k)."""
    def one(x):
        D_sq = batch_squared_euclidean(x[None, :], X_train).squeeze(0)
        return y_train[jnp.argsort(D_sq)[:n_neighbors]]
    return jax.vmap(one)(X)


def _mode(labels, n_neighbors):
    """Most common label of one row and its share; a tie goes to the
    smallest label."""
    unique_labels, counts = jnp.unique(labels, return_counts=True, size=n_neighbors)
    i = jnp.argmax(counts)
    return unique_labels[i], counts[i] / labels.shape[0]


@partial(jit, static_argnums=(3,))
def _vote(X, X_train, y_train, n_neighbors):
    """Predicted label and its share of the votes, for each sample."""
    labels = _nearest_labels(X, X_train, y_train, n_neighbors)
    return jax.vmap(lambda row: _mode(row, n_neighbors))(labels)


@jit
def _sorted_distances(X, X_train):
    """Euclidean distances to all training samples, sorted per sample."""
    D_sq = batch_squared_euclidean(X, X_train)
    return jnp.sort(jnp.sqrt(jnp.maximum(D_sq, 1e-10)), axis=1)


@partial(jit, static_argnums=(3,))
def _class_shares(X, X_train, y_train, n_neighbors, classes):
    """Share of the neighbours in each of the ``classes``, (n, n_classes)."""
    labels = _nearest_labels(X, X_train, y_train, n_neighbors)
    votes = labels[:, :, None] == classes[None, None, :]
    return jnp.sum(votes, axis=1) / labels.shape[1]


class KNN(MetadataCollectorMixin, InputCheckMixin):
    """
    K-Nearest Neighbors (KNN) with JAX

    KNN is a simple, non-parametric classifier that predicts based on the
    k nearest training samples.

    Algorithm:

    1. For each test sample, compute distances to all training samples,
       find k nearest neighbors, predict label as mode (most common)
       of k neighbors' labels, and compute probability as frequency
       of predicted label.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors to use. With fewer training samples than that,
        all of them are used.
    """

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors

        # Fitted attributes
        self.X_train_ = None
        self.y_train_ = None
        self.classes_ = None
        self.n_classes_ = None

    def fit(self, X: chex.Array, y: chex.Array) -> Self:
        """
        Fit KNN model (store training data)

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data
        y : array-like of shape (n_samples,)
            Target labels

        Returns
        -------
        self
        """
        X = jnp.asarray(X)
        y = jnp.asarray(y)

        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = jnp.unique(y)
        self.n_classes_ = len(self.classes_)

        return self

    def predict(self, X: chex.Array) -> chex.Array:
        """
        Predict class labels for samples

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict

        Returns
        -------
        labels : array of shape (n_samples,)
            Predicted class labels
        """
        if self.X_train_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return _vote(X, self.X_train_, self.y_train_, self.n_neighbors)[0]

    def get_proba(self, X: chex.Array) -> chex.Array:
        """
        Get prediction probabilities (frequency of predicted label among k neighbors)

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict

        Returns
        -------
        probabilities : array of shape (n_samples,)
            Confidence values (frequency of mode label)
        """
        if self.X_train_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return _vote(X, self.X_train_, self.y_train_, self.n_neighbors)[1]

    def distance_space(self, X: chex.Array) -> chex.Array:
        """
        Get distance space (sorted distances to all training samples)

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to compute distances for

        Returns
        -------
        distances : array of shape (n_samples, n_train_samples)
            Sorted Euclidean distances to training samples
        """
        if self.X_train_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return _sorted_distances(X, self.X_train_)

    def predict_proba(self, X: chex.Array) -> chex.Array:
        """
        Predict class probabilities for samples

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict

        Returns
        -------
        probabilities : array of shape (n_samples, n_classes)
            Class probability distributions, one column per class in the
            order of ``classes_`` (the labels in ascending order)
        """
        if self.X_train_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return _class_shares(X, self.X_train_, self.y_train_,
                             self.n_neighbors, self.classes_)
