"""
JAX implementation of Self-Organizing Maps (SOM)

This is a GPU-accelerated implementation using JAX.
"""

# Author: Nana Abeka Otoo <abekaotoo@gmail.com>
# License: MIT

import numbers
from typing import Self
from functools import partial

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import jit
from jax import lax

from prosemble.core.distance import batch_squared_euclidean
from prosemble.core.input_checks import InputCheckMixin, check_finite
from prosemble.core.quantization import MetadataCollectorMixin


class SOM(MetadataCollectorMixin, InputCheckMixin):
    """
    Self-Organizing Maps (SOM) with JAX

    SOM is an unsupervised learning algorithm that creates a low-dimensional
    (typically 2D) representation of high-dimensional data while preserving
    topological relationships.

    Algorithm:

    1. Initialize grid of neurons with random weights
    2. For each iteration, select random sample from data,
       find Best Matching Unit (BMU), update BMU and its neighbors
       towards the sample, and decay learning rate and neighborhood range.

    To classify, call ``fit_label_map`` after ``fit``: every unit takes the
    label that most of the samples it represents carry, and ``predict``
    gives a sample the label of its nearest labelled unit. This is the
    calibration of SOM_PAK (Kohonen, Hynninen, Kangas and Laaksonen, 1995,
    program ``vcal``): units that represent no sample stay unlabelled.

    Parameters
    ----------
    grid_size : int, optional
        Size of the SOM grid (grid_size x grid_size).
        If None, computed as int(sqrt(5 * sqrt(n_samples))) at each fit;
        the size used is ``grid_size_``.
    max_iter : int, optional
        Number of training iterations.
        If None, set to 500 * grid_size^2
    learning_rate : float, default=0.5
        Initial learning rate
    sigma : float, default=4.0
        Initial neighborhood radius, in grid steps: a step moves the best
        matching unit and every unit within ``ceil(radius)`` of it on the
        grid (city-block distance) towards the sample. The radius falls
        linearly from ``sigma`` to 0, as the learning rate does.
    random_state : int, optional
        Random seed for reproducibility
    """

    def __init__(
        self,
        grid_size: int | None = None,
        max_iter: int | None = None,
        learning_rate: float = 0.5,
        sigma: float = 4.0,
        random_state: int | None = None
    ):
        self.grid_size = grid_size
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.sigma = sigma
        self.random_state = random_state

        # Fitted attributes
        self.som_ = None
        self.grid_size_ = None
        self.label_map_ = None
        self.classes_ = None
        self.n_iter_ = 0
        self._fit_bmus = None

    def _compute_grid_size(self, n_samples: int) -> int:
        """Compute grid size based on number of samples"""
        return int(jnp.sqrt(5 * jnp.sqrt(n_samples)))

    @partial(jit, static_argnums=(0, 1, 2))
    def _initialize_som(self, n_features: int, grid_size: int, key: chex.PRNGKey) -> chex.Array:
        """Initialize SOM grid with random weights"""
        som = jax.random.uniform(key, shape=(grid_size, grid_size, n_features))
        return som

    @partial(jit, static_argnums=(0,))
    def _compute_decay(self, iteration: int, max_iter: int, initial_value: float) -> float:
        """Compute time decay: value * (1 - t/T)"""
        decay_factor = 1.0 - (iteration / max_iter)
        return initial_value * decay_factor

    @partial(jit, static_argnums=(0,))
    def _find_bmu(self, som: chex.Array, sample: chex.Array) -> tuple[int, int]:
        """
        Find Best Matching Unit (BMU) for a sample

        Returns (row, col) of the neuron closest to the sample
        """
        grid_size = som.shape[0]

        # Reshape SOM for batch distance computation
        som_flat = som.reshape(-1, som.shape[2])  # (grid_size^2, n_features)

        # Compute distances
        sample_expanded = sample[None, :]  # (1, n_features)
        D_sq = batch_squared_euclidean(sample_expanded, som_flat)  # (1, grid_size^2)
        D_sq = D_sq.squeeze(0)  # (grid_size^2,)

        # Find minimum
        bmu_idx = jnp.argmin(D_sq)

        # Convert to 2D coordinates
        bmu_row = bmu_idx // grid_size
        bmu_col = bmu_idx % grid_size

        return bmu_row, bmu_col

    @partial(jit, static_argnums=(0,))
    def _manhattan_distance(self, pos1: tuple[int, int], pos2: tuple[int, int]) -> float:
        """Compute Manhattan distance between two grid positions"""
        return jnp.abs(pos1[0] - pos2[0]) + jnp.abs(pos1[1] - pos2[1])

    @partial(jit, static_argnums=(0,))
    def _update_neuron(
        self,
        neuron_weight: chex.Array,
        sample: chex.Array,
        neuron_pos: tuple[int, int],
        bmu_pos: tuple[int, int],
        learning_rate: float,
        neighborhood_range: float
    ) -> chex.Array:
        """Update a single neuron's weight if within neighborhood"""
        # Compute Manhattan distance to BMU
        dist = self._manhattan_distance(neuron_pos, bmu_pos)

        # Update if within neighborhood
        update = jnp.where(
            dist <= neighborhood_range,
            neuron_weight + learning_rate * (sample - neuron_weight),
            neuron_weight
        )

        return update

    @partial(jit, static_argnums=(0,))
    def _update_som(
        self,
        som: chex.Array,
        sample: chex.Array,
        bmu_pos: tuple[int, int],
        learning_rate: float,
        neighborhood_range: float
    ) -> chex.Array:
        """Update all neurons in the SOM based on BMU"""
        grid_size = som.shape[0]

        # Vectorized update over all neurons
        def update_row(row_idx, som_row):
            def update_col(col_idx, neuron):
                neuron_pos = (row_idx, col_idx)
                return self._update_neuron(
                    neuron, sample, neuron_pos, bmu_pos,
                    learning_rate, neighborhood_range
                )

            return jax.vmap(update_col)(jnp.arange(grid_size), som_row)

        updated_som = jax.vmap(update_row)(jnp.arange(grid_size), som)

        return updated_som

    @partial(jit, static_argnums=(0,))
    def _training_step(
        self,
        state: tuple[chex.Array, chex.PRNGKey],
        iteration: int,
        X: chex.Array,
        max_iter: int,
        initial_lr: float,
        initial_radius: float
    ) -> tuple[chex.Array, chex.PRNGKey]:
        """Single training step"""
        som, key = state

        # Compute decay parameters
        learning_rate = self._compute_decay(iteration, max_iter, initial_lr)
        neighborhood_range = jnp.ceil(
            self._compute_decay(iteration, max_iter, initial_radius))

        # Select random sample
        key, subkey = jax.random.split(key)
        sample_idx = jax.random.randint(subkey, (), 0, X.shape[0])
        sample = X[sample_idx]

        # Find BMU
        bmu_row, bmu_col = self._find_bmu(som, sample)

        # Update SOM
        som = self._update_som(som, sample, (bmu_row, bmu_col), learning_rate, neighborhood_range)

        return (som, key)

    def fit(self, X: chex.Array) -> Self:
        """
        Fit SOM model to data

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data

        Returns
        -------
        self
        """
        X = jnp.asarray(X)
        n_samples, n_features = X.shape
        if not isinstance(self.sigma, numbers.Real) or not self.sigma >= 0:
            raise ValueError(f"sigma must be a number >= 0, got {self.sigma!r}")

        # Compute grid size if not provided
        grid_size = self.grid_size if self.grid_size is not None else self._compute_grid_size(n_samples)

        # Compute max_iter if not provided
        max_iter = self.max_iter if self.max_iter is not None else 500 * grid_size * grid_size

        # Initialize random key
        if self.random_state is not None:
            key = jax.random.PRNGKey(self.random_state)
        else:
            key = jax.random.PRNGKey(0)

        # Initialize SOM
        som = self._initialize_som(n_features, grid_size, key)

        # Training loop - use Python loop since we need random sampling each iteration
        # JIT compilation is applied to individual steps
        for iteration in range(max_iter):
            (som, key) = self._training_step(
                (som, key), iteration, X, max_iter, self.learning_rate,
                float(self.sigma))

        self.som_ = som
        self.n_iter_ = max_iter
        self.grid_size_ = grid_size
        # A label map belongs to the map it was made for.
        self.label_map_ = None
        self.classes_ = None
        # Units of the training samples, so that fit_label_map(y) can use them.
        self._fit_bmus = np.asarray(
            self._nearest_unit(som.reshape(-1, som.shape[2]), X))

        return self

    @partial(jit, static_argnums=(0,))
    def _nearest_unit(self, units: chex.Array, X: chex.Array) -> chex.Array:
        """Index into ``units`` (n_units, n_features) of the nearest unit of
        each sample; for the whole map the units are its rows, row by row.

        The units are an argument, not read from ``self``: a compiled
        function keeps what it reads from ``self``, so a model fitted again
        would otherwise go on using its first map.
        """
        return jnp.argmin(batch_squared_euclidean(X, units), axis=1)

    def _units(self) -> chex.Array:
        """The units of the fitted map as rows, row by row of the grid."""
        return self.som_.reshape(-1, self.som_.shape[2])

    def fit_label_map(self, y: chex.Array, X: chex.Array | None = None) -> Self:
        """
        Label the units of the fitted map, for classification

        Every unit takes the label that most of its samples carry, the
        samples whose best matching unit it is; a tie goes to the label
        that sorts first. Units that are the best matching unit of no
        sample stay unlabelled and are not used by ``predict``.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Labels of the samples given to ``fit``, in the same order, or of
            ``X`` when it is given.
        X : array-like of shape (n_samples, n_features), optional
            Labelled samples to label the units with, instead of the samples
            given to ``fit``.

        Returns
        -------
        self
        """
        if self.som_ is None:
            raise ValueError("SOM not fitted. Call fit() first.")

        y = np.asarray(y)
        if X is None:
            bmus = self._fit_bmus
            source = "the samples given to fit()"
        else:
            check_finite(X)
            X = jnp.asarray(X)
            if X.ndim != 2 or X.shape[1] != self.som_.shape[2]:
                raise ValueError(
                    f"X must have shape (n_samples, {self.som_.shape[2]}), "
                    f"got {X.shape}"
                )
            bmus = np.asarray(self._nearest_unit(self._units(), X))
            source = "X"
        if y.ndim != 1 or len(y) != len(bmus):
            raise ValueError(
                f"y must have one label for each of the {len(bmus)} samples "
                f"of {source}, got shape {y.shape}"
            )

        classes, codes = np.unique(y, return_inverse=True)
        n_units = self.som_.shape[0] * self.som_.shape[1]
        votes = np.zeros((n_units, len(classes)), dtype=np.int64)
        np.add.at(votes, (bmus, codes), 1)
        label_map = np.where(votes.sum(axis=1) > 0, votes.argmax(axis=1), -1)

        self.classes_ = classes
        # Index into classes_ for each unit; -1 marks an unlabelled unit.
        self.label_map_ = jnp.asarray(
            label_map.reshape(self.som_.shape[:2]), dtype=jnp.int32)
        return self

    def predict(self, X: chex.Array) -> chex.Array:
        """
        Predict labels for samples (requires fitted label map)

        A sample gets the label of the nearest labelled unit.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to predict

        Returns
        -------
        labels : array of shape (n_samples,)
            Predicted labels
        """
        if self.som_ is None:
            raise ValueError("SOM not fitted. Call fit() first.")
        if self.label_map_ is None:
            raise ValueError("Label map not fitted. Call fit_label_map() first.")

        X = jnp.asarray(X)
        labelled = np.flatnonzero(np.asarray(self.label_map_).ravel() >= 0)
        nearest = np.asarray(self._nearest_unit(self._units()[labelled], X))
        codes = np.asarray(self.label_map_).ravel()[labelled][nearest]
        # As the other classifiers: labels 0..n-1 as a JAX array, any other
        # labels as the original values.
        if np.array_equal(self.classes_, np.arange(len(self.classes_))):
            return jnp.asarray(codes, dtype=jnp.int32)
        return self.classes_[codes]

    def _get_bmu_indices(self, X: chex.Array) -> chex.Array:
        """Get BMU coordinates (row, col) for each sample"""
        flat = self._nearest_unit(self._units(), X)
        grid_cols = self.som_.shape[1]
        return jnp.stack([flat // grid_cols, flat % grid_cols], axis=1)

    def transform(self, X: chex.Array) -> chex.Array:
        """
        Transform data to SOM grid coordinates

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to transform

        Returns
        -------
        coordinates : array of shape (n_samples, 2)
            Grid coordinates (row, col) of BMU for each sample
        """
        if self.som_ is None:
            raise ValueError("SOM not fitted. Call fit() first.")

        X = jnp.asarray(X)
        return self._get_bmu_indices(X)
