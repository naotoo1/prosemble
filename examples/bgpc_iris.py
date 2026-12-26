"""
Basic Graded Possibilistic Clustering example using Iris Data with JAX.

This example demonstrates BGPC with pure JAX implementation.
"""

import jax.numpy as jnp
from prosemble.datasets import load_iris_jax
from prosemble.core.utils import train_test_split_jax, accuracy_score_jax
from prosemble.models import BGPC

# Load data (JAX arrays directly)
dataset = load_iris_jax()
X, y = dataset.input_data, dataset.labels

# Train/test split (JAX-native)
X_train, X_test, y_train, y_test = train_test_split_jax(
    X, y, test_size=0.3, random_seed=42
)

# Scale the features to [0, 1] with the training data; the defaults of
# beta_init and beta_final are meant for this range
low, high = X_train.min(axis=0), X_train.max(axis=0)
X_train = (X_train - low) / (high - low)
X_test = (X_test - low) / (high - low)

print(f"Dataset: {X.shape}")
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Setup BGPC model
bgpc = BGPC(
    n_clusters=3,
    random_state=42
)

# Fit model (unsupervised)
print("\nTraining BGPC...")
bgpc.fit(X_train)

# Results
print(f"\nTraining iterations: {bgpc.n_iter_}")

# Predictions
train_pred = bgpc.predict(X_train)
test_pred = bgpc.predict(X_test)

# The numbers of the clusters are arbitrary: give each cluster the label
# that most of its training samples have
votes = jnp.zeros((3, 3)).at[train_pred, y_train].add(1)
cluster_label = votes.argmax(axis=1)
train_pred, test_pred = cluster_label[train_pred], cluster_label[test_pred]

# Accuracy
train_acc = accuracy_score_jax(y_train, train_pred)
test_acc = accuracy_score_jax(y_test, test_pred)

print(f"\nTrain accuracy: {train_acc:.2%}")
print(f"Test accuracy: {test_acc:.2%}")
print(f"Centroids shape: {bgpc.centroids_.shape}")
