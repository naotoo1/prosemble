"""
Saving a model: the distance, continuing the training, smaller files.

This example demonstrates:
- A loaded model predicts like the saved one, with the distance it was
  trained with
- Training continued after loading
- Quantized files: what each storage format costs, checked before saving
"""

import copy
import os
import tempfile

import jax.numpy as jnp

from prosemble.core.distance import manhattan_distance_matrix
from prosemble.core.pipeline import StandardScaler
from prosemble.core.utils import train_test_split_jax
from prosemble.datasets import load_iris_jax
from prosemble.models import GMLVQ, GLVQ

dataset = load_iris_jax()
X_train, X_test, y_train, y_test = train_test_split_jax(
    dataset.input_data, dataset.labels, test_size=0.3, random_seed=0)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

with tempfile.TemporaryDirectory() as folder:
    # --- a model with another distance than the default ---------------
    model = GLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01, random_seed=0,
                 distance_fn=manhattan_distance_matrix)
    model.fit(X_train, y_train)
    path = os.path.join(folder, 'glvq.npz')
    model.save(path)

    loaded = GLVQ.load(path)
    print("Distance of the loaded model is the Manhattan distance:",
          loaded.distance_fn is manhattan_distance_matrix)
    print("Predictions equal those of the saved model:",
          bool(jnp.all(loaded.predict(X_test) == model.predict(X_test))))
    print("Saved with:", loaded.saved_with_)

    # --- training goes on from the file --------------------------------
    loaded.fit(X_train, y_train, resume=True)
    print(f"\nAfter {loaded.n_iter_} more epochs: test accuracy "
          f"{float(jnp.mean(loaded.predict(X_test) == y_test)):.3f}")

    # --- smaller files ---------------------------------------------------
    metric = GMLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01, random_seed=0)
    metric.fit(X_train, y_train)
    reference = metric.predict(X_test)
    path = os.path.join(folder, 'gmlvq.npz')
    metric.save(path)
    print(f"\nFull file: {os.path.getsize(path)} bytes")

    for dtype in ('float16', 'bfloat16', 'int8'):
        # A copy quantized in memory holds the numbers the file would hold
        rounded = copy.deepcopy(metric).quantize(dtype)
        changed = int(jnp.sum(rounded.predict(X_test) != reference))

        metric.save(path, quantize=dtype)          # the model in memory stays as it is
        from_file = GMLVQ.load(path)
        same = bool(jnp.all(from_file.predict(X_test) == rounded.predict(X_test)))
        print(f"{dtype:9s} {os.path.getsize(path)} bytes, "
              f"{changed} of {len(reference)} predictions changed, "
              f"parameters in memory are {from_file.prototypes_.dtype}, "
              f"file predicts like the copy: {same}")
