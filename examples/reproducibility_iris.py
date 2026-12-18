"""
Reproducibility: fingerprints, the record of a run, comparing two models.

This example demonstrates:
- The same seed gives bit-identical parameters; the fingerprint shows it
- The record of a run: versions, settings, fingerprints of model and data
- How far two models are apart when they are not identical
"""

import json
import tempfile
from pathlib import Path

from prosemble.core import (
    compare_models, data_fingerprint, model_fingerprint, run_record, save_run_record,
)
from prosemble.core.utils import train_test_split_jax
from prosemble.datasets import load_iris_jax
from prosemble.models import GMLVQ

dataset = load_iris_jax()
X_train, X_test, y_train, y_test = train_test_split_jax(
    dataset.input_data, dataset.labels, test_size=0.3, random_seed=0)


def train(seed):
    model = GMLVQ(n_prototypes_per_class=2, max_iter=100, lr=0.01, random_seed=seed,
                  prototypes_initializer='stratified_random')
    return model.fit(X_train, y_train)


first, again, other = train(0), train(0), train(1)

# Same seed, same machine: the same numbers, bit for bit
print("Fingerprint, seed 0:      ", model_fingerprint(first)[:16])
print("Fingerprint, seed 0 again:", model_fingerprint(again)[:16])
print("Fingerprint, seed 1:      ", model_fingerprint(other)[:16])
print("Fingerprint of the data:  ", data_fingerprint(X_train, y_train)[:16])

# A fingerprint says "not identical"; compare_models says how far apart
for name, second in (("seed 0 again", again), ("seed 1", other)):
    result = compare_models(first, second, X_test)
    print(f"\nSeed 0 against {name}:")
    print(f"  identical parameters:      {result.identical}")
    print(f"  largest difference:        {result.max_difference:.3g}")
    print(f"  share of equal predictions {result.agreement:.3f}")

# The record of the run, as JSON next to the results
accuracy = float((first.predict(X_test) == y_test).mean())
record = run_record(first, X_train, y_train, extra={'test_accuracy': accuracy})
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / 'run.json'
    save_run_record(record, path)
    stored = json.loads(path.read_text())

print("\nThe record holds:", ", ".join(sorted(stored)))
print("  prosemble", stored['environment']['packages']['prosemble'])
print("  model class:", stored['model']['class'])
print("  test accuracy:", stored['extra']['test_accuracy'])
