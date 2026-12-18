"""
Iterated Relevance Matrix Analysis (IRMA) on the wine data.

A GMLVQ shows the features it uses. IRMA trains one GMLVQ after another,
each forbidden to use the directions found before, and so shows every
feature that carries class information.

This example demonstrates:
- The balanced accuracy and the relevance profile of each round
- Relevances with their standard deviation over the cross-validation folds
- The relevances of all rounds together, next to those of the first round
- The classifier of a single round
"""

import jax.numpy as jnp
import numpy as np
from sklearn.datasets import load_wine

from prosemble.core.pipeline import StandardScaler
from prosemble.models import IRMA

data = load_wine()
names = [name.replace('od280/od315_of_diluted_wines', 'OD280/OD315').replace('_', ' ')
         for name in data.feature_names]

# Relevances are comparable only between features on the same scale
X = StandardScaler().fit_transform(jnp.asarray(data.data, dtype=jnp.float32))
y = jnp.asarray(data.target)

# IRMA: rounds until the balanced accuracy is no longer above chance
print("Training IRMA (each round is cross-validated)...")
model = IRMA(max_rounds=6, random_seed=0)
model.fit(X, y)

print("\nBalanced accuracy of the rounds:",
      np.round(np.asarray(model.round_accuracies_), 3))
print("p-values against chance:        ",
      " ".join(f"{float(p):.2g}" for p in model.round_p_values_))

relevances = 100 * np.asarray(model.round_relevances_)
spread = 100 * np.asarray(model.round_relevances_std_)
for r in range(relevances.shape[0]):
    leading = np.argsort(-relevances[r])[:3]
    print(f"\nRound {r + 1}, leading features (percent ± std over the folds):")
    for i in leading:
        print(f"  {names[i]:20s} {relevances[r, i]:5.1f} ± {spread[r, i]:.1f}")

# All rounds together against round 1, which is a GMLVQ with nothing blocked
combined = np.asarray(model.relevances_)
combined = 100 * combined / combined.sum()
print("\nRelevance in percent:    round 1   all rounds")
for i in np.argsort(-combined):
    print(f"  {names[i]:20s} {relevances[0, i]:8.1f} {combined[i]:12.1f}")

print(f"\nBalanced accuracy of the combined classifier: "
      f"{float(model.combined_accuracy_):.3f}")

# The classifier of one round is a GMLVQ of its own (rounds count from 1)
second = model.round_model(2)
print(f"Training accuracy of the classifier of round 2: "
      f"{float(jnp.mean(second.predict(X) == y)):.3f}")

# Coordinates of the samples along the directions
print("Samples projected on the directions:", model.transform(X).shape)
