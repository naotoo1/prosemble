"""
Cross-validation and hyperparameter search on the Iris data.

This example demonstrates:
- Cross-validation with a scaler inside every fold (Pipeline)
- Repeated stratified folds and the balanced accuracy as score
- A random search over a continuous learning rate
- Nested cross-validation: the accuracy of the tuned model on new data
"""

import numpy as np
from scipy.stats import loguniform

from prosemble.core.model_selection import (
    RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
    cross_val_score, nested_cross_val_score,
)
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import GLVQ

dataset = load_iris_jax()
X, y = dataset.input_data, dataset.labels

# The scaler is fitted on the training part of each fold only
pipe = Pipeline([
    ('scale', StandardScaler()),
    ('model', GLVQ(n_prototypes_per_class=1, max_iter=50, lr=0.01, random_seed=0)),
])

# Five stratified folds
scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, random_seed=0))
print(f"5 folds:           accuracy {float(scores.mean()):.3f} "
      f"± {float(scores.std()):.3f}")

# The same, repeated three times with other folds, scored by balanced accuracy
scores = cross_val_score(pipe, X, y, cv=RepeatedStratifiedKFold(5, 3, random_seed=0),
                         scoring='balanced_accuracy')
print(f"3 x 5 folds:       balanced accuracy {float(scores.mean()):.3f} "
      f"± {float(scores.std()):.3f} over {len(scores)} folds")

# Random search: eight settings, the learning rate drawn between 0.001 and 0.1
search = RandomizedSearchCV(
    pipe,
    {'model__n_prototypes_per_class': [1, 2, 3],
     'model__lr': loguniform(1e-3, 1e-1)},
    n_iter=8, cv=StratifiedKFold(3, random_seed=0), random_seed=0,
)
search.fit(X, y)
print(f"\nRandom search:     best setting {search.best_params_}")
print(f"                   its score on the search folds {search.best_score_:.3f}")

# That score chose the setting, so it is too good to report. Nested
# cross-validation keeps every test fold away from the search.
result = nested_cross_val_score(
    pipe,
    {'model__n_prototypes_per_class': [1, 2],
     'model__lr': [0.01, 0.05]},
    X, y,
    outer_cv=StratifiedKFold(5, random_seed=0),
    inner_cv=StratifiedKFold(3, random_seed=0),
)
print(f"\nNested CV:         accuracy {float(np.mean(result.scores)):.3f} "
      f"(the number to report)")
print("                   settings chosen in the outer folds:")
for params in result.best_params:
    print(f"                     {params}")
