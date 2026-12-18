"""
A study: several models on several datasets, kept on disk and continued.

This example demonstrates:
- A grid of datasets, models, folds and seeds as one study
- Stopping a study and continuing it: finished runs are not trained again
- The table of scores, one row per dataset and one column per model
- The corrected resampled t-test for two models on one dataset
- The stored predictions of a run
"""

import tempfile

import numpy as np

from prosemble.core import Study
from prosemble.core.evaluation import confusion_matrix
from prosemble.core.model_selection import StratifiedKFold
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.datasets import load_breast_cancer_jax, load_iris_jax
from prosemble.models import GLVQ, GMLVQ


def iris():
    data = load_iris_jax()
    return np.asarray(data.input_data), np.asarray(data.labels)


def breast_cancer():
    data = load_breast_cancer_jax()
    return np.asarray(data.input_data), np.asarray(data.labels)


def scaled(model):
    return Pipeline([('scale', StandardScaler()), ('model', model)])


# A real study keeps its folder; this example uses one that is removed at the end
with tempfile.TemporaryDirectory() as folder:
    study = Study(
        'lvq-comparison', folder,
        datasets={'iris': iris, 'breast-cancer': breast_cancer},
        models={'glvq': scaled(GLVQ(max_iter=50, lr=0.01)),
                'gmlvq': scaled(GMLVQ(max_iter=50, lr=0.01))},
        cv=StratifiedKFold(5, random_seed=0),
        seeds=[0, 1],
    )

    # 2 datasets x 2 models x 5 folds x 2 seeds = 40 runs. Stop after 12 ...
    print("First call: ", study.run(max_runs=12))
    # ... and continue: the 12 finished runs are read from disk
    print("Second call:", study.run())
    print("Third call: ", study.run())

    table = study.score_table('balanced_accuracy')
    print("\nBalanced accuracy, mean over folds and seeds")
    print(f"{'':15s}" + "".join(f"{name:>10s}" for name in table.models))
    for dataset, row in zip(table.datasets, np.asarray(table.table)):
        print(f"{dataset:15s}" + "".join(f"{value:10.4f}" for value in row))

    # Folds share training samples: the test accounts for that
    for dataset in table.datasets:
        result = study.compare(dataset, 'gmlvq', 'glvq', 'balanced_accuracy')
        print(f"\ngmlvq against glvq on {dataset}: "
              f"difference {result.mean_difference:+.4f}, "
              f"t = {result.statistic:.2f}, p = {result.p_value:.3f}")

    # Every run keeps its predictions, so other scores need no new training
    stored = study.predictions('iris', 'gmlvq', split=0, seed=0)
    matrix = confusion_matrix(stored['y_true'], stored['y_pred'])
    print("\nRecall per class of one stored run:", np.round(np.asarray(matrix.recall), 3))
