"""GLVQ in the original space, a GMLVQ subspace and an IRMA subspace.

Follows Table 1 of Lövdal & Biehl (2024): balanced accuracy over repeated
stratified 50/50 splits, for 1, 2 and 3 prototypes per class. The GMLVQ
subspace holds 99 % of the trace of its relevance matrix. As in the paper,
the number of IRMA dimensions is the best one on the test data, which is
slightly optimistic.

    python benchmarks/irma/subspace.py wdbc
    python benchmarks/irma/subspace.py segment
"""

import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'classification'))
from suite import load  # noqa: E402

ROUNDS = 8


def main(name, repeats, max_iter):
    import jax
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedShuffleSplit
    from prosemble.models import GLVQ
    from prosemble.models.irma import _leading_directions, _projector, _RoundGMLVQ
    X, y = load(name)
    X = X[:, X.std(0) > 0]
    d = X.shape[1]
    scores = {}
    trainer = _RoundGMLVQ(max_iter=max_iter, lr=0.01, prototypes_initializer='class_conditional_mean')
    splits = StratifiedShuffleSplit(repeats, test_size=0.5, random_state=0).split(X, y)
    for r, (a, b) in enumerate(splits):
        mean, std = X[a].mean(0), X[a].std(0)
        std[std == 0] = 1
        A, B = ((X[i] - mean) / std for i in (a, b))

        def glvq(P, n):
            model = GLVQ(n_prototypes_per_class=n, max_iter=300, lr=0.02, random_seed=r,
                         prototypes_initializer='stratified_random' if n > 1 else 'class_conditional_mean')
            P = P.astype(np.float32)
            return balanced_accuracy_score(y[b], np.asarray(model.fit(A @ P, y[a]).predict(B @ P)))

        found = np.zeros((d, 0))
        for k in range(ROUNDS):
            trainer._projector = _projector(found)
            trainer.fit(A, y[a])
            scores.setdefault(('round', k), []).append(
                balanced_accuracy_score(y[b], np.asarray(trainer.predict(B))))
            if k == 0:
                gmlvq = _leading_directions(trainer.omega_, found, 0.99)[0]
            found = np.c_[found, _leading_directions(trainer.omega_, found, 1)[0]]
        for n in (1, 2, 3):
            scores.setdefault(('original', n), []).append(glvq(np.eye(d), n))
            scores.setdefault(('GMLVQ', n), []).append(glvq(gmlvq, n))
            for k in range(1, ROUNDS + 1):
                scores.setdefault((k, n), []).append(glvq(found[:, :k], n))
        if r % 5 == 4:
            jax.clear_caches()
    show = lambda key: f'{np.mean(scores[key]):.3f} ({np.std(scores[key]):.2f})'
    print(f'{name}, {repeats} splits, {max_iter} iterations per round')
    print('balanced accuracy of the rounds:', ' '.join(f"{np.mean(scores['round', k]):.2f}" for k in range(ROUNDS)))
    print('| Prototypes per class | Original | GMLVQ | IRMA | Dimensions |\n|---|---|---|---|---|')
    for n in (1, 2, 3):
        best = max(range(1, ROUNDS + 1), key=lambda k: np.mean(scores[k, n]))
        print(f"| {n} | {show(('original', n))} | {show(('GMLVQ', n))} | {show((best, n))} | {best} |")


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('dataset')
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--max-iter', type=int, default=50)
    args = parser.parse_args()
    main(args.dataset, args.repeats, args.max_iter)
