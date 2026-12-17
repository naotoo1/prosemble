"""Balanced accuracy when features are damaged at test time.

GLVQ, GMLVQ and IRMA (its combined classifier) are trained on clean,
standardised data: repeated stratified 5-fold cross-validation (2 repeats),
1 prototype per class, settings fixed and not tuned. The test folds are then
damaged:

- ``noise s``: Gaussian noise of standard deviation ``s`` on every feature;
- ``missing``: k features replaced by their training mean;
- ``corrupted``: k features replaced by Gaussian noise of standard deviation 2.

Which k features: ``random`` (the same for all models, 5 draws per fold), or
``own top``, the k features each model itself relies on most (the diagonal
of its relevance matrix; for GLVQ, which weighs all features alike, random
ones). ``own top`` is the worst case for every model and treats them alike.

    python benchmarks/irma/robustness.py --out results.jsonl
    python benchmarks/irma/robustness.py --summary results.jsonl
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'classification'))
from suite import load  # noqa: E402

DATASETS = ['wdbc', 'ionosphere', 'sonar', 'heart-statlog', 'parkinsons', 'diabetes',
            'climate-model-crashes', 'qsar-biodeg', 'steel-plates-fault', 'wine', 'iris',
            'seeds', 'vehicle', 'segment', 'breast-tissue', 'mfeat-zernike']
MODELS = ['GLVQ', 'GMLVQ', 'IRMA']
CONDITIONS = (['clean'] + [f'noise {s}' for s in (0.5, 1.0, 2.0)]
              + [f'{k} {which} {how}' for how in ('missing', 'corrupted')
                 for which in ('random', 'own top') for k in (1, 3)])
DRAWS = 5


def run(out, datasets):
    import jax
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from prosemble.models import GLVQ, GMLVQ, IRMA
    start = dict(prototypes_initializer='class_conditional_mean', random_seed=0, lr=0.01)
    for name in datasets:
        X, y = load(name)
        rng = np.random.default_rng(0)
        scores = {(c, m): [] for c in CONDITIONS for m in MODELS}
        for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(X, y):
            mean, std = X[a].mean(0), X[a].std(0)
            std[std < 1e-8] = 1
            A, B = (X[a] - mean) / std, (X[b] - mean) / std
            n, d = B.shape
            irma = IRMA(max_iter=100, lr=0.01, cv=3, random_seed=0).fit(A, y[a])
            gmlvq = GMLVQ(max_iter=100, **start).fit(A, y[a])
            models = {'GLVQ': GLVQ(max_iter=200, **start).fit(A, y[a]), 'GMLVQ': gmlvq, 'IRMA': irma}
            relevance = {'GMLVQ': np.diag(np.asarray(gmlvq.lambda_matrix)), 'IRMA': np.asarray(irma.relevances_)}

            def score(condition, damaged):          # damaged: model name -> list of test sets
                for m, model in models.items():
                    scores[condition, m].append(np.mean([
                        balanced_accuracy_score(y[b], np.asarray(model.predict(Z.astype(np.float32))))
                        for Z in damaged[m]]))

            def replaced(features, how):
                Z = B.copy()
                Z[:, features] = 0.0 if how == 'missing' else 2.0 * rng.normal(size=(n, len(features)))
                return Z

            score('clean', {m: [B] for m in MODELS})
            for s in (0.5, 1.0, 2.0):
                sets = [B + s * rng.normal(size=B.shape) for _ in range(DRAWS)]
                score(f'noise {s}', {m: sets for m in MODELS})
            for k in (1, 3):
                k_ = min(k, d - 1)
                picks = [rng.choice(d, k_, replace=False) for _ in range(DRAWS)]
                for how in ('missing', 'corrupted'):
                    sets = [replaced(p, how) for p in picks]
                    score(f'{k} random {how}', {m: sets for m in MODELS})
                    own = {m: [replaced(np.argsort(-relevance[m])[:k_], how) for _ in range(DRAWS)]
                           for m in relevance}
                    score(f'{k} own top {how}', {**own, 'GLVQ': sets})
            jax.clear_caches()                     # one compilation per data shape
        row = {'dataset': name, 'classes': int(y.max() + 1), 'features': int(X.shape[1]),
               **{f'{c} | {m}': float(np.mean(v)) for (c, m), v in scores.items()}}
        with open(out, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(name, {m: round(row[f'clean | {m}'], 3) for m in MODELS}, flush=True)


def summary(path):
    from scipy.stats import wilcoxon
    with open(path) as f:
        rows = list(map(json.loads, f))
    print(f'{len(rows)} datasets. Mean balanced accuracy; IRMA against GMLVQ: datasets better / worse, '
          'two-sided Wilcoxon signed-rank p.\n')
    print('| Test data | GLVQ | GMLVQ | IRMA | IRMA better / worse than GMLVQ | p |')
    p_values = []
    print('|---|---|---|---|---|---|')
    for c in CONDITIONS:
        table = np.array([[r[f'{c} | {m}'] for m in MODELS] for r in rows])
        diff = np.round(table[:, 2] - table[:, 1], 6)
        p = wilcoxon(diff).pvalue if diff.any() else 1.0
        print(f'| {c} | ' + ' | '.join(f'{v:.3f}' for v in table.mean(0))
              + f' | {(diff > 0).sum()} / {(diff < 0).sum()} | {p:.3f} |')
        p_values.append(p)
    # Holm: the smallest p times the number of rows, the next times one less, kept monotone
    adjusted, largest = {}, 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        largest = max(largest, min(1.0, p_values[index] * (len(p_values) - rank)))
        adjusted[CONDITIONS[index]] = largest
    print(f'\nHolm-adjusted p over the {len(CONDITIONS)} rows: '
          + ', '.join(f'{c} {adjusted[c]:.3f}' for c in CONDITIONS))


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out')
    parser.add_argument('--summary', metavar='RESULTS')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    args = parser.parse_args()
    summary(args.summary) if args.summary else run(args.out, args.datasets.split(','))
