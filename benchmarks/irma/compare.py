"""Balanced accuracy of IRMA's classifier against GMLVQ and GLVQ.

Repeated stratified 5-fold cross-validation (2 repeats) on 16 OpenML
datasets, features standardised on the training folds, fixed settings,
nothing tuned.

    python benchmarks/irma/compare.py --out results.jsonl
    python benchmarks/irma/compare.py --summary results.jsonl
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
METHODS = ['GLVQ', 'GMLVQ', 'IRMA', 'IRMA subspace + GLVQ']
REFERENCE = 'GMLVQ'


def run(out, datasets):
    import jax
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import RepeatedStratifiedKFold
    from prosemble.models import GLVQ, GMLVQ, IRMA
    init = dict(prototypes_initializer='class_conditional_mean', random_seed=0, lr=0.01)
    for name in datasets:
        X, y = load(name)
        scores = {m: [] for m in METHODS}
        for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(X, y):
            mean, std = X[a].mean(0), X[a].std(0)
            std[std < 1e-8] = 1
            A, B = (X[a] - mean) / std, (X[b] - mean) / std
            irma = IRMA(max_iter=100, lr=0.01, cv=3, random_seed=0).fit(A, y[a])
            predictions = {
                'GLVQ': GLVQ(max_iter=200, **init).fit(A, y[a]).predict(B),
                'GMLVQ': GMLVQ(max_iter=100, **init).fit(A, y[a]).predict(B),
                'IRMA': irma.predict(B),
                'IRMA subspace + GLVQ': GLVQ(max_iter=200, **init).fit(
                    irma.transform(A), y[a]).predict(irma.transform(B)),
            }
            for m, p in predictions.items():
                scores[m].append(balanced_accuracy_score(y[b], np.asarray(p)))
        row = {'dataset': name, 'classes': int(y.max() + 1),
               **{m: float(np.mean(s)) for m, s in scores.items()}}
        with open(out, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(row, flush=True)
        jax.clear_caches()                     # one compilation per data shape


def summary(path):
    from scipy.stats import wilcoxon
    with open(path) as f:
        rows = sorted(map(json.loads, f), key=lambda r: (r['classes'], r['dataset']))
    print('| Dataset | Classes | ' + ' | '.join(METHODS) + ' |')
    print('|---|---' + '|---' * len(METHODS) + '|')
    for r in rows:
        print(f"| {r['dataset']} | {r['classes']} | " + ' | '.join(f'{r[m]:.3f}' for m in METHODS) + ' |')
    for label, part in (('two classes', [r for r in rows if r['classes'] == 2]),
                        ('more than two', [r for r in rows if r['classes'] > 2]), ('all', rows)):
        print(f'| **Mean, {label}** | | ' + ' | '.join(f'{np.mean([r[m] for r in part]):.3f}' for m in METHODS) + ' |')
        for m in METHODS:
            d = np.round([r[m] - r[REFERENCE] for r in part], 6)
            if d.any():
                print(f'    {label}: {m} - {REFERENCE}: {d.mean():+.3f}, better/equal/worse '
                      f'{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}, Wilcoxon p = {wilcoxon(d).pvalue:.3f}')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out')
    parser.add_argument('--summary', metavar='RESULTS')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    args = parser.parse_args()
    summary(args.summary) if args.summary else run(args.out, args.datasets.split(','))
