"""Train every model of the installed prosemble and record how good it is.

Run once with the last release installed and once with the new version, then
compare the two files with ``compare.py``. One JSON line per model and
dataset, with one score per seed:

* classifiers: accuracy on a held-out 40 %;
* one-class models: balanced accuracy of normal against outlier, held-out;
* clustering models and maps: adjusted Rand index with the class labels
  (``SOM`` predicts labels and is scored as a classifier).

Every model runs with its own defaults, except for the settings in
``settings``: the sizes, the seed and the number of iterations.
"""

import argparse
import importlib
import inspect
import json
import pkgutil
import warnings

import jax
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, balanced_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import scale

import prosemble.models
from prosemble.core.manifolds import SO
from prosemble.models import SupervisedPrototypeModel


def model_classes():
    """Every public model class, by name."""
    found = {}
    for info in pkgutil.walk_packages(prosemble.models.__path__, 'prosemble.models.'):
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if (inspect.isclass(value) and value.__module__ == module.__name__
                    and hasattr(value, 'fit') and hasattr(value, 'predict')
                    and not name.startswith('_') and 'Mixin' not in name
                    and not inspect.isabstract(value)
                    and value is not SupervisedPrototypeModel):
                found[name] = value
    return dict(sorted(found.items()))


def accepted_settings(cls):
    names = set()
    for base in cls.__mro__:
        if '__init__' in vars(base):
            names |= set(inspect.signature(base.__init__).parameters)
    return names - {'self', 'args', 'kwargs'}


def rotation(vector):
    """Rotation matrix of a rotation vector (Rodrigues' formula)."""
    angle = np.linalg.norm(vector)
    x, y, z = vector / angle
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def datasets(name, accepted, supervised):
    """The datasets for a model: ``{dataset name: (X, y)}``."""
    rng = np.random.default_rng(1)
    if name.startswith('SoftDTW') or 'Alignment' in name:
        # one bump per series, at a random time: narrow, wide or downward
        t = np.linspace(0, 1, 20)
        y = np.arange(90) % 3
        width, sign = np.array([.04, .12, .04])[y], np.array([1, 1, -1])[y]
        at = .3 + .3 * rng.random(90)
        X = sign[:, None] * np.exp(-((t - at[:, None]) / width[:, None]) ** 2)
        return {'series': (X + .15 * rng.normal(size=X.shape), y)}
    if 'manifold' in accepted:
        y = np.arange(120) % 3
        centres = [rotation(np.array(v)) for v in ([.1, .2, .1], [1.2, .3, 0.], [0., 1., 1.])]
        X = np.stack([centres[c] @ rotation(.45 * rng.normal(size=3)) for c in y])
        return {'rotations': (X if name == 'RiemannianNeuralGas' else X.reshape(120, 9), y)}
    if 'input_shape' in accepted:
        X, y = load_digits(n_class=3, return_X_y=True)
        return {'digits': (X[:240] / 16., y[:240])}
    iris, wine, cancer = (
        load(return_X_y=True) for load in (load_iris, load_wine, load_breast_cancer))
    corner = np.arange(240) % 4
    corners = np.array([[0, 0], [5, 5], [0, 5], [5, 0]])[corner] + rng.normal(size=(240, 2))
    return {
        'iris': (scale(iris[0]), iris[1]),
        'wine': (scale(wine[0]), wine[1]),
        'cancer': (scale(cancer[0])[:300], cancer[1][:300]),
        # four groups; the two classes are the opposite corners
        'corners': (corners, (corner > 1).astype(int) if supervised else corner),
    }


def settings(name, accepted, n_classes, n_features, one_class, supervised, seed):
    chosen = dict(
        max_iter=60, random_seed=seed,
        n_classes=n_classes, n_clusters=n_classes, n_prototypes_per_class=2,
        n_prototypes=4 if one_class else 2 * n_classes if supervised else n_classes,
        input_dim=n_features, latent_dim=2, subspace_dim=1,
        grid_height=1, grid_width=n_classes,
        manifold=SO(3), input_shape=(8, 8, 1), target_label=0)
    if name == 'MedianLVQ':
        chosen['sigma'] = 0.1       # has no default
    return {key: value for key, value in chosen.items() if key in accepted}


def build(cls, used):
    """The model, without the settings of a base class that *cls* refuses."""
    while True:
        try:
            return cls(**used)
        except TypeError as error:
            refused = [key for key in used
                       if f"'{key}'" in str(error) and 'argument' in str(error)]
            if not refused:
                raise
            for key in refused:
                del used[key]


def score(model, X, y, one_class, supervised, seed):
    if not supervised:
        model.fit(X)
        if hasattr(model, 'fit_label_map'):
            model.fit_label_map(y)
            return accuracy_score(y, np.asarray(model.predict(X)))
        return adjusted_rand_score(y, np.asarray(model.predict(X)))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.4, random_state=seed, stratify=y)
    if not one_class:
        model.fit(X_train, y_train)
        return accuracy_score(y_test, np.asarray(model.predict(X_test)))
    # class 0 is normal, every other class an outlier
    model.fit(X_train, (y_train != 0).astype(int))
    # OCAlignmentDensity answers 1 for normal and -1 for outlier
    normal = 1 if 'Alignment' in type(model).__name__ else 0
    return balanced_accuracy_score(y_test == 0, np.asarray(model.predict(X_test)) == normal)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--out', required=True, help='JSON-lines file to append to')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--models', nargs='*', help='only these models')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    warnings.simplefilter('ignore')
    print(f'prosemble {prosemble.__version__} from {prosemble.__path__[0]}')

    chosen = {name: cls for name, cls in model_classes().items()
              if not args.models or name in args.models}
    unknown = set(args.models or ()) - set(chosen)
    if unknown:
        parser.error(f'no such model in this version: {sorted(unknown)}')
    with open(args.out, 'a') as out:
        for name in list(chosen)[args.shard::args.shards]:
            cls = chosen[name]
            accepted = accepted_settings(cls)
            one_class = name.startswith(('OC', 'SVQOCC'))
            supervised = (issubclass(cls, SupervisedPrototypeModel)
                          or 'y' in inspect.signature(cls.fit).parameters)
            for dataset, (X, y) in datasets(name, accepted, supervised).items():
                X = np.asarray(X, np.float32)
                line = dict(model=name, dataset=dataset, scores=[], error=None)
                for seed in range(args.seeds):
                    used = settings(name, accepted, len(set(y)), X.shape[-1],
                                    one_class, supervised, seed)
                    try:
                        line['scores'].append(float(
                            score(build(cls, used), X, y, one_class, supervised, seed)))
                    except Exception as error:              # noqa: BLE001
                        line['error'] = f'{type(error).__name__}: {str(error)[:200]}'
                        break
                line['settings'] = sorted(used)
                out.write(json.dumps(line) + '\n')
                out.flush()
            jax.clear_caches()


if __name__ == '__main__':
    main()
