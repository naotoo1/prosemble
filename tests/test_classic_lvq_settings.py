"""LVQ1, LVQ21 and MedianLVQ refuse the settings their update rules do
not read, instead of ignoring them."""

import numpy as np
import pytest
from sklearn.datasets import load_iris

from prosemble.core.distance import (
    manhattan_distance_matrix, squared_euclidean_distance_matrix,
)
from prosemble.core.callbacks import Callback
from prosemble.models import LVQ1, LVQ21, MedianLVQ

CLASSES = [LVQ1, LVQ21, MedianLVQ]
UNUSED = [
    {'optimizer': 'sgd'},
    {'batch_size': 16},
    {'class_weight': 'balanced'},
    {'lr_scheduler': 'cosine_decay'},
    {'ema_decay': 0.9},
    {'patience': 3},
    {'restore_best': True},
    {'callbacks': [Callback()]},
    {'freeze_params': ['prototypes']},
    {'distance_fn': manhattan_distance_matrix},
]


@pytest.fixture(scope='module')
def data():
    X, y = load_iris(return_X_y=True)
    return X.astype(np.float32), y


@pytest.mark.parametrize('cls', CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize('setting', UNUSED, ids=lambda s: next(iter(s)))
def test_a_setting_the_rule_does_not_read_is_refused(cls, setting, data):
    X, y = data
    name = next(iter(setting))
    with pytest.raises(ValueError, match=name):
        cls(max_iter=2, **setting).fit(X, y)


@pytest.mark.parametrize('cls', CLASSES, ids=lambda c: c.__name__)
def test_set_params_is_checked_too(cls, data):
    X, y = data
    model = cls(max_iter=2)
    model.set_params(ema_decay=0.9)
    with pytest.raises(ValueError, match='ema_decay'):
        model.fit(X, y)


@pytest.mark.parametrize('cls', CLASSES, ids=lambda c: c.__name__)
def test_the_settings_it_reads_still_train(cls, data):
    X, y = data
    model = cls(n_prototypes_per_class=2, max_iter=3, epsilon=1e-5,
                convergence_epochs=2, random_seed=1,
                prototypes_initializer='stratified_random', use_scan=False,
                distance_fn=squared_euclidean_distance_matrix,
                **({'sigma': 0.1} if cls is MedianLVQ else {}))
    assert model.fit(X, y).prototypes_.shape == (6, 4)
    model.set_params(optimizer='sgd')
    with pytest.raises(ValueError, match="optimizer='sgd'"):
        model.fit(X, y)


def test_median_lvq_refuses_lr_and_lvq1_uses_it(data):
    X, y = data
    with pytest.raises(ValueError, match='lr=0.5'):
        MedianLVQ(max_iter=2, lr=0.5).fit(X, y)
    a = LVQ1(max_iter=3, lr=0.01).fit(X, y).prototypes_
    b = LVQ1(max_iter=3, lr=0.5).fit(X, y).prototypes_
    assert not np.allclose(a, b)
