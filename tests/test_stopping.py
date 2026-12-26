"""When training ends: convergence over several epochs, and patience.

Up to 2.5.0 training ended at the first epoch whose loss changed by less
than ``epsilon``. With Adam such an epoch occurs by chance while the loss
is still falling, and ``patience`` ended at the same epoch whatever its
value.
"""

import inspect

import numpy as np
import pytest

import prosemble.models as models
from prosemble.datasets import load_iris_jax
from prosemble.models import GLVQ, GMLVQ, LVQ1
from prosemble.models.prototype_base import SupervisedPrototypeModel

SUPERVISED = sorted({c for c in vars(models).values()
                     if inspect.isclass(c) and issubclass(c, SupervisedPrototypeModel)},
                    key=lambda c: c.__name__)


@pytest.fixture(scope='module')
def iris():
    data = load_iris_jax()
    return data.input_data, data.labels


def first_run_of_quiet_epochs(losses, epsilon, epochs, dtype):
    """Epoch (from 1) that completes `epochs` changes below epsilon in a row."""
    losses = np.asarray(losses, dtype=dtype)
    quiet = np.abs(np.diff(losses)) < dtype(epsilon)
    run = 0
    for index, is_quiet in enumerate(quiet):
        run = run + 1 if is_quiet else 0
        if run >= epochs:
            return index + 2
    return len(losses)


def first_epoch_without_new_best(losses, epsilon, patience):
    """Epoch (from 1) after which `patience` epochs brought no new best."""
    for n in range(patience + 1, len(losses) + 1):
        best = min(losses[:n - patience])
        if all(loss >= best - epsilon for loss in losses[n - patience:n]):
            return n
    return len(losses)


# --------------------------------------------------------------- the rule
def test_one_small_step_between_large_ones_is_not_convergence():
    model = GLVQ(epsilon=1e-6)
    falling = [1.0, 0.9, 0.8, 0.8 - 5e-7, 0.7, 0.6]
    assert not model._check_converged(falling)
    assert GLVQ(epsilon=1e-6, convergence_epochs=1)._check_converged(falling[:4])


def test_five_small_steps_in_a_row_are_convergence():
    model = GLVQ(epsilon=1e-6)
    still = [1.0, 0.5] + [0.5 - 1e-7 * i for i in range(1, 6)]
    assert not model._check_converged(still[:-1])        # four small steps
    assert model._check_converged(still)                 # five


def test_none_never_converges():
    assert not GLVQ(convergence_epochs=None)._check_converged([0.5] * 50)


def test_patience_counts_the_epochs_since_the_last_new_best():
    model = GLVQ(epsilon=1e-6)
    # still falling, with one small step: the defect of 2.5.0 stopped here
    assert not model._check_patience([1.0, 0.9, 0.8, 0.8 - 5e-7, 0.7], 3)
    rising = [1.0, 0.5, 0.6, 0.7, 0.8]
    assert not model._check_patience(rising[:4], 3)      # two epochs without a new best
    assert model._check_patience(rising, 3)              # three


@pytest.mark.parametrize('value', [0, -1, 2.5, True, 'five'])
def test_a_number_of_epochs_that_makes_no_sense_is_refused(value):
    with pytest.raises(ValueError, match='convergence_epochs'):
        GLVQ(convergence_epochs=value)
    with pytest.raises(ValueError, match='patience'):
        GLVQ(patience=value)


# ------------------------------------------- every loop follows the rule
LOOPS = {
    'compiled': dict(),
    'python': dict(use_scan=False),
    'compiled, mini-batches': dict(batch_size=50),
    'python, mini-batches': dict(batch_size=50, use_scan=False),
}


@pytest.mark.parametrize('loop', LOOPS)
def test_training_ends_where_the_rule_says(iris, loop):
    X, y = iris
    epsilon = 1e-3 if 'mini' in loop else 1e-4
    settings = dict(n_prototypes_per_class=1, max_iter=300, lr=0.01, random_seed=0,
                    epsilon=epsilon, **LOOPS[loop])
    # the compiled loops compare in float32, the Python loops in float64
    dtype = np.float64 if 'python' in loop else np.float32

    free = GLVQ(convergence_epochs=None, **settings).fit(X, y)
    assert free.n_iter_ == 300
    losses = np.asarray(free.loss_history_)
    one = first_run_of_quiet_epochs(losses, epsilon, 1, dtype)
    five = first_run_of_quiet_epochs(losses, epsilon, 5, dtype)
    assert one < five < 300, 'the data must separate the two rules for this test to say anything'

    assert GLVQ(convergence_epochs=1, **settings).fit(X, y).n_iter_ == one
    by_default = GLVQ(**settings).fit(X, y)
    assert by_default.n_iter_ == five
    # the model is the one of the free run at that epoch: same losses up to there,
    # up to float32 rounding, because the two fits are separately compiled programs
    np.testing.assert_allclose(np.asarray(by_default.loss_history_)[:five], losses[:five], rtol=1e-5)


def test_patience_ends_training_after_that_many_epochs_without_a_new_best(iris):
    X, y = iris
    settings = dict(n_prototypes_per_class=1, max_iter=400, lr=0.05, random_seed=0,
                    epsilon=1e-4, convergence_epochs=None)
    losses = [float(v) for v in GLVQ(**settings, use_scan=False).fit(X, y).loss_history_]
    short = first_epoch_without_new_best(losses, 1e-4, 3)
    long = first_epoch_without_new_best(losses, 1e-4, 15)
    assert short < long < 400, 'the data must separate the two values for this test to say anything'
    assert GLVQ(patience=3, **settings).fit(X, y).n_iter_ == short
    assert GLVQ(patience=15, **settings).fit(X, y).n_iter_ == long


def test_the_classes_with_their_own_loop_follow_the_rule(iris):
    X, y = iris
    settings = dict(n_prototypes_per_class=1, max_iter=200, lr=0.05, random_seed=0, epsilon=1e-3)
    losses = np.asarray(LVQ1(convergence_epochs=None, **settings).fit(X, y).loss_history_)
    one = first_run_of_quiet_epochs(losses, 1e-3, 1, np.float64)
    five = first_run_of_quiet_epochs(losses, 1e-3, 5, np.float64)
    assert one < five < 200, 'the data must separate the two rules for this test to say anything'
    assert LVQ1(convergence_epochs=1, **settings).fit(X, y).n_iter_ == one
    assert LVQ1(**settings).fit(X, y).n_iter_ == five


# ------------------------------------------------ the setting everywhere
@pytest.mark.parametrize('cls', SUPERVISED, ids=lambda c: c.__name__)
def test_every_supervised_class_has_the_setting_with_the_same_default(cls):
    settings = cls._constructor_parameters()         # what get_params and clone go by
    assert settings['convergence_epochs'] == 5
    assert settings['patience'] is None


@pytest.mark.parametrize('change', [dict(convergence_epochs=1), dict(epsilon=1e-2),
                                    dict(lr=0.1), dict(max_iter=40)])
def test_a_setting_changed_after_a_fit_is_used_by_the_next_fit(iris, change):
    """The compiled loop is cached per model: it must not keep the old settings."""
    X, y = iris
    first = dict(n_prototypes_per_class=1, max_iter=300, lr=0.01, random_seed=0, epsilon=1e-4)
    fresh = GMLVQ(**{**first, **change}).fit(X, y)
    reused = GMLVQ(**first).fit(X, y)
    reused.set_params(**change).fit(X, y)
    assert reused.n_iter_ == fresh.n_iter_
    np.testing.assert_array_equal(np.asarray(reused.prototypes_), np.asarray(fresh.prototypes_))


def test_the_setting_is_kept_in_a_saved_model(iris, tmp_path):
    X, y = iris
    model = GLVQ(max_iter=20, convergence_epochs=3).fit(X, y)
    path = str(tmp_path / 'model.npz')
    model.save(path)
    assert GLVQ.load(path).convergence_epochs == 3
