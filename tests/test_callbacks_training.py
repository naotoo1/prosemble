"""Callbacks in the training loops of the supervised models, and AccuracyHistory.

A callback only observes: the model must end with the same parameters as
without it, full batch and with mini-batches, and the callback must be
told about every epoch.
"""
import numpy as np
import pytest

from prosemble.core.callbacks import AccuracyHistory, Callback
from prosemble.core.utils import balanced_accuracy_score_jax
from prosemble.datasets import load_iris_jax
from prosemble.models import (
    CBC, CELVQ, FCM, GLVQ, GMLVQ, GRLVQ, GTLVQ, LGMLVQ, OCDKRSLVQ, RSLVQ, SRNG,
)

LOOPS = {'full batch': {}, 'mini-batches': {'batch_size': 32}}
# CBC keeps its parameters under other names and used to fail with any callback
FAMILIES = [GLVQ, GRLVQ, GMLVQ, LGMLVQ, GTLVQ, RSLVQ, CELVQ, SRNG, CBC]


@pytest.fixture(scope='module')
def iris():
    data = load_iris_jax()
    X, y = np.asarray(data.input_data, dtype=np.float32), np.asarray(data.labels)
    return X[::2], y[::2], X[1::2], y[1::2]


def _arrays(model):
    return {name: np.asarray(value) for name, value in model._get_fitted_arrays().items()}


def _assert_same_model(a, b):
    a, b = _arrays(a), _arrays(b)
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


class _Recorder(Callback):
    def __init__(self):
        self.starts, self.ends, self.infos = 0, 0, []

    def on_fit_start(self, model, X):
        self.starts += 1

    def on_iteration_end(self, model, info):
        self.infos.append(info)

    def on_fit_end(self, model, info):
        self.ends += 1


class TestCallbacksOnlyObserve:

    @pytest.mark.parametrize('loop', LOOPS)
    def test_training_is_the_same_with_and_without_a_callback(self, iris, loop):
        X, y, _, _ = iris
        kw = dict(max_iter=8, lr=0.05, random_seed=0, **LOOPS[loop])
        without = GLVQ(**kw, use_scan=False).fit(X, y)
        with_callback = GLVQ(**kw, callbacks=[_Recorder()]).fit(X, y)
        _assert_same_model(without, with_callback)

    def test_mini_batches_are_used_when_a_callback_is_given(self, iris):
        # batch_size used to be ignored as soon as a callback was passed
        X, y, _, _ = iris
        kw = dict(max_iter=8, lr=0.05, random_seed=0, callbacks=[_Recorder()])
        full = GLVQ(**kw).fit(X, y)
        mini = GLVQ(**kw, batch_size=32).fit(X, y)
        assert np.abs(np.asarray(full.prototypes_) - np.asarray(mini.prototypes_)).max() > 1e-3

    @pytest.mark.parametrize('loop', LOOPS)
    def test_every_epoch_is_reported_once(self, iris, loop):
        X, y, X_val, y_val = iris
        recorder = _Recorder()
        model = GLVQ(max_iter=6, lr=0.05, epsilon=0.0, random_seed=0,
                     callbacks=[recorder], **LOOPS[loop])
        model.fit(X, y, validation_data=(X_val, y_val))
        assert recorder.starts == 1 and recorder.ends == 1
        assert [info['iteration'] for info in recorder.infos] == list(range(model.n_iter_))
        np.testing.assert_allclose([info['loss'] for info in recorder.infos],
                                   np.asarray(model.loss_history_), rtol=1e-6)
        np.testing.assert_allclose([info['val_loss'] for info in recorder.infos],
                                   np.asarray(model.val_loss_history_), rtol=1e-6)


class TestAccuracyHistory:

    @pytest.mark.parametrize('loop', LOOPS)
    @pytest.mark.parametrize('family', FAMILIES, ids=lambda cls: cls.__name__)
    def test_last_value_is_the_accuracy_of_the_fitted_model(self, iris, family, loop):
        X, y, X_val, y_val = iris
        kw = dict(max_iter=5, random_seed=0, **LOOPS[loop])
        history = AccuracyHistory(X, y, validation_data=(X_val, y_val))
        model = family(**kw, callbacks=[history]).fit(X, y)

        assert history.epochs_ == list(range(1, model.n_iter_ + 1))
        predicted, predicted_val = np.asarray(model.predict(X)), np.asarray(model.predict(X_val))
        assert history.accuracy_[-1] == pytest.approx(np.mean(predicted == y), abs=1e-12)
        assert history.val_accuracy_[-1] == pytest.approx(np.mean(predicted_val == y_val), abs=1e-12)
        assert history.balanced_accuracy_[-1] == pytest.approx(
            balanced_accuracy_score_jax(y, predicted), abs=1e-6)
        assert history.val_balanced_accuracy_[-1] == pytest.approx(
            balanced_accuracy_score_jax(y_val, predicted_val), abs=1e-6)
        # recording does not change what is learned
        _assert_same_model(model, family(**kw, use_scan=False).fit(X, y))

    def test_one_class_model_with_a_threshold_set_after_training(self, iris):
        # the threshold is calibrated on the targets once training has ended;
        # the value of an epoch must use the threshold of that epoch
        X, _, _, _ = iris
        y = np.where(np.arange(len(X)) % 3 == 0, 1, -1)
        y[:25] = 1
        history = AccuracyHistory(X, y)
        model = OCDKRSLVQ(max_iter=5, random_seed=0, callbacks=[history]).fit(X, y)
        assert history.accuracy_[-1] == pytest.approx(
            np.mean(np.asarray(model.predict(X)) == y), abs=1e-12)
        reference = OCDKRSLVQ(max_iter=5, random_seed=0, use_scan=False).fit(X, y)
        assert float(model.threshold_) == float(reference.threshold_)
        _assert_same_model(model, reference)

    def test_each_value_is_the_accuracy_after_that_many_epochs(self, iris):
        # independent of the callback: train 1, 2, ... epochs from scratch
        X, y, X_val, y_val = iris
        kw = dict(n_prototypes_per_class=1, lr=0.01, epsilon=0.0, random_seed=3,
                  prototypes_initializer='stratified_random')
        history = AccuracyHistory(X, y, validation_data=(X_val, y_val))
        GLVQ(**kw, max_iter=8, callbacks=[history]).fit(X, y)
        expected, expected_val = [], []
        for epochs in range(1, 9):
            model = GLVQ(**kw, max_iter=epochs, use_scan=False).fit(X, y)
            expected.append(np.mean(np.asarray(model.predict(X)) == y))
            expected_val.append(np.mean(np.asarray(model.predict(X_val)) == y_val))
        np.testing.assert_allclose(history.accuracy_, expected, atol=1e-12)
        np.testing.assert_allclose(history.val_accuracy_, expected_val, atol=1e-12)
        assert len(set(history.accuracy_)) > 1          # the accuracy does change here

    def test_every_and_reuse(self, iris):
        X, y, _, _ = iris
        kw = dict(max_iter=7, lr=0.05, epsilon=0.0, random_seed=0)
        each = AccuracyHistory(X, y)
        GLVQ(**kw, callbacks=[each]).fit(X, y)
        third = AccuracyHistory(X, y, every=3)
        model = GLVQ(**kw, callbacks=[third])
        model.fit(X, y)
        assert third.epochs_ == [3, 6]
        assert third.accuracy_ == [each.accuracy_[2], each.accuracy_[5]]
        assert third.val_accuracy_ == []
        model.fit(X, y)                                  # a second fit starts a new history
        assert third.epochs_ == [3, 6]

    def test_nothing_recorded_is_an_error_not_an_empty_history(self, iris):
        X, y, _, _ = iris
        with pytest.raises(RuntimeError, match='No epoch was recorded'):
            AccuracyHistory(X, y).accuracy_
        with pytest.raises(TypeError, match='supervised prototype model'):
            FCM(n_clusters=3, max_iter=5, callbacks=[AccuracyHistory(X, y)]).fit(X)
