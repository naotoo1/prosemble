"""The progress bar: it shows the training and does not change it."""
import io

import numpy as np
import pytest

from prosemble.core import AccuracyHistory, ProgressBar
from prosemble.core.callbacks import Callback
from prosemble.datasets import load_iris_jax
from prosemble.models import (
    CBC, FCM, GLVQ, GMLVQ, IPCM, OCGMLVQ, OCRSLVQ, RSLVQ, SRNG, GrowingNeuralGas,
    HeskesSOM, KohonenSOM, NeuralGas,
)

SUPERVISED = [GLVQ, GMLVQ, RSLVQ, SRNG, CBC, OCGMLVQ, OCRSLVQ]
UNSUPERVISED = {FCM: {'n_clusters': 3}, IPCM: {'n_clusters': 3}, NeuralGas: {'n_prototypes': 6},
                KohonenSOM: {'grid_height': 2, 'grid_width': 3},
                HeskesSOM: {'grid_height': 2, 'grid_width': 3}, GrowingNeuralGas: {}}


@pytest.fixture(scope='module')
def iris():
    data = load_iris_jax()
    return np.asarray(data.input_data, dtype=np.float32), np.asarray(data.labels)


def _lines(**settings):
    return ProgressBar(mode='lines', file=io.StringIO(), **settings)


def _printed(bar):
    return bar.file.getvalue().splitlines()


def _assert_same_model(a, b):
    """Equal up to rounding: a compiled loop with reports is another program."""
    a, b = a._get_fitted_arrays(), b._get_fitted_arrays()
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_allclose(np.asarray(a[name]), np.asarray(b[name]),
                                   rtol=1e-4, atol=1e-5, err_msg=name)


class TestTrainingIsNotChanged:

    @pytest.mark.parametrize('loop', [{}, {'batch_size': 32}, {'use_scan': False}],
                             ids=['compiled', 'mini-batches', 'python'])
    @pytest.mark.parametrize('model', SUPERVISED)
    def test_supervised(self, iris, model, loop):
        X, y = iris
        bar = _lines()
        without = model(max_iter=12, random_seed=0, **loop).fit(X, y)
        shown = model(max_iter=12, random_seed=0, callbacks=[bar], **loop).fit(X, y)
        _assert_same_model(without, shown)
        np.testing.assert_allclose(without.loss_history_, shown.loss_history_, rtol=1e-4, atol=1e-5)
        assert without.n_iter_ == shown.n_iter_
        assert f'loss={shown.loss_:.4f}' in _printed(bar)[-1]

    @pytest.mark.parametrize('model', UNSUPERVISED)
    def test_unsupervised(self, iris, model):
        X, _ = iris
        bar = _lines()
        without = model(max_iter=40, random_seed=0, **UNSUPERVISED[model]).fit(X)
        shown = model(max_iter=40, random_seed=0, callbacks=[bar], **UNSUPERVISED[model]).fit(X)
        _assert_same_model(without, shown)
        assert without.n_iter_ == shown.n_iter_
        assert f' {shown.n_iter_}/40 ' in _printed(bar)[-1]

    def test_the_loop_without_a_bar_has_no_reports(self, iris):
        """The compiled program of a fit without a bar holds no callback."""
        import jax
        X, y = iris

        def program(callbacks):
            model = GLVQ(max_iter=5, random_seed=0, callbacks=callbacks).fit(X, y)
            params = {'prototypes': model.prototypes_}
            return str(jax.make_jaxpr(lambda params: model._scan_epochs(
                X, y, params, model._optimizer.init(params), model.prototype_labels_))(params))

        assert 'callback' not in program(None)
        assert 'callback' in program([_lines()])


class TestChoiceOfTheLoop:

    def _uses_python_loop(self, iris, monkeypatch, callbacks):
        used = []
        original = GLVQ._fit_loop_python
        monkeypatch.setattr(GLVQ, '_fit_loop_python',
                            lambda self, *args: used.append(1) or original(self, *args))
        GLVQ(max_iter=3, callbacks=callbacks).fit(*iris)
        return bool(used)

    def test_a_bar_alone_keeps_the_compiled_loop(self, iris, monkeypatch):
        assert not self._uses_python_loop(iris, monkeypatch, [_lines()])

    def test_another_callback_is_still_called_between_epochs(self, iris, monkeypatch):
        assert self._uses_python_loop(iris, monkeypatch, [_lines(), Callback()])

    def test_a_subclass_with_its_own_reaction_is_called(self, iris, monkeypatch):
        epochs = []

        class Mine(ProgressBar):
            def on_iteration_end(self, model, info):
                epochs.append(info['iteration'])

        assert self._uses_python_loop(iris, monkeypatch, [Mine('lines', io.StringIO())])
        assert epochs == [0, 1, 2]


class TestWhatIsShown:

    def test_epochs_and_loss_of_the_compiled_loop(self, iris):
        bar = _lines()
        model = GLVQ(max_iter=20, epsilon=0, random_seed=0, callbacks=[bar]).fit(*iris)
        history = np.asarray(model.loss_history_)
        lines = _printed(bar)
        shown = [int(line.split('Epoch ')[1].split('/')[0]) for line in lines]
        assert shown == [1, *range(2, 21, 2)]
        for epoch, line in zip(shown, lines):
            assert f'loss={history[epoch - 1]:.4f}' in line

    def test_a_long_training_reports_about_a_hundred_times(self, iris, monkeypatch):
        reports = []
        monkeypatch.setattr(ProgressBar, '_report',
                            lambda self, name, done, loss, stopped: reports.append(int(done)))
        GLVQ(max_iter=1000, epsilon=0, callbacks=[_lines()]).fit(*iris)
        assert sorted(reports) == [1, *range(10, 1001, 10)]

    @pytest.mark.parametrize('model, settings', [(GLVQ, {}), (FCM, {'n_clusters': 3})])
    def test_convergence(self, iris, model, settings):
        X, y = iris
        bar = _lines()
        fitted = model(max_iter=300, random_seed=0, callbacks=[bar], **settings).fit(
            *((X, y) if model is GLVQ else (X,)))
        assert fitted.n_iter_ < 300
        *_, before, last = _printed(bar)
        assert f' {fitted.n_iter_}/300  converged, finishing' in before
        assert f' {fitted.n_iter_}/300  converged  [' in last

    def test_divergence(self, iris):
        X, y = iris
        bar = _lines()
        model = GMLVQ(max_iter=30, lr=1e25, random_seed=0, callbacks=[bar])
        with pytest.warns(RuntimeWarning, match='diverged'):
            model.fit(X * 1e12, y)
        assert 'diverged' in _printed(bar)[-1] and 'converged' not in _printed(bar)[-1]

    def test_validation_loss_and_accuracy(self, iris):
        X, y = iris
        bar = _lines()
        history = AccuracyHistory(X, y, validation_data=(X[:50], y[:50]))
        model = GLVQ(max_iter=5, random_seed=0, callbacks=[bar, history])
        model.fit(X, y, validation_data=(X, y))
        last = _printed(bar)[-1]
        assert f'val_loss={model.val_loss_history_[-1]:.4f}' in last
        assert f', acc={history.accuracy_[-1]:.4f}' in last
        assert f'val_acc={history.val_accuracy_[-1]:.4f}' in last

    def test_the_second_phase_starts_again(self, iris):
        bar = _lines()
        IPCM(n_clusters=3, max_iter=20, callbacks=[bar]).fit(iris[0])
        lines = _printed(bar)
        assert ' phase ' not in lines[0] and 'phase 2  Iteration 1/20' in '\n'.join(lines)

    def test_every_fit_reports_to_the_bar_of_that_time(self, iris):
        """The stored compiled loop must not keep the first bar."""
        first, second = _lines(), _lines()
        model = GLVQ(max_iter=5, epsilon=0, callbacks=[first]).fit(*iris)
        n_lines = len(_printed(first))
        model.set_params(callbacks=[second]).fit(*iris)
        assert len(_printed(first)) == n_lines == len(_printed(second))
        model.set_params(callbacks=None).fit(*iris)
        assert len(_printed(first)) == n_lines == len(_printed(second))


class TestOutput:

    def test_a_bar_is_one_line_that_fits(self, iris, monkeypatch):
        monkeypatch.setenv('COLUMNS', '80')
        stream = io.StringIO()
        GLVQ(max_iter=30, epsilon=0, callbacks=[ProgressBar('bar', stream)]).fit(*iris)
        text = stream.getvalue()
        assert text.count('\n') == 1 and text.endswith('\n')
        assert '100%|█' in text.split('\r')[-1]
        assert max(len(part.rstrip('\n')) for part in text.split('\r')) < 80

    def test_auto_prints_lines_where_there_is_no_terminal(self, iris, capsys):
        GLVQ(max_iter=5, callbacks=[ProgressBar()]).fit(*iris)
        printed = capsys.readouterr().out
        assert '\r' not in printed and printed.count('\n') >= 5

    def test_auto_draws_a_bar_in_a_terminal(self, iris):
        class Terminal(io.StringIO):
            encoding = 'ascii'

            def isatty(self):
                return True

        stream = Terminal()
        GLVQ(max_iter=5, callbacks=[ProgressBar(file=stream)]).fit(*iris)
        assert '100%|#' in stream.getvalue().split('\r')[-1]

    def test_a_closed_output_does_not_stop_the_training(self, iris):
        stream = io.StringIO()
        stream.close()
        model = GLVQ(max_iter=5, epsilon=0, callbacks=[ProgressBar('lines', stream)]).fit(*iris)
        assert model.n_iter_ == 5

    def test_mode_is_checked(self):
        with pytest.raises(ValueError, match="'auto', 'bar' or 'lines'"):
            ProgressBar('bars')
