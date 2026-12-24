"""The progress bar: it shows the training and does not change it."""
import io
from types import SimpleNamespace

import numpy as np
import pytest

from prosemble.core import AccuracyHistory, ProgressBar, set_progress_bar
from prosemble.core.callbacks import Callback
from prosemble.core.model_selection import GridSearchCV, cross_val_predict, cross_val_score
from prosemble.datasets import load_iris_jax
from prosemble.models import (
    CBC, FCM, GLVQ, GMLVQ, IPCM, PCM, OCGMLVQ, OCRSLVQ, RSLVQ, SRNG, GrowingNeuralGas,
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


@pytest.fixture(scope='module')
def large(iris):
    """Enough values for reports from inside the compiled loop."""
    X, y = iris
    return np.tile(X, (15, 1)), np.tile(y, 15)


class _Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def terminal(monkeypatch):
    stream = _Terminal()
    # pytest puts back its own sys.stdout before the test starts
    monkeypatch.setattr('prosemble.core.progress.sys', SimpleNamespace(stdout=stream))
    return stream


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
    def test_supervised(self, large, model, loop):
        X, y = large
        bar = _lines()
        without = model(max_iter=12, random_seed=0, **loop).fit(X, y)
        shown = model(max_iter=12, random_seed=0, callbacks=[bar], **loop).fit(X, y)
        _assert_same_model(without, shown)
        np.testing.assert_allclose(without.loss_history_, shown.loss_history_, rtol=1e-4, atol=1e-5)
        assert without.n_iter_ == shown.n_iter_
        assert f'loss={shown.loss_:.4f}' in _printed(bar)[-1]

    @pytest.mark.parametrize('model', UNSUPERVISED)
    def test_unsupervised(self, large, model):
        X, _ = large
        bar = _lines()
        without = model(max_iter=40, random_seed=0, **UNSUPERVISED[model]).fit(X)
        shown = model(max_iter=40, random_seed=0, callbacks=[bar], **UNSUPERVISED[model]).fit(X)
        _assert_same_model(without, shown)
        assert without.n_iter_ == shown.n_iter_
        assert f' {shown.n_iter_}/40 ' in _printed(bar)[-1]

    def test_which_compiled_loops_have_reports(self, iris, large):
        """None without a bar, and none for tiny data: the program is the same."""
        import jax

        def program(X, y, callbacks):
            model = GLVQ(max_iter=5, random_seed=0, callbacks=callbacks).fit(X, y)
            params = {'prototypes': model.prototypes_}
            return str(jax.make_jaxpr(lambda params: model._scan_epochs(
                X, y, params, model._optimizer.init(params), model.prototype_labels_))(params))

        assert 'callback' in program(*large, [_lines()])
        assert program(*large, None) == program(*large, []) and 'callback' not in program(*large, None)
        assert program(*iris, [_lines()]) == program(*iris, None)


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

    def test_epochs_and_loss_of_the_compiled_loop(self, large):
        bar = _lines()
        model = GLVQ(max_iter=20, epsilon=0, random_seed=0, callbacks=[bar]).fit(*large)
        history = np.asarray(model.loss_history_)
        lines = _printed(bar)
        shown = [int(line.split('Epoch ')[1].split('/')[0]) for line in lines]
        assert shown == [1, *range(2, 21, 2)]
        for epoch, line in zip(shown, lines):
            assert f'loss={history[epoch - 1]:.4f}' in line

    def test_a_long_training_reports_about_a_hundred_times(self, large, monkeypatch):
        reports = []
        monkeypatch.setattr(ProgressBar, '_report',
                            lambda self, name, done, loss, stopped: reports.append(int(done)))
        GLVQ(max_iter=1000, epsilon=0, callbacks=[_lines()]).fit(*large)
        assert sorted(reports) == [1, *range(10, 1001, 10)]

    @pytest.mark.parametrize('model, settings', [(GLVQ, {}), (FCM, {'n_clusters': 3})])
    def test_convergence(self, large, model, settings):
        X, y = large
        bar = _lines()
        fitted = model(max_iter=300, random_seed=0, callbacks=[bar], **settings).fit(
            *((X, y) if model is GLVQ else (X,)))
        assert fitted.n_iter_ < 300
        *_, before, last = _printed(bar)
        assert f' {fitted.n_iter_}/300  converged, finishing' in before
        assert f' {fitted.n_iter_}/300  converged  [' in last

    def test_tiny_data_shows_the_end(self, iris):
        bar = _lines()
        model = GLVQ(max_iter=300, random_seed=0, callbacks=[bar]).fit(*iris)
        last, = _printed(bar)
        assert f' {model.n_iter_}/300  converged  [' in last and f'loss={model.loss_:.4f}' in last

    @pytest.mark.parametrize('data', ['iris', 'large'])
    def test_divergence(self, request, data):
        X, y = request.getfixturevalue(data)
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

    def test_every_fit_reports_to_the_bar_of_that_time(self, large):
        """The stored compiled loop must not keep the first bar."""
        first, second = _lines(), _lines()
        model = GLVQ(max_iter=5, epsilon=0, callbacks=[first]).fit(*large)
        n_lines = len(_printed(first))
        model.set_params(callbacks=[second]).fit(*large)
        assert len(_printed(first)) == n_lines == len(_printed(second))
        model.set_params(callbacks=None).fit(*large)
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

    def test_auto_prints_lines_where_there_is_no_terminal(self, large, capsys):
        GLVQ(max_iter=5, callbacks=[ProgressBar()]).fit(*large)
        printed = capsys.readouterr().out
        assert '\r' not in printed and printed.count('\n') >= 5

    def test_auto_draws_a_bar_in_a_terminal(self, iris):
        class Ascii(_Terminal):
            encoding = 'ascii'

        stream = Ascii()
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


class TestDefault:

    @pytest.mark.parametrize('model', [GLVQ, FCM, NeuralGas, GrowingNeuralGas])
    def test_every_fit_shows_a_bar_in_a_terminal(self, iris, terminal, model):
        X, y = iris
        fitted = model(max_iter=5, **UNSUPERVISED.get(model, {}))
        fitted.fit(*((X, y) if model is GLVQ else (X,)))
        assert terminal.getvalue().count('\n') == 1
        assert f'{model.__name__}  ' in terminal.getvalue() and '100%|█' in terminal.getvalue()
        assert fitted._callbacks == [] and fitted.callbacks is None      # nothing is left behind

    def test_it_is_not_shown_elsewhere(self, iris, capsys):
        GLVQ(max_iter=5).fit(*iris)
        assert capsys.readouterr().out == ''

    def test_the_ways_to_switch_it_off(self, iris, terminal):
        GLVQ(max_iter=5, callbacks=[]).fit(*iris)
        set_progress_bar(False)
        try:
            GLVQ(max_iter=5).fit(*iris)
            assert terminal.getvalue() == ''
            GLVQ(max_iter=5, callbacks=[ProgressBar()]).fit(*iris)
            assert terminal.getvalue().count('\n') == 1
        finally:
            set_progress_bar(True)

    def test_a_bar_of_the_user_replaces_it(self, iris, terminal):
        bar = _lines()
        GLVQ(max_iter=5, callbacks=[bar]).fit(*iris)
        assert terminal.getvalue() == '' and _printed(bar)

    def test_it_joins_other_callbacks(self, iris, terminal):
        X, y = iris
        history = AccuracyHistory(X, y)
        model = GLVQ(max_iter=5, callbacks=[history]).fit(X, y)
        assert f', acc={history.accuracy_[-1]:.4f}' in terminal.getvalue()
        assert model._callbacks == [history]

    def test_searches_are_silent(self, iris, terminal):
        X, y = iris
        cross_val_score(GLVQ(max_iter=3), X, y, cv=2)
        cross_val_predict(GLVQ(max_iter=3), X, y, cv=2)
        GridSearchCV(GLVQ(max_iter=3), {'lr': [0.01, 0.1]}, cv=2, refit=False).fit(X, y)
        assert terminal.getvalue() == ''

    def test_models_trained_inside_a_fit_are_silent(self, iris, terminal):
        PCM(n_clusters=3, max_iter=5).fit(iris[0])         # starts from an FCM
        assert 'FCM' not in terminal.getvalue() and terminal.getvalue().count('\n') == 1

    def test_the_line_ends_when_the_training_fails(self, iris, terminal):
        class Fails(Callback):
            def on_iteration_end(self, model, info):
                raise RuntimeError('stop here')

        model = GLVQ(max_iter=5, callbacks=[Fails()])
        with pytest.raises(RuntimeError, match='stop here'):
            model.fit(*iris)
        assert terminal.getvalue().endswith('\n') and len(model._callbacks) == 1
