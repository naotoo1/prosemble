"""Progress display of the training loops.

:class:`ProgressBar` shows how far a ``fit`` is. In a terminal or a notebook
every ``fit`` shows one; :func:`set_progress_bar` switches that off. It is
the one callback that does not need the Python loop: :func:`scan_epochs`
sends it the epoch, the loss and the training accuracy from inside the
compiled loop.
"""

import contextlib
import contextvars
import math
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .callbacks import AccuracyHistory, Callback

#: Most reports a compiled loop sends in one fit, besides the first and the last.
_REPORTS_PER_FIT = 100

#: Most accuracies calculated in one fit, besides the last. Each one predicts
#: the whole training data.
_ACCURACIES_PER_FIT = 20

#: Fewest values in ``X`` for reports from inside a compiled loop. For tiny
#: data the compiler turns the whole loop into one block, which it cannot do
#: with reports, and that changes the rounding. Such a training is over at
#: once: it runs without reports, and the bar shows its end.
_LIVE_SIZE = 8192

#: What the last value of a report says about the state of the training.
_STOPPED = (None, 'converged', 'diverged')

_SECONDS_BETWEEN_DRAWINGS = 0.1
_SECONDS_BETWEEN_LINES = 60.0


def _clock(seconds):
    """Seconds as ``mm:ss`` or ``h:mm:ss``."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'


def _number(value):
    """A loss or a score in a form of nearly constant width."""
    if value == 0 or 1e-3 <= abs(value) < 1e5:
        return f'{value:.4f}'
    return f'{value:.3e}'


class ProgressBar(Callback):
    """Show the progress of ``fit``: epoch, time, speed, loss and accuracy.

    In a terminal or a notebook every ``fit`` shows this bar without being
    asked; :func:`set_progress_bar` switches it off for all models and
    ``callbacks=[]`` for one. Pass a ``ProgressBar`` to choose its settings,
    or to see the progress in a log file.

    In a terminal or a notebook one line is updated in place. Anywhere else
    plain lines are printed, one for every tenth of the training and at
    least one per minute if epochs end that often.

    The model trains in the loop it would use without the bar. The compiled
    loops send the epoch and the loss to the bar at every percent of
    ``max_iter``. With fewer than 8192 values in ``X`` they send nothing, and
    the bar shows the end of the training.

    Parameters
    ----------
    mode : {'auto', 'bar', 'lines'}, default='auto'
        ``'bar'`` updates one line, ``'lines'`` prints new ones, ``'auto'``
        chooses by where the output goes.
    file : file-like, optional
        Where to write. Default: ``sys.stdout``.
    accuracy : bool, default=True
        Show the training accuracy of a classifier.

    Notes
    -----
    Shown are the epoch and ``max_iter``, the time used, the time left if
    all epochs are trained, the speed, and the ``loss`` of the epoch
    (``objective`` for the clustering models). For a classifier ``acc`` is the
    accuracy on the training data after the update of the epoch; it is
    calculated about twenty times in a training and at its end, and the last
    value stays in between. For a one-class model it is the share of samples
    that are rightly taken as target or as not target. ``val_loss`` is added
    when the model is given validation data. With an
    :class:`~prosemble.core.callbacks.AccuracyHistory` among the callbacks
    its last values are shown, as ``acc`` and ``val_acc``. The time of the
    first epoch, which can include compiling, is not used to estimate the
    time left.

    A compiled loop runs through ``max_iter`` epochs also when the model
    converges earlier; the parameters no longer change then. The bar says so.

    Examples
    --------
    >>> from prosemble.core import ProgressBar
    >>> model = GMLVQ(n_prototypes_per_class=1, max_iter=100, callbacks=[ProgressBar()])
    >>> model.fit(X_train, y_train)
    """

    def __init__(self, mode='auto', file=None, accuracy=True):
        if mode not in ('auto', 'bar', 'lines'):
            raise ValueError(f"mode must be 'auto', 'bar' or 'lines', got {mode!r}")
        self.mode = mode
        self.file = file
        self.accuracy = accuracy
        self._active = False
        self._live = False
        self._accuracy_of = None

    # --- Callback interface ---

    def on_fit_start(self, model, X):
        self._name = getattr(model, '_shown_name', None) or type(model).__name__
        self._total = int(model.max_iter)
        self._live = np.size(X) >= _LIVE_SIZE
        self._unit = 'epoch'
        self._phase = 1
        self._start = time.perf_counter()
        self._width = 0
        self._bar_width = 30
        self._active = True
        self._bar = self._draws_bar()
        self._new_phase()
        if self._bar:
            self._draw()

    def on_iteration_end(self, model, info):
        if not self._active:
            return
        if 'objective' in info:
            # The clustering models report the state before an iteration.
            self._unit = 'iteration'
            done = int(info['iteration'])
            if done == 0:
                if self._done:
                    self._phase += 1
                    self._new_phase()
                return
            values = {'objective': float(info['objective'])}
        else:
            done = int(info['iteration']) + 1
            values = {'loss': float(info['loss'])}
        if info.get('val_loss') is not None:
            values['val_loss'] = float(info['val_loss'])
        values.update(self._recorded_accuracy(model))
        if (self._accuracy_of and 'acc' not in values
                and accuracy_is_due(done, self._total)):
            values['acc'] = float(self._accuracy_of(info['params']))
        self._update(done, values, None)

    def on_fit_end(self, model, info):
        if not self._active:
            return
        self._active = False
        if 'objective' in info:
            self._unit = 'iteration'
            done, last = int(info['iteration']), {'objective': float(info['objective'])}
        else:
            done, last = int(info['iteration']) + 1, {'loss': float(info['loss'])}
        self._done = done
        self._values = {**self._values, **last, **self._recorded_accuracy(model)}
        if self._accuracy_of and not self._recorded_accuracy(model):
            self._values['acc'] = float(self._accuracy_of(info['params']))
        self._accuracy_of = None
        self._write(self._text(finished=True), last=True)

    # --- Reports from a compiled loop ---

    def _report(self, name, done, loss, stopped, accuracy):
        """Take a report that a compiled loop sends."""
        if self._active:
            self._unit = 'iteration' if name == 'objective' else 'epoch'
            values = {name: float(loss)}
            if not math.isnan(accuracy := float(accuracy)):
                values['acc'] = accuracy
            self._update(int(done), values, _STOPPED[int(stopped)])

    def _ended(self, stopped):
        """Take the state at the end of a compiled loop."""
        if self._stopped is None:
            self._stopped = _STOPPED[int(stopped)]

    def _close(self):
        """End the line of a training that did not come to its end."""
        if self._active and self._bar:
            self._output('\n')
        self._active = False
        self._accuracy_of = None

    # --- State ---

    def _new_phase(self):
        self._done = 0
        self._values = {}
        self._stopped_at = self._stopped = None
        self._first = None
        self._drawn = -math.inf
        self._tenth = 0

    @staticmethod
    def _recorded_accuracy(model):
        for callback in getattr(model, '_callbacks', ()):
            if isinstance(callback, AccuracyHistory) and callback._epochs:
                names = ('acc', 'val_acc')
                return {name: scores[0][-1] for name, scores in zip(names, callback._scores)}
        return {}

    def _update(self, done, values, stopped):
        if done <= self._done:
            return                      # a report that was overtaken by a later one
        now = time.perf_counter()
        self._done = done
        if self._first is None:
            self._first = (done, now)
        if self._stopped_at is None:
            if 'acc' not in values and 'acc' in self._values:
                values['acc'] = self._values['acc']
            self._values = values
            if stopped:
                self._stopped_at, self._stopped = done, stopped
        if self._bar:
            due = now - self._drawn >= _SECONDS_BETWEEN_DRAWINGS
        else:
            tenth = 10 * done // self._total
            due = (tenth > self._tenth or now - self._drawn >= _SECONDS_BETWEEN_LINES)
            self._tenth = max(tenth, self._tenth)
        if due and done < self._total:  # the last epoch is shown by on_fit_end
            self._drawn = now
            self._draw()

    # --- Output ---

    def _stream(self):
        return self.file if self.file is not None else sys.stdout

    def _draws_bar(self):
        if self.mode != 'auto':
            return self.mode == 'bar'
        stream = self._stream()
        in_notebook = type(stream).__module__.startswith('ipykernel')
        try:
            return in_notebook or bool(stream.isatty())
        except (AttributeError, ValueError):
            return False

    def _speed(self):
        """Epochs per second since the first report, or None."""
        if self._first is None or self._done <= self._first[0]:
            return None
        seconds = time.perf_counter() - self._first[1]
        return (self._done - self._first[0]) / seconds if seconds > 0 else None

    def _text(self, finished=False):
        done, total = self._done, self._total
        speed = self._speed()
        used = _clock(time.perf_counter() - self._start)
        if finished:
            times = [used]
        else:
            times = [f"{used}<{_clock((total - done) / speed) if speed else '?'}"]
        if speed and self._bar:
            times.append(f'{speed:.1f} {self._unit}/s' if speed >= 1
                         else f'{1 / speed:.1f} s/{self._unit}')
        shown = done if finished else self._stopped_at or done
        head = self._name + (f'  phase {self._phase}' if self._phase > 1 else '')
        head += f'  {self._unit.capitalize()} {shown}/{total}'
        tail = f"[{', '.join(times + [f'{k}={_number(v)}' for k, v in self._values.items()])}]"
        if finished and done < total:
            reason = self._stopped or 'stopped early'
            return f'{head}  {reason}  {tail}'
        if self._stopped_at and not finished:
            head += f'  {self._stopped}, finishing'
        head += f'  {100 * done // total:3d}%'
        if not self._bar:
            return f'{head}  {tail}'
        # never wider than before, so that the bar does not jump with the numbers
        width = min(self._bar_width, self._columns() - len(head) - len(tail) - 4)
        if not finished:
            self._bar_width = max(width, 5)
        if width < 5:
            return f'{head}  {tail}'
        filled = width * done // total
        return f"{head}|{self._block() * filled}{' ' * (width - filled)}| {tail}"

    def _columns(self):
        return shutil.get_terminal_size((100, 24)).columns

    def _block(self):
        try:
            '█'.encode(getattr(self._stream(), 'encoding', None) or 'utf-8')
            return '█'
        except (LookupError, UnicodeEncodeError):
            return '#'

    def _draw(self):
        self._write(self._text())

    def _write(self, text, last=False):
        if self._bar:
            text = text[:max(self._columns() - 1, 1)]   # a longer line would wrap
            padding = ' ' * max(self._width - len(text), 0)
            self._width = len(text)
            text = '\r' + text + padding + ('\n' if last else '')
        else:
            text += '\n'
        self._output(text)

    def _output(self, text):
        try:
            stream = self._stream()
            stream.write(text)
            stream.flush()
        except (OSError, ValueError, AttributeError):
            self._active = False        # a closed output does not stop the training


def _works_in_compiled_loop(callback):
    """True for a progress bar whose reaction to an epoch is not overridden."""
    return (isinstance(callback, ProgressBar)
            and type(callback).on_iteration_end is ProgressBar.on_iteration_end)


def needs_python_loop(callbacks):
    """True if a callback has to be called between the epochs."""
    return not all(_works_in_compiled_loop(callback) for callback in callbacks)


def report_interval(callbacks, max_iter):
    """Epochs between two reports of a compiled loop, None without a bar.

    Part of the key under which a compiled loop is stored: the loop with
    reports is another one than the loop without.
    """
    if not any(_works_in_compiled_loop(callback) and callback._live
               for callback in callbacks):
        return None
    return max(1, math.ceil(max_iter / _REPORTS_PER_FIT))


def accuracy_is_due(done, total):
    """True for the epochs after which the accuracy is calculated."""
    return (done == 1) | (done % max(1, math.ceil(total / _ACCURACIES_PER_FIT)) == 0)


def as_number(value):
    """``float(value)``; inside a compiled function the value as it is."""
    return value if isinstance(value, jax.core.Tracer) else float(value)


def scan_epochs(model, step, initial_state, xs=None, length=None, report=None, name='loss',
                accuracy=None):
    """``lax.scan`` over the epochs of a fit, with reports to a progress bar.

    Without a bar among the callbacks of ``model`` this is ``lax.scan``.

    Parameters
    ----------
    model : object
        The model in training; its ``_callbacks`` receive the reports.
    step, initial_state, xs, length
        As for ``lax.scan``.
    report : callable
        ``report(new_state, output) -> (loss, stopped)``; ``stopped`` is 0
        while the model trains, 1 once it has converged, 2 once it diverged.
    name : {'loss', 'objective'}
        What the model minimises, as shown.
    accuracy : callable, optional
        ``accuracy(new_state)``: the accuracy on the training data.
    """
    interval = report_interval(model._callbacks, model.max_iter)
    if interval is None:
        return lax.scan(step, initial_state, xs, length=length)

    if not any(callback.accuracy for callback in model._callbacks):
        accuracy = None

    def send(done, loss, stopped, accuracy):
        for callback in model._callbacks:
            callback._report(name, done, loss, stopped, accuracy)

    def send_report(args):
        done, loss, stopped, state = args
        value = jnp.array(jnp.nan)
        if accuracy is not None:
            value = lax.cond(accuracy_is_due(done, model.max_iter),
                             lambda state: jnp.asarray(accuracy(state), dtype=value.dtype),
                             lambda state: value, state)
        jax.debug.callback(send, done, loss, stopped, value)

    def reporting_step(carry, item):
        state, was_stopped = carry
        index, x = item
        new_state, output = step(state, x)
        loss, stopped = report(new_state, output)
        stopped = jnp.asarray(stopped, dtype=jnp.int32)
        done = index + 1
        due = (index == 0) | (done % interval == 0) | (accuracy_is_due(done, model.max_iter)
                                                       if accuracy is not None else False) | ((stopped > 0) & (was_stopped == 0))
        lax.cond(due, send_report, lambda args: None, (done, loss, stopped, new_state))
        return (new_state, stopped), output

    epochs = jnp.arange(model.max_iter)
    (final_state, _), outputs = lax.scan(
        reporting_step, (initial_state, jnp.array(0, dtype=jnp.int32)), (epochs, xs))
    return final_state, outputs


def end_of_scan(model, stopped):
    """Let the reports of a compiled loop arrive, and pass on how it ended.

    ``stopped`` is 1 if the model converged and 2 if it diverged, else 0.
    """
    if model._callbacks:
        jax.effects_barrier()
        for callback in model._callbacks:
            callback._ended(stopped)


# --- The bar that every fit shows ---

_shown_by_default = True

#: True while a ``fit`` or a search runs: the models it trains show no bar.
_inner = contextvars.ContextVar('prosemble_inner_fit', default=False)


def set_progress_bar(enabled):
    """Switch the progress bar that every ``fit`` shows on or off.

    It is on at the start and appears in terminals and notebooks only. A
    :class:`ProgressBar` among the ``callbacks`` of a model is always shown.

    Parameters
    ----------
    enabled : bool

    Examples
    --------
    >>> from prosemble.core import set_progress_bar
    >>> set_progress_bar(False)
    """
    global _shown_by_default
    _shown_by_default = bool(enabled)


@contextlib.contextmanager
def inner_fits():
    """Models trained inside this block show no progress bar of their own."""
    token = _inner.set(True)
    try:
        yield
    finally:
        _inner.reset(token)


@contextlib.contextmanager
def default_progress_bar(model):
    """Add a progress bar to ``model`` for the ``fit`` that runs inside."""
    bar = None
    if (_shown_by_default and not _inner.get()
            and hasattr(model, '_callbacks')
            and getattr(model, 'callbacks', None) != []
            and not any(isinstance(callback, ProgressBar) for callback in model._callbacks)):
        bar = ProgressBar()
        if bar._draws_bar():
            model._callbacks.append(bar)
        else:
            bar = None
    try:
        with inner_fits():
            yield
    finally:
        if bar is not None:
            model._callbacks.remove(bar)
            bar._close()
