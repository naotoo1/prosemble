"""
A study: many training runs, kept on disk, that can be continued.

A :class:`Study` trains every model on every dataset, for every split of
a cross-validation and every seed. Each such run is written to its own
folder when it has finished. Calling :meth:`Study.run` again trains only
the runs that are missing, so a study survives an interruption, a time
limit or a crash, and can be extended by a model, a dataset or a seed.

Each run carries a signature: the SHA-256 of the settings of its model,
the fingerprint of its data, its split, its seed and the scores that are
computed. A finished run is reused only if its signature equals the one
the study would give it now. When it differs the study stops and names
what changed, so results of different settings are never mixed under one
name.

The layout on disk is::

    <root>/<name>/
        design.json                     what the study was last run with
        runs/<dataset>/<model>/split-003_seed-0/
            start.json               written before training
            predictions.npz            test indices, true and predicted labels
            model.npz                  the fitted model (with save_models=True)
            result.json             written last: scores and signature
            error.json                 only when the run failed
            lock                       only during the training of the run
"""

import csv
import hashlib
import json
import os
import re
import shutil
import socket
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np

from prosemble.core.evaluation import (
    ResampledTTestResult, confusion_matrix, corrected_resampled_ttest)
from prosemble.core.model_selection import _is_supervised, _resolve_cv, clone
from prosemble.core.progress import inner_fits
from prosemble.core.reproducibility import (
    _environment, _plain, data_fingerprint, fingerprint_arrays, model_fingerprint,
    split_fingerprint)

#: Version of the files a study writes. Raised when their content changes.
FORMAT = 1

_LABEL = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
_VERSION_RULES = ('same', 'same_minor', 'any')

# The named scores, from the counts of the confusion matrix in double precision.
_SCORES = {
    'accuracy': lambda y_true, y_pred: confusion_matrix(y_true, y_pred).accuracy,
    'balanced_accuracy': lambda y_true, y_pred: confusion_matrix(y_true, y_pred).balanced_accuracy,
}


class StudyChangedError(RuntimeError):
    """A finished run was made with other settings, data or software."""


class Run(NamedTuple):
    """Position of one training run in the grid of a study."""
    dataset: str
    model: str
    split: int
    seed: int


class ScoreTable(NamedTuple):
    """Mean score of every model on every dataset.

    Attributes
    ----------
    table : ndarray of shape (n_datasets, n_models)
        Mean over the splits and seeds; ready for
        :func:`~prosemble.core.evaluation.friedman_test`.
    datasets, models : tuple of str
        Labels of the rows and columns.
    """
    table: np.ndarray
    datasets: tuple
    models: tuple


# ---------------------------------------------------------------------------
# Describing a run
# ---------------------------------------------------------------------------

def _setting(value):
    if hasattr(value, 'get_params') and not isinstance(value, type):
        return _model_description(value)
    if isinstance(value, (list, tuple)):
        return [_setting(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _setting(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    return _plain(value)


def _model_description(estimator):
    """An estimator as JSON: its class and its settings, also of estimators inside it."""
    parameters = estimator.get_params(deep=False)
    return {
        'class': f'{type(estimator).__module__}.{type(estimator).__qualname__}',
        'parameters': {str(name): _setting(value)
                       for name, value in sorted(parameters.items())},
    }


def _canonical(value):
    """One text for one content: sorted keys, no optional spaces."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def _signature(fields):
    return 'sha256:' + hashlib.sha256(_canonical(fields).encode('ascii')).hexdigest()


_ABSENT = object()


def _changed_fields(stored, current, path=''):
    """Where two JSON values differ: a list of (dotted path, stored, current)."""
    if isinstance(stored, dict) and isinstance(current, dict):
        found = []
        for key in sorted(set(stored) | set(current)):
            where = f'{path}.{key}' if path else str(key)
            found.extend(_changed_fields(
                stored.get(key, _ABSENT), current.get(key, _ABSENT), where))
        return found
    if (isinstance(stored, list) and isinstance(current, list)
            and len(stored) == len(current)):
        found = []
        for number, (a, b) in enumerate(zip(stored, current)):
            found.extend(_changed_fields(a, b, f'{path}[{number}]'))
        return found
    return [] if stored == current else [(path or 'value', stored, current)]


def _shown(value):
    if value is _ABSENT:
        return 'absent'
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= 60 else text[:57] + '...'


def _changes(differences):
    """The differences as text: ``path (was old, now new)``."""
    return '; '.join(f'{path} (was {_shown(old)}, now {_shown(new)})'
                     for path, old, new in differences) or 'unknown'


def _seed_parameters(estimator):
    """Names of the ``random_seed`` parameters of an estimator or pipeline."""
    names = []
    if 'random_seed' in estimator.get_params(deep=False):
        names.append('random_seed')
    try:
        nested = estimator.get_params(deep=True)
    except TypeError:
        nested = {}
    names.extend(name for name in nested if name.endswith('__random_seed'))
    return sorted(set(names))


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _write_atomic(path, write):
    """Write a file so that it is either complete or absent."""
    path = Path(path)
    partial = path.parent / f'.{path.name}.{socket.gethostname()}.{os.getpid()}.tmp'
    try:
        write(partial)
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()


def _write_json(path, content):
    def write(target):
        with open(target, 'w', encoding='utf-8') as file:
            json.dump(content, file, indent=2, sort_keys=True)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
    _write_atomic(path, write)


def _read_json(path):
    with open(path, encoding='utf-8') as file:
        return json.load(file)


def _process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError, OverflowError):
        return False
    return True


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------

class Study:
    """Train every model on every dataset, split and seed; keep and reuse the runs.

    Parameters
    ----------
    name : str
        Name of the study and of its folder under ``root``.
    root : str or path
        Folder that holds studies.
    datasets : dict
        ``{label: data}`` with ``data`` a tuple ``(X, y)`` or
        ``(X, y, groups)``, or a function without arguments that returns
        such a tuple. A function is called only when the dataset is needed,
        and one dataset is held in memory at a time.
    models : dict
        ``{label: estimator}``. Every run trains a fresh copy.
    cv : int, splitter or list of (train, test) index pairs, default=5
        As in :func:`~prosemble.core.model_selection.cross_val_score`. The
        splits of a dataset are computed once and are the same for every
        model and seed, so the models can be compared split by split. A
        list of index pairs is only possible with one dataset.
    seeds : sequence of int, default=(0,)
        Each seed trains every split one time. The seed is set as the
        ``random_seed`` of the model (of every step, for a pipeline). A
        model without ``random_seed`` is still trained for each seed, with
        equal results.
    scoring : sequence of str or dict, default=('accuracy', 'balanced_accuracy')
        ``'accuracy'`` and ``'balanced_accuracy'``, computed from the
        counts of the confusion matrix in double precision, or
        ``{name: function}`` with ``function(y_true, y_pred) -> float``.
    split_seed : int, default=0
        Seed of the splits when ``cv`` is an integer.
    save_models : bool, default=False
        Also save the fitted model of every run (``model.npz``).
    on_error : {'raise', 'record'}, default='raise'
        With ``'raise'`` an error in a run ends :meth:`run` with that
        error. With ``'record'`` the error is written to the folder of the
        run and the study goes on; :meth:`run` counts such runs as
        ``failed``.
    versions : {'same', 'same_minor', 'any'}, default='same'
        Which runs of other prosemble versions may be reused: none, those
        of the same major and minor version, or all.
    stale_lock_after : float, default=86400
        Seconds after which the lock of a process on another machine counts
        as abandoned; choose it longer than the longest run. A lock of this
        machine is abandoned as soon as its process no longer exists.
    description : str, default=''
        Free text, stored in ``design.json``. May change at any time.

    Notes
    -----
    What identifies a run: the settings of its model (``get_params``,
    nested estimators included), the fingerprint of the data and of the
    groups, the indices of its split, its seed and the names of the scores.
    A function among the settings is identified by its name and the values
    it was built with (so ``optax.adam(0.001)`` and ``optax.adam(0.5)``
    differ), an object without ``get_params`` by its class and its public
    attributes. The code of a function is not part of it: if you change the
    body of your own function, use a new model label. The versions of the installed packages
    are stored with every run and checked as ``versions`` says.

    Labels are used as folder names. Allowed are letters, digits, ``_``,
    ``.`` and ``-``; the first character is a letter or a digit.

    One study can be run by several processes at once, on one machine or
    on a shared file system: a run is taken by one process and passed over
    by the others.

    Examples
    --------
    >>> from prosemble.core.study import Study
    >>> from prosemble.core.model_selection import StratifiedKFold
    >>> study = Study(
    ...     'lvq-comparison', 'studies',
    ...     datasets={'iris': (X_iris, y_iris), 'wine': load_wine},
    ...     models={'glvq': GLVQ(max_iter=100), 'gmlvq': GMLVQ(max_iter=100)},
    ...     cv=StratifiedKFold(5), seeds=[0, 1, 2])
    >>> study.run()                 # trains what is missing
    {'trained': 60, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 0}
    >>> study.run()                 # nothing left to do
    {'trained': 0, 'reused': 60, 'failed': 0, 'busy': 0, 'remaining': 0}
    >>> study.score_table('balanced_accuracy').table
    >>> study.compare('wine', 'gmlvq', 'glvq')
    """

    def __init__(self, name, root, *, datasets, models, cv=5, seeds=(0,),
                 scoring=('accuracy', 'balanced_accuracy'), split_seed=0,
                 save_models=False, on_error='raise', versions='same',
                 stale_lock_after=86400.0, description=''):
        self._check_label(name, 'the name of the study')
        if not isinstance(datasets, dict) or not datasets:
            raise ValueError("datasets must be a non-empty dict {label: data}")
        if not isinstance(models, dict) or not models:
            raise ValueError("models must be a non-empty dict {label: estimator}")
        for label in datasets:
            self._check_label(label, 'a dataset label')
        for labels, what in ((datasets, 'dataset'), (models, 'model')):
            folded = [label.lower() for label in labels if isinstance(label, str)]
            if len(set(folded)) != len(folded):
                raise ValueError(
                    f"two {what} labels differ only in upper and lower case, which is "
                    f"one folder on some file systems: {sorted(labels)}")
        for label, estimator in models.items():
            self._check_label(label, 'a model label')
            for method in ('get_params', 'fit', 'predict'):
                if not hasattr(estimator, method):
                    raise TypeError(f"model {label!r} has no {method}() method")
            if save_models and not hasattr(estimator, 'save'):
                raise TypeError(f"save_models=True, but model {label!r} has no save() method")

        seeds = list(seeds)
        if not seeds or any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                            or seed < 0 for seed in seeds):
            raise ValueError(f"seeds must be non-negative integers, got {seeds!r}")
        if len(set(int(seed) for seed in seeds)) != len(seeds):
            raise ValueError(f"seeds must be different from each other, got {seeds!r}")
        if versions not in _VERSION_RULES:
            raise ValueError(f"versions={versions!r} is not one of {_VERSION_RULES}")
        if on_error not in ('raise', 'record'):
            raise ValueError(f"on_error={on_error!r} is neither 'raise' nor 'record'")

        if isinstance(scoring, str):
            scoring = (scoring,)
        if isinstance(scoring, dict):
            scorers = dict(scoring)
        else:
            scorers = {name: name for name in scoring}
        if not scorers:
            raise ValueError("scoring is empty")
        for score in scorers:
            if not isinstance(score, str) or not score:
                raise ValueError(f"the names of the scores must be strings, got {score!r}")
        self._scorers = {}
        for score, how in scorers.items():
            if isinstance(how, str):
                if how not in _SCORES:
                    raise ValueError(
                        f"unknown score {how!r}: use one of {sorted(_SCORES)}, or "
                        "a dict {name: function(y_true, y_pred)}")
                how = _SCORES[how]
            elif not callable(how):
                raise TypeError(f"score {score!r} must be a name or a function, got {how!r}")
            self._scorers[score] = how
        self._scoring_description = {
            score: how if isinstance(how, str) else _plain(how)
            for score, how in sorted(scorers.items())}

        is_plan = not (isinstance(cv, (int, np.integer)) or hasattr(cv, 'split'))
        if is_plan:
            cv = [(np.asarray(train), np.asarray(test)) for train, test in cv]
            if len(datasets) > 1:
                raise ValueError(
                    "cv is a list of index pairs, which fits one dataset only; "
                    "use a splitter for a study with several datasets")

        self.name = name
        self.root = Path(root)
        self.path = self.root / name
        self.datasets = dict(datasets)
        self.models = dict(models)
        self.cv = cv
        self.seeds = [int(seed) for seed in seeds]
        self.split_seed = int(split_seed)
        self.save_models = bool(save_models)
        self.on_error = on_error
        self.versions = versions
        self.stale_lock_after = float(stale_lock_after)
        self.description = str(description)
        self._seed_names = {label: _seed_parameters(estimator)
                            for label, estimator in self.models.items()}
        if isinstance(cv, (int, np.integer)):
            self._cv_description = {'folds': int(cv), 'split_seed': self.split_seed}
        elif is_plan:
            self._cv_description = {'given_splits': len(cv), 'fingerprint': split_fingerprint(cv)}
        else:
            self._cv_description = {
                'class': f'{type(cv).__module__}.{type(cv).__qualname__}',
                'settings': _setting(dict(sorted(vars(cv).items())))}

    # ----------------------------------------------------------- helpers

    @staticmethod
    def _check_label(label, what):
        if not isinstance(label, str) or not _LABEL.match(label) or label in ('.', '..'):
            raise ValueError(
                f"{label!r} cannot be used as {what}: allowed are letters, digits, "
                "'_', '.' and '-', and the first character is a letter or a digit")

    def _run_dir(self, run):
        return (self.path / 'runs' / run.dataset / run.model
                / f'split-{run.split:03d}_seed-{run.seed}')

    def _load(self, label):
        """Data, splits and fingerprints of one dataset."""
        data = self.datasets[label]
        if callable(data):
            data = data()
        if not isinstance(data, (tuple, list)) or len(data) not in (2, 3):
            raise ValueError(
                f"dataset {label!r} must be (X, y) or (X, y, groups), got "
                f"{type(data).__name__}")
        X, y = np.asarray(data[0]), np.asarray(data[1])
        groups = None if len(data) == 2 or data[2] is None else np.asarray(data[2])
        if len(X) != len(y):
            raise ValueError(f"dataset {label!r}: X has {len(X)} samples, y has {len(y)}")
        if y.dtype == object or X.dtype == object:
            raise ValueError(
                f"dataset {label!r}: X and y must be arrays of numbers or strings, "
                f"got dtypes {X.dtype} and {y.dtype}")
        splits = _resolve_cv(self.cv, X, y, groups, self.split_seed)
        described = {
            'fingerprint': data_fingerprint(X, y),
            'groups': None if groups is None else fingerprint_arrays({'groups': groups}),
            'n_samples': int(len(X)),
        }
        fingerprints = [split_fingerprint([split]) for split in splits]
        return X, y, splits, described, fingerprints

    def _estimator(self, run):
        names = self._seed_names[run.model]
        return clone(self.models[run.model], **{name: run.seed for name in names})

    def _model_fields(self, run):
        """The part of a signature that needs no data."""
        return {
            'format': FORMAT,
            'dataset': run.dataset,
            'model': run.model,
            'estimator': _model_description(self._estimator(run)),
            'seed': run.seed,
            'seed_parameters': self._seed_names[run.model],
            'split': run.split,
            'cv': self._cv_description,
            'scoring': self._scoring_description,
        }

    def _fields(self, run, described, fingerprints):
        fields = self._model_fields(run)
        fields['data'] = described
        fields['n_splits'] = len(fingerprints)
        fields['split_fingerprint'] = fingerprints[run.split]
        return fields

    def _grid(self, label, n_splits):
        return [Run(label, model, split, seed)
                for model in self.models for split in range(n_splits) for seed in self.seeds]

    def _check_version(self, run, completed):
        if self.versions == 'any':
            return
        current = _environment()['packages'].get('prosemble')
        stored = completed.get('environment', {}).get('packages', {}).get('prosemble')
        same = current == stored
        if self.versions == 'same_minor' and current and stored:
            same = current.split('.')[:2] == stored.split('.')[:2]
        if not same:
            raise StudyChangedError(
                f"run {tuple(run)} of study {self.name!r} was finished with prosemble "
                f"{stored}, the installed version is {current}. With versions="
                f"{self.versions!r} such runs are not reused: give the study another "
                "name, or pass versions='same_minor' or 'any'.")

    def _check_unchanged(self, run, completed, fields):
        if completed.get('format') != FORMAT:
            raise StudyChangedError(
                f"run {tuple(run)} of study {self.name!r} was written in format "
                f"{completed.get('format')!r}; this version reads format {FORMAT}")
        if completed.get('signature') == _signature(fields):
            return
        changed = _changed_fields(completed.get('signature_fields', {}), fields)
        raise StudyChangedError(
            f"run {tuple(run)} of study {self.name!r} was finished with other "
            f"settings or data. Differences: {_changes(changed)}. "
            "A finished run is not replaced: give the changed model or dataset "
            "another label, or the study another name.")

    # ------------------------------------------------------------- locks

    def _lock_is_abandoned(self, text, modified):
        """Whether the process that wrote this lock no longer works on the run."""
        try:
            holder = json.loads(text)
            pid, host, taken = int(holder['pid']), holder['host'], float(holder['time'])
        except (ValueError, KeyError, TypeError):
            # being written right now, or damaged: judge by its age
            return time.time() - modified > self.stale_lock_after
        if host == socket.gethostname():
            return not _process_alive(pid)
        return time.time() - taken > self.stale_lock_after

    @staticmethod
    def _read_lock(path):
        """Text and time of change of a lock, or None if there is none."""
        try:
            return path.read_text(encoding='utf-8'), path.stat().st_mtime
        except OSError:
            return None

    def _remove_abandoned(self, path):
        """Remove the lock at ``path`` if its owner is gone. True if it is free now.

        The lock is moved aside before it is judged a second time, so that of
        several processes that find the same abandoned lock only one removes
        it, and a lock taken in the meantime is put back.
        """
        found = self._read_lock(path)
        if found is None:
            return True
        if not self._lock_is_abandoned(*found):
            return False
        aside = path.with_name(f'lock.{socket.gethostname()}.{os.getpid()}.{time.time_ns()}')
        try:
            os.rename(path, aside)
        except OSError:
            return True                          # another process removed it
        moved = self._read_lock(aside)
        if moved is not None and moved[0] != found[0]:
            # not the lock that was judged: a process has taken the run since
            try:
                os.link(aside, path)
            except OSError:
                pass
            aside.unlink(missing_ok=True)
            return False
        aside.unlink(missing_ok=True)
        return True

    def _acquire(self, run_dir):
        """Take the run for this process. False if another process holds it."""
        path = run_dir / 'lock'
        content = json.dumps({'pid': os.getpid(), 'host': socket.gethostname(),
                              'time': time.time()})
        for attempt in range(2):
            try:
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if attempt or not self._remove_abandoned(path):
                    return False
                continue
            with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
                file.write(content)
            return True
        return False

    @staticmethod
    def _release(run_dir):
        try:
            (run_dir / 'lock').unlink()
        except FileNotFoundError:
            pass

    def _status(self, run_dir):
        if (run_dir / 'result.json').exists():
            return 'finished'
        lock = self._read_lock(run_dir / 'lock')
        if lock is not None and not self._lock_is_abandoned(*lock):
            return 'training'
        if run_dir.exists() and any(not entry.name.startswith('lock')
                                    for entry in run_dir.iterdir()):
            return 'interrupted'
        return 'pending'

    # --------------------------------------------------------------- run

    def plan(self, verify=True):
        """All runs of the study with their state. Trains nothing.

        Parameters
        ----------
        verify : bool, default=True
            Compare the signature of every finished run with the current
            settings and data, which loads every dataset. With False only
            the files are looked at.

        Returns
        -------
        list of dict
            One per run, with ``dataset``, ``model``, ``split``, ``seed``,
            ``path`` and ``status``: ``'finished'``, ``'pending'``,
            ``'interrupted'`` (started but not finished: it will be
            restarted), ``'training'`` (another process is at it), or
            ``'changed'`` (finished with other settings or data; ``run``
            will stop at it).
        """
        rows = []
        for label in self.datasets:
            if verify:
                _, _, splits, described, fingerprints = self._load(label)
                n_splits = len(splits)
            else:
                n_splits = self._splits_without_data(label)
            for run in self._grid(label, n_splits):
                run_dir = self._run_dir(run)
                status = self._status(run_dir)
                if status == 'finished' and verify:
                    completed = _read_json(run_dir / 'result.json')
                    if completed.get('signature') != _signature(
                            self._fields(run, described, fingerprints)):
                        status = 'changed'
                rows.append({**run._asdict(), 'status': status, 'path': str(run_dir)})
        return rows

    def _splits_without_data(self, label):
        """Number of splits of a dataset, from cv if it says, else from the folders."""
        if isinstance(self.cv, (int, np.integer)):
            return int(self.cv)
        if not hasattr(self.cv, 'split'):
            return len(self.cv)
        try:
            return int(self.cv.get_n_splits())
        except (TypeError, AttributeError):
            pass
        found = -1
        base = self.path / 'runs' / label
        if base.exists():
            for folder in base.glob('*/split-*_seed-*'):
                match = re.match(r'split-(\d+)_seed-\d+$', folder.name)
                if match:
                    found = max(found, int(match.group(1)))
        return found + 1

    def run(self, max_runs=None, time_limit=None, verbose=False):
        """Train the runs that are not finished.

        Parameters
        ----------
        max_runs : int, optional
            Train at most this many runs in this call.
        time_limit : float, optional
            Start no new run once this many seconds have passed in this
            call. A run that has started is finished.
        verbose : bool, default=False
            Print one line per run that is trained, with its scores and the
            time it took.

        Returns
        -------
        dict
            Number of runs ``trained`` now, ``reused`` because they were
            finished, ``failed`` (with ``on_error='record'``),
            ``busy`` by another process, and ``remaining`` because of
            ``max_runs`` or ``time_limit``.

        Raises
        ------
        StudyChangedError
            If a finished run was made with other settings, data, splits
            or, depending on ``versions``, another version.
        """
        started = time.monotonic()
        counts = {'trained': 0, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 0}
        self.path.mkdir(parents=True, exist_ok=True)
        self._write_study_file()

        for label in self.datasets:
            X, y, splits, described, fingerprints = self._load(label)
            for run in self._grid(label, len(splits)):
                run_dir = self._run_dir(run)
                fields = self._fields(run, described, fingerprints)
                if (run_dir / 'result.json').exists():
                    completed = _read_json(run_dir / 'result.json')
                    self._check_unchanged(run, completed, fields)
                    self._check_version(run, completed)
                    counts['reused'] += 1
                    continue
                out_of_budget = (
                    (max_runs is not None and counts['trained'] + counts['failed'] >= max_runs)
                    or (time_limit is not None and time.monotonic() - started >= time_limit))
                if out_of_budget:
                    counts['remaining'] += 1
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                if not self._acquire(run_dir):
                    counts['busy'] += 1
                    continue
                try:
                    if (run_dir / 'result.json').exists():      # finished meanwhile
                        counts['reused'] += 1
                        continue
                    try:
                        self._execute(run, run_dir, fields, X, y, splits[run.split])
                    except Exception as error:
                        if self.on_error == 'raise':
                            raise
                        _write_json(run_dir / 'error.json', {
                            **run._asdict(), 'type': type(error).__name__,
                            'message': str(error), 'traceback': traceback.format_exc(),
                            'time': _now()})
                        counts['failed'] += 1
                    else:
                        counts['trained'] += 1
                        if verbose:
                            done = _read_json(run_dir / 'result.json')
                            scores = ', '.join(f'{name} {value:.4f}'
                                               for name, value in done['scores'].items())
                            print(f"{run.dataset} / {run.model} / split {run.split} / "
                                  f"seed {run.seed}: {scores} "
                                  f"({done['runtime_seconds']:.1f} s)", flush=True)
                finally:
                    self._release(run_dir)
        return counts

    def _execute(self, run, run_dir, fields, X, y, split):
        # what an earlier, unfinished attempt left behind
        for leftover in run_dir.iterdir():
            if not leftover.name.startswith('lock'):
                shutil.rmtree(leftover) if leftover.is_dir() else leftover.unlink()
        signature = _signature(fields)
        _write_json(run_dir / 'start.json', {
            'format': FORMAT, **run._asdict(), 'signature': signature,
            'started': _now(), 'host': socket.gethostname(), 'pid': os.getpid()})

        train, test = split
        estimator = self._estimator(run)
        begin = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with inner_fits():
                if _is_supervised(estimator):
                    estimator.fit(X[train], y[train])
                else:
                    estimator.fit(X[train])
            predicted = np.asarray(estimator.predict(X[test]))
        runtime = time.perf_counter() - begin
        raised = []
        for warning in caught:                 # kept with the run, and shown as usual
            entry = {'category': warning.category.__name__, 'message': str(warning.message)}
            if entry not in raised:
                raised.append(entry)
            warnings.warn_explicit(warning.message, warning.category,
                                   warning.filename, warning.lineno)
        # of a pipeline: its last step, the model
        fitted_model = estimator.steps[-1][1] if hasattr(estimator, 'steps') else estimator
        epochs = getattr(fitted_model, 'n_iter_', None)
        if predicted.shape != (len(test),):
            raise ValueError(
                f"predict returned shape {predicted.shape} for {len(test)} test samples")
        scores = {name: float(scorer(y[test], predicted))
                  for name, scorer in self._scorers.items()}

        def write_predictions(target):
            with open(target, 'wb') as file:
                np.savez(file, test_index=np.asarray(test, dtype=np.int64),
                         y_true=y[test], y_pred=predicted)
        _write_atomic(run_dir / 'predictions.npz', write_predictions)
        if self.save_models:
            estimator.save(str(run_dir / 'model.npz'))
        try:
            fitted = model_fingerprint(fitted_model)
        except (TypeError, ValueError):
            fitted = None                     # not a model with fitted arrays
        _write_json(run_dir / 'result.json', {
            'format': FORMAT, **run._asdict(),
            'signature': signature, 'signature_fields': fields,
            'scores': scores, 'n_train': int(len(train)), 'n_test': int(len(test)),
            'runtime_seconds': runtime, 'model_fingerprint': fitted,
            'n_iter': None if epochs is None else int(epochs), 'warnings': raised,
            'environment': _environment(), 'completed': _now()})

    def _write_study_file(self):
        _write_json(self.path / 'design.json', {
            'format': FORMAT, 'name': self.name, 'description': self.description,
            'datasets': list(self.datasets), 'seeds': self.seeds,
            'models': {label: _model_description(estimator)
                       for label, estimator in self.models.items()},
            'cv': repr(self.cv) if isinstance(self.cv, (int, np.integer)) or hasattr(
                self.cv, 'split') else f'{len(self.cv)} given splits',
            'split_seed': self.split_seed, 'scoring': self._scoring_description,
            'environment': _environment(), 'updated': _now()})

    # ----------------------------------------------------------- results

    def _completed(self):
        """Finished runs of the current grid, checked against the model settings."""
        rows = []
        for label in self.datasets:
            for model in self.models:
                base = self.path / 'runs' / label / model
                if not base.exists():
                    continue
                for folder in sorted(base.glob('split-*_seed-*')):
                    match = re.match(r'split-(\d+)_seed-(\d+)$', folder.name)
                    if not match or int(match.group(2)) not in self.seeds:
                        continue
                    file = folder / 'result.json'
                    if not file.exists():
                        continue
                    completed = _read_json(file)
                    run = Run(label, model, int(match.group(1)), int(match.group(2)))
                    stored = completed.get('signature_fields', {})
                    current = self._model_fields(run)
                    changed = _changed_fields({key: stored.get(key) for key in current}, current)
                    if changed:
                        raise StudyChangedError(
                            f"run {tuple(run)} of study {self.name!r} was finished with "
                            f"other settings. Differences: {_changes(changed)}. Give "
                            "the changed model another label, or the study another name.")
                    rows.append((run, completed))
        return rows

    def results(self):
        """The finished runs, one dict per run.

        Each has ``dataset``, ``model``, ``split``, ``seed``, one entry per
        score, ``n_train``, ``n_test``, ``n_iter`` (epochs trained, None if
        the model does not say), ``runtime_seconds`` (training and
        prediction, compilation included), ``warnings`` (how many different
        warnings the run raised, see :meth:`warnings`),
        ``model_fingerprint`` (of the fitted model; of the last step for a
        pipeline) and ``path``. The settings of the models are
        compared with those the runs were made with; the data are compared
        by :meth:`run` and :meth:`plan`.
        """
        return [{**run._asdict(), **completed['scores'],
                 'n_train': completed['n_train'], 'n_test': completed['n_test'],
                 'n_iter': completed['n_iter'],
                 'runtime_seconds': completed['runtime_seconds'],
                 'warnings': len(completed['warnings']),
                 'model_fingerprint': completed['model_fingerprint'],
                 'path': str(self._run_dir(run))}
                for run, completed in self._completed()]

    def warnings(self):
        """The warnings raised while the finished runs were trained.

        A warning printed on a cluster is easily lost; here it stays with
        the run that raised it.

        Returns
        -------
        list of dict
            ``dataset``, ``model``, ``split``, ``seed``, ``category`` and
            ``message``, one per different warning of a run.
        """
        return [{**run._asdict(), **warning}
                for run, completed in self._completed()
                for warning in completed['warnings']]

    def errors(self):
        """The recorded errors of runs that failed and are not finished since."""
        found = []
        for file in sorted((self.path / 'runs').glob('*/*/split-*_seed-*/error.json')):
            if not (file.parent / 'result.json').exists():
                found.append(_read_json(file))
        return found

    def _score(self, scoring):
        if scoring not in self._scorers:
            raise ValueError(f"scoring must be one of {sorted(self._scorers)}, got {scoring!r}")
        return scoring

    def _by_split(self, dataset, model, scoring, rows):
        """Scores of a model on a dataset: {split: mean over the seeds}, complete or an error."""
        values, counts = {}, set()
        for run, completed in rows:
            if run.dataset == dataset and run.model == model:
                values.setdefault(run.split, {})[run.seed] = (
                    completed['scores'][scoring], completed['n_train'], completed['n_test'])
                counts.add(completed['signature_fields']['n_splits'])
        if len(counts) > 1:
            raise StudyChangedError(
                f"the runs of model {model!r} on dataset {dataset!r} were made with "
                f"different numbers of splits: {sorted(counts)}")
        n_splits = counts.pop() if counts else 0
        values = {split: by_seed for split, by_seed in values.items() if split < n_splits}
        missing = [(split, seed) for split in range(n_splits) for seed in self.seeds
                   if seed not in values.get(split, {})]
        if not values or missing:
            raise ValueError(
                f"model {model!r} on dataset {dataset!r} is not finished"
                + (f": {len(missing)} runs are missing" if values else ": no run is finished")
                + ". Call run() first.")
        return values

    def score_table(self, scoring='accuracy'):
        """Mean score of every model on every dataset, over splits and seeds.

        Parameters
        ----------
        scoring : str
            One of the scores of the study.

        Returns
        -------
        ScoreTable
            ``table`` of shape (n_datasets, n_models), with the labels.

        Raises
        ------
        ValueError
            If a run of the grid is not finished: a mean over a part of the
            splits would not be comparable between models.
        """
        scoring = self._score(scoring)
        rows = self._completed()
        table = np.empty((len(self.datasets), len(self.models)))
        for i, dataset in enumerate(self.datasets):
            sizes = set()
            for j, model in enumerate(self.models):
                values = self._by_split(dataset, model, scoring, rows)
                sizes.add(len(values))
                table[i, j] = np.mean([score for by_seed in values.values()
                                       for score, _, _ in by_seed.values()])
            if len(sizes) != 1:
                raise ValueError(f"the models have different numbers of splits on {dataset!r}")
        return ScoreTable(table, tuple(self.datasets), tuple(self.models))

    def compare(self, dataset, model_a, model_b, scoring='accuracy') -> ResampledTTestResult:
        """Corrected resampled t-test of two models on one dataset.

        The scores of each split are averaged over the seeds, then the two
        models are compared split by split with
        :func:`~prosemble.core.evaluation.corrected_resampled_ttest`.

        Parameters
        ----------
        dataset, model_a, model_b : str
            Labels.
        scoring : str
            One of the scores of the study.

        Returns
        -------
        ResampledTTestResult
            ``mean_difference`` is the score of ``model_a`` minus that of
            ``model_b``.
        """
        scoring = self._score(scoring)
        for label, known, what in ((dataset, self.datasets, 'dataset'),
                                   (model_a, self.models, 'model'), (model_b, self.models, 'model')):
            if label not in known:
                raise ValueError(f"unknown {what} {label!r}")
        rows = self._completed()
        a = self._by_split(dataset, model_a, scoring, rows)
        b = self._by_split(dataset, model_b, scoring, rows)
        if a.keys() != b.keys():
            raise ValueError("the two models have different splits")
        order = sorted(a)
        mean = lambda values, split, column: float(np.mean(
            [entry[column] for entry in values[split].values()]))
        return corrected_resampled_ttest(
            [mean(a, split, 0) for split in order], [mean(b, split, 0) for split in order],
            n_train=np.mean([mean(a, split, 1) for split in order]),
            n_test=np.mean([mean(a, split, 2) for split in order]))

    def predictions(self, dataset, model, split, seed):
        """Test indices, true and predicted labels of one finished run.

        Returns
        -------
        dict
            ``test_index`` (rows of the dataset), ``y_true``, ``y_pred``.
            The rows are the same for every model and seed of a split.
        """
        run_dir = self._run_dir(Run(dataset, model, int(split), int(seed)))
        if not (run_dir / 'result.json').exists():
            raise ValueError(f"run {(dataset, model, split, seed)} is not finished")
        with np.load(run_dir / 'predictions.npz', allow_pickle=False) as stored:
            return {name: stored[name] for name in ('test_index', 'y_true', 'y_pred')}

    def to_csv(self, path):
        """Write :meth:`results` to a CSV file, one row per finished run."""
        rows = self.results()
        if not rows:
            raise ValueError("no run is finished")
        with open(path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def __repr__(self):
        return (f"Study({self.name!r}, datasets={list(self.datasets)}, "
                f"models={list(self.models)}, seeds={self.seeds})")
