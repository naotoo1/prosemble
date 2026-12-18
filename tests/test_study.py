"""Tests of prosemble.core.study: runs kept on disk, continued and compared."""

import json
import os
import socket
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

from prosemble.core import study as study_module
from prosemble.core.evaluation import corrected_resampled_ttest
from prosemble.core.model_selection import GroupKFold, StratifiedKFold, clone
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.core.study import Run, Study, StudyChangedError
from prosemble.datasets import load_iris_jax
from prosemble.models import GLVQ


class Centroid:
    """Nearest class mean. The seed adds noise to the means, so seeds differ."""

    fits = 0                # counts every training in this process
    fail_for_seed = None    # a seed for which fit raises

    def __init__(self, shift=0.0, random_seed=0, warn=False):
        self.shift = shift
        self.random_seed = random_seed
        self.warn = warn

    def get_params(self, deep=True):
        return {'shift': self.shift, 'random_seed': self.random_seed, 'warn': self.warn}

    def fit(self, X, y):
        Centroid.fits += 1
        if self.random_seed == Centroid.fail_for_seed:
            raise FloatingPointError("training failed on purpose")
        if self.warn:
            warnings.warn("the loss went up", RuntimeWarning)
        noise = np.random.default_rng(self.random_seed).normal(scale=0.4, size=X.shape[1])
        self.classes_ = np.unique(y)
        self.means_ = np.stack([X[y == label].mean(axis=0) for label in self.classes_])
        self.means_ = self.means_ + self.shift + noise
        return self

    def predict(self, X):
        distances = ((X[:, None, :] - self.means_[None]) ** 2).sum(axis=2)
        return self.classes_[distances.argmin(axis=1)]


@pytest.fixture(autouse=True)
def fresh_counters():
    Centroid.fits = 0
    Centroid.fail_for_seed = None
    yield
    Centroid.fail_for_seed = None


def blobs(seed=0, n=60):
    """Three classes that overlap, so that scores differ between splits and seeds."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = rng.normal(size=(n, 4)) + 0.9 * y[:, None]
    return X, y


def make(root, **changes):
    settings = dict(
        datasets={'blobs': blobs()},
        models={'near': Centroid(), 'far': Centroid(shift=0.6)},
        cv=StratifiedKFold(3, random_seed=1), seeds=[0, 1])
    settings.update(changes)
    return Study('trial', root, **settings)


def keyed(study, *fields):
    """{(dataset, model, split, seed): the named fields} of the finished runs."""
    return {(row['dataset'], row['model'], row['split'], row['seed']):
            tuple(row[field] for field in fields) for row in study.results()}


def files(study):
    """Content of every result.json of a study."""
    return {str(path): path.read_bytes()
            for path in sorted(study.path.glob('runs/*/*/*/result.json'))}


# ---------------------------------------------------------------------------
# Results are those of training directly
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def iris():
    data = load_iris_jax()
    return np.asarray(data.input_data, dtype=np.float32), np.asarray(data.labels)


def lvq_models():
    return {'glvq': GLVQ(max_iter=15, lr=0.01),
            'scaled': Pipeline([('scale', StandardScaler()),
                                ('model', GLVQ(max_iter=15, lr=0.01))])}


@pytest.fixture(scope='module')
def lvq_study(iris, tmp_path_factory):
    study = Study('lvq', tmp_path_factory.mktemp('reference'), datasets={'iris': iris},
                  models=lvq_models(), cv=StratifiedKFold(3, random_seed=1), seeds=[0, 1])
    counts = study.run()
    assert counts == {'trained': 12, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 0}
    return study


def test_scores_equal_training_each_model_directly(lvq_study, iris):
    X, y = iris
    splits = list(StratifiedKFold(3, random_seed=1).split(X, y))
    scores = keyed(lvq_study, 'accuracy', 'balanced_accuracy')
    for seed in (0, 1):
        for number, (train, test) in enumerate(splits):
            plain = clone(lvq_models()['glvq'], random_seed=seed).fit(X[train], y[train])
            scaled = lvq_models()['scaled']
            scaled.set_params(model__random_seed=seed)
            scaled.fit(X[train], y[train])
            for label, model in (('glvq', plain), ('scaled', scaled)):
                predicted = np.asarray(model.predict(X[test]))
                recalls = [np.mean(predicted[y[test] == c] == c) for c in np.unique(y[test])]
                assert scores[('iris', label, number, seed)] == pytest.approx(
                    (np.mean(predicted == y[test]), np.mean(recalls)), abs=1e-12)
                stored = lvq_study.predictions('iris', label, number, seed)
                # the same test rows for every model and seed of a split
                assert np.array_equal(stored['test_index'], test)
                assert np.array_equal(stored['y_true'], y[test])
                assert np.array_equal(stored['y_pred'], predicted)


def test_the_seed_of_a_run_reaches_the_model_also_inside_a_pipeline(lvq_study):
    fingerprints = keyed(lvq_study, 'model_fingerprint')
    for model in ('glvq', 'scaled'):
        assert fingerprints[('iris', model, 0, 0)] != fingerprints[('iris', model, 0, 1)]


def test_interrupted_study_ends_with_the_results_of_an_uninterrupted_one(
        lvq_study, iris, tmp_path):
    def again():
        return Study('lvq', tmp_path, datasets={'iris': iris}, models=lvq_models(),
                     cv=StratifiedKFold(3, random_seed=1), seeds=[0, 1])

    assert again().run(max_runs=5)['remaining'] == 7
    counts = again().run()
    assert (counts['trained'], counts['reused']) == (7, 5)
    fields = ('accuracy', 'balanced_accuracy', 'model_fingerprint', 'n_iter')
    assert keyed(again(), *fields) == keyed(lvq_study, *fields)


# ---------------------------------------------------------------------------
# Reuse, extension, refusal of changes
# ---------------------------------------------------------------------------

def test_finished_runs_are_not_trained_again(tmp_path):
    assert make(tmp_path).run()['trained'] == 12
    before, trained = files(make(tmp_path)), Centroid.fits
    counts = make(tmp_path).run()
    assert counts == {'trained': 0, 'reused': 12, 'failed': 0, 'busy': 0, 'remaining': 0}
    assert Centroid.fits == trained
    assert files(make(tmp_path)) == before


def changed_data():
    X, y = blobs()
    X = X.copy()
    X[7, 2] += 1e-6
    return X, y


def reordered_data():
    X, y = blobs()
    order = np.arange(len(y))
    order[[0, 3]] = order[[3, 0]]          # two rows of one class change places
    return X[order], y[order]


@pytest.mark.parametrize('changes, named', [
    (dict(models={'near': Centroid(shift=0.1), 'far': Centroid(shift=0.6)}),
     'estimator.parameters.shift (was 0.0, now 0.1)'),
    (dict(datasets={'blobs': changed_data()}), 'data.fingerprint'),
    (dict(datasets={'blobs': reordered_data()}), 'data.fingerprint'),
    (dict(cv=StratifiedKFold(3, random_seed=2)), 'split_fingerprint'),
    (dict(cv=StratifiedKFold(4, random_seed=1)), 'n_splits (was 3, now 4)'),
    (dict(scoring=['accuracy']), 'scoring.balanced_accuracy'),
])
def test_a_changed_design_stops_the_study_and_names_the_change(tmp_path, changes, named):
    make(tmp_path).run()
    before, trained = files(make(tmp_path)), Centroid.fits
    changed = make(tmp_path, **changes)
    with pytest.raises(StudyChangedError) as error:
        changed.run()
    assert named in str(error.value)
    assert Centroid.fits == trained                 # nothing was trained
    assert files(make(tmp_path)) == before          # nothing was overwritten
    assert 'changed' in {row['status'] for row in changed.plan()}


def test_changed_groups_are_noticed(tmp_path):
    X, y = blobs()
    groups = np.arange(len(y)) // 2
    make(tmp_path, datasets={'blobs': (X, y, groups)}, cv=GroupKFold(3)).run()
    other = make(tmp_path, datasets={'blobs': (X, y, groups[::-1].copy())}, cv=GroupKFold(3))
    with pytest.raises(StudyChangedError, match='data.groups'):
        other.run()


def test_results_of_changed_models_are_not_reported(tmp_path):
    make(tmp_path).run()
    changed = make(tmp_path, models={'near': Centroid(shift=0.1), 'far': Centroid(shift=0.6)})
    for report in (changed.results, changed.score_table,
                   lambda: changed.compare('blobs', 'near', 'far')):
        with pytest.raises(StudyChangedError, match='shift'):
            report()


def test_extending_a_study_trains_only_what_is_new(tmp_path):
    make(tmp_path).run()
    wider = make(tmp_path, seeds=[0, 1, 2])
    assert wider.run() == {'trained': 6, 'reused': 12, 'failed': 0, 'busy': 0, 'remaining': 0}
    models = {'near': Centroid(), 'far': Centroid(shift=0.6), 'further': Centroid(shift=1.2)}
    wider = make(tmp_path, seeds=[0, 1, 2], models=models)
    assert (wider.run()['trained'], Centroid.fits) == (9, 12 + 6 + 9)
    wider = make(tmp_path, seeds=[0, 1, 2], models=models,
                 datasets={'blobs': blobs(), 'other': lambda: blobs(seed=5)})
    assert wider.run()['trained'] == 27
    # the earlier, smaller study still reads its own part
    assert len(make(tmp_path).results()) == 12
    assert make(tmp_path).score_table().table.shape == (1, 2)


def test_a_run_that_did_not_finish_is_trained_again(tmp_path):
    Centroid.fail_for_seed = 1
    with pytest.raises(FloatingPointError):
        make(tmp_path).run()
    states = [row['status'] for row in make(tmp_path).plan()]
    assert states.count('finished') == 1 and states.count('interrupted') == 1
    broken = make(tmp_path)._run_dir(Run('blobs', 'near', 0, 1))
    (broken / 'predictions.npz').write_bytes(b'half a file')
    assert not (broken / 'lock').exists()

    Centroid.fail_for_seed = None
    counts = make(tmp_path).run()
    assert (counts['trained'], counts['reused']) == (11, 1)
    stored = make(tmp_path).predictions('blobs', 'near', 0, 1)
    assert len(stored['y_pred']) == 20
    with pytest.raises(ValueError, match='not finished'):
        make(tmp_path, seeds=[0, 1, 2]).predictions('blobs', 'near', 0, 2)


def test_failing_runs_are_recorded_when_the_study_goes_on(tmp_path):
    Centroid.fail_for_seed = 1
    study = make(tmp_path, on_error='record')
    counts = study.run()
    assert (counts['trained'], counts['failed']) == (6, 6)
    errors = study.errors()
    assert len(errors) == 6
    assert {error['seed'] for error in errors} == {1}
    assert errors[0]['type'] == 'FloatingPointError'
    assert 'on purpose' in errors[0]['message'] and 'fit' in errors[0]['traceback']
    with pytest.raises(ValueError, match="'near' on dataset 'blobs' is not finished: 3 runs are missing"):
        study.score_table()

    Centroid.fail_for_seed = None
    assert study.run()['trained'] == 6
    assert study.errors() == []
    assert np.isfinite(study.score_table().table).all()


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------

def test_max_runs_and_time_limit_leave_the_rest_for_later(tmp_path):
    study = make(tmp_path)
    assert study.run(time_limit=0) == {
        'trained': 0, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 12}
    assert study.run(max_runs=5) == {
        'trained': 5, 'reused': 0, 'failed': 0, 'busy': 0, 'remaining': 7}
    assert [row['status'] for row in study.plan(verify=False)].count('pending') == 7
    assert study.run(max_runs=100)['trained'] == 7


# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------

def dead_pid():
    process = subprocess.Popen([sys.executable, '-c', 'pass'])
    process.wait()
    return process.pid


def lock_of(study, content, age=0.0):
    run_dir = study._run_dir(Run('blobs', 'near', 0, 0))
    run_dir.mkdir(parents=True)
    path = run_dir / 'lock'
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    if age:
        os.utime(path, (time.time() - age, time.time() - age))
    return path


@pytest.mark.parametrize('holder, age, taken_over', [
    (lambda: {'pid': os.getpid(), 'host': socket.gethostname(), 'time': time.time()}, 0, False),
    (lambda: {'pid': dead_pid(), 'host': socket.gethostname(), 'time': time.time()}, 0, True),
    (lambda: {'pid': 1, 'host': 'another-machine', 'time': time.time() - 60}, 0, False),
    (lambda: {'pid': 1, 'host': 'another-machine', 'time': time.time() - 7200}, 0, True),
    (lambda: '', 0, False),                 # is being written
    (lambda: '', 7200, True),               # was never written to the end
], ids=['live', 'dead', 'other-host', 'other-host-old', 'empty', 'empty-old'])
def test_a_run_held_by_a_live_process_is_left_alone(tmp_path, holder, age, taken_over):
    study = make(tmp_path, stale_lock_after=3600)
    path = lock_of(study, holder(), age)
    assert study.plan()[0]['status'] == ('pending' if taken_over else 'training')
    counts = study.run()
    assert (counts['trained'], counts['busy']) == ((12, 0) if taken_over else (11, 1))
    assert path.exists() != taken_over
    assert not list(study.path.glob('runs/*/*/*/lock.*'))
    if not taken_over:
        path.unlink()
        assert study.run()['trained'] == 1


HELPER = '''
import os, time
import numpy as np

class Slow:
    """Predicts the first label; writes one line per training."""
    def __init__(self, log, random_seed=0):
        self.log, self.random_seed = log, random_seed
    def get_params(self, deep=True):
        return {'log': self.log, 'random_seed': self.random_seed}
    def fit(self, X, y):
        with open(self.log, 'a') as file:
            file.write(f'{os.getpid()}\\n')
        time.sleep(0.1)
        self.label_ = y[0]
        return self
    def predict(self, X):
        return np.full(len(X), self.label_)

def study(root):
    from prosemble.core.study import Study
    y = np.arange(30) % 3
    X = np.arange(120, dtype=float).reshape(30, 4)
    return Study('shared', root, datasets={'data': (X, y)},
                 models={'slow': Slow(os.path.join(root, 'fits.log'))}, cv=3, seeds=[0, 1, 2, 3])
'''

RUNNER = '''
import json, os, sys, time
import study_helper
root = sys.argv[1]
open(os.path.join(root, f'ready.{os.getpid()}'), 'w').close()
while not os.path.exists(os.path.join(root, 'go')):
    time.sleep(0.01)
print(json.dumps(study_helper.study(root).run()))
'''


def test_two_processes_share_a_study_and_train_every_run_once(tmp_path, monkeypatch):
    (tmp_path / 'study_helper.py').write_text(HELPER)
    (tmp_path / 'runner.py').write_text(RUNNER)
    root = tmp_path / 'root'
    root.mkdir()
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join(
        [str(tmp_path)] + [entry for entry in sys.path if entry])}
    processes = [subprocess.Popen([sys.executable, str(tmp_path / 'runner.py'), str(root)],
                                  env=environment, stdout=subprocess.PIPE, text=True)
                 for _ in range(2)]
    deadline = time.time() + 120
    while len(list(root.glob('ready.*'))) < 2 and time.time() < deadline:
        time.sleep(0.05)
    (root / 'go').write_text('')
    counts = []
    for process in processes:
        output, _ = process.communicate(timeout=120)
        assert process.returncode == 0
        counts.append(json.loads(output.strip().splitlines()[-1]))

    assert sum(count['trained'] for count in counts) == 12
    assert all(count['failed'] == 0 and count['remaining'] == 0 for count in counts)
    assert len((root / 'fits.log').read_text().split()) == 12

    # this process computes the same signatures as the two others
    monkeypatch.syspath_prepend(str(tmp_path))
    import study_helper
    assert study_helper.study(str(root)).run()['reused'] == 12
    assert not list(root.glob('shared/runs/*/*/*/lock*'))


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------

def installed(monkeypatch, version):
    monkeypatch.setattr(study_module, '_environment',
                        lambda: {'packages': {'prosemble': version}})


@pytest.mark.parametrize('check, now, accepted', [
    ('same', '2.5.0', True), ('same', '2.5.1', False),
    ('same_minor', '2.5.1', True), ('same_minor', '2.6.0', False),
    ('same_minor', '3.5.0', False), ('any', '3.0.0', True),
])
def test_runs_of_another_version_are_mixed_only_when_allowed(
        tmp_path, monkeypatch, check, now, accepted):
    installed(monkeypatch, '2.5.0')
    make(tmp_path).run()
    installed(monkeypatch, now)
    study = make(tmp_path, versions=check, seeds=[0, 1, 2])
    if accepted:
        assert study.run()['trained'] == 6
    else:
        with pytest.raises(StudyChangedError, match=f'2.5.0.*{now}'):
            study.run()
        assert Centroid.fits == 12


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def test_score_table_and_comparison_follow_from_the_runs(tmp_path):
    study = make(tmp_path, datasets={'blobs': blobs(), 'other': lambda: blobs(seed=5, n=45)})
    study.run()
    rows = study.results()

    def scores(dataset, model, name='accuracy'):
        """Scores as (split, seed) array."""
        found = np.empty((3, 2))
        for row in rows:
            if (row['dataset'], row['model']) == (dataset, model):
                found[row['split'], row['seed']] = row[name]
        return found

    table = study.score_table('balanced_accuracy')
    assert (table.datasets, table.models) == (('blobs', 'other'), ('near', 'far'))
    for i, dataset in enumerate(table.datasets):
        for j, model in enumerate(table.models):
            assert table.table[i, j] == pytest.approx(
                scores(dataset, model, 'balanced_accuracy').mean(), abs=1e-12)

    result = study.compare('other', 'near', 'far')
    near, far = scores('other', 'near').mean(axis=1), scores('other', 'far').mean(axis=1)
    assert result == corrected_resampled_ttest(near, far, n_train=30, n_test=15)
    assert result.mean_difference == pytest.approx((near - far).mean())
    assert near.mean() != far.mean()
    reverse = study.compare('other', 'far', 'near')
    assert reverse.statistic == pytest.approx(-result.statistic)
    assert reverse.p_value == pytest.approx(result.p_value)


def test_reports_wait_for_every_run(tmp_path):
    study = make(tmp_path)
    study.run(max_runs=11)
    with pytest.raises(ValueError, match="'far' on dataset 'blobs' is not finished: 1 runs"):
        study.score_table()
    with pytest.raises(ValueError, match='not finished'):
        study.compare('blobs', 'near', 'far')
    assert len(study.results()) == 11


def test_given_splits_are_the_test_rows_of_the_runs(tmp_path):
    X, y = blobs()
    rows = np.arange(len(y))
    given = [(rows[rows % 4 != k], rows[rows % 4 == k]) for k in range(4)]
    study = make(tmp_path, cv=given, seeds=[0])
    assert study.run()['trained'] == 8
    for number, (_, test) in enumerate(given):
        assert np.array_equal(study.predictions('blobs', 'far', number, 0)['test_index'], test)
    moved = [(train, test) for train, test in given[::-1]]
    with pytest.raises(StudyChangedError, match='cv.fingerprint'):
        make(tmp_path, cv=moved, seeds=[0]).results()


def test_warnings_of_a_run_are_kept_with_it(tmp_path):
    models = {'quiet': Centroid(), 'loud': Centroid(warn=True)}
    study = make(tmp_path, models=models, seeds=[0])
    with pytest.warns(RuntimeWarning, match='the loss went up'):
        study.run()
    kept = make(tmp_path, models=models, seeds=[0]).warnings()
    assert [(entry['model'], entry['split'], entry['category'], entry['message'])
            for entry in kept] == [('loud', k, 'RuntimeWarning', 'the loss went up')
                                   for k in range(3)]
    assert {row['model']: row['warnings'] for row in study.results()} == {'quiet': 0, 'loud': 1}


def test_csv_holds_one_row_per_finished_run(tmp_path):
    import csv
    study = make(tmp_path)
    study.run()
    study.to_csv(tmp_path / 'runs.csv')
    with open(tmp_path / 'runs.csv', newline='') as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    expected = keyed(study, 'accuracy')
    for row in rows:
        key = (row['dataset'], row['model'], int(row['split']), int(row['seed']))
        assert float(row['accuracy']) == expected[key][0]


# ---------------------------------------------------------------------------
# What is refused at once
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('changes, message', [
    (dict(models={'../outside': Centroid()}), 'cannot be used as a model label'),
    (dict(datasets={'a/b': blobs()}), 'cannot be used as a dataset label'),
    (dict(models={'GLVQ': Centroid(), 'glvq': Centroid()}), 'upper and lower case'),
    (dict(seeds=[0, 0]), 'different from each other'),
    (dict(seeds=[-1]), 'non-negative'),
    (dict(seeds=[]), 'non-negative'),
    (dict(scoring=['f1']), "unknown score 'f1'"),
    (dict(versions='patch'), "versions='patch' is not one of"),
    (dict(on_error='ignore'), "on_error='ignore' is neither"),
    (dict(datasets={'one': blobs(), 'two': blobs(1)},
          cv=[(np.arange(40), np.arange(40, 60))]), 'one dataset only'),
])
def test_unusable_settings_are_refused_before_anything_is_written(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        make(tmp_path, **changes)
    assert not any(tmp_path.iterdir())


def test_a_dataset_that_is_not_x_and_y_is_refused(tmp_path):
    X, y = blobs()
    with pytest.raises(ValueError, match='X has 60 samples, y has 59'):
        make(tmp_path, datasets={'blobs': (X, y[:-1])}).run()
    with pytest.raises(ValueError, match=r'must be \(X, y\) or \(X, y, groups\)'):
        make(tmp_path, datasets={'blobs': lambda: X}).run()
