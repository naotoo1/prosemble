"""The comparison of two versions must not miss a model that became worse."""

import pathlib
import subprocess
import sys

import json
import pytest

SCRIPT = pathlib.Path(__file__).parents[1] / 'benchmarks' / 'releases' / 'compare.py'


def run(tmp_path, old, new, accepted=''):
    paths = []
    for name, rows in (('old', old), ('new', new)):
        paths.append(tmp_path / f'{name}.jsonl')
        paths[-1].write_text(''.join(
            json.dumps(dict(model=model, dataset='iris', scores=scores, error=error)) + '\n'
            for model, (scores, error) in rows.items()))
    (tmp_path / 'accepted.txt').write_text(accepted)
    done = subprocess.run([sys.executable, SCRIPT, *paths, '--accepted', tmp_path / 'accepted.txt'],
                          capture_output=True, text=True)
    assert done.returncode in (0, 1) and not done.stderr, done.stderr
    return done.returncode, done.stdout


GOOD = ([0.9, 0.8, 0.9], None)


@pytest.mark.parametrize('new, group', [
    ({}, 'gone'),
    ({'A': ([], 'ValueError: x')}, 'new error'),
    ({'A': ([0.8, 0.7, 0.8], None)}, 'worse'),
    ({'A': GOOD, 'B': ([], 'ValueError: x')}, 'new error'),
])
def test_a_regression_fails(tmp_path, new, group):
    code, report = run(tmp_path, {'A': GOOD}, new)
    assert code == 1 and f'**{group}**' in report


@pytest.mark.parametrize('new', [
    {'A': GOOD},
    {'A': ([0.7, 0.9, 0.9], None)},     # within the scatter of the seeds
    {'A': ([1.0, 1.0, 1.0], None), 'B': GOOD},
])
def test_no_regression_passes(tmp_path, new):
    assert run(tmp_path, {'A': GOOD}, new)[0] == 0


def test_an_accepted_change_is_listed_with_its_reason(tmp_path):
    code, report = run(tmp_path, {'A': GOOD}, {'A': ([0.8, 0.7, 0.8], None)},
                       'A iris the old scores were wrong\n')
    assert code == 0 and 'the old scores were wrong' in report
