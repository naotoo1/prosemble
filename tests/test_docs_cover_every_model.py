"""The page that helps users choose a model and the README name every model."""

import inspect
from pathlib import Path

import prosemble.models as models

PAGE = (Path(__file__).resolve().parents[1]
        / 'sphinx-docs' / 'getting_started' / 'choosing_a_model.rst')

NOT_MODELS = {'FuzzyClusteringBase', 'NotFittedError',
              'SupervisedPrototypeModel', 'UnsupervisedPrototypeModel'}


def _names():
    return [name for name in models.__all__
            if not name.startswith('_') and name not in NOT_MODELS
            and inspect.isclass(getattr(models, name))]


def test_choosing_a_model_names_every_model():
    names = _names()
    text = PAGE.read_text(encoding='utf-8')
    missing = [name for name in names if f':class:`{name}`' not in text]
    assert not missing, (
        f'{len(missing)} models are not named on {PAGE.name}: '
        + ', '.join(missing))


def test_readme_lists_every_model_with_its_api_page():
    text = (PAGE.parents[2] / 'README.md').read_text(encoding='utf-8')
    missing = [name for name in _names() if
               f'| [`{name}`](https://prosemble.readthedocs.io/en/latest/api/'
               f'generated/prosemble.models.{name}.html) |' not in text]
    assert not missing, 'not in the README: ' + ', '.join(missing)
