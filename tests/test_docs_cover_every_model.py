"""The page that helps users choose a model names every model."""

import inspect
from pathlib import Path

import prosemble.models as models

PAGE = (Path(__file__).resolve().parents[1]
        / 'sphinx-docs' / 'getting_started' / 'choosing_a_model.rst')

NOT_MODELS = {'FuzzyClusteringBase', 'NotFittedError',
              'SupervisedPrototypeModel', 'UnsupervisedPrototypeModel'}


def test_choosing_a_model_names_every_model():
    names = [name for name in models.__all__
             if not name.startswith('_') and name not in NOT_MODELS
             and inspect.isclass(getattr(models, name))]
    text = PAGE.read_text(encoding='utf-8')
    missing = [name for name in names if f':class:`{name}`' not in text]
    assert not missing, (
        f'{len(missing)} models are not named on {PAGE.name}: '
        + ', '.join(missing))
