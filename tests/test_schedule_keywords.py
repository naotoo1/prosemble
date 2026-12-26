"""Keywords of the named learning rate schedules."""

import numpy as np
import pytest

from prosemble.models import GLVQ
from prosemble.models.prototype_base import _SCHEDULE_KEYWORDS

VALUES = {
    'decay_rate': 0.5, 'gamma': 0.5, 'transition_steps': 7, 'decay_steps': 37,
    'init_value': 0.002, 'peak_value': 0.07, 'warmup_steps': 3, 'end_value': 0.004,
    'power': 3.0, 'boundaries_and_scales': {4: 0.5},
    'cosine_kwargs': [dict(init_value=0.0, peak_value=0.1, warmup_steps=1,
                           decay_steps=9, end_value=0.0)],
}


@pytest.mark.parametrize('name, keyword', [
    (name, k) for name, keywords in _SCHEDULE_KEYWORDS.items() for k in keywords])
def test_every_accepted_keyword_has_an_effect(name, keyword):
    model = GLVQ(lr=0.05, max_iter=20)
    steps = np.arange(20)
    default = [float(model._build_schedule(name, {}, 20)(i)) for i in steps]
    changed = [float(model._build_schedule(name, {keyword: VALUES[keyword]}, 20)(i))
               for i in steps]
    assert not np.allclose(default, changed)


@pytest.mark.parametrize('name', list(_SCHEDULE_KEYWORDS))
def test_an_unknown_keyword_is_refused(name):
    X = np.random.default_rng(0).normal(size=(20, 2)).astype('float32')
    model = GLVQ(max_iter=5, lr_scheduler=name, lr_scheduler_kwargs={'decay': 0.5})
    with pytest.raises(ValueError, match=f"'{name}' does not take 'decay'. It takes: "):
        model.fit(X, np.repeat([0, 1], 10))
