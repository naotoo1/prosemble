"""Tests for the cross-validation splitters, the cv argument, groups and nested cross-validation."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from sklearn import model_selection as reference

from prosemble.core import balanced_accuracy_score_jax
from prosemble.core.model_selection import (
    GridSearchCV, GroupKFold, KFold, LeaveOneOut, NestedCVResult, RepeatedKFold,
    RepeatedStratifiedKFold, StratifiedKFold, TimeSeriesSplit, cross_val_predict,
    cross_val_score, nested_cross_val_score)
from prosemble.core.utils import k_fold_split_jax


def _pairs(splitter, n, y=None, groups=None):
    return [(np.asarray(a), np.asarray(b)) for a, b in splitter.split(np.zeros((n, 1)), y, groups)]


def _is_partition(pairs, n):
    """Every sample is tested once, and train is the complement of test."""
    tested = np.concatenate([test for _, test in pairs])
    assert sorted(tested.tolist()) == list(range(n))
    for train, test in pairs:
        assert sorted(np.concatenate([train, test]).tolist()) == list(range(n))
        assert (np.diff(train) > 0).all() and (np.diff(test) > 0).all()


class NearestMean:
    """Nearest class mean on chosen features: cheap, deterministic, with parameters."""

    fitted_on = []                                   # rows seen by fit, for the leakage tests

    def __init__(self, feature=None, scale=1.0):
        self.feature = feature
        self.scale = scale

    def get_params(self, deep=False):
        return {'feature': self.feature, 'scale': self.scale}

    def _view(self, X):
        X = np.asarray(X, dtype=float)
        return X if self.feature is None else X[:, [self.feature]]

    def fit(self, X, y):
        type(self).fitted_on.append(np.asarray(X)[:, -1].copy())
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.means_ = np.stack([self._view(X)[y == c].mean(0) for c in self.classes_])
        return self

    def predict(self, X):
        distance = ((self._view(X)[:, None] - self.means_[None]) ** 2).sum(-1)
        return jnp.asarray(self.classes_[distance.argmin(1)])

    def predict_proba(self, X):
        distance = ((self._view(X)[:, None] - self.means_[None]) ** 2).sum(-1)
        weight = np.exp(-distance)
        return jnp.asarray(weight / weight.sum(1, keepdims=True))


@pytest.fixture(scope='module')
def blobs():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], [40, 25, 10])
    X = rng.normal(size=(75, 4)) + 1.5 * np.eye(3)[y] @ rng.normal(size=(3, 4))
    return jnp.asarray(X, dtype=jnp.float32), jnp.asarray(y)


# --- KFold ---

class TestKFold:
    @pytest.mark.parametrize('n, k', [(10, 2), (10, 3), (11, 5), (149, 10), (7, 7)])
    def test_partition_with_sizes_within_one(self, n, k):
        pairs = _pairs(KFold(k), n)
        assert len(pairs) == k
        _is_partition(pairs, n)
        sizes = [len(test) for _, test in pairs]
        assert max(sizes) - min(sizes) <= 1

    @pytest.mark.parametrize('n, k', [(10, 3), (23, 5), (6, 6)])
    def test_without_shuffle_equals_the_reference(self, n, k):
        ours = _pairs(KFold(k, shuffle=False), n)
        theirs = list(reference.KFold(k).split(np.zeros(n)))
        for (a, b), (c, d) in zip(ours, theirs, strict=True):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)

    def test_seed(self):
        same = [b.tolist() for _, b in _pairs(KFold(4, random_seed=3), 30)]
        assert same == [b.tolist() for _, b in _pairs(KFold(4, random_seed=3), 30)]
        assert same != [b.tolist() for _, b in _pairs(KFold(4, random_seed=4), 30)]
        assert same != [b.tolist() for _, b in _pairs(KFold(4, shuffle=False), 30)]

    def test_invalid(self):
        for bad in (1, 0, 2.5, True, '3'):
            with pytest.raises(ValueError, match='n_splits'):
                KFold(bad)
        with pytest.raises(ValueError, match='more than the 3 samples'):
            _pairs(KFold(4), 3)

    def test_repr_and_n_splits(self):
        assert repr(KFold(3)) == 'KFold(n_splits=3, shuffle=True, random_seed=42)'
        assert KFold(3).get_n_splits() == 3


# --- StratifiedKFold ---

class TestStratifiedKFold:
    def test_class_counts_and_fold_sizes_within_one(self):
        """Random label vectors: the defining property, for every class and fold."""
        rng = np.random.default_rng(1)
        for _ in range(200):
            n_classes, k = int(rng.integers(2, 6)), int(rng.integers(2, 7))
            counts = rng.integers(k, 40, size=n_classes)
            y = rng.permutation(np.repeat(np.arange(n_classes), counts))
            pairs = _pairs(StratifiedKFold(k, random_seed=int(rng.integers(1000))), len(y), y)
            assert len(pairs) == k
            _is_partition(pairs, len(y))
            per_fold = np.stack([np.bincount(y[test], minlength=n_classes) for _, test in pairs])
            assert (per_fold.max(0) - per_fold.min(0) <= 1).all()
            np.testing.assert_array_equal(per_fold.sum(0), counts)
            sizes = per_fold.sum(1)
            assert sizes.max() - sizes.min() <= 1

    def test_labels_of_any_type(self):
        y = np.array(['b', 'a', 'b', 'a', 'c', 'c', 'a', 'b', 'c', 'a'])
        for _, test in _pairs(StratifiedKFold(2), 10, y):
            values, counts = np.unique(y[test], return_counts=True)
            assert values.tolist() == ['a', 'b', 'c'] and counts.min() >= 1

    def test_plain_kfold_can_miss_a_class_where_this_does_not(self):
        y = np.repeat([0, 1], [45, 5])
        assert all(1 in y[test] for _, test in _pairs(StratifiedKFold(5), 50, y))
        assert any(1 not in y[test] for seed in range(20) for _, test in _pairs(KFold(5, random_seed=seed), 50))

    def test_seed_and_no_shuffle(self):
        y = np.tile([0, 1, 2], 10)
        first = [b.tolist() for _, b in _pairs(StratifiedKFold(3, random_seed=1), 30, y)]
        assert first == [b.tolist() for _, b in _pairs(StratifiedKFold(3, random_seed=1), 30, y)]
        assert first != [b.tolist() for _, b in _pairs(StratifiedKFold(3, random_seed=2), 30, y)]
        plain = [b.tolist() for _, b in _pairs(StratifiedKFold(3, shuffle=False), 30, y)]
        assert plain == [b.tolist() for _, b in _pairs(StratifiedKFold(3, shuffle=False, random_seed=9), 30, y)]

    def test_small_class_warns_and_too_many_splits_raise(self):
        y = np.repeat([0, 1], [10, 2])
        with pytest.warns(UserWarning, match='smallest class has 2 samples'):
            pairs = _pairs(StratifiedKFold(3), 12, y)
        _is_partition(pairs, 12)
        with pytest.raises(ValueError, match='largest class'):
            _pairs(StratifiedKFold(11), 12, y)

    def test_needs_labels_of_the_right_shape(self):
        with pytest.raises(ValueError, match='StratifiedKFold needs y'):
            _pairs(StratifiedKFold(2), 10)
        with pytest.raises(ValueError, match=r'shape \(10,\)'):
            _pairs(StratifiedKFold(2), 10, np.zeros(9, dtype=int))
        with pytest.raises(ValueError, match=r'shape \(10,\)'):
            _pairs(StratifiedKFold(2), 10, np.zeros((10, 2), dtype=int))


# --- Repeated ---

class TestRepeated:
    def test_repeated_kfold(self):
        pairs = _pairs(RepeatedKFold(4, 3, random_seed=5), 22)
        assert len(pairs) == 12 == RepeatedKFold(4, 3).get_n_splits()
        for r in range(3):
            _is_partition(pairs[4 * r:4 * r + 4], 22)
            single = _pairs(KFold(4, random_seed=5 + r), 22)
            assert [b.tolist() for _, b in pairs[4 * r:4 * r + 4]] == [b.tolist() for _, b in single]
        assert [b.tolist() for _, b in pairs[:4]] != [b.tolist() for _, b in pairs[4:8]]

    def test_repeated_stratified(self):
        y = np.repeat([0, 1, 2], [20, 9, 6])
        pairs = _pairs(RepeatedStratifiedKFold(3, 4, random_seed=0), 35, y)
        assert len(pairs) == 12
        for r in range(4):
            block = pairs[3 * r:3 * r + 3]
            _is_partition(block, 35)
            per_fold = np.stack([np.bincount(y[test], minlength=3) for _, test in block])
            assert (per_fold.max(0) - per_fold.min(0) <= 1).all()
        assert len({tuple(b.tolist()) for _, b in pairs}) == 12

    def test_invalid(self):
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match='n_repeats'):
                RepeatedKFold(3, bad)


# --- LeaveOneOut ---

class TestLeaveOneOut:
    def test_equals_the_reference(self):
        ours = _pairs(LeaveOneOut(), 9)
        theirs = list(reference.LeaveOneOut().split(np.zeros(9)))
        assert LeaveOneOut().get_n_splits(np.zeros((9, 2))) == 9 == len(ours)
        for (a, b), (c, d) in zip(ours, theirs, strict=True):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)

    def test_one_sample_raises(self):
        with pytest.raises(ValueError, match='at least two'):
            _pairs(LeaveOneOut(), 1)


# --- GroupKFold ---

class TestGroupKFold:
    def test_no_group_is_divided(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            n_groups, k = int(rng.integers(3, 15)), int(rng.integers(2, 4))
            sizes = rng.integers(1, 12, size=n_groups)
            groups = rng.permutation(np.repeat(np.arange(n_groups) * 7 + 3, sizes))
            pairs = _pairs(GroupKFold(k), len(groups), groups=groups)
            assert len(pairs) == k
            _is_partition(pairs, len(groups))
            for train, test in pairs:
                assert not set(groups[train]) & set(groups[test])
            fold_sizes = [len(test) for _, test in pairs]
            assert max(fold_sizes) - min(fold_sizes) <= sizes.max()

    def test_as_balanced_as_the_reference(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            sizes = rng.integers(1, 30, size=12)
            groups = np.repeat(np.arange(12), sizes)
            ours = [len(test) for _, test in _pairs(GroupKFold(4), len(groups), groups=groups)]
            theirs = [len(test) for _, test in reference.GroupKFold(4).split(groups, groups=groups)]
            assert max(ours) - min(ours) <= max(theirs) - min(theirs)

    def test_one_fold_per_group_leaves_each_group_out_once(self):
        groups = np.array(['a', 'b', 'a', 'c', 'c', 'b', 'd', 'a'])
        pairs = _pairs(GroupKFold(4), 8, groups=groups)
        assert sorted(tuple(sorted(set(groups[test]))) for _, test in pairs) == [('a',), ('b',), ('c',), ('d',)]

    def test_shuffle_changes_ties_only_and_is_seeded(self):
        groups = np.repeat(np.arange(8), 3)
        plain = [b.tolist() for _, b in _pairs(GroupKFold(4), 24, groups=groups)]
        assert plain == [b.tolist() for _, b in _pairs(GroupKFold(4, random_seed=1), 24, groups=groups)]
        mixed = [[b.tolist() for _, b in _pairs(GroupKFold(4, shuffle=True, random_seed=s), 24, groups=groups)]
                 for s in range(6)]
        assert any(m != plain for m in mixed)
        assert mixed[0] == [b.tolist() for _, b in _pairs(GroupKFold(4, shuffle=True, random_seed=0), 24, groups=groups)]
        for m in mixed:
            assert sorted(len(b) for b in m) == [6, 6, 6, 6]

    def test_invalid(self):
        with pytest.raises(ValueError, match='GroupKFold needs groups'):
            _pairs(GroupKFold(2), 6)
        with pytest.raises(ValueError, match='more than the 2 groups'):
            _pairs(GroupKFold(3), 6, groups=np.array([0, 0, 0, 1, 1, 1]))
        with pytest.raises(ValueError, match=r'groups must have shape \(6,\)'):
            _pairs(GroupKFold(2), 6, groups=np.zeros(5))


# --- TimeSeriesSplit ---

class TestTimeSeriesSplit:
    @pytest.mark.parametrize('n', [12, 37, 100])
    @pytest.mark.parametrize('k', [2, 3, 5])
    @pytest.mark.parametrize('test_size', [None, 1, 4])
    @pytest.mark.parametrize('gap', [0, 2])
    @pytest.mark.parametrize('max_train_size', [None, 5])
    def test_equals_the_reference(self, n, k, test_size, gap, max_train_size):
        arguments = dict(n_splits=k, test_size=test_size, gap=gap, max_train_size=max_train_size)
        try:
            theirs = list(reference.TimeSeriesSplit(**arguments).split(np.zeros(n)))
        except ValueError:
            with pytest.raises(ValueError, match='too few'):
                _pairs(TimeSeriesSplit(**arguments), n)
            return
        ours = _pairs(TimeSeriesSplit(**arguments), n)
        for (a, b), (c, d) in zip(ours, theirs, strict=True):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)

    def test_the_past_predicts_the_future(self):
        pairs = _pairs(TimeSeriesSplit(4, gap=3), 50)
        assert len(pairs) == 4
        for train, test in pairs:
            assert train.max() + 3 < test.min()
        assert [len(a) for a, _ in pairs] == sorted(len(a) for a, _ in pairs)
        np.testing.assert_array_equal(np.concatenate([b for _, b in pairs]), np.arange(10, 50))

    def test_invalid(self):
        for arguments in (dict(test_size=0), dict(gap=-1), dict(max_train_size=0), dict(gap=1.5), dict(n_splits=1)):
            with pytest.raises(ValueError):
                TimeSeriesSplit(**arguments)
        with pytest.raises(ValueError, match='too few'):
            _pairs(TimeSeriesSplit(5), 5)


# --- the cv argument ---

class TestCvArgument:
    def test_an_integer_gives_the_scores_of_earlier_versions(self, blobs):
        X, y = blobs
        expected = []
        for train, test in k_fold_split_jax(75, 4, 7):
            model = NearestMean().fit(X[train], y[train])
            expected.append(float(np.mean(np.asarray(model.predict(X[test])) == np.asarray(y[test]))))
        scores = cross_val_score(NearestMean(), X, y, cv=4, random_seed=7)
        np.testing.assert_allclose(np.asarray(scores), expected, atol=1e-7)

    def test_a_splitter(self, blobs):
        X, y = blobs
        cv = StratifiedKFold(5, random_seed=1)
        expected = []
        for train, test in cv.split(X, y):
            model = NearestMean().fit(X[train], y[train])
            expected.append(float(np.mean(np.asarray(model.predict(X[test])) == np.asarray(y[test]))))
        scores = cross_val_score(NearestMean(), X, y, cv=cv)
        assert scores.shape == (5,)
        np.testing.assert_allclose(np.asarray(scores), expected, atol=1e-7)

    def test_pairs_a_generator_and_a_foreign_splitter_agree(self, blobs):
        X, y = blobs
        foreign = reference.StratifiedKFold(3, shuffle=True, random_state=0)
        pairs = list(foreign.split(np.asarray(X), np.asarray(y)))
        by_splitter = cross_val_score(NearestMean(), X, y, cv=foreign)
        by_pairs = cross_val_score(NearestMean(), X, y, cv=pairs)
        by_generator = cross_val_score(NearestMean(), X, y, cv=(pair for pair in pairs))
        np.testing.assert_array_equal(np.asarray(by_splitter), np.asarray(by_pairs))
        np.testing.assert_array_equal(np.asarray(by_splitter), np.asarray(by_generator))

    def test_repeated_and_leave_one_out(self, blobs):
        X, y = blobs
        assert cross_val_score(NearestMean(), X, y, cv=RepeatedStratifiedKFold(5, 3)).shape == (15,)
        each = cross_val_score(NearestMean(), X, y, cv=LeaveOneOut())
        assert each.shape == (75,) and set(np.asarray(each).tolist()) <= {0.0, 1.0}

    def test_groups(self, blobs):
        X, y = blobs
        groups = np.arange(75) % 9
        scores = cross_val_score(NearestMean(), X, y, cv=GroupKFold(3), groups=groups)
        assert scores.shape == (3,)
        with pytest.raises(ValueError, match='GroupKFold needs groups'):
            cross_val_score(NearestMean(), X, y, cv=GroupKFold(3))

    def test_groups_that_would_be_ignored_raise(self, blobs):
        X, y = blobs
        groups = np.arange(75) % 9
        with pytest.raises(ValueError, match='cv is an integer'):
            cross_val_score(NearestMean(), X, y, cv=5, groups=groups)
        with pytest.raises(ValueError, match='StratifiedKFold ignores them'):
            cross_val_score(NearestMean(), X, y, cv=StratifiedKFold(3), groups=groups)
        with pytest.raises(ValueError, match=r'groups must have shape \(75,\)'):
            cross_val_score(NearestMean(), X, y, cv=GroupKFold(3), groups=groups[:10])

    def test_splits_that_leak_or_are_malformed_raise(self, blobs):
        X, y = blobs
        everything = np.arange(75)
        for cv, message in (
            ([(everything, everything[:10])], 'share samples'),
            ([(everything[:50], np.array([75]))], 'outside'),
            ([(everything[:50], np.array([-1]))], 'outside'),
            ([(everything[:50], np.array([], dtype=int))], 'non-empty'),
            ([(everything[:50], np.array([60.0, 61.0]))], 'integer'),
            ([(everything[:50],)], 'not a .train, test. pair'),
            ([], 'no splits'),
            ('kfold', 'cv must be'),
            (2.5, 'cv must be'),
            (1, 'at least 2'),
            (76, 'more than the 75 samples'),
        ):
            with pytest.raises(ValueError, match=message):
                cross_val_score(NearestMean(), X, y, cv=cv)

    def test_time_series(self):
        rng = np.random.default_rng(4)
        y = np.tile([0, 1], 30)
        X = jnp.asarray(rng.normal(size=(60, 2)) + y[:, None], dtype=jnp.float32)
        assert cross_val_score(NearestMean(), X, jnp.asarray(y), cv=TimeSeriesSplit(4)).shape == (4,)

    def test_with_a_model_of_the_library(self):
        from prosemble.datasets import load_iris_jax
        from prosemble.models import GLVQ
        data = load_iris_jax()
        scores = cross_val_score(GLVQ(max_iter=30, lr=0.05), data.input_data, data.labels,
                                 cv=StratifiedKFold(3), scoring='balanced_accuracy')
        assert scores.shape == (3,) and float(scores.mean()) > 0.8


# --- cross_val_predict ---

class TestCrossValPredict:
    def test_every_sample_by_a_model_that_did_not_see_it(self, blobs):
        X, y = blobs
        cv = StratifiedKFold(5, random_seed=2)
        predicted = np.asarray(cross_val_predict(NearestMean(), X, y, cv=cv))
        assert predicted.shape == (75,)
        for train, test in cv.split(X, y):
            model = NearestMean().fit(X[train], y[train])
            np.testing.assert_array_equal(predicted[test], np.asarray(model.predict(X[test])))

    def test_leave_one_out_with_a_score_over_all_samples(self, blobs):
        X, y = blobs
        predicted = cross_val_predict(NearestMean(), X, y, cv=LeaveOneOut())
        each = cross_val_score(NearestMean(), X, y, cv=LeaveOneOut())
        assert float(np.mean(np.asarray(predicted) == np.asarray(y))) == pytest.approx(float(each.mean()))
        assert 0.0 < float(balanced_accuracy_score_jax(y, predicted)) <= 1.0

    def test_probabilities(self, blobs):
        X, y = blobs
        proba = np.asarray(cross_val_predict(NearestMean(), X, y, cv=StratifiedKFold(3), method='predict_proba'))
        assert proba.shape == (75, 3)
        np.testing.assert_allclose(proba.sum(1), 1, atol=1e-6)

    def test_needs_each_sample_once(self, blobs):
        X, y = blobs
        with pytest.raises(ValueError, match='0 samples are in none and 75 in several'):
            cross_val_predict(NearestMean(), X, y, cv=RepeatedKFold(3, 2))
        with pytest.raises(ValueError, match='samples are in none'):
            cross_val_predict(NearestMean(), X, y, cv=TimeSeriesSplit(3))


# --- GridSearchCV ---

class TestGridSearchWithSplitters:
    def test_every_combination_on_the_same_splits(self, blobs):
        X, y = blobs
        cv = StratifiedKFold(3, random_seed=5)
        search = GridSearchCV(NearestMean(), {'feature': [0, 1, 2, 3]}, cv=cv).fit(X, y)
        for parameters, scores in zip(search.cv_results_['params'], search.cv_results_['fold_scores']):
            alone = cross_val_score(NearestMean(**parameters), X, y, cv=cv)
            np.testing.assert_allclose(scores, np.asarray(alone), atol=1e-7)

    def test_a_generator_is_not_used_up_by_the_first_combination(self, blobs):
        X, y = blobs
        pairs = list(KFold(3).split(X))
        search = GridSearchCV(NearestMean(), {'feature': [0, 1, 2]}, cv=(p for p in pairs)).fit(X, y)
        assert all(len(scores) == 3 for scores in search.cv_results_['fold_scores'])

    def test_an_integer_as_before(self, blobs):
        X, y = blobs
        search = GridSearchCV(NearestMean(), {'feature': [0, 1]}, cv=3, random_seed=11).fit(X, y)
        for parameters, scores in zip(search.cv_results_['params'], search.cv_results_['fold_scores']):
            alone = cross_val_score(NearestMean(**parameters), X, y, cv=3, random_seed=11)
            np.testing.assert_allclose(scores, np.asarray(alone), atol=1e-7)

    def test_groups(self, blobs):
        X, y = blobs
        groups = np.arange(75) % 8
        search = GridSearchCV(NearestMean(), {'feature': [0, 1]}, cv=GroupKFold(4)).fit(X, y, groups=groups)
        assert search.best_params_ in ({'feature': 0}, {'feature': 1})
        with pytest.raises(ValueError, match='cv is an integer'):
            GridSearchCV(NearestMean(), {'feature': [0, 1]}, cv=3).fit(X, y, groups=groups)


# --- nested cross-validation ---

class TestNestedCrossValidation:
    def test_result(self, blobs):
        X, y = blobs
        result = nested_cross_val_score(NearestMean(), {'feature': [0, 1, 2, 3]}, X, y,
                                        outer_cv=StratifiedKFold(5), inner_cv=StratifiedKFold(3))
        assert isinstance(result, NestedCVResult)
        assert result.scores.shape == (5,) and result.inner_scores.shape == (5,)
        assert len(result.best_params) == 5 and all(set(p) == {'feature'} for p in result.best_params)

    def test_equals_the_procedure_done_by_hand(self, blobs):
        X, y = blobs
        outer, inner, grid = StratifiedKFold(4, random_seed=1), StratifiedKFold(3, random_seed=2), {'feature': [0, 1, 2, 3]}
        result = nested_cross_val_score(NearestMean(), grid, X, y, outer_cv=outer, inner_cv=inner)
        for i, (train, test) in enumerate(outer.split(X, y)):
            search = GridSearchCV(NearestMean(), grid, cv=inner).fit(X[train], y[train])
            assert search.best_params_ == result.best_params[i]
            assert search.best_score_ == pytest.approx(float(result.inner_scores[i]))
            accuracy = float(np.mean(np.asarray(search.predict(X[test])) == np.asarray(y[test])))
            assert accuracy == pytest.approx(float(result.scores[i]), abs=1e-7)

    def test_the_outer_test_samples_are_never_fitted_on(self):
        rng = np.random.default_rng(6)
        y = np.tile([0, 1], 30)
        X = np.c_[rng.normal(size=(60, 3)) + y[:, None], np.arange(60)]       # last column: the sample's number
        outer = StratifiedKFold(4, random_seed=3)
        tests = [test for _, test in outer.split(X, y)]
        NearestMean.fitted_on = []
        nested_cross_val_score(NearestMean(), {'feature': [0, 1, 2]}, jnp.asarray(X), jnp.asarray(y),
                               outer_cv=outer, inner_cv=3)
        fits_per_outer = 3 * 3 + 1                                             # the search, then the chosen model
        assert len(NearestMean.fitted_on) == 4 * fits_per_outer
        for i, test in enumerate(tests):
            for rows in NearestMean.fitted_on[i * fits_per_outer:(i + 1) * fits_per_outer]:
                assert not set(rows.astype(int).tolist()) & set(test.tolist())

    def test_the_search_is_optimistic_and_the_nested_score_is_not(self):
        """Labels without relation to the features: chance is 0.5."""
        inner_scores, outer_scores = [], []
        for seed in range(40):
            rng = np.random.default_rng(100 + seed)
            X = jnp.asarray(rng.normal(size=(40, 30)), dtype=jnp.float32)
            y = jnp.asarray(rng.permutation(np.tile([0, 1], 20)))
            result = nested_cross_val_score(NearestMean(), {'feature': list(range(30))}, X, y,
                                            outer_cv=StratifiedKFold(4, random_seed=seed),
                                            inner_cv=StratifiedKFold(3, random_seed=seed))
            inner_scores.append(float(result.inner_scores.mean()))
            outer_scores.append(float(result.scores.mean()))
        assert np.mean(inner_scores) > 0.62                    # what the search reports
        assert abs(np.mean(outer_scores) - 0.5) < 0.04         # what the model is worth

    def test_groups_reach_an_inner_splitter_that_uses_them(self, blobs):
        X, y = blobs
        groups = np.arange(75) % 10

        class Recording(GroupKFold):
            seen = []

            def split(self, X, y=None, groups=None):
                type(self).seen.append(None if groups is None else np.asarray(groups).copy())
                return super().split(X, y, groups)

        result = nested_cross_val_score(NearestMean(), {'feature': [0, 1]}, X, y,
                                        outer_cv=GroupKFold(5), inner_cv=Recording(2), groups=groups)
        assert result.scores.shape == (5,)
        assert len(Recording.seen) == 5 and all(g is not None and len(set(g.tolist())) == 8 for g in Recording.seen)
        plain = nested_cross_val_score(NearestMean(), {'feature': [0, 1]}, X, y,
                                       outer_cv=GroupKFold(5), inner_cv=3, groups=groups)
        assert plain.scores.shape == (5,)

    def test_invalid_inner_cv(self, blobs):
        X, y = blobs
        with pytest.raises(ValueError, match='inner_cv must be an integer or a splitter'):
            nested_cross_val_score(NearestMean(), {'feature': [0]}, X, y,
                                   inner_cv=[(np.arange(50), np.arange(50, 75))])

    def test_verbose(self, blobs, capsys):
        X, y = blobs
        nested_cross_val_score(NearestMean(), {'feature': [0, 1]}, X, y, outer_cv=2, inner_cv=2, verbose=1)
        assert capsys.readouterr().out.count('outer') == 2

    def test_with_a_pipeline_of_the_library(self):
        from prosemble.core.pipeline import Pipeline, StandardScaler
        from prosemble.datasets import load_iris_jax
        from prosemble.models import GLVQ
        data = load_iris_jax()
        pipe = Pipeline([('scale', StandardScaler()), ('model', GLVQ(max_iter=20, lr=0.05))])
        result = nested_cross_val_score(pipe, {'model__n_prototypes_per_class': [1, 2]},
                                        data.input_data, data.labels,
                                        outer_cv=StratifiedKFold(3), inner_cv=StratifiedKFold(2))
        assert result.scores.shape == (3,) and float(result.scores.mean()) > 0.8


# --- RandomizedSearchCV ---

class TestRandomizedSearch:
    GRID = {'feature': [0, 1, 2, 3], 'scale': [0.5, 1.0, 2.0]}

    def _drawn(self, distributions=None, **arguments):
        from prosemble.core.model_selection import RandomizedSearchCV
        return RandomizedSearchCV(NearestMean(), distributions or self.GRID, **arguments)._generate_param_combinations()

    def test_distinct_settings_from_the_grid(self):
        for seed in range(30):
            settings = self._drawn(n_iter=7, random_seed=seed)
            assert len(settings) == 7
            assert len({(s['feature'], s['scale']) for s in settings}) == 7
            for s in settings:
                assert list(s) == ['feature', 'scale']
                assert s['feature'] in self.GRID['feature'] and s['scale'] in self.GRID['scale']

    def test_seed(self):
        assert self._drawn(n_iter=5, random_seed=1) == self._drawn(n_iter=5, random_seed=1)
        assert self._drawn(n_iter=5, random_seed=1) != self._drawn(n_iter=5, random_seed=2)

    def test_every_combination_is_equally_likely(self):
        """12 combinations, 4 drawn, 3000 seeds: each is expected 1000 times."""
        counts = {}
        for seed in range(3000):
            for s in self._drawn(n_iter=4, random_seed=seed):
                counts[s['feature'], s['scale']] = counts.get((s['feature'], s['scale']), 0) + 1
        assert len(counts) == 12
        deviation = np.array(list(counts.values())) - 1000
        assert np.abs(deviation).max() < 4.5 * np.sqrt(3000 * (1 / 3) * (2 / 3))     # 4.5 standard deviations

    def test_values_keep_their_type(self):
        settings = self._drawn({'a': [1, 2, 3], 'b': ['x', 'y'], 'c': [None, 0.5], 'd': (True, False)}, n_iter=6)
        for s in settings:
            assert type(s['a']) is int and type(s['b']) is str and type(s['d']) is bool
            assert s['c'] is None or type(s['c']) is float

    def test_a_grid_too_large_to_list(self):
        huge = {f'p{i}': list(range(1000)) for i in range(8)}                        # 10^24 combinations
        settings = self._drawn(huge, n_iter=5)
        assert len(settings) == 5 and all(set(s) == set(huge) for s in settings)
        assert len({tuple(s.values()) for s in settings}) == 5
        assert settings == self._drawn(huge, n_iter=5) != self._drawn(huge, n_iter=5, random_seed=1)
        large = {f'p{i}': list(range(1000)) for i in range(5)}                       # 10^15: still indexed
        assert len({tuple(s.values()) for s in self._drawn(large, n_iter=50)}) == 50

    def test_distributions(self):
        from scipy.stats import loguniform, randint, uniform
        distributions = {'feature': randint(0, 4), 'scale': loguniform(1e-3, 1e-1), 'other': uniform(2, 3), 'kind': ['a', 'b']}
        settings = self._drawn(distributions, n_iter=200, random_seed=3)
        assert settings == self._drawn(distributions, n_iter=200, random_seed=3)
        assert settings != self._drawn(distributions, n_iter=200, random_seed=4)
        assert all(type(s['feature']) is int and 0 <= s['feature'] < 4 for s in settings)
        assert all(type(s['scale']) is float and 1e-3 <= s['scale'] <= 1e-1 for s in settings)
        assert all(2 <= s['other'] <= 5 and s['kind'] in ('a', 'b') for s in settings)
        assert {s['feature'] for s in settings} == {0, 1, 2, 3} and {s['kind'] for s in settings} == {'a', 'b'}
        logs = np.log10([s['scale'] for s in settings])
        assert abs(np.mean(logs) + 2) < 0.15                                         # uniform in the logarithm
        assert len({s['scale'] for s in settings}) == 200

    def test_all_combinations_when_n_iter_covers_the_grid(self, blobs):
        from prosemble.core.model_selection import RandomizedSearchCV
        X, y = blobs
        cv = StratifiedKFold(3, random_seed=1)
        with pytest.warns(UserWarning, match='12 combinations'):
            random_search = RandomizedSearchCV(NearestMean(), self.GRID, n_iter=50, cv=cv).fit(X, y)
        grid_search = GridSearchCV(NearestMean(), self.GRID, cv=cv).fit(X, y)
        assert random_search.cv_results_['params'] == grid_search.cv_results_['params']
        assert random_search.best_params_ == grid_search.best_params_
        assert random_search.best_score_ == grid_search.best_score_

    def test_fit(self, blobs):
        from prosemble.core.model_selection import RandomizedSearchCV
        X, y = blobs
        cv = StratifiedKFold(3, random_seed=1)
        search = RandomizedSearchCV(NearestMean(), self.GRID, n_iter=6, cv=cv, random_seed=5).fit(X, y)
        results = search.cv_results_
        assert set(results) == {'params', 'mean_score', 'std_score', 'fold_scores', 'rank'}
        assert len(results['params']) == 6 and sorted(results['rank']) == [1, 2, 3, 4, 5, 6]
        for parameters, scores, mean in zip(results['params'], results['fold_scores'], results['mean_score']):
            alone = cross_val_score(NearestMean(**parameters), X, y, cv=cv)             # the same splits for all
            np.testing.assert_allclose(scores, np.asarray(alone), atol=1e-7)
            assert mean == pytest.approx(float(alone.mean()), abs=1e-6)
        assert search.best_score_ == max(results['mean_score'])
        assert search.best_params_ == results['params'][results['rank'].index(1)]
        expected = NearestMean(**search.best_params_).fit(X, y).predict(X)
        np.testing.assert_array_equal(np.asarray(search.predict(X)), np.asarray(expected))
        assert search.predict_proba(X).shape == (75, 3)
        assert 'RandomizedSearchCV' in repr(search) and 'n_iter=6' in repr(search)

    def test_not_fitted_and_no_refit(self, blobs):
        from prosemble.core.model_selection import RandomizedSearchCV
        from prosemble.core.pipeline import NotFittedError
        X, y = blobs
        search = RandomizedSearchCV(NearestMean(), self.GRID, n_iter=3, cv=3, refit=False)
        with pytest.raises(NotFittedError, match='RandomizedSearchCV'):
            search.predict(X)
        search.fit(X, y)
        assert search.best_estimator_ is None and search.best_params_ is not None

    def test_groups_and_verbose(self, blobs, capsys):
        from prosemble.core.model_selection import RandomizedSearchCV
        X, y = blobs
        RandomizedSearchCV(NearestMean(), self.GRID, n_iter=4, cv=GroupKFold(3), verbose=1).fit(
            X, y, groups=np.arange(75) % 9)
        assert capsys.readouterr().out.count('->') == 4

    @pytest.mark.parametrize('randomized', [False, True])
    def test_verbose_levels(self, blobs, capsys, randomized):
        """0 prints nothing, 1 a line per setting, 2 also the score of each fold."""
        from prosemble.core.model_selection import RandomizedSearchCV
        X, y = blobs

        def printed(verbose):
            common = dict(cv=3, refit=False, verbose=verbose)
            search = (RandomizedSearchCV(NearestMean(), self.GRID, n_iter=4, **common) if randomized
                      else GridSearchCV(NearestMean(), {'feature': [0, 1]}, **common)).fit(X, y)
            return capsys.readouterr().out.splitlines(), search.cv_results_['fold_scores']

        assert printed(0)[0] == []
        summary, fold_scores = printed(1)
        assert len(summary) == len(fold_scores) and all('->' in line for line in summary)
        detail, fold_scores = printed(2)
        assert detail[0::2] == summary
        assert detail[1::2] == ['    folds: ' + ', '.join(f'{score:.4f}' for score in scores)
                                for scores in fold_scores]

    def test_invalid(self):
        from prosemble.core.model_selection import RandomizedSearchCV
        for bad in (0, -3, 2.5, True):
            with pytest.raises(ValueError, match='n_iter'):
                RandomizedSearchCV(NearestMean(), self.GRID, n_iter=bad)
        for bad, message in (({}, 'non-empty dict'), ([('feature', [0])], 'non-empty dict'),
                             ({'feature': []}, 'is empty'), ({'feature': 3}, 'list of values or a distribution'),
                             ({'feature': 'abc'}, 'list of values or a distribution')):
            with pytest.raises(ValueError, match=message):
                RandomizedSearchCV(NearestMean(), bad)

    def test_with_a_pipeline_of_the_library(self):
        from scipy.stats import loguniform
        from prosemble.core.model_selection import RandomizedSearchCV
        from prosemble.core.pipeline import Pipeline, StandardScaler
        from prosemble.datasets import load_iris_jax
        from prosemble.models import GLVQ
        data = load_iris_jax()
        pipe = Pipeline([('scale', StandardScaler()), ('model', GLVQ(max_iter=20))])
        search = RandomizedSearchCV(
            pipe, {'model__n_prototypes_per_class': [1, 2], 'model__lr': loguniform(1e-2, 1e-1)},
            n_iter=3, cv=StratifiedKFold(2)).fit(data.input_data, data.labels)
        assert 1e-2 <= search.best_params_['model__lr'] <= 1e-1
        assert search.best_score_ > 0.8 and search.predict(data.input_data).shape == (150,)

    def test_nested(self, blobs):
        from prosemble.core.model_selection import RandomizedSearchCV
        X, y = blobs
        outer, inner = StratifiedKFold(4, random_seed=1), StratifiedKFold(3, random_seed=2)
        result = nested_cross_val_score(NearestMean(), self.GRID, X, y, outer_cv=outer, inner_cv=inner,
                                        n_iter=5, random_seed=8)
        for i, (train, test) in enumerate(outer.split(X, y)):
            search = RandomizedSearchCV(NearestMean(), self.GRID, n_iter=5, cv=inner, random_seed=8).fit(X[train], y[train])
            assert search.best_params_ == result.best_params[i]
            accuracy = float(np.mean(np.asarray(search.predict(X[test])) == np.asarray(y[test])))
            assert accuracy == pytest.approx(float(result.scores[i]), abs=1e-7)


# --- models without labels ---

class TwoCentres:
    """Unsupervised: two centres along the first feature, the lower one is cluster 0."""

    def __init__(self, shift=0.0):
        self.shift = shift

    def get_params(self, deep=False):
        return {'shift': self.shift}

    def fit(self, X):
        first = np.asarray(X, dtype=float)[:, 0]
        self.threshold_ = float(np.median(first)) + self.shift
        self.spread_ = float(np.mean((first - self.threshold_) ** 2))
        return self

    def predict(self, X):
        return jnp.asarray((np.asarray(X, dtype=float)[:, 0] > self.threshold_).astype(int))


@pytest.fixture(scope='module')
def two_clusters():
    rng = np.random.default_rng(8)
    y = np.tile([0, 1], 30)
    X = rng.normal(size=(60, 3))
    X[:, 0] += 6 * y
    return jnp.asarray(X, dtype=jnp.float32), jnp.asarray(y)


class TestWithoutLabels:
    def test_scored_against_known_labels(self, two_clusters):
        X, y = two_clusters
        cv = KFold(4, random_seed=1)
        scores = cross_val_score(TwoCentres(), X, y, cv=cv)
        expected = [float(np.mean(np.asarray(TwoCentres().fit(X[a]).predict(X[b])) == np.asarray(y)[b]))
                    for a, b in cv.split(X)]
        np.testing.assert_allclose(np.asarray(scores), expected, atol=1e-7)
        assert float(scores.mean()) > 0.95

    def test_scored_by_a_function_of_the_model(self, two_clusters):
        X, _ = two_clusters
        cv = KFold(3, random_seed=2)

        def separation(model, X_test):
            first = np.asarray(X_test, dtype=float)[:, 0]
            return -float(np.mean(np.minimum(np.abs(first - first.min()), np.abs(first - first.max()))))

        scores = cross_val_score(TwoCentres(), X, cv=cv, scoring=separation)
        expected = [separation(TwoCentres().fit(X[a]), X[b]) for a, b in cv.split(X)]
        np.testing.assert_allclose(np.asarray(scores), expected, atol=1e-7)
        legacy = cross_val_score(TwoCentres(), X, cv=3, scoring=separation, random_seed=4)
        by_hand = [separation(TwoCentres().fit(X[a]), X[b]) for a, b in k_fold_split_jax(60, 3, 4)]
        np.testing.assert_allclose(np.asarray(legacy), by_hand, atol=1e-7)

    def test_predictions_and_searches(self, two_clusters):
        from prosemble.core.model_selection import RandomizedSearchCV
        X, y = two_clusters
        predicted = np.asarray(cross_val_predict(TwoCentres(), X, cv=KFold(4)))
        assert predicted.shape == (60,) and np.mean(predicted == np.asarray(y)) > 0.95
        grid = GridSearchCV(TwoCentres(), {'shift': [0.0, 50.0]}, cv=KFold(3)).fit(X, y)
        assert grid.best_params_ == {'shift': 0.0}
        np.testing.assert_array_equal(np.asarray(grid.predict(X)), np.asarray(TwoCentres().fit(X).predict(X)))
        drawn = RandomizedSearchCV(TwoCentres(), {'shift': [0.0, 50.0, 60.0]}, n_iter=2, cv=KFold(3), random_seed=1).fit(X, y)
        assert drawn.best_estimator_.threshold_ == pytest.approx(TwoCentres(**drawn.best_params_).fit(X).threshold_)
        nested = nested_cross_val_score(TwoCentres(), {'shift': [0.0, 50.0]}, X, y, outer_cv=KFold(3), inner_cv=2)
        assert nested.best_params == [{'shift': 0.0}] * 3 and float(nested.scores.mean()) > 0.95

    def test_a_clustering_model_of_the_library(self, two_clusters):
        from prosemble.models import FCM
        X, _ = two_clusters
        scores = cross_val_score(FCM(n_clusters=2, max_iter=30), X, cv=KFold(3),
                                 scoring=lambda model, X_test: -float(model.objective_))
        assert scores.shape == (3,) and np.isfinite(np.asarray(scores)).all()
        labels = cross_val_predict(FCM(n_clusters=2, max_iter=30), X, cv=KFold(3))
        assert labels.shape == (60,) and set(np.asarray(labels).tolist()) <= {0, 1}

    def test_a_supervised_model_still_needs_labels(self, blobs):
        X, _ = blobs
        with pytest.raises(ValueError, match='y must be provided'):
            cross_val_score(NearestMean(), X, cv=KFold(3))
        with pytest.raises(ValueError, match='y must be provided'):
            cross_val_predict(NearestMean(), X, cv=KFold(3))
