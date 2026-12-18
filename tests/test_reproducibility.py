"""Tests for fingerprints, run records, the comparison of models and the stratified split."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.reproducibility import (
    compare_models, data_fingerprint, file_fingerprint, fingerprint_arrays, load_run_record,
    model_fingerprint, run_record, save_run_record, split_fingerprint)
from prosemble.core.utils import train_test_split_jax
from prosemble.models import FCM, GLVQ, GMLVQ


@pytest.fixture(scope='module')
def iris():
    from prosemble.datasets import load_iris_jax
    data = load_iris_jax()
    return data.input_data, data.labels


@pytest.fixture(scope='module')
def fitted(iris):
    X, y = iris
    return GMLVQ(max_iter=20, random_seed=0).fit(X, y)


# --- fingerprints ---

class TestFingerprintArrays:
    ARRAYS = {'w': np.arange(6, dtype=np.float32).reshape(2, 3), 'labels': np.array([0, 1], dtype=np.int32)}

    def test_the_format_is_fixed(self):
        """A published fingerprint must stay valid: the value of a fixed input never changes."""
        assert fingerprint_arrays(self.ARRAYS) == (
            'sha256:' + self._by_hand(self.ARRAYS))
        assert fingerprint_arrays({'x': np.array([1.0, 2.0, 3.0], dtype='<f8')}) == (
            'sha256:' + self._by_hand({'x': np.array([1.0, 2.0, 3.0], dtype='<f8')}))

    @staticmethod
    def _by_hand(arrays):
        """The definition, written out again."""
        total = hashlib.sha256()
        for name in sorted(arrays):
            array = np.ascontiguousarray(arrays[name])
            header = json.dumps([name, array.dtype.newbyteorder('<').str, list(array.shape)]).encode()
            one = hashlib.sha256(len(header).to_bytes(8, 'little') + header
                                 + array.astype(array.dtype.newbyteorder('<')).tobytes())
            total.update(one.digest())
        return total.hexdigest()

    def test_golden_value(self):
        assert fingerprint_arrays({'x': np.array([1, 2, 3], dtype='<i4')}) == GOLDEN

    def test_what_does_not_count(self):
        reference = fingerprint_arrays(self.ARRAYS)
        assert reference == fingerprint_arrays(dict(reversed(list(self.ARRAYS.items()))))       # order given
        assert reference == fingerprint_arrays({k: jnp.asarray(v) for k, v in self.ARRAYS.items()})
        assert reference == fingerprint_arrays({k: v.astype(v.dtype.newbyteorder('>')) for k, v in self.ARRAYS.items()})
        wide = np.zeros((2, 6), dtype=np.float32)
        wide[:, ::2] = self.ARRAYS['w']
        assert reference == fingerprint_arrays({**self.ARRAYS, 'w': wide[:, ::2]})              # not contiguous

    def test_what_counts(self):
        reference = fingerprint_arrays(self.ARRAYS)
        w = self.ARRAYS['w']
        last_bit = w.copy()
        last_bit[1, 2] = np.nextafter(last_bit[1, 2], np.float32(9))
        for changed in ({**self.ARRAYS, 'w': last_bit},
                        {**self.ARRAYS, 'w': w.astype(np.float64)},
                        {**self.ARRAYS, 'w': w.reshape(3, 2)},
                        {**self.ARRAYS, 'w': w.T.copy()},
                        {'v': w, 'labels': self.ARRAYS['labels']},
                        {'w': w}):
            assert fingerprint_arrays(changed) != reference

    def test_where_one_array_ends_counts(self):
        a = {'a': np.array([1, 2], dtype=np.int8), 'b': np.array([3], dtype=np.int8)}
        b = {'a': np.array([1], dtype=np.int8), 'b': np.array([2, 3], dtype=np.int8)}
        assert fingerprint_arrays(a) != fingerprint_arrays(b)

    def test_invalid(self):
        with pytest.raises(TypeError, match='dict'):
            fingerprint_arrays([np.zeros(2)])
        with pytest.raises(TypeError, match='object'):
            fingerprint_arrays({'x': np.array([1, 'a', None], dtype=object)})


# Computed once, and by hand from the definition: ["x", "<i4", [3]] and the 12 bytes of 1, 2, 3.
GOLDEN = 'sha256:f4030ee62a350f539db7472d07660e50a47c5ac934bb8743da74b16ca912100f'


class TestModelFingerprint:
    def test_the_same_run_twice_is_bit_identical(self, iris, fitted):
        X, y = iris
        again = GMLVQ(max_iter=20, random_seed=0).fit(X, y)
        assert model_fingerprint(again) == model_fingerprint(fitted)
        assert model_fingerprint(GMLVQ(max_iter=20, random_seed=0, batch_size=32).fit(X, y)) == (
            model_fingerprint(GMLVQ(max_iter=20, random_seed=0, batch_size=32).fit(X, y)))     # shuffled batches too

    def test_another_seed_or_setting_is_not(self, iris, fitted):
        X, y = iris
        assert model_fingerprint(GMLVQ(max_iter=20, random_seed=1).fit(X, y)) != model_fingerprint(fitted)
        assert model_fingerprint(GMLVQ(max_iter=21, random_seed=0).fit(X, y)) != model_fingerprint(fitted)

    def test_survives_saving(self, fitted, tmp_path):
        fitted.save(str(tmp_path / 'model'))
        assert model_fingerprint(GMLVQ.load(str(tmp_path / 'model.npz'))) == model_fingerprint(fitted)

    def test_a_clustering_model(self, iris):
        X, _ = iris
        assert model_fingerprint(FCM(n_clusters=3, max_iter=20).fit(X)) == (
            model_fingerprint(FCM(n_clusters=3, max_iter=20).fit(X)))

    def test_not_fitted(self):
        with pytest.raises(ValueError, match='not fitted'):
            model_fingerprint(GLVQ())
        with pytest.raises(TypeError, match='does not expose'):
            model_fingerprint(object())


class TestDataAndFiles:
    def test_data(self, iris):
        X, y = iris
        assert data_fingerprint(X, y) == data_fingerprint(np.asarray(X), np.asarray(y))
        assert data_fingerprint(X, y) != data_fingerprint(X)
        assert data_fingerprint(X, y) != data_fingerprint(X[::-1], y[::-1])                    # the order counts
        assert data_fingerprint(X, y) != data_fingerprint(np.asarray(X, dtype=np.float64), y)

    def test_a_file_as_other_tools_hash_it(self, tmp_path):
        path = tmp_path / 'data.csv'
        path.write_bytes(b'abc')                     # the standard test vector of SHA-256
        known = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
        assert file_fingerprint(path) == 'sha256:' + known
        assert file_fingerprint(str(path), expected=known) == 'sha256:' + known
        assert file_fingerprint(path, expected='SHA256:' + known.upper()) == 'sha256:' + known
        large = tmp_path / 'large.bin'
        content = np.random.default_rng(0).integers(0, 256, size=3_000_000, dtype=np.uint8).tobytes()
        large.write_bytes(content)                   # several blocks
        assert file_fingerprint(large) == 'sha256:' + hashlib.sha256(content).hexdigest()

    def test_a_changed_file_is_refused(self, tmp_path):
        path = tmp_path / 'data.csv'
        path.write_bytes(b'abc')
        expected = file_fingerprint(path)
        path.write_bytes(b'abd')
        with pytest.raises(ValueError, match='is not the expected file'):
            file_fingerprint(path, expected=expected)

    def test_splits(self):
        splits = [(np.array([0, 1, 2]), np.array([3, 4])), (np.array([2, 3, 4]), np.array([0, 1]))]
        reference = split_fingerprint(splits)
        assert reference == split_fingerprint((np.asarray(a, dtype=np.int32), jnp.asarray(b)) for a, b in splits)
        assert reference != split_fingerprint(splits[::-1])
        assert reference != split_fingerprint([(b, a) for a, b in splits])
        assert reference != split_fingerprint([splits[0], (np.array([2, 3, 4]), np.array([1, 0]))])
        assert reference != split_fingerprint(splits[:1])
        for bad, message in (([], 'no splits'), ([(np.array([0.5]), np.array([1]))], 'integer'),
                             ([np.array([0, 1, 2])], 'not a .train, test. pair')):
            with pytest.raises(ValueError, match=message):
                split_fingerprint(bad)


# --- the run record ---

class TestRunRecord:
    def test_content(self, iris, fitted):
        X, y = iris
        splits = [(np.arange(100), np.arange(100, 150))]
        record = run_record(fitted, X, y, splits=splits, extra={'accuracy': 0.97, 'note': 'first run'})
        assert set(record) == {'record_version', 'created', 'environment', 'model', 'data', 'splits', 'extra'}
        environment = record['environment']
        assert environment['packages']['jax'] == jax.__version__
        assert environment['packages']['numpy'] == np.__version__
        assert environment['python'].count('.') == 2 and environment['jax_enable_x64'] is False
        assert environment['processor'] and environment['jax_backend'] == jax.default_backend()
        model = record['model']
        assert model['class'] == 'GMLVQ' and model['fingerprint'] == model_fingerprint(fitted)
        assert model['hyperparameters']['random_seed'] == 0 and model['hyperparameters']['max_iter'] == 20
        assert model['hyperparameters']['optimizer'] == 'adam'
        assert model['hyperparameters']['distance_fn'].endswith('squared_euclidean_distance_matrix')
        assert set(model['arrays']) >= {'prototypes_', 'omega_', 'prototype_labels_'}
        assert model['arrays']['omega_']['shape'] == [4, 4] and model['arrays']['omega_']['dtype'] == 'float32'
        assert model['arrays']['omega_']['fingerprint'] == fingerprint_arrays({'omega_': np.asarray(fitted.omega_)})
        data = record['data']
        assert data['fingerprint'] == data_fingerprint(X, y) and data['X']['shape'] == [150, 4]
        assert data['y']['class_counts'] == {'0': 50, '1': 50, '2': 50}
        assert record['splits'] == {'n_splits': 1, 'fingerprint': split_fingerprint(splits)}
        assert record['extra'] == {'accuracy': 0.97, 'note': 'first run'}

    def test_two_identical_runs_differ_only_in_the_time(self, iris, fitted):
        X, y = iris
        first = run_record(fitted, X, y)
        second = run_record(GMLVQ(max_iter=20, random_seed=0).fit(X, y), X, y)
        first.pop('created'), second.pop('created')
        assert first == second
        other = run_record(GMLVQ(max_iter=20, random_seed=1).fit(X, y), X, y)
        assert other['model']['fingerprint'] != first['model']['fingerprint']
        assert other['data'] == first['data'] and other['environment'] == first['environment']

    def test_settings_that_are_not_json(self, iris):
        X, y = iris
        start = np.asarray(X)[[0, 60, 120]]

        def transfer(x, beta):
            return x

        model = GMLVQ(max_iter=5, transfer_fn=transfer, class_weight={0: 1.0, 1: 2.0, 2: 1.0})
        model.fit(X, y, initial_prototypes=jnp.asarray(start))
        record = run_record(model, extra={'start': start, 'kinds': {'b', 'a'}})
        assert record['model']['hyperparameters']['transfer_fn'].endswith('transfer')
        assert '0x' not in json.dumps(record)                                  # no addresses in memory
        assert record['extra']['start'] == {'shape': [3, 4], 'dtype': 'float32',
                                            'fingerprint': fingerprint_arrays({'value': start})}
        assert record['extra']['kinds'] == ['a', 'b']

    def test_files_and_round_trip(self, iris, fitted, tmp_path):
        X, y = iris
        source = tmp_path / 'iris.csv'
        np.savetxt(source, np.asarray(X), delimiter=',')
        record = run_record(fitted, X, y, files=source)
        assert record['files'] == {str(source): file_fingerprint(source)}
        assert run_record(fitted, files=[source, str(source)])['files'] == record['files']
        save_run_record(record, tmp_path / 'run.json')
        assert load_run_record(tmp_path / 'run.json') == record
        assert json.loads((tmp_path / 'run.json').read_text()) == record

    def test_invalid(self, iris, fitted):
        X, y = iris
        with pytest.raises(ValueError, match='not fitted'):
            run_record(GLVQ(), X, y)
        with pytest.raises(ValueError, match='y was given without X'):
            run_record(fitted, y=y)
        with pytest.raises(ValueError, match='150 samples and y has 10'):
            run_record(fitted, X, y[:10])
        with pytest.raises(TypeError, match='extra must be a dict'):
            run_record(fitted, extra=[1, 2])


# --- comparing two models ---

class TestCompareModels:
    def test_identical(self, iris, fitted):
        X, y = iris
        result = compare_models(fitted, GMLVQ(max_iter=20, random_seed=0).fit(X, y), X)
        assert result.identical and result.max_difference == 0.0 and result.agreement == 1.0
        assert set(result.differences) >= {'prototypes_', 'omega_'} and 'loss_history_' not in result.differences

    def test_a_difference_in_the_last_digits(self, iris, fitted, tmp_path):
        """As from another machine: not identical, but the same model."""
        X, _ = iris
        fitted.save(str(tmp_path / 'model'))
        other = GMLVQ.load(str(tmp_path / 'model.npz'))
        shifted = np.asarray(other.prototypes_).copy()
        shifted[1, 2] += np.float32(1e-5)
        other.prototypes_ = jnp.asarray(shifted)
        result = compare_models(fitted, other, X)
        assert not result.identical and result.agreement == 1.0
        expected = abs(float(shifted[1, 2]) - float(np.asarray(fitted.prototypes_)[1, 2]))
        assert result.max_difference == pytest.approx(expected, rel=1e-12) and 5e-6 < expected < 2e-5
        assert result.differences['prototypes_'] == result.max_difference and result.differences['omega_'] == 0.0

    def test_different_models(self, iris, fitted):
        X, y = iris
        result = compare_models(fitted, GMLVQ(max_iter=20, random_seed=3, prototypes_initializer='stratified_random').fit(X, y), X)
        assert not result.identical and result.max_difference > 1e-3 and 0.0 <= result.agreement <= 1.0
        assert compare_models(fitted, fitted).agreement is None

    def test_the_loss_history_counts_only_for_identity(self, iris, fitted, tmp_path):
        fitted.save(str(tmp_path / 'model'))
        other = GMLVQ.load(str(tmp_path / 'model.npz'))
        other.loss_history_ = other.loss_history_ + 1.0
        result = compare_models(fitted, other)
        assert not result.identical and result.max_difference == 0.0
        assert compare_models(fitted, other, ignore=()).max_difference == pytest.approx(1.0)

    def test_models_that_do_not_correspond(self, iris, fitted):
        X, y = iris
        with pytest.raises(ValueError, match='shape'):
            compare_models(fitted, GMLVQ(max_iter=20, n_prototypes_per_class=2).fit(X, y))
        with pytest.raises(ValueError, match='do not have the same fitted arrays'):
            compare_models(fitted, GLVQ(max_iter=20).fit(X, y))


# --- versions in a saved model ---

class TestSavedVersions:
    def test_stored_and_restored(self, fitted, tmp_path):
        fitted.save(str(tmp_path / 'model'))
        loaded = GMLVQ.load(str(tmp_path / 'model.npz'))
        assert loaded.saved_with_['jax'] == jax.__version__ and loaded.saved_with_['numpy'] == np.__version__
        assert set(loaded.saved_with_) == {'prosemble', 'jax', 'jaxlib', 'numpy', 'optax'}

    def test_a_file_of_an_earlier_version_still_loads(self, iris, fitted, tmp_path):
        X, _ = iris
        fitted.save(str(tmp_path / 'model'))
        with np.load(tmp_path / 'model.npz', allow_pickle=False) as data:
            content = {name: data[name] for name in data.files}
        metadata = json.loads(str(content['__metadata__']))
        del metadata['versions']
        content['__metadata__'] = np.array(json.dumps(metadata))
        np.savez_compressed(tmp_path / 'old.npz', **content)
        old = GMLVQ.load(str(tmp_path / 'old.npz'))
        assert old.saved_with_ is None
        np.testing.assert_array_equal(np.asarray(old.predict(X)), np.asarray(fitted.predict(X)))


# --- the stratified split ---

class TestStratifiedSplit:
    def test_every_class_keeps_its_share(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            counts = rng.integers(10, 60, size=int(rng.integers(2, 6)))
            y = rng.permutation(np.repeat(np.arange(len(counts)), counts))
            n, test_size = len(y), float(rng.choice([0.1, 0.2, 0.25, 0.3, 0.5]))
            X = np.c_[rng.normal(size=n), np.arange(n)]                     # second column: the sample's number
            X_train, X_test, y_train, y_test = train_test_split_jax(
                jnp.asarray(X), jnp.asarray(y), test_size=test_size, random_seed=int(rng.integers(1000)), stratify=True)
            assert len(y_test) == int(n * test_size) and len(y_train) == n - len(y_test)
            numbers = np.concatenate([np.asarray(X_train)[:, 1], np.asarray(X_test)[:, 1]]).astype(int)
            assert sorted(numbers.tolist()) == list(range(n))               # every sample once
            np.testing.assert_array_equal(np.asarray(y_test), y[np.asarray(X_test)[:, 1].astype(int)])
            in_test = np.bincount(np.asarray(y_test), minlength=len(counts))
            share = counts * (len(y_test) / n)
            assert (in_test >= np.floor(share + 1e-9)).all() and (in_test <= np.ceil(share - 1e-9)).all()

    def test_unequal_classes(self):
        y = jnp.asarray(np.repeat([0, 1], [90, 10]))
        X = jnp.arange(100.0)[:, None]
        *_, y_test = train_test_split_jax(X, y, test_size=0.2, stratify=True)
        assert np.bincount(np.asarray(y_test)).tolist() == [18, 2]
        without = [np.bincount(np.asarray(train_test_split_jax(X, y, test_size=0.2, random_seed=s)[3]), minlength=2)[1]
                   for s in range(30)]
        assert min(without) < 2 < max(without)                              # what stratify prevents

    def test_seed_and_shuffling(self):
        y = jnp.asarray(np.tile([0, 1, 2], 20))
        X = jnp.arange(60.0)[:, None]
        first = train_test_split_jax(X, y, stratify=True, random_seed=1)
        again = train_test_split_jax(X, y, stratify=True, random_seed=1)
        other = train_test_split_jax(X, y, stratify=True, random_seed=2)
        for u, v in zip(first, again):
            np.testing.assert_array_equal(np.asarray(u), np.asarray(v))
        assert np.asarray(first[1]).tolist() != np.asarray(other[1]).tolist()
        assert np.asarray(first[2]).tolist() != sorted(np.asarray(first[2]).tolist())      # classes are mixed

    def test_by_other_labels_and_without_y(self):
        X = jnp.arange(40.0)[:, None]
        site = np.repeat(['a', 'b'], [30, 10])
        X_train, X_test = train_test_split_jax(X, test_size=0.2, stratify=site)
        assert X_train.shape == (32, 1) and X_test.shape == (8, 1)
        assert sorted(site[np.asarray(X_test)[:, 0].astype(int)].tolist()) == ['a'] * 6 + ['b'] * 2

    def test_without_stratify_as_before(self):
        X = jnp.arange(50.0)[:, None]
        y = jnp.asarray(np.tile([0, 1], 25))
        order = jax.random.permutation(jax.random.PRNGKey(7), 50)
        for arguments in ({}, {'stratify': None}, {'stratify': False}):
            X_train, X_test, y_train, y_test = train_test_split_jax(X, y, test_size=0.3, random_seed=7, **arguments)
            np.testing.assert_array_equal(np.asarray(X_test), np.asarray(X[order[:15]]))
            np.testing.assert_array_equal(np.asarray(y_train), np.asarray(y[order[15:]]))

    def test_invalid_and_too_small_classes(self):
        X = jnp.arange(20.0)[:, None]
        y = jnp.asarray(np.repeat([0, 1], [18, 2]))
        with pytest.raises(ValueError, match='stratify=True needs y'):
            train_test_split_jax(X, stratify=True)
        with pytest.raises(ValueError, match=r'shape \(20,\)'):
            train_test_split_jax(X, y, stratify=np.zeros(19))
        with pytest.raises(ValueError, match='both parts need at least one'):
            train_test_split_jax(X, y, test_size=0.01, stratify=True)
        with pytest.warns(UserWarning, match="classes \\['1'\\] are missing"):
            *_, y_test = train_test_split_jax(X, y, test_size=0.2, stratify=True)
        assert len(y_test) == 4
