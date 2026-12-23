"""The bandwidth of the kernel maps, and settings changed between two fits."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from prosemble.models import (
    DKHeskesSOM, DKKohonenSOM, DKNeuralGas, HeskesSOM, KohonenSOM, NeuralGas,
)

SIZES = {
    NeuralGas: dict(n_prototypes=9), DKNeuralGas: dict(n_prototypes=9),
    KohonenSOM: dict(grid_height=3, grid_width=3),
    DKKohonenSOM: dict(grid_height=3, grid_width=3),
    HeskesSOM: dict(grid_height=3, grid_width=3),
    DKHeskesSOM: dict(grid_height=3, grid_width=3),
}
KERNEL = [DKNeuralGas, DKKohonenSOM, DKHeskesSOM]


@pytest.fixture(scope='module')
def X():
    return np.random.default_rng(0).normal(size=(200, 20)).astype(np.float32)


def squared_distances(X, model):
    return ((X[:, None] - np.asarray(model.prototypes_)[None]) ** 2).sum(-1)


@pytest.mark.parametrize('cls', [DKNeuralGas, DKHeskesSOM])
def test_prototypes_leave_the_samples_they_start_from(cls, X):
    # with a bandwidth of 1 most of them stayed: in 20 dimensions the
    # other samples weigh about exp(-20)
    model = cls(random_seed=0, **SIZES[cls]).fit(X)
    assert squared_distances(X, model).min(0).min() > 1.0


@pytest.mark.parametrize('cls', KERNEL)
@pytest.mark.parametrize('shift, scale', [(0.0, 1.0), (1000.0, 0.01), (0.0, 1000.0)])
def test_the_default_bandwidth_is_the_median_distance(cls, X, shift, scale):
    data = (shift + scale * X).astype(np.float32)
    model = cls(max_iter=2, **SIZES[cls]).fit(data)
    np.testing.assert_allclose(
        float(model.kernel_sigma_), np.median(pdist(data.astype(np.float64))), rtol=1e-3)
    assert model.get_params()['kernel_sigma'] == 'median'


@pytest.mark.parametrize('cls', KERNEL)
def test_data_with_repeated_samples_give_a_bandwidth(cls, X):
    # more than half of the pairs coincide, and then all of them
    mostly = np.r_[np.zeros((60, 3)), np.eye(3)].astype(np.float32)
    for data, expected in ((mostly, np.sqrt(np.mean(
            ((mostly[:, None] - mostly[None]) ** 2).sum(-1)))),
            (np.ones((20, 3), np.float32), 1.0)):
        model = cls(max_iter=3, **SIZES[cls]).fit(data)
        assert float(model.kernel_sigma_) == pytest.approx(expected, rel=1e-5)
        assert np.isfinite(np.asarray(model.prototypes_)).all()


@pytest.mark.parametrize('cls', KERNEL)
@pytest.mark.parametrize('value', ['mean', 0.0, -1.0, float('nan')])
def test_a_bandwidth_that_is_none_is_refused(cls, value):
    with pytest.raises(ValueError, match='kernel_sigma'):
        cls(kernel_sigma=value, **SIZES[cls])


@pytest.mark.parametrize('use_scan', [True, False])
@pytest.mark.parametrize('cls', KERNEL)
def test_a_second_fit_measures_the_new_data(cls, use_scan, X):
    settings = dict(max_iter=10, random_seed=0, use_scan=use_scan, **SIZES[cls])
    again = cls(**settings).fit(X).fit(50.0 * X)
    fresh = cls(**settings).fit(50.0 * X)
    np.testing.assert_array_equal(again.prototypes_, fresh.prototypes_)
    np.testing.assert_array_equal(again.loss_history_, fresh.loss_history_)


@pytest.mark.parametrize('use_scan', [True, False])
@pytest.mark.parametrize('cls', SIZES)
def test_a_changed_setting_acts_in_the_next_fit(cls, use_scan, X):
    settings = dict(max_iter=10, random_seed=0, use_scan=use_scan, **SIZES[cls])
    changes = [dict(max_iter=5), dict(epsilon=1e3)]
    if cls in KERNEL:
        changes.append(dict(kernel_sigma=3.0))
    if cls not in (HeskesSOM, DKHeskesSOM):
        changes.append(dict(lr_final=0.2))
    if cls in (KohonenSOM, HeskesSOM, DKKohonenSOM, DKHeskesSOM):
        changes.append(dict(sigma_final=0.9))
    for change in changes:
        changed = cls(**settings).fit(X).set_params(**change).fit(X)
        fresh = cls(**{**settings, **change}).fit(X)
        np.testing.assert_array_equal(
            changed.prototypes_, fresh.prototypes_, err_msg=str(change))
        assert changed.n_iter_ == fresh.n_iter_


def test_a_model_saved_with_a_number_only_is_answered_with_it(tmp_path, X):
    # 2.5.0 stored the setting and no fitted bandwidth
    model = DKHeskesSOM(3, 3, kernel_sigma=4.0, max_iter=5).fit(X)
    before = np.asarray(model.bmu_map(X))
    model.kernel_sigma_ = None
    path = str(tmp_path / 'model.npz')
    model.save(path)
    np.testing.assert_array_equal(DKHeskesSOM.load(path).bmu_map(X), before)
