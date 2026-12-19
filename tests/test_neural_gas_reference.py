"""NeuralGas and DKNeuralGas against the reference of the algorithm.

[NG] Martinetz, Berkovich, Schulten (1993), "Neural-gas" network for
     vector quantization: the update of every prototype for every sample,
     eq. (7), w_k <- w_k + eps * h_lambda(rank_k) * (x - w_k), and the
     energy, eq. (8), E = 1 / (2 C(lambda)) * sum_k integral P(x)
     h_lambda(rank_k) (x - w_k)^2, C(lambda) = sum_{k=0}^{N-1} h_lambda(k).

[KVQ] Villmann, Haase, Kaden (2015), Kernelized vector quantization in
     gradient-descent learning: the update along the gradient of the
     distance, eq. (2.6), Delta w_k = -eps * h * d/dw_k d(x, w_k). For the
     Gaussian kernel distance d = 2 (1 - kappa) this is
     eps * h * (2 / sigma^2) * kappa * (x - w_k); the model takes the
     constant 2 / sigma^2 into eps.

Every expected value below is computed by hand in float64 from these
equations, with the initial prototypes and the order of the samples
rebuilt from the random seed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.models import DKNeuralGas, NeuralGas


def blobs(seed, n=36, d=2):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [3.0, 0.5], [1.0, 3.0]])[:, :d]
    X = np.concatenate([c + 0.4 * rng.normal(size=(n // 3, d)) for c in centres])
    return X.astype(np.float32)


def initial_prototypes(X, n_prototypes, seed):
    key = jax.random.PRNGKey(seed)
    indices = jax.random.choice(key, X.shape[0], (n_prototypes,), replace=False)
    return np.asarray(X, np.float64)[np.asarray(indices)], key


def neighbourhood(d, lam):
    rank = np.argsort(np.argsort(d, axis=-1), axis=-1)
    return np.exp(-rank / lam)


def schedule(frac, start, end):
    return start * (end / start) ** frac


def test_energy_is_the_neural_gas_energy():
    """[NG] eq. (8), with the mean over the samples for the integral."""
    X = blobs(0)
    model = NeuralGas(n_prototypes=4, max_iter=3, lambda_init=2.0,
                      random_seed=3, epsilon=0.0).fit(X)
    W, _ = initial_prototypes(X, 4, 3)
    d = ((np.asarray(X, np.float64)[:, None, :] - W[None]) ** 2).sum(-1)
    h = neighbourhood(d, 2.0)
    C = np.exp(-np.arange(4) / 2.0).sum()
    expected = (h * d).sum(axis=1).mean() / (2.0 * C)
    np.testing.assert_allclose(float(model.loss_history_[0]), expected, rtol=1e-5)


@pytest.mark.parametrize('use_scan', [True, False])
def test_online_update_is_the_rule_for_every_sample(use_scan):
    """[NG] eq. (7), applied once per sample, with the step size and the
    range decaying per adaptation step."""
    X = blobs(1, n=12)
    n, epochs = X.shape[0], 2
    settings = dict(n_prototypes=3, max_iter=epochs, lr_init=0.5, lr_final=0.05,
                    lambda_init=1.5, lambda_final=0.1, random_seed=7, epsilon=0.0)
    model = NeuralGas(update='online', use_scan=use_scan, **settings).fit(X)

    W, key = initial_prototypes(X, 3, 7)
    keys = jax.random.split(jax.random.fold_in(key, 1), epochs)
    X64, step = np.asarray(X, np.float64), 0
    for t in range(epochs):
        for i in np.asarray(jax.random.permutation(keys[t], n)):
            frac = step / (epochs * n - 1)
            eps, lam = schedule(frac, 0.5, 0.05), schedule(frac, 1.5, 0.1)
            h = neighbourhood(((X64[i] - W) ** 2).sum(-1), lam)
            W = W + eps * h[:, None] * (X64[i] - W)
            step += 1
    np.testing.assert_allclose(np.asarray(model.prototypes_), W, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize('use_scan', [True, False])
def test_batch_update_is_one_mean_step_per_epoch(use_scan):
    X = blobs(2, n=12)
    epochs = 3
    settings = dict(n_prototypes=3, max_iter=epochs, lr_init=0.5, lr_final=0.05,
                    lambda_init=1.5, lambda_final=0.1, random_seed=7, epsilon=0.0)
    model = NeuralGas(update='batch', use_scan=use_scan, **settings).fit(X)

    W, _ = initial_prototypes(X, 3, 7)
    X64 = np.asarray(X, np.float64)
    for t in range(epochs):
        frac = t / (epochs - 1)
        eps, lam = schedule(frac, 0.5, 0.05), schedule(frac, 1.5, 0.1)
        diffs = X64[:, None, :] - W[None]
        h = neighbourhood((diffs ** 2).sum(-1), lam)
        W = W + eps * (h[:, :, None] * diffs).mean(axis=0)
    np.testing.assert_allclose(np.asarray(model.prototypes_), W, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize('update', ['online', 'batch'])
def test_scan_and_loop_train_the_same_model(update):
    X = blobs(3)
    settings = dict(n_prototypes=5, max_iter=20, random_seed=0, epsilon=0.0, update=update)
    scan = NeuralGas(use_scan=True, **settings).fit(X)
    loop = NeuralGas(use_scan=False, **settings).fit(X)
    np.testing.assert_allclose(np.asarray(scan.prototypes_), np.asarray(loop.prototypes_),
                               rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(scan.loss_history_), np.asarray(loop.loss_history_),
                               rtol=1e-4)


@pytest.mark.parametrize('use_scan', [True, False])
def test_stopping_test_is_on_the_unnormalised_sum(use_scan):
    """The recorded energy carries 1 / (2 C(lambda) n); the stopping test
    compares the sum over all samples, as it did before the energy was
    normalised. The sum is rebuilt from the recorded energy and the
    schedule of lambda, and the epoch at which training ends is read from it.
    """
    X = blobs(4, n=60)
    n, n_prototypes, epochs = X.shape[0], 5, 30
    settings = dict(n_prototypes=n_prototypes, max_iter=epochs, lambda_init=2.5,
                    lambda_final=0.01, random_seed=0, use_scan=use_scan)
    probe = NeuralGas(epsilon=0.0, **settings).fit(X)
    assert probe.n_iter_ == epochs
    energy = np.asarray(probe.loss_history_, dtype=np.float64)
    lam = schedule(np.arange(epochs) * n / (epochs * n - 1), 2.5, 0.01)
    C = np.exp(-np.arange(n_prototypes)[None, :] / lam[:, None]).sum(axis=1)
    total = energy * 2.0 * C * n

    change_total = np.abs(np.diff(total))
    change_energy = np.abs(np.diff(energy))
    ordered = np.sort(change_total)
    gap = int(np.argmax(ordered[1:] / ordered[:-1]))
    epsilon = float(np.sqrt(ordered[gap] * ordered[gap + 1]))
    stop_total = int(np.argmax(change_total < epsilon)) + 2
    stop_energy = int(np.argmax(change_energy < epsilon)) + 2
    assert stop_total != stop_energy

    model = NeuralGas(epsilon=epsilon, **settings).fit(X)
    assert model.n_iter_ == stop_total


def test_kernel_neural_gas_records_the_energy_of_the_kernel_distance():
    X = blobs(5)
    sigma = 1.3
    model = DKNeuralGas(n_prototypes=4, kernel_sigma=sigma, max_iter=3,
                        lambda_init=2.0, random_seed=3, epsilon=0.0).fit(X)
    W, _ = initial_prototypes(X, 4, 3)
    squared = ((np.asarray(X, np.float64)[:, None, :] - W[None]) ** 2).sum(-1)
    d = 2.0 * (1.0 - np.exp(-squared / (2.0 * sigma ** 2)))
    h = neighbourhood(d, 2.0)
    C = np.exp(-np.arange(4) / 2.0).sum()
    expected = (h * d).sum(axis=1).mean() / (2.0 * C)
    np.testing.assert_allclose(float(model.loss_history_[0]), expected, rtol=1e-4)


@pytest.mark.parametrize('use_scan', [True, False])
def test_kernel_neural_gas_update_is_weighted_by_the_kernel(use_scan):
    """[KVQ] eq. (2.6) for the Gaussian kernel, once per sample."""
    X = blobs(8, n=12)
    n, epochs, sigma = X.shape[0], 2, 1.1
    settings = dict(n_prototypes=3, kernel_sigma=sigma, max_iter=epochs,
                    lr_init=0.5, lr_final=0.05, lambda_init=1.5, lambda_final=0.1,
                    random_seed=7, epsilon=0.0)
    model = DKNeuralGas(update='online', use_scan=use_scan, **settings).fit(X)

    W, key = initial_prototypes(X, 3, 7)
    keys = jax.random.split(jax.random.fold_in(key, 1), epochs)
    X64, step = np.asarray(X, np.float64), 0
    for t in range(epochs):
        for i in np.asarray(jax.random.permutation(keys[t], n)):
            frac = step / (epochs * n - 1)
            eps, lam = schedule(frac, 0.5, 0.05), schedule(frac, 1.5, 0.1)
            kappa = np.exp(-((X64[i] - W) ** 2).sum(-1) / (2.0 * sigma ** 2))
            h = neighbourhood(2.0 * (1.0 - kappa), lam)
            W = W + eps * (h * kappa)[:, None] * (X64[i] - W)
            step += 1
    np.testing.assert_allclose(np.asarray(model.prototypes_), W, rtol=2e-4, atol=2e-5)


def test_kernel_neural_gas_batch_step_descends_its_energy():
    """The step of one epoch is -eps * C(lambda) * sigma^2 times the gradient
    of the recorded energy (ranks held fixed), i.e. eq. (2.6) of [KVQ]
    averaged over the samples."""
    X = blobs(9, n=24)
    sigma, lam, eps = 0.9, 1.5, 0.4
    model = DKNeuralGas(n_prototypes=4, kernel_sigma=sigma, max_iter=1, update='batch',
                        lr_init=eps, lr_final=0.05, lambda_init=lam, random_seed=2,
                        epsilon=0.0).fit(X)
    W, _ = initial_prototypes(X, 4, 2)
    X64 = np.asarray(X, np.float64)

    def energy(W):
        d = 2.0 * (1.0 - np.exp(-((X64[:, None, :] - W[None]) ** 2).sum(-1) / (2.0 * sigma ** 2)))
        return (neighbourhood(d, lam) * d).sum(axis=1).mean() / (2.0 * C)

    C = np.exp(-np.arange(4) / lam).sum()
    gradient, step = np.zeros_like(W), 1e-6
    for index in np.ndindex(*W.shape):
        up, down = W.copy(), W.copy()
        up[index] += step
        down[index] -= step
        gradient[index] = (energy(up) - energy(down)) / (2.0 * step)
    expected = W - eps * C * sigma ** 2 * gradient
    np.testing.assert_allclose(np.asarray(model.prototypes_), expected, rtol=2e-4, atol=2e-5)


def test_kernel_neural_gas_with_a_wide_kernel_is_neural_gas():
    """kappa -> 1 as sigma grows, and the kernel distance keeps the order of
    the Euclidean one, so the model turns into NeuralGas."""
    X = blobs(10)
    settings = dict(n_prototypes=5, max_iter=10, random_seed=1, epsilon=0.0)
    plain = NeuralGas(**settings).fit(X)
    wide = DKNeuralGas(kernel_sigma=300.0, **settings).fit(X)
    np.testing.assert_allclose(np.asarray(wide.prototypes_), np.asarray(plain.prototypes_),
                               atol=1e-4)


def test_kernel_neural_gas_is_pulled_less_by_outliers():
    """With a tenth of the training set far outside the data, the kernel
    model represents the data better than NeuralGas does."""
    X = blobs(11, n=150)
    rng = np.random.default_rng(0)
    outliers = rng.uniform(-12.0, 15.0, size=(15, 2)).astype(np.float32)
    train = np.concatenate([X, outliers])
    settings = dict(n_prototypes=6, max_iter=30, random_seed=0, epsilon=0.0)
    errors = {}
    for name, model in (('plain', NeuralGas(**settings)),
                        ('kernel', DKNeuralGas(kernel_sigma=1.5, **settings))):
        W = np.asarray(model.fit(train).prototypes_)
        errors[name] = ((X[:, None, :] - W[None]) ** 2).sum(-1).min(axis=1).mean()
    assert errors['kernel'] < 0.8 * errors['plain']


def test_online_update_quantises_better_than_one_step_per_epoch():
    """On three separated groups the per-sample update reaches the lower
    quantisation error in the same number of epochs."""
    X = blobs(6, n=150)
    errors = {}
    for update in ('online', 'batch'):
        model = NeuralGas(n_prototypes=6, max_iter=30, random_seed=0,
                          epsilon=0.0, update=update).fit(X)
        d = ((X[:, None, :] - np.asarray(model.prototypes_)[None]) ** 2).sum(-1)
        errors[update] = d.min(axis=1).mean()
    assert errors['online'] < errors['batch']


def test_unknown_update_is_refused():
    with pytest.raises(ValueError, match='update'):
        NeuralGas(n_prototypes=3, update='minibatch')


@pytest.mark.parametrize('cls', [NeuralGas, DKNeuralGas])
def test_update_is_kept_on_save_and_load(cls, tmp_path):
    X = blobs(7)
    model = cls(n_prototypes=4, max_iter=5, update='batch').fit(X)
    path = str(tmp_path / 'ng.npz')
    model.save(path)
    loaded = cls.load(path)
    assert loaded.update == 'batch'
    np.testing.assert_array_equal(np.asarray(loaded.prototypes_), np.asarray(model.prototypes_))
