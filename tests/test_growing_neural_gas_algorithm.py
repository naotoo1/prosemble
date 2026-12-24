"""GrowingNeuralGas against the algorithm of its paper.

Fritzke, B. (1995). A Growing Neural Gas Network Learns Topologies.
Advances in Neural Information Processing Systems 7, 625-632.
"""

import jax
import numpy as np
import pytest

from prosemble.models import GrowingNeuralGas


def groups(n=150):
    """Three groups in the plane, far apart."""
    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [6, 0], [0, 6]])[np.arange(n) % 3]
    return (centres + rng.normal(size=(n, 2))).astype(np.float32)


def signals(X, seed, epochs):
    """The start nodes and the order of the samples that ``fit`` draws."""
    start, order = jax.random.split(jax.random.PRNGKey(seed))
    first = np.asarray(jax.random.choice(start, len(X), (2,), replace=False))
    return X[first], [X[i] for epoch in range(epochs) for i in np.asarray(
        jax.random.permutation(jax.random.fold_in(order, epoch), len(X)))]


def fritzke(X, seed, epochs, max_nodes, max_age, interval, winner, neighbor, decay):
    """Steps 0 to 9 of section 3, with units in a dict and edges as pairs."""
    start, samples = signals(X, seed, epochs)
    w = {0: start[0].copy(), 1: start[1].copy()}
    error = {0: np.float32(0), 1: np.float32(0)}
    age, removed, name = {}, 0, 2
    for count, x in enumerate(samples, start=1):
        distance = {c: np.sum((w[c] - x) ** 2) for c in w}
        s1, s2 = sorted(w, key=distance.get)[:2]
        for edge in age:                                            # 3
            if s1 in edge:
                age[edge] += 1
        error[s1] += distance[s1]                                   # 4
        connected = [c for edge in age if s1 in edge for c in edge if c != s1]
        w[s1] += winner * (x - w[s1])                               # 5
        for c in connected:
            w[c] += neighbor * (x - w[c])
        age[frozenset((s1, s2))] = 0                                # 6
        age = {edge: a for edge, a in age.items() if a <= max_age}  # 7
        for c in [c for c in w if not any(c in edge for edge in age)]:
            del w[c], error[c]
            removed += 1
        if count % interval == 0 and len(w) < max_nodes:            # 8
            q = max(w, key=error.get)
            f = max((c for edge in age if q in edge for c in edge if c != q),
                    key=error.get)
            r, name = name, name + 1
            w[r] = np.float32(0.5) * (w[q] + w[f])
            del age[frozenset((q, f))]
            age[frozenset((q, r))] = age[frozenset((f, r))] = 0
            error[q] *= np.float32(0.5)
            error[f] *= np.float32(0.5)
            error[r] = error[q]
        for c in error:                                             # 9
            error[c] *= np.float32(decay)
    order = sorted(w)
    ages = [[age.get(frozenset((a, b)), -1) if a != b else -1 for b in order] for a in order]
    return np.array([w[c] for c in order]), np.array(ages), removed


@pytest.mark.parametrize('max_age, seed', [(5, 0), (5, 1), (12, 2), (50, 3)])
def test_the_network_is_that_of_the_paper(max_age, seed):
    X = groups()
    nodes, ages, removed = fritzke(X, seed, 8, 15, max_age, 40, 0.2, 0.006, 0.995)
    model = GrowingNeuralGas(
        max_nodes=15, max_iter=8, max_age=max_age, insert_interval=40,
        lr_winner=0.2, lr_neighbor=0.006, epsilon=0, random_seed=seed).fit(X)
    np.testing.assert_allclose(model.prototypes_, nodes, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(model.edges_, ages)
    assert model.n_active_ == len(nodes)
    if max_age == 5:
        assert removed > 0              # step 7 was exercised
