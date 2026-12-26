"""
Growing Neural Gas (GNG).

An incremental self-organizing network. It adds nodes where the
accumulated error is largest and removes nodes that have lost all edges.

References
----------
.. [1] Fritzke, B. (1995). A Growing Neural Gas Network Learns
       Topologies. NIPS.
"""

import jax
import jax.numpy as jnp
import numpy as np

from prosemble.models.prototype_base import UnsupervisedPrototypeModel
from prosemble.core.distance import squared_euclidean_distance_matrix


class GrowingNeuralGas(UnsupervisedPrototypeModel):
    """Growing Neural Gas.

    Starts with 2 nodes and grows by inserting nodes near the
    highest-error units. Connections between nodes have ages; old
    connections are removed, and nodes left without a connection with them.

    Each sample :math:`x` is one step of the algorithm of Fritzke (1995):

    1. find the nearest node :math:`s_1` and the second nearest :math:`s_2`;
    2. increase the age of every edge of :math:`s_1` by one;
    3. add :math:`\\|x - w_{s_1}\\|^2` to the error of :math:`s_1`;
    4. move :math:`s_1` and the nodes it is connected with towards
       :math:`x`, by the fractions ``lr_winner`` and ``lr_neighbor``;
    5. set the age of the edge between :math:`s_1` and :math:`s_2` to 0,
       creating the edge if there is none;
    6. remove the edges older than ``max_age``, then the nodes that have no
       edge left;
    7. every ``insert_interval`` steps, while there are fewer than
       ``max_nodes`` nodes, insert a node halfway between the node with the
       largest error and its neighbour with the largest error. It replaces
       the edge between them by one to each; both errors are halved, and the
       new node takes the halved error of the first;
    8. multiply all errors by ``error_decay``.

    Parameters
    ----------
    max_nodes : int
        Maximum number of nodes.
    lr_winner : float
        Learning rate for the winning node.
    lr_neighbor : float
        Learning rate for neighbors of the winner.
    max_age : int
        Maximum age of an edge. An older edge is removed.
    insert_interval : int
        Insert a new node every this many steps.
    error_decay : float
        Error decay factor applied to all nodes.
    n_prototypes : int
        Not used: the network starts with two nodes and grows up to
        ``max_nodes``.
    max_iter : int
        Maximum training iterations.
    lr : float
        Not used. The step sizes are ``lr_winner`` and ``lr_neighbor``.
    epsilon : float
        Convergence threshold.
    random_seed : int
        Random seed.
    distance_fn : callable, optional
        Distance that ``predict``, ``transform`` and the exported model
        assign samples with. Default: squared Euclidean, the distance of the
        training. The training does not use another one: its update moves
        the prototypes towards a mean, which belongs to the squared Euclidean
        distance. ``fit`` gives a warning for another function.
    callbacks : list, optional
        Callback objects. Each is called with ``on_fit_start(model, X)``,
        with ``on_iteration_end(model, info)`` after every epoch and with
        ``on_fit_end(model, info)``; ``info`` holds ``prototypes``,
        ``iteration`` (from 0), ``loss`` and ``max_iter``.
    use_scan : bool
        Not used: the network grows during training, so it always trains
        in a Python loop.
    patience : int, optional
        Stop when none of the last ``patience`` epochs recorded a mean
        error (``loss_history_``, the mean squared distance of a sample to
        its winner while the epoch ran) below the lowest one before them.
        Default: None.
    restore_best : bool
        If True, end with the network (prototypes, edges and number of
        nodes) as it was after the epoch of the lowest mean error in
        ``loss_history_``, and keep that error in ``best_loss_``.
        Default: False.
    strict_distance : bool
        If True, ``fit`` raises a ValueError for a ``distance_fn`` other than
        the squared Euclidean one, instead of the warning. Default: False.

    Attributes
    ----------
    prototypes_ : array of shape (n_nodes, n_features)
        Positions of the nodes.
    edges_ : integer array of shape (n_nodes, n_nodes)
        Ages of the edges, -1 where two nodes are not connected;
        ``edges_ >= 0`` is the adjacency of the learned graph.
    n_active_ : int
        Number of nodes, ``n_nodes`` above.
    loss_history_ : array
        Mean squared distance of a sample to its winner, per epoch.
    """

    def __init__(self, max_nodes=100, lr_winner=0.1, lr_neighbor=0.01,
                 max_age=50, insert_interval=100, error_decay=0.995,
                 n_prototypes=2, max_iter=100, lr=0.01, epsilon=1e-6,
                 random_seed=42, distance_fn=None, callbacks=None,
                 use_scan=True, patience=None, restore_best=False,
                 strict_distance=False):
        super().__init__(
            n_prototypes=n_prototypes, max_iter=max_iter, lr=lr,
            epsilon=epsilon, random_seed=random_seed, distance_fn=distance_fn,
            callbacks=callbacks, use_scan=use_scan, patience=patience,
            restore_best=restore_best,
        )
        self.strict_distance = strict_distance
        self.max_nodes = max_nodes
        self.lr_winner = lr_winner
        self.lr_neighbor = lr_neighbor
        self.max_age = max_age
        self.insert_interval = insert_interval
        self.error_decay = error_decay

        # Topology
        self.edges_ = None
        self.n_active_ = None

    def fit(self, X):
        """Fit Growing Neural Gas."""
        self._check_distance_fn()
        X = jnp.asarray(X, dtype=jnp.float32)
        n_samples, n_features = X.shape
        samples = np.asarray(X)     # reading rows of a JAX array one by one is slow

        # Pre-allocate for max_nodes
        key = self.key
        key1, key2 = jax.random.split(key)
        idx = jax.random.choice(key1, n_samples, (2,), replace=False)
        prototypes = np.zeros((self.max_nodes, n_features), dtype=np.float32)
        prototypes[0] = np.array(X[idx[0]])
        prototypes[1] = np.array(X[idx[1]])

        edges = np.full((self.max_nodes, self.max_nodes), -1, dtype=np.int32)  # -1 = no edge
        errors = np.zeros(self.max_nodes, dtype=np.float32)
        n_active = 2

        step = 0
        loss_history = []
        best_loss = None
        best_network = None
        self._notify_fit_start(X)

        for epoch in range(self.max_iter):
            epoch_error = 0.0
            # Shuffle data
            perm_key = jax.random.fold_in(key2, epoch)
            perm = np.asarray(jax.random.permutation(perm_key, n_samples))

            for x in samples[perm]:
                step += 1

                # Find two closest nodes
                active_protos = prototypes[:n_active]
                dists = np.sum((active_protos - x) ** 2, axis=1)
                sorted_idx = np.argsort(dists)
                s1, s2 = sorted_idx[0], sorted_idx[1]

                # Accumulate error for winner
                errors[s1] += dists[s1]
                epoch_error += dists[s1]

                neighbors = np.where(edges[s1, :n_active] >= 0)[0]
                edges[s1, neighbors] += 1
                edges[neighbors, s1] += 1
                prototypes[s1] += self.lr_winner * (x - prototypes[s1])
                prototypes[neighbors] += self.lr_neighbor * (x - prototypes[neighbors])
                edges[s1, s2] = edges[s2, s1] = 0
                edges[edges > self.max_age] = -1

                # Remove the nodes that have no edge left
                connected = (edges[:n_active, :n_active] >= 0).any(axis=1)
                if not connected.all():
                    kept = np.where(connected)[0]
                    kept_edges = edges[np.ix_(kept, kept)]
                    n_active = len(kept)
                    prototypes[:n_active] = prototypes[kept]
                    errors[:n_active] = errors[kept]
                    edges[:] = -1
                    edges[:n_active, :n_active] = kept_edges

                # Insert new node
                if step % self.insert_interval == 0 and n_active < self.max_nodes:
                    # Find node with largest error
                    q = np.argmax(errors[:n_active])
                    # Find its neighbor with largest error
                    neighbors_q = np.where(edges[q, :n_active] >= 0)[0]
                    if len(neighbors_q) > 0:
                        f = neighbors_q[np.argmax(errors[neighbors_q])]
                        # Insert new node between q and f
                        new_idx = n_active
                        prototypes[new_idx] = 0.5 * (prototypes[q] + prototypes[f])
                        # Remove edge q-f, add edges q-new and f-new
                        edges[q, f] = -1
                        edges[f, q] = -1
                        edges[q, new_idx] = 0
                        edges[new_idx, q] = 0
                        edges[f, new_idx] = 0
                        edges[new_idx, f] = 0
                        # Distribute error
                        errors[q] *= 0.5
                        errors[f] *= 0.5
                        errors[new_idx] = errors[q]
                        n_active += 1

                # Decay all errors
                errors[:n_active] *= self.error_decay

            loss_history.append(epoch_error / n_samples)

            if self.restore_best and (best_loss is None or loss_history[-1] < best_loss):
                best_loss = loss_history[-1]
                best_network = (prototypes[:n_active].copy(),
                                edges[:n_active, :n_active].copy(), n_active)

            self._notify_epoch(jnp.array(prototypes[:n_active]), epoch, loss_history[-1])

            if epoch > 0 and abs(loss_history[-1] - loss_history[-2]) < self.epsilon:
                break
            if self.patience is not None and self._check_patience(loss_history, self.patience):
                break

        # Store only active nodes
        active_prototypes = prototypes[:n_active]
        active_edges = edges[:n_active, :n_active]
        if self.restore_best and best_network is not None:
            active_prototypes, active_edges, n_active = best_network
            self.best_loss_ = best_loss
        self.prototypes_ = jnp.array(active_prototypes)
        self.edges_ = jnp.array(active_edges)
        self.n_active_ = n_active
        self.n_iter_ = epoch + 1
        self.loss_ = loss_history[-1]
        self.loss_history_ = jnp.array(loss_history)
        self._notify_end(
            self.prototypes_, epoch,
            best_loss if best_network is not None else loss_history[-1])
        return self

    def _get_hyperparams(self):
        hp = super()._get_hyperparams()
        hp.update({
            'max_nodes': self.max_nodes,
            'lr_winner': self.lr_winner,
            'lr_neighbor': self.lr_neighbor,
            'max_age': self.max_age,
            'insert_interval': self.insert_interval,
            'error_decay': self.error_decay,
        })
        return hp
