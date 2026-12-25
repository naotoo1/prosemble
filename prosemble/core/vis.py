"""
Visualization utilities for prosemble models.

Provides static plotting functions for:
- SOM / Heskes SOM: U-matrix, hit map, component planes, grid with data
- LVQ (GLVQ, GMLVQ, etc.): 2D decision boundaries, prototype plots
- IRMA: all class-separating directions, their features and accuracy
- Any classifier: confusion matrix, training curves, sorted feature relevances
- Neural Gas: topology graph, Voronoi regions

All functions accept fitted model objects and return matplotlib Figure objects,
making them composable and easy to save/embed.
"""

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------------
# SOM Visualizations
# ---------------------------------------------------------------------------

def plot_umatrix(model, *, cmap="bone", figsize=(8, 6), ax=None):
    """Plot the U-matrix (unified distance matrix) for a SOM model.

    The U-matrix shows the average distance between each neuron and its
    direct grid neighbours. Dark regions indicate cluster boundaries;
    light regions indicate clusters.

    Parameters
    ----------
    model : KohonenSOM or HeskesSOM
        A fitted SOM model with ``prototypes_``, ``grid_height``, ``grid_width``.
    cmap : str
        Matplotlib colormap name.
    figsize : tuple
        Figure size if creating a new figure.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_som(model)
    prototypes = np.asarray(model.prototypes_)
    h, w = model.grid_height, model.grid_width
    grid = prototypes.reshape(h, w, -1)

    umat = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            neighbours = []
            if i > 0:
                neighbours.append(grid[i - 1, j])
            if i < h - 1:
                neighbours.append(grid[i + 1, j])
            if j > 0:
                neighbours.append(grid[i, j - 1])
            if j < w - 1:
                neighbours.append(grid[i, j + 1])
            dists = [np.linalg.norm(grid[i, j] - nb) for nb in neighbours]
            umat[i, j] = np.mean(dists)

    fig, ax = _get_ax(ax, figsize)
    im = ax.imshow(umat, cmap=cmap, interpolation="nearest", origin="upper")
    ax.set_title("U-Matrix")
    ax.set_xlabel("Grid column")
    ax.set_ylabel("Grid row")
    fig.colorbar(im, ax=ax, label="Avg neighbour distance")
    return fig


def plot_hit_map(model, X, *, cmap="YlOrRd", figsize=(8, 6), ax=None):
    """Plot a hit map showing how many data points map to each neuron.

    Parameters
    ----------
    model : KohonenSOM or HeskesSOM
        A fitted SOM model.
    X : array-like of shape (n_samples, n_features)
        Input data.
    cmap : str
        Colormap.
    figsize : tuple
        Figure size.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_som(model)
    h, w = model.grid_height, model.grid_width
    labels = np.asarray(model.predict(jnp.asarray(X, dtype=jnp.float32)))
    hits = np.bincount(labels, minlength=h * w).reshape(h, w)

    fig, ax = _get_ax(ax, figsize)
    im = ax.imshow(hits, cmap=cmap, interpolation="nearest", origin="upper")
    # Annotate cells with counts
    for i in range(h):
        for j in range(w):
            ax.text(j, i, str(hits[i, j]), ha="center", va="center",
                    fontsize=8, color="black" if hits[i, j] < hits.max() * 0.7 else "white")
    ax.set_title("Hit Map")
    ax.set_xlabel("Grid column")
    ax.set_ylabel("Grid row")
    fig.colorbar(im, ax=ax, label="Sample count")
    return fig


def plot_component_planes(model, *, feature_names=None, cmap="coolwarm",
                          figsize=None, cols=4):
    """Plot component planes — one heatmap per feature dimension.

    Parameters
    ----------
    model : KohonenSOM or HeskesSOM
        A fitted SOM model.
    feature_names : list of str, optional
        Feature names for subplot titles.
    cmap : str
        Colormap.
    figsize : tuple, optional
        If None, auto-calculated.
    cols : int
        Number of columns in the subplot grid.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_som(model)
    prototypes = np.asarray(model.prototypes_)
    h, w = model.grid_height, model.grid_width
    n_features = prototypes.shape[1]
    grid = prototypes.reshape(h, w, n_features)

    rows = int(np.ceil(n_features / cols))
    if figsize is None:
        figsize = (cols * 3, rows * 2.5)

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_2d(axes)

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        if idx < n_features:
            name = feature_names[idx] if feature_names else f"Feature {idx}"
            im = ax.imshow(grid[:, :, idx], cmap=cmap, interpolation="nearest",
                           origin="upper")
            ax.set_title(name, fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Component Planes", fontsize=12)
    fig.tight_layout()
    return fig


def plot_som_grid(model, X=None, y=None, *, figsize=(8, 8), ax=None):
    """Plot SOM prototypes on a 2D grid with optional data overlay.

    Prototypes are projected to 2D via PCA. Grid connections are drawn.
    If labels ``y`` are provided, data points are coloured by class.

    Parameters
    ----------
    model : KohonenSOM or HeskesSOM
        A fitted SOM model.
    X : array-like, optional
        Data to overlay.
    y : array-like, optional
        Labels for colouring data points.
    figsize : tuple
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_som(model)
    prototypes = np.asarray(model.prototypes_)
    h, w = model.grid_height, model.grid_width

    # PCA to 2D
    need_pca = prototypes.shape[1] > 2
    if need_pca:
        pca = PCA(n_components=2)
        all_data = prototypes if X is None else np.vstack([prototypes, np.asarray(X)])
        pca.fit(all_data)
        proto_2d = pca.transform(prototypes)
    else:
        proto_2d = prototypes[:, :2]

    fig, ax = _get_ax(ax, figsize)

    # Draw grid connections
    segments = []
    for i in range(h):
        for j in range(w):
            idx = i * w + j
            if j < w - 1:
                segments.append([proto_2d[idx], proto_2d[idx + 1]])
            if i < h - 1:
                segments.append([proto_2d[idx], proto_2d[idx + w]])
    lc = LineCollection(segments, colors="gray", linewidths=0.8, alpha=0.6)
    ax.add_collection(lc)

    # Overlay data
    if X is not None:
        X_np = np.asarray(X)
        X_2d = pca.transform(X_np) if need_pca else X_np[:, :2]
        if y is not None:
            y_np = np.asarray(y)
            ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_np, cmap="tab10",
                       s=15, alpha=0.4, zorder=1)
        else:
            ax.scatter(X_2d[:, 0], X_2d[:, 1], c="lightblue",
                       s=15, alpha=0.4, zorder=1)

    # Plot prototypes
    ax.scatter(proto_2d[:, 0], proto_2d[:, 1], c="red", s=60,
               edgecolors="black", linewidths=1, zorder=3, label="Prototypes")

    ax.set_title("SOM Grid (PCA projection)" if need_pca else "SOM Grid")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2)
    return fig


def plot_som_loss(model, *, figsize=(8, 4), ax=None):
    """Plot the SOM training loss / energy history.

    Parameters
    ----------
    model : KohonenSOM or HeskesSOM
        A fitted SOM model.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_som(model)
    history = np.asarray(model.loss_history_)
    if hasattr(model, 'n_iter_'):
        history = history[:model.n_iter_]

    fig, ax = _get_ax(ax, figsize)
    ax.plot(range(1, len(history) + 1), history, "b-", linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss / Energy")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)
    return fig


# ---------------------------------------------------------------------------
# LVQ / Supervised Prototype Visualizations
# ---------------------------------------------------------------------------

def plot_decision_boundary_2d(model, X, y, *, resolution=200,
                               cmap="RdYlBu", figsize=(8, 6), ax=None):
    """Plot 2D decision boundaries for a supervised prototype model.

    If data has > 2 features, PCA is used to project to 2D and prototypes
    are shown in the same PCA space.

    Parameters
    ----------
    model : GLVQ, GMLVQ, GRLVQ, CELVQ, CBC, etc.
        A fitted supervised prototype model with ``predict()``.
    X : array-like of shape (n_samples, n_features)
    y : array-like of shape (n_samples,)
        True labels.
    resolution : int
        Grid resolution for the boundary mesh.
    cmap : str
        Colormap for decision regions.
    figsize : tuple
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_supervised(model)
    X_np = np.asarray(X)
    y_np = np.asarray(y)
    prototypes = np.asarray(model.prototypes_)
    proto_labels = np.asarray(model.prototype_labels_)

    need_pca = X_np.shape[1] > 2
    if need_pca:
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X_np)
        proto_2d = pca.transform(prototypes)
    else:
        X_2d = X_np[:, :2]
        proto_2d = prototypes[:, :2]

    # Create mesh
    margin = 0.5
    x_min, x_max = X_2d[:, 0].min() - margin, X_2d[:, 0].max() + margin
    y_min, y_max = X_2d[:, 1].min() - margin, X_2d[:, 1].max() + margin
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    mesh_points = np.c_[xx.ravel(), yy.ravel()]

    # Predict on mesh
    if need_pca:
        mesh_full = pca.inverse_transform(mesh_points)
    else:
        mesh_full = mesh_points
    mesh_preds = np.asarray(model.predict(jnp.asarray(mesh_full, dtype=jnp.float32)))
    zz = mesh_preds.reshape(xx.shape)

    fig, ax = _get_ax(ax, figsize)

    # Decision regions
    n_classes = len(np.unique(y_np))
    ax.contourf(xx, yy, zz, levels=np.arange(n_classes + 1) - 0.5,
                cmap=cmap, alpha=0.3)
    ax.contour(xx, yy, zz, levels=np.arange(n_classes + 1) - 0.5,
               colors="gray", linewidths=0.5, alpha=0.5)

    # Data points
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_np, cmap=cmap,
                         s=20, edgecolors="black", linewidths=0.3, alpha=0.7)

    # Prototypes
    ax.scatter(proto_2d[:, 0], proto_2d[:, 1], c=proto_labels, cmap=cmap,
               s=200, marker="*", edgecolors="black", linewidths=1.5, zorder=5)

    ax.set_title("Decision Boundaries" + (" (PCA)" if need_pca else ""))
    ax.set_xlabel("PC1" if need_pca else "Feature 1")
    ax.set_ylabel("PC2" if need_pca else "Feature 2")
    ax.grid(True, alpha=0.2)
    return fig


def plot_prototype_trajectory(loss_history, *, figsize=(8, 4), ax=None):
    """Plot training loss curve for a supervised model.

    Parameters
    ----------
    loss_history : array-like
        Loss values per epoch (e.g., ``model.loss_history_``).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    history = np.asarray(loss_history)
    fig, ax = _get_ax(ax, figsize)
    ax.plot(range(1, len(history) + 1), history, "b-", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)
    return fig


def plot_relevance_matrix(model, *, feature_names=None, figsize=(8, 6), ax=None):
    """Plot the learned relevance/omega matrix for GMLVQ or GRLVQ.

    For GRLVQ, plots a bar chart of relevance weights.
    For GMLVQ, plots the full Lambda = Omega Omega^T matrix as a heatmap.

    Parameters
    ----------
    model : GRLVQ or GMLVQ
        A fitted model with ``lambda_matrix`` or ``relevances_``.
    feature_names : list of str, optional
    figsize : tuple
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, ax = _get_ax(ax, figsize)

    if hasattr(model, "lambda_matrix"):
        # GMLVQ — full matrix
        lam = np.asarray(model.lambda_matrix)
        if lam.ndim != 2:
            raise ValueError(
                "plot_relevance_matrix shows one matrix; this model learns "
                "one per prototype. Plot model.lambda_matrix[k] directly.")
        im = ax.imshow(lam, cmap="viridis", interpolation="nearest")
        ax.set_title("Relevance Matrix (Λ = ΩΩᵀ)")
        if feature_names:
            ax.set_xticks(range(len(feature_names)))
            ax.set_xticklabels(feature_names, rotation=45, ha="right")
            ax.set_yticks(range(len(feature_names)))
            ax.set_yticklabels(feature_names)
        fig.colorbar(im, ax=ax)
    elif hasattr(model, "relevances_"):
        # GRLVQ — diagonal
        rel = np.asarray(model.relevances_)
        labels = feature_names or [f"F{i}" for i in range(len(rel))]
        ax.bar(labels, rel, color="steelblue", edgecolor="black")
        ax.set_title("Feature Relevances")
        ax.set_ylabel("Relevance weight")
        if feature_names:
            ax.set_xticklabels(labels, rotation=45, ha="right")
    else:
        ax.text(0.5, 0.5, "No relevance data found",
                transform=ax.transAxes, ha="center", va="center")

    return fig


# Separable for readers with colour-vision deficiencies in every pair, and
# at least 3:1 against white.
_CLASS_COLOURS = ('#4f46e5', '#d97706', '#0d9488')


def plot_irma_directions(model, X, y, *, feature_names=None, class_names=None,
                         n_features=None, colours=None, figsize=None):
    """Show every direction :class:`~prosemble.models.IRMA` found.

    One row per direction, in the order of the rounds. Under the name of
    each round stands which directions were blocked in it, those of all
    earlier rounds and those given to ``fit``. A direction is blocked, not
    its features, so a feature can be relevant again in a later round. The
    three panels:

    - **Samples along the direction**: where the samples of each class lie.
      Up to three classes are drawn as distributions, more as mean and
      standard deviation, one line per class. In the last row the axis is
      the one on which the prototypes of the combined classifier lie
      furthest apart; with two classes and one prototype each, its decision
      depends on nothing else.
    - **Relevance of each feature** in the round, in percent: the diagonal
      of its relevance matrix, ``round_relevances_``. Each row sums to 100,
      up to rounding; features that are not shown are added up in the last
      column. The small number below is the standard deviation over the
      cross-validation folds, ``round_relevances_std_``. Features are ordered by the round in which they matter most,
      so the strong cells run down the diagonal when the rounds use
      different features. A feature with a low relevance in one round may
      be strong in another: only a column that is low throughout suggests
      that the feature is irrelevant. With two classes the colour is that
      of the class that higher values of the feature point to, given the
      other features: correlated features can have opposite colours.
      The last row, *combined*, is the metric ``model.predict`` uses
      (IRMA-GLVQ): the directions of all rounds, weighted by the accuracy
      of their round above chance, ``relevances_``. The weights of the
      rounds are written under its name.
    - **Balanced accuracy** of the round that found the direction, with a
      line at chance: how much class information was left in that round. If
      the rounds ended because a round was at chance, it is the hollow
      mark. The last row is the accuracy of the combined classifier,
      ``combined_accuracy_``, cross-validated in the same folds.

    For ``IRMA(estimator=OCGMLVQ(...))`` the samples are shown as normal
    and outlier, whatever labels the outliers carry, and chance is 1/2. The
    relevances are not coloured, since a direction does not point to one
    of the two groups. The last row of the first panel is
    :math:`(d - \\theta)/(d + \\theta)` for the nearest prototype in the
    combined metric, the quantity the model compares with 0.

    Parameters
    ----------
    model : IRMA
        A fitted model.
    X : array-like of shape (n_samples, n_features)
        Samples to project, scaled like the training data.
    y : array-like of shape (n_samples,)
        Their labels.
    feature_names : list of str, optional
    class_names : list of str, optional
        In the order of the sorted labels.
    n_features : int, optional
        Number of features to show: those with the largest relevance in any
        round. Default: all, up to 40.
    colours : list, optional
        One colour per class, for two or three classes.
    figsize : tuple, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if getattr(model, "directions_", None) is None:
        raise ValueError("plot_irma_directions needs a fitted IRMA model")
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} samples and y has {y.shape[0]}")
    from prosemble.models.matrix_lvq import GMLVQ
    from prosemble.models.oc_glvq import OCGLVQ
    one_class = isinstance(model, OCGLVQ)
    if one_class:                            # normal against outlier, whatever the outliers' labels
        y = np.where(y == model._target_label, 0, 1)
        class_names = ['normal', 'outlier'] if class_names is None else class_names
    V = np.asarray(model.directions_, dtype=float)
    rounds = np.asarray(model.direction_rounds_)
    accuracy = np.asarray(model.round_accuracies_, dtype=float)
    classes = np.unique(y)
    names = [str(c) for c in (classes if class_names is None else class_names)]
    features = [str(f) for f in (feature_names if feature_names is not None
                                 else (f"feature {j}" for j in range(V.shape[1])))]
    if len(names) != len(classes):
        raise ValueError(f"{len(names)} class_names for {len(classes)} classes")
    if len(features) != V.shape[1]:
        raise ValueError(f"{len(features)} feature_names for {V.shape[1]} features")
    k, n_classes = len(V), len(classes)

    # The combined metric is the Euclidean distance after x -> x V^T sqrt(a).
    # IRMA-GLVQ compares distances to its prototypes there, so the axis on
    # which the prototypes spread most shows how it separates the classes;
    # for two prototypes their difference is all the decision depends on.
    scale = V.T * np.sqrt(np.asarray(model.direction_weights_, dtype=float))
    if one_class:
        # A one-class model compares the distance to the nearest prototype
        # with that prototype's radius.
        omega = np.asarray(model.omega_, dtype=float)
        diff = X[:, None, :] - np.asarray(model.prototypes_, dtype=float)[None]
        d = np.sum((diff @ omega) ** 2, axis=2)
        k_near = np.argmin(d, axis=1)
        d, theta = d[np.arange(len(X)), k_near], np.asarray(model.thetas_, dtype=float)[k_near]
        Z = np.column_stack([X @ V.T, (d - theta) / (d + theta)])
    else:
        P = np.asarray(model.prototypes_, dtype=float) @ scale
        axis = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
        Z = np.column_stack([X @ V.T, X @ scale @ axis])
    Z = (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-12)
    centres = np.stack([Z[y == c].mean(0) for c in classes])
    if n_classes == 2:                       # the sign is arbitrary: last class to the right
        flip = np.where(centres[1] < centres[0], -1.0, 1.0)
        Z, centres, V = Z * flip, centres * flip, V * flip[:k, None]

    colours = list(colours or _CLASS_COLOURS)
    ink = plt.rcParams["text.color"]
    dark = np.dot(mcolors.to_rgb(ink), [0.299, 0.587, 0.114]) > 0.5
    surface = np.array(mcolors.to_rgb("#14181e" if dark else "#ffffff"))
    neutral = 0.94 * surface + 0.06 * np.array(mcolors.to_rgb(ink))
    muted = tuple(0.45 * surface + 0.55 * np.array(mcolors.to_rgb(ink)))

    stopped = len(accuracy) > rounds.max() + 1        # the last round was rejected
    per_round = np.bincount(rounds)
    total = k + (0.75 if stopped else 0.2)             # position of the combined row
    extra = total + 1 - k
    height = 0.78 if n_classes <= 3 else max(0.78, 0.15 * n_classes + 0.25)
    shares = np.asarray(model.round_relevances_, dtype=float)           # (rounds, features)
    spread = np.asarray(model.round_relevances_std_, dtype=float)
    given = getattr(model, "blocked_directions_", None)
    given = 0 if given is None else len(given)          # None: saved by an earlier version
    first = np.array([np.argmax(rounds == r) for r in range(len(shares))])
    shown = np.sort(np.argsort(-shares.max(0))[:40 if n_features is None else n_features])
    shown = shown[np.lexsort((-shares[:, shown].max(0), shares[:, shown].argmax(0)))]
    rest = 1.0 - shares[:, shown].sum(1)
    others = V.shape[1] - len(shown)
    columns = len(shown) + (1.25 if others else 0)
    labels = 0.3 + 0.05 * max(len(features[j]) for j in shown)        # inches below the cells
    below, above = max(labels, 0.95 if n_classes <= 3 else 0.65), 0.55
    if figsize is None:
        figsize = (6.2 + 0.42 * columns, height * (k + extra) + below + above)
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(1, 3, width_ratios=[2.6, 0.42 * columns, 1.5],
                            wspace=0.06, left=1.5 / figsize[0], right=1 - 0.3 / figsize[0], top=1 - above / figsize[1],
                            bottom=below / figsize[1])

    # ---- samples along each direction
    ax = fig.add_subplot(grid[0])
    span = np.linspace(-3.6, 3.6, 241)
    for i, y0 in enumerate([*range(k), total]):     # the last one is the combination
        base = y0 + 0.44
        ax.axhline(base, color=muted, lw=0.6, alpha=0.5, zorder=0)
        if n_classes <= 3:
            curves = []
            for c in classes:
                z = Z[y == c, i]
                width = max(1.06 * z.std() * len(z) ** -0.2, 0.08)          # Silverman
                curves.append(np.exp(-0.5 * ((span[:, None] - z) / width) ** 2).mean(1) / width)
            top = max(v.max() for v in curves)
            for v, colour in zip(curves, colours):
                v = 0.8 * v / top
                ax.fill_between(span, base, base - v, color=colour, alpha=0.28, lw=0)
                ax.plot(span, base - v, color=colour, lw=1.8)
        else:
            for c, label in enumerate(names):
                row = y0 - 0.38 + 0.76 * (c + 0.5) / n_classes
                z = Z[y == classes[c], i]
                ax.plot([z.mean() - z.std(), z.mean() + z.std()], [row, row], color=muted, lw=1.4, alpha=0.7)
                ax.plot(z.mean(), row, "o", ms=4.5, color=ink)
                ax.text(3.65, row, label, fontsize=6.5, va="center", ha="right", color=muted)
    ax.annotate("combined", (-3.7, total), xytext=(-8, 1), textcoords="offset points", ha="right",
                va="bottom", fontsize=10, color=ink, annotation_clip=False)
    round_weights = np.bincount(rounds, weights=np.asarray(model.direction_weights_, dtype=float))
    listed = [" ".join(f"{w:.2f}" for w in round_weights[q:q + 4]) for q in range(0, len(round_weights), 4)]
    ax.annotate(("IRMA-GLVQ" if model._family is GMLVQ else model._family.__name__) + "\nround weights\n" + "\n".join(listed[:2]) + (" ..." if len(listed) > 2 else ""),
                (-3.7, total), xytext=(-8, -3), textcoords="offset points", ha="right",
                va="top", fontsize=6.5, color=muted, annotation_clip=False, linespacing=1.3)
    ax.set_xlim(-3.7, 3.7)
    ax.set_yticks([])
    for i, r in enumerate(rounds):                  # the round, and what it was not allowed to use
        several = f" ({i - first[r] + 1})" if per_round[r] > 1 else ""
        ax.annotate(f"round {r + 1}{several}", (-3.7, i), xytext=(-8, 1), textcoords="offset points",
                    ha="right", va="bottom", fontsize=10, color=ink, annotation_clip=False)
        blocked = ([f"{given} given"] if given else []) + (
            [] if r == 0 else ["direction 1"] if first[r] == 1 else [f"directions 1\u2013{first[r]}"])
        blocked = "blocked: " + " + ".join(blocked) if blocked else "nothing blocked"
        ax.annotate(blocked, (-3.7, i), xytext=(-8, -3), textcoords="offset points",
                    ha="right", va="top", fontsize=7.5, color=muted, annotation_clip=False)
    ax.set_xlabel("position along the direction (s.d.)")
    ax.set_title("Samples along each direction", loc="left", fontsize=10, pad=8)
    if n_classes <= 3:
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75, lw=0) for c in colours[:n_classes]]
        fig.legend(handles, names, loc="upper left", ncol=n_classes, frameon=False, fontsize=9,
                   bbox_to_anchor=(1.45 / figsize[0], (below - 0.52) / figsize[1]), handlelength=1.0,
                   handleheight=0.9, columnspacing=1.2, borderaxespad=0)

    # ---- relevance of the features in each round
    cells = fig.add_subplot(grid[1])
    strength = np.sqrt(shares[:, shown] / shares[:, shown].max())[:, :, None]      # readable for small shares
    if n_classes == 2 and not one_class:
        poles = np.array([mcolors.to_rgb(c) for c in colours[:2]])
        target = poles[(V[first][:, shown] > 0).astype(int)]
    else:
        target = np.broadcast_to(np.array(mcolors.to_rgb(ink)) * 0.85 + 0.15 * surface, (len(shares), len(shown), 3))
    image = (1 - strength) * neutral + strength * target
    for i in range(len(shares)):                    # one cell over all directions of the round
        middle = first[i] + (per_round[i] - 1) / 2
        for j in range(len(shown)):
            cells.add_patch(plt.Rectangle((j - 0.47, first[i] - 0.45), 0.94, per_round[i] - 0.1,
                                          color=image[i, j], lw=0))
            light = np.dot(image[i, j], [0.299, 0.587, 0.114]) < 0.55
            on_cell = "#ffffff" if light else "#111827"
            cells.text(j, middle - 0.09, f"{100 * shares[i, shown[j]]:.1f}", ha="center", va="center",
                       fontsize=7.5, color=on_cell, gid="relevance")
            cells.text(j, middle + 0.2, f"\u00b1{100 * spread[i, shown[j]]:.1f}", ha="center", va="center",
                       fontsize=6, color=on_cell, gid="spread")
        if others:                                  # a sum over features: no colour
            cells.text(len(shown) + 0.25, middle - 0.09, f"{100 * rest[i]:.1f}", ha="center", va="center",
                       fontsize=7.5, color=ink, gid="relevance")
    both, both_std = np.asarray(model.relevances_, dtype=float), np.asarray(model.relevances_std_, dtype=float)
    ramp = np.sqrt(np.minimum(both[shown] / shares[:, shown].max(), 1.0))[:, None]
    paint = (1 - ramp) * neutral + ramp * (0.85 * np.array(mcolors.to_rgb(ink)) + 0.15 * surface)
    for j in range(len(shown)):                     # no sign in a sum of directions: grey
        cells.add_patch(plt.Rectangle((j - 0.47, total - 0.45), 0.94, 0.9, color=paint[j], lw=0))
        on_cell = "#ffffff" if np.dot(paint[j], [0.299, 0.587, 0.114]) < 0.55 else "#111827"
        cells.text(j, total - 0.09, f"{100 * both[shown[j]]:.1f}", ha="center", va="center",
                   fontsize=7.5, color=on_cell, gid="combined")
        cells.text(j, total + 0.2, f"\u00b1{100 * both_std[shown[j]]:.1f}", ha="center", va="center",
                   fontsize=6, color=on_cell, gid="combined spread")
    if others:
        cells.text(len(shown) + 0.25, total - 0.09, f"{100 * (1 - both[shown].sum()):.1f}", ha="center",
                   va="center", fontsize=7.5, color=ink, gid="combined")
    ticks, tick_labels = list(range(len(shown))), [features[j] for j in shown]
    if others:
        ticks.append(len(shown) + 0.25)
        tick_labels.append(f"{others} other{'s' if others > 1 else ''}")
    cells.set_xlim(-0.6, columns - 0.4)
    cells.set_xticks(ticks, tick_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.5)
    cells.set_yticks([])
    cells.set_title("Relevance of each feature (%)" + (", coloured by the class it points to" if n_classes == 2 and not one_class and len(shown) >= 10 else ""),
                    loc="left", fontsize=10, pad=8)

    # ---- accuracy of the rounds
    right = fig.add_subplot(grid[2])
    chance = 1.0 / n_classes
    right.plot([chance, chance], [-0.5, k - 0.5 + (0.65 if stopped else 0)], color=muted, lw=1)
    for i, r in enumerate(rounds):
        right.plot([chance, accuracy[r]], [i, i], color=muted, lw=1.4, alpha=0.6, zorder=1)
        right.plot(accuracy[r], i, "o", ms=8, color=ink, zorder=2)
        right.annotate(f"{accuracy[r]:.2f}", (accuracy[r], i), xytext=(0, 8), textcoords="offset points",
                       ha="center", fontsize=8.5, color=ink)
    if stopped:
        right.plot(accuracy[-1], k - 0.1, "o", ms=8, mfc="none", mec=ink, mew=1.4, zorder=2)
        right.annotate("at chance, stop", (accuracy[-1], k - 0.1), xytext=(9, 0), textcoords="offset points",
                       va="center", fontsize=8.5, color=ink)
    both_accuracy = float(model.combined_accuracy_)
    right.plot([chance, both_accuracy], [total, total], color=muted, lw=1.4, alpha=0.6, zorder=1)
    right.plot([chance, chance], [total - 0.45, total + 0.45], color=muted, lw=1)
    right.plot(both_accuracy, total, "o", ms=8, color=ink, zorder=2)
    right.annotate(f"{both_accuracy:.2f}", (both_accuracy, total), xytext=(0, 8), textcoords="offset points",
                   ha="center", fontsize=8.5, color=ink)
    right.set_xlim(min(chance, accuracy.min(), both_accuracy) - 0.06, 1.07)
    right.set_xticks([chance, 1.0], ["chance", "1"])
    right.set_yticks([])
    right.set_title("Balanced accuracy", loc="left", fontsize=10, pad=8)

    for a in (ax, cells, right):
        a.set_ylim(k - 0.5 + extra, -0.5)
        a.axhline(total - 0.56, color=muted, lw=0.6, alpha=0.5)
        a.tick_params(length=0)
        a.grid(False)
        for side in a.spines.values():
            side.set_visible(False)
    return fig


# ---------------------------------------------------------------------------
# Neural Gas Visualizations
# ---------------------------------------------------------------------------

def plot_neural_gas(model, X=None, y=None, *, k_edges=3,
                    figsize=(8, 8), ax=None):
    """Plot Neural Gas prototypes with competitive Hebbian connections.

    Edges connect prototypes that are first and second BMU for any
    data point (approximate topology).

    Parameters
    ----------
    model : NeuralGas
        A fitted Neural Gas model.
    X : array-like, optional
        Data to overlay and compute edges from.
    y : array-like, optional
        Labels for data colouring.
    k_edges : int
        Connect prototypes that are within k-nearest of each other
        for any sample.
    figsize : tuple
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _check_fitted(model)
    prototypes = np.asarray(model.prototypes_)

    need_pca = prototypes.shape[1] > 2
    if need_pca:
        pca = PCA(n_components=2)
        all_data = prototypes if X is None else np.vstack([prototypes, np.asarray(X)])
        pca.fit(all_data)
        proto_2d = pca.transform(prototypes)
    else:
        proto_2d = prototypes[:, :2]

    fig, ax = _get_ax(ax, figsize)

    # Compute edges from data
    if X is not None:
        X_np = np.asarray(X)
        X_2d = pca.transform(X_np) if need_pca else X_np[:, :2]

        # Find edges: connect BMU pairs
        dists = np.asarray(
            squared_euclidean_distance_matrix_np(X_np, prototypes)
        )
        ranks = np.argsort(dists, axis=1)
        edges = set()
        for i in range(len(X_np)):
            for k in range(min(k_edges, ranks.shape[1] - 1)):
                a, b = int(ranks[i, k]), int(ranks[i, k + 1])
                edges.add((min(a, b), max(a, b)))

        segments = [[proto_2d[a], proto_2d[b]] for a, b in edges]
        lc = LineCollection(segments, colors="gray", linewidths=0.8, alpha=0.5)
        ax.add_collection(lc)

        # Data overlay
        if y is not None:
            ax.scatter(X_2d[:, 0], X_2d[:, 1], c=np.asarray(y),
                       cmap="tab10", s=15, alpha=0.4, zorder=1)
        else:
            ax.scatter(X_2d[:, 0], X_2d[:, 1], c="lightblue",
                       s=15, alpha=0.4, zorder=1)

    ax.scatter(proto_2d[:, 0], proto_2d[:, 1], c="red", s=80,
               edgecolors="black", linewidths=1.2, zorder=3, label="Prototypes")

    ax.set_title("Neural Gas" + (" (PCA)" if need_pca else ""))
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2)
    return fig


# ---------------------------------------------------------------------------
# Multi-panel convenience
# ---------------------------------------------------------------------------

def plot_som_summary(model, X, y=None, *, feature_names=None, figsize=(16, 10)):
    """Create a 4-panel SOM summary: U-matrix, hit map, grid, loss.

    Parameters
    ----------
    model : KohonenSOM or HeskesSOM
    X : array-like
    y : array-like, optional
    feature_names : list, optional
    figsize : tuple

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    plot_umatrix(model, ax=axes[0, 0])
    plot_hit_map(model, X, ax=axes[0, 1])
    plot_som_grid(model, X, y, ax=axes[1, 0])
    plot_som_loss(model, ax=axes[1, 1])

    fig.suptitle("SOM Summary", fontsize=14)
    fig.tight_layout()
    return fig


def plot_lvq_summary(model, X, y, *, figsize=(14, 5)):
    """Create a 2-panel LVQ summary: decision boundary + loss curve.

    Parameters
    ----------
    model : GLVQ, GMLVQ, etc.
    X : array-like
    y : array-like
    figsize : tuple

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    plot_decision_boundary_2d(model, X, y, ax=axes[0])

    if hasattr(model, "loss_history_"):
        plot_prototype_trajectory(model.loss_history_, ax=axes[1])
    else:
        axes[1].text(0.5, 0.5, "No loss history", transform=axes[1].transAxes,
                     ha="center", va="center")

    fig.suptitle("LVQ Summary", fontsize=14)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Evaluation of a classifier
# ---------------------------------------------------------------------------

def plot_confusion_matrix(result, *, normalized=False, figsize=None, ax=None):
    """Plot a confusion matrix with the count or share in every cell.

    Parameters
    ----------
    result : ConfusionMatrix
        From :func:`prosemble.core.evaluation.confusion_matrix` or
        :func:`prosemble.core.evaluation.evaluate`.
    normalized : bool, default=False
        If True, show the share of each true class (rows sum to 1) and not
        the counts. The row of a class without samples is left empty.
    figsize : tuple, optional
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure

    Notes
    -----
    Rows are the true classes, columns the predictions. The title gives
    the accuracy, the balanced accuracy and the number of samples. Cells
    are not annotated for more than 20 classes.
    """
    if not hasattr(result, "matrix") or not hasattr(result, "class_names"):
        raise TypeError(
            "plot_confusion_matrix needs the result of confusion_matrix or "
            "evaluate, got " + type(result).__name__)
    counts = np.asarray(result.matrix)
    k = counts.shape[0]
    values = np.asarray(result.normalized if normalized else counts, dtype=float)
    top = 1.0 if normalized else float(max(counts.max(), 1))

    side = min(max(4.0, 0.7 * k + 2.5), 14.0)
    fig, ax = _get_ax(ax, figsize or (side + 1.0, side))
    cmap = plt.get_cmap("Blues").with_extremes(bad="#e5e7eb")
    norm = mcolors.Normalize(vmin=0.0, vmax=top)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                      interpolation="nearest")

    if k <= 20:
        for i in range(k):
            for j in range(k):
                value = values[i, j]
                if np.isnan(value):
                    continue
                r, g, b, _ = cmap(norm(value))
                dark = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5
                ax.text(j, i, f"{value:.2f}" if normalized else f"{int(counts[i, j])}",
                        ha="center", va="center", fontsize=9,
                        color="white" if dark else "#111827")

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    longest = max(len(name) for name in result.class_names)
    ax.set_xticklabels(result.class_names, rotation=45 if longest > 4 else 0,
                       ha="right" if longest > 4 else "center")
    ax.set_yticklabels(result.class_names)
    ax.set_xticks(np.arange(-0.5, k), minor=True)
    ax.set_yticks(np.arange(-0.5, k), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Accuracy {result.accuracy:.3f}, balanced accuracy "
                 f"{result.balanced_accuracy:.3f} (n = {result.n})", fontsize=10)
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("Share of the true class" if normalized else "Number of samples")
    bar.outline.set_visible(False)
    return fig


def _curve_panel(ax, train, validation, ylabel, best, best_label):
    """Draw a training and a validation curve; mark the best validation point.

    ``train`` and ``validation`` are ``(epochs, values)`` pairs; the second
    may be None.
    """
    ax.plot(train[0], train[1], color=_CLASS_COLOURS[0], linewidth=2,
            label="Training")
    if validation is not None and len(validation[1]):
        epochs, values = np.asarray(validation[0]), np.asarray(validation[1], dtype=float)
        ax.plot(epochs, values, color=_CLASS_COLOURS[1], linewidth=2,
                linestyle="--", label="Validation")
        if np.any(np.isfinite(values)):
            at = int(np.nanargmin(values) if best == "lowest" else np.nanargmax(values))
            ax.plot([epochs[at]], [values[at]], "o", markersize=8,
                    color=_CLASS_COLOURS[1], markeredgecolor="white",
                    markeredgewidth=2,
                    label=f"{best_label} (epoch {epochs[at]})")
        ax.legend(frameon=False)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_training_curves(model, *, history=None, metric="accuracy",
                         figsize=None, ax=None):
    """Plot the loss of every epoch, and the accuracy if it was recorded.

    Parameters
    ----------
    model : fitted model
        A model with ``loss_history_``. When it was fitted with
        ``validation_data``, ``val_loss_history_`` is drawn as a second,
        dashed line and its lowest point is marked.
    history : AccuracyHistory, optional
        The callback the model was fitted with. Adds a second panel with
        the accuracy per epoch on the training data and, when the callback
        has validation data, on the validation data, with its highest
        point marked.
    metric : {'accuracy', 'balanced_accuracy'}, default='accuracy'
        Which of the two recorded scores the second panel shows.
    figsize : tuple, optional
    ax : matplotlib.axes.Axes, optional
        Axes for the loss. Not allowed together with ``history``, which
        needs two panels.

    Returns
    -------
    fig : matplotlib.figure.Figure

    Notes
    -----
    The curves are offset by one update: the training loss of an epoch is
    measured before (full batch) or during (mini-batches) the update of
    that epoch; the validation loss and both accuracies after it.

    When several epochs share the lowest validation loss or the highest
    validation accuracy, the first of them is marked.
    """
    losses = getattr(model, "loss_history_", None)
    if losses is None or np.size(losses) == 0:
        raise ValueError(
            f"{type(model).__name__} has no loss history (loss_history_). "
            "Call .fit() first.")
    losses = np.asarray(losses, dtype=float).ravel()
    validation = getattr(model, "val_loss_history_", None)
    if validation is not None:
        validation = np.asarray(validation, dtype=float).ravel()
        validation = (np.arange(1, len(validation) + 1), validation)

    if history is None:
        fig, loss_ax = _get_ax(ax, figsize or (7, 4))
    else:
        if metric not in ("accuracy", "balanced_accuracy"):
            raise ValueError(
                f"metric must be 'accuracy' or 'balanced_accuracy', got {metric!r}")
        if ax is not None:
            raise ValueError("ax cannot be combined with history: two panels are drawn")
        fig, (loss_ax, score_ax) = plt.subplots(1, 2, figsize=figsize or (12, 4))

    _curve_panel(loss_ax, (np.arange(1, len(losses) + 1), losses), validation,
                 "Loss", "lowest", "Lowest validation loss")
    if history is not None:
        epochs = history.epochs_
        held_out = getattr(history, "val_" + metric + "_")
        name = "Accuracy" if metric == "accuracy" else "Balanced accuracy"
        _curve_panel(score_ax, (epochs, getattr(history, metric + "_")),
                     (epochs, held_out) if len(held_out) else None,
                     name, "highest", f"Highest validation {name.lower()}")
        fig.tight_layout()
    return fig


def _relevance_vector(model):
    """Relevance of every feature of a fitted model, as a 1-D float array."""
    if getattr(model, "relevances_", None) is not None:
        relevance = np.asarray(model.relevances_, dtype=float)
        if relevance.ndim != 1:
            raise ValueError(
                "plot_relevances shows one relevance per feature; this model "
                f"learns an array of shape {relevance.shape}. Plot one row of "
                "it directly.")
        return relevance
    try:
        matrix = getattr(model, "lambda_matrix", None)
    except ValueError as error:
        raise ValueError("Model is not fitted. Call .fit() first.") from error
    if matrix is None:
        raise ValueError(
            f"{type(model).__name__} has no feature relevances (neither "
            "relevances_ nor lambda_matrix).")
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(
            "plot_relevances shows one relevance per feature; this model "
            "learns one matrix per prototype or class. Use the diagonal of "
            "model.lambda_matrix[k] directly.")
    return np.diag(matrix).copy()


def plot_relevances(model, *, feature_names=None, sort=True, normalize=True,
                    top=None, figsize=None, ax=None):
    """Plot the relevance of every feature as bars, the largest on top.

    For a model with a relevance matrix (GMLVQ and its variants) the bars
    are the diagonal of ``lambda_matrix``; for a model with a relevance
    vector (GRLVQ and its variants, IRMA) they are ``relevances_``.

    Parameters
    ----------
    model : fitted model
    feature_names : sequence of str, optional
        One name per feature. By default ``F0``, ``F1``, ...
    sort : bool, default=True
        If True, order the bars by relevance; if False, keep the order of
        the features.
    normalize : bool, default=True
        If True, divide by the sum, so the bars are shares that add up
        to 1 over all features (also when ``top`` hides some).
    top : int, optional
        Show only the ``top`` most relevant features.
    figsize : tuple, optional
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure

    Notes
    -----
    The diagonal of a relevance matrix leaves out the off-diagonal entries,
    which describe how pairs of features act together;
    :func:`plot_relevance_matrix` shows the whole matrix. Relevances
    compare features only when the features are on the same scale, so
    standardise the data before training.
    """
    relevance = _relevance_vector(model)
    d = len(relevance)
    if feature_names is None:
        names = [f"F{i}" for i in range(d)]
    else:
        names = [str(name) for name in feature_names]
        if len(names) != d:
            raise ValueError(f"feature_names must have {d} entries, got {len(names)}")
    if normalize:
        total = relevance.sum()
        if not total > 0:
            raise ValueError("The relevances sum to zero and cannot be normalised.")
        relevance = relevance / total
    if top is not None and not 1 <= int(top) <= d:
        raise ValueError(f"top must be between 1 and {d}, got {top!r}")

    ranked = np.argsort(-relevance, kind="stable")
    shown = ranked if top is None else ranked[:int(top)]
    if not sort:
        shown = np.sort(shown)

    fig, ax = _get_ax(ax, figsize or (7, max(2.5, 0.32 * len(shown) + 1.2)))
    rows = np.arange(len(shown))
    ax.barh(rows, relevance[shown], height=0.7, color=_CLASS_COLOURS[0])
    ax.set_yticks(rows)
    ax.set_yticklabels([names[i] for i in shown])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Share of the total relevance" if normalize else "Relevance")
    if top is not None and int(top) < d:
        ax.set_title(f"The {int(top)} most relevant of {d} features", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    return fig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_ax(ax, figsize):
    """Return (fig, ax) — create a new figure if ax is None."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _check_som(model):
    """Verify model is a fitted SOM."""
    if not hasattr(model, "prototypes_") or model.prototypes_ is None:
        raise ValueError("Model is not fitted. Call .fit() first.")
    if not hasattr(model, "grid_height"):
        raise ValueError("Model does not appear to be a SOM (no grid_height).")


def _check_supervised(model):
    """Verify model is a fitted supervised prototype model."""
    if not hasattr(model, "prototypes_") or model.prototypes_ is None:
        raise ValueError("Model is not fitted. Call .fit() first.")
    if not hasattr(model, "prototype_labels_") or model.prototype_labels_ is None:
        raise ValueError("Model does not have prototype_labels_.")


def _check_fitted(model):
    """Verify model is fitted."""
    if not hasattr(model, "prototypes_") or model.prototypes_ is None:
        raise ValueError("Model is not fitted. Call .fit() first.")


def squared_euclidean_distance_matrix_np(X, Y):
    """Numpy version of squared euclidean distance for visualization."""
    XX = np.sum(X ** 2, axis=1, keepdims=True)
    YY = np.sum(Y ** 2, axis=1, keepdims=True)
    return XX + YY.T - 2 * X @ Y.T
