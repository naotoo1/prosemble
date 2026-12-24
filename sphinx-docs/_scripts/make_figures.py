"""Draw the figures of the documentation.

Each figure is drawn twice, for the light and the dark theme, into
``sphinx-docs/_static/figures``. Run from the repository root:

    python sphinx-docs/_scripts/make_figures.py [name ...]

The figures are committed, so the documentation build does not train any
model. Numbers quoted in the tutorials are printed by this script.
"""
import pathlib
import sys
import warnings

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, to_rgb  # noqa: E402

warnings.filterwarnings('ignore')
OUT = pathlib.Path(__file__).resolve().parents[1] / '_static' / 'figures'

THEMES = {
    'light': dict(fg='#1e293b', muted='#64748b', grid='#e2e8f0', bg='#ffffff',
                  classes=['#4f46e5', '#0d9488', '#d97706', '#e11d48']),
    'dark': dict(fg='#e2e8f0', muted='#94a3b8', grid='#334155', bg='#14181e',
                 classes=['#818cf8', '#2dd4bf', '#fbbf24', '#fb7185']),
}


def _style(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        'figure.facecolor': 'none', 'axes.facecolor': 'none', 'savefig.transparent': True,
        'text.color': t['fg'], 'axes.labelcolor': t['fg'], 'axes.edgecolor': t['muted'],
        'xtick.color': t['muted'], 'ytick.color': t['muted'], 'axes.titleweight': 'bold',
        'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10.5,
        'axes.titlesize': 11.5, 'legend.frameon': False, 'axes.grid': False,
    })
    return t


def _save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}-{theme}.png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    print('  wrote', f'{name}-{theme}.png')


def _shade(ax, model, X, t, n=300, pad=0.6):
    """Colour each point of a grid by the predicted class, light where unsure."""
    x0, y0 = np.asarray(X.min(0)) - pad
    x1, y1 = np.asarray(X.max(0)) + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    grid = jnp.asarray(np.c_[gx.ravel(), gy.ravel()], dtype=jnp.float32)
    proba = np.asarray(model.predict_proba(grid))
    k = proba.argmax(1)
    conf = (proba.max(1) - 1 / proba.shape[1]) / (1 - 1 / proba.shape[1])
    bg = np.array(to_rgb(t['bg']))
    colours = np.array([to_rgb(c) for c in t['classes']])[k]
    alpha = 0.07 + 0.30 * conf[:, None]
    img = (1 - alpha) * bg + alpha * colours
    ax.imshow(img.reshape(n, n, 3), extent=(x0, x1, y0, y1), origin='lower', aspect='auto')
    ax.contour(gx, gy, k.reshape(n, n), levels=np.arange(proba.shape[1]) + 0.5,
               colors=[t['muted']], linewidths=0.8, alpha=0.7)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


# ----------------------------------------------------------------------- hero
def hero():
    from prosemble.datasets import load_moons_jax
    from prosemble.models import GLVQ

    data = load_moons_jax(n_samples=300, noise=0.15, random_state=0)
    X, y = data.input_data, data.labels
    model = GLVQ(n_prototypes_per_class=4, max_iter=300, lr=0.05, random_seed=0)
    model.fit(X, y)
    acc = float(jnp.mean(model.predict(X) == y))
    print(f'  hero: training accuracy {acc:.3f}')
    for theme in THEMES:
        t = _style(theme)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        _shade(ax, model, X, t)
        cmap = ListedColormap(t['classes'][:2])
        ax.scatter(X[:, 0], X[:, 1], c=np.asarray(y), cmap=cmap, s=14, alpha=0.8, linewidths=0)
        P, L = np.asarray(model.prototypes_), np.asarray(model.prototype_labels_)
        ax.scatter(P[:, 0], P[:, 1], c=[t['classes'][i] for i in L], s=190, marker='o',
                   edgecolors=t['fg'], linewidths=1.8, zorder=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        _save(fig, 'hero', theme)


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ----------------------------------------------- tutorial: interpretable classification
def wine():
    from sklearn.datasets import load_wine
    from prosemble.core.pipeline import StandardScaler
    from prosemble.core.utils import train_test_split_jax
    from prosemble.models import GLVQ, GMLVQ

    data = load_wine()
    X = jnp.asarray(data.data, dtype=jnp.float32)
    y = jnp.asarray(data.target)
    X_train, X_test, y_train, y_test = train_test_split_jax(X, y, test_size=0.3, random_seed=0)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    glvq = GLVQ(n_prototypes_per_class=1, max_iter=300, lr=0.05, random_seed=0).fit(X_train, y_train)
    model = GMLVQ(n_prototypes_per_class=1, max_iter=300, lr=0.01, random_seed=0).fit(X_train, y_train)
    print(f'  GLVQ test accuracy {float(jnp.mean(glvq.predict(X_test) == y_test)):.3f}')
    print(f'  GMLVQ test accuracy {float(jnp.mean(model.predict(X_test) == y_test)):.3f}')

    lam = np.asarray(model.lambda_matrix)
    relevance = np.diag(lam) / np.trace(lam)
    eigval, eigvec = np.linalg.eigh(lam)
    eigval, eigvec = eigval[::-1], eigvec[:, ::-1]
    print('  eigenvalues of Lambda (share):', np.round(eigval / eigval.sum(), 3)[:4])
    order = np.argsort(relevance)
    names = [n.replace('od280/od315_of_diluted_wines', 'OD280/OD315').replace('_', ' ') for n in data.feature_names]
    for i in order[::-1][:4]:
        print(f'  relevance {names[i]:20s} {relevance[i]:.3f}')

    proj = eigvec[:, :2] * np.sqrt(np.maximum(eigval[:2], 0))
    Z = np.asarray(jnp.concatenate([X_train, X_test])) @ proj
    labels = np.asarray(jnp.concatenate([y_train, y_test]))
    W = np.asarray(model.prototypes_) @ proj
    for theme in THEMES:
        t = _style(theme)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={'width_ratios': [1, 1.15]})
        a.barh(np.arange(len(order)), relevance[order], color=t['classes'][0], height=0.65)
        a.set_yticks(np.arange(len(order)), [names[i] for i in order])
        a.set_xlabel('relevance (diagonal of Λ, normalised)')
        a.set_title('Which features the distance uses')
        a.tick_params(axis='y', length=0)
        for k in range(3):
            pts = Z[labels == k]
            b.scatter(pts[:, 0], pts[:, 1], s=16, color=t['classes'][k], alpha=0.75, linewidths=0,
                      label=f'cultivar {k + 1}')
        b.scatter(W[:, 0], W[:, 1], s=200, c=[t['classes'][i] for i in np.asarray(model.prototype_labels_)],
                  edgecolors=t['fg'], linewidths=1.8, zorder=5)
        b.set_xlabel('first direction of Λ')
        b.set_ylabel('second direction of Λ')
        b.set_title('The data as the model sees it')
        b.legend(loc='best', fontsize=9, markerscale=1.4)
        fig.tight_layout(w_pad=3)
        _save(fig, 'tutorial-wine', theme)


# ------------------------------------------------------ tutorial: probabilities
def calibration():
    from sklearn.datasets import make_classification
    from prosemble.core.evaluation import expected_calibration_error, selective_accuracy
    from prosemble.core.pipeline import StandardScaler
    from prosemble.core.utils import train_test_split_jax
    from prosemble.models import DKLMRSLVQ

    X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, n_redundant=2,
                               n_classes=3, n_clusters_per_class=2, class_sep=1.0, random_state=0)
    X, y = jnp.asarray(X, dtype=jnp.float32), jnp.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split_jax(X, y, test_size=0.4, random_seed=0)
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    model = DKLMRSLVQ(n_prototypes_per_class=2, max_iter=200, lr=0.01, random_seed=0)
    model.fit(X_train, y_train)
    before = np.asarray(model.predict_proba(X_test))
    model.calibrate(X_train, y_train, cv=3)
    after = np.asarray(model.predict_proba(X_test))
    yt = np.asarray(y_test)

    def log_loss(p):
        return float(-np.mean(np.log(np.clip(p[np.arange(len(yt)), yt], 1e-12, 1))))

    print(f'  accuracy {float(np.mean(after.argmax(1) == yt)):.3f}, temperature {float(model.temperature_):.2f}')
    print(f'  mean confidence {before.max(1).mean():.3f} -> {after.max(1).mean():.3f}')
    print(f'  log-loss {log_loss(before):.3f} -> {log_loss(after):.3f}')
    print(f'  ECE {expected_calibration_error(before, y_test):.3f} -> {expected_calibration_error(after, y_test):.3f}')
    coverages = np.linspace(0.3, 1.0, 36)
    sel = [selective_accuracy(after, y_test, c) for c in coverages]
    for c in (1.0, 0.9, 0.8):
        print(f'  selective accuracy at {c:.0%}: {selective_accuracy(after, y_test, c):.3f}')

    def reliability(p, bins=10):
        conf, correct = p.max(1), p.argmax(1) == yt
        edges = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
        rows = [(conf[idx == b].mean(), correct[idx == b].mean(), (idx == b).sum())
                for b in range(bins) if (idx == b).sum() >= 5]
        return np.array(rows)

    for theme in THEMES:
        t = _style(theme)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.1))
        a.plot([0, 1], [0, 1], color=t['muted'], lw=1, ls='--', label='perfect calibration')
        for p, name, colour in [(before, 'fitted', t['classes'][3]), (after, 'calibrated', t['classes'][0])]:
            r = reliability(p)
            a.plot(r[:, 0], r[:, 1], marker='o', color=colour, lw=2, label=name)
        a.set_xlim(0.4, 1.02)
        a.set_ylim(0.4, 1.02)
        a.set_xlabel('confidence (largest class probability)')
        a.set_ylabel('accuracy')
        a.set_title('Reliability on test data')
        a.legend(loc='upper left', fontsize=9)
        b.plot(coverages, sel, color=t['classes'][1], lw=2.2)
        b.axhline(sel[-1], color=t['muted'], lw=1, ls='--')
        b.text(0.99, sel[-1], '  no rejection', color=t['muted'], va='bottom', ha='left', fontsize=9)
        b.set_xlabel('fraction of samples kept (coverage)')
        b.set_ylabel('accuracy on the kept samples')
        b.set_title('Rejecting the least confident samples')
        b.invert_xaxis()
        fig.tight_layout(w_pad=3)
        _save(fig, 'tutorial-calibration', theme)


# --------------------------------------------------- tutorial: anomaly detection
def _ring_data():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1.5 * np.pi, 300)
    ring = np.c_[2 * np.cos(a), 2 * np.sin(a)] + rng.normal(0, 0.25, (300, 2))
    blob = rng.normal([3.2, -2.2], 0.35, (100, 2))
    normal = np.r_[ring, blob].astype(np.float32)
    test = rng.uniform(-4, 5, (400, 2)).astype(np.float32)
    far = np.min(np.linalg.norm(test[:, None] - normal[None], axis=2), 1) > 0.8
    return normal, test[far][:40]


def anomaly():
    from prosemble.models import OCDKRSLVQ

    normal, outliers = _ring_data()
    model = OCDKRSLVQ(n_prototypes=8, max_iter=300, lr=0.05, random_seed=0)
    model.fit(jnp.asarray(normal))
    accepted = float(np.mean(np.asarray(model.predict(jnp.asarray(normal))) == 0))
    flagged = float(np.mean(np.asarray(model.predict(jnp.asarray(outliers))) != 0))
    print(f'  normal samples accepted {accepted:.3f}; outliers flagged {flagged:.3f} ({len(outliers)})')

    n = 300
    x0, y0, x1, y1 = -4.2, -4.2, 5.2, 4.2
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    grid = jnp.asarray(np.c_[gx.ravel(), gy.ravel()], dtype=jnp.float32)
    score = np.asarray(model.decision_function(grid)).reshape(n, n)
    for theme in THEMES:
        t = _style(theme)
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        bg = np.array(to_rgb(t['bg']))
        c = np.array(to_rgb(t['classes'][1]))
        alpha = 0.06 + 0.36 * score[..., None]
        ax.imshow((1 - alpha) * bg + alpha * c, extent=(x0, x1, y0, y1), origin='lower', aspect='auto')
        ax.contour(gx, gy, score, levels=[0.5], colors=[t['classes'][1]], linewidths=1.8)
        ax.scatter(normal[:, 0], normal[:, 1], s=10, color=t['classes'][1], alpha=0.7, linewidths=0,
                   label='normal (training)')
        ax.scatter(outliers[:, 0], outliers[:, 1], s=38, marker='x', color=t['classes'][3], linewidths=1.8,
                   label='new outliers')
        P = np.asarray(model.prototypes_)[:8]
        ax.scatter(P[:, 0], P[:, 1], s=170, color=t['classes'][1], edgecolors=t['fg'], linewidths=1.8,
                   zorder=5, label='prototypes')
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        _bare(ax)
        ax.legend(loc='upper right', fontsize=9, facecolor=t['bg'], framealpha=0.85, frameon=True,
                  edgecolor=t['grid'])
        _save(fig, 'tutorial-anomaly', theme)


# ------------------------------------------------------------ tutorial: clustering
def clustering():
    from prosemble.models import FCM

    rng = np.random.default_rng(1)
    centres = np.array([[0, 0], [3.2, 0.6], [1.4, 2.9]])
    X = np.r_[[rng.normal(c, 0.65, (120, 2)) for c in centres]].reshape(-1, 2).astype(np.float32)
    model = FCM(n_clusters=3, fuzzifier=2.0, max_iter=200, random_seed=0).fit(jnp.asarray(X))
    U = np.asarray(model.predict_proba(jnp.asarray(X)))
    print(f'  share of samples with largest membership below 0.6: {np.mean(U.max(1) < 0.6):.3f}')
    n = 280
    x0, y0 = X.min(0) - 0.8
    x1, y1 = X.max(0) + 0.8
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    G = np.asarray(model.predict_proba(jnp.asarray(np.c_[gx.ravel(), gy.ravel()], dtype=jnp.float32)))
    for theme in THEMES:
        t = _style(theme)
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        cols = np.array([to_rgb(c) for c in t['classes'][:3]])
        bg = np.array(to_rgb(t['bg']))
        mix = G @ cols                                       # membership-weighted colour
        alpha = 0.10 + 0.40 * ((G.max(1) - 1 / 3) / (2 / 3))[:, None]
        ax.imshow(((1 - alpha) * bg + alpha * mix).reshape(n, n, 3), extent=(x0, x1, y0, y1),
                  origin='lower', aspect='auto')
        ax.scatter(X[:, 0], X[:, 1], s=12, c=U @ cols, linewidths=0, alpha=0.9)
        C = np.asarray(model.centroids_)
        ax.scatter(C[:, 0], C[:, 1], s=220, c=cols, edgecolors=t['fg'], linewidths=2, zorder=5)
        _bare(ax)
        _save(fig, 'tutorial-clustering', theme)


# -------------------------------------------------------------- tutorial: topology
def topology():
    from prosemble.models import GrowingNeuralGas, KohonenSOM

    rng = np.random.default_rng(2)
    t_ = rng.uniform(0.5, 3.6 * np.pi, 900)
    spiral = (np.c_[t_ * np.cos(t_), t_ * np.sin(t_)] / 4 + rng.normal(0, 0.12, (900, 2))).astype(np.float32)
    gng = GrowingNeuralGas(max_nodes=60, max_iter=60, random_seed=0).fit(jnp.asarray(spiral))
    square = rng.uniform(-1, 1, (900, 2)).astype(np.float32)
    som = KohonenSOM(grid_height=12, grid_width=12, max_iter=200, random_seed=0).fit(jnp.asarray(square))
    P = np.asarray(gng.prototypes_)
    E = np.asarray(gng.edges_)
    n_active = int(np.asarray(gng.n_active_)) if np.ndim(gng.n_active_) == 0 else len(P)
    print(f'  GNG nodes {n_active}, edges array {E.shape}')
    for theme in THEMES:
        t = _style(theme)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.8))
        a.scatter(spiral[:, 0], spiral[:, 1], s=6, color=t['muted'], alpha=0.45, linewidths=0)
        if E.ndim == 2 and E.shape[0] == E.shape[1]:
            pairs = np.argwhere(np.triu(E >= 0, 1))     # -1: no edge
        else:
            pairs = E.astype(int)
        for i, j in pairs:
            if i < n_active and j < n_active:
                a.plot(P[[i, j], 0], P[[i, j], 1], color=t['classes'][0], lw=1.4)
        a.scatter(P[:n_active, 0], P[:n_active, 1], s=34, color=t['classes'][0], edgecolors=t['fg'],
                  linewidths=0.8, zorder=5)
        a.set_title('Growing Neural Gas')
        a.set_aspect('equal')
        _bare(a)
        W = np.asarray(som.prototypes_).reshape(12, 12, 2)
        b.scatter(square[:, 0], square[:, 1], s=6, color=t['muted'], alpha=0.45, linewidths=0)
        for r in range(12):
            b.plot(W[r, :, 0], W[r, :, 1], color=t['classes'][1], lw=1.2)
            b.plot(W[:, r, 0], W[:, r, 1], color=t['classes'][1], lw=1.2)
        b.scatter(W[..., 0].ravel(), W[..., 1].ravel(), s=14, color=t['classes'][1], zorder=5)
        b.set_title('Self-organizing map (12 × 12)')
        b.set_aspect('equal')
        _bare(b)
        fig.tight_layout(w_pad=2)
        _save(fig, 'tutorial-topology', theme)


# ------------------------------------------------------------ tutorial: time series
def timeseries():
    import importlib.util
    from prosemble.models import SoftDTWRSLVQ

    run_py = pathlib.Path(__file__).resolve().parents[2] / 'benchmarks' / 'time_series' / 'run.py'
    spec = importlib.util.spec_from_file_location('ucr_benchmark', run_py)
    ucr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ucr)
    X_train, y_train, X_test, y_test = ucr.load('Trace')

    model = SoftDTWRSLVQ(gamma=1.0, n_prototypes_per_class=1, max_iter=150, lr=0.05,
                         batch_size=64, random_seed=0)
    model.fit(X_train, y_train)
    acc = float(np.mean(np.asarray(model.predict(X_test)) == y_test))
    print(f'  Trace: {len(X_train)} training series of length {X_train.shape[1]}; test accuracy {acc:.3f}')
    P, L = np.asarray(model.prototypes_), np.asarray(model.prototype_labels_)
    for theme in THEMES:
        t = _style(theme)
        fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), sharey=True)
        for k, ax in enumerate(axes):
            series = X_train[y_train == k]
            for s in series[:25]:
                ax.plot(s, color=t['muted'], lw=0.6, alpha=0.35)
            ax.plot(series.mean(0), color=t['fg'], lw=1.4, ls='--', label='Euclidean mean')
            ax.plot(P[L == k][0], color=t['classes'][k], lw=2.6, label='soft-DTW prototype')
            ax.set_title(f'class {k + 1}')
            ax.set_xticks([])
            if k:
                ax.spines['left'].set_visible(False)
                ax.tick_params(axis='y', length=0)
        axes[0].legend(loc='upper left', fontsize=8.5)
        fig.tight_layout(w_pad=1)
        _save(fig, 'tutorial-timeseries', theme)


# ------------------------------------------------ tutorial: covariance matrices
def covariance_trials(n_per_class, seed, channels=6, length=200):
    """Covariance matrices of simulated multichannel recordings, 3 classes.

    Six hidden sources are mixed into six channels by a fixed matrix. In
    class k, source k has about e^1.2 = 3.3 times more power. Every
    recording also has a random overall gain, as real recordings do.
    """
    mixing = np.random.default_rng(0).normal(size=(channels, channels))
    log_power = np.zeros((3, channels))
    log_power[[0, 1, 2], [0, 1, 2]] = 1.2
    rng = np.random.default_rng(seed)
    covs, labels = [], []
    for k in range(3):
        for _ in range(n_per_class):
            power = np.exp(log_power[k] + rng.normal(0, 0.4, channels) + rng.normal(0, 0.8))
            sources = rng.normal(size=(channels, length)) * np.sqrt(power)[:, None]
            x = mixing @ sources + 0.1 * rng.normal(size=(channels, length))
            covs.append(x @ x.T / length)
            labels.append(k)
    return np.array(covs, dtype=np.float32), np.array(labels, dtype=np.int32)


def _logm(P):
    w, V = np.linalg.eigh(P)
    return (V * np.log(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def _plain_log_ticks(ax):
    """Log axes labelled with plain numbers (1, 10, 100 or 30, 40, 60)."""
    for axis in (ax.xaxis, ax.yaxis):
        lo, hi = (ax.get_xlim() if axis is ax.xaxis else ax.get_ylim())
        if hi / lo < 20:
            ticks = [v for v in (20, 30, 40, 60, 80, 100, 150) if lo <= v <= hi]
        else:
            ticks = [10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                     if lo <= 10.0 ** e <= hi]
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def covariance():
    import jax
    from prosemble.core.manifolds import SPD
    from prosemble.models import GLVQ, RiemannianRSLVQ

    def standardise(a, b):
        mu, sd = a.mean(0), a.std(0) + 1e-8
        return (a - mu) / sd, (b - mu) / sd

    def fit_glvq(train, test, y, seed):
        a, b = standardise(train.reshape(len(train), -1), test.reshape(len(test), -1))
        m = GLVQ(n_prototypes_per_class=1, max_iter=300, lr=0.05, random_seed=seed)
        return m.fit(jnp.asarray(a), jnp.asarray(y)), b

    def fit_riemannian(train, y, seed):
        m = RiemannianRSLVQ(manifold=SPD(6), n_prototypes_per_class=1, sigma='auto',
                            adapt_sigma=True, max_iter=300, lr=0.01, random_seed=seed)
        return m.fit(jnp.asarray(train.reshape(len(train), -1)), jnp.asarray(y))

    P_test, y_test = covariance_trials(200, seed=99)
    P_train, y_train = covariance_trials(40, seed=40000)
    glvq, b = fit_glvq(P_train, P_test, y_train, 0)
    riem = fit_riemannian(P_train, y_train, 0)
    acc_g = float(np.mean(np.asarray(glvq.predict(jnp.asarray(b))) == y_test))
    acc_r = float(np.mean(np.asarray(riem.predict(jnp.asarray(P_test.reshape(len(P_test), -1)))) == y_test))
    print(f'  40 recordings per class: GLVQ on raw matrices {acc_g:.3f}, RiemannianRSLVQ {acc_r:.3f}')

    D_glvq = ((b[:, None, :] - np.asarray(glvq.prototypes_)[None]) ** 2).sum(-1)
    W = jnp.asarray(np.asarray(riem.prototypes_).reshape(-1, 6, 6))
    pairwise = jax.jit(jax.vmap(jax.vmap(SPD(6).distance, in_axes=(None, 0)), in_axes=(0, None)))
    D_riem = np.asarray(pairwise(jnp.asarray(P_test), W)) ** 2

    sizes, seeds = [5, 10, 20, 40, 80], range(5)
    curve = {'raw': [], 'logm': [], 'riem': []}
    for n in sizes:
        rows = {k: [] for k in curve}
        for seed in seeds:
            P, y = covariance_trials(n, seed=1000 * n + seed)
            m, bt = fit_glvq(P, P_test, y, seed)
            rows['raw'].append(np.mean(np.asarray(m.predict(jnp.asarray(bt))) == y_test))
            m, bt = fit_glvq(_logm(P), _logm(P_test), y, seed)
            rows['logm'].append(np.mean(np.asarray(m.predict(jnp.asarray(bt))) == y_test))
            m = fit_riemannian(P, y, seed)
            assert np.isfinite(np.asarray(m.loss_history_)).all()
            rows['riem'].append(np.mean(np.asarray(m.predict(jnp.asarray(P_test.reshape(len(P_test), -1)))) == y_test))
        for k in curve:
            curve[k].append((np.mean(rows[k]), np.std(rows[k])))
        print(f'  n={n:2d}: ' + ', '.join(f'{k} {np.mean(v):.3f}±{np.std(v):.3f}' for k, v in rows.items()))

    def own_other(D, labels, proto_labels):
        own = D[np.arange(len(D)), np.searchsorted(proto_labels, labels)]
        other = np.where(proto_labels[None, :] == labels[:, None], np.inf, D).min(1)
        return own, other

    names = {'raw': 'GLVQ on the raw matrices', 'logm': 'GLVQ on the matrix logarithms',
             'riem': 'RiemannianRSLVQ on SPD(6)'}
    for theme in THEMES:
        t = _style(theme)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
        for ax, D, model, title in [(axes[0], D_glvq, glvq, 'Euclidean distance, raw matrices'),
                                    (axes[1], D_riem, riem, 'Riemannian distance')]:
            own, other = own_other(D, y_test, np.asarray(model.prototype_labels_))
            for k in range(3):
                ax.scatter(other[y_test == k], own[y_test == k], s=9, alpha=0.7, linewidths=0,
                           color=t['classes'][k], label=f'class {k + 1}')
            lo, hi = min(own.min(), other.min()) * 0.8, max(own.max(), other.max()) * 1.25
            ax.plot([lo, hi], [lo, hi], color=t['muted'], ls='--', lw=1)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            _plain_log_ticks(ax)
            ax.set_xlabel('squared distance to the nearest other prototype')
            ax.set_ylabel('squared distance to own prototype')
            ax.set_title(title)
        axes[0].legend(loc='upper left', fontsize=9, markerscale=1.5)
        fig.tight_layout(w_pad=3)
        _save(fig, 'tutorial-spd-distances', theme)

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for k, colour in [('raw', t['classes'][3]), ('logm', t['classes'][1]), ('riem', t['classes'][0])]:
            mean = np.array([m for m, _ in curve[k]])
            sd = np.array([s for _, s in curve[k]])
            ax.plot(sizes, mean, marker='o', lw=2, color=colour, label=names[k])
            ax.fill_between(sizes, mean - sd, mean + sd, color=colour, alpha=0.15, linewidth=0)
        ax.set_xscale('log')
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel('training recordings per class')
        ax.set_ylabel('test accuracy')
        ax.set_title('Accuracy against training-set size')
        ax.legend(loc='lower right', fontsize=9)
        _save(fig, 'tutorial-spd-curve', theme)


# ------------------------------------------------------ tutorial: subspaces
def subspace_sets(n_per_class, seed, dim=10, k=2, size=8, noise=0.8, spread=0.6):
    """Bases of sets of vectors drawn near class-specific k-dim subspaces of R^dim.

    The three class subspaces are perturbations of a common one. Each sample
    is a set of `size` noisy vectors from its class subspace; its basis is
    the leading left singular vectors of the set, so it comes in an
    arbitrary rotation and sign, as in practice.
    """
    rng0 = np.random.default_rng(0)
    common = np.linalg.qr(rng0.normal(size=(dim, k)))[0]
    classes = [np.linalg.qr(common + spread * rng0.normal(size=(dim, k)))[0] for _ in range(3)]
    rng = np.random.default_rng(seed)
    bases, labels = [], []
    for c, U in enumerate(classes):
        for _ in range(n_per_class):
            V = U @ rng.normal(size=(k, size)) + noise * rng.normal(size=(dim, size))
            bases.append(np.linalg.svd(V, full_matrices=False)[0][:, :k])
            labels.append(c)
    return np.array(bases, dtype=np.float32), np.array(labels, dtype=np.int32)


def _style_3d(ax, t):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis.line.set_color(t['grid'])
        axis.set_ticklabels([])
        axis._axinfo['grid']['color'] = t['grid']
    ax.set_box_aspect((1, 1, 1))


def subspaces():
    from prosemble.core.manifolds import Grassmannian
    from prosemble.models import GLVQ, RiemannianSRNG

    def standardise(a, b):
        mu, sd = a.mean(0), a.std(0) + 1e-8
        return (a - mu) / sd, (b - mu) / sd

    def glvq(a, b, y, seed):
        a, b = standardise(a, b)
        m = GLVQ(n_prototypes_per_class=1, max_iter=300, lr=0.05, random_seed=seed)
        return np.asarray(m.fit(jnp.asarray(a), jnp.asarray(y)).predict(jnp.asarray(b)))

    def proj(B):
        return np.einsum('nik,njk->nij', B, B).reshape(len(B), -1)

    B_test, y_test = subspace_sets(200, seed=99)
    sizes, seeds = [5, 10, 20, 40, 80], range(5)
    curve = {'basis': [], 'proj': [], 'riem': []}
    for n in sizes:
        rows = {k: [] for k in curve}
        for seed in seeds:
            B, y = subspace_sets(n, seed=1000 * n + seed)
            rows['basis'].append(np.mean(glvq(B.reshape(len(B), -1), B_test.reshape(len(B_test), -1), y, seed) == y_test))
            rows['proj'].append(np.mean(glvq(proj(B), proj(B_test), y, seed) == y_test))
            m = RiemannianSRNG(manifold=Grassmannian(10, 2), n_prototypes_per_class=1, max_iter=300,
                               lr=0.05, random_seed=seed).fit(jnp.asarray(B.reshape(len(B), -1)), jnp.asarray(y))
            assert np.isfinite(np.asarray(m.loss_history_)).all()
            rows['riem'].append(np.mean(np.asarray(m.predict(jnp.asarray(B_test.reshape(len(B_test), -1)))) == y_test))
        for k in curve:
            curve[k].append((np.mean(rows[k]), np.std(rows[k])))
        print(f'  n={n:2d}: ' + ', '.join(f'{k} {np.mean(v):.3f}±{np.std(v):.3f}' for k, v in rows.items()))

    names = {'basis': 'GLVQ on the bases', 'proj': 'GLVQ on the projections UUᵀ',
             'riem': 'RiemannianSRNG on Gr(10, 2)'}
    rng = np.random.default_rng(3)
    U = np.linalg.qr(rng.normal(size=(3, 2)))[0]
    angle = np.deg2rad(55)
    U2 = U @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    U2[:, 1] *= -1
    for theme in THEMES:
        t = _style(theme)
        fig = plt.figure(figsize=(11, 4.6))
        ax = fig.add_subplot(1, 2, 1, projection='3d')
        s_, t_ = np.meshgrid(np.linspace(-1.2, 1.2, 2), np.linspace(-1.2, 1.2, 2))
        plane = U[:, :1, None] * s_[None] + U[:, 1:, None] * t_[None]
        ax.plot_surface(plane[0], plane[1], plane[2], color=t['muted'], alpha=0.18, linewidth=0)
        for basis, colour, label in [(U, t['classes'][0], 'one basis'), (U2, t['classes'][2], 'another basis')]:
            for j in range(2):
                ax.quiver(0, 0, 0, *basis[:, j], color=colour, linewidth=2.4, arrow_length_ratio=0.12,
                          label=label if j == 0 else None)
        _style_3d(ax, t)
        ax.grid(False)
        ax.view_init(elev=22, azim=-58)
        ax.set_title('One plane, two bases')
        ax.legend(loc='upper left', fontsize=9)
        b = fig.add_subplot(1, 2, 2)
        for k, colour in [('basis', t['classes'][3]), ('proj', t['classes'][1]), ('riem', t['classes'][0])]:
            mean = np.array([m for m, _ in curve[k]])
            sd = np.array([s for _, s in curve[k]])
            b.plot(sizes, mean, marker='o', lw=2, color=colour, label=names[k])
            b.fill_between(sizes, mean - sd, mean + sd, color=colour, alpha=0.15, linewidth=0)
        b.axhline(1 / 3, color=t['muted'], lw=1, ls=':')
        b.text(80, 1 / 3, 'chance ', color=t['muted'], ha='right', va='bottom', fontsize=9)
        b.set_xscale('log')
        b.set_xticks(sizes, [str(v) for v in sizes])
        b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        b.set_xlabel('training sets per class')
        b.set_ylabel('test accuracy')
        b.set_title('Accuracy against training-set size')
        b.legend(loc='center right', fontsize=9)
        fig.tight_layout(w_pad=3)
        _save(fig, 'tutorial-subspaces', theme)


# ------------------------------------------------------ tutorial: rotations
def _rotation(w):
    """Rotation matrix exp([w]x) for an axis-angle vector w (Rodrigues)."""
    theta = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if theta < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(theta) / theta * K + (1 - np.cos(theta)) / theta ** 2 * K @ K


def _quaternion(R):
    """Unit quaternion (w, x, y, z) of a rotation, with the usual convention w >= 0."""
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def orientation_samples(n_per_class, seed, spread=0.5, angle=170):
    """Rotations scattered around three orientations: 170 degrees about x, y and z."""
    means = [_rotation(np.deg2rad(angle) * axis) for axis in np.eye(3)]
    rng = np.random.default_rng(seed)
    R, y = [], []
    for c, M in enumerate(means):
        for _ in range(n_per_class):
            R.append(M @ _rotation(spread * rng.normal(size=3)))
            y.append(c)
    return np.array(R, dtype=np.float32), np.array(y, dtype=np.int32)


def rotations():
    from prosemble.core.manifolds import SO
    from prosemble.models import GLVQ, RiemannianSRNG

    def standardise(a, b):
        mu, sd = a.mean(0), a.std(0) + 1e-8
        return (a - mu) / sd, (b - mu) / sd, mu, sd

    R_test, y_test = orientation_samples(200, seed=99)
    flat = lambda A: A.reshape(len(A), -1)
    quats = lambda A: np.array([_quaternion(r) for r in A])
    model = None
    for n in [10, 40]:
        acc = {'quaternions': [], 'matrices': [], 'SO(3)': []}
        orth_e, orth_r = [], []
        for seed in range(5):
            R, y = orientation_samples(n, seed=1000 * n + seed)
            for key, f in [('quaternions', quats), ('matrices', flat)]:
                a, b, mu, sd = standardise(f(R), f(R_test))
                m = GLVQ(n_prototypes_per_class=1, max_iter=300, lr=0.05, random_seed=seed)
                m.fit(jnp.asarray(a), jnp.asarray(y))
                acc[key].append(np.mean(np.asarray(m.predict(jnp.asarray(b))) == y_test))
                if key == 'matrices':
                    W = (np.asarray(m.prototypes_) * sd + mu).reshape(-1, 3, 3)
                    orth_e += [np.linalg.norm(w.T @ w - np.eye(3)) for w in W]
            m = RiemannianSRNG(manifold=SO(3), n_prototypes_per_class=1, max_iter=300, lr=0.05,
                               random_seed=seed).fit(jnp.asarray(flat(R)), jnp.asarray(y))
            acc['SO(3)'].append(np.mean(np.asarray(m.predict(jnp.asarray(flat(R_test)))) == y_test))
            orth_r += [np.linalg.norm(w.T @ w - np.eye(3)) for w in np.asarray(m.prototypes_).reshape(-1, 3, 3)]
            if n == 40 and seed == 0:
                model = m
        print(f'  n={n}: ' + ', '.join(f'{k} {np.mean(v):.3f}±{np.std(v):.3f}' for k, v in acc.items())
              + f'; |W^T W - I|: Euclidean {np.mean(orth_e):.2f} (max {np.max(orth_e):.2f}), Riemannian {np.max(orth_r):.1e}')

    v = np.ones(3) / np.sqrt(3)
    points = R_test @ v
    W = np.asarray(model.prototypes_).reshape(-1, 3, 3)
    q = quats(R_test)
    for theme in THEMES:
        t = _style(theme)
        fig = plt.figure(figsize=(11, 4.8))
        ax = fig.add_subplot(1, 2, 1, projection='3d')
        u, w_ = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
        ax.plot_wireframe(np.cos(u) * np.sin(w_), np.sin(u) * np.sin(w_), np.cos(w_), color=t['grid'],
                          linewidth=0.4, alpha=0.6)
        for k in range(3):
            pts = points[y_test == k]
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, color=t['classes'][k], alpha=0.75, depthshade=False)
        for k, Wk in enumerate(W):
            p = Wk @ v
            for j in range(3):
                ax.quiver(*p, *(0.35 * Wk[:, j]), color=t['fg'], linewidth=1.6, arrow_length_ratio=0.25)
            ax.scatter(*p, s=60, color=t['classes'][k], edgecolors=t['fg'], linewidths=1.2, depthshade=False)
        _style_3d(ax, t)
        ax.grid(False)
        ax.view_init(elev=18, azim=35)
        ax.set_title('Orientations and the learned prototypes')
        b = fig.add_subplot(1, 2, 2)
        for k in range(3):
            sel = y_test == k
            b.scatter(q[sel, 0], q[sel, k + 1], s=9, color=t['classes'][k], alpha=0.75, linewidths=0,
                      label=f'class {k + 1}: 170° about {"xyz"[k]}')
        b.axhline(0, color=t['grid'], lw=1)
        b.set_xlabel('scalar part w (kept ≥ 0)')
        b.set_ylabel('component along the rotation axis')
        b.set_title('Quaternions split each class in two')
        b.legend(loc='center right', fontsize=8.5)
        fig.tight_layout(w_pad=3)
        _save(fig, 'tutorial-rotations', theme)


# ---------------------------------------------------- tutorial: hyperbolic space
def tree_samples(per_node, seed, step=1.2, noise=1.0, branch=3, depth=4):
    """Points around the nodes of a tree embedded in the Poincare disk.

    Node of depth d sits at hyperbolic radius d * step, in the middle of its
    parent's angular sector. The class of a node is its subtree at depth 2
    (9 classes); nodes of depth 2 to 4 carry samples, drawn with hyperbolic
    spread `noise` around the node by the exponential map.
    """
    import jax
    from prosemble.core.manifolds import HyperbolicPoincare
    nodes = []

    def add(d, lo, hi, cls):
        theta, r = (lo + hi) / 2, np.tanh(d * step / 2)
        if d >= 2:
            nodes.append((np.array([r * np.cos(theta), r * np.sin(theta)]), cls))
        if d < depth:
            w = (hi - lo) / branch
            for i in range(branch):
                add(d + 1, lo + i * w, lo + (i + 1) * w, cls if d >= 2 else cls * branch + i)

    for c in range(branch):
        add(1, c * 2 * np.pi / branch, (c + 1) * 2 * np.pi / branch, c)
    exp = jax.jit(HyperbolicPoincare(2).exp_map)
    rng = np.random.default_rng(seed)
    X, y = [], []
    for point, cls in nodes:
        lam = 2 / (1 - point @ point)
        for _ in range(per_node):
            v = noise * rng.normal(size=2) / lam
            X.append(np.asarray(exp(jnp.asarray(point, dtype=jnp.float32), jnp.asarray(v, dtype=jnp.float32))))
            y.append(cls)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def hyperbolic():
    from prosemble.core.manifolds import HyperbolicPoincare
    from prosemble.models import GLVQ, RiemannianSRNG

    X_test, y_test = tree_samples(20, seed=99)
    acc = {'GLVQ': [], 'RiemannianSRNG': []}
    for seed in range(5):
        X, y = tree_samples(6, seed=6000 + seed)
        g = GLVQ(n_prototypes_per_class=1, max_iter=300, lr=0.05, random_seed=seed).fit(jnp.asarray(X), jnp.asarray(y))
        h = RiemannianSRNG(manifold=HyperbolicPoincare(2), n_prototypes_per_class=1, max_iter=300, lr=0.05,
                           random_seed=seed).fit(jnp.asarray(X), jnp.asarray(y))
        acc['GLVQ'].append(np.mean(np.asarray(g.predict(jnp.asarray(X_test))) == y_test))
        acc['RiemannianSRNG'].append(np.mean(np.asarray(h.predict(jnp.asarray(X_test))) == y_test))
        if seed == 0:
            models = {'GLVQ': g, 'RiemannianSRNG': h}
    print('  ' + ', '.join(f'{k} {np.mean(v):.3f}±{np.std(v):.3f}' for k, v in acc.items()))

    n = 400
    g1 = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(g1, g1)
    inside = gx ** 2 + gy ** 2 < 0.995 ** 2
    grid = jnp.asarray(np.c_[gx[inside], gy[inside]], dtype=jnp.float32)
    palette_light = ['#4f46e5', '#0d9488', '#d97706', '#e11d48', '#7c3aed', '#0891b2', '#65a30d', '#db2777', '#ea580c']
    palette_dark = ['#818cf8', '#2dd4bf', '#fbbf24', '#fb7185', '#a78bfa', '#22d3ee', '#a3e635', '#f472b6', '#fb923c']
    for theme in THEMES:
        t = _style(theme)
        pal = palette_light if theme == 'light' else palette_dark
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
        for ax, (name, model) in zip(axes, models.items()):
            labels = np.full(gx.shape, -1)
            labels[inside] = np.asarray(model.predict(grid))
            bg = np.array(to_rgb(t['bg']))
            img = np.zeros(gx.shape + (4,))
            for k in range(9):
                img[labels == k, :3] = 0.8 * bg + 0.2 * np.array(to_rgb(pal[k]))
                img[labels == k, 3] = 1.0
            ax.imshow(img, extent=(-1, 1, -1, 1), origin='lower')
            ax.contour(gx, gy, np.where(inside, labels, np.nan), levels=np.arange(9) + 0.5,
                       colors=[t['muted']], linewidths=0.7)
            for k in range(9):
                pts = X_test[y_test == k][::3]
                ax.scatter(pts[:, 0], pts[:, 1], s=4, color=pal[k], alpha=0.8, linewidths=0)
            P, L = np.asarray(model.prototypes_), np.asarray(model.prototype_labels_)
            ax.scatter(P[:, 0], P[:, 1], s=90, c=[pal[k] for k in L], edgecolors=t['fg'], linewidths=1.4, zorder=5)
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=t['muted'], lw=1.2))
            ax.set_xlim(-1.03, 1.03)
            ax.set_ylim(-1.03, 1.03)
            ax.set_aspect('equal')
            _bare(ax)
            ax.set_title(f'{name}, test accuracy {np.mean(acc[name]):.3f}')
        fig.tight_layout(w_pad=2)
        _save(fig, 'tutorial-hyperbolic', theme)


# ------------------------------------------------------------ user guide: IRMA
def irma():
    from sklearn.datasets import load_breast_cancer
    from prosemble.core import plot_irma_directions
    from prosemble.core.pipeline import StandardScaler
    from prosemble.models import IRMA

    data = load_breast_cancer()
    X = StandardScaler().fit_transform(jnp.asarray(data.data, dtype=jnp.float32))
    model = IRMA(max_rounds=4).fit(X, data.target)
    print('  accuracy of the rounds', np.round(np.asarray(model.round_accuracies_), 3))
    for theme, colours in (('light', ['#4f46e5', '#d97706']), ('dark', ['#818cf8', '#d28e05'])):
        _style(theme)
        fig = plot_irma_directions(model, X, data.target, feature_names=data.feature_names,
                                   class_names=data.target_names, n_features=12, colours=colours)
        _save(fig, 'irma-directions', theme)


# ------------------------------- tutorial: features a single model leaves out
def directions():
    from sklearn.datasets import load_wine
    from prosemble.core import plot_irma_directions
    from prosemble.core.pipeline import StandardScaler
    from prosemble.models import IRMA

    data = load_wine()
    names = [n.replace('od280/od315_of_diluted_wines', 'OD280/OD315').replace('_', ' ')
             for n in data.feature_names]
    X = StandardScaler().fit_transform(jnp.asarray(data.data, dtype=jnp.float32))
    y = jnp.asarray(data.target)

    model = IRMA(max_rounds=6, random_seed=0).fit(X, y)
    accuracies = np.asarray(model.round_accuracies_)
    kept = np.asarray(model.round_relevances_).shape[0]
    print('  balanced accuracy of the rounds', np.round(accuracies, 3))
    print('  p-values of the rounds', ' '.join(f'{float(p):.2g}' for p in model.round_p_values_))
    print('  kept rounds', kept, '| directions', np.asarray(model.directions_).shape,
          '| weights', np.round(np.asarray(model.direction_weights_), 3))
    rounds = 100 * np.asarray(model.round_relevances_)
    spread = 100 * np.asarray(model.round_relevances_std_)
    for r in range(kept):
        top = np.argsort(-rounds[r])[:4]
        print(f'  round {r + 1}:', ', '.join(f'{names[i]} {rounds[r, i]:.1f} ± {spread[r, i]:.1f}' for i in top))
    combined = np.asarray(model.relevances_)
    combined = combined / combined.sum()
    one = rounds[0] / 100                     # round 1: a GMLVQ with nothing blocked
    first = model.round_model(1)
    lam = np.asarray(first.lambda_matrix)
    print('  round_model(1): largest difference between diag(Lambda)/trace and round_relevances_[0]',
          f'{np.abs(np.diag(lam) / np.trace(lam) - one).max():.2g};',
          f'training accuracy {float(jnp.mean(first.predict(X) == y)):.3f}')
    eig = np.sort(np.linalg.eigvalsh(lam))[::-1] / np.trace(lam)
    print('  round 1: eigenvalue shares of Lambda', np.round(eig[:4], 3))
    print('  features below 2 % in round 1:', ', '.join(
        f'{names[i]} {100 * one[i]:.1f} -> {100 * combined[i]:.1f}' for i in np.argsort(one) if one[i] < 0.02))
    for i in np.argsort(-combined):
        print(f'  all rounds {names[i]:20s} {100 * combined[i]:5.1f} %  (round 1 {100 * one[i]:5.1f} %, '
              f'largest in a round {rounds[:, i].max():5.1f} % in round {int(rounds[:, i].argmax()) + 1})')
    print(f'  combined balanced accuracy {float(model.combined_accuracy_):.3f}')
    print(f'  training accuracy of the IRMA classifier {float(jnp.mean(model.predict(X) == y)):.3f}')
    second = model.round_model(2)
    print(f'  round_model(2) training accuracy {float(jnp.mean(second.predict(X) == y)):.3f}')
    print('  transform', np.asarray(model.transform(X)).shape)
    # does a feature that round 1 ignores separate the cultivars on its own?
    from prosemble.core.model_selection import StratifiedKFold, cross_val_score
    from prosemble.models import GLVQ
    for i in np.argsort(one)[:4]:
        scores = np.asarray(cross_val_score(
            GLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01, random_seed=0), X[:, [int(i)]], y,
            cv=StratifiedKFold(5, random_seed=0), scoring='balanced_accuracy'))
        print(f'  GLVQ on {names[i]} alone: balanced accuracy {scores.mean():.3f} ± {scores.std(ddof=1):.3f} '
              f'over {len(scores)} folds (chance 0.333)')
    free = IRMA(max_rounds=X.shape[1], random_seed=0).fit(X, y)
    print('  without the limit: balanced accuracy of the rounds', np.round(np.asarray(free.round_accuracies_), 3))
    print('  without the limit: p-values', ' '.join(f'{float(p):.2g}' for p in free.round_p_values_))
    print('  without the limit: directions kept', np.asarray(free.directions_).shape[0],
          f'| combined balanced accuracy {float(free.combined_accuracy_):.3f}')

    order = np.argsort(combined)
    for theme in THEMES:
        t = _style(theme)
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        at = np.arange(len(order))
        ax.barh(at + 0.2, 100 * one[order], height=0.38, color=t['classes'][0], label='round 1: one GMLVQ')
        ax.barh(at - 0.2, 100 * combined[order], height=0.38, color=t['classes'][2],
                label=f'all {kept} rounds of IRMA')
        ax.set_yticks(at, [names[i] for i in order])
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('relevance (%)')
        ax.set_title('What one model uses, and what is there')
        ax.legend(loc='lower right', fontsize=9)
        fig.tight_layout()
        _save(fig, 'tutorial-directions', theme)
    for theme, colours in (('light', THEMES['light']['classes'][:3]), ('dark', THEMES['dark']['classes'][:3])):
        _style(theme)
        fig = plot_irma_directions(model, X, y, feature_names=names,
                                   class_names=['cultivar 1', 'cultivar 2', 'cultivar 3'],
                                   colours=colours)
        _save(fig, 'tutorial-directions-rounds', theme)


# ------------------------------------ tutorial: evaluating and comparing models
def _digits():
    from sklearn.datasets import load_digits
    from prosemble.core.utils import train_test_split_jax

    digits = load_digits()
    X = jnp.asarray(digits.data / 16.0, dtype=jnp.float32)      # pixels from 0 to 1
    y = jnp.asarray(digits.target)
    return (X, y) + tuple(train_test_split_jax(X, y, test_size=0.3, random_seed=0, stratify=y))


def evaluation():
    import tempfile
    from prosemble.core import AccuracyHistory, Study, plot_confusion_matrix, plot_training_curves
    from prosemble.core.evaluation import evaluate
    from prosemble.core.model_selection import RepeatedStratifiedKFold
    from prosemble.core.utils import train_test_split_jax
    from prosemble.models import GLVQ, GMLVQ

    X, y, X_train, X_test, y_train, y_test = _digits()
    X_fit, X_val, y_fit, y_val = train_test_split_jax(
        X_train, y_train, test_size=0.25, random_seed=0, stratify=y_train)
    print('  samples: fit', len(X_fit), 'validation', len(X_val), 'test', len(X_test))

    history = AccuracyHistory(X_fit, y_fit, validation_data=(X_val, y_val))
    model = GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01, random_seed=0,
                  callbacks=[history])
    model.fit(X_fit, y_fit, validation_data=(X_val, y_val))
    val = np.asarray(history.val_accuracy_)
    best = int(np.argmax(val))
    print(f'  epochs {model.n_iter_}; training accuracy at the end {history.accuracy_[-1]:.3f}, '
          f'validation {val[-1]:.3f}; highest validation {val[best]:.3f} at epoch {history.epochs_[best]}')
    for epoch in (1, 10, 25, 50, 100, 150):
        if epoch <= len(val):
            print(f'    epoch {epoch}: training {history.accuracy_[epoch - 1]:.3f}, validation {val[epoch - 1]:.3f}')

    train_acc, val_loss = np.asarray(history.accuracy_), np.asarray(model.val_loss_history_)
    print(f'  from epoch 50 on: training accuracy {train_acc[49:].min():.3f} to {train_acc[49:].max():.3f}, '
          f'validation {val[49:].min():.3f} to {val[49:].max():.3f}')
    low = int(np.argmin(val_loss))
    print(f'  validation loss: lowest {val_loss[low]:.4f} at epoch {low + 1}, last {val_loss[-1]:.4f}, '
          f'at epoch 50 {val_loss[49]:.4f}; largest rise between two epochs after epoch 50 '
          f'{np.diff(val_loss[49:]).max():.2g}')
    print('  omega', np.asarray(model.omega_).shape, '| prototypes', np.asarray(model.prototypes_).shape)
    result = evaluate(model, X_test, y_test)
    print('  ', result.summary())
    print('  test images per digit', np.asarray(result.matrix).sum(axis=1))
    print('  recall', np.round(np.asarray(result.recall), 3))
    print('  precision', np.round(np.asarray(result.precision), 3))
    counts = np.asarray(result.matrix)
    off = counts - np.diag(np.diag(counts))
    for flat in np.argsort(-off, axis=None)[:5]:
        i, j = np.unravel_index(flat, off.shape)
        print(f'  {off[i, j]} digits {i} predicted as {j} (of {counts[i].sum()})')
    print('  errors', int(off.sum()), 'of', int(counts.sum()))

    with tempfile.TemporaryDirectory() as folder:
        study = Study('digits', folder, datasets={'digits': (np.asarray(X), np.asarray(y))},
                      models={'glvq': GLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01),
                              'gmlvq': GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01)},
                      cv=RepeatedStratifiedKFold(5, 2, random_seed=0), seeds=[0])
        print('  study', study.run(max_runs=6))
        print('  study', study.run())
        print('  study', study.run())
        for score in ('accuracy', 'balanced_accuracy'):
            table = study.score_table(score)
            print(f'  {score}', table.models, np.round(np.asarray(table.table), 4))
        print('  compare', study.compare('digits', 'gmlvq', 'glvq', 'balanced_accuracy'))

    for theme in THEMES:
        _style(theme)
        fig = plot_training_curves(model, history=history)
        _save(fig, 'tutorial-evaluation-curves', theme)
        fig = plot_confusion_matrix(result, normalized=True)
        _save(fig, 'tutorial-evaluation', theme)


# ------------------------------------------- tutorial: a model you can hand on
def storage():
    import copy
    import os
    import tempfile
    from prosemble.core import compare_models, model_fingerprint, run_record
    from prosemble.core.distance import manhattan_distance_matrix
    from prosemble.models import GLVQ, GMLVQ

    X, y, X_train, X_test, y_train, y_test = _digits()
    model = GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01, random_seed=0).fit(X_train, y_train)
    reference = np.asarray(model.predict(X_test))
    accuracy = float(np.mean(reference == np.asarray(y_test)))
    print(f'  test accuracy {accuracy:.4f} on {len(X_test)} digits')
    record = run_record(model, X_train, y_train, extra={'test_accuracy': accuracy})
    print('  record entries', sorted(record), '| model fingerprint', model_fingerprint(model)[:12])

    sizes, changed, accuracies, moved = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'digits.npz')
        model.save(path)
        loaded = GMLVQ.load(path)
        same = compare_models(model, loaded, X_test)
        print(f'  loaded: identical {same.identical}, largest difference {same.max_difference}, '
              f'agreement {same.agreement}; saved with {loaded.saved_with_}')
        sizes['full'] = os.path.getsize(path)
        changed['full'], accuracies['full'] = 0, accuracy
        print(f'  epochs before {loaded.n_iter_}', end='')
        loaded.fit(X_train, y_train, resume=True)
        print(f', after fit(resume=True) {loaded.n_iter_}; test accuracy '
              f'{float(np.mean(np.asarray(loaded.predict(X_test)) == np.asarray(y_test))):.4f}')
        for dtype in ('float16', 'bfloat16', 'int8'):
            rounded = copy.deepcopy(model).quantize(dtype)
            predicted = np.asarray(rounded.predict(X_test))
            model.save(path, quantize=dtype)
            from_file = GMLVQ.load(path)
            assert np.array_equal(np.asarray(from_file.predict(X_test)), predicted)
            sizes[dtype] = os.path.getsize(path)
            changed[dtype] = int(np.sum(predicted != reference))
            accuracies[dtype] = float(np.mean(predicted == np.asarray(y_test)))
            far = compare_models(model, rounded, X_test)
            moved[dtype] = float(far.max_difference)
            print(f'  {dtype}: {sizes[dtype]} bytes, {changed[dtype]} of {len(reference)} predictions changed, '
                  f'accuracy {accuracies[dtype]:.4f}, largest parameter difference {far.max_difference:.2g}, '
                  f'dtype in memory {rounded.prototypes_.dtype}, quantized {from_file.is_quantized}')
        print('  full file', sizes['full'], 'bytes')

        city = GLVQ(n_prototypes_per_class=1, max_iter=100, lr=0.01, random_seed=0,
                    distance_fn=manhattan_distance_matrix).fit(X_train, y_train)
        city.save(path)
        back = GLVQ.load(path)
        print('  distance kept:', back.distance_fn is manhattan_distance_matrix,
              '| predictions equal:', bool(np.array_equal(np.asarray(back.predict(X_test)),
                                                           np.asarray(city.predict(X_test)))))

    order = ['full', 'float16', 'bfloat16', 'int8']
    for theme in THEMES:
        t = _style(theme)
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.4))
        a.bar(order, [sizes[k] / 1000 for k in order], color=t['classes'][0], width=0.6)
        for i, k in enumerate(order):
            a.text(i, sizes[k] / 1000, f'{sizes[k] / 1000:.1f}', ha='center', va='bottom', fontsize=9.5)
        a.set_ylabel('file size (kB)')
        a.set_title('What the file takes')
        formats = order[1:]
        b.bar(formats, [moved[k] for k in formats], color=t['classes'][0], width=0.6)
        for i, k in enumerate(formats):
            b.text(i, moved[k], f'{moved[k]:.4f}', ha='center', va='bottom', fontsize=9.5)
        b.set_ylabel('largest change of a parameter')
        b.set_ylim(0, 1.25 * max(moved.values()))
        b.set_xlabel('predictions changed on the %d test digits: %s'
                     % (len(reference), ', '.join(str(changed[k]) for k in formats)), labelpad=8)
        b.set_title('What the rounding changes')
        for ax in (a, b):
            ax.tick_params(axis='x', length=0)
        fig.tight_layout(w_pad=3)
        _save(fig, 'tutorial-storage', theme)


# ------------------------------------------------- tutorial: IRMA on time series
def _ucr(name):
    import importlib.util
    run_py = pathlib.Path(__file__).resolve().parents[2] / 'benchmarks' / 'time_series' / 'run.py'
    spec = importlib.util.spec_from_file_location('ucr_benchmark', run_py)
    ucr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ucr)
    return ucr.load(name)


def _kde(values, grid):
    """Gaussian kernel density with the normal-reference bandwidth of the values."""
    width = 1.06 * max(values.std(), 1e-3) * len(values) ** (-1 / 5)
    z = (grid[:, None] - values[None, :]) / width
    return np.exp(-0.5 * z ** 2).sum(1) / (len(values) * width * np.sqrt(2 * np.pi))


def irma_timeseries():
    from prosemble.core.pipeline import StandardScaler
    from prosemble.models import IRMA

    X_train, y_train, X_test, y_test = _ucr('Trace')
    X = np.vstack([X_train, X_test]); y = np.concatenate([y_train, y_test])
    K, T, n_seg = 4, X.shape[1], 25
    edges = np.linspace(0, T, n_seg + 1).astype(int)
    centres = (edges[:-1] + edges[1:] - 1) / 2
    segments = np.stack([X[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    scaler = StandardScaler().fit(jnp.asarray(segments, dtype=jnp.float32))
    Z = np.asarray(scaler.transform(jnp.asarray(segments, dtype=jnp.float32)))
    sd = segments.std(0)

    model = IRMA(max_rounds=n_seg, max_iter=1000).fit(jnp.asarray(Z), jnp.asarray(y))
    start = np.stack([Z[y == c].mean(0) for c in range(K)])     # every round starts from the class means
    acc = np.asarray(model.round_accuracies_); pv = np.asarray(model.round_p_values_)
    V = np.asarray(model.directions_); P = np.asarray(model.round_prototypes_)
    R = np.asarray(model.round_relevances_); Rs = np.asarray(model.round_relevances_std_)
    L = np.asarray(model.prototype_labels_); comb = float(model.combined_accuracy_)
    span = lambda i: f'{edges[i]}–{edges[i + 1] - 1}'
    print(f'  Trace: {len(X)} series; rounds {len(acc)}; accuracies {np.round(acc, 3)}; largest p {pv.max():.2g}; combined {comb:.3f}')
    print('  directions orthogonal:', np.allclose(V @ V.T, np.eye(len(V)), atol=1e-5))
    between = np.mean([np.linalg.norm(P[0][i] - P[0][j]) for i in range(len(L)) for j in range(len(L)) if L[i] != L[j]])
    for k in range(1, 4):
        print(f'  prototypes, round {k + 1} against round 1: mean shift {np.linalg.norm(P[k] - P[0], axis=1).mean():.2f}; between classes {between:.2f}')

    SHOW = 4
    summaries = []
    for k in range(SHOW):
        v = V[k] * np.sign(V[k][np.argmax(np.abs(V[k]))])
        proj = Z @ v
        clear, partly = [], []
        for i in range(K):
            for j in range(i + 1, K):
                a, b = proj[y == i], proj[y == j]
                sep = abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
                (clear if sep >= 2 else partly if sep >= 1 else []).append(f'{i + 1}–{j + 1}')
        top = np.sort(np.argsort(R[k])[::-1][:3])
        summaries.append((clear, partly, top))
        print(f'  round {k + 1}: acc {acc[k]:.3f}, p {pv[k]:.2g}; top steps {[span(i) for i in top]} '
              f'({[round(100 * R[k][i] / R[k].sum()) for i in top]} %); clear {clear}; partly {partly}; '
              f'class positions {[round(float(proj[y == c].mean()), 2) for c in range(K)]}')
        if k == 0:
            for i in top:
                print(f'    steps {span(i)}: class means {[round(float(segments[y == c, i].mean()), 2) for c in range(K)]}')

    xt = [0, 69, 137, 206, 274]; barw = 0.85 * (edges[1] - edges[0])
    Om = np.asarray(model.round_omegas_)

    def leading_two(lam, first):
        """The two leading eigenvectors of lam and their shares, the first signed like ``first``."""
        values, vectors = np.linalg.eigh(lam)
        values, vectors = values[::-1], vectors[:, ::-1]
        U = vectors[:, :2].copy()
        U[:, 0] *= np.sign(U[:, 0] @ first) or 1.0
        U[:, 1] *= np.sign(U[np.argmax(np.abs(U[:, 1])), 1]) or 1.0
        return U, values[:2] / values.sum()

    def samples_view(ax, t, U, shares, protos, plabels, first_label):
        xy, pxy = Z @ U, protos @ U
        for c in range(K):
            ax.scatter(xy[y == c, 0], xy[y == c, 1], s=9, color=t['classes'][c], alpha=0.65, lw=0)
        for c in range(K):
            ax.scatter(pxy[plabels == c, 0], pxy[plabels == c, 1], s=60, marker='D', color=t['classes'][c],
                       edgecolors=t['fg'], linewidths=1.1, zorder=3)
        ax.set_xlabel(f'position along eigenvector 1 = {first_label} ({100 * shares[0]:.0f} %)', fontsize=8.5)
        ax.set_ylabel(f'position along eigenvector 2 ({100 * shares[1]:.0f} %)', fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.set_title('samples and prototypes (diamonds)', fontsize=10)

    for k in range(SHOW):
        U, _ = leading_two(Om[k] @ Om[k].T, V[k])
        print(f'  round {k + 1}: |cos| between its direction and eigenvector 1 of its matrix: {abs(U[:, 0] @ V[k]):.4f}')
    for theme in THEMES:
        t = _style(theme)
        fig = plt.figure(figsize=(23, 5.6 * (SHOW + 1) + 3.4))
        subs = fig.subfigures(SHOW + 2, 1, hspace=0.02, height_ratios=[5.6] * (SHOW + 1) + [3.4])
        fig.legend(handles=[
            plt.Line2D([], [], color=t['muted'], lw=1, alpha=0.5, label='series of the class'),
            plt.Line2D([], [], color=t['fg'], lw=2.2, ls=(0, (1, 1.6)), label='start of the prototype: the class mean, the same in every round'),
            plt.Line2D([], [], color=t['fg'], lw=2.2, ls=(0, (4, 2.5)), label='prototype after training: of this round, or of the combined classifier (in the colour of its class)')],
            title='Prototype panels', title_fontsize=11.5, loc='lower center', bbox_to_anchor=(0.5, 1.0),
            ncol=3, fontsize=11, handlelength=3.5)
        for k in range(SHOW):
            sf = subs[k]
            gs = sf.add_gridspec(3, K + 3, width_ratios=[2.6] * K + [2.6, 2.6, 1.6],
                                 height_ratios=[1.2, 1.2, 1.1], hspace=0.5, wspace=0.14)
            v = V[k] * np.sign(V[k][np.argmax(np.abs(V[k]))])
            seen = (Z @ v)[:, None] * v[None, :] * sd           # the series as the round sees them
            seen_p = (P[k] @ v)[:, None] * v[None, :] * sd      # the prototypes, the same way
            lim = 1.1 * np.abs(seen).max()
            plim = (Z.min() * 1.05, Z.max() * 1.05)
            for c in range(K):
                ax = sf.add_subplot(gs[0, c])
                for q in seen[y == c][:25]:
                    ax.plot(centres, q, color=t['classes'][c], lw=0.7, alpha=0.45)
                ax.axhline(0, color=t['muted'], lw=0.6)
                ax.set_xticks([]); ax.set_xlim(0, T - 1); ax.set_ylim(-lim, lim)
                ax.set_title(f'class {c + 1}: series as this round sees them', fontsize=9.5)
                ax = sf.add_subplot(gs[1, c])
                for q in Z[y == c][:25]:
                    ax.plot(centres, q, color=t['muted'], lw=0.5, alpha=0.25)
                ax.plot(centres, start[c], color=t['fg'], lw=2.2, ls=(0, (1, 1.6)))
                ax.plot(centres, P[k][L == c][0], color=t['classes'][c], lw=2.2, ls=(0, (4, 2.5)))
                ax.set_xticks([]); ax.set_xlim(0, T - 1); ax.set_ylim(*plim)
                ax.set_title(f'class {c + 1}: its prototype', fontsize=9.5)
                if c:
                    for a in sf.axes[-2:]:
                        a.set_yticks([]); a.spines['left'].set_visible(False)
            ax = sf.add_subplot(gs[0:2, K])
            proj = Z @ v; grid = np.linspace(proj.min() - 0.3, proj.max() + 0.3, 600); top = 0
            for c in range(K):
                d = _kde(proj[y == c], grid); top = max(top, d.max())
                ax.fill_between(grid, d, color=t['classes'][c], alpha=0.25, lw=0)
                ax.plot(grid, d, color=t['classes'][c], lw=1.6)
            pp = P[k] @ v
            for c in range(K):
                ax.plot(pp[L == c], np.full(np.sum(L == c), -0.07 * top), '|', ms=10, mew=2.2,
                        color=t['classes'][c], clip_on=False)
            ax.set_ylim(-0.12 * top, 1.05 * top); ax.set_yticks([]); ax.spines['left'].set_visible(False)
            ax.set_xlabel('position along the direction', fontsize=8.5)
            ax.set_title('classes along the direction (ticks: prototypes)', fontsize=10)
            U, shares = leading_two(Om[k] @ Om[k].T, v)
            samples_view(sf.add_subplot(gs[0:2, K + 1]), t, U, shares, P[k], L, 'the direction')
            ax = sf.add_subplot(gs[0:2, K + 2])
            ax.axvline(1 / K, color=t['muted'], lw=0.8, ls=':')
            ax.hlines(0.42, 1 / K, acc[k], color=t['muted'], lw=1.4)
            ax.plot([acc[k]], [0.42], 'o', ms=8, color=t['fg'])
            ax.text(acc[k], 0.58, f'{acc[k]:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            ax.text(1 / K + 0.02, 0.1, 'p < 10⁻⁶' if pv[k] < 1e-6 else f'p = {pv[k]:.1g}', fontsize=8.5, color=t['muted'])
            ax.set_xlim(0.18, 1.04); ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines['left'].set_visible(False)
            ax.set_xticks([1 / K, 1.0]); ax.set_xticklabels(['chance', '1']); ax.set_title('balanced accuracy', fontsize=10)
            ax = sf.add_subplot(gs[2, 0:2])
            share, spread = 100 * R[k] / R[k].sum(), 100 * Rs[k] / R[k].sum()
            ax.bar(centres, share, width=barw, color=t['fg'], lw=0)
            ax.errorbar(centres, share, yerr=spread, fmt='none', ecolor=t['muted'], lw=0.9)
            ax.set_xlim(0, T - 1); ax.set_xticks(xt); ax.set_xlabel('time step', fontsize=9)
            ax.set_ylim(0, max(10, (share + spread).max() * 1.1))
            ax.set_title('relevance of each segment in this round (%)', fontsize=10)
            ax = sf.add_subplot(gs[2, 2:4])
            ax.bar(centres, v, width=barw, color=[t['fg'] if w > 0 else t['muted'] for w in v], lw=0)
            ax.axhline(0, color=t['muted'], lw=0.8)
            ax.set_xlim(0, T - 1); ax.set_xticks(xt); ax.set_ylim(-0.85, 0.85); ax.set_xlabel('time step', fontsize=9)
            ax.set_title('direction of this round: weight of each segment (black +, grey −)\n'
                         'position of a series = Σ weight × value;  blocked in the next rounds', fontsize=9.5)
            clear, partly, top3 = summaries[k]
            ax = sf.add_subplot(gs[2, 4:7]); ax.axis('off')
            plus, minus = int(np.argmax(v)), int(np.argmin(v))
            ax.text(0.0, 0.98, 'What this round found', fontsize=10.5, fontweight='bold', va='top', color=t['fg'])
            lines = [f'• class pairs told apart clearly: {", ".join(clear) or "none"}'
                     + (f'  (partly: {", ".join(partly)})' if partly else ''),
                     f'• compares steps {span(plus)} (+{v[plus]:.2f}) with {span(minus)} (−{abs(v[minus]):.2f})',
                     '• relies mostly on time steps ' + ', '.join(span(i) for i in top3),
                     f'• right {100 * acc[k]:.0f} % of the time on unseen series (balanced; chance {100 / K:.0f} %)']
            for n_, line in enumerate(lines):
                ax.text(0.0, 0.76 - 0.19 * n_, line, fontsize=9.5, va='top', color=t['fg'])
            blocked = ('nothing blocked' if k == 0 else 'direction of round 1 blocked' if k == 1
                       else f'directions of rounds 1–{k} blocked')
            sf.suptitle(f'Round {k + 1}  ·  {blocked}', x=0.01, ha='left', fontsize=11.5, fontweight='bold', color=t['fg'])
            sf.subplots_adjust(left=0.035, right=0.995, top=0.88, bottom=0.1)
        # ---- the combined classifier, drawn like a round
        sf = subs[SHOW]
        gs = sf.add_gridspec(3, K + 3, width_ratios=[2.6] * K + [2.6, 2.6, 1.6],
                             height_ratios=[1.2, 1.2, 1.1], hspace=0.5, wspace=0.14)
        wts = np.asarray(model.direction_weights_)
        flip = np.array([np.sign(w[np.argmax(np.abs(w))]) for w in V])    # the signs used in the round rows
        Lam = (V.T * wts) @ V                                               # the combined metric
        seen = (Z @ Lam) * sd                                               # the series as the combined metric weighs them
        PC = np.asarray(model.prototypes_); PL = np.asarray(model.prototype_labels_)
        lim = 1.1 * np.abs(seen).max(); plim = (Z.min() * 1.05, Z.max() * 1.05)
        for c in range(K):
            ax = sf.add_subplot(gs[0, c])
            for q in seen[y == c][:25]:
                ax.plot(centres, q, color=t['classes'][c], lw=0.7, alpha=0.45)
            ax.axhline(0, color=t['muted'], lw=0.6)
            ax.set_xticks([]); ax.set_xlim(0, T - 1); ax.set_ylim(-lim, lim)
            ax.set_title(f'class {c + 1}: series, combined view', fontsize=9.5)
            ax = sf.add_subplot(gs[1, c])
            for q in Z[y == c][:25]:
                ax.plot(centres, q, color=t['muted'], lw=0.5, alpha=0.25)
            for j in np.where(PL == c)[0]:
                ax.plot(centres, start[j], color=t['fg'], lw=1.8, ls=(0, (1, 1.6)))
                ax.plot(centres, PC[j], color=t['classes'][c], lw=1.8, ls=(0, (4, 2.5)))
            ax.set_xticks([]); ax.set_xlim(0, T - 1); ax.set_ylim(*plim)
            ax.set_title(f'class {c + 1}: its prototype{"s" if np.sum(PL == c) > 1 else ""}', fontsize=9.5)
            if c:
                for a in sf.axes[-2:]:
                    a.set_yticks([]); a.spines['left'].set_visible(False)
        main = int(np.argmax(wts)); vm = V[main] * flip[main]
        ax = sf.add_subplot(gs[0:2, K])
        proj = Z @ vm; grid = np.linspace(proj.min() - 0.3, proj.max() + 0.3, 600); top = 0
        for c in range(K):
            d = _kde(proj[y == c], grid); top = max(top, d.max())
            ax.fill_between(grid, d, color=t['classes'][c], alpha=0.25, lw=0)
            ax.plot(grid, d, color=t['classes'][c], lw=1.6)
        pp = PC @ vm
        for c in range(K):
            ax.plot(pp[PL == c], np.full(np.sum(PL == c), -0.07 * top), '|', ms=10, mew=2.2, color=t['classes'][c], clip_on=False)
        ax.set_ylim(-0.12 * top, 1.05 * top); ax.set_yticks([]); ax.spines['left'].set_visible(False)
        rnd = int(np.asarray(model.direction_rounds_)[main])
        ax.set_xlabel(f'position along the direction of round {rnd + 1}', fontsize=8.5)
        ax.set_title(f'classes along the direction with the largest weight\n(round {rnd + 1}, {100 * wts[main]:.0f} %; ticks: prototypes)', fontsize=10)
        U, shares = leading_two(Lam, vm)
        samples_view(sf.add_subplot(gs[0:2, K + 1]), t, U, shares, PC, PL, f'round {rnd + 1}')
        ax = sf.add_subplot(gs[0:2, K + 2])
        ax.axvline(1 / K, color=t['muted'], lw=0.8, ls=':')
        for yy, value, name in ((0.62, comb, 'combined classifier'), (0.25, acc[rnd], f'round {rnd + 1} alone')):
            ax.hlines(yy, 1 / K, value, color=t['muted'], lw=1.4)
            ax.plot([value], [yy], 'o', ms=8, color=t['fg'])
            ax.text(value, yy + 0.05, f'{value:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            ax.text(1 / K + 0.02, yy - 0.09, name, fontsize=8.5, color=t['muted'])
        ax.text(1 / K + 0.02, 0.02, 'both cross-validated', fontsize=8, color=t['muted'])
        ax.set_xlim(0.18, 1.04); ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines['left'].set_visible(False)
        ax.set_xticks([1 / K, 1.0]); ax.set_xticklabels(['chance', '1']); ax.set_title('balanced accuracy', fontsize=10)
        ax = sf.add_subplot(gs[2, 0:2])
        rel, rs = np.asarray(model.relevances_), np.asarray(model.relevances_std_)
        share, spread = 100 * rel / rel.sum(), 100 * rs / rel.sum()
        ax.bar(centres, share, width=barw, color=t['fg'], lw=0)
        ax.errorbar(centres, share, yerr=spread, fmt='none', ecolor=t['muted'], lw=0.9)
        ax.set_xlim(0, T - 1); ax.set_xticks(xt); ax.set_xlabel('time step', fontsize=9)
        ax.set_ylim(0, max(10, (share + spread).max() * 1.1))
        ax.set_title('relevance of each segment in the combined classifier (%)', fontsize=10)
        ax = sf.add_subplot(gs[2, 2:4])
        nd = np.arange(1, len(wts) + 1)
        ax.bar(nd, 100 * wts, width=0.7, color=t['fg'], lw=0)
        ax.set_xticks(nd); ax.tick_params(axis='x', labelsize=8); ax.set_xlim(0.4, len(wts) + 0.6)
        ax.set_xlabel('direction (found in round)', fontsize=9)
        ax.set_title('weight of each direction in the combined metric (%)', fontsize=10)
        ax = sf.add_subplot(gs[2, 4:7]); ax.axis('off')
        top3 = np.argsort(rel)[::-1][:3]; heavy = np.argsort(wts)[::-1][:3]
        ax.text(0.0, 0.95, 'What the combined classifier found', fontsize=10.5, fontweight='bold', va='top', color=t['fg'])
        ax.text(0.0, 0.72, f'• uses all {len(wts)} directions; largest weights:\n   rounds '
                           + ', '.join(f'{i + 1} ({100 * wts[i]:.0f} %)' for i in heavy), fontsize=9.5, va='top', color=t['fg'])
        ax.text(0.0, 0.40, '• relies mostly on time steps\n   ' + ', '.join(span(i) for i in sorted(top3)),
                fontsize=9.5, va='top', color=t['fg'])
        ax.text(0.0, 0.08, f'• right {100 * comb:.0f} % of the time on unseen series\n'
                           f'   (balanced; chance {100 / K:.0f} %)', fontsize=9.5, va='top', color=t['fg'])
        sf.suptitle('All rounds together  ·  the combined classifier, which predict uses',
                    x=0.01, ha='left', fontsize=11.5, fontweight='bold', color=t['fg'])
        sf.subplots_adjust(left=0.035, right=0.995, top=0.88, bottom=0.1)
        # ---- every round
        sf = subs[-1]
        ax_s = sf.add_subplot(sf.add_gridspec(1, 2, width_ratios=[3, 1])[0, 0])
        rounds = np.arange(1, len(acc) + 1)
        ax_s.axhline(1 / K, color=t['muted'], lw=0.8, ls=':')
        ax_s.text(0.6, 1 / K + 0.02, 'chance', va='bottom', fontsize=8.5, color=t['muted'])
        ax_s.plot(rounds, acc, color=t['fg'], lw=1.4, marker='o', ms=5)
        ax_s.axhline(comb, color=t['classes'][0], lw=1.2, ls='--')
        ax_s.text(len(acc) + 0.4, comb, f'combined\n{comb:.2f}', va='center', fontsize=8.5, color=t['classes'][0])
        ax_s.set_ylim(0, 1.02); ax_s.set_xlim(0.5, len(acc) + 2.6); ax_s.set_xticks(rounds)
        ax_s.tick_params(axis='x', labelsize=8.5); ax_s.set_xlabel('round', fontsize=9.5)
        ax_s.set_ylabel('balanced accuracy', fontsize=9.5)
        sf.suptitle(f'Every round: balanced accuracy of all {len(acc)} rounds', x=0.01, ha='left',
                    fontsize=11.5, fontweight='bold', color=t['fg'])
        sf.subplots_adjust(left=0.035, right=0.995, top=0.82, bottom=0.2)
        fig.savefig(OUT / f'tutorial-irma-timeseries-{theme}.png', dpi=110, bbox_inches='tight')
        plt.close(fig)
        print('  wrote', f'tutorial-irma-timeseries-{theme}.png')
        # gallery thumbnail: the classes along the direction of round 1
        fig, ax = plt.subplots(figsize=(3.4, 2.9))
        v = V[0] * np.sign(V[0][np.argmax(np.abs(V[0]))]); proj = Z @ v
        grid = np.linspace(proj.min() - 0.3, proj.max() + 0.3, 600)
        for c in range(K):
            d = _kde(proj[y == c], grid)
            ax.fill_between(grid, d, color=t['classes'][c], alpha=0.25, lw=0); ax.plot(grid, d, color=t['classes'][c], lw=1.6)
        ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlabel('position along the direction of round 1')
        fig.tight_layout()
        _save(fig, 'thumb-irma-timeseries', theme)


# ------------------------------------------------- gallery thumbnails (crops)
def thumbnails():
    """One panel of each multi-panel tutorial figure, for the gallery."""
    from PIL import Image

    crops = {'tutorial-wine': (0.545, 1.0), 'tutorial-calibration': (0.0, 0.5),
             'tutorial-topology': (0.0, 0.5), 'tutorial-timeseries': (0.0, 0.265),
             'tutorial-rotations': (0.03, 0.42), 'tutorial-subspaces': (0.0, 0.42),
             'tutorial-hyperbolic': (0.5, 1.0), 'tutorial-evaluation-curves': (0.5, 1.0),
             'tutorial-storage': (0.0, 0.5)}
    for name, (a, b) in crops.items():
        for theme in THEMES:
            img = Image.open(OUT / f'{name}-{theme}.png')
            w, h = img.size
            img.crop((int(a * w), 0, int(b * w), h)).save(OUT / f'thumb-{name[9:]}-{theme}.png')
            print('  wrote', f'thumb-{name[9:]}-{theme}.png')


FIGURES = {'hero': hero, 'wine': wine, 'calibration': calibration, 'anomaly': anomaly,
           'clustering': clustering, 'topology': topology, 'timeseries': timeseries,
           'covariance': covariance, 'subspaces': subspaces, 'rotations': rotations,
           'hyperbolic': hyperbolic, 'irma': irma, 'directions': directions,
           'evaluation': evaluation, 'storage': storage, 'irma_timeseries': irma_timeseries,
           'thumbnails': thumbnails}

if __name__ == '__main__':
    for name in sys.argv[1:] or FIGURES:
        print(name)
        FIGURES[name]()
