"""Tests for visualization module."""

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CI
import matplotlib.pyplot as plt
import numpy as np
import pytest

from prosemble.datasets import load_iris_jax
from prosemble.core.vis import (
    plot_umatrix, plot_hit_map, plot_component_planes,
    plot_som_grid, plot_som_loss, plot_som_summary,
    plot_decision_boundary_2d, plot_prototype_trajectory,
    plot_lvq_summary, plot_neural_gas,
)


@pytest.fixture(scope="module")
def iris():
    dataset = load_iris_jax()
    return dataset.input_data, dataset.labels


@pytest.fixture(scope="module")
def fitted_som(iris):
    from prosemble.models import HeskesSOM
    X, _ = iris
    model = HeskesSOM(
        grid_height=3, grid_width=3, max_iter=20, random_seed=42
    )
    model.fit(X)
    return model


@pytest.fixture(scope="module")
def fitted_glvq(iris):
    from prosemble.models import GLVQ
    X, y = iris
    model = GLVQ(
        n_prototypes_per_class=1, max_iter=20, lr=0.01, random_seed=42
    )
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def fitted_ng(iris):
    from prosemble.models import NeuralGas
    X, _ = iris
    model = NeuralGas(n_prototypes=5, max_iter=20, random_seed=42)
    model.fit(X)
    return model


class TestSOMVisualization:
    def test_umatrix(self, fitted_som):
        fig = plot_umatrix(fitted_som)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_hit_map(self, fitted_som, iris):
        X, _ = iris
        fig = plot_hit_map(fitted_som, X)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_component_planes(self, fitted_som):
        fig = plot_component_planes(fitted_som)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_component_planes_with_names(self, fitted_som):
        fig = plot_component_planes(
            fitted_som,
            feature_names=["a", "b", "c", "d"],
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_som_grid(self, fitted_som, iris):
        X, y = iris
        fig = plot_som_grid(fitted_som, X, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_som_grid_no_data(self, fitted_som):
        fig = plot_som_grid(fitted_som)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_som_loss(self, fitted_som):
        fig = plot_som_loss(fitted_som)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_som_summary(self, fitted_som, iris):
        X, y = iris
        fig = plot_som_summary(fitted_som, X, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestLVQVisualization:
    def test_decision_boundary(self, fitted_glvq, iris):
        X, y = iris
        fig = plot_decision_boundary_2d(fitted_glvq, X, y, resolution=30)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_loss_trajectory(self, fitted_glvq):
        fig = plot_prototype_trajectory(fitted_glvq.loss_history_)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_lvq_summary(self, fitted_glvq, iris):
        X, y = iris
        fig = plot_lvq_summary(fitted_glvq, X, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestNeuralGasVisualization:
    def test_neural_gas_plot(self, fitted_ng, iris):
        X, y = iris
        fig = plot_neural_gas(fitted_ng, X, y)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_neural_gas_no_data(self, fitted_ng):
        fig = plot_neural_gas(fitted_ng)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestVisualizationErrors:
    def test_unfitted_som_raises(self):
        from prosemble.models import HeskesSOM
        model = HeskesSOM(grid_height=2, grid_width=2, max_iter=5)
        with pytest.raises(ValueError, match="not fitted"):
            plot_umatrix(model)

    def test_unfitted_lvq_raises(self):
        from prosemble.models import GLVQ
        model = GLVQ(n_prototypes_per_class=1, max_iter=5)
        with pytest.raises(ValueError, match="not fitted"):
            plot_decision_boundary_2d(model, np.zeros((10, 2)), np.zeros(10))


# ---------------------------------------------------------------------------
# Confusion matrix, training curves, sorted relevances
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted_gmlvq(iris):
    from prosemble.models import GMLVQ
    X, y = iris
    model = GMLVQ(n_prototypes_per_class=1, max_iter=30, lr=0.01, random_seed=0)
    model.fit(X[::2], y[::2], validation_data=(X[1::2], y[1::2]))
    return model


class TestPlotConfusionMatrix:

    def test_cells_show_the_counts(self):
        from prosemble.core.evaluation import confusion_matrix
        from prosemble.core.vis import plot_confusion_matrix
        result = confusion_matrix([0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 2, 2],
                                  class_names=['a', 'b', 'c'])
        fig = plot_confusion_matrix(result)
        ax = fig.axes[0]
        shown = {(int(t.get_position()[1]), int(t.get_position()[0])): t.get_text()
                 for t in ax.texts}
        assert shown == {(i, j): str(result.matrix[i, j]) for i in range(3) for j in range(3)}
        assert [t.get_text() for t in ax.get_yticklabels()] == ['a', 'b', 'c']
        assert ax.get_ylabel() == 'True class' and ax.get_xlabel() == 'Predicted class'
        assert 'n = 6' in ax.get_title()
        plt.close(fig)

    def test_normalized_shows_shares_and_leaves_an_empty_class_blank(self):
        from prosemble.core.evaluation import confusion_matrix
        from prosemble.core.vis import plot_confusion_matrix
        result = confusion_matrix([0, 0, 0, 1], [0, 0, 1, 1], labels=[0, 1, 2])
        fig = plot_confusion_matrix(result, normalized=True)
        shown = {(int(t.get_position()[1]), int(t.get_position()[0])): t.get_text()
                 for t in fig.axes[0].texts}
        assert shown[(0, 0)] == '0.67' and shown[(0, 1)] == '0.33' and shown[(1, 1)] == '1.00'
        assert not any(row == 2 for row, _ in shown)      # class 2 has no samples
        plt.close(fig)

    def test_needs_a_result(self):
        from prosemble.core.vis import plot_confusion_matrix
        with pytest.raises(TypeError, match='confusion_matrix'):
            plot_confusion_matrix(np.eye(2))


class TestPlotTrainingCurves:

    def test_draws_both_histories_and_marks_the_lowest_validation_loss(self, fitted_gmlvq):
        from prosemble.core.vis import plot_training_curves
        fig = plot_training_curves(fitted_gmlvq)
        train, validation, lowest = fig.axes[0].lines
        np.testing.assert_allclose(train.get_ydata(), np.asarray(fitted_gmlvq.loss_history_))
        np.testing.assert_allclose(validation.get_ydata(),
                                   np.asarray(fitted_gmlvq.val_loss_history_))
        assert train.get_xdata()[0] == 1
        best = int(np.argmin(np.asarray(fitted_gmlvq.val_loss_history_)))
        assert lowest.get_xdata()[0] == best + 1
        assert lowest.get_ydata()[0] == pytest.approx(float(fitted_gmlvq.val_loss_history_[best]))
        plt.close(fig)

    def test_accuracy_panel_shows_the_recorded_history(self, iris):
        from prosemble.core.callbacks import AccuracyHistory
        from prosemble.core.vis import plot_training_curves
        from prosemble.models import GLVQ
        X, y = np.asarray(iris[0]), np.asarray(iris[1])
        history = AccuracyHistory(X[::2], y[::2], validation_data=(X[1::2], y[1::2]), every=2)
        model = GLVQ(n_prototypes_per_class=1, lr=0.01, epsilon=0.0, max_iter=8, random_seed=3,
                     prototypes_initializer='stratified_random', callbacks=[history])
        model.fit(X[::2], y[::2])
        for metric in ('accuracy', 'balanced_accuracy'):
            fig = plot_training_curves(model, history=history, metric=metric)
            loss_ax, score_ax = fig.axes
            np.testing.assert_allclose(loss_ax.lines[0].get_ydata(),
                                       np.asarray(model.loss_history_))
            train, validation, highest = score_ax.lines
            assert list(train.get_xdata()) == history.epochs_ == [2, 4, 6, 8]
            assert list(train.get_ydata()) == getattr(history, metric + '_')
            held_out = getattr(history, 'val_' + metric + '_')
            assert list(validation.get_ydata()) == held_out
            best = int(np.argmax(held_out))
            assert highest.get_xdata()[0] == history.epochs_[best]
            assert highest.get_ydata()[0] == held_out[best]
            plt.close(fig)
        with pytest.raises(ValueError, match='two panels'):
            plot_training_curves(model, history=history, ax=plt.gca())
        plt.close('all')

    def test_without_validation_data(self, fitted_glvq):
        from prosemble.core.vis import plot_training_curves
        fig = plot_training_curves(fitted_glvq)
        assert len(fig.axes[0].lines) == 1 and fig.axes[0].get_legend() is None
        plt.close(fig)

    def test_model_without_history(self):
        from prosemble.core.vis import plot_training_curves
        from prosemble.models import GLVQ
        with pytest.raises(ValueError, match='no loss history'):
            plot_training_curves(GLVQ())


class TestPlotRelevances:

    @staticmethod
    def _bars(fig):
        ax = fig.axes[0]
        return ([t.get_text() for t in ax.get_yticklabels()],
                np.array([bar.get_width() for bar in ax.patches]))

    def test_every_bar_carries_the_relevance_of_its_feature(self, fitted_gmlvq):
        from prosemble.core.vis import plot_relevances
        names = ['sepal length', 'sepal width', 'petal length', 'petal width']
        diagonal = np.diag(np.asarray(fitted_gmlvq.lambda_matrix, dtype=float))
        share = diagonal / diagonal.sum()
        fig = plot_relevances(fitted_gmlvq, feature_names=names)
        labels, widths = self._bars(fig)
        assert np.all(np.diff(widths) <= 0)                 # largest first
        assert widths.sum() == pytest.approx(1.0)
        for label, width in zip(labels, widths):
            assert width == pytest.approx(share[names.index(label)])
        plt.close(fig)

    def test_feature_order_raw_values_and_top(self, fitted_gmlvq):
        from prosemble.core.vis import plot_relevances
        diagonal = np.diag(np.asarray(fitted_gmlvq.lambda_matrix, dtype=float))
        fig = plot_relevances(fitted_gmlvq, sort=False, normalize=False)
        labels, widths = self._bars(fig)
        assert labels == ['F0', 'F1', 'F2', 'F3']
        np.testing.assert_allclose(widths, diagonal)
        plt.close(fig)
        # top keeps the shares relative to all features
        fig = plot_relevances(fitted_gmlvq, top=2)
        labels, widths = self._bars(fig)
        order = np.argsort(-diagonal)[:2]
        assert labels == [f'F{i}' for i in order]
        np.testing.assert_allclose(widths, diagonal[order] / diagonal.sum())
        plt.close(fig)

    def test_relevance_vector_models(self, iris):
        from prosemble.core.vis import plot_relevances
        from prosemble.models import GRLVQ
        X, y = iris
        model = GRLVQ(n_prototypes_per_class=1, max_iter=30, lr=0.01, random_seed=0).fit(X, y)
        fig = plot_relevances(model, sort=False, normalize=False)
        np.testing.assert_allclose(self._bars(fig)[1], np.asarray(model.relevances_))
        plt.close(fig)

    def test_models_without_one_relevance_per_feature(self, fitted_glvq, iris):
        from prosemble.core.vis import plot_relevances
        from prosemble.models import GMLVQ
        with pytest.raises(ValueError, match='no feature relevances'):
            plot_relevances(fitted_glvq)
        with pytest.raises(ValueError, match='not fitted'):
            plot_relevances(GMLVQ())
        with pytest.raises(ValueError, match='feature_names must have 4'):
            model = GMLVQ(n_prototypes_per_class=1, max_iter=5, random_seed=0).fit(*iris)
            plot_relevances(model, feature_names=['a', 'b'])
