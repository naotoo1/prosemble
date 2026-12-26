"""
Prosemble core - JAX-based implementations
"""

# Import from JAX modules
from .distance import *
from .kernel import *
from .utils import *
from .initializers import *
from .visualizer import LiveVisualizer
from .callbacks import Callback, VisualizationCallback, AccuracyHistory
from .progress import ProgressBar, set_progress_bar
from .quantization import MetadataCollectorMixin, QuantizationMixin
from .vis import (
    plot_umatrix, plot_hit_map, plot_component_planes, plot_som_grid,
    plot_som_loss, plot_som_summary,
    plot_decision_boundary_2d, plot_prototype_trajectory, plot_relevance_matrix,
    plot_irma_directions,
    plot_lvq_summary,
    plot_confusion_matrix, plot_training_curves, plot_relevances,
    plot_neural_gas,
)

# Phase 1 core primitives
from .activations import identity, sigmoid_beta, swish_beta, get_activation
from .pooling import (
    stratified_min_pooling, stratified_sum_pooling,
    stratified_max_pooling, stratified_prod_pooling,
)
from .competitions import wtac, knnc, cbcc
from .similarities import gaussian_similarity, cosine_similarity_matrix, euclidean_similarity, rank_scaled_gaussian
from .losses import (
    glvq_loss, glvq_loss_with_transfer, lvq1_loss, lvq21_loss,
    nllr_loss, rslvq_loss, cross_entropy_lvq_loss, margin_loss,
    neural_gas_energy,
)
from .pipeline import Pipeline, StandardScaler, MinMaxScaler, PCA, TransformerMixin
from .model_selection import (
    GridSearchCV, RandomizedSearchCV, cross_val_score, cross_val_predict, clone,
    nested_cross_val_score, NestedCVResult,
    mutate_labels, mutation_validation_score, MutationValidationResult,
    KFold, StratifiedKFold, RepeatedKFold, RepeatedStratifiedKFold,
    LeaveOneOut, GroupKFold, TimeSeriesSplit,
)
from .study import Study, StudyChangedError
from .reproducibility import (
    fingerprint_arrays, model_fingerprint, data_fingerprint, file_fingerprint,
    split_fingerprint, run_record, save_run_record, load_run_record,
    compare_models, ModelComparison,
)
from .protocols import (
    Manifold, CallbackLike,
    DistanceMatrixFn, DistancePairwiseFn,
    SupervisedInitFn, UnsupervisedInitFn,
)
from .serialization import SerializationMixin
from .data import shuffle_arrays, padded_batches, batched_iterator
from .distributed import create_mesh, shard_data, replicate_params
from .optimizers import per_group_clip, hypergradient_descent, riemannian_nesterov
from .regularization import (
    prototype_diversity_loss, prototype_diversity_loss_vectorized,
    sparse_relevance_proximal, elastic_net_proximal,
)
from .curriculum import (
    curriculum_weights, curriculum_threshold, apply_curriculum_to_loss,
)
from .reject import RejectOptionMixin
from .geodesic import (
    geodesic_interpolation, geodesic_midpoint, decision_boundary_point,
    prototype_geodesic_distances, inter_class_geodesics,
)

try:
    import jax
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    import warnings
    warnings.warn("JAX is required for prosemble. Install with: pip install jax")

from .distance import __all__ as _distance_all

__all__ = _distance_all + [
    'LiveVisualizer',
    'Callback',
    'VisualizationCallback',
    'AccuracyHistory',
    'ProgressBar',
    'set_progress_bar',
    # Visualization
    'plot_umatrix', 'plot_hit_map', 'plot_component_planes', 'plot_som_grid',
    'plot_som_loss', 'plot_som_summary',
    'plot_decision_boundary_2d', 'plot_prototype_trajectory', 'plot_relevance_matrix', 'plot_irma_directions',
    'plot_lvq_summary',
    'plot_confusion_matrix', 'plot_training_curves', 'plot_relevances',
    'plot_neural_gas',
    'MetadataCollectorMixin',
    'QuantizationMixin',
    'JAX_AVAILABLE',
    # Activations
    'identity', 'sigmoid_beta', 'swish_beta', 'get_activation',
    # Pooling
    'stratified_min_pooling', 'stratified_sum_pooling',
    'stratified_max_pooling', 'stratified_prod_pooling',
    # Competitions
    'wtac', 'knnc', 'cbcc',
    # Similarities
    'gaussian_similarity', 'cosine_similarity_matrix', 'euclidean_similarity',
    'rank_scaled_gaussian',
    # Losses
    'glvq_loss', 'glvq_loss_with_transfer', 'lvq1_loss', 'lvq21_loss',
    'nllr_loss', 'rslvq_loss', 'cross_entropy_lvq_loss', 'margin_loss',
    'neural_gas_energy',
    # Pipeline & Transformers
    'Pipeline', 'StandardScaler', 'MinMaxScaler', 'PCA', 'TransformerMixin',
    # Model Selection
    'GridSearchCV', 'RandomizedSearchCV', 'cross_val_score', 'clone',
    'cross_val_predict', 'nested_cross_val_score', 'NestedCVResult',
    'mutate_labels', 'mutation_validation_score', 'MutationValidationResult',
    'KFold', 'StratifiedKFold', 'RepeatedKFold', 'RepeatedStratifiedKFold',
    'LeaveOneOut', 'GroupKFold', 'TimeSeriesSplit',
    # Protocols & type aliases
    'Manifold', 'CallbackLike',
    'DistanceMatrixFn', 'DistancePairwiseFn',
    'SupervisedInitFn', 'UnsupervisedInitFn',
    # Serialization
    'SerializationMixin',
    # Reproducibility
    'fingerprint_arrays', 'model_fingerprint', 'data_fingerprint', 'file_fingerprint',
    'split_fingerprint', 'run_record', 'save_run_record', 'load_run_record',
    'compare_models', 'ModelComparison',
    'Study', 'StudyChangedError',
    # Data loading utilities
    'shuffle_arrays', 'padded_batches', 'batched_iterator',
    # Distributed training
    'create_mesh', 'shard_data', 'replicate_params',
    # Custom optimizers
    'per_group_clip', 'hypergradient_descent', 'riemannian_nesterov',
    # Regularization
    'prototype_diversity_loss', 'prototype_diversity_loss_vectorized',
    'sparse_relevance_proximal', 'elastic_net_proximal',
    # Curriculum learning
    'curriculum_weights', 'curriculum_threshold', 'apply_curriculum_to_loss',
    # Reject option
    'RejectOptionMixin',
    # Geodesic interpolation
    'geodesic_interpolation', 'geodesic_midpoint', 'decision_boundary_point',
    'prototype_geodesic_distances', 'inter_class_geodesics',
    # ONNX export (optional)
    'export_onnx',
]

# Conditional ONNX export
try:
    from .onnx_export import export_onnx
except ImportError:
    pass
