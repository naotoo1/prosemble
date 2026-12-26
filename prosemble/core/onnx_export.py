"""
ONNX export for prosemble prototype-based models.

Converts a fitted model's predict function into an ONNX graph.
Only supports models whose distance function can be expressed with
standard ONNX operators.  Unsupported models raise
``NotImplementedError`` with a clear message.

Supported distance functions:

- ``squared_euclidean_distance_matrix``
- ``euclidean_distance_matrix``
- ``manhattan_distance_matrix``
- ``omega_distance_matrix`` (global projection matrix)
- ``lomega_distance_matrix`` (per-prototype local matrices)
- ``tangent_distance_matrix`` (per-prototype tangent subspace)
- ``relevance_weighted`` (per-feature relevance weighting)

Supported decision patterns:

- WTAC (supervised classification)
- ArgMin (unsupervised clustering)
- One-class hard nearest (OCGLVQ family)
- One-class Gaussian soft (OCRSLVQ family)
- One-class Gaussian+NG soft (OCRSLVQ_NG family)
- SVQ-OCC response model (SVQOCC family)
- CBC reasoning (CBC, ImageCBC)
- PLVQ Gaussian mixture soft assignment

Supported encoder models:

- MLP encoder (SiameseGLVQ, SiameseGMLVQ, SiameseGTLVQ, LVQMLN, PLVQ)
- CNN encoder (ImageGLVQ, ImageGMLVQ, ImageGTLVQ, ImageCBC)

Not supported:

- ``gaussian_kernel_matrix``, ``polynomial_kernel_matrix``
- Riemannian manifold distances (logm, expm have no ONNX equivalent)
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np


def _class_labels(model, indices):
    """The labels ``predict`` returns for prototype or class indices.

    Models compute with classes numbered from 0; ``classes_`` holds the
    labels the user gave.
    """
    indices = np.asarray(indices).astype(np.int64)
    classes = getattr(model, 'classes_', None)
    if classes is None:
        return indices
    return np.asarray(classes).astype(np.int64)[indices]


def _check_onnx_installed():
    """Raise ImportError with clear message if onnx is not installed."""
    try:
        import onnx  # noqa: F401
    except ImportError:
        raise ImportError(
            "ONNX export requires the 'onnx' package. "
            "Install with: pip install prosemble[onnx]"
        )


# ---------------------------------------------------------------------------
# Numpy forward functions (for pre-computing latent prototypes at export time)
# ---------------------------------------------------------------------------

def _get_activation_np(name):
    """Return a numpy activation function by name."""
    if name == 'sigmoid':
        return lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    elif name == 'relu':
        return lambda z: np.maximum(0, z)
    elif name == 'tanh':
        return np.tanh
    elif name == 'leaky_relu':
        return lambda z: np.where(z > 0, z, 0.01 * z)
    elif name == 'selu':
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        return lambda z: scale * np.where(z > 0, z, alpha * (np.exp(z) - 1))
    else:
        raise ValueError(f"Unknown activation: {name}")


def _mlp_forward_np(params, x, activation='sigmoid'):
    """Numpy MLP forward pass (for pre-computing latent prototypes).

    Parameters
    ----------
    params : list of (weight, bias) tuples
        MLP parameters (JAX or numpy arrays).
    x : array of shape (n, d_in)
    activation : str

    Returns
    -------
    numpy array of shape (n, d_out)
    """
    act_fn = _get_activation_np(activation)
    x = np.asarray(x, dtype=np.float32)
    for w, b in params:
        x = act_fn(x @ np.asarray(w, dtype=np.float32)
                    + np.asarray(b, dtype=np.float32))
    return x


def _cnn_forward_np(params, x, activation='relu'):
    """Numpy CNN forward pass (for pre-computing latent prototypes).

    Parameters
    ----------
    params : dict with 'conv_layers' and 'linear'
    x : array of shape (N, H, W, C) — NHWC format
    activation : str

    Returns
    -------
    numpy array of shape (N, latent_dim)
    """
    act_fn = _get_activation_np(activation)
    x = np.asarray(x, dtype=np.float32)

    for kernel, bias in params['conv_layers']:
        kernel = np.asarray(kernel, dtype=np.float32)  # (kH, kW, C_in, C_out)
        bias = np.asarray(bias, dtype=np.float32)       # (C_out,)
        N, H, W, C_in = x.shape
        kH, kW = kernel.shape[:2]
        pH, pW = kH // 2, kW // 2
        # SAME padding
        x_pad = np.pad(x, ((0, 0), (pH, kH - 1 - pH),
                            (pW, kW - 1 - pW), (0, 0)))
        out = np.zeros((N, H, W, kernel.shape[3]), dtype=np.float32)
        for i in range(kH):
            for j in range(kW):
                out += np.einsum('nhwi,io->nhwo',
                                 x_pad[:, i:i + H, j:j + W, :],
                                 kernel[i, j])
        out += bias
        x = act_fn(out)

    # Global average pooling: (N, H, W, C) -> (N, C)
    x = np.mean(x, axis=(1, 2))

    # Linear head
    w, b = params['linear']
    x = act_fn(x @ np.asarray(w, dtype=np.float32)
               + np.asarray(b, dtype=np.float32))
    return x


# ---------------------------------------------------------------------------
# ONNX encoder builders
# ---------------------------------------------------------------------------

def _activation_node(input_name, output_name, activation):
    """Create a single ONNX activation node."""
    import onnx.helper as oh

    if activation == 'sigmoid':
        return oh.make_node('Sigmoid', [input_name], [output_name])
    elif activation == 'relu':
        return oh.make_node('Relu', [input_name], [output_name])
    elif activation == 'tanh':
        return oh.make_node('Tanh', [input_name], [output_name])
    elif activation == 'leaky_relu':
        return oh.make_node('LeakyRelu', [input_name], [output_name],
                            alpha=0.01)
    elif activation == 'selu':
        return oh.make_node('Selu', [input_name], [output_name])
    else:
        raise ValueError(f"Unknown activation for ONNX: {activation}")


def _mlp_encoder_onnx(input_name, params, activation):
    """Build ONNX nodes for an MLP encoder.

    Parameters
    ----------
    input_name : str
        Name of the input tensor (e.g. 'X').
    params : list of (weight, bias) tuples
    activation : str

    Returns
    -------
    nodes : list of onnx.NodeProto
    initializers : list of onnx.TensorProto
    output_name : str
        Name of the encoder's output tensor.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []
    prev = input_name

    for i, (w, b) in enumerate(params):
        w_np = np.asarray(w, dtype=np.float32)
        b_np = np.asarray(b, dtype=np.float32)
        w_name = f'_enc_w_{i}'
        b_name = f'_enc_b_{i}'
        mm_name = f'_enc_mm_{i}'
        add_name = f'_enc_add_{i}'
        is_last = (i == len(params) - 1)
        act_name = '_enc_out' if is_last else f'_enc_act_{i}'

        inits.append(oh.make_tensor(
            w_name, TensorProto.FLOAT, list(w_np.shape),
            w_np.flatten().tolist(),
        ))
        inits.append(oh.make_tensor(
            b_name, TensorProto.FLOAT, list(b_np.shape),
            b_np.flatten().tolist(),
        ))
        nodes.append(oh.make_node('MatMul', [prev, w_name], [mm_name]))
        nodes.append(oh.make_node('Add', [mm_name, b_name], [add_name]))
        nodes.append(_activation_node(add_name, act_name, activation))
        prev = act_name

    return nodes, inits, '_enc_out'


def _cnn_encoder_onnx(input_name, params, input_shape, activation):
    """Build ONNX nodes for a CNN encoder.

    Parameters
    ----------
    input_name : str
        Name of the flat input tensor (batch, H*W*C).
    params : dict with 'conv_layers' and 'linear'
    input_shape : tuple
        (H, W, C) of the original images.
    activation : str

    Returns
    -------
    nodes : list of onnx.NodeProto
    initializers : list of onnx.TensorProto
    output_name : str
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    H, W, C = input_shape

    # Reshape flat input to (batch, H, W, C)
    nhwc_shape = np.array([-1, H, W, C], dtype=np.int64)
    inits.append(oh.make_tensor(
        '_enc_nhwc_shape', TensorProto.INT64, [4], nhwc_shape.tolist(),
    ))
    nodes.append(oh.make_node(
        'Reshape', [input_name, '_enc_nhwc_shape'], ['_enc_nhwc'],
    ))

    # Transpose NHWC -> NCHW for ONNX Conv
    nodes.append(oh.make_node(
        'Transpose', ['_enc_nhwc'], ['_enc_nchw'],
        perm=[0, 3, 1, 2],
    ))

    prev = '_enc_nchw'
    for i, (kernel, bias) in enumerate(params['conv_layers']):
        # JAX kernel: (kH, kW, C_in, C_out) -> ONNX: (C_out, C_in, kH, kW)
        k_np = np.asarray(kernel, dtype=np.float32).transpose(3, 2, 0, 1)
        b_np = np.asarray(bias, dtype=np.float32)
        k_name = f'_enc_ck_{i}'
        b_name = f'_enc_cb_{i}'
        conv_name = f'_enc_conv_{i}'
        act_name = f'_enc_conv_act_{i}'

        inits.append(oh.make_tensor(
            k_name, TensorProto.FLOAT, list(k_np.shape),
            k_np.flatten().tolist(),
        ))
        inits.append(oh.make_tensor(
            b_name, TensorProto.FLOAT, list(b_np.shape),
            b_np.flatten().tolist(),
        ))
        nodes.append(oh.make_node(
            'Conv', [prev, k_name, b_name], [conv_name],
            auto_pad='SAME_UPPER', strides=[1, 1],
        ))
        nodes.append(_activation_node(conv_name, act_name, activation))
        prev = act_name

    # GlobalAveragePool -> (N, C_last, 1, 1)
    nodes.append(oh.make_node(
        'GlobalAveragePool', [prev], ['_enc_gap'],
    ))

    # Flatten -> (N, C_last)
    nodes.append(oh.make_node(
        'Flatten', ['_enc_gap'], ['_enc_flat'],
        axis=1,
    ))

    # Linear head: MatMul + Add + Activation
    w_lin, b_lin = params['linear']
    w_np = np.asarray(w_lin, dtype=np.float32)
    b_np = np.asarray(b_lin, dtype=np.float32)
    inits.append(oh.make_tensor(
        '_enc_lin_w', TensorProto.FLOAT, list(w_np.shape),
        w_np.flatten().tolist(),
    ))
    inits.append(oh.make_tensor(
        '_enc_lin_b', TensorProto.FLOAT, list(b_np.shape),
        b_np.flatten().tolist(),
    ))
    nodes.append(oh.make_node('MatMul', ['_enc_flat', '_enc_lin_w'],
                              ['_enc_lin_mm']))
    nodes.append(oh.make_node('Add', ['_enc_lin_mm', '_enc_lin_b'],
                              ['_enc_lin_add']))
    nodes.append(_activation_node('_enc_lin_add', '_enc_out', activation))

    return nodes, inits, '_enc_out'


# ---------------------------------------------------------------------------
# Distance function -> ONNX subgraph builders
# ---------------------------------------------------------------------------

def _squared_euclidean_onnx(builder, X_name, proto_name):
    """Add squared Euclidean distance nodes: ||X - W||^2.

    Uses the expansion: ||x-y||^2 = ||x||^2 + ||y||^2 - 2*x*y^T
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # X_sq = sum(X**2, axis=1, keepdims=True)  -> (batch, 1)
    nodes.append(oh.make_node('Mul', [X_name, X_name], ['_x_sq_full']))
    nodes.append(oh.make_node(
        'ReduceSum', ['_x_sq_full', '_axis1_const'],
        ['_x_sq'], keepdims=1,
    ))

    # W_sq = sum(W**2, axis=1, keepdims=True)  -> (n_proto, 1)
    nodes.append(oh.make_node('Mul', [proto_name, proto_name], ['_w_sq_full']))
    nodes.append(oh.make_node(
        'ReduceSum', ['_w_sq_full', '_axis1_const'],
        ['_w_sq'], keepdims=1,
    ))

    # W_sq_T -> (1, n_proto)
    nodes.append(oh.make_node('Transpose', ['_w_sq'], ['_w_sq_t']))

    # XW = X @ W^T -> (batch, n_proto)
    nodes.append(oh.make_node('MatMul', [X_name, '_w_t'], ['_xw']))

    # D = X_sq + W_sq_T - 2*XW
    nodes.append(oh.make_node('Mul', ['_xw', '_two_const'], ['_2xw']))
    nodes.append(oh.make_node('Add', ['_x_sq', '_w_sq_t'], ['_xsq_wsq']))
    nodes.append(oh.make_node('Sub', ['_xsq_wsq', '_2xw'], ['_dist_raw']))

    # Clip to >= 0
    nodes.append(oh.make_node('Relu', ['_dist_raw'], ['distances']))

    # Need: W^T, constants
    extra_initializers = [
        oh.make_tensor('_two_const', TensorProto.FLOAT, [], [2.0]),
        oh.make_tensor('_axis1_const', TensorProto.INT64, [1], [1]),
    ]
    # W^T computed as a Transpose node
    nodes.insert(0, oh.make_node('Transpose', [proto_name], ['_w_t']))

    return nodes, extra_initializers, 'distances'


def _euclidean_onnx(builder, X_name, proto_name):
    """Euclidean distance = sqrt(squared_euclidean)."""
    import onnx.helper as oh

    nodes, inits, dist_name = _squared_euclidean_onnx(builder, X_name, proto_name)
    nodes.append(oh.make_node('Sqrt', [dist_name], ['distances_eucl']))
    return nodes, inits, 'distances_eucl'


def _manhattan_onnx(builder, X_name, proto_name):
    """Manhattan distance: sum(|X - W|, axis=-1)."""
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Unsqueeze X -> (batch, 1, features)
    nodes.append(oh.make_node('Unsqueeze', [X_name, '_axis1_const'], ['_x_exp']))
    # Unsqueeze W -> (1, n_proto, features)
    nodes.append(oh.make_node('Unsqueeze', [proto_name, '_axis0_const'], ['_w_exp']))

    # |X - W|
    nodes.append(oh.make_node('Sub', ['_x_exp', '_w_exp'], ['_diff']))
    nodes.append(oh.make_node('Abs', ['_diff'], ['_abs_diff']))

    # Sum over features axis=2
    nodes.append(oh.make_node(
        'ReduceSum', ['_abs_diff', '_axis2_const'],
        ['distances_manh'], keepdims=0,
    ))

    extra_initializers = [
        oh.make_tensor('_axis0_const', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_axis1_const', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_axis2_const', TensorProto.INT64, [1], [2]),
    ]
    return nodes, extra_initializers, 'distances_manh'


def _omega_onnx(builder, X_name, proto_name, omega_name):
    """Omega distance: ||X@omega - W@omega||^2."""
    import onnx.helper as oh

    nodes = []
    # Project: X_proj = X @ omega, W_proj = W @ omega
    x_proj = '_om_x_proj'
    w_proj = '_om_w_proj'
    nodes.append(oh.make_node('MatMul', [X_name, omega_name], [x_proj]))
    nodes.append(oh.make_node('MatMul', [proto_name, omega_name], [w_proj]))

    # Squared euclidean on projected space
    sq_nodes, sq_inits, sq_dist = _squared_euclidean_onnx(
        builder, x_proj, w_proj
    )
    # Rename all internal names to avoid collision with top-level graph,
    # but preserve references to the projection outputs.
    preserve = {x_proj, w_proj}
    for n in sq_nodes:
        for i, out in enumerate(n.output):
            n.output[i] = '_om' + out
        for i, inp in enumerate(n.input):
            if inp in preserve:
                pass  # keep as-is
            elif inp.startswith('_'):
                n.input[i] = '_om' + inp

    # Rename initializer tensor names to match renamed node inputs
    renamed_inits = []
    for init in sq_inits:
        new_name = '_om' + init.name
        renamed_inits.append(oh.make_tensor(
            new_name, init.data_type, list(init.dims),
            list(init.int64_data or init.float_data),
        ))

    nodes.extend(sq_nodes)
    out_name = '_om' + sq_dist

    return nodes, renamed_inits, out_name


def _relevance_weighted_onnx(builder, X_name, proto_name, relevances_name):
    r"""Relevance-weighted squared Euclidean: sum(lambda_j * (x_j - w_j)^2).

    Parameters
    ----------
    relevances_name : str
        Name of the (d,) relevance vector initializer.

    Returns
    -------
    nodes, initializers, output_name
        Output shape: (batch, n_proto)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Unsqueeze X -> (batch, 1, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [X_name, '_rw_axis1'], ['_rw_x_exp'],
    ))
    # Unsqueeze W -> (1, n_proto, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_name, '_rw_axis0'], ['_rw_w_exp'],
    ))

    # diff = X - W -> (batch, n_proto, features)
    nodes.append(oh.make_node('Sub', ['_rw_x_exp', '_rw_w_exp'], ['_rw_diff']))

    # diff^2
    nodes.append(oh.make_node('Mul', ['_rw_diff', '_rw_diff'], ['_rw_diff_sq']))

    # weighted = relevances * diff^2  (relevances broadcasts as (1, 1, d))
    nodes.append(oh.make_node(
        'Mul', [relevances_name, '_rw_diff_sq'], ['_rw_weighted'],
    ))

    # sum over features axis=2
    nodes.append(oh.make_node(
        'ReduceSum', ['_rw_weighted', '_rw_axis2'],
        ['distances_rw'], keepdims=0,
    ))

    extra_initializers = [
        oh.make_tensor('_rw_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_rw_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_rw_axis2', TensorProto.INT64, [1], [2]),
    ]
    return nodes, extra_initializers, 'distances_rw'


def _local_omega_onnx(builder, X_name, proto_name, omegas_name):
    r"""Local omega distance: ||Omega_k (x - w_k)||^2 for each prototype k.

    Uses ONNX batched MatMul: (p, n, d) @ (p, d, l) -> (p, n, l).

    Parameters
    ----------
    omegas_name : str
        Name of the (p, d, l) per-prototype omega matrices initializer.

    Returns
    -------
    nodes, initializers, output_name
        Output shape: (batch, n_proto)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Unsqueeze X -> (batch, 1, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [X_name, '_lo_axis1'], ['_lo_x_exp'],
    ))
    # Unsqueeze W -> (1, n_proto, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_name, '_lo_axis0'], ['_lo_w_exp'],
    ))

    # diff = X - W -> (batch, n_proto, features)
    nodes.append(oh.make_node(
        'Sub', ['_lo_x_exp', '_lo_w_exp'], ['_lo_diff'],
    ))

    # Transpose diff -> (n_proto, batch, features) for batched MatMul
    nodes.append(oh.make_node(
        'Transpose', ['_lo_diff'], ['_lo_diff_t'],
        perm=[1, 0, 2],
    ))

    # Batched MatMul: (p, n, d) @ (p, d, l) -> (p, n, l)
    nodes.append(oh.make_node(
        'MatMul', ['_lo_diff_t', omegas_name], ['_lo_projected'],
    ))

    # projected^2
    nodes.append(oh.make_node(
        'Mul', ['_lo_projected', '_lo_projected'], ['_lo_proj_sq'],
    ))

    # ReduceSum over latent axis=2 -> (p, n)
    nodes.append(oh.make_node(
        'ReduceSum', ['_lo_proj_sq', '_lo_axis2'],
        ['_lo_dist_t'], keepdims=0,
    ))

    # Transpose -> (n, p) = (batch, n_proto)
    nodes.append(oh.make_node(
        'Transpose', ['_lo_dist_t'], ['distances_lo'],
        perm=[1, 0],
    ))

    extra_initializers = [
        oh.make_tensor('_lo_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_lo_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_lo_axis2', TensorProto.INT64, [1], [2]),
    ]
    return nodes, extra_initializers, 'distances_lo'


def _tangent_onnx(builder, X_name, proto_name, omegas_name, bound=None):
    r"""Tangent distance: ||(I - Omega_k Omega_k^T)(x - w_k)||^2.

    Computes the squared norm of the component of (x - w_k) orthogonal
    to prototype k's tangent subspace.

    Uses ONNX batched MatMul:
      proj = (p,n,d) @ (p,d,s) -> (p,n,s)
      recon = (p,n,s) @ (p,s,d) -> (p,n,d)
      tang_diff = diff - recon

    Parameters
    ----------
    omegas_name : str
        Name of the (p, d, s) per-prototype orthonormal subspace bases.
    bound : float, optional
        Bound of the restricted tangent distance: the coefficients of
        the projection are clipped to [-bound, bound] before the
        reconstruction.

    Returns
    -------
    nodes, initializers, output_name
        Output shape: (batch, n_proto)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Unsqueeze X -> (batch, 1, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [X_name, '_tg_axis1'], ['_tg_x_exp'],
    ))
    # Unsqueeze W -> (1, n_proto, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_name, '_tg_axis0'], ['_tg_w_exp'],
    ))

    # diff = X - W -> (batch, n_proto, features)
    nodes.append(oh.make_node(
        'Sub', ['_tg_x_exp', '_tg_w_exp'], ['_tg_diff'],
    ))

    # Transpose diff -> (n_proto, batch, features)
    nodes.append(oh.make_node(
        'Transpose', ['_tg_diff'], ['_tg_diff_t'],
        perm=[1, 0, 2],
    ))

    # Step 1: Project onto subspace
    # proj = (p, n, d) @ (p, d, s) -> (p, n, s)
    nodes.append(oh.make_node(
        'MatMul', ['_tg_diff_t', omegas_name], ['_tg_proj'],
    ))

    # Step 2: Transpose omegas -> (p, s, d) for reconstruction
    nodes.append(oh.make_node(
        'Transpose', [omegas_name], ['_tg_omegas_T'],
        perm=[0, 2, 1],
    ))

    coefficients = '_tg_proj'
    if bound is not None:
        nodes.append(oh.make_node(
            'Clip', ['_tg_proj', '_tg_clip_min', '_tg_clip_max'],
            ['_tg_proj_clipped'],
        ))
        coefficients = '_tg_proj_clipped'

    # recon = (p, n, s) @ (p, s, d) -> (p, n, d)
    nodes.append(oh.make_node(
        'MatMul', [coefficients, '_tg_omegas_T'], ['_tg_recon'],
    ))

    # Step 3: tang_diff = diff - recon (orthogonal complement)
    nodes.append(oh.make_node(
        'Sub', ['_tg_diff_t', '_tg_recon'], ['_tg_tang_diff'],
    ))

    # tang_diff^2
    nodes.append(oh.make_node(
        'Mul', ['_tg_tang_diff', '_tg_tang_diff'], ['_tg_tang_sq'],
    ))

    # ReduceSum over features axis=2 -> (p, n)
    nodes.append(oh.make_node(
        'ReduceSum', ['_tg_tang_sq', '_tg_axis2'],
        ['_tg_dist_t'], keepdims=0,
    ))

    # Transpose -> (n, p) = (batch, n_proto)
    nodes.append(oh.make_node(
        'Transpose', ['_tg_dist_t'], ['distances_tg'],
        perm=[1, 0],
    ))

    extra_initializers = [
        oh.make_tensor('_tg_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_tg_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_tg_axis2', TensorProto.INT64, [1], [2]),
    ]
    if bound is not None:
        extra_initializers += [
            oh.make_tensor('_tg_clip_min', TensorProto.FLOAT, [], [-float(bound)]),
            oh.make_tensor('_tg_clip_max', TensorProto.FLOAT, [], [float(bound)]),
        ]
    return nodes, extra_initializers, 'distances_tg'


# ---------------------------------------------------------------------------
# Differentiating Kernel distance builders
# ---------------------------------------------------------------------------

def _kernel_per_proto_onnx(builder, X_name, proto_name, sigmas_name):
    r"""Gaussian kernel distance with per-prototype bandwidth.

    .. math::

        d_\kappa^2(x, w_k) = 2\left(1 - \exp\left(
            -\frac{\|x - w_k\|^2}{2\sigma_k^2}
        \right)\right)

    Parameters
    ----------
    sigmas_name : str
        Name of the (n_proto,) initializer :math:`2\sigma_k^2`, with the
        bandwidths clamped to sigma_min at export time.

    Returns
    -------
    nodes, initializers, output_name, exponent_name
        Distances of shape (batch, n_proto), values in [0, 2], and the
        exponents :math:`s_k = \|x - w_k\|^2 / 2\sigma_k^2`, on which
        the nearest prototype is taken (the distance rounds to 2 far from
        all prototypes, the exponent does not).
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Unsqueeze X -> (batch, 1, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [X_name, '_kpp_axis1'], ['_kpp_x_exp'],
    ))
    # Unsqueeze W -> (1, n_proto, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_name, '_kpp_axis0'], ['_kpp_w_exp'],
    ))

    # diff = X - W -> (batch, n_proto, features)
    nodes.append(oh.make_node('Sub', ['_kpp_x_exp', '_kpp_w_exp'], ['_kpp_diff']))

    # diff^2
    nodes.append(oh.make_node('Mul', ['_kpp_diff', '_kpp_diff'], ['_kpp_diff_sq']))

    # sq_norms = sum(diff^2, axis=2) -> (batch, n_proto)
    nodes.append(oh.make_node(
        'ReduceSum', ['_kpp_diff_sq', '_kpp_axis2'],
        ['_kpp_sq_norms'], keepdims=0,
    ))

    # exponent = sq_norms / (2 sigma^2), as in the model
    # two_sigma_sq is (n_proto,), broadcasts with (batch, n_proto)
    nodes.append(oh.make_node(
        'Div', ['_kpp_sq_norms', sigmas_name], ['_kpp_exponent'],
    ))
    nodes.append(oh.make_node('Neg', ['_kpp_exponent'], ['_kpp_scaled']))

    # K = exp(-exponent)
    nodes.append(oh.make_node('Exp', ['_kpp_scaled'], ['_kpp_K']))

    # 1 - K
    nodes.append(oh.make_node('Sub', ['_kpp_one', '_kpp_K'], ['_kpp_one_minus_K']))

    # 2 * (1 - K)
    nodes.append(oh.make_node(
        'Mul', ['_kpp_two', '_kpp_one_minus_K'], ['distances_kpp'],
    ))

    extra_initializers = [
        oh.make_tensor('_kpp_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_kpp_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_kpp_axis2', TensorProto.INT64, [1], [2]),
        oh.make_tensor('_kpp_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_kpp_two', TensorProto.FLOAT, [], [2.0]),
    ]
    return nodes, extra_initializers, 'distances_kpp', '_kpp_exponent'


def _kernel_of_quadratic_onnx(quad_name, sigmas_name):
    r"""Gaussian kernel distance from a quadratic form :math:`q_k(x)`.

    .. math::

        s_k = \frac{q_k(x)}{2\sigma_k^2}, \qquad d_k = 2(1 - e^{-s_k}),

    for :math:`q_k(x) = \|\Omega^T(x - w_k)\|^2` (DKMRSLVQ) or
    :math:`\|\Omega_k^T(x - w_k)\|^2` (DKLMRSLVQ).

    Returns
    -------
    nodes, initializers, output_name, exponent_name
        As :func:`_kernel_per_proto_onnx`: the distances and the exponents,
        on which the nearest prototype is taken.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = [
        oh.make_node('Div', [quad_name, sigmas_name], ['_kq_exponent']),
        oh.make_node('Neg', ['_kq_exponent'], ['_kq_scaled']),
        oh.make_node('Exp', ['_kq_scaled'], ['_kq_K']),
        oh.make_node('Sub', ['_kq_one', '_kq_K'], ['_kq_one_minus_K']),
        oh.make_node('Mul', ['_kq_two', '_kq_one_minus_K'], ['distances_kq']),
    ]
    inits = [
        oh.make_tensor('_kq_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_kq_two', TensorProto.FLOAT, [], [2.0]),
    ]
    return nodes, inits, 'distances_kq', '_kq_exponent'


def _kernel_relevance_onnx(builder, X_name, proto_name, sigmas_name,
                           relevances_name):
    r"""Relevance-weighted Gaussian kernel distance.

    .. math::

        d_\kappa^2(x, w_k) = 2\left(1 - \exp\left(
            -\frac{\sum_j \lambda_j (x_j - w_{kj})^2}{2\sigma_k^2}
        \right)\right)

    where :math:`\lambda = \text{softmax}(\text{relevances})`.

    Parameters
    ----------
    sigmas_name : str
        Name of the (n_proto,) initializer :math:`2\sigma_k^2`.
    relevances_name : str
        Name of the (n_features,) raw relevance logits initializer.
        Softmax is applied inside this function.

    Returns
    -------
    nodes, initializers, output_name, exponent_name
        Distances of shape (batch, n_proto), values in [0, 2], and the
        exponents :math:`s_k`, on which the nearest prototype is taken.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Softmax on raw relevances -> normalized lambdas
    nodes.append(oh.make_node(
        'Softmax', [relevances_name], ['_kr_lambdas'], axis=0,
    ))

    # Unsqueeze X -> (batch, 1, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [X_name, '_kr_axis1'], ['_kr_x_exp'],
    ))
    # Unsqueeze W -> (1, n_proto, features)
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_name, '_kr_axis0'], ['_kr_w_exp'],
    ))

    # diff = X - W -> (batch, n_proto, features)
    nodes.append(oh.make_node('Sub', ['_kr_x_exp', '_kr_w_exp'], ['_kr_diff']))

    # diff^2
    nodes.append(oh.make_node('Mul', ['_kr_diff', '_kr_diff'], ['_kr_diff_sq']))

    # weighted = lambdas * diff^2  (lambdas broadcasts as (d,))
    nodes.append(oh.make_node(
        'Mul', ['_kr_lambdas', '_kr_diff_sq'], ['_kr_weighted'],
    ))

    # weighted_norms = sum(weighted, axis=2) -> (batch, n_proto)
    nodes.append(oh.make_node(
        'ReduceSum', ['_kr_weighted', '_kr_axis2'],
        ['_kr_weighted_norms'], keepdims=0,
    ))

    # exponent = weighted_norms / (2 sigma^2), as in the model
    nodes.append(oh.make_node(
        'Div', ['_kr_weighted_norms', sigmas_name], ['_kr_exponent'],
    ))
    nodes.append(oh.make_node('Neg', ['_kr_exponent'], ['_kr_scaled']))

    # K = exp(-exponent)
    nodes.append(oh.make_node('Exp', ['_kr_scaled'], ['_kr_K']))

    # 1 - K
    nodes.append(oh.make_node('Sub', ['_kr_one', '_kr_K'], ['_kr_one_minus_K']))

    # 2 * (1 - K)
    nodes.append(oh.make_node(
        'Mul', ['_kr_two', '_kr_one_minus_K'], ['distances_kr'],
    ))

    extra_initializers = [
        oh.make_tensor('_kr_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_kr_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_kr_axis2', TensorProto.INT64, [1], [2]),
        oh.make_tensor('_kr_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_kr_two', TensorProto.FLOAT, [], [2.0]),
    ]
    return nodes, extra_initializers, 'distances_kr', '_kr_exponent'


def _kernel_exponential_onnx(builder, X_name, proto_name, omega_hat_name):
    r"""Exponential kernel distance with learnable transformation.

    .. math::

        \hat\Lambda = \hat\Omega \hat\Omega^T

        d_\kappa^2(x, w) = \exp(x^T \hat\Lambda x)
                          + \exp(w^T \hat\Lambda w)
                          - 2 \exp(x^T \hat\Lambda w)

    Parameters
    ----------
    omega_hat_name : str
        Name of the (n_features, latent_dim) transformation matrix
        initializer.

    Returns
    -------
    nodes, initializers, output_name, winner_name
        Output shapes: (batch, n_proto). ``winner_name`` orders the
        prototypes as the distance does, see
        ``exponential_kernel_winner_score``.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Lambda_hat = omega_hat @ omega_hat^T  -> (d, d)
    nodes.append(oh.make_node(
        'Transpose', [omega_hat_name], ['_ke_omega_hat_T'],
    ))
    nodes.append(oh.make_node(
        'MatMul', [omega_hat_name, '_ke_omega_hat_T'], ['_ke_lambda_hat'],
    ))

    # XL = X @ Lambda_hat -> (batch, d)
    nodes.append(oh.make_node(
        'MatMul', [X_name, '_ke_lambda_hat'], ['_ke_XL'],
    ))

    # xLx = sum(X * XL, axis=1, keepdims=1) -> (batch, 1)
    nodes.append(oh.make_node('Mul', [X_name, '_ke_XL'], ['_ke_X_XL']))
    nodes.append(oh.make_node(
        'ReduceSum', ['_ke_X_XL', '_ke_axis1'],
        ['_ke_xLx'], keepdims=1,
    ))

    # WL = W @ Lambda_hat -> (n_proto, d)
    nodes.append(oh.make_node(
        'MatMul', [proto_name, '_ke_lambda_hat'], ['_ke_WL'],
    ))

    # wLw = sum(W * WL, axis=1, keepdims=1) -> (n_proto, 1)
    nodes.append(oh.make_node('Mul', [proto_name, '_ke_WL'], ['_ke_W_WL']))
    nodes.append(oh.make_node(
        'ReduceSum', ['_ke_W_WL', '_ke_axis1'],
        ['_ke_wLw'], keepdims=1,
    ))

    # wLw_T -> (1, n_proto)
    nodes.append(oh.make_node('Transpose', ['_ke_wLw'], ['_ke_wLw_T']))

    # W^T -> (d, n_proto)
    nodes.append(oh.make_node('Transpose', [proto_name], ['_ke_W_T']))

    # xLw = XL @ W^T -> (batch, n_proto)
    nodes.append(oh.make_node('MatMul', ['_ke_XL', '_ke_W_T'], ['_ke_xLw']))

    # exp terms
    nodes.append(oh.make_node('Exp', ['_ke_xLx'], ['_ke_exp_xLx']))
    nodes.append(oh.make_node('Exp', ['_ke_wLw_T'], ['_ke_exp_wLw']))
    nodes.append(oh.make_node('Exp', ['_ke_xLw'], ['_ke_exp_xLw']))

    # 2 * exp(xLw)
    nodes.append(oh.make_node(
        'Mul', ['_ke_two', '_ke_exp_xLw'], ['_ke_2exp_xLw'],
    ))

    # exp(xLx) + exp(wLw)  (broadcasts: (batch,1) + (1,n_proto) -> (batch,n_proto))
    nodes.append(oh.make_node(
        'Add', ['_ke_exp_xLx', '_ke_exp_wLw'], ['_ke_sum_self'],
    ))

    # dist_raw = sum_self - 2*exp(xLw)
    nodes.append(oh.make_node(
        'Sub', ['_ke_sum_self', '_ke_2exp_xLw'], ['_ke_dist_raw'],
    ))

    # Clip negatives (numerical stability)
    nodes.append(oh.make_node('Relu', ['_ke_dist_raw'], ['distances_ke']))

    # The score of exponential_kernel_winner_score, with a = wLw, b = xLw
    # and expm1(z) = 2 exp(z/2) sinh(z/2)
    g = _ExprGraph('_kw')
    half, two, log2 = g.const(0.5), g.const(2.0), g.const(np.log(2.0))
    a, b = '_ke_wLw_T', '_ke_xLw'
    larger = g.op('Max', a, b)
    small = g.op('Less', larger, g.const(40.0))

    def expm1(z):
        h = g.mul(z, half)
        return g.mul(two, g.op('Exp', h), g.op('Sinh', h))

    limit = g.const(40.0)
    near = g.op('Asinh', g.sub(
        expm1(g.op('Min', a, limit)),
        g.mul(two, expm1(g.op('Min', b, limit)))))
    c = g.add(b, log2)
    gap = g.op('Max', g.op('Abs', g.sub(a, c)),
               g.const(np.finfo(np.float32).eps))
    log_g = g.add(g.op('Max', a, c), g.op('Log', g.neg(expm1(g.neg(gap)))))
    far = g.mul(
        g.op('Where', g.op('Greater', a, c), g.const(1.0), g.const(-1.0)),
        g.add(log_g, log2))
    winner = g.op('Where', small, near, far)
    nodes += g.nodes

    extra_initializers = [
        oh.make_tensor('_ke_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_ke_two', TensorProto.FLOAT, [], [2.0]),
        *g.inits,
    ]
    return nodes, extra_initializers, 'distances_ke', winner


# ---------------------------------------------------------------------------
# Riemannian model builders
# ---------------------------------------------------------------------------


def _riemannian_so_chordal_onnx(X_name, proto_name, n):
    r"""Chordal distance on SO(n): d^2(R,S) = ||R - S||^2_F.

    Input X and prototypes are flattened (batch, n*n) and (p, n*n).
    Reshapes to 3D, broadcasts, computes Frobenius distance matrix.

    Returns
    -------
    nodes, initializers, output_name
        Output shape: (batch, n_proto)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Unsqueeze X -> (batch, 1, n*n)
    nodes.append(oh.make_node(
        'Unsqueeze', [X_name, '_rsc_axis1'], ['_rsc_x_exp'],
    ))
    # Unsqueeze W -> (1, p, n*n)
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_name, '_rsc_axis0'], ['_rsc_w_exp'],
    ))

    # diff = X - W -> (batch, p, n*n)
    nodes.append(oh.make_node(
        'Sub', ['_rsc_x_exp', '_rsc_w_exp'], ['_rsc_diff'],
    ))

    # diff^2
    nodes.append(oh.make_node(
        'Mul', ['_rsc_diff', '_rsc_diff'], ['_rsc_diff_sq'],
    ))

    # ReduceSum over last axis -> (batch, p)
    nodes.append(oh.make_node(
        'ReduceSum', ['_rsc_diff_sq', '_rsc_axis2'],
        ['distances_rsc'], keepdims=0,
    ))

    extra_initializers = [
        oh.make_tensor('_rsc_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_rsc_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_rsc_axis2', TensorProto.INT64, [1], [2]),
    ]
    return nodes, extra_initializers, 'distances_rsc'


def _riemannian_so_tangent_onnx(X_name, proto_name, n, exact=False,
                                frame=False):
    r"""Compute SO(n) tangent vectors at the prototypes.

    First order (``exact=False``): Log_W(X) ~ W @ skew(W^T @ X), with
    skew(A) = (A - A^T) / 2.

    Exact (``exact=True``, n = 2 or 3): Log_W(X) = W @ (phi * skew(W^T @ X)),
    where phi = angle / sin(angle) is a scalar function of trace(W^T @ X).
    This mirrors ``_so_log_map_exact`` in ``riemannian_srng``, including
    the clamp at the cut locus and the series near the identity.

    With ``frame=True`` the output is the coordinates of the tangent
    vector in the orthonormal frame, W^T Log_W(X) / sqrt(2), as in
    ``_tangent_coordinates``: the skew matrix above divided by sqrt(2),
    without the product with W.

    Input X: (batch, n*n), prototypes W: (p, n*n).
    Output tangent: (p, batch, n*n) — ready for downstream metric.

    Returns
    -------
    nodes, initializers, output_name
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Reshape X -> (batch, n, n)
    nodes.append(oh.make_node(
        'Reshape', [X_name, '_rst_x_shape'], ['_rst_X3'],
    ))
    # Reshape W -> (p, n, n)
    nodes.append(oh.make_node(
        'Reshape', [proto_name, '_rst_w_shape'], ['_rst_W3'],
    ))

    # Unsqueeze X -> (batch, 1, n, n)
    nodes.append(oh.make_node(
        'Unsqueeze', ['_rst_X3', '_rst_axis1'], ['_rst_X4'],
    ))
    # Unsqueeze W -> (1, p, n, n)
    nodes.append(oh.make_node(
        'Unsqueeze', ['_rst_W3', '_rst_axis0'], ['_rst_W4'],
    ))

    # W^T: transpose last two dims of W -> (1, p, n, n)
    nodes.append(oh.make_node(
        'Transpose', ['_rst_W4'], ['_rst_Wt'],
        perm=[0, 1, 3, 2],
    ))

    # RtS = W^T @ X -> (batch, p, n, n) via broadcasting
    nodes.append(oh.make_node(
        'MatMul', ['_rst_Wt', '_rst_X4'], ['_rst_RtS'],
    ))

    # RtS^T: transpose last two dims
    nodes.append(oh.make_node(
        'Transpose', ['_rst_RtS'], ['_rst_RtS_T'],
        perm=[0, 1, 3, 2],
    ))

    # skew = (RtS - RtS^T) / 2
    nodes.append(oh.make_node(
        'Sub', ['_rst_RtS', '_rst_RtS_T'], ['_rst_skew_raw'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_rst_skew_raw', '_rst_two'], ['_rst_skew'],
    ))

    skew_name = '_rst_skew'
    exact_initializers = []
    if exact:
        if n not in (2, 3):
            raise NotImplementedError(
                "The exact log map on SO(n) can only be exported for "
                f"n = 2 or 3, got n = {n}."
            )
        phi_nodes, exact_initializers = _so_angle_ratio_onnx('_rst_RtS', n)
        nodes.extend(phi_nodes)
        # skew * phi, phi broadcast over the matrix dimensions
        nodes.append(oh.make_node(
            'Mul', ['_rst_skew', '_rsp_phi4'], ['_rst_skew_exact'],
        ))
        skew_name = '_rst_skew_exact'

    if frame:
        # coordinates = skew / sqrt(2) -> (batch, p, n, n)
        nodes.append(oh.make_node(
            'Div', [skew_name, '_rst_sqrt2'], ['_rst_tangent4d'],
        ))
    else:
        # tangent = W @ skew -> (batch, p, n, n)
        nodes.append(oh.make_node(
            'MatMul', ['_rst_W4', skew_name], ['_rst_tangent4d'],
        ))

    # Reshape tangent -> (batch, p, n*n)
    nodes.append(oh.make_node(
        'Reshape', ['_rst_tangent4d', '_rst_tang_shape'], ['_rst_tangent3d'],
    ))

    # Transpose -> (p, batch, n*n) for downstream metric ops
    nodes.append(oh.make_node(
        'Transpose', ['_rst_tangent3d'], ['tangent_so'],
        perm=[1, 0, 2],
    ))

    extra_initializers = [
        oh.make_tensor('_rst_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_rst_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_rst_x_shape', TensorProto.INT64, [3], [-1, n, n]),
        oh.make_tensor('_rst_w_shape', TensorProto.INT64, [3], [-1, n, n]),
        oh.make_tensor('_rst_tang_shape', TensorProto.INT64, [3],
                       [0, 0, n * n]),
        oh.make_tensor('_rst_two', TensorProto.FLOAT, [], [2.0]),
        oh.make_tensor('_rst_sqrt2', TensorProto.FLOAT, [],
                       [float(np.sqrt(np.float32(2.0)))]),
    ]
    extra_initializers.extend(exact_initializers)
    return nodes, extra_initializers, 'tangent_so'


def _so_angle_ratio_onnx(RtS_name, n):
    r"""phi = angle / sin(angle) for each (sample, prototype) pair on SO(2/3).

    Input ``RtS_name``: W^T @ X of shape (batch, p, n, n).
    Output ``_rsp_phi4``: (batch, p, 1, 1).

    With v = cos^2(angle / 2) = (1 + cos(angle)) / 2 and cos(angle) taken
    from the trace, phi = arccos(sqrt(v)) / sqrt(v (1 - v)). The constants
    and the two branches are those of ``_angle_ratio`` in
    ``riemannian_srng``.

    Returns
    -------
    nodes, initializers
    """
    import onnx.helper as oh
    from onnx import TensorProto

    from prosemble.models.riemannian_srng import (
        _CUT_LOCUS_COS2, _SERIES_COS2,
    )

    nodes = []

    # trace(RtS) -> (batch, p)
    nodes.append(oh.make_node('Mul', [RtS_name, '_rsp_eye'], ['_rsp_diag']))
    nodes.append(oh.make_node(
        'ReduceSum', ['_rsp_diag', '_rsp_axes23'], ['_rsp_trace'], keepdims=0,
    ))

    # v = (1 + cos(angle)) / 2, with cos(angle) = trace / 2 on SO(2)
    # and (trace - 1) / 2 on SO(3)
    nodes.append(oh.make_node(
        'Mul', ['_rsp_trace', '_rsp_v_scale'], ['_rsp_v_scaled'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_rsp_v_scaled', '_rsp_v_shift'], ['_rsp_v_raw'],
    ))
    nodes.append(oh.make_node(
        'Clip', ['_rsp_v_raw', '_rsp_v_min', '_rsp_one'], ['_rsp_v'],
    ))
    nodes.append(oh.make_node(
        'Greater', ['_rsp_v', '_rsp_series_above'], ['_rsp_near_one'],
    ))

    # Series in u = 1 - v near the identity
    nodes.append(oh.make_node('Sub', ['_rsp_one', '_rsp_v'], ['_rsp_u_raw']))
    nodes.append(oh.make_node(
        'Where', ['_rsp_near_one', '_rsp_u_raw', '_rsp_zero'], ['_rsp_u'],
    ))
    acc = '_rsp_c5'
    for i in (4, 3, 2, 1, 0):
        nodes.append(oh.make_node('Mul', ['_rsp_u', acc], [f'_rsp_h{i}_mul']))
        nodes.append(oh.make_node(
            'Add', [f'_rsp_c{i}', f'_rsp_h{i}_mul'], [f'_rsp_h{i}'],
        ))
        acc = f'_rsp_h{i}'
    series = acc

    # Closed form elsewhere
    nodes.append(oh.make_node(
        'Where', ['_rsp_near_one', '_rsp_half', '_rsp_v'], ['_rsp_safe'],
    ))
    nodes.append(oh.make_node('Sqrt', ['_rsp_safe'], ['_rsp_sqrt_safe']))
    nodes.append(oh.make_node('Acos', ['_rsp_sqrt_safe'], ['_rsp_theta']))
    nodes.append(oh.make_node(
        'Sub', ['_rsp_one', '_rsp_safe'], ['_rsp_one_minus'],
    ))
    nodes.append(oh.make_node(
        'Mul', ['_rsp_safe', '_rsp_one_minus'], ['_rsp_prod'],
    ))
    nodes.append(oh.make_node('Sqrt', ['_rsp_prod'], ['_rsp_denom']))
    nodes.append(oh.make_node(
        'Div', ['_rsp_theta', '_rsp_denom'], ['_rsp_closed'],
    ))

    nodes.append(oh.make_node(
        'Where', ['_rsp_near_one', series, '_rsp_closed'], ['_rsp_phi'],
    ))
    nodes.append(oh.make_node(
        'Unsqueeze', ['_rsp_phi', '_rsp_axes23'], ['_rsp_phi4'],
    ))

    # v = trace * scale + shift
    v_scale, v_shift = (0.25, 0.5) if n == 2 else (0.25, 0.25)
    coefficients = [1.0, 2 / 3, 8 / 15, 16 / 35, 128 / 315, 256 / 693]
    initializers = [
        oh.make_tensor('_rsp_eye', TensorProto.FLOAT, [n, n],
                       np.eye(n, dtype=np.float32).flatten().tolist()),
        oh.make_tensor('_rsp_axes23', TensorProto.INT64, [2], [2, 3]),
        oh.make_tensor('_rsp_v_scale', TensorProto.FLOAT, [], [v_scale]),
        oh.make_tensor('_rsp_v_shift', TensorProto.FLOAT, [], [v_shift]),
        oh.make_tensor('_rsp_v_min', TensorProto.FLOAT, [], [_CUT_LOCUS_COS2]),
        oh.make_tensor('_rsp_series_above', TensorProto.FLOAT, [],
                       [_SERIES_COS2]),
        oh.make_tensor('_rsp_zero', TensorProto.FLOAT, [], [0.0]),
        oh.make_tensor('_rsp_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_rsp_one', TensorProto.FLOAT, [], [1.0]),
    ]
    initializers.extend(
        oh.make_tensor(f'_rsp_c{i}', TensorProto.FLOAT, [], [c])
        for i, c in enumerate(coefficients)
    )
    return nodes, initializers


def _riemannian_gr_tangent_onnx(X_name, proto_name, n, k):
    r"""Compute Grassmannian tangent vectors: Log_{Q1}(Q2) = Q2 - Q1(Q1^T Q2).

    Input X: (batch, n*k), prototypes W: (p, n*k).
    Output tangent: (p, batch, n*k) — ready for downstream metric.

    Returns
    -------
    nodes, initializers, output_name
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Reshape X -> (batch, n, k)
    nodes.append(oh.make_node(
        'Reshape', [X_name, '_rgt_x_shape'], ['_rgt_X3'],
    ))
    # Reshape W -> (p, n, k)
    nodes.append(oh.make_node(
        'Reshape', [proto_name, '_rgt_w_shape'], ['_rgt_W3'],
    ))

    # Unsqueeze X -> (batch, 1, n, k)
    nodes.append(oh.make_node(
        'Unsqueeze', ['_rgt_X3', '_rgt_axis1'], ['_rgt_X4'],
    ))
    # Unsqueeze W -> (1, p, n, k)
    nodes.append(oh.make_node(
        'Unsqueeze', ['_rgt_W3', '_rgt_axis0'], ['_rgt_W4'],
    ))

    # W^T: transpose last two dims -> (1, p, k, n)
    nodes.append(oh.make_node(
        'Transpose', ['_rgt_W4'], ['_rgt_Wt'],
        perm=[0, 1, 3, 2],
    ))

    # Q1tQ2 = W^T @ X -> (batch, p, k, k)
    nodes.append(oh.make_node(
        'MatMul', ['_rgt_Wt', '_rgt_X4'], ['_rgt_Q1tQ2'],
    ))

    # proj = W @ Q1tQ2 -> (batch, p, n, k)
    nodes.append(oh.make_node(
        'MatMul', ['_rgt_W4', '_rgt_Q1tQ2'], ['_rgt_proj'],
    ))

    # tangent = X - proj -> (batch, p, n, k)
    nodes.append(oh.make_node(
        'Sub', ['_rgt_X4', '_rgt_proj'], ['_rgt_tangent4d'],
    ))

    # Reshape -> (batch, p, n*k)
    nodes.append(oh.make_node(
        'Reshape', ['_rgt_tangent4d', '_rgt_tang_shape'], ['_rgt_tangent3d'],
    ))

    # Transpose -> (p, batch, n*k)
    nodes.append(oh.make_node(
        'Transpose', ['_rgt_tangent3d'], ['tangent_gr'],
        perm=[1, 0, 2],
    ))

    extra_initializers = [
        oh.make_tensor('_rgt_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_rgt_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_rgt_x_shape', TensorProto.INT64, [3], [-1, n, k]),
        oh.make_tensor('_rgt_w_shape', TensorProto.INT64, [3], [-1, n, k]),
        oh.make_tensor('_rgt_tang_shape', TensorProto.INT64, [3],
                       [0, 0, n * k]),
    ]
    return nodes, extra_initializers, 'tangent_gr'


def _poincare_constants(prototypes):
    """Squared norms and conformal factors of the prototypes, in float32
    as the model computes them."""
    w = np.asarray(prototypes, dtype=np.float32)
    w_sq = np.sum(w ** 2, axis=1, dtype=np.float32)
    lam = (np.float32(2.0)
           / np.maximum(np.float32(1.0) - w_sq, np.finfo(np.float32).eps)).astype(np.float32)
    return w_sq.astype(np.float32), lam


def _poincare_distance_onnx(X_name, proto_name, prototypes):
    r"""Squared geodesic distance in the Poincare ball, (batch, p).

    As ``HyperbolicPoincare.distance``::

        delta = 2 ||x - w||^2 / max((1 - ||x||^2)(1 - ||w||^2), tiny)
        d     = log1p(delta + sqrt(delta (delta + 2)))

    ONNX has no Log1p; ``log1p(z)`` is computed as
    ``log(u) z / (u - 1)`` with ``u = 1 + z``, and as ``z`` where ``u``
    rounds to 1, which keeps the accuracy for small ``z`` and gives
    d(x, x) = 0.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    w = np.asarray(prototypes, dtype=np.float32)
    w_sq = np.sum(w ** 2, axis=1, dtype=np.float32)
    nodes = [
        oh.make_node('Unsqueeze', [X_name, '_pd_axis1'], ['_pd_x3']),
        oh.make_node('Unsqueeze', [proto_name, '_pd_axis0'], ['_pd_w3']),
        oh.make_node('Sub', ['_pd_x3', '_pd_w3'], ['_pd_diff']),
        oh.make_node('Mul', ['_pd_diff', '_pd_diff'], ['_pd_diff2']),
        oh.make_node('ReduceSum', ['_pd_diff2', '_pd_axis2'], ['_pd_diff_sq'],
                     keepdims=0),
        oh.make_node('Mul', [X_name, X_name], ['_pd_x2']),
        oh.make_node('ReduceSum', ['_pd_x2', '_pd_axis1'], ['_pd_x_sq'],
                     keepdims=1),
        oh.make_node('Sub', ['_pd_one', '_pd_x_sq'], ['_pd_x_gap']),
        oh.make_node('Mul', ['_pd_x_gap', '_pd_w_gap'], ['_pd_denom_raw']),
        oh.make_node('Max', ['_pd_denom_raw', '_pd_tiny'], ['_pd_denom']),
        oh.make_node('Mul', ['_pd_diff_sq', '_pd_two'], ['_pd_num']),
        oh.make_node('Div', ['_pd_num', '_pd_denom'], ['_pd_delta']),
        oh.make_node('Add', ['_pd_delta', '_pd_two'], ['_pd_delta2']),
        oh.make_node('Mul', ['_pd_delta', '_pd_delta2'], ['_pd_inside']),
        oh.make_node('Max', ['_pd_inside', '_pd_zero'], ['_pd_inside_pos']),
        oh.make_node('Sqrt', ['_pd_inside_pos'], ['_pd_root']),
        oh.make_node('Add', ['_pd_delta', '_pd_root'], ['_pd_z']),
        # log1p(z)
        oh.make_node('Add', ['_pd_one', '_pd_z'], ['_pd_u']),
        oh.make_node('Sub', ['_pd_u', '_pd_one'], ['_pd_u_minus']),
        oh.make_node('Equal', ['_pd_u_minus', '_pd_zero'], ['_pd_u_is_one']),
        oh.make_node('Where', ['_pd_u_is_one', '_pd_one', '_pd_u_minus'],
                     ['_pd_u_minus_safe']),
        oh.make_node('Log', ['_pd_u'], ['_pd_log_u']),
        oh.make_node('Mul', ['_pd_log_u', '_pd_z'], ['_pd_log_z']),
        oh.make_node('Div', ['_pd_log_z', '_pd_u_minus_safe'], ['_pd_log1p']),
        oh.make_node('Where', ['_pd_u_is_one', '_pd_z', '_pd_log1p'],
                     ['_pd_dist']),
        oh.make_node('Mul', ['_pd_dist', '_pd_dist'], ['distances_pd']),
    ]
    inits = [
        oh.make_tensor('_pd_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_pd_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_pd_axis2', TensorProto.INT64, [1], [2]),
        oh.make_tensor('_pd_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_pd_two', TensorProto.FLOAT, [], [2.0]),
        oh.make_tensor('_pd_zero', TensorProto.FLOAT, [], [0.0]),
        oh.make_tensor('_pd_tiny', TensorProto.FLOAT, [],
                       [float(np.finfo(np.float32).tiny)]),
        oh.make_tensor('_pd_w_gap', TensorProto.FLOAT, [len(w_sq)],
                       (np.float32(1.0) - w_sq).astype(np.float32).tolist()),
    ]
    return nodes, inits, 'distances_pd'


def _poincare_tangent_onnx(X_name, prototypes, frame=False):
    r"""Tangent vectors at the prototypes in the Poincare ball.

    As ``HyperbolicPoincare.log_map``::

        s     = x - w
        gaps  = (1 - ||w||^2) (1 - ||x||^2)
        D     = gaps + ||s||^2
        m     = (-w) (+) x = ((1 - ||w||^2) s - ||s||^2 w) / D
        r     = sqrt(||m||^2 + 1e-16)
        a     = arctanh(r)                          r < 1/2
                log(1 + r) - log(gaps / D) / 2      otherwise
        Log_w(x) = (2 / lambda_w) c m,   c = a / r  (1 where r <= 1e-7)

    With ``frame=True`` the output is multiplied by ``lambda_w``, the
    coordinates in the orthonormal frame (``_tangent_coordinates``).
    The prototypes enter as constants. Output: (p, batch, d).
    """
    import onnx.helper as oh
    from onnx import TensorProto

    w = np.asarray(prototypes, dtype=np.float32)
    p, d = w.shape
    w_sq, lam = _poincare_constants(w)
    two_over_lam = (np.float32(2.0) / lam).astype(np.float32)
    nodes = [
        oh.make_node('Mul', [X_name, X_name], ['_pt_x2']),
        oh.make_node('ReduceSum', ['_pt_x2', '_pt_axis1'], ['_pt_x_sq'],
                     keepdims=1),
        oh.make_node('Sub', ['_pt_one', '_pt_x_sq'], ['_pt_x_gap']),
        # s = x - w: (batch, p, d)
        oh.make_node('Unsqueeze', [X_name, '_pt_axis1'], ['_pt_x3']),
        oh.make_node('Add', ['_pt_x3', '_pt_neg_w3'], ['_pt_s']),
        oh.make_node('Mul', ['_pt_s', '_pt_s'], ['_pt_s2']),
        oh.make_node('ReduceSum', ['_pt_s2', '_pt_axis2'], ['_pt_s_sq3'],
                     keepdims=1),
        # numerator: |s|^2 (-w) + (1 - |w|^2) s
        oh.make_node('Mul', ['_pt_s_sq3', '_pt_neg_w3'], ['_pt_term_a']),
        oh.make_node('Mul', ['_pt_s', '_pt_w_gap3'], ['_pt_term_s']),
        oh.make_node('Add', ['_pt_term_a', '_pt_term_s'], ['_pt_num']),
        # denominator: gaps + |s|^2, and 1 - r^2 = gaps / denominator
        oh.make_node('Mul', ['_pt_x_gap', '_pt_w_gap'], ['_pt_gaps']),
        oh.make_node('Squeeze', ['_pt_s_sq3', '_pt_axis2'], ['_pt_s_sq']),
        oh.make_node('Add', ['_pt_gaps', '_pt_s_sq'], ['_pt_den_raw']),
        oh.make_node('Max', ['_pt_den_raw', '_pt_tiny'], ['_pt_den']),
        oh.make_node('Unsqueeze', ['_pt_den', '_pt_axis2'], ['_pt_den3']),
        oh.make_node('Div', ['_pt_num', '_pt_den3'], ['_pt_m']),
        oh.make_node('Div', ['_pt_gaps', '_pt_den'], ['_pt_1_r2_raw']),
        oh.make_node('Max', ['_pt_1_r2_raw', '_pt_tiny'], ['_pt_1_r2']),
        # r and the arctanh factor
        oh.make_node('Mul', ['_pt_m', '_pt_m'], ['_pt_m2']),
        oh.make_node('ReduceSum', ['_pt_m2', '_pt_axis2'], ['_pt_m_sq'],
                     keepdims=0),
        oh.make_node('Add', ['_pt_m_sq', '_pt_tiny_sq'], ['_pt_r_sq']),
        oh.make_node('Sqrt', ['_pt_r_sq'], ['_pt_r']),
        oh.make_node('Min', ['_pt_r', '_pt_half'], ['_pt_r_clamped']),
        oh.make_node('Atanh', ['_pt_r_clamped'], ['_pt_atanh_near']),
        oh.make_node('Add', ['_pt_one', '_pt_r'], ['_pt_1_r']),
        oh.make_node('Log', ['_pt_1_r'], ['_pt_log_1_r']),
        oh.make_node('Log', ['_pt_1_r2'], ['_pt_log_1_r2']),
        oh.make_node('Mul', ['_pt_log_1_r2', '_pt_half'], ['_pt_half_log']),
        oh.make_node('Sub', ['_pt_log_1_r', '_pt_half_log'], ['_pt_atanh_far']),
        oh.make_node('Less', ['_pt_r', '_pt_half'], ['_pt_near']),
        oh.make_node('Where', ['_pt_near', '_pt_atanh_near', '_pt_atanh_far'],
                     ['_pt_atanh']),
        oh.make_node('Div', ['_pt_atanh', '_pt_r'], ['_pt_ratio']),
        oh.make_node('Greater', ['_pt_r', '_pt_r_min'], ['_pt_r_big']),
        oh.make_node('Where', ['_pt_r_big', '_pt_ratio', '_pt_one'],
                     ['_pt_coeff']),
        oh.make_node('Mul', ['_pt_two_over_lam', '_pt_coeff'], ['_pt_scale']),
        oh.make_node('Unsqueeze', ['_pt_scale', '_pt_axis2'], ['_pt_scale3']),
        oh.make_node('Mul', ['_pt_scale3', '_pt_m'], ['_pt_xi']),
    ]
    out = '_pt_xi'
    if frame:
        nodes.append(oh.make_node('Mul', ['_pt_lam3', '_pt_xi'], ['_pt_coords']))
        out = '_pt_coords'
    nodes.append(oh.make_node('Transpose', [out], ['tangent_pc'], perm=[1, 0, 2]))
    inits = [
        oh.make_tensor('_pt_neg_w3', TensorProto.FLOAT, [1, p, d],
                       (-w).flatten().tolist()),
        oh.make_tensor('_pt_w_gap', TensorProto.FLOAT, [p],
                       (np.float32(1.0) - w_sq).astype(np.float32).tolist()),
        oh.make_tensor('_pt_w_gap3', TensorProto.FLOAT, [1, p, 1],
                       (np.float32(1.0) - w_sq).astype(np.float32).tolist()),
        oh.make_tensor('_pt_two_over_lam', TensorProto.FLOAT, [p],
                       two_over_lam.tolist()),
        oh.make_tensor('_pt_lam3', TensorProto.FLOAT, [1, p, 1], lam.tolist()),
        oh.make_tensor('_pt_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_pt_axis2', TensorProto.INT64, [1], [2]),
        oh.make_tensor('_pt_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_pt_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_pt_tiny', TensorProto.FLOAT, [],
                       [float(np.finfo(np.float32).tiny)]),
        oh.make_tensor('_pt_tiny_sq', TensorProto.FLOAT, [], [1e-16]),
        oh.make_tensor('_pt_r_min', TensorProto.FLOAT, [], [1e-7]),
    ]
    return nodes, inits, 'tangent_pc'


class _ExprGraph:
    """Elementwise ONNX expressions with generated tensor names."""

    def __init__(self, prefix):
        import onnx.helper as oh
        from onnx import TensorProto
        self._oh, self._tp = oh, TensorProto
        self.prefix, self.nodes, self.inits, self._n, self._consts = prefix, [], [], 0, {}

    def _name(self):
        self._n += 1
        return f'{self.prefix}{self._n}'

    def const(self, value):
        value = float(np.float32(value))
        if value not in self._consts:
            name = self._name()
            self.inits.append(self._oh.make_tensor(name, self._tp.FLOAT, [], [value]))
            self._consts[value] = name
        return self._consts[value]

    def op(self, kind, *inputs, **attrs):
        out = self._name()
        self.nodes.append(self._oh.make_node(kind, list(inputs), [out], **attrs))
        return out

    def add(self, *xs):
        out = xs[0]
        for x in xs[1:]:
            out = self.op('Add', out, x)
        return out

    def mul(self, *xs):
        out = xs[0]
        for x in xs[1:]:
            out = self.op('Mul', out, x)
        return out

    def sub(self, a, b):
        return self.op('Sub', a, b)

    def neg(self, a):
        return self.op('Neg', a)


def _spd3_eigenvalues(g, m):
    r"""Eigenvalues of symmetric 3 x 3 matrices from their entries.

    ``m[i][j]`` names tensors of the same shape. The invariants follow
    Habera and Zilian (2026), Algorithms 2, 5 and 8, which avoid the
    cancellation of the classical trigonometric formula when eigenvalues
    coincide (a sample close to a prototype). For a symmetric matrix the
    two factors of their discriminant formula are equal, so
    :math:`\Delta = \sum_i w_i r_i^2`. The term :math:`r_{10}` carries
    :math:`+M_{02}M_{21}d_2`: the paper prints a minus there, with which
    :math:`\Delta \ne 4J_2^3 - 27J_3^2`. The triple angle is taken in
    :math:`[0, \pi]`, the range of the arccos of their Eq. (3), as
    :math:`\arctan(\sqrt{27\Delta} / 27|J_3|)`, mirrored for
    :math:`J_3 < 0`.
    """
    M01, M02, M12 = m[0][1], m[0][2], m[1][2]
    M10, M20, M21 = M01, M02, M12
    d0, d1, d2 = g.sub(m[0][0], m[1][1]), g.sub(m[0][0], m[2][2]), g.sub(m[1][1], m[2][2])
    I1 = g.add(m[0][0], m[1][1], m[2][2])
    # J2 (Algorithm 2)
    sq_diff = g.add(g.mul(d0, d0), g.mul(d1, d1), g.mul(d2, d2))
    J2 = g.add(g.op('Div', sq_diff, g.const(6.0)),
               g.add(g.mul(M01, M10), g.mul(M02, M20), g.mul(M12, M21)))
    # J3 (Algorithm 5)
    t1, t2, t3 = g.add(d1, d2), g.sub(d0, d2), g.sub(g.neg(d0), d1)
    off = g.add(g.mul(M01, M12, M20), g.mul(M02, M10, M21))
    mixed = g.op('Div', g.add(g.mul(M01, M10, t1), g.mul(M02, M20, t2), g.mul(M12, M21, t3)),
                 g.const(3.0))
    J3 = g.sub(g.add(off, mixed), g.op('Div', g.mul(t1, t2, t3), g.const(27.0)))
    # Discriminant (Algorithm 8, symmetric case)
    sq = lambda x: g.mul(x, x)
    r = [
        g.sub(g.mul(M01, M12, M20), g.mul(M02, M10, M21)),
        g.sub(g.add(g.neg(g.mul(M01, M02, d2)), g.mul(sq(M01), M12)), g.mul(sq(M02), M21)),
        g.add(g.sub(g.mul(M01, M21, d1), g.mul(sq(M01), M20)), g.mul(M02, sq(M21))),
        g.sub(g.add(g.mul(M02, M12, d0), g.mul(M01, sq(M12))), g.mul(sq(M02), M10)),
        g.add(g.sub(g.mul(M01, M12, d1), g.mul(M01, M02, M10)), g.mul(M02, M12, M21)),
        g.add(g.sub(g.mul(M02, M21, d0), g.mul(M01, M02, M20)), g.mul(M01, M12, M21)),
        g.sub(g.add(g.neg(g.mul(M02, M10, d2)), g.mul(M01, M10, M12)), g.mul(M02, M12, M20)),
        g.sub(g.add(g.sub(g.mul(M12, d0, d1), g.mul(M02, M10, d1)), g.mul(M01, M10, M12)),
              g.mul(sq(M12), M21)),
        g.sub(g.add(g.sub(g.mul(M12, d0, d1), g.mul(M02, M10, d0)), g.mul(M02, M12, M20)),
              g.mul(sq(M12), M21)),
        g.sub(g.add(g.mul(M01, d1, d2), g.mul(M02, M21, d2), g.mul(M01, M02, M20)),
              g.mul(sq(M01), M10)),
        g.sub(g.add(g.mul(M01, d1, d2), g.mul(M02, M21, d1), g.mul(M01, M12, M21)),
              g.mul(sq(M01), M10)),
        g.sub(g.add(g.neg(g.mul(M02, d0, d2)), g.mul(M01, M12, d0), g.mul(M02, M12, M21)),
              g.mul(sq(M02), M20)),
        g.add(g.sub(g.add(g.mul(M02, d0, d2), g.mul(M01, M12, d2)), g.mul(M01, M02, M10)),
              g.mul(sq(M02), M20)),
        g.sub(g.add(g.sub(g.mul(d0, d1, d2), g.mul(M01, M10, d0)), g.mul(M02, M20, d1)),
              g.mul(M12, M21, d2)),
    ]
    weights = (9, 6, 6, 6, 8, 8, 8, 2, 2, 2, 2, 2, 2, 1)
    delta = g.add(*[g.mul(g.const(w), sq(ri)) for w, ri in zip(weights, r)])
    # Triple angle in [0, pi]
    zero = g.const(0.0)
    root = g.op('Sqrt', g.mul(g.const(27.0), g.op('Max', delta, zero)))
    abs_j3 = g.mul(g.const(27.0), g.op('Abs', J3))
    j3_zero = g.op('Equal', abs_j3, zero)
    ratio = g.op('Div', root, g.op('Where', j3_zero, g.const(1.0), abs_j3))
    half_pi = g.const(np.pi / 2)
    angle = g.op('Where', j3_zero, half_pi, g.op('Atan', ratio))
    angle = g.op('Where', g.op('Less', J3, zero), g.sub(g.const(np.pi), angle), angle)
    scale = g.mul(g.const(2.0), g.op('Sqrt', g.mul(g.const(3.0), g.op('Max', J2, zero))))
    lams = []
    for k in range(3):
        theta = g.op('Div', g.add(angle, g.const(2 * np.pi * k)), g.const(3.0))
        lams.append(g.op('Div', g.add(I1, g.mul(scale, g.op('Cos', theta))), g.const(3.0)))
    return lams


def _spd2_eigenvalues(g, m):
    """Eigenvalues of symmetric 2 x 2 matrices: the mean of the diagonal
    plus or minus sqrt(((a - c) / 2)^2 + b^2)."""
    half = g.const(0.5)
    mean = g.mul(g.add(m[0][0], m[1][1]), half)
    gap = g.mul(g.sub(m[0][0], m[1][1]), half)
    radius = g.op('Sqrt', g.add(g.mul(gap, gap), g.mul(m[0][1], m[0][1])))
    return [g.add(mean, radius), g.sub(mean, radius)]


def _spd_distance_onnx(X_name, prototypes, n):
    r"""Squared affine-invariant distance on SPD(2) and SPD(3), (batch, p).

    :math:`d^2(X, W) = \sum_i \log^2 \lambda_i(W^{-1/2} X W^{-1/2})`. The
    distance is symmetric in its arguments, so the inverse square roots
    of the prototypes, computed once at export as the model computes
    them, serve for every sample. The eigenvalues are bounded below by
    1e-10, as in the model's matrix logarithm.
    """
    import jax.numpy as jnp
    import onnx.helper as oh
    from onnx import TensorProto
    from prosemble.core.manifolds import inv_sqrt_spd

    w = np.asarray(prototypes, dtype=np.float32).reshape(-1, n, n)
    p = w.shape[0]
    w_isqrt = np.stack([np.asarray(inv_sqrt_spd(jnp.asarray(wk))) for wk in w]).astype(np.float32)
    nodes = [
        oh.make_node('Reshape', [X_name, '_spd_x_shape'], ['_spd_X4']),
        oh.make_node('MatMul', ['_spd_W_isqrt', '_spd_X4'], ['_spd_WX']),
        oh.make_node('MatMul', ['_spd_WX', '_spd_W_isqrt'], ['_spd_M_raw']),
        oh.make_node('Transpose', ['_spd_M_raw'], ['_spd_M_t'], perm=[0, 1, 3, 2]),
        oh.make_node('Add', ['_spd_M_raw', '_spd_M_t'], ['_spd_M_2']),
        oh.make_node('Mul', ['_spd_M_2', '_spd_half'], ['_spd_M']),
        oh.make_node('Reshape', ['_spd_M', '_spd_flat_shape'], ['_spd_M_flat']),
    ]
    inits = [
        oh.make_tensor('_spd_x_shape', TensorProto.INT64, [4], [-1, 1, n, n]),
        oh.make_tensor('_spd_flat_shape', TensorProto.INT64, [3], [0, 0, n * n]),
        oh.make_tensor('_spd_W_isqrt', TensorProto.FLOAT, [1, p, n, n],
                       w_isqrt.flatten().tolist()),
        oh.make_tensor('_spd_half', TensorProto.FLOAT, [], [0.5]),
    ]
    m = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            idx = f'_spd_idx_{i}{j}'
            inits.append(oh.make_tensor(idx, TensorProto.INT64, [], [i * n + j]))
            out = f'_spd_m{i}{j}'
            nodes.append(oh.make_node('Gather', ['_spd_M_flat', idx], [out], axis=2))
            m[i][j] = m[j][i] = out

    g = _ExprGraph('_spd_e')
    lams = _spd3_eigenvalues(g, m) if n == 3 else _spd2_eigenvalues(g, m)
    floor = g.const(1e-10)
    logs = [g.op('Log', g.op('Max', lam, floor)) for lam in lams]
    total = g.add(*[g.mul(lg, lg) for lg in logs])
    nodes.extend(g.nodes)
    inits.extend(g.inits)
    nodes.append(oh.make_node('Identity', [total], ['distances_spd']))
    return nodes, inits, 'distances_spd'


def _riemannian_global_omega_onnx(tangent_name, omega_name):
    r"""Global omega metric on pre-computed tangents: d^2 = ||tangent @ Omega||^2.

    Input tangent: (p, batch, d_flat), omega: (d_flat, latent_dim).
    Output: (batch, p) distances.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # MatMul: (p, batch, d) @ (d, l) -> (p, batch, l)
    nodes.append(oh.make_node(
        'MatMul', [tangent_name, omega_name], ['_rgo_projected'],
    ))

    # projected^2
    nodes.append(oh.make_node(
        'Mul', ['_rgo_projected', '_rgo_projected'], ['_rgo_proj_sq'],
    ))

    # ReduceSum over latent axis=2 -> (p, batch)
    nodes.append(oh.make_node(
        'ReduceSum', ['_rgo_proj_sq', '_rgo_axis2'],
        ['_rgo_dist_t'], keepdims=0,
    ))

    # Transpose -> (batch, p)
    nodes.append(oh.make_node(
        'Transpose', ['_rgo_dist_t'], ['distances_rgo'],
        perm=[1, 0],
    ))

    extra_initializers = [
        oh.make_tensor('_rgo_axis2', TensorProto.INT64, [1], [2]),
    ]
    return nodes, extra_initializers, 'distances_rgo'


def _riemannian_local_omega_onnx(tangent_name, omegas_name):
    r"""Per-prototype omega metric: d^2_k = ||tangent_k @ Omega_k||^2.

    Input tangent: (p, batch, d_flat), omegas: (p, d_flat, latent_dim).
    Output: (batch, p) distances.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Batched MatMul: (p, batch, d) @ (p, d, l) -> (p, batch, l)
    nodes.append(oh.make_node(
        'MatMul', [tangent_name, omegas_name], ['_rlo_projected'],
    ))

    # projected^2
    nodes.append(oh.make_node(
        'Mul', ['_rlo_projected', '_rlo_projected'], ['_rlo_proj_sq'],
    ))

    # ReduceSum over latent axis=2 -> (p, batch)
    nodes.append(oh.make_node(
        'ReduceSum', ['_rlo_proj_sq', '_rlo_axis2'],
        ['_rlo_dist_t'], keepdims=0,
    ))

    # Transpose -> (batch, p)
    nodes.append(oh.make_node(
        'Transpose', ['_rlo_dist_t'], ['distances_rlo'],
        perm=[1, 0],
    ))

    extra_initializers = [
        oh.make_tensor('_rlo_axis2', TensorProto.INT64, [1], [2]),
    ]
    return nodes, extra_initializers, 'distances_rlo'


def _riemannian_tangent_subspace_onnx(tangent_name, omegas_name, bound=None):
    r"""Tangent subspace distance: d^2 = ||(I - Omega_k Omega_k^T) tangent_k||^2.

    Input tangent: (p, batch, d_flat), omegas: (p, d_flat, s).
    Output: (batch, p) distances. With ``bound`` the coefficients of the
    projection are clipped to [-bound, bound] (restricted tangent distance).
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []

    # Step 1: Project onto subspace
    # proj = (p, batch, d) @ (p, d, s) -> (p, batch, s)
    nodes.append(oh.make_node(
        'MatMul', [tangent_name, omegas_name], ['_rts_proj'],
    ))

    # Step 2: Transpose omegas -> (p, s, d)
    nodes.append(oh.make_node(
        'Transpose', [omegas_name], ['_rts_omegas_T'],
        perm=[0, 2, 1],
    ))

    coefficients = '_rts_proj'
    if bound is not None:
        nodes.append(oh.make_node(
            'Clip', ['_rts_proj', '_rts_clip_min', '_rts_clip_max'],
            ['_rts_proj_clipped'],
        ))
        coefficients = '_rts_proj_clipped'

    # recon = (p, batch, s) @ (p, s, d) -> (p, batch, d)
    nodes.append(oh.make_node(
        'MatMul', [coefficients, '_rts_omegas_T'], ['_rts_recon'],
    ))

    # Step 3: residual = tangent - recon
    nodes.append(oh.make_node(
        'Sub', [tangent_name, '_rts_recon'], ['_rts_residual'],
    ))

    # residual^2
    nodes.append(oh.make_node(
        'Mul', ['_rts_residual', '_rts_residual'], ['_rts_res_sq'],
    ))

    # ReduceSum over features axis=2 -> (p, batch)
    nodes.append(oh.make_node(
        'ReduceSum', ['_rts_res_sq', '_rts_axis2'],
        ['_rts_dist_t'], keepdims=0,
    ))

    # Transpose -> (batch, p)
    nodes.append(oh.make_node(
        'Transpose', ['_rts_dist_t'], ['distances_rts'],
        perm=[1, 0],
    ))

    extra_initializers = [
        oh.make_tensor('_rts_axis2', TensorProto.INT64, [1], [2]),
    ]
    if bound is not None:
        extra_initializers += [
            oh.make_tensor('_rts_clip_min', TensorProto.FLOAT, [], [-float(bound)]),
            oh.make_tensor('_rts_clip_max', TensorProto.FLOAT, [], [float(bound)]),
        ]
    return nodes, extra_initializers, 'distances_rts'


def _export_riemannian_onnx(model, batch_size, opset_version, path,
                            reject_threshold=None):
    """Export a Riemannian supervised model to ONNX.

    Distance models (RiemannianSRNG, RiemannianRSLVQ, OCRiemannianRSLVQ):
    chordal distance on SO(n), geodesic distance in the Poincare ball and
    on SPD(2) and SPD(3).
    Tangent-space models (RiemannianSMNG/SLNG/STNG, RiemannianMRSLVQ):
    the tangent vector, or its coordinates in the orthonormal frame, on
    SO(n), the Grassmannian or the Poincare ball, followed by the metric.
    The hard models decide by the closest prototype; the soft models use
    the decision of their Euclidean forms, with the reject option.
    """
    import onnx
    import onnx.helper as oh
    from onnx import TensorProto

    from prosemble.core.manifolds import SO, SPD, Grassmannian
    from prosemble.models.oc_soft_mixin import OneClassSoftMixin
    from prosemble.models.riemannian_matrix_rslvq import RiemannianMRSLVQ
    from prosemble.models.riemannian_smng import RiemannianSMNG
    from prosemble.models.soft_mixin import SoftAssignmentMixin

    manifold = model.manifold
    is_so = isinstance(manifold, SO)
    is_gr = isinstance(manifold, Grassmannian)
    is_soft = isinstance(model, SoftAssignmentMixin)
    is_one_class = isinstance(model, OneClassSoftMixin)
    model_name = type(model).__name__

    if reject_threshold is not None and (is_one_class or not is_soft):
        raise ValueError(
            "reject_threshold is not supported for "
            f"{model_name}: its exported graph has no confidence output."
        )

    point_shape = tuple(manifold.point_shape)
    n_features = int(np.prod(point_shape))
    batch_dim = batch_size if batch_size > 0 else 'batch'
    input_shape = [batch_dim, n_features]

    all_nodes = []
    initializers = []

    # Prototypes (flattened manifold points)
    prototypes = np.asarray(model.prototypes_, dtype=np.float32)
    initializers.append(
        oh.make_tensor(
            'prototypes', TensorProto.FLOAT,
            list(prototypes.shape), prototypes.flatten().tolist(),
        ),
    )

    # --- Distance computation ---
    if not isinstance(model, (RiemannianSMNG, RiemannianMRSLVQ)):
        if is_so:
            # Chordal distance: ||X - W||^2_F on the flattened matrices
            nodes, extra_inits, dist_out = _riemannian_so_chordal_onnx(
                'X', 'prototypes', manifold.n,
            )
        elif isinstance(manifold, SPD):
            nodes, extra_inits, dist_out = _spd_distance_onnx(
                'X', prototypes, manifold.n,
            )
        else:  # Poincare ball
            nodes, extra_inits, dist_out = _poincare_distance_onnx(
                'X', 'prototypes', prototypes,
            )
        all_nodes.extend(nodes)
        initializers.extend(extra_inits)

    else:
        # Tangent-space models: tangent vectors first, then the metric.
        # RiemannianMRSLVQ measures in the orthonormal frame.
        exact = getattr(model, 'log_map', 'first_order') == 'exact'
        frame = (isinstance(model, RiemannianMRSLVQ)
                 or getattr(model, 'tangent_norm', 'ambient') == 'manifold')
        if is_so:
            n = manifold.n
            if exact and n not in (2, 3):
                raise NotImplementedError(
                    "ONNX export of the exact log map is available on SO(2) "
                    f"and SO(3) only, not on SO({n}). It needs an "
                    "eigendecomposition, which ONNX does not provide. Train "
                    "the model with log_map='first_order' to export it."
                )
            tang_nodes, tang_inits, tangent_out = _riemannian_so_tangent_onnx(
                'X', 'prototypes', n, exact=exact, frame=frame,
            )
        elif is_gr:
            if exact:
                raise NotImplementedError(
                    "ONNX export of the exact log map is not available on "
                    "the Grassmannian: it needs a singular value "
                    "decomposition, which ONNX does not provide. Train the "
                    "model with log_map='first_order' to export it."
                )
            # The frame coordinates on the Grassmannian are the vector itself
            tang_nodes, tang_inits, tangent_out = _riemannian_gr_tangent_onnx(
                'X', 'prototypes', manifold.n, manifold.k,
            )
        else:  # Poincare ball, where the log map is exact either way
            tang_nodes, tang_inits, tangent_out = _poincare_tangent_onnx(
                'X', prototypes, frame=frame,
            )
        all_nodes.extend(tang_nodes)
        initializers.extend(tang_inits)

        # Apply metric based on model variant
        if isinstance(model, RiemannianMRSLVQ):
            name, attr = 'omega', model._metric_attr
        elif model_name == 'RiemannianSMNG':
            name, attr = 'omega', 'omega_'
        else:  # RiemannianSLNG, RiemannianSTNG
            name, attr = 'omegas', 'omegas_'
        omega = np.asarray(getattr(model, attr), dtype=np.float32)
        initializers.append(
            oh.make_tensor(
                name, TensorProto.FLOAT,
                list(omega.shape), omega.flatten().tolist(),
            ),
        )
        if model_name == 'RiemannianSTNG':
            met_nodes, met_inits, dist_out = _riemannian_tangent_subspace_onnx(
                tangent_out, 'omegas',
                bound=getattr(model, 'subspace_bound', None),
            )
        elif name == 'omegas':
            met_nodes, met_inits, dist_out = _riemannian_local_omega_onnx(
                tangent_out, 'omegas',
            )
        else:
            met_nodes, met_inits, dist_out = _riemannian_global_omega_onnx(
                tangent_out, 'omega',
            )
        all_nodes.extend(met_nodes)
        initializers.extend(met_inits)

    # --- Decision ---
    if is_one_class:
        comp_nodes, comp_inits = _oc_soft_nce_onnx(dist_out, model)
        output_dtype = TensorProto.INT32
    elif is_soft:
        comp_nodes, comp_inits = _gaussian_mixture_decision_onnx(
            dist_out, model, reject_threshold)
        output_dtype = TensorProto.INT64
    else:
        proto_labels = _class_labels(model, model.prototype_labels_)
        initializers.append(
            oh.make_tensor(
                'proto_labels', TensorProto.INT64,
                list(proto_labels.shape), proto_labels.flatten().tolist(),
            ),
        )
        comp_nodes, comp_inits = _wtac_onnx_nodes(dist_out, 'proto_labels')
        output_dtype = TensorProto.INT64
    all_nodes.extend(comp_nodes)
    initializers.extend(comp_inits)

    # --- Build graph ---
    X_input = oh.make_tensor_value_info('X', TensorProto.FLOAT, input_shape)
    outputs = [oh.make_tensor_value_info(
        'predictions', output_dtype, [batch_dim],
    )]
    if reject_threshold is not None:
        outputs.append(oh.make_tensor_value_info(
            'confidence', TensorProto.FLOAT, [batch_dim],
        ))

    graph = oh.make_graph(
        all_nodes,
        'prosemble_riemannian_predict',
        [X_input],
        outputs,
        initializer=initializers,
    )

    onnx_model = oh.make_model(graph, opset_imports=[
        oh.make_opsetid('', opset_version),
    ])
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)

    if path is not None:
        onnx.save(onnx_model, path)

    return onnx_model


def _soft_dtw_onnx(X_name, prototypes, gamma, band):
    """Soft-DTW from each input series to each prototype, as
    ``prosemble.core.soft_dtw.soft_dtw_matrix`` computes it.

    ``X_name`` holds series of shape (batch, n, C), of any length n, and
    ``prototypes`` has shape (P, m, C). The recursion runs as an ONNX
    ``Scan`` over the n + m - 1 anti-diagonals :math:`i + j = k` of the
    cost matrix, updating a whole diagonal per step; the indices of each
    diagonal and the Sakoe-Chiba band are computed inside the step, so the
    graph size does not depend on the lengths. The soft minimum subtracts
    the smallest of its three arguments before the exponentials.

    Returns (nodes, initializers, output name) with output (batch, P).
    """
    import onnx.helper as oh
    from onnx import TensorProto, numpy_helper
    from prosemble.core.soft_dtw import _BIG

    P, m, C = prototypes.shape
    big = float(np.float32(_BIG))
    F, I64 = TensorProto.FLOAT, TensorProto.INT64
    T = lambda name, a: numpy_helper.from_array(np.asarray(a), name)

    inits = [
        T('_sd_W', prototypes.astype(np.float32)[None, :, None, :, :]),   # 1 P 1 m C
        T('_sd_ax13', np.array([1, 3], np.int64)),
        T('_sd_flat', np.array([0, 0, -1], np.int64)),
        T('_sd_ax4', np.array([4], np.int64)),
        T('_sd_ax2', np.array([2], np.int64)),
        T('_sd_0', np.array(0, np.int64)),
        T('_sd_1', np.array(1, np.int64)),
        T('_sd_m', np.array(m, np.int64)),
        T('_sd_mm1', np.array(m - 1, np.int64)),
        T('_sd_s0', np.array([0], np.int64)),
        T('_sd_s1', np.array([1], np.int64)),
        T('_sd_sm1', np.array([-1], np.int64)),
        T('_sd_big', np.array(big, np.float32)),
        T('_sd_zero', np.array(0.0, np.float32)),
        T('_sd_ninvg', np.array(-1.0 / gamma, np.float32)),
        T('_sd_gamma', np.array(gamma, np.float32)),
    ]
    nodes = [
        # Ground cost: squared Euclidean distance of time points, (B, P, n, m)
        oh.make_node('Unsqueeze', [X_name, '_sd_ax13'], ['_sd_X5']),      # B 1 n 1 C
        oh.make_node('Sub', ['_sd_X5', '_sd_W'], ['_sd_diff']),
        oh.make_node('Mul', ['_sd_diff', '_sd_diff'], ['_sd_sq']),
        oh.make_node('ReduceSum', ['_sd_sq', '_sd_ax4'], ['_sd_cost'], keepdims=0),
        oh.make_node('Reshape', ['_sd_cost', '_sd_flat'], ['_sd_costf']),  # B P n*m
        # n, the input length; rows 0..n-1; diagonals 0..n+m-2
        oh.make_node('Shape', [X_name], ['_sd_shape']),
        oh.make_node('Gather', ['_sd_shape', '_sd_1'], ['_sd_n']),
        oh.make_node('Sub', ['_sd_n', '_sd_1'], ['_sd_nm1']),
        oh.make_node('Add', ['_sd_n', '_sd_mm1'], ['_sd_K']),
        oh.make_node('Range', ['_sd_0', '_sd_n', '_sd_1'], ['_sd_rows']),
        oh.make_node('Range', ['_sd_0', '_sd_K', '_sd_1'], ['_sd_ks']),
        # Start: every entry at the large value, shape (B, P, n)
        oh.make_node('Gather', ['_sd_costf', '_sd_rows'], ['_sd_cn'], axis=2),
        oh.make_node('Mul', ['_sd_cn', '_sd_zero'], ['_sd_zn']),
        oh.make_node('Add', ['_sd_zn', '_sd_big'], ['_sd_init']),
    ]

    # One step of the recursion, for diagonal k (rows i, columns k - i)
    step = [
        oh.make_node('Sub', ['k', '_sd_rows'], ['cols']),
        oh.make_node('GreaterOrEqual', ['cols', '_sd_0'], ['ge0']),
        oh.make_node('Less', ['cols', '_sd_m'], ['ltL']),
        oh.make_node('And', ['ge0', 'ltL'], ['valid0']),
    ]
    valid = 'valid0'
    if band is not None:
        # |i / (n - 1) - j / (m - 1)| <= band, in float32 as the model has it
        inits.append(T('_sd_den_m', np.array(max(m - 1, 1), np.float32)))
        inits.append(T('_sd_band', np.array(band, np.float32)))
        nodes += [
            oh.make_node('Max', ['_sd_nm1', '_sd_1'], ['_sd_den_n_i']),
            oh.make_node('Cast', ['_sd_den_n_i'], ['_sd_den_n'], to=F),
        ]
        step += [
            oh.make_node('Cast', ['_sd_rows'], ['rows_f'], to=F),
            oh.make_node('Cast', ['cols'], ['cols_f'], to=F),
            oh.make_node('Div', ['rows_f', '_sd_den_n'], ['rows_s']),
            oh.make_node('Div', ['cols_f', '_sd_den_m'], ['cols_s']),
            oh.make_node('Sub', ['rows_s', 'cols_s'], ['off']),
            oh.make_node('Abs', ['off'], ['aoff']),
            oh.make_node('LessOrEqual', ['aoff', '_sd_band'], ['inband']),
            oh.make_node('And', ['valid0', 'inband'], ['valid1']),
        ]
        valid = 'valid1'
    step += [
        oh.make_node('Clip', ['cols', '_sd_0', '_sd_mm1'], ['colc']),
        oh.make_node('Mul', ['_sd_rows', '_sd_m'], ['rowoff']),
        oh.make_node('Add', ['rowoff', 'colc'], ['flat']),
        oh.make_node('Gather', ['_sd_costf', 'flat'], ['vals'], axis=2),   # B P n
        # R_{-1,-1} = 0 above the first diagonal, the large value elsewhere
        oh.make_node('Equal', ['k', '_sd_0'], ['first']),
        oh.make_node('Where', ['first', '_sd_zero', '_sd_big'], ['corner']),
        oh.make_node('Slice', ['last', '_sd_s0', '_sd_s1', '_sd_ax2'], ['col0']),
        oh.make_node('Mul', ['col0', '_sd_zero'], ['zcol']),
        oh.make_node('Add', ['zcol', 'corner'], ['cornercol']),
        oh.make_node('Add', ['zcol', '_sd_big'], ['bigcol']),
        oh.make_node('Slice', ['before', '_sd_s0', '_sd_sm1', '_sd_ax2'], ['bhead']),
        oh.make_node('Slice', ['last', '_sd_s0', '_sd_sm1', '_sd_ax2'], ['lhead']),
        oh.make_node('Concat', ['cornercol', 'bhead'], ['dg'], axis=2),    # R_{i-1, j-1}
        oh.make_node('Concat', ['bigcol', 'lhead'], ['up'], axis=2),       # R_{i-1, j}
        # soft minimum of (dg, up, last), shifted by the smallest
        oh.make_node('Min', ['dg', 'up', 'last'], ['m']),
        oh.make_node('Sub', ['dg', 'm'], ['a1']),
        oh.make_node('Sub', ['up', 'm'], ['b1']),
        oh.make_node('Sub', ['last', 'm'], ['c1']),
        oh.make_node('Mul', ['a1', '_sd_ninvg'], ['a2']),
        oh.make_node('Mul', ['b1', '_sd_ninvg'], ['b2']),
        oh.make_node('Mul', ['c1', '_sd_ninvg'], ['c2']),
        oh.make_node('Exp', ['a2'], ['ea']),
        oh.make_node('Exp', ['b2'], ['eb']),
        oh.make_node('Exp', ['c2'], ['ec']),
        oh.make_node('Sum', ['ea', 'eb', 'ec'], ['es']),
        oh.make_node('Log', ['es'], ['les']),
        oh.make_node('Mul', ['les', '_sd_gamma'], ['gles']),
        oh.make_node('Sub', ['m', 'gles'], ['best']),
        oh.make_node('Add', ['vals', 'best'], ['cand']),
        oh.make_node('Where', [valid, 'cand', '_sd_big'], ['current']),
        oh.make_node('Identity', ['last'], ['before_out']),
        oh.make_node('Identity', ['current'], ['last_out']),
    ]
    body = oh.make_graph(
        step, 'soft_dtw_step',
        [oh.make_tensor_value_info('before', F, None),
         oh.make_tensor_value_info('last', F, None),
         oh.make_tensor_value_info('k', I64, [])],
        [oh.make_tensor_value_info('before_out', F, None),
         oh.make_tensor_value_info('last_out', F, None)],
    )
    nodes += [
        oh.make_node('Scan', ['_sd_init', '_sd_init', '_sd_ks'],
                     ['_sd_before', '_sd_final'], num_scan_inputs=1, body=body),
        oh.make_node('Gather', ['_sd_final', '_sd_nm1'], ['_sd_out'], axis=2),
    ]
    return nodes, inits, '_sd_out'


def _export_soft_dtw_onnx(model, batch_size, opset_version, path,
                          reject_threshold=None):
    """Export SoftDTWRSLVQ or SoftDTWMRSLVQ to ONNX.

    The component scores are :math:`-D(x, w_k) / 2\\sigma^2` with
    :math:`D(x, w) = \\operatorname{sdtw}_\\gamma(x, w)
    - \\tfrac12 \\operatorname{sdtw}_\\gamma(w, w)`, as in the model:
    the term :math:`\\tfrac12 \\operatorname{sdtw}_\\gamma(x, x)` is the
    same for every prototype and cancels. The prototype terms, and for
    SoftDTWMRSLVQ the projected prototypes, are computed at export with
    the model's own functions. The input holds series of any length, as
    for ``predict``. The decision and the reject option are those of the
    other soft models.
    """
    import jax
    import onnx
    import onnx.helper as oh
    from onnx import TensorProto, numpy_helper
    from prosemble.core.soft_dtw import soft_dtw
    from prosemble.models.soft_mixin import SoftMetricMixin

    params = model._fitted_params()
    gamma, band, C = float(model.gamma), model.band, int(model.n_channels)
    batch_dim = batch_size if batch_size > 0 else 'batch'

    nodes = []
    inits = [numpy_helper.from_array(np.array([0, -1, C], np.int64), '_sd_series')]
    nodes.append(oh.make_node('Reshape', ['X', '_sd_series'], ['_sd_x']))
    series = '_sd_x'
    if isinstance(model, SoftMetricMixin):
        omega = model._normalised_map(params[model._metric_key])
        protos = model._series(params['prototypes']) @ omega
        inits.append(numpy_helper.from_array(
            np.asarray(omega, dtype=np.float32), '_sd_omega'))
        nodes.append(oh.make_node('MatMul', ['_sd_x', '_sd_omega'], ['_sd_xp']))
        series = '_sd_xp'
    else:
        protos = model._series(params['prototypes'])
    own = np.asarray(jax.vmap(lambda w: soft_dtw(w, w, gamma, band))(protos),
                     dtype=np.float32)
    protos = np.asarray(protos, dtype=np.float32)

    sd_nodes, sd_inits, cross = _soft_dtw_onnx(series, protos, gamma, band)
    nodes += sd_nodes
    inits += sd_inits
    inits.append(numpy_helper.from_array(0.5 * own, '_sd_half_own'))
    nodes.append(oh.make_node('Sub', [cross, '_sd_half_own'], ['distances_sdtw']))

    head_nodes, head_inits = _gaussian_mixture_decision_onnx(
        'distances_sdtw', model, reject_threshold)
    nodes += head_nodes
    inits += head_inits

    outputs = [oh.make_tensor_value_info('predictions', TensorProto.INT64, [batch_dim])]
    if reject_threshold is not None:
        outputs.append(oh.make_tensor_value_info(
            'confidence', TensorProto.FLOAT, [batch_dim]))
    graph = oh.make_graph(
        nodes, 'prosemble_soft_dtw_predict',
        [oh.make_tensor_value_info('X', TensorProto.FLOAT, [batch_dim, 'n_values'])],
        outputs, initializer=inits)
    onnx_model = oh.make_model(graph, opset_imports=[
        oh.make_opsetid('', opset_version)])
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)
    if path is not None:
        onnx.save(onnx_model, path)
    return onnx_model


# ---------------------------------------------------------------------------
# Competition / decision builders
# ---------------------------------------------------------------------------

def _wtac_onnx_nodes(dist_name, proto_labels_name, winner_name=None):
    """WTAC: predictions = proto_labels[argmin(distances, axis=1)].

    ``winner_name`` names a tensor that orders the prototypes as the
    distances do and on which the winner is taken instead (the exponent
    of a Gaussian kernel distance, which does not saturate).
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    # ArgMin over prototypes axis
    nodes.append(oh.make_node(
        'ArgMin', [winner_name or dist_name], ['_winners'],
        axis=1, keepdims=0,
    ))
    # Flatten winners for Gather
    nodes.append(oh.make_node('Cast', ['_winners'], ['_winners_i64'], to=TensorProto.INT64))
    # Gather labels
    nodes.append(oh.make_node(
        'Gather', [proto_labels_name, '_winners_i64'], ['predictions'],
        axis=0,
    ))
    return nodes, []


def _wtac_with_rejection_onnx_nodes(dist_name, proto_labels_name, threshold,
                                    winner_name=None):
    """WTAC with reject option: confidence-based rejection.

    Computes:
        winner_label = proto_labels[argmin(distances, axis=1)]
        d_plus = min distance to same-class prototype (winner's class)
        d_minus = min distance to different-class prototype
        confidence = (d_minus - d_plus) / (d_minus + d_plus + eps)
        predictions = where(confidence >= threshold, winner_label, -1)

    Outputs two tensors: 'predictions' (INT64) and 'confidence' (FLOAT).
    The winner is taken on ``winner_name`` if given, see
    :func:`_wtac_onnx_nodes`.
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    # Constants
    inits.extend([
        oh.make_tensor('_rej_eps', TensorProto.FLOAT, [], [1e-10]),
        oh.make_tensor('_rej_threshold', TensorProto.FLOAT, [], [float(threshold)]),
        oh.make_tensor('_rej_inf', TensorProto.FLOAT, [], [1e30]),
        oh.make_tensor('_rej_neg_one', TensorProto.INT64, [], [-1]),
    ])

    # Step 1: winner_idx = argmin(distances, axis=1) → (batch,)
    nodes.append(oh.make_node(
        'ArgMin', [winner_name or dist_name], ['_rej_winner_idx'],
        axis=1, keepdims=0,
    ))
    nodes.append(oh.make_node(
        'Cast', ['_rej_winner_idx'], ['_rej_winner_idx_i64'],
        to=TensorProto.INT64,
    ))

    # Step 2: winner_label = proto_labels[winner_idx] → (batch,)
    nodes.append(oh.make_node(
        'Gather', [proto_labels_name, '_rej_winner_idx_i64'], ['_rej_winner_label'],
        axis=0,
    ))

    # Step 3: Build same-class mask
    # Unsqueeze winner_label to (batch, 1) for broadcasting
    nodes.append(oh.make_node(
        'Unsqueeze', ['_rej_winner_label', '_rej_unsqueeze_axis'], ['_rej_winner_label_2d'],
    ))
    inits.append(
        oh.make_tensor('_rej_unsqueeze_axis', TensorProto.INT64, [1], [1]),
    )
    # Unsqueeze proto_labels to (1, n_protos) for broadcasting
    nodes.append(oh.make_node(
        'Unsqueeze', [proto_labels_name, '_rej_unsqueeze_axis0'], ['_rej_proto_labels_2d'],
    ))
    inits.append(
        oh.make_tensor('_rej_unsqueeze_axis0', TensorProto.INT64, [1], [0]),
    )
    # same_mask = (winner_label == proto_labels) → (batch, n_protos)
    nodes.append(oh.make_node(
        'Equal', ['_rej_winner_label_2d', '_rej_proto_labels_2d'], ['_rej_same_mask'],
    ))
    # diff_mask = NOT same_mask
    nodes.append(oh.make_node(
        'Not', ['_rej_same_mask'], ['_rej_diff_mask'],
    ))

    # Step 4: d_plus = min(where(same_mask, distances, INF), axis=1)
    # Use Add with large constant to create INF-filled tensor matching dist shape
    # Where broadcasts scalars automatically against the mask shape
    nodes.append(oh.make_node(
        'Where', ['_rej_same_mask', dist_name, '_rej_inf'],
        ['_rej_dist_same'],
    ))
    nodes.append(oh.make_node(
        'ReduceMin', ['_rej_dist_same'], ['_rej_d_plus'],
        axes=[1], keepdims=0,
    ))

    # Step 5: d_minus = min(where(diff_mask, distances, INF), axis=1)
    nodes.append(oh.make_node(
        'Where', ['_rej_diff_mask', dist_name, '_rej_inf'],
        ['_rej_dist_diff'],
    ))
    nodes.append(oh.make_node(
        'ReduceMin', ['_rej_dist_diff'], ['_rej_d_minus'],
        axes=[1], keepdims=0,
    ))

    # Step 6: confidence = (d_minus - d_plus) / (d_minus + d_plus + eps)
    nodes.append(oh.make_node(
        'Sub', ['_rej_d_minus', '_rej_d_plus'], ['_rej_numerator'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_rej_d_minus', '_rej_d_plus'], ['_rej_denom_raw'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_rej_denom_raw', '_rej_eps'], ['_rej_denominator'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_rej_numerator', '_rej_denominator'], ['confidence'],
    ))

    # Step 7: predictions = where(confidence >= threshold, winner_label, -1)
    nodes.append(oh.make_node(
        'GreaterOrEqual', ['confidence', '_rej_threshold'], ['_rej_accept_mask'],
    ))
    # Where broadcasts scalar _rej_neg_one against _rej_winner_label shape
    nodes.append(oh.make_node(
        'Where', ['_rej_accept_mask', '_rej_winner_label', '_rej_neg_one'],
        ['predictions'],
    ))

    return nodes, inits


def _argmin_onnx_nodes(dist_name):
    """Unsupervised: predictions = argmin(distances, axis=1)."""
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    nodes.append(oh.make_node(
        'ArgMin', [dist_name], ['_predictions_raw'],
        axis=1, keepdims=0,
    ))
    nodes.append(oh.make_node(
        'Cast', ['_predictions_raw'], ['predictions'],
        to=TensorProto.INT64,
    ))
    return nodes, []


def _oc_hard_nearest_onnx(dist_name, model, winner_name=None):
    """One-class hard nearest decision.

    The nearest prototype is taken on ``winner_name`` if given, see
    :func:`_wtac_onnx_nodes`.

    decision_function:
        nearest_idx = argmin(distances)
        d_nearest = distances[nearest_idx]
        theta_nearest = thetas[nearest_idx]
        mu = (d - theta) / (d + theta + eps)
        score = 1 - sigmoid(beta * mu)
    predict:
        score >= 0.5 -> target_label, else non_target_label
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    beta = float(model.beta)
    target = int(model._target_label)
    non_target = int(model._non_target_label)
    thetas = np.asarray(model.thetas_).astype(np.float32)

    # Constants
    inits.extend([
        oh.make_tensor('_oc_thetas', TensorProto.FLOAT,
                        list(thetas.shape), thetas.flatten().tolist()),
        oh.make_tensor('_oc_beta', TensorProto.FLOAT, [], [beta]),
        oh.make_tensor('_oc_eps', TensorProto.FLOAT, [], [1e-10]),
        oh.make_tensor('_oc_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_oc_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_oc_target', TensorProto.INT32, [], [target]),
        oh.make_tensor('_oc_non_target', TensorProto.INT32, [], [non_target]),
        oh.make_tensor('_oc_axis1', TensorProto.INT64, [1], [1]),
    ])

    # nearest_idx = ArgMin(distances, axis=1)  -> (n,)
    nodes.append(oh.make_node(
        'ArgMin', [winner_name or dist_name], ['_oc_nearest_idx'],
        axis=1, keepdims=0,
    ))

    # Cast to int64 for indexing
    nodes.append(oh.make_node(
        'Cast', ['_oc_nearest_idx'], ['_oc_nearest_i64'],
        to=TensorProto.INT64,
    ))

    # d_nearest via GatherElements: need indices as (n, 1) for axis=1
    nodes.append(oh.make_node(
        'Unsqueeze', ['_oc_nearest_i64', '_oc_axis1'], ['_oc_idx_2d'],
    ))
    nodes.append(oh.make_node(
        'GatherElements', [dist_name, '_oc_idx_2d'], ['_oc_d_2d'],
        axis=1,
    ))
    # Squeeze back to (n,)
    nodes.append(oh.make_node(
        'Squeeze', ['_oc_d_2d', '_oc_axis1'], ['_oc_d_nearest'],
    ))

    # theta_nearest = Gather(thetas, nearest_idx)  -> (n,)
    nodes.append(oh.make_node(
        'Gather', ['_oc_thetas', '_oc_nearest_i64'], ['_oc_theta_nearest'],
        axis=0,
    ))

    # mu = (d - theta) / (d + theta + eps)
    nodes.append(oh.make_node(
        'Sub', ['_oc_d_nearest', '_oc_theta_nearest'], ['_oc_num'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_oc_d_nearest', '_oc_theta_nearest'], ['_oc_den_raw'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_oc_den_raw', '_oc_eps'], ['_oc_den'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_oc_num', '_oc_den'], ['_oc_mu'],
    ))

    # score = 1 - sigmoid(beta * mu)
    nodes.append(oh.make_node(
        'Mul', ['_oc_beta', '_oc_mu'], ['_oc_beta_mu'],
    ))
    nodes.append(oh.make_node(
        'Sigmoid', ['_oc_beta_mu'], ['_oc_sig'],
    ))
    nodes.append(oh.make_node(
        'Sub', ['_oc_one', '_oc_sig'], ['_oc_score'],
    ))

    # predictions = Where(score >= 0.5, target, non_target)
    nodes.append(oh.make_node(
        'GreaterOrEqual', ['_oc_score', '_oc_half'], ['_oc_mask'],
    ))
    nodes.append(oh.make_node(
        'Where', ['_oc_mask', '_oc_target', '_oc_non_target'], ['predictions'],
    ))

    return nodes, inits


def _oc_gaussian_soft_onnx(dist_name, model):
    """One-class Gaussian soft-weighted decision.

    decision_function:
        weights = softmax(-distances / (2*sigma^2))
        mu_k = (distances - thetas) / (distances + thetas + eps)
        weighted_mu = sum(weights * mu_k, axis=1)
        score = 1 - sigmoid(beta * weighted_mu)
    predict:
        score >= 0.5 -> target_label, else non_target_label
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    beta = float(model.beta)
    sigma = float(model.sigma)
    target = int(model._target_label)
    non_target = int(model._non_target_label)
    thetas = np.asarray(model.thetas_).astype(np.float32)
    two_sigma_sq = 2.0 * sigma * sigma

    inits.extend([
        oh.make_tensor('_gs_thetas', TensorProto.FLOAT,
                        list(thetas.shape), thetas.flatten().tolist()),
        oh.make_tensor('_gs_beta', TensorProto.FLOAT, [], [beta]),
        oh.make_tensor('_gs_eps', TensorProto.FLOAT, [], [1e-10]),
        oh.make_tensor('_gs_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_gs_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_gs_neg_inv_2s2', TensorProto.FLOAT, [],
                        [-1.0 / two_sigma_sq]),
        oh.make_tensor('_gs_target', TensorProto.INT32, [], [target]),
        oh.make_tensor('_gs_non_target', TensorProto.INT32, [], [non_target]),
        oh.make_tensor('_gs_axis1', TensorProto.INT64, [1], [1]),
    ])

    # Gaussian weights = softmax(-d / (2*sigma^2), axis=1)
    nodes.append(oh.make_node(
        'Mul', [dist_name, '_gs_neg_inv_2s2'], ['_gs_logits'],
    ))
    nodes.append(oh.make_node(
        'Softmax', ['_gs_logits'], ['_gs_weights'],
        axis=1,
    ))

    # Per-prototype mu_k = (d - theta) / (d + theta + eps)
    # thetas broadcast: (K,) -> (1, K) via Unsqueeze
    nodes.append(oh.make_node(
        'Unsqueeze', ['_gs_thetas', '_gs_axis1'], ['_gs_thetas_r1'],
    ))
    # Reshape to row: remove batch dim from Unsqueeze result
    # Actually Unsqueeze at axis=0 gives (1, K) — let's use axis=0
    # We need (1, K) for broadcasting with (n, K) distances
    # Fix: Unsqueeze thetas at axis=0 instead
    inits.append(
        oh.make_tensor('_gs_axis0', TensorProto.INT64, [1], [0]),
    )
    # Remove the axis=1 unsqueeze for thetas, use axis=0
    nodes.pop()  # remove the wrong Unsqueeze
    nodes.append(oh.make_node(
        'Unsqueeze', ['_gs_thetas', '_gs_axis0'], ['_gs_thetas_2d'],
    ))

    nodes.append(oh.make_node(
        'Sub', [dist_name, '_gs_thetas_2d'], ['_gs_num'],
    ))
    nodes.append(oh.make_node(
        'Add', [dist_name, '_gs_thetas_2d'], ['_gs_den_raw'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_gs_den_raw', '_gs_eps'], ['_gs_den'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_gs_num', '_gs_den'], ['_gs_mu_k'],
    ))

    # weighted_mu = sum(weights * mu_k, axis=1)
    nodes.append(oh.make_node(
        'Mul', ['_gs_weights', '_gs_mu_k'], ['_gs_w_mu'],
    ))
    nodes.append(oh.make_node(
        'ReduceSum', ['_gs_w_mu', '_gs_axis1'], ['_gs_weighted_mu'],
        keepdims=0,
    ))

    # score = 1 - sigmoid(beta * weighted_mu)
    nodes.append(oh.make_node(
        'Mul', ['_gs_beta', '_gs_weighted_mu'], ['_gs_beta_mu'],
    ))
    nodes.append(oh.make_node(
        'Sigmoid', ['_gs_beta_mu'], ['_gs_sig'],
    ))
    nodes.append(oh.make_node(
        'Sub', ['_gs_one', '_gs_sig'], ['_gs_score'],
    ))

    # predictions
    nodes.append(oh.make_node(
        'GreaterOrEqual', ['_gs_score', '_gs_half'], ['_gs_mask'],
    ))
    nodes.append(oh.make_node(
        'Where', ['_gs_mask', '_gs_target', '_gs_non_target'], ['predictions'],
    ))

    return nodes, inits


def _oc_gaussian_ng_onnx(dist_name, model, n_proto):
    """One-class Gaussian+NG soft-weighted decision.

    Same as Gaussian Soft, but weights = Gaussian × NG rank weights
    (normalized), using the converged gamma_.

    NG rank weights:
        order = argsort(distances)
        ranks = argsort(order)  # inverse permutation
        h = exp(-ranks / gamma)
        h_norm = h / sum(h)
    Combined: combined = gauss * h_norm (re-normalized)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    beta = float(model.beta)
    sigma = float(model.sigma)
    gamma = float(model.gamma_)
    target = int(model._target_label)
    non_target = int(model._non_target_label)
    thetas = np.asarray(model.thetas_).astype(np.float32)
    two_sigma_sq = 2.0 * sigma * sigma
    K = n_proto

    # Range [0, 1, ..., K-1] for ScatterElements
    range_K = np.arange(K, dtype=np.int64)

    inits.extend([
        oh.make_tensor('_gn_thetas', TensorProto.FLOAT,
                        list(thetas.shape), thetas.flatten().tolist()),
        oh.make_tensor('_gn_beta', TensorProto.FLOAT, [], [beta]),
        oh.make_tensor('_gn_eps', TensorProto.FLOAT, [], [1e-10]),
        oh.make_tensor('_gn_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_gn_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_gn_neg_inv_2s2', TensorProto.FLOAT, [],
                        [-1.0 / two_sigma_sq]),
        oh.make_tensor('_gn_neg_inv_gamma', TensorProto.FLOAT, [],
                        [-1.0 / (gamma + 1e-10)]),
        oh.make_tensor('_gn_target', TensorProto.INT32, [], [target]),
        oh.make_tensor('_gn_non_target', TensorProto.INT32, [], [non_target]),
        oh.make_tensor('_gn_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_gn_axis1', TensorProto.INT64, [1], [1]),
        oh.make_tensor('_gn_K', TensorProto.INT64, [1], [K]),
        oh.make_tensor('_gn_range_K', TensorProto.INT64, [K],
                        range_K.tolist()),
    ])

    # --- Gaussian weights ---
    nodes.append(oh.make_node(
        'Mul', [dist_name, '_gn_neg_inv_2s2'], ['_gn_logits'],
    ))
    nodes.append(oh.make_node(
        'Softmax', ['_gn_logits'], ['_gn_gauss'],
        axis=1,
    ))

    # --- NG rank weights ---
    # TopK to get argsort (ascending = smallest first)
    nodes.append(oh.make_node(
        'TopK', [dist_name, '_gn_K'], ['_gn_sorted_vals', '_gn_sorted_idx'],
        largest=0, sorted=1,
    ))

    # Compute ranks via ScatterElements:
    # ranks[i, sorted_idx[i,j]] = j
    # Create (n, K) of zeros, then scatter range_K into it
    # First, get the shape of distances for creating zeros
    nodes.append(oh.make_node(
        'Shape', [dist_name], ['_gn_dist_shape'],
    ))
    nodes.append(oh.make_node(
        'ConstantOfShape', ['_gn_dist_shape'], ['_gn_zeros'],
        value=oh.make_tensor('', TensorProto.INT64, [1], [0]),
    ))

    # Expand range_K to (n, K): first Unsqueeze to (1, K), then Expand
    nodes.append(oh.make_node(
        'Unsqueeze', ['_gn_range_K', '_gn_axis0'], ['_gn_range_2d'],
    ))
    nodes.append(oh.make_node(
        'Expand', ['_gn_range_2d', '_gn_dist_shape'], ['_gn_range_expanded'],
    ))

    # ScatterElements: zeros[i, sorted_idx[i,j]] = range_expanded[i,j] = j
    nodes.append(oh.make_node(
        'ScatterElements', ['_gn_zeros', '_gn_sorted_idx', '_gn_range_expanded'],
        ['_gn_ranks_i64'],
        axis=1,
    ))

    # Cast ranks to float
    nodes.append(oh.make_node(
        'Cast', ['_gn_ranks_i64'], ['_gn_ranks'],
        to=TensorProto.FLOAT,
    ))

    # h = exp(-ranks / gamma) = exp(ranks * neg_inv_gamma)
    nodes.append(oh.make_node(
        'Mul', ['_gn_ranks', '_gn_neg_inv_gamma'], ['_gn_h_logits'],
    ))
    nodes.append(oh.make_node(
        'Exp', ['_gn_h_logits'], ['_gn_h'],
    ))

    # h_norm = h / sum(h, axis=1, keepdims=1)
    nodes.append(oh.make_node(
        'ReduceSum', ['_gn_h', '_gn_axis1'], ['_gn_h_sum'],
        keepdims=1,
    ))
    nodes.append(oh.make_node(
        'Add', ['_gn_h_sum', '_gn_eps'], ['_gn_h_sum_eps'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_gn_h', '_gn_h_sum_eps'], ['_gn_h_norm'],
    ))

    # --- Combined weights ---
    nodes.append(oh.make_node(
        'Mul', ['_gn_gauss', '_gn_h_norm'], ['_gn_combined_raw'],
    ))
    nodes.append(oh.make_node(
        'ReduceSum', ['_gn_combined_raw', '_gn_axis1'], ['_gn_comb_sum'],
        keepdims=1,
    ))
    nodes.append(oh.make_node(
        'Add', ['_gn_comb_sum', '_gn_eps'], ['_gn_comb_sum_eps'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_gn_combined_raw', '_gn_comb_sum_eps'], ['_gn_combined'],
    ))

    # --- Per-prototype mu_k ---
    nodes.append(oh.make_node(
        'Unsqueeze', ['_gn_thetas', '_gn_axis0'], ['_gn_thetas_2d'],
    ))
    nodes.append(oh.make_node(
        'Sub', [dist_name, '_gn_thetas_2d'], ['_gn_num'],
    ))
    nodes.append(oh.make_node(
        'Add', [dist_name, '_gn_thetas_2d'], ['_gn_den_raw'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_gn_den_raw', '_gn_eps'], ['_gn_den'],
    ))
    nodes.append(oh.make_node(
        'Div', ['_gn_num', '_gn_den'], ['_gn_mu_k'],
    ))

    # weighted_mu = sum(combined * mu_k, axis=1)
    nodes.append(oh.make_node(
        'Mul', ['_gn_combined', '_gn_mu_k'], ['_gn_w_mu'],
    ))
    nodes.append(oh.make_node(
        'ReduceSum', ['_gn_w_mu', '_gn_axis1'], ['_gn_weighted_mu'],
        keepdims=0,
    ))

    # score = 1 - sigmoid(beta * weighted_mu)
    nodes.append(oh.make_node(
        'Mul', ['_gn_beta', '_gn_weighted_mu'], ['_gn_beta_mu'],
    ))
    nodes.append(oh.make_node(
        'Sigmoid', ['_gn_beta_mu'], ['_gn_sig'],
    ))
    nodes.append(oh.make_node(
        'Sub', ['_gn_one', '_gn_sig'], ['_gn_score'],
    ))

    # predictions
    nodes.append(oh.make_node(
        'GreaterOrEqual', ['_gn_score', '_gn_half'], ['_gn_mask'],
    ))
    nodes.append(oh.make_node(
        'Where', ['_gn_mask', '_gn_target', '_gn_non_target'], ['predictions'],
    ))

    return nodes, inits


def _svqocc_onnx(dist_name, model, n_proto):
    """SVQ-OCC decision: response probability × Heaviside sigmoid.

    decision_function:
        if gaussian: p_k = softmax(-gamma_resp * distances)
        elif student_t: p_k = normalize((1 + d/nu)^(-(nu+1)/2))
        else: p_k = 1/K
        heaviside = sigmoid((thetas - distances) / sigma)
        score = clip(sum(p_k * heaviside), 0, 1)
    predict:
        score >= 0.5 -> target_label, else non_target_label
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    sigma = float(model.sigma)
    target = int(model._target_label)
    non_target = int(model._non_target_label)
    thetas = np.asarray(model.thetas_).astype(np.float32)
    response_type = model.response_type
    K = n_proto

    inits.extend([
        oh.make_tensor('_sv_thetas', TensorProto.FLOAT,
                        list(thetas.shape), thetas.flatten().tolist()),
        oh.make_tensor('_sv_inv_sigma', TensorProto.FLOAT, [],
                        [1.0 / (sigma + 1e-10)]),
        oh.make_tensor('_sv_zero', TensorProto.FLOAT, [], [0.0]),
        oh.make_tensor('_sv_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_sv_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_sv_target', TensorProto.INT32, [], [target]),
        oh.make_tensor('_sv_non_target', TensorProto.INT32, [], [non_target]),
        oh.make_tensor('_sv_axis0', TensorProto.INT64, [1], [0]),
        oh.make_tensor('_sv_axis1', TensorProto.INT64, [1], [1]),
    ])

    # --- Response probability p_k ---
    if response_type == 'gaussian':
        gamma_resp = float(model.gamma_resp)
        inits.append(
            oh.make_tensor('_sv_neg_gamma', TensorProto.FLOAT, [],
                            [-gamma_resp]),
        )
        nodes.append(oh.make_node(
            'Mul', [dist_name, '_sv_neg_gamma'], ['_sv_resp_logits'],
        ))
        nodes.append(oh.make_node(
            'Softmax', ['_sv_resp_logits'], ['_sv_p_k'],
            axis=1,
        ))
    elif response_type == 'student_t':
        nu = float(model.nu)
        exponent = -(nu + 1.0) / 2.0
        inits.extend([
            oh.make_tensor('_sv_inv_nu', TensorProto.FLOAT, [], [1.0 / nu]),
            oh.make_tensor('_sv_exponent', TensorProto.FLOAT, [], [exponent]),
            oh.make_tensor('_sv_eps', TensorProto.FLOAT, [], [1e-10]),
        ])
        # (1 + d/nu)
        nodes.append(oh.make_node(
            'Mul', [dist_name, '_sv_inv_nu'], ['_sv_d_over_nu'],
        ))
        nodes.append(oh.make_node(
            'Add', ['_sv_one', '_sv_d_over_nu'], ['_sv_base'],
        ))
        # base^exponent
        nodes.append(oh.make_node(
            'Pow', ['_sv_base', '_sv_exponent'], ['_sv_p_unnorm'],
        ))
        # normalize
        nodes.append(oh.make_node(
            'ReduceSum', ['_sv_p_unnorm', '_sv_axis1'], ['_sv_p_sum'],
            keepdims=1,
        ))
        nodes.append(oh.make_node(
            'Add', ['_sv_p_sum', '_sv_eps'], ['_sv_p_sum_eps'],
        ))
        nodes.append(oh.make_node(
            'Div', ['_sv_p_unnorm', '_sv_p_sum_eps'], ['_sv_p_k'],
        ))
    else:  # uniform
        inv_K = 1.0 / K
        inits.append(
            oh.make_tensor('_sv_inv_K', TensorProto.FLOAT, [], [inv_K]),
        )
        # Broadcast scalar to (n, K) via Mul with ones-like distances
        # Use: p_k = distances * 0 + inv_K (broadcasts correctly)
        nodes.append(oh.make_node(
            'Mul', [dist_name, '_sv_zero'], ['_sv_zeros_nk'],
        ))
        nodes.append(oh.make_node(
            'Add', ['_sv_zeros_nk', '_sv_inv_K'], ['_sv_p_k'],
        ))

    # --- Heaviside sigmoid ---
    # heaviside = sigmoid((thetas - distances) / sigma)
    nodes.append(oh.make_node(
        'Unsqueeze', ['_sv_thetas', '_sv_axis0'], ['_sv_thetas_2d'],
    ))
    nodes.append(oh.make_node(
        'Sub', ['_sv_thetas_2d', dist_name], ['_sv_theta_minus_d'],
    ))
    nodes.append(oh.make_node(
        'Mul', ['_sv_theta_minus_d', '_sv_inv_sigma'], ['_sv_heav_input'],
    ))
    nodes.append(oh.make_node(
        'Sigmoid', ['_sv_heav_input'], ['_sv_heaviside'],
    ))

    # --- Responsibility = p_k * heaviside ---
    nodes.append(oh.make_node(
        'Mul', ['_sv_p_k', '_sv_heaviside'], ['_sv_responsibility'],
    ))

    # --- Score = clip(sum(responsibility, axis=1), 0, 1) ---
    nodes.append(oh.make_node(
        'ReduceSum', ['_sv_responsibility', '_sv_axis1'], ['_sv_raw_score'],
        keepdims=0,
    ))
    nodes.append(oh.make_node(
        'Clip', ['_sv_raw_score', '_sv_zero', '_sv_one'], ['_sv_score'],
    ))

    # --- Predictions ---
    nodes.append(oh.make_node(
        'GreaterOrEqual', ['_sv_score', '_sv_half'], ['_sv_mask'],
    ))
    nodes.append(oh.make_node(
        'Where', ['_sv_mask', '_sv_target', '_sv_non_target'], ['predictions'],
    ))

    return nodes, inits


def _cbc_onnx(dist_name, model):
    """CBC reasoning decision.

    decision:
        detections = exp(-distances / (2 * sigma^2))
        A = clip(reasonings[:, :, 0], 0, 1)
        B = clip(reasonings[:, :, 1], 0, 1)
        pk = A, nk = (1 - A) * B
        probs = (detections @ (pk - nk) + sum(nk)) / (sum(pk + nk) + eps)
        predictions = argmax(probs, axis=1)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    sigma_sq = float(model.sigma) ** 2

    # Pre-compute CBC reasoning constants
    reasonings = np.asarray(model.reasonings_, dtype=np.float32)
    A = np.clip(reasonings[:, :, 0], 0, 1)
    B = np.clip(reasonings[:, :, 1], 0, 1)
    pk = A
    nk = (1.0 - A) * B
    pk_minus_nk = (pk - nk).astype(np.float32)      # (n_comp, n_classes)
    sum_nk = np.sum(nk, axis=0).astype(np.float32)   # (n_classes,)
    denom = (np.sum(pk + nk, axis=0) + 1e-8).astype(np.float32)

    inits.extend([
        oh.make_tensor('_cbc_scale', TensorProto.FLOAT, [],
                        [-1.0 / (2.0 * sigma_sq)]),
        oh.make_tensor('_cbc_pk_nk', TensorProto.FLOAT,
                        list(pk_minus_nk.shape),
                        pk_minus_nk.flatten().tolist()),
        oh.make_tensor('_cbc_sum_nk', TensorProto.FLOAT,
                        list(sum_nk.shape), sum_nk.flatten().tolist()),
        oh.make_tensor('_cbc_denom', TensorProto.FLOAT,
                        list(denom.shape), denom.flatten().tolist()),
    ])

    # Gaussian similarity: detections = exp(-d / (2*sigma^2))
    nodes.append(oh.make_node(
        'Mul', [dist_name, '_cbc_scale'], ['_cbc_logits'],
    ))
    nodes.append(oh.make_node(
        'Exp', ['_cbc_logits'], ['_cbc_detections'],
    ))

    # numerator = detections @ (pk - nk) + sum(nk)
    nodes.append(oh.make_node(
        'MatMul', ['_cbc_detections', '_cbc_pk_nk'], ['_cbc_matmul'],
    ))
    nodes.append(oh.make_node(
        'Add', ['_cbc_matmul', '_cbc_sum_nk'], ['_cbc_numerator'],
    ))

    # probs = numerator / denominator
    nodes.append(oh.make_node(
        'Div', ['_cbc_numerator', '_cbc_denom'], ['_cbc_probs'],
    ))

    # predictions = argmax(probs, axis=1)
    nodes.append(oh.make_node(
        'ArgMax', ['_cbc_probs'], ['_cbc_preds_raw'],
        axis=1, keepdims=0,
    ))
    # class index -> the label predict() returns
    n_columns = int(pk.shape[1])
    labels = np.arange(n_columns)
    if len(getattr(model, 'classes_', ())) == n_columns:
        labels = _class_labels(model, labels)
    inits.append(oh.make_tensor(
        '_cbc_classes', TensorProto.INT64, [n_columns], labels.tolist(),
    ))
    nodes.append(oh.make_node(
        'Gather', ['_cbc_classes', '_cbc_preds_raw'], ['predictions'],
    ))

    return nodes, inits


def _fuzzy_membership_argmax_onnx(prefix, powered_name):
    """Normalise ``powered`` over the clusters and take the cluster of
    largest membership, as ``predict`` of the possibilistic fuzzy models
    does: u = powered / sum(powered, axis=1); predictions = argmax(u)."""
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = [
        oh.make_node('ReduceSum', [powered_name, f'{prefix}_axis1'],
                     [f'{prefix}_row_sum'], keepdims=1),
        oh.make_node('Div', [powered_name, f'{prefix}_row_sum'],
                     [f'{prefix}_U']),
        oh.make_node('ArgMax', [f'{prefix}_U'], [f'{prefix}_preds_raw'],
                     axis=1, keepdims=0),
        oh.make_node('Cast', [f'{prefix}_preds_raw'], ['predictions'],
                     to=TensorProto.INT64),
    ]
    inits = [oh.make_tensor(f'{prefix}_axis1', TensorProto.INT64, [1], [1])]
    return nodes, inits


def _ipcm_onnx(dist_name, model):
    """IPCM decision: the cluster of largest membership, from the
    typicalities of the fitted centroids, as in ``IPCM.predict``.

    decision:
        D = max(distances, 1e-10)
        T = 1 / (1 + (D / gamma)^(1 / (m_p - 1)))
        U ~ (T^(m_p - 1) / D)^(1 / (m_f - 1)), rows sum to 1
        predictions = argmax(U, axis=1)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    gamma = np.asarray(model.gamma_, dtype=np.float32)
    m_p = float(model.tipifier)
    m_f = float(model.fuzzifier)

    inits = [
        oh.make_tensor('_ipcm_gamma', TensorProto.FLOAT, list(gamma.shape),
                       gamma.flatten().tolist()),
        oh.make_tensor('_ipcm_eps', TensorProto.FLOAT, [], [1e-10]),
        oh.make_tensor('_ipcm_one', TensorProto.FLOAT, [], [1.0]),
        oh.make_tensor('_ipcm_t_power', TensorProto.FLOAT, [],
                       [1.0 / (m_p - 1.0)]),
        oh.make_tensor('_ipcm_tp_minus_1', TensorProto.FLOAT, [],
                       [m_p - 1.0]),
        oh.make_tensor('_ipcm_u_power', TensorProto.FLOAT, [],
                       [1.0 / (m_f - 1.0)]),
    ]
    nodes = [
        # D = max(D, 1e-10)
        oh.make_node('Max', [dist_name, '_ipcm_eps'], ['_ipcm_D']),
        # T = 1 / (1 + (D / gamma)^(1/(m_p-1)))
        oh.make_node('Div', ['_ipcm_D', '_ipcm_gamma'], ['_ipcm_ratio']),
        oh.make_node('Pow', ['_ipcm_ratio', '_ipcm_t_power'],
                     ['_ipcm_ratio_pow']),
        oh.make_node('Add', ['_ipcm_one', '_ipcm_ratio_pow'],
                     ['_ipcm_t_den']),
        oh.make_node('Div', ['_ipcm_one', '_ipcm_t_den'], ['_ipcm_T']),
        # base = T^(m_p-1) / D
        oh.make_node('Pow', ['_ipcm_T', '_ipcm_tp_minus_1'], ['_ipcm_T_pow']),
        oh.make_node('Div', ['_ipcm_one', '_ipcm_D'], ['_ipcm_inv_D']),
        oh.make_node('Mul', ['_ipcm_inv_D', '_ipcm_T_pow'], ['_ipcm_base']),
        # powered = base^(1/(m_f-1))
        oh.make_node('Pow', ['_ipcm_base', '_ipcm_u_power'],
                     ['_ipcm_powered']),
    ]
    arg_nodes, arg_inits = _fuzzy_membership_argmax_onnx(
        '_ipcm', '_ipcm_powered')
    return nodes + arg_nodes, inits + arg_inits


def _ipcm2_onnx(dist_name, model):
    """IPCM2 decision: the cluster of largest typicality, as in
    ``IPCM2.predict``: predictions = argmin(D / gamma, axis=1).
    """
    import onnx.helper as oh
    from onnx import TensorProto

    gamma = np.asarray(model.gamma_, dtype=np.float32)
    inits = [oh.make_tensor('_ipcm2_gamma', TensorProto.FLOAT,
                            list(gamma.shape), gamma.flatten().tolist())]
    nodes = [oh.make_node('Div', [dist_name, '_ipcm2_gamma'],
                          ['_ipcm2_ratio'])]
    arg_nodes, arg_inits = _argmin_onnx_nodes('_ipcm2_ratio')
    return nodes + arg_nodes, inits + arg_inits


def _plvq_onnx(dist_name, model):
    """PLVQ Gaussian mixture soft assignment decision.

    decision:
        logits = -distances / (2 * sigma^2)
        probs = softmax(logits, axis=1)
        class_probs = probs @ class_mask   (aggregate per class)
        predictions = argmax(class_probs, axis=1)
    """
    import onnx.helper as oh
    from onnx import TensorProto

    nodes = []
    inits = []

    sigma_sq = float(model.sigma) ** 2
    proto_labels = np.asarray(model.prototype_labels_, dtype=np.int64)
    n_proto = len(proto_labels)
    n_classes = int(model.n_classes_)

    # Pre-compute class mask: M[j, c] = 1 if prototype j belongs to class c
    class_mask = np.zeros((n_proto, n_classes), dtype=np.float32)
    for j, c in enumerate(proto_labels):
        class_mask[j, int(c)] = 1.0

    inits.extend([
        oh.make_tensor('_plvq_scale', TensorProto.FLOAT, [],
                        [-1.0 / (2.0 * sigma_sq)]),
        oh.make_tensor('_plvq_mask', TensorProto.FLOAT,
                        list(class_mask.shape),
                        class_mask.flatten().tolist()),
    ])

    # logits = -d / (2*sigma^2)
    nodes.append(oh.make_node(
        'Mul', [dist_name, '_plvq_scale'], ['_plvq_logits'],
    ))

    # probs = softmax(logits, axis=1)
    nodes.append(oh.make_node(
        'Softmax', ['_plvq_logits'], ['_plvq_probs'],
        axis=1,
    ))

    # class_probs = probs @ class_mask  -> (batch, n_classes)
    nodes.append(oh.make_node(
        'MatMul', ['_plvq_probs', '_plvq_mask'], ['_plvq_class_probs'],
    ))

    # predictions = argmax(class_probs, axis=1)
    nodes.append(oh.make_node(
        'ArgMax', ['_plvq_class_probs'], ['_plvq_preds_raw'],
        axis=1, keepdims=0,
    ))
    # class index -> the label predict() returns
    n_columns = n_classes
    labels = np.arange(n_columns)
    if len(getattr(model, 'classes_', ())) == n_columns:
        labels = _class_labels(model, labels)
    inits.append(oh.make_tensor(
        '_plvq_classes', TensorProto.INT64, [n_columns], labels.tolist(),
    ))
    nodes.append(oh.make_node(
        'Gather', ['_plvq_classes', '_plvq_preds_raw'], ['predictions'],
    ))

    return nodes, inits


def _gaussian_mixture_decision_onnx(dist_name, model, reject_threshold=None,
                                    winner_name=None):
    """Decision of the soft models with a fixed width (RSLVQ, SLVQ, their
    matrix and neural gas forms), as ``predict`` and
    ``predict_with_rejection`` make it.

    Computes::

        P(c | x)  = softmax(-d / 2 sigma^2) @ M     M[k, c] = 1 if c(k) = c
        class     = c(argmin_k d_k)                 decision_rule='nearest'
                  = argmax_c P(c | x)               decision_rule='posterior'
        predictions = classes_[class]

    With ``reject_threshold`` the graph also outputs
    ``confidence = P(class | x)``, the posterior of the returned label,
    and ``predictions`` is -1 where it is below the threshold.
    """
    import onnx.helper as oh
    from onnx import TensorProto
    from prosemble.models.decision_rule import check_decision_rule

    from prosemble.models.soft_mixin import SoftAssignmentMixin
    rule = check_decision_rule(model.decision_rule)
    # The newer soft models learn their width and can be calibrated: the
    # label uses the trained posterior, the confidence the calibrated one,
    # as in predict and predict_with_rejection.
    soft = isinstance(model, SoftAssignmentMixin)
    sigma = float(model.sigma_) if soft else float(model.sigma)
    temperature = getattr(model, 'temperature_', None) if soft else None
    proto_labels = np.asarray(model.prototype_labels_, dtype=np.int64)
    n_classes = int(model.n_classes_)
    class_mask = np.zeros((len(proto_labels), n_classes), dtype=np.float32)
    class_mask[np.arange(len(proto_labels)), proto_labels] = 1.0
    labels = _class_labels(model, np.arange(n_classes))

    inits = [
        oh.make_tensor('_gm_scale', TensorProto.FLOAT, [],
                       [-1.0 / (2.0 * sigma ** 2)]),
        oh.make_tensor('_gm_mask', TensorProto.FLOAT, list(class_mask.shape),
                       class_mask.flatten().tolist()),
        oh.make_tensor('_gm_classes', TensorProto.INT64, [n_classes],
                       labels.tolist()),
    ]
    nodes = [
        oh.make_node('Mul', [dist_name, '_gm_scale'], ['_gm_logits']),
        oh.make_node('Softmax', ['_gm_logits'], ['_gm_probs'], axis=1),
        oh.make_node('MatMul', ['_gm_probs', '_gm_mask'], ['_gm_class_probs']),
    ]
    if rule == 'nearest':
        inits.append(oh.make_tensor('_gm_proto_class', TensorProto.INT64,
                                    [len(proto_labels)], proto_labels.tolist()))
        nodes += [
            oh.make_node('ArgMin', [winner_name or dist_name], ['_gm_winner'],
                         axis=1, keepdims=0),
            oh.make_node('Gather', ['_gm_proto_class', '_gm_winner'],
                         ['_gm_class']),
        ]
    else:
        nodes.append(oh.make_node('ArgMax', ['_gm_class_probs'], ['_gm_class'],
                                  axis=1, keepdims=0))
    label_out = 'predictions' if reject_threshold is None else '_gm_label'
    nodes.append(oh.make_node('Gather', ['_gm_classes', '_gm_class'], [label_out]))
    if reject_threshold is None:
        return nodes, inits

    inits += [
        oh.make_tensor('_gm_column', TensorProto.INT64, [2], [-1, 1]),
        oh.make_tensor('_gm_flat', TensorProto.INT64, [1], [-1]),
        oh.make_tensor('_gm_threshold', TensorProto.FLOAT, [],
                       [float(reject_threshold)]),
        oh.make_tensor('_gm_rejected', TensorProto.INT64, [], [-1]),
    ]
    conf_probs = '_gm_class_probs'
    if temperature is not None:
        inits.append(oh.make_tensor('_gm_temperature', TensorProto.FLOAT, [],
                                    [float(temperature)]))
        nodes += [
            oh.make_node('Div', ['_gm_logits', '_gm_temperature'], ['_gm_cal_logits']),
            oh.make_node('Softmax', ['_gm_cal_logits'], ['_gm_cal_probs'], axis=1),
            oh.make_node('MatMul', ['_gm_cal_probs', '_gm_mask'], ['_gm_cal_class_probs']),
        ]
        conf_probs = '_gm_cal_class_probs'
    nodes += [
        oh.make_node('Reshape', ['_gm_class', '_gm_column'], ['_gm_class_col']),
        oh.make_node('GatherElements', [conf_probs, '_gm_class_col'],
                     ['_gm_conf_col'], axis=1),
        oh.make_node('Reshape', ['_gm_conf_col', '_gm_flat'], ['confidence']),
        oh.make_node('Less', ['confidence', '_gm_threshold'], ['_gm_below']),
        oh.make_node('Where', ['_gm_below', '_gm_rejected', '_gm_label'],
                     ['predictions']),
    ]
    return nodes, inits


def _wasserstein_offsets(model):
    """Variance term of the squared 2-Wasserstein distance, one value per
    prototype, or None for a model without prototype variances.

    The distance of a sample to a diagonal Gaussian prototype is a
    quadratic form in :math:`x - \\mu_k`, which the metric graphs compute,
    plus a term that does not depend on the sample:
    :math:`\\sum_j s_{kj}^2` for WGLVQ, WGRLVQ, WGMLVQ and WRSLVQ, and
    :math:`\\sum_j s_{kj}^2 \\Lambda_{jj}` for the pushforward distance of
    WMRSLVQ (one :math:`\\Lambda` for all prototypes) and WLMRSLVQ (one per
    prototype). The variances are those the model's ``predict`` uses.
    """
    if getattr(model, 'prototype_variances_', None) is None:
        return None
    from prosemble.models.soft_mixin import SoftAssignmentMixin, SoftMetricMixin
    if isinstance(model, SoftAssignmentMixin):
        variances = np.exp(np.asarray(
            model._fitted_params()['log_variances'], dtype=np.float64))
    else:
        variances = np.maximum(
            np.asarray(model.prototype_variances_, dtype=np.float64), 1e-6)
    if isinstance(model, SoftMetricMixin):
        omega = np.asarray(getattr(model, model._metric_attr), dtype=np.float64)
        variances = variances * np.sum(omega ** 2, axis=-1)
    return np.sum(variances, axis=1).astype(np.float32)


def _oc_soft_nce_onnx(dist_name, model):
    """Decision of the one-class soft models, as ``predict`` makes it.

    Computes::

        f_k     = -d_k / 2 sigma^2 + b_k
        target  = logsumexp_{k in target} f_k
        outlier = logsumexp_{k not in target} f_k      (absent: -inf)
        score   = sigmoid(target - logaddexp(outlier, threshold_))
        predictions = target_label if score >= 0.5 else non_target_label
    """
    import onnx.helper as oh
    from onnx import TensorProto
    from prosemble.models.oc_soft_mixin import TARGET

    labels = np.asarray(model.prototype_labels_)
    target_idx = np.flatnonzero(labels == TARGET).astype(np.int64)
    outlier_idx = np.flatnonzero(labels != TARGET).astype(np.int64)
    sigma = float(model.sigma_)
    inits = [
        oh.make_tensor('_oc_scale', TensorProto.FLOAT, [], [-1.0 / (2.0 * sigma ** 2)]),
        oh.make_tensor('_oc_bias', TensorProto.FLOAT, [len(labels)],
                       np.asarray(model.bias_, dtype=np.float32).tolist()),
        oh.make_tensor('_oc_threshold', TensorProto.FLOAT, [],
                       [float(model.threshold_)]),
        oh.make_tensor('_oc_half', TensorProto.FLOAT, [], [0.5]),
        oh.make_tensor('_oc_target_label', TensorProto.INT32, [],
                       [int(model.target_label_)]),
        oh.make_tensor('_oc_other_label', TensorProto.INT32, [],
                       [int(model.non_target_label_)]),
        oh.make_tensor('_oc_target_idx', TensorProto.INT64, [len(target_idx)],
                       target_idx.tolist()),
    ]
    nodes = [
        oh.make_node('Mul', [dist_name, '_oc_scale'], ['_oc_scaled']),
        oh.make_node('Add', ['_oc_scaled', '_oc_bias'], ['_oc_scores']),
    ]

    def logsumexp(idx_name, out):
        # stable: max + log(sum(exp(x - max)))
        return [
            oh.make_node('Gather', ['_oc_scores', idx_name], [out + '_x'], axis=1),
            oh.make_node('ReduceMax', [out + '_x'], [out + '_m'], axes=[1], keepdims=1),
            oh.make_node('Sub', [out + '_x', out + '_m'], [out + '_s']),
            oh.make_node('Exp', [out + '_s'], [out + '_e']),
            oh.make_node('ReduceSum', [out + '_e', '_oc_axis1'], [out + '_sum'], keepdims=1),
            oh.make_node('Log', [out + '_sum'], [out + '_l']),
            oh.make_node('Add', [out + '_l', out + '_m'], [out + '_k']),
            oh.make_node('Squeeze', [out + '_k', '_oc_axis1'], [out]),
        ]

    inits.append(oh.make_tensor('_oc_axis1', TensorProto.INT64, [1], [1]))
    nodes += logsumexp('_oc_target_idx', '_oc_target')
    if len(outlier_idx):
        inits.append(oh.make_tensor('_oc_outlier_idx', TensorProto.INT64,
                                    [len(outlier_idx)], outlier_idx.tolist()))
        nodes += logsumexp('_oc_outlier_idx', '_oc_outlier')
        # logaddexp(outlier, threshold)
        nodes += [
            oh.make_node('Max', ['_oc_outlier', '_oc_threshold'], ['_oc_hi']),
            oh.make_node('Sub', ['_oc_outlier', '_oc_hi'], ['_oc_a']),
            oh.make_node('Sub', ['_oc_threshold', '_oc_hi'], ['_oc_b']),
            oh.make_node('Exp', ['_oc_a'], ['_oc_ea']),
            oh.make_node('Exp', ['_oc_b'], ['_oc_eb']),
            oh.make_node('Add', ['_oc_ea', '_oc_eb'], ['_oc_eab']),
            oh.make_node('Log', ['_oc_eab'], ['_oc_lab']),
            oh.make_node('Add', ['_oc_lab', '_oc_hi'], ['_oc_rest']),
        ]
        rest = '_oc_rest'
    else:
        rest = '_oc_threshold'
    nodes += [
        oh.make_node('Sub', ['_oc_target', rest], ['_oc_margin']),
        oh.make_node('Sigmoid', ['_oc_margin'], ['_oc_score']),
        oh.make_node('GreaterOrEqual', ['_oc_score', '_oc_half'], ['_oc_is_target']),
        oh.make_node('Where', ['_oc_is_target', '_oc_target_label', '_oc_other_label'],
                     ['predictions']),
    ]
    return nodes, inits


# ---------------------------------------------------------------------------
# Model type and distance identification
# ---------------------------------------------------------------------------

def _identify_model_type(model):
    """Identify the model type and distance function for ONNX export.

    Returns
    -------
    model_type : str
        One of 'supervised', 'unsupervised', 'oc_hard_nearest',
        'oc_gaussian_soft', 'oc_gaussian_ng', 'svqocc', 'cbc', 'plvq',
        'ipcm', 'ipcm2'.
    dist_type : str
        One of 'squared_euclidean', 'euclidean', 'manhattan', 'omega',
        'relevance', 'local_omega', 'tangent', 'kernel_per_proto',
        'kernel_relevance', 'kernel_exponential', 'kernel_omega',
        'kernel_local_omega'.
    """
    # --- Determine model type ---

    # IPCM: the cluster of largest membership; IPCM2: of largest typicality
    from prosemble.models.ipcm import IPCM
    from prosemble.models.ipcm2 import IPCM2
    if isinstance(model, (IPCM, IPCM2)):
        model_type = 'ipcm' if isinstance(model, IPCM) else 'ipcm2'
        return model_type, _identify_distance_fn(model, model_type)

    # One-class soft models: target density against a calibrated level
    from prosemble.models.oc_soft_mixin import OneClassSoftMixin
    if isinstance(model, OneClassSoftMixin):
        return 'oc_soft_nce', _identify_distance_fn(model, 'oc_soft_nce')

    has_encoder = (
        hasattr(model, 'backbone_params_')
        and model.backbone_params_ is not None
    )

    # Encoder models: detect first (before OC/supervised checks)
    if has_encoder:
        # ImageCBC: encoder + CBC reasoning
        if (hasattr(model, 'components_') and model.components_ is not None
                and hasattr(model, 'reasonings_')
                and model.reasonings_ is not None):
            model_type = 'cbc'
        # PLVQ: encoder + Gaussian mixture (unique: has loss_type)
        elif hasattr(model, 'loss_type'):
            model_type = 'plvq'
        # Siamese*, Image*, LVQMLN: encoder + WTAC
        else:
            model_type = 'supervised'
        dist_type = _identify_distance_fn(model, model_type)
        return model_type, dist_type

    # CBC (non-encoder): has reasonings_ but no backbone_params_
    if (hasattr(model, 'reasonings_') and model.reasonings_ is not None
            and hasattr(model, 'components_')
            and model.components_ is not None):
        dist_type = _identify_distance_fn(model, 'cbc')
        return 'cbc', dist_type

    # SVQ-OCC: unique response_type attribute
    is_svqocc = hasattr(model, 'response_type') and hasattr(model, 'gamma_resp')

    # One-class models: all have thetas_ (learned thresholds)
    has_thetas = (
        hasattr(model, 'thetas_') and model.thetas_ is not None
    )

    if is_svqocc:
        model_type = 'svqocc'
    elif has_thetas:
        # Distinguish OC decision patterns by sigma and gamma_
        has_sigma = hasattr(model, 'sigma') and not is_svqocc
        has_gamma = hasattr(model, 'gamma_') and model.gamma_ is not None
        if has_sigma and has_gamma:
            model_type = 'oc_gaussian_ng'
        elif has_sigma:
            model_type = 'oc_gaussian_soft'
        else:
            model_type = 'oc_hard_nearest'
    else:
        # Supervised or unsupervised (existing logic)
        has_labels = (
            hasattr(model, 'prototype_labels_')
            and model.prototype_labels_ is not None
        )
        model_type = 'supervised' if has_labels else 'unsupervised'

    # --- Determine distance type ---
    dist_type = _identify_distance_fn(model, model_type)

    return model_type, dist_type


def _identify_distance_fn(model, model_type='supervised') -> str:
    """Identify which distance function a model uses.

    For DK models, distance is detected from kernel-specific attributes
    (sigmas_, omega_hat_).  For OC and SVQ-OCC models, distance is
    detected from learned metric parameters (omega_, omegas_,
    relevances_).  For supervised and unsupervised models, distance is
    detected from the distance_fn attribute.
    """
    # --- Attribute-based detection (OC, SVQ-OCC, and supervised metric models) ---

    # Kernel distance detection (DK models) — must come before Euclidean
    # attribute checks to prevent misidentification
    has_sigmas = hasattr(model, 'sigmas_') and model.sigmas_ is not None
    has_omega_hat = hasattr(model, 'omega_hat_') and model.omega_hat_ is not None

    if has_omega_hat:
        return 'kernel_exponential'

    if has_sigmas:
        has_relevances = (hasattr(model, 'relevances_')
                          and model.relevances_ is not None)
        if has_relevances:
            return 'kernel_relevance'
        # Gaussian kernel of mapped data (DKMRSLVQ, DKLMRSLVQ)
        if getattr(model, 'omegas_', None) is not None:
            return 'kernel_local_omega'
        if getattr(model, 'omega_', None) is not None:
            return 'kernel_omega'
        return 'kernel_per_proto'

    # Tangent vs local omega: tangent models have subspace_dim
    has_omegas = hasattr(model, 'omegas_') and model.omegas_ is not None
    is_tangent = has_omegas and hasattr(model, 'subspace_dim')

    if is_tangent:
        return 'tangent'
    if has_omegas:
        return 'local_omega'

    # Global omega
    if hasattr(model, 'omega_') and model.omega_ is not None:
        return 'omega'

    # Relevance-weighted (GRLVQ family)
    if hasattr(model, 'relevances_') and model.relevances_ is not None:
        return 'relevance'

    # For OC/SVQ-OCC/CBC/PLVQ models without metric params,
    # default to squared_euclidean
    if model_type in ('oc_hard_nearest', 'oc_gaussian_soft',
                       'oc_gaussian_ng', 'svqocc', 'cbc', 'plvq'):
        return 'squared_euclidean'

    # Encoder models without explicit distance_fn: default to squared_euclidean
    if (hasattr(model, 'backbone_params_')
            and model.backbone_params_ is not None):
        return 'squared_euclidean'

    # --- Function-based detection (supervised/unsupervised models) ---
    from prosemble.core.distance import (
        squared_euclidean_distance_matrix,
        euclidean_distance_matrix,
        manhattan_distance_matrix,
    )

    fn = model.distance_fn

    _known = {
        squared_euclidean_distance_matrix: 'squared_euclidean',
        euclidean_distance_matrix: 'euclidean',
        manhattan_distance_matrix: 'manhattan',
    }

    for known_fn, name in _known.items():
        if fn is known_fn:
            return name

    if hasattr(fn, 'func'):
        from prosemble.core.distance import omega_distance_matrix
        if fn.func is omega_distance_matrix:
            return 'omega'

    fn_name = getattr(fn, '__name__', '') or getattr(fn, '__wrapped__', '')
    if 'squared_euclidean' in str(fn_name):
        return 'squared_euclidean'
    if 'euclidean' in str(fn_name) and 'squared' not in str(fn_name):
        return 'euclidean'
    if 'manhattan' in str(fn_name):
        return 'manhattan'
    if 'omega_distance_matrix' in str(fn_name):
        return 'omega'

    raise NotImplementedError(
        f"ONNX export is not supported for distance function "
        f"'{fn_name or fn}'. Supported: squared_euclidean, euclidean, "
        f"manhattan, omega, relevance, local_omega, tangent, "
        f"kernel_per_proto, kernel_relevance, kernel_exponential."
    )


#: Riemannian models with an ONNX graph. Their subclasses with another
#: distance (the RiemannianDK* models) are not exported.
_RIEMANNIAN_EXPORTABLE = (
    'RiemannianSRNG', 'RiemannianSMNG', 'RiemannianSLNG', 'RiemannianSTNG',
    'RiemannianRSLVQ', 'RiemannianMRSLVQ', 'OCRiemannianRSLVQ',
)


def _check_riemannian_exportable(model):
    """Refuse the Riemannian models and manifolds without an ONNX graph."""
    from prosemble.core.manifolds import SO, SPD, Grassmannian, HyperbolicPoincare
    from prosemble.models.riemannian_matrix_rslvq import RiemannianMRSLVQ
    from prosemble.models.riemannian_smng import RiemannianSMNG

    model_name = type(model).__name__
    if model_name not in _RIEMANNIAN_EXPORTABLE:
        raise NotImplementedError(
            f"ONNX export is not supported for {model_name}."
        )
    manifold = model.manifold
    manifold_name = type(manifold).__name__
    tangent_model = isinstance(model, (RiemannianSMNG, RiemannianMRSLVQ))
    if isinstance(manifold, SPD):
        if tangent_model or manifold.n not in (2, 3):
            raise NotImplementedError(
                f"ONNX export of {model_name} on SPD({manifold.n}) is not "
                "supported. The graph has the SPD distance for n = 2 and "
                "3, from closed-form eigenvalues; the tangent-space models "
                "and larger matrices need an eigendecomposition, which has "
                "no ONNX equivalent."
            )
        return
    if not isinstance(manifold, (SO, Grassmannian, HyperbolicPoincare)):
        raise NotImplementedError(
            f"ONNX export is not supported for Riemannian models on "
            f"{manifold_name}."
        )
    if isinstance(manifold, Grassmannian) and not tangent_model:
        raise NotImplementedError(
            f"ONNX export is not supported for {model_name} on the "
            "Grassmannian. Its geodesic distance needs a singular value "
            "decomposition, which has no ONNX equivalent."
        )


def _check_model_exportable(model):
    """Check if a model can be exported to ONNX.

    Raises NotImplementedError for models that cannot be converted.
    """
    # Riemannian models: check manifold-specific exportability
    from prosemble.models.riemannian_srng import RiemannianSRNG
    if isinstance(model, RiemannianSRNG):
        _check_riemannian_exportable(model)
        return

    # Soft-DTW models: dedicated export path
    from prosemble.models.soft_dtw_rslvq import SoftDTWRSLVQ
    if isinstance(model, SoftDTWRSLVQ):
        return

    # Soft models classify by the class posterior, summed over the
    # prototypes of a class; the exported graphs use the closest prototype.
    # The Wasserstein soft models (see _wasserstein_offsets) and the
    # Gaussian kernel soft models are exported.
    from prosemble.models.soft_mixin import SoftAssignmentMixin
    from prosemble.models.kernel_winner_mixin import GaussianKernelWinnerMixin
    if (isinstance(model, SoftAssignmentMixin)
            and getattr(model, 'prototype_variances_', None) is None
            and not isinstance(model, GaussianKernelWinnerMixin)):
        raise NotImplementedError(
            f"ONNX export is not yet supported for {type(model).__name__}."
        )

    try:
        from prosemble.models.riemannian_neural_gas import RiemannianNeuralGas
        if isinstance(model, RiemannianNeuralGas):
            raise NotImplementedError(
                "ONNX export is not supported for RiemannianNeuralGas. "
                "Manifold operations have no ONNX equivalent."
            )
    except ImportError:
        pass

    # Kernel fuzzy clustering models
    if hasattr(model, 'sigma') and hasattr(model, 'centroids_'):
        raise NotImplementedError(
            "ONNX export is not supported for kernel fuzzy clustering "
            "models. Kernel distance (Gaussian kernel) has no standard "
            "ONNX equivalent."
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_onnx(
    model: Any,
    batch_size: int = 1,
    opset_version: int = 17,
    path: str | None = None,
    reject_threshold: float | None = None,
):
    """Export a fitted model's predict function to ONNX format.

    Builds an ONNX graph that reproduces the model's ``predict()``
    output.  Supports supervised (WTAC), unsupervised (ArgMin),
    one-class (threshold-based), SVQ-OCC (response model), CBC
    (reasoning matrices), PLVQ (Gaussian mixture), encoder models
    (MLP/CNN backbone), Differentiating Kernel models (Gaussian,
    relevance-weighted, and exponential kernels), Riemannian models
    on SO(n), the Grassmannian, the Poincare ball and SPD(2), SPD(3),
    and the soft-DTW models (see the deployment guide for the list of
    models).

    Parameters
    ----------
    model : SupervisedPrototypeModel or UnsupervisedPrototypeModel
        A fitted prosemble model.
    batch_size : int
        Fixed batch dimension for the input.  Use ``-1`` for dynamic
        batch size (ONNX symbolic dimension).
    opset_version : int
        ONNX opset version.  Default: 17.
    path : str, optional
        If provided, save the ONNX model to this file path.
    reject_threshold : float, optional
        If provided, enables reject option for supervised models.
        Samples with confidence below this threshold are assigned
        prediction -1 (rejected). The exported model produces two
        outputs: ``predictions`` (INT64, with -1 for rejected) and
        ``confidence`` (FLOAT): the relative distance margin in [-1, 1],
        or for SLVQ, RSLVQ and their matrix and neural gas forms the
        posterior of the returned label, as in ``predict_with_rejection``.
        Only supported for supervised models (WTAC decision).

    Returns
    -------
    onnx.ModelProto
        The exported ONNX model.

    Raises
    ------
    NotImplementedError
        If the model's distance function or decision pattern is not
        supported.
    ImportError
        If the ``onnx`` package is not installed.
    ValueError
        If ``reject_threshold`` is used with a non-supervised model.
    """
    _check_onnx_installed()
    import onnx
    import onnx.helper as oh
    from onnx import TensorProto

    model._check_fitted()
    _check_model_exportable(model)

    # Riemannian models: use dedicated export path
    from prosemble.models.riemannian_srng import RiemannianSRNG
    if isinstance(model, RiemannianSRNG):
        return _export_riemannian_onnx(
            model, batch_size, opset_version, path, reject_threshold)

    from prosemble.models.soft_dtw_rslvq import SoftDTWRSLVQ
    if isinstance(model, SoftDTWRSLVQ):
        return _export_soft_dtw_onnx(
            model, batch_size, opset_version, path, reject_threshold)

    # Identify model type and distance
    model_type, dist_type = _identify_model_type(model)

    # Check for encoder (MLP/CNN backbone)
    has_encoder = (
        hasattr(model, 'backbone_params_')
        and model.backbone_params_ is not None
    )
    is_cnn = has_encoder and isinstance(model.backbone_params_, dict)

    # Input shape
    batch_dim = batch_size if batch_size > 0 else 'batch'

    all_nodes = []
    initializers = []

    if has_encoder:
        # --- Encoder model path ---

        # Determine input dimension
        if is_cnn:
            n_input_features = int(np.prod(model.input_shape))
        else:
            n_input_features = int(
                np.asarray(model.backbone_params_[0][0]).shape[0]
            )
        input_shape = [batch_dim, n_input_features]

        # Build encoder ONNX nodes
        if is_cnn:
            enc_nodes, enc_inits, enc_out = _cnn_encoder_onnx(
                'X', model.backbone_params_, model.input_shape,
                model.activation,
            )
        else:
            enc_nodes, enc_inits, enc_out = _mlp_encoder_onnx(
                'X', model.backbone_params_, model.activation,
            )
        all_nodes.extend(enc_nodes)
        initializers.extend(enc_inits)

        # Pre-compute latent prototypes/components
        model_name = type(model).__name__
        proto_need_encoding = (
            model_name.startswith('Siamese')
            or model_name.startswith('Image')
        )

        if model_type == 'cbc':
            # CBC models use components_
            comps = np.asarray(model.components_, dtype=np.float32)
            if proto_need_encoding:
                if is_cnn:
                    comps_img = comps.reshape(-1, *model.input_shape)
                    latent_protos = _cnn_forward_np(
                        model.backbone_params_, comps_img, model.activation,
                    )
                else:
                    latent_protos = _mlp_forward_np(
                        model.backbone_params_, comps, model.activation,
                    )
            else:
                latent_protos = comps
        elif proto_need_encoding:
            protos = np.asarray(model.prototypes_, dtype=np.float32)
            if is_cnn:
                protos_img = protos.reshape(-1, *model.input_shape)
                latent_protos = _cnn_forward_np(
                    model.backbone_params_, protos_img, model.activation,
                )
            else:
                latent_protos = _mlp_forward_np(
                    model.backbone_params_, protos, model.activation,
                )
        else:
            # LVQMLN/PLVQ: prototypes already in latent space
            latent_protos = np.asarray(model.prototypes_, dtype=np.float32)

        latent_protos = latent_protos.astype(np.float32)
        n_proto = latent_protos.shape[0]
        X_for_distance = enc_out

    else:
        # --- Non-encoder model path ---
        prototypes = np.asarray(model.prototypes_, dtype=np.float32)
        n_proto, n_features = prototypes.shape
        input_shape = [batch_dim, n_features]
        latent_protos = prototypes
        X_for_distance = 'X'

    # --- Prototypes initializer ---
    initializers.append(
        oh.make_tensor(
            'prototypes', TensorProto.FLOAT,
            list(latent_protos.shape), latent_protos.flatten().tolist(),
        ),
    )

    # Prototype labels for supervised models
    # (the soft models with a fixed width build their own decision)
    from prosemble.models.decision_rule import DecisionRuleMixin
    has_labels = (
        model_type == 'supervised'
        and not isinstance(model, DecisionRuleMixin)
        and hasattr(model, 'prototype_labels_')
        and model.prototype_labels_ is not None
    )
    if has_labels:
        proto_labels = _class_labels(model, model.prototype_labels_)
        initializers.append(
            oh.make_tensor(
                'proto_labels', TensorProto.INT64,
                list(proto_labels.shape), proto_labels.flatten().tolist(),
            ),
        )

    # --- Distance nodes ---
    # The winner is taken on winner_out: the distances themselves, or for
    # the Gaussian kernels their exponent, which orders the prototypes in
    # the same way but does not round to 2 far from all of them.
    winner_out = None
    if dist_type == 'squared_euclidean':
        nodes, extra_inits, dist_out = _squared_euclidean_onnx(
            None, X_for_distance, 'prototypes',
        )
    elif dist_type == 'euclidean':
        nodes, extra_inits, dist_out = _euclidean_onnx(
            None, X_for_distance, 'prototypes',
        )
    elif dist_type == 'manhattan':
        nodes, extra_inits, dist_out = _manhattan_onnx(
            None, X_for_distance, 'prototypes',
        )
    elif dist_type == 'omega':
        omega = np.asarray(model.omega_, dtype=np.float32)
        initializers.append(
            oh.make_tensor(
                'omega', TensorProto.FLOAT,
                list(omega.shape), omega.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out = _omega_onnx(
            None, X_for_distance, 'prototypes', 'omega',
        )
    elif dist_type == 'relevance':
        relevances = np.asarray(model.relevances_).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'relevances', TensorProto.FLOAT,
                list(relevances.shape), relevances.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out = _relevance_weighted_onnx(
            None, X_for_distance, 'prototypes', 'relevances',
        )
    elif dist_type == 'local_omega':
        omegas = np.asarray(model.omegas_).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'omegas', TensorProto.FLOAT,
                list(omegas.shape), omegas.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out = _local_omega_onnx(
            None, X_for_distance, 'prototypes', 'omegas',
        )
    elif dist_type == 'tangent':
        omegas = np.asarray(model.omegas_).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'omegas', TensorProto.FLOAT,
                list(omegas.shape), omegas.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out = _tangent_onnx(
            None, X_for_distance, 'prototypes', 'omegas',
            bound=getattr(model, 'subspace_bound', None),
        )
    elif dist_type == 'kernel_per_proto':
        sigmas = np.asarray(model.sigmas_).astype(np.float32)
        sigma_min = getattr(model, 'sigma_min', 1e-3)
        sigmas = np.maximum(sigmas, np.float32(sigma_min))
        two_sigma_sq = (np.float32(2.0) * sigmas ** 2).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'two_sigma_sq', TensorProto.FLOAT,
                list(two_sigma_sq.shape),
                two_sigma_sq.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out, winner_out = _kernel_per_proto_onnx(
            None, X_for_distance, 'prototypes', 'two_sigma_sq',
        )
    elif dist_type in ('kernel_omega', 'kernel_local_omega'):
        sigmas = np.asarray(model.sigmas_).astype(np.float32)
        sigma_min = getattr(model, 'sigma_min', 1e-3)
        sigmas = np.maximum(sigmas, np.float32(sigma_min))
        two_sigma_sq = (np.float32(2.0) * sigmas ** 2).astype(np.float32)
        initializers.append(oh.make_tensor(
            'two_sigma_sq', TensorProto.FLOAT, list(two_sigma_sq.shape),
            two_sigma_sq.flatten().tolist()))
        local = dist_type == 'kernel_local_omega'
        omega = np.asarray(model.omegas_ if local else model.omega_).astype(np.float32)
        metric = 'omegas' if local else 'omega'
        initializers.append(oh.make_tensor(
            metric, TensorProto.FLOAT, list(omega.shape), omega.flatten().tolist()))
        builder = _local_omega_onnx if local else _omega_onnx
        q_nodes, q_inits, quad = builder(None, X_for_distance, 'prototypes', metric)
        k_nodes, k_inits, dist_out, winner_out = _kernel_of_quadratic_onnx(
            quad, 'two_sigma_sq')
        nodes, extra_inits = q_nodes + k_nodes, q_inits + k_inits
    elif dist_type == 'kernel_relevance':
        sigmas = np.asarray(model.sigmas_).astype(np.float32)
        sigma_min = getattr(model, 'sigma_min', 1e-3)
        sigmas = np.maximum(sigmas, np.float32(sigma_min))
        two_sigma_sq = (np.float32(2.0) * sigmas ** 2).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'two_sigma_sq', TensorProto.FLOAT,
                list(two_sigma_sq.shape),
                two_sigma_sq.flatten().tolist(),
            ),
        )
        relevances = np.asarray(model.relevances_).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'relevances', TensorProto.FLOAT,
                list(relevances.shape), relevances.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out, winner_out = _kernel_relevance_onnx(
            None, X_for_distance, 'prototypes', 'two_sigma_sq',
            'relevances',
        )
    elif dist_type == 'kernel_exponential':
        omega_hat = np.asarray(model.omega_hat_).astype(np.float32)
        initializers.append(
            oh.make_tensor(
                'omega_hat', TensorProto.FLOAT,
                list(omega_hat.shape), omega_hat.flatten().tolist(),
            ),
        )
        nodes, extra_inits, dist_out, winner_out = _kernel_exponential_onnx(
            None, X_for_distance, 'prototypes', 'omega_hat',
        )
    else:
        raise NotImplementedError(f"Unknown distance type: {dist_type}")

    all_nodes.extend(nodes)
    initializers.extend(extra_inits)

    # Wasserstein models: the variance term of each prototype
    offsets = _wasserstein_offsets(model)
    if offsets is not None:
        initializers.append(oh.make_tensor(
            '_w2_offsets', TensorProto.FLOAT, [len(offsets)], offsets.tolist()))
        all_nodes.append(oh.make_node('Add', [dist_out, '_w2_offsets'], ['_w2_dist']))
        dist_out = '_w2_dist'

    # --- Decision / competition nodes ---
    use_rejection = reject_threshold is not None

    if model_type == 'oc_soft_nce':
        if use_rejection:
            raise ValueError(
                "reject_threshold is only supported for supervised models "
                f"(WTAC decision), got model_type='{model_type}'."
            )
        comp_nodes, comp_inits = _oc_soft_nce_onnx(dist_out, model)
    elif isinstance(model, DecisionRuleMixin):
        # the soft models with a fixed width: their own label rule, and a
        # reject option on the posterior of that label
        comp_nodes, comp_inits = _gaussian_mixture_decision_onnx(
            dist_out, model, reject_threshold, winner_name=winner_out)
    elif use_rejection:
        if model_type != 'supervised':
            raise ValueError(
                "reject_threshold is only supported for supervised models "
                f"(WTAC decision), got model_type='{model_type}'."
            )
        comp_nodes, comp_inits = _wtac_with_rejection_onnx_nodes(
            dist_out, 'proto_labels', reject_threshold,
            winner_name=winner_out,
        )
    elif model_type == 'supervised':
        comp_nodes, comp_inits = _wtac_onnx_nodes(
            dist_out, 'proto_labels', winner_name=winner_out)
    elif model_type == 'unsupervised':
        comp_nodes, comp_inits = _argmin_onnx_nodes(dist_out)
    elif model_type == 'ipcm':
        comp_nodes, comp_inits = _ipcm_onnx(dist_out, model)
    elif model_type == 'ipcm2':
        comp_nodes, comp_inits = _ipcm2_onnx(dist_out, model)
    elif model_type == 'oc_hard_nearest':
        comp_nodes, comp_inits = _oc_hard_nearest_onnx(
            dist_out, model, winner_name=winner_out)
    elif model_type == 'oc_gaussian_soft':
        comp_nodes, comp_inits = _oc_gaussian_soft_onnx(dist_out, model)
    elif model_type == 'oc_gaussian_ng':
        comp_nodes, comp_inits = _oc_gaussian_ng_onnx(
            dist_out, model, n_proto,
        )
    elif model_type == 'svqocc':
        comp_nodes, comp_inits = _svqocc_onnx(dist_out, model, n_proto)
    elif model_type == 'cbc':
        comp_nodes, comp_inits = _cbc_onnx(dist_out, model)
    elif model_type == 'plvq':
        comp_nodes, comp_inits = _plvq_onnx(dist_out, model)
    else:
        raise NotImplementedError(f"Unknown model type: {model_type}")

    all_nodes.extend(comp_nodes)
    initializers.extend(comp_inits)

    # --- Output dtype ---
    # OC and SVQ-OCC models output int32 (matching JAX astype(jnp.int32))
    if model_type in ('oc_hard_nearest', 'oc_gaussian_soft',
                       'oc_gaussian_ng', 'svqocc', 'oc_soft_nce'):
        output_dtype = TensorProto.INT32
    else:
        output_dtype = TensorProto.INT64

    # --- Build graph ---
    X_input = oh.make_tensor_value_info('X', TensorProto.FLOAT, input_shape)
    Y_output = oh.make_tensor_value_info(
        'predictions', output_dtype, [batch_dim],
    )

    outputs = [Y_output]
    if use_rejection:
        conf_output = oh.make_tensor_value_info(
            'confidence', TensorProto.FLOAT, [batch_dim],
        )
        outputs.append(conf_output)

    graph = oh.make_graph(
        all_nodes,
        'prosemble_predict',
        [X_input],
        outputs,
        initializer=initializers,
    )

    onnx_model = oh.make_model(graph, opset_imports=[
        oh.make_opsetid('', opset_version),
    ])
    onnx_model.ir_version = 8

    onnx_model.doc_string = (
        f"Prosemble {type(model).__name__} predict function. "
        f"Distance: {dist_type}, decision: {model_type}."
    )

    onnx.checker.check_model(onnx_model)

    if path is not None:
        onnx.save(onnx_model, path)

    return onnx_model
