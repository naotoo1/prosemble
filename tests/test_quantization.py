"""Quantizing rounds the stored parameters; predictions are computed in float32."""

import copy
import json
import os

import jax.numpy as jnp
import numpy as np
import pytest

from prosemble.core.quantization import _decode, _encode
from prosemble.models import FCM, GLVQ, GMLVQ, NeuralGas

FORMATS = ('int8', 'float16', 'bfloat16')


def blobs(scale=1.0, shift=0.0):
    """Three well separated groups of 40 points in four dimensions."""
    rng = np.random.default_rng(0)
    y = np.arange(120) % 3
    centres = np.array([[0, 0, 0, 0], [6, 6, 0, 0], [0, 6, 6, 0]], dtype=float)
    X = centres[y] + 0.5 * rng.normal(size=(120, 4))
    return (scale * X + shift).astype(np.float32), y


def fit(cls, X, y):
    if cls is FCM:
        return FCM(n_clusters=3, max_iter=30).fit(X)
    if cls is NeuralGas:
        return NeuralGas(n_prototypes=3, max_iter=30).fit(X)
    return cls(n_prototypes_per_class=1, max_iter=30, lr=0.01).fit(X, y)


@pytest.fixture(scope='module')
def trained():
    X, y = blobs()
    return {cls: fit(cls, X, y) for cls in (GLVQ, GMLVQ, FCM, NeuralGas)}, X, y


def parameters(model):
    return {name: np.asarray(getattr(model, name))
            for name in model._get_quantizable_attrs()}


# --- what the formats round to ---

@pytest.mark.parametrize('shape', [(7,), (5, 9), (3, 4, 6)])
def test_stored_numbers_are_within_the_stated_error(shape):
    rng = np.random.default_rng(1)
    # the last axis holds features of very different size and position
    sizes = 10.0 ** rng.uniform(-2, 3, size=shape[-1])
    v = (rng.normal(size=shape) * sizes + 5 * sizes).astype(np.float32)
    exact = v.astype(np.float64)

    stored = _decode(_encode(v, 'int8'), 'int8')
    axes = tuple(range(v.ndim - 1)) if v.ndim >= 2 else None
    low, high = v.min(axis=axes, keepdims=True), v.max(axis=axes, keepdims=True)
    bound = (high.astype(np.float64) - low) / 510 + np.spacing(np.abs(v).max(
        axis=axes, keepdims=True)) / 2
    assert stored.dtype == np.float32
    assert np.all(np.abs(stored - exact) <= bound)
    assert np.all(stored >= low) and np.all(stored <= high)

    for dtype, relative in (('float16', 2.0 ** -11), ('bfloat16', 2.0 ** -8)):
        stored = _decode(_encode(v, dtype), dtype)
        assert stored.dtype == np.float32
        assert np.all(np.abs(stored - exact) <= relative * np.abs(exact))


def test_shifting_the_values_does_not_change_what_int8_loses():
    # nearest-prototype decisions do not depend on where the origin is;
    # neither does the rounding
    v = np.random.default_rng(2).normal(size=(6, 5)).astype(np.float32)
    lost = _decode(_encode(v, 'int8'), 'int8') - v
    shifted = v + np.float32(64.0)
    lost_shifted = _decode(_encode(shifted, 'int8'), 'int8') - shifted
    np.testing.assert_allclose(lost_shifted, lost, atol=2e-5)


def test_numbers_a_format_cannot_hold_are_refused():
    with pytest.raises(ValueError, match='float16 cannot hold'):
        _encode(np.array([1.0, 7e4], dtype=np.float32), 'float16', 'prototypes_')
    with pytest.raises(ValueError, match='not finite'):
        _encode(np.array([1.0, np.nan], dtype=np.float32), 'int8', 'prototypes_')
    # the two other formats hold what float16 cannot
    for dtype in ('int8', 'bfloat16'):
        _encode(np.array([1.0, 7e4], dtype=np.float32), dtype)


# --- models ---

@pytest.mark.parametrize('dtype', FORMATS)
@pytest.mark.parametrize('cls', [GLVQ, GMLVQ, FCM, NeuralGas],
                         ids=lambda cls: cls.__name__)
def test_a_quantized_file_predicts_like_the_trained_model(trained, cls, dtype, tmp_path):
    models, X, _ = trained
    model = models[cls]
    before = parameters(model)
    path = str(tmp_path / 'model.npz')
    model.save(path, quantize=dtype)

    # the model in memory is as it was
    assert not model.is_quantized
    assert all(np.array_equal(value, before[name])
               for name, value in parameters(model).items())

    loaded = cls.load(path)
    assert loaded.is_quantized and loaded.quantized_dtype == dtype
    assert all(value.dtype == np.float32 for value in parameters(loaded).values())
    # groups this far apart are told apart by the rounded parameters too
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))

    # quantizing in memory gives the model of the file
    in_memory = copy.deepcopy(model).quantize(dtype)
    assert in_memory.is_quantized and in_memory.quantized_dtype == dtype
    for name, value in parameters(loaded).items():
        np.testing.assert_array_equal(parameters(in_memory)[name], value)

    # and saving the loaded model again changes nothing
    again = str(tmp_path / 'again.npz')
    loaded.save(again)
    for name, value in parameters(cls.load(again)).items():
        np.testing.assert_array_equal(parameters(loaded)[name], value)


@pytest.mark.parametrize('dtype', FORMATS)
def test_data_with_large_values_far_from_the_origin(dtype, tmp_path):
    # values near 2000: float16 arithmetic overflows in the squared
    # distances, and one scale for all values would leave int8 with steps
    # larger than the groups
    X, y = blobs(scale=10.0, shift=1900.0)
    model = fit(GLVQ, X, y)
    path = str(tmp_path / 'model.npz')
    model.save(path, quantize=dtype)
    loaded = GLVQ.load(path)
    distances = loaded.distance_fn(jnp.asarray(X), loaded.prototypes_)
    assert bool(jnp.all(jnp.isfinite(distances)))
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_parameters_float16_cannot_hold_leave_the_model_unchanged(trained, tmp_path):
    models, X, _ = trained
    model = copy.deepcopy(models[GLVQ])
    model.prototypes_ = model.prototypes_ * 1e5
    before = parameters(model)
    with pytest.raises(ValueError, match='float16 cannot hold'):
        model.quantize('float16')
    with pytest.raises(ValueError, match='float16 cannot hold'):
        model.save(str(tmp_path / 'model.npz'), quantize='float16')
    assert not model.is_quantized
    np.testing.assert_array_equal(parameters(model)['prototypes_'], before['prototypes_'])


def test_dequantize_keeps_the_rounded_numbers(trained):
    models, _, _ = trained
    model = copy.deepcopy(models[GMLVQ]).quantize('int8')
    rounded = parameters(model)
    assert model.dequantize() is model
    assert not model.is_quantized and model.quantized_dtype is None
    for name, value in parameters(model).items():
        np.testing.assert_array_equal(value, rounded[name])


def test_a_model_trained_further_is_not_quantized_any_more(trained, tmp_path):
    models, X, y = trained
    path = str(tmp_path / 'model.npz')
    models[GLVQ].save(path, quantize='int8')
    loaded = GLVQ.load(path)
    # the file is for predicting: training starts the optimizer anew
    loaded.fit(X, y, resume=True)
    assert not loaded.is_quantized
    assert loaded.prototypes_.dtype == jnp.float32


def test_quantized_files_are_smaller(tmp_path):
    # 64 features: a 64 x 64 map, large enough for the parameters to
    # outweigh what else is in the file
    X = np.random.default_rng(3).normal(size=(120, 64)).astype(np.float32)
    model = GMLVQ(n_prototypes_per_class=1, max_iter=5, lr=0.001).fit(X, np.arange(120) % 3)
    size = {}
    for dtype in (None,) + FORMATS:
        path = str(tmp_path / f'{dtype}.npz')
        model.save(path, quantize=dtype)
        size[dtype] = os.path.getsize(path)
    assert size['int8'] < size['float16'] < size[None]
    assert size['bfloat16'] < size[None]


# --- files of prosemble 2.5.0 and earlier ---

def as_written_by_2_5_0(path, dtype, codes, scale=None):
    """Put the parameter into the file the way 2.5.0 stored it."""
    with np.load(path, allow_pickle=False) as stored:
        content = {name: stored[name] for name in stored.files}
    metadata = json.loads(str(content['__metadata__']))
    for key in ('quantized', 'private_scalars', 'private_array_names'):
        metadata.pop(key, None)
    metadata['quantized_dtype'] = dtype
    content['prototypes_'] = codes
    if scale is not None:
        content['__scale__prototypes_'] = np.asarray(scale)
        metadata['int8_scale_keys'] = ['prototypes_']
    content['__metadata__'] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **content)


@pytest.mark.parametrize('dtype', FORMATS)
def test_a_quantized_file_of_an_earlier_version_is_read_with_its_scale(
        trained, dtype, tmp_path):
    # 2.5.0 handed the codes to the model as they were: int8 codes without
    # their scale, float16 arithmetic, and no bfloat16 file could be loaded
    models, X, _ = trained
    model = models[GLVQ]
    path = str(tmp_path / 'model.npz')
    model.save(path)
    v = np.asarray(model.prototypes_)
    if dtype == 'int8':
        scale = np.float32(np.abs(v).max() / 127.0)
        codes = np.round(v / (scale + 1e-10)).astype(np.int8)
        as_written_by_2_5_0(path, dtype, codes, scale)
        meant = codes.astype(np.float32) * scale
    else:
        codes = v.astype(np.float16 if dtype == 'float16' else jnp.bfloat16)
        as_written_by_2_5_0(path, dtype, codes)
        meant = codes.astype(np.float32)

    loaded = GLVQ.load(path)
    assert loaded.prototypes_.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(loaded.prototypes_), meant)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


# --- arguments ---

def test_an_unknown_format_is_refused(trained, tmp_path):
    models, _, _ = trained
    with pytest.raises(ValueError, match='dtype must be one of'):
        copy.deepcopy(models[GLVQ]).quantize('float64')
    with pytest.raises(ValueError, match='dtype must be one of'):
        models[GLVQ].save(str(tmp_path / 'model.npz'), quantize='float64')


def test_a_model_that_is_not_fitted_cannot_be_quantized():
    with pytest.raises(Exception, match='not fitted|fit'):
        GLVQ(n_prototypes_per_class=1).quantize('float16')
