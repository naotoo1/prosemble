"""Tests for prosemble.core.onnx_export — ONNX model export."""

import pytest
import numpy as np
import numpy.testing as npt
import jax.numpy as jnp

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from prosemble.models import GLVQ, GMLVQ, NeuralGas, FCM, KFCM


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_supervised_data(n=60, d=4, n_classes=3, seed=42):
    np.random.seed(seed)
    X = jnp.array(np.random.randn(n, d).astype(np.float32))
    y = jnp.array(np.tile(np.arange(n_classes), n // n_classes))
    return X, y


def _make_oc_data(n=60, d=4, seed=42):
    """One-class data: label 1 = target (normal), label 0 = outlier."""
    np.random.seed(seed)
    # 40 normal samples (class 1), 20 outliers (class 0)
    X_normal = np.random.randn(40, d).astype(np.float32)
    X_outlier = np.random.randn(20, d).astype(np.float32) + 5.0
    X = jnp.array(np.concatenate([X_normal, X_outlier], axis=0))
    y = jnp.array([1]*40 + [0]*20)
    return X, y


def _onnx_predict(model, X, batch_size=None):
    """Run ONNX inference and return predictions."""
    if batch_size is None:
        batch_size = X.shape[0]
    onnx_model = model.export_onnx(batch_size=batch_size)
    sess = ort.InferenceSession(onnx_model.SerializeToString())
    return sess.run(None, {'X': np.asarray(X)})[0]


# ---------------------------------------------------------------------------
# Existing tests: GLVQ, GMLVQ, NeuralGas, FCM
# ---------------------------------------------------------------------------

@pytest.fixture
def fitted_glvq():
    X, y = _make_supervised_data(30, 4)
    model = GLVQ(n_prototypes_per_class=1, max_iter=5, random_seed=42)
    model.fit(X, y)
    return model, X, y


@pytest.fixture
def fitted_gmlvq():
    X, y = _make_supervised_data(30, 4)
    model = GMLVQ(n_prototypes_per_class=1, max_iter=5, random_seed=42)
    model.fit(X, y)
    return model, X, y


@pytest.fixture
def fitted_ng():
    np.random.seed(42)
    X = jnp.array(np.random.randn(30, 4).astype(np.float32))
    model = NeuralGas(n_prototypes=3, max_iter=5, random_seed=42)
    model.fit(X)
    return model, X


class TestGLVQExport:

    def test_export_returns_model_proto(self, fitted_glvq):
        model, X, y = fitted_glvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_export_saves_to_file(self, fitted_glvq, tmp_path):
        model, X, y = fitted_glvq
        path = str(tmp_path / "glvq.onnx")
        model.export_onnx(path=path)
        assert (tmp_path / "glvq.onnx").exists()

    def test_numerical_match(self, fitted_glvq):
        model, X, y = fitted_glvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)

    def test_single_sample(self, fitted_glvq):
        model, X, y = fitted_glvq
        x_single = X[:1]
        jax_pred = np.asarray(model.predict(x_single))
        ort_pred = _onnx_predict(model, x_single, batch_size=1)
        npt.assert_array_equal(jax_pred, ort_pred)


class TestGMLVQExport:

    def test_omega_distance_detected(self, fitted_gmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X, y = fitted_gmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'omega'

    def test_export_returns_model_proto(self, fitted_gmlvq):
        model, X, y = fitted_gmlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_gmlvq):
        model, X, y = fitted_gmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestNeuralGasExport:

    def test_unsupervised_export(self, fitted_ng):
        model, X = fitted_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ng):
        model, X = fitted_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestFCMExport:

    @pytest.fixture
    def fitted_fcm(self):
        np.random.seed(42)
        X = jnp.array(np.random.randn(30, 4).astype(np.float32))
        model = FCM(n_clusters=3, max_iter=20, random_seed=42)
        model.fit(X)
        return model, X

    def test_export_returns_model_proto(self, fitted_fcm):
        model, X = fitted_fcm
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_fcm):
        model, X = fitted_fcm
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)

    def test_export_saves_to_file(self, fitted_fcm, tmp_path):
        model, X = fitted_fcm
        path = str(tmp_path / "fcm.onnx")
        model.export_onnx(path=path)
        assert (tmp_path / "fcm.onnx").exists()


class TestKernelFuzzyRejection:

    def test_kfcm_raises(self):
        from prosemble.core.onnx_export import _check_model_exportable
        model = KFCM(n_clusters=3, max_iter=1)
        with pytest.raises(NotImplementedError, match="kernel fuzzy"):
            _check_model_exportable(model)


class TestUnsupportedModels:

    def test_riemannian_ng_raises(self):
        from prosemble.core.manifolds import SO
        from prosemble.models import RiemannianNeuralGas
        model = RiemannianNeuralGas(manifold=SO(3), n_prototypes=2, max_iter=1)
        from prosemble.core.onnx_export import _check_model_exportable
        with pytest.raises(NotImplementedError, match="RiemannianNeuralGas"):
            _check_model_exportable(model)


class TestOnnxImportGuard:

    def test_export_onnx_importable(self):
        from prosemble.core import export_onnx
        assert callable(export_onnx)


# ---------------------------------------------------------------------------
# NEW: Local omega / tangent supervised models
# ---------------------------------------------------------------------------

class TestLocalOmegaExport:
    """LGMLVQ: per-prototype Omega, ||Omega_k (x - w_k)||^2, WTAC."""

    @pytest.fixture
    def fitted_lgmlvq(self):
        from prosemble.models import LGMLVQ
        X, y = _make_supervised_data(60, 4)
        model = LGMLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_lgmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_lgmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'local_omega'

    def test_export_returns_model_proto(self, fitted_lgmlvq):
        model, X = fitted_lgmlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_lgmlvq):
        model, X = fitted_lgmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestTangentExport:
    """GTLVQ: per-prototype tangent subspace, orthogonal complement distance."""

    @pytest.fixture
    def fitted_gtlvq(self):
        from prosemble.models import GTLVQ
        X, y = _make_supervised_data(60, 4)
        model = GTLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            subspace_dim=2, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_gtlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_gtlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'tangent'

    def test_export_returns_model_proto(self, fitted_gtlvq):
        model, X = fitted_gtlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_gtlvq):
        model, X = fitted_gtlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRestrictedTangentExport:
    """The exported graph clips the subspace coefficients like the model."""

    def _check(self, model, X):
        bounded = np.asarray(model.predict(X))
        npt.assert_array_equal(bounded, _onnx_predict(model, X))
        # the bound decides some of these predictions, so a graph without
        # the clipping would not have matched
        bound, model.subspace_bound = model.subspace_bound, None
        unbounded = np.asarray(model.predict(X))
        model.subspace_bound = bound
        assert (bounded != unbounded).any()

    def test_gtlvq(self):
        from prosemble.models import GTLVQ
        X, y = _make_supervised_data(60, 4)
        model = GTLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            subspace_dim=2, subspace_bound=0.05, random_seed=42,
        )
        model.fit(X, y)
        self._check(model, X)

    def test_riemannian_stng_on_rotations(self):
        from prosemble.models import RiemannianSTNG
        from prosemble.core.manifolds import SO
        X, y = _make_so3_data()
        model = RiemannianSTNG(
            manifold=SO(3), subspace_dim=4, subspace_bound=0.05,
            n_prototypes_per_class=1, max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        self._check(model, X)

    @pytest.mark.parametrize('name, bound', [
        ('STNG', 0.05), ('TCELVQ_NG', 0.05), ('OCGTLVQ', 0.05),
        ('OCGTLVQ_NG', 0.05), ('SVQOCC_T', 0.05), ('SiameseGTLVQ', 0.05),
        ('ImageGTLVQ', 0.05),
    ])
    def test_other_tangent_models(self, name, bound):
        import prosemble.models as models
        settings = dict(subspace_dim=2, subspace_bound=bound, max_iter=10, random_seed=42)
        if name in ('OCGTLVQ', 'OCGTLVQ_NG', 'SVQOCC_T'):
            X, y = _make_oc_data()
            settings['n_prototypes'] = 3
        elif name == 'ImageGTLVQ':
            X, y = _make_image_data(40, (8, 8, 1), n_classes=2)
            X = 3.0 * X
            settings.update(input_shape=(8, 8, 1), channels=[4], kernel_sizes=[3],
                            latent_dim=6, subspace_dim=4)
        else:
            X, y = _make_supervised_data(60, 4)
            if name == 'SiameseGTLVQ':
                settings.update(hidden_sizes=[8], latent_dim=3)
        model = getattr(models, name)(**settings)
        model.fit(X, y)
        self._check(model, X)


class TestSLNGExport:
    """SLNG: same local omega distance as LGMLVQ, NG training only."""

    @pytest.fixture
    def fitted_slng(self):
        from prosemble.models import SLNG
        X, y = _make_supervised_data(60, 4)
        model = SLNG(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_numerical_match(self, fitted_slng):
        model, X = fitted_slng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestSTNGExport:
    """STNG: same tangent distance as GTLVQ, NG training only."""

    @pytest.fixture
    def fitted_stng(self):
        from prosemble.models import STNG
        X, y = _make_supervised_data(60, 4)
        model = STNG(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            subspace_dim=2, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_numerical_match(self, fitted_stng):
        model, X = fitted_stng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestLMRSLVQExport:
    """LMRSLVQ: local omega + RSLVQ loss."""

    @pytest.fixture
    def fitted_lmrslvq(self):
        from prosemble.models import LMRSLVQ
        X, y = _make_supervised_data(60, 4)
        model = LMRSLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_numerical_match(self, fitted_lmrslvq):
        model, X = fitted_lmrslvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: One-class hard nearest models
# ---------------------------------------------------------------------------

class TestOCGLVQExport:
    """OCGLVQ: squared Euclidean + hard nearest decision."""

    @pytest.fixture
    def fitted_ocglvq(self):
        from prosemble.models import OCGLVQ
        X, y = _make_oc_data()
        model = OCGLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocglvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocglvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_ocglvq):
        model, X = fitted_ocglvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocglvq):
        model, X = fitted_ocglvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)

    def test_single_sample(self, fitted_ocglvq):
        model, X = fitted_ocglvq
        x_single = X[:1]
        jax_pred = np.asarray(model.predict(x_single))
        ort_pred = _onnx_predict(model, x_single, batch_size=1)
        npt.assert_array_equal(jax_pred, ort_pred)


class TestOCGMLVQExport:
    """OCGMLVQ: global omega + hard nearest decision."""

    @pytest.fixture
    def fitted_ocgmlvq(self):
        from prosemble.models import OCGMLVQ
        X, y = _make_oc_data()
        model = OCGMLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocgmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocgmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'omega'

    def test_numerical_match(self, fitted_ocgmlvq):
        model, X = fitted_ocgmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCGRLVQExport:
    """OCGRLVQ: relevance-weighted + hard nearest decision."""

    @pytest.fixture
    def fitted_ocgrlvq(self):
        from prosemble.models import OCGRLVQ
        X, y = _make_oc_data()
        model = OCGRLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocgrlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocgrlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'relevance'

    def test_numerical_match(self, fitted_ocgrlvq):
        model, X = fitted_ocgrlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCLGMLVQExport:
    """OCLGMLVQ: local omega + hard nearest decision."""

    @pytest.fixture
    def fitted_oclgmlvq(self):
        from prosemble.models import OCLGMLVQ
        X, y = _make_oc_data()
        model = OCLGMLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_oclgmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_oclgmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'local_omega'

    def test_numerical_match(self, fitted_oclgmlvq):
        model, X = fitted_oclgmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCGTLVQExport:
    """OCGTLVQ: tangent + hard nearest decision."""

    @pytest.fixture
    def fitted_ocgtlvq(self):
        from prosemble.models import OCGTLVQ
        X, y = _make_oc_data()
        model = OCGTLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            subspace_dim=2, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocgtlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocgtlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'tangent'

    def test_numerical_match(self, fitted_ocgtlvq):
        model, X = fitted_ocgtlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: One-class Gaussian soft models
# ---------------------------------------------------------------------------

class TestOCRSLVQExport:
    """OCRSLVQ: squared Euclidean + Gaussian soft decision."""

    @pytest.fixture
    def fitted_ocrslvq(self):
        from prosemble.models import OCRSLVQ
        X, y = _make_oc_data()
        model = OCRSLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            sigma=1.0, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocrslvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocrslvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_gaussian_soft'
        assert dist_type == 'squared_euclidean'

    def test_numerical_match(self, fitted_ocrslvq):
        model, X = fitted_ocrslvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCMRSLVQExport:
    """OCMRSLVQ: global omega + Gaussian soft decision."""

    @pytest.fixture
    def fitted_ocmrslvq(self):
        from prosemble.models import OCMRSLVQ
        X, y = _make_oc_data()
        model = OCMRSLVQ(
            n_prototypes=3, max_iter=10, lr=0.01,
            sigma=1.0, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocmrslvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocmrslvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_gaussian_soft'
        assert dist_type == 'omega'

    def test_numerical_match(self, fitted_ocmrslvq):
        model, X = fitted_ocmrslvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: One-class Gaussian+NG models
# ---------------------------------------------------------------------------

class TestOCRSLVQNGExport:
    """OCRSLVQ_NG: squared Euclidean + Gaussian+NG soft decision."""

    @pytest.fixture
    def fitted_ocrslvq_ng(self):
        from prosemble.models import OCRSLVQ_NG
        X, y = _make_oc_data()
        model = OCRSLVQ_NG(
            n_prototypes=3, max_iter=10, lr=0.01,
            sigma=1.0, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocrslvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocrslvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_gaussian_ng'
        assert dist_type == 'squared_euclidean'

    def test_numerical_match(self, fitted_ocrslvq_ng):
        model, X = fitted_ocrslvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: SVQ-OCC models
# ---------------------------------------------------------------------------

class TestSVQOCCExport:
    """SVQOCC: squared Euclidean + Gaussian response."""

    @pytest.fixture
    def fitted_svqocc(self):
        from prosemble.models import SVQOCC
        X, y = _make_oc_data()
        model = SVQOCC(
            n_prototypes=3, max_iter=10, lr=0.01,
            response_type='gaussian', random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_svqocc):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_svqocc
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'svqocc'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_svqocc):
        model, X = fitted_svqocc
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_svqocc):
        model, X = fitted_svqocc
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestSVQOCCStudentTExport:
    """SVQOCC with Student-t response."""

    @pytest.fixture
    def fitted_svqocc_t_response(self):
        from prosemble.models import SVQOCC
        X, y = _make_oc_data()
        model = SVQOCC(
            n_prototypes=3, max_iter=10, lr=0.01,
            response_type='student_t', random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_numerical_match(self, fitted_svqocc_t_response):
        model, X = fitted_svqocc_t_response
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestSVQOCCUniformExport:
    """SVQOCC with uniform response."""

    @pytest.fixture
    def fitted_svqocc_uniform(self):
        from prosemble.models import SVQOCC
        X, y = _make_oc_data()
        model = SVQOCC(
            n_prototypes=3, max_iter=10, lr=0.01,
            response_type='uniform', random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_numerical_match(self, fitted_svqocc_uniform):
        model, X = fitted_svqocc_uniform
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestSVQOCCOmegaExport:
    """SVQOCC_M: global omega + SVQ-OCC response."""

    @pytest.fixture
    def fitted_svqocc_m(self):
        from prosemble.models import SVQOCC_M
        X, y = _make_oc_data()
        model = SVQOCC_M(
            n_prototypes=3, max_iter=10, lr=0.01,
            response_type='gaussian', random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_svqocc_m):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_svqocc_m
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'svqocc'
        assert dist_type == 'omega'

    def test_numerical_match(self, fitted_svqocc_m):
        model, X = fitted_svqocc_m
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestSVQOCCTangentExport:
    """SVQOCC_T: tangent + SVQ-OCC response."""

    @pytest.fixture
    def fitted_svqocc_t(self):
        from prosemble.models import SVQOCC_T
        X, y = _make_oc_data()
        model = SVQOCC_T(
            n_prototypes=3, max_iter=10, lr=0.01,
            subspace_dim=2, response_type='gaussian', random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_svqocc_t):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_svqocc_t
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'svqocc'
        assert dist_type == 'tangent'

    def test_numerical_match(self, fitted_svqocc_t):
        model, X = fitted_svqocc_t
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: Encoder models (MLP backbone)
# ---------------------------------------------------------------------------

def _make_image_data(n=40, input_shape=(8, 8, 1), n_classes=2, seed=42):
    """Generate synthetic flat image data for CNN encoder model tests."""
    np.random.seed(seed)
    d = int(np.prod(input_shape))
    X = np.random.randn(n, d).astype(np.float32)
    y = np.tile(np.arange(n_classes), n // n_classes)[:n]
    return jnp.array(X), jnp.array(y)


class TestSiameseGLVQExport:
    """SiameseGLVQ: MLP encoder + squared Euclidean + WTAC."""

    @pytest.fixture
    def fitted_siamese_glvq(self):
        from prosemble.models import SiameseGLVQ
        X, y = _make_supervised_data(40, 4, n_classes=2)
        model = SiameseGLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            hidden_sizes=[8], latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_siamese_glvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_siamese_glvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_siamese_glvq):
        model, X = fitted_siamese_glvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_siamese_glvq):
        model, X = fitted_siamese_glvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)

    def test_single_sample(self, fitted_siamese_glvq):
        model, X = fitted_siamese_glvq
        x_single = X[:1]
        jax_pred = np.asarray(model.predict(x_single))
        ort_pred = _onnx_predict(model, x_single, batch_size=1)
        npt.assert_array_equal(jax_pred, ort_pred)


class TestSiameseGMLVQExport:
    """SiameseGMLVQ: MLP encoder + omega distance + WTAC."""

    @pytest.fixture
    def fitted_siamese_gmlvq(self):
        from prosemble.models import SiameseGMLVQ
        X, y = _make_supervised_data(40, 4, n_classes=2)
        model = SiameseGMLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            hidden_sizes=[8], latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_siamese_gmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_siamese_gmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'omega'

    def test_numerical_match(self, fitted_siamese_gmlvq):
        model, X = fitted_siamese_gmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestSiameseGTLVQExport:
    """SiameseGTLVQ: MLP encoder + tangent distance + WTAC."""

    @pytest.fixture
    def fitted_siamese_gtlvq(self):
        from prosemble.models import SiameseGTLVQ
        X, y = _make_supervised_data(40, 4, n_classes=2)
        model = SiameseGTLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            hidden_sizes=[8], latent_dim=3, subspace_dim=2,
            random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_siamese_gtlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_siamese_gtlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'tangent'

    def test_numerical_match(self, fitted_siamese_gtlvq):
        model, X = fitted_siamese_gtlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: Encoder models (CNN backbone)
# ---------------------------------------------------------------------------

class TestImageGLVQExport:
    """ImageGLVQ: CNN encoder + squared Euclidean + WTAC."""

    @pytest.fixture
    def fitted_image_glvq(self):
        from prosemble.models import ImageGLVQ
        input_shape = (8, 8, 1)
        X, y = _make_image_data(40, input_shape, n_classes=2)
        model = ImageGLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            input_shape=input_shape, channels=[4], kernel_sizes=[3],
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_image_glvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_image_glvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_image_glvq):
        model, X = fitted_image_glvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_image_glvq):
        model, X = fitted_image_glvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)

    def test_single_sample(self, fitted_image_glvq):
        model, X = fitted_image_glvq
        x_single = X[:1]
        jax_pred = np.asarray(model.predict(x_single))
        ort_pred = _onnx_predict(model, x_single, batch_size=1)
        npt.assert_array_equal(jax_pred, ort_pred)


class TestImageGMLVQExport:
    """ImageGMLVQ: CNN encoder + omega distance + WTAC."""

    @pytest.fixture
    def fitted_image_gmlvq(self):
        from prosemble.models import ImageGMLVQ
        input_shape = (8, 8, 1)
        X, y = _make_image_data(40, input_shape, n_classes=2)
        model = ImageGMLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            input_shape=input_shape, channels=[4], kernel_sizes=[3],
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_image_gmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_image_gmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'omega'

    def test_numerical_match(self, fitted_image_gmlvq):
        model, X = fitted_image_gmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestImageGTLVQExport:
    """ImageGTLVQ: CNN encoder + tangent distance + WTAC."""

    @pytest.fixture
    def fitted_image_gtlvq(self):
        from prosemble.models import ImageGTLVQ
        input_shape = (8, 8, 1)
        X, y = _make_image_data(40, input_shape, n_classes=2)
        model = ImageGTLVQ(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            input_shape=input_shape, channels=[4], kernel_sizes=[3],
            latent_dim=3, subspace_dim=2, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_image_gtlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_image_gtlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'tangent'

    def test_numerical_match(self, fitted_image_gtlvq):
        model, X = fitted_image_gtlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: LVQMLN and PLVQ (MLP encoder, prototypes in latent space)
# ---------------------------------------------------------------------------

class TestLVQMLNExport:
    """LVQMLN: MLP encoder + squared Euclidean + WTAC (latent protos)."""

    @pytest.fixture
    def fitted_lvqmln(self):
        from prosemble.models import LVQMLN
        X, y = _make_supervised_data(40, 4, n_classes=2)
        model = LVQMLN(
            n_prototypes_per_class=1, max_iter=10, lr=0.01,
            hidden_sizes=[8], latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_lvqmln):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_lvqmln
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_lvqmln):
        model, X = fitted_lvqmln
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_lvqmln):
        model, X = fitted_lvqmln
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestPLVQExport:
    """PLVQ: MLP encoder + Gaussian mixture soft assignment."""

    @pytest.fixture
    def fitted_plvq(self):
        from prosemble.models import PLVQ
        X, y = _make_supervised_data(40, 4, n_classes=2)
        model = PLVQ(
            n_prototypes_per_class=2, max_iter=10, lr=0.01,
            hidden_sizes=[8], latent_dim=3, sigma=1.0,
            random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_plvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_plvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'plvq'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_plvq):
        model, X = fitted_plvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_plvq):
        model, X = fitted_plvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# NEW: CBC models (reasoning matrices)
# ---------------------------------------------------------------------------

class TestCBCExport:
    """CBC: squared Euclidean + Gaussian similarity + CBCC reasoning."""

    @pytest.fixture
    def fitted_cbc(self):
        from prosemble.models import CBC
        X, y = _make_supervised_data(40, 4, n_classes=2)
        model = CBC(
            n_components=3, n_classes=2, sigma=1.0,
            max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_cbc):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_cbc
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'cbc'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_cbc):
        model, X = fitted_cbc
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_cbc):
        model, X = fitted_cbc
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestImageCBCExport:
    """ImageCBC: CNN encoder + Gaussian similarity + CBCC reasoning."""

    @pytest.fixture
    def fitted_image_cbc(self):
        from prosemble.models import ImageCBC
        input_shape = (8, 8, 1)
        X, y = _make_image_data(40, input_shape, n_classes=2)
        model = ImageCBC(
            n_components=3, n_classes=2, sigma=1.0,
            max_iter=10, lr=0.01,
            input_shape=input_shape, channels=[4], kernel_sizes=[3],
            latent_dim=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_image_cbc):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_image_cbc
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'cbc'
        assert dist_type == 'squared_euclidean'

    def test_export_returns_model_proto(self, fitted_image_cbc):
        model, X = fitted_image_cbc
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_image_cbc):
        model, X = fitted_image_cbc
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# Riemannian model ONNX export tests
# ---------------------------------------------------------------------------

def _make_so3_data(n=30, n_classes=3, seed=42):
    """Generate random rotation matrices on SO(3) with labels."""
    from scipy.spatial.transform import Rotation
    np.random.seed(seed)
    rotations = Rotation.random(n, random_state=seed).as_matrix()
    X = jnp.array(rotations.reshape(n, 9).astype(np.float32))
    y = jnp.array(np.tile(np.arange(n_classes), n // n_classes))
    return X, y


def _make_grassmannian_data(n=30, dim_n=4, dim_k=2, n_classes=3, seed=42):
    """Generate random points on Gr(n,k) with labels."""
    np.random.seed(seed)
    points = []
    for _ in range(n):
        A = np.random.randn(dim_n, dim_k).astype(np.float32)
        Q, _ = np.linalg.qr(A)
        points.append(Q[:, :dim_k].flatten())
    X = jnp.array(np.array(points))
    y = jnp.array(np.tile(np.arange(n_classes), n // n_classes))
    return X, y


def _make_so_data(dim, n=30, n_classes=3, seed=42):
    """Generate random rotation matrices on SO(dim) with labels."""
    from scipy.stats import special_ortho_group
    rotations = special_ortho_group.rvs(dim, size=n, random_state=seed)
    X = jnp.array(rotations.reshape(n, dim * dim).astype(np.float32))
    y = jnp.array(np.tile(np.arange(n_classes), n // n_classes))
    return X, y


def _manifold_clusters(manifold, n_classes=3, seed=0):
    """Clusters around random points of a manifold: training points and
    wider test points, both flattened."""
    import jax
    from prosemble.core.manifolds import HyperbolicPoincare
    keys = jax.random.split(jax.random.PRNGKey(seed), n_classes)
    centres = [manifold.random_point(k) for k in keys]
    if isinstance(manifold, HyperbolicPoincare):
        centres = [jnp.array(c) for c in
                   ([0.3, 0.1, -0.2], [-0.5, -0.4, 0.3], [0.1, 0.6, 0.2])][:n_classes]

    def around(centre, scale, n, key):
        u = scale * jax.random.normal(key, (n, *manifold.point_shape))
        points = jax.vmap(lambda v: manifold.exp_map(
            centre, manifold.frame_to_tangent(centre, v)))(u)
        return np.asarray(points.reshape(n, -1), dtype=np.float32)

    X = np.concatenate([around(c, 0.25, 30, jax.random.PRNGKey(seed + 10 + i))
                        for i, c in enumerate(centres)])
    T = np.concatenate([around(c, 0.6, 30, jax.random.PRNGKey(seed + 50 + i))
                        for i, c in enumerate(centres)])
    y = np.repeat(np.arange(n_classes), 30)
    return X, y, T


class TestRiemannianLogMapExport:
    """The exported tangent vectors follow the model's ``log_map`` option."""

    @pytest.mark.parametrize('name', ['RiemannianSMNG', 'RiemannianSLNG',
                                      'RiemannianSTNG'])
    @pytest.mark.parametrize('dim', [2, 3])
    @pytest.mark.parametrize('log_map', ['exact', 'first_order'])
    def test_numerical_match(self, name, dim, log_map):
        import prosemble.models as models
        from prosemble.core.manifolds import SO
        X, y = _make_so_data(dim)
        model = getattr(models, name)(
            manifold=SO(dim), n_prototypes_per_class=2, max_iter=10,
            random_seed=42, log_map=log_map,
        )
        model.fit(X, y)
        npt.assert_array_equal(np.asarray(model.predict(X)),
                               _onnx_predict(model, X))

    @pytest.mark.parametrize('name', ['RiemannianSMNG', 'RiemannianSLNG',
                                      'RiemannianSTNG'])
    def test_manifold_norm_on_rotations(self, name):
        """With tangent_norm='manifold' the graph uses the coordinates of
        the tangent vector in the orthonormal frame, as the model does."""
        import prosemble.models as models
        from prosemble.core.manifolds import SO
        X, y, T = _manifold_clusters(SO(3))
        model = getattr(models, name)(
            manifold=SO(3), n_prototypes_per_class=2, max_iter=10,
            random_seed=42, tangent_norm='manifold',
        )
        model.fit(X, y)
        npt.assert_array_equal(np.asarray(model.predict(T)),
                               _onnx_predict(model, T))

    def test_first_order_so4_still_exports(self):
        from prosemble.models import RiemannianSMNG
        from prosemble.core.manifolds import SO
        X, y = _make_so_data(4)
        model = RiemannianSMNG(
            manifold=SO(4), n_prototypes_per_class=1, max_iter=3,
            random_seed=42, log_map='first_order',
        )
        model.fit(X, y)
        npt.assert_array_equal(np.asarray(model.predict(X)),
                               _onnx_predict(model, X))

    def test_log_map_changes_the_exported_model(self):
        """Random rotations are far apart, so the two log maps disagree."""
        from prosemble.models import RiemannianSMNG
        from prosemble.core.manifolds import SO
        X, y = _make_so_data(3, n=60)
        outputs = {}
        for log_map in ('exact', 'first_order'):
            model = RiemannianSMNG(
                manifold=SO(3), n_prototypes_per_class=2, max_iter=30,
                random_seed=42, log_map=log_map,
            )
            model.fit(X, y)
            outputs[log_map] = _onnx_predict(model, X)
        assert not np.array_equal(outputs['exact'], outputs['first_order'])


class TestRiemannianSRNGSO:
    """RiemannianSRNG + SO(n): chordal distance."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSRNG
        from prosemble.core.manifolds import SO
        X, y = _make_so3_data()
        model = RiemannianSRNG(
            manifold=SO(3), n_prototypes_per_class=1, max_iter=3,
            random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianSMNGSO:
    """RiemannianSMNG + SO(n): tangent-space global omega."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSMNG
        from prosemble.core.manifolds import SO
        X, y = _make_so3_data()
        model = RiemannianSMNG(
            manifold=SO(3), latent_dim=5, n_prototypes_per_class=1,
            max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianSMNGGrassmannian:
    """RiemannianSMNG + Grassmannian: tangent-space global omega."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSMNG
        from prosemble.core.manifolds import Grassmannian
        X, y = _make_grassmannian_data()
        model = RiemannianSMNG(
            manifold=Grassmannian(4, 2), latent_dim=4,
            n_prototypes_per_class=1, max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianSLNGSO:
    """RiemannianSLNG + SO(n): per-prototype local omega."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSLNG
        from prosemble.core.manifolds import SO
        X, y = _make_so3_data()
        model = RiemannianSLNG(
            manifold=SO(3), latent_dim=5, n_prototypes_per_class=1,
            max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianSLNGGrassmannian:
    """RiemannianSLNG + Grassmannian: per-prototype local omega."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSLNG
        from prosemble.core.manifolds import Grassmannian
        X, y = _make_grassmannian_data()
        model = RiemannianSLNG(
            manifold=Grassmannian(4, 2), latent_dim=4,
            n_prototypes_per_class=1, max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianSTNGSO:
    """RiemannianSTNG + SO(n): tangent subspace."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSTNG
        from prosemble.core.manifolds import SO
        X, y = _make_so3_data()
        model = RiemannianSTNG(
            manifold=SO(3), subspace_dim=4, n_prototypes_per_class=1,
            max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianSTNGGrassmannian:
    """RiemannianSTNG + Grassmannian: tangent subspace."""

    @pytest.fixture
    def fitted_model(self):
        from prosemble.models import RiemannianSTNG
        from prosemble.core.manifolds import Grassmannian
        X, y = _make_grassmannian_data()
        model = RiemannianSTNG(
            manifold=Grassmannian(4, 2), subspace_dim=4,
            n_prototypes_per_class=1, max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_export_succeeds(self, fitted_model):
        model, X = fitted_model
        onnx_model = model.export_onnx(batch_size=X.shape[0])
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_model):
        model, X = fitted_model
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestRiemannianONNXRejections:
    """Models/manifolds that should raise NotImplementedError."""

    @pytest.mark.parametrize('name, n', [('RiemannianSRNG', 4), ('RiemannianSMNG', 3)])
    def test_spd_beyond_3_and_tangent_models_raise(self, name, n):
        """The graph has the SPD distance for n = 2 and 3 only; the
        tangent-space models need the matrix logarithm."""
        import prosemble.models as models
        from prosemble.core.manifolds import SPD
        X, y, _ = _manifold_clusters(SPD(n))
        model = getattr(models, name)(manifold=SPD(n), max_iter=3)
        model.fit(X, y)
        with pytest.raises(NotImplementedError, match="SPD"):
            model.export_onnx()

    def test_srng_grassmannian_raises(self):
        from prosemble.models import RiemannianSRNG
        from prosemble.core.manifolds import Grassmannian
        X, y = _make_grassmannian_data()
        model = RiemannianSRNG(
            manifold=Grassmannian(4, 2), n_prototypes_per_class=1,
            max_iter=3, random_seed=42,
        )
        model.fit(X, y)
        with pytest.raises(NotImplementedError, match="Grassmannian"):
            model.export_onnx()

    @pytest.mark.parametrize('name', ['RiemannianSMNG', 'RiemannianSLNG',
                                      'RiemannianSTNG'])
    def test_exact_log_map_on_grassmannian_raises(self, name):
        import prosemble.models as models
        from prosemble.core.manifolds import Grassmannian
        X, y = _make_grassmannian_data()
        model = getattr(models, name)(
            manifold=Grassmannian(4, 2), n_prototypes_per_class=1,
            max_iter=3, random_seed=42, log_map='exact',
        )
        model.fit(X, y)
        with pytest.raises(NotImplementedError, match="log_map='first_order'"):
            model.export_onnx()

    def test_exact_log_map_on_so4_raises(self):
        from prosemble.models import RiemannianSMNG
        from prosemble.core.manifolds import SO
        X, y = _make_so_data(4)
        model = RiemannianSMNG(
            manifold=SO(4), n_prototypes_per_class=1, max_iter=3,
            random_seed=42,
        )
        model.fit(X, y)
        with pytest.raises(NotImplementedError, match="log_map='first_order'"):
            model.export_onnx()

    def test_riemannian_neural_gas_raises(self):
        from prosemble.models import RiemannianNeuralGas
        from prosemble.core.manifolds import SO
        from scipy.spatial.transform import Rotation
        np.random.seed(42)
        X = Rotation.random(20, random_state=42).as_matrix().astype(np.float32)
        # RiemannianNeuralGas expects (n_samples, n, n) shape
        model = RiemannianNeuralGas(
            manifold=SO(3), n_prototypes=3, max_iter=2, random_seed=42,
        )
        model.fit(X)
        with pytest.raises(NotImplementedError, match="RiemannianNeuralGas"):
            model.export_onnx()


    @pytest.mark.parametrize('name', ['RiemannianRSLVQ', 'OCRiemannianRSLVQ'])
    @pytest.mark.parametrize('manifold', ['Gr42', 'SPD4'])
    def test_soft_distance_models_on_grassmannian_and_spd_raise(
            self, name, manifold):
        import prosemble.models as models
        from prosemble.core.manifolds import Grassmannian, SPD
        m = Grassmannian(4, 2) if manifold == 'Gr42' else SPD(4)
        X, y, _ = _manifold_clusters(m, n_classes=2)
        model = getattr(models, name)(manifold=m, max_iter=3)
        model.fit(X[y == 0]) if name.startswith('OC') else model.fit(X, y)
        with pytest.raises(NotImplementedError, match=type(m).__name__):
            model.export_onnx()

    @pytest.mark.parametrize('name', ['RiemannianDKSMNG', 'RiemannianDKGMLVQ'])
    def test_kernel_subclasses_raise(self, name):
        """Subclasses of the exported models with another distance are not
        exported with the distance of their parent."""
        import prosemble.models as models
        from prosemble.core.manifolds import SO
        X, y, _ = _manifold_clusters(SO(3))
        model = getattr(models, name)(manifold=SO(3), max_iter=3)
        model.fit(X, y)
        with pytest.raises(NotImplementedError, match=name):
            model.export_onnx()


def _riemannian_soft_case(case):
    import prosemble.models as models
    from prosemble.core.manifolds import SO, Grassmannian, HyperbolicPoincare
    name, manifold, kwargs = {
        'RSLVQ-SO3': ('RiemannianRSLVQ', SO(3), {}),
        'RSLVQ-Poincare3': ('RiemannianRSLVQ', HyperbolicPoincare(3), {}),
        'MRSLVQ-SO3-exact': ('RiemannianMRSLVQ', SO(3), {'log_map': 'exact'}),
        'MRSLVQ-SO4-first-order': ('RiemannianMRSLVQ', SO(4),
                                   {'log_map': 'first_order'}),
        'MRSLVQ-Gr42': ('RiemannianMRSLVQ', Grassmannian(4, 2), {}),
        'MRSLVQ-Poincare3-rank2': ('RiemannianMRSLVQ', HyperbolicPoincare(3),
                                   {'latent_dim': 2}),
    }[case]
    return getattr(models, name), manifold, kwargs


RIEMANNIAN_SOFT_CASES = ['RSLVQ-SO3', 'RSLVQ-Poincare3', 'MRSLVQ-SO3-exact',
                         'MRSLVQ-SO4-first-order', 'MRSLVQ-Gr42',
                         'MRSLVQ-Poincare3-rank2']


class TestRiemannianSoftExport:
    """RiemannianRSLVQ, RiemannianMRSLVQ and OCRiemannianRSLVQ: the distance
    or tangent graph of the manifold followed by the soft decision."""

    @staticmethod
    def _fit(case, **settings):
        cls, manifold, kwargs = _riemannian_soft_case(case)
        X, y, T = _manifold_clusters(manifold)
        model = cls(manifold=manifold, n_prototypes_per_class=2, max_iter=30,
                    lr=0.03, **kwargs, **settings)
        model.fit(X, y)
        return model, X, y, T

    @pytest.mark.parametrize('rule', ['posterior', 'nearest'])
    @pytest.mark.parametrize('case', RIEMANNIAN_SOFT_CASES)
    def test_labels_of_predict(self, case, rule):
        model, _, _, T = self._fit(case, decision_rule=rule)
        npt.assert_array_equal(_onnx_predict(model, T),
                               np.asarray(model.predict(T)))

    @pytest.mark.parametrize('case', RIEMANNIAN_SOFT_CASES)
    def test_reject_option_with_calibrated_confidence(self, case):
        from prosemble.core.onnx_export import export_onnx
        model, X, y, T = self._fit(case)
        session = lambda: ort.InferenceSession(export_onnx(
            model, batch_size=-1, reject_threshold=0.8).SerializeToString())
        rows = np.arange(len(T))

        labels, confidence = session().run(None, {'X': T})
        npt.assert_array_equal(
            labels, np.asarray(model.predict_with_rejection(T, 0.8)))
        own = np.asarray(model.predict_proba(T))[rows, np.asarray(model.predict(T))]
        npt.assert_allclose(confidence, own, atol=1e-5)

        model.calibrate(X[::2], y[::2])
        labels, confidence = session().run(None, {'X': T})
        npt.assert_array_equal(
            labels, np.asarray(model.predict_with_rejection(T, 0.8)))
        own = np.asarray(model.predict_proba(T))[rows, np.asarray(model.predict(T))]
        npt.assert_allclose(confidence, own, atol=1e-4)

    @pytest.mark.parametrize('labelled_outliers', [False, True])
    @pytest.mark.parametrize('manifold', ['SO3', 'Poincare3'])
    def test_one_class(self, manifold, labelled_outliers):
        from prosemble.models import OCRiemannianRSLVQ
        from prosemble.core.manifolds import SO, HyperbolicPoincare
        from prosemble.core.onnx_export import export_onnx
        m = SO(3) if manifold == 'SO3' else HyperbolicPoincare(3)
        X, y, T = _manifold_clusters(m, n_classes=2)
        model = OCRiemannianRSLVQ(
            manifold=m, n_prototypes=2, n_outlier_prototypes=1, max_iter=30,
            lr=0.03, noise_ratio=2, target_label=0 if labelled_outliers else None)
        model.fit(X, y) if labelled_outliers else model.fit(X[y == 0])
        out = _onnx_predict(model, T)
        assert out.dtype == np.int32
        npt.assert_array_equal(out, np.asarray(model.predict(T)))
        with pytest.raises(ValueError, match='reject_threshold'):
            export_onnx(model, reject_threshold=0.8)


class TestRiemannianPoincareExport:
    """The hard Riemannian models in the Poincare ball: geodesic distance
    (RiemannianSRNG) and tangent vectors (RiemannianSMNG/SLNG/STNG, in
    the norm of the manifold by default)."""

    @pytest.mark.parametrize('name, tangent_norm', [
        ('RiemannianSRNG', None),
        ('RiemannianSMNG', None), ('RiemannianSMNG', 'ambient'),
        ('RiemannianSLNG', None), ('RiemannianSLNG', 'ambient'),
        ('RiemannianSTNG', None), ('RiemannianSTNG', 'ambient'),
    ])
    def test_labels_of_predict(self, name, tangent_norm):
        import prosemble.models as models
        from prosemble.core.manifolds import HyperbolicPoincare
        ball = HyperbolicPoincare(3)
        X, y, T = _manifold_clusters(ball)
        kwargs = {} if tangent_norm is None else {'tangent_norm': tangent_norm}
        model = getattr(models, name)(
            manifold=ball, n_prototypes_per_class=2, max_iter=10,
            random_seed=42, **kwargs)
        model.fit(X, y)
        npt.assert_array_equal(_onnx_predict(model, T),
                               np.asarray(model.predict(T)))

    def test_tangent_vectors_near_the_boundary(self):
        """The graph follows the log map of the manifold, also where the
        points are far apart, and at the prototype itself."""
        from onnx import helper as oh, TensorProto
        from prosemble.core.manifolds import HyperbolicPoincare
        from prosemble.core.onnx_export import _poincare_tangent_onnx
        rng = np.random.default_rng(0)
        u = rng.normal(size=(60, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        radius = np.repeat([0.3, 0.9, 0.99, 0.999, 0.9999], 12)
        X = (u * radius[:, None]).astype(np.float32)
        W = X[::7]
        nodes, inits, out = _poincare_tangent_onnx('X', W)
        graph = oh.make_graph(
            nodes, 'ball', [oh.make_tensor_value_info('X', TensorProto.FLOAT, [None, 3])],
            [oh.make_tensor_value_info(out, TensorProto.FLOAT, None)], initializer=inits)
        session = ort.InferenceSession(oh.make_model(
            graph, opset_imports=[oh.make_opsetid('', 17)]).SerializeToString())
        got = session.run(None, {'X': X})[0]
        ball = HyperbolicPoincare(3)
        expected = np.stack([[ball.log_map(w, x) for x in X] for w in W])
        size = np.linalg.norm(expected, axis=2)
        npt.assert_array_less(
            np.linalg.norm(got - expected, axis=2), 2e-3 * size + 1e-9)


class TestRiemannianSPDExport:
    """SPD(2) and SPD(3): the affine-invariant distance from closed-form
    eigenvalues of W^-1/2 X W^-1/2."""

    @pytest.mark.parametrize('n', [2, 3])
    def test_distance_against_float64_eigenvalues(self, n):
        """Random spectra, a spectrum near the identity and, for n = 3,
        nearly double and exactly triple eigenvalues."""
        from onnx import helper as oh, TensorProto
        from prosemble.core.onnx_export import _spd_distance_onnx
        rng = np.random.default_rng(0)
        spectra = [np.exp(rng.normal(size=(200, n))), 1 + 1e-3 * rng.normal(size=(200, n))]
        if n == 3:
            spectra += [np.stack([np.full(200, 2.0), 2 + 1e-4 * rng.normal(size=200),
                                  np.exp(rng.normal(size=200))], axis=1),
                        np.full((200, 3), 1.7)]
        q = np.linalg.qr(rng.normal(size=(200, n, n)))[0]
        X = np.concatenate([(q * ev[:, None, :]) @ np.swapaxes(q, 1, 2) for ev in spectra])
        X = X.astype(np.float32)
        nodes, inits, out = _spd_distance_onnx('X', np.eye(n, dtype=np.float32).reshape(1, -1), n)
        graph = oh.make_graph(
            nodes, 'spd', [oh.make_tensor_value_info('X', TensorProto.FLOAT, [None, n * n])],
            [oh.make_tensor_value_info(out, TensorProto.FLOAT, None)], initializer=inits)
        session = ort.InferenceSession(oh.make_model(
            graph, opset_imports=[oh.make_opsetid('', 17)]).SerializeToString())
        got = session.run(None, {'X': X.reshape(len(X), n * n)})[0][:, 0]
        expected = np.sum(np.log(np.linalg.eigvalsh(X.astype(np.float64))) ** 2, axis=1)
        npt.assert_allclose(got, expected, rtol=1e-4, atol=1e-8)

    @pytest.mark.parametrize('rule', ['posterior', 'nearest'])
    @pytest.mark.parametrize('n', [2, 3])
    def test_rslvq(self, n, rule):
        from prosemble.models import RiemannianRSLVQ
        from prosemble.core.manifolds import SPD
        from prosemble.core.onnx_export import export_onnx
        X, y, T = _manifold_clusters(SPD(n))
        model = RiemannianRSLVQ(manifold=SPD(n), n_prototypes_per_class=2, max_iter=30,
                                lr=0.03, decision_rule=rule).fit(X, y)
        npt.assert_array_equal(_onnx_predict(model, T), np.asarray(model.predict(T)))
        model.calibrate(X[::2], y[::2])
        labels, confidence = ort.InferenceSession(export_onnx(
            model, batch_size=-1, reject_threshold=0.8).SerializeToString()).run(None, {'X': T})
        npt.assert_array_equal(labels, np.asarray(model.predict_with_rejection(T, 0.8)))
        own = np.asarray(model.predict_proba(T))[np.arange(len(T)), np.asarray(model.predict(T))]
        npt.assert_allclose(confidence, own, atol=1e-4)

    @pytest.mark.parametrize('n', [2, 3])
    def test_srng_and_one_class(self, n):
        from prosemble.models import RiemannianSRNG, OCRiemannianRSLVQ
        from prosemble.core.manifolds import SPD
        X, y, T = _manifold_clusters(SPD(n))
        srng = RiemannianSRNG(manifold=SPD(n), n_prototypes_per_class=2, max_iter=10).fit(X, y)
        npt.assert_array_equal(_onnx_predict(srng, T), np.asarray(srng.predict(T)))
        one_class = OCRiemannianRSLVQ(manifold=SPD(n), n_prototypes=2, max_iter=30,
                                      lr=0.03, noise_ratio=2).fit(X[y == 0])
        out = _onnx_predict(one_class, T)
        assert out.dtype == np.int32
        npt.assert_array_equal(out, np.asarray(one_class.predict(T)))

# ---------------------------------------------------------------------------
# Differentiating Kernel models — supervised
# ---------------------------------------------------------------------------

class TestDKGLVQExport:
    """DKGLVQ: kernel_per_proto + supervised WTAC."""

    @pytest.fixture
    def fitted_dkglvq(self):
        from prosemble.models import DKGLVQ
        X, y = _make_supervised_data(30, 4)
        model = DKGLVQ(
            n_prototypes_per_class=1, max_iter=5, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_dkglvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_dkglvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'kernel_per_proto'

    def test_export_returns_model_proto(self, fitted_dkglvq):
        model, X = fitted_dkglvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_dkglvq):
        model, X = fitted_dkglvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestDKGRLVQExport:
    """DKGRLVQ: kernel_relevance + supervised WTAC."""

    @pytest.fixture
    def fitted_dkgrlvq(self):
        from prosemble.models import DKGRLVQ
        X, y = _make_supervised_data(30, 4)
        model = DKGRLVQ(
            n_prototypes_per_class=1, max_iter=5, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_dkgrlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_dkgrlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'kernel_relevance'

    def test_export_returns_model_proto(self, fitted_dkgrlvq):
        model, X = fitted_dkgrlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_dkgrlvq):
        model, X = fitted_dkgrlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestDKGMLVQExport:
    """DKGMLVQ: kernel_exponential + supervised WTAC."""

    @pytest.fixture
    def fitted_dkgmlvq(self):
        from prosemble.models import DKGMLVQ
        X, y = _make_supervised_data(30, 4)
        model = DKGMLVQ(
            n_prototypes_per_class=1, max_iter=5, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_dkgmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_dkgmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'kernel_exponential'

    def test_export_returns_model_proto(self, fitted_dkgmlvq):
        model, X = fitted_dkgmlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_dkgmlvq):
        model, X = fitted_dkgmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# Differentiating Kernel models — supervised NG variants
# ---------------------------------------------------------------------------

class TestDKGLVQNGExport:
    """DKGLVQ_NG: kernel_per_proto + supervised WTAC (NG at train only)."""

    @pytest.fixture
    def fitted_dkglvq_ng(self):
        from prosemble.models import DKGLVQ_NG
        X, y = _make_supervised_data(30, 4)
        model = DKGLVQ_NG(
            n_prototypes_per_class=1, max_iter=5, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_dkglvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_dkglvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'kernel_per_proto'

    def test_export_returns_model_proto(self, fitted_dkglvq_ng):
        model, X = fitted_dkglvq_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_dkglvq_ng):
        model, X = fitted_dkglvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestDKGRLVQNGExport:
    """DKGRLVQ_NG: kernel_relevance + supervised WTAC (NG at train only)."""

    @pytest.fixture
    def fitted_dkgrlvq_ng(self):
        from prosemble.models import DKGRLVQ_NG
        X, y = _make_supervised_data(30, 4)
        model = DKGRLVQ_NG(
            n_prototypes_per_class=1, max_iter=5, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_dkgrlvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_dkgrlvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'kernel_relevance'

    def test_export_returns_model_proto(self, fitted_dkgrlvq_ng):
        model, X = fitted_dkgrlvq_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_dkgrlvq_ng):
        model, X = fitted_dkgrlvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestDKGMLVQNGExport:
    """DKGMLVQ_NG: kernel_exponential + supervised WTAC (NG at train only)."""

    @pytest.fixture
    def fitted_dkgmlvq_ng(self):
        from prosemble.models import DKGMLVQ_NG
        X, y = _make_supervised_data(30, 4)
        model = DKGMLVQ_NG(
            n_prototypes_per_class=1, max_iter=5, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_dkgmlvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_dkgmlvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'supervised'
        assert dist_type == 'kernel_exponential'

    def test_export_returns_model_proto(self, fitted_dkgmlvq_ng):
        model, X = fitted_dkgmlvq_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_dkgmlvq_ng):
        model, X = fitted_dkgmlvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X, batch_size=30)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# One-Class Differentiating Kernel models
# ---------------------------------------------------------------------------

class TestOCDKGLVQExport:
    """OCDKGLVQ: kernel_per_proto + OC hard nearest."""

    @pytest.fixture
    def fitted_ocdkglvq(self):
        from prosemble.models import OCDKGLVQ
        X, y = _make_oc_data()
        model = OCDKGLVQ(
            n_prototypes=3, max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocdkglvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocdkglvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'kernel_per_proto'

    def test_export_returns_model_proto(self, fitted_ocdkglvq):
        model, X = fitted_ocdkglvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocdkglvq):
        model, X = fitted_ocdkglvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCDKGRLVQExport:
    """OCDKGRLVQ: kernel_relevance + OC hard nearest."""

    @pytest.fixture
    def fitted_ocdkgrlvq(self):
        from prosemble.models import OCDKGRLVQ
        X, y = _make_oc_data()
        model = OCDKGRLVQ(
            n_prototypes=3, max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocdkgrlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocdkgrlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'kernel_relevance'

    def test_export_returns_model_proto(self, fitted_ocdkgrlvq):
        model, X = fitted_ocdkgrlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocdkgrlvq):
        model, X = fitted_ocdkgrlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCDKGMLVQExport:
    """OCDKGMLVQ: kernel_exponential + OC hard nearest."""

    @pytest.fixture
    def fitted_ocdkgmlvq(self):
        from prosemble.models import OCDKGMLVQ
        X, y = _make_oc_data()
        model = OCDKGMLVQ(
            n_prototypes=3, max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocdkgmlvq):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocdkgmlvq
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'kernel_exponential'

    def test_export_returns_model_proto(self, fitted_ocdkgmlvq):
        model, X = fitted_ocdkgmlvq
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocdkgmlvq):
        model, X = fitted_ocdkgmlvq
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# One-Class Differentiating Kernel NG models
# ---------------------------------------------------------------------------

class TestOCDKGLVQNGExport:
    """OCDKGLVQ_NG: kernel_per_proto + OC hard nearest (NG at train only)."""

    @pytest.fixture
    def fitted_ocdkglvq_ng(self):
        from prosemble.models import OCDKGLVQ_NG
        X, y = _make_oc_data()
        model = OCDKGLVQ_NG(
            n_prototypes=3, max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocdkglvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocdkglvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'kernel_per_proto'

    def test_export_returns_model_proto(self, fitted_ocdkglvq_ng):
        model, X = fitted_ocdkglvq_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocdkglvq_ng):
        model, X = fitted_ocdkglvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCDKGRLVQNGExport:
    """OCDKGRLVQ_NG: kernel_relevance + OC hard nearest (NG at train only)."""

    @pytest.fixture
    def fitted_ocdkgrlvq_ng(self):
        from prosemble.models import OCDKGRLVQ_NG
        X, y = _make_oc_data()
        model = OCDKGRLVQ_NG(
            n_prototypes=3, max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocdkgrlvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocdkgrlvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'kernel_relevance'

    def test_export_returns_model_proto(self, fitted_ocdkgrlvq_ng):
        model, X = fitted_ocdkgrlvq_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocdkgrlvq_ng):
        model, X = fitted_ocdkgrlvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


class TestOCDKGMLVQNGExport:
    """OCDKGMLVQ_NG: kernel_exponential + OC hard nearest (NG at train only)."""

    @pytest.fixture
    def fitted_ocdkgmlvq_ng(self):
        from prosemble.models import OCDKGMLVQ_NG
        X, y = _make_oc_data()
        model = OCDKGMLVQ_NG(
            n_prototypes=3, max_iter=10, lr=0.01, random_seed=42,
        )
        model.fit(X, y)
        return model, X

    def test_model_type_detected(self, fitted_ocdkgmlvq_ng):
        from prosemble.core.onnx_export import _identify_model_type
        model, X = fitted_ocdkgmlvq_ng
        model_type, dist_type = _identify_model_type(model)
        assert model_type == 'oc_hard_nearest'
        assert dist_type == 'kernel_exponential'

    def test_export_returns_model_proto(self, fitted_ocdkgmlvq_ng):
        model, X = fitted_ocdkgmlvq_ng
        onnx_model = model.export_onnx()
        assert isinstance(onnx_model, onnx.ModelProto)

    def test_numerical_match(self, fitted_ocdkgmlvq_ng):
        model, X = fitted_ocdkgmlvq_ng
        jax_preds = np.asarray(model.predict(X))
        ort_preds = _onnx_predict(model, X)
        npt.assert_array_equal(jax_preds, ort_preds)


# ---------------------------------------------------------------------------
# Reject Option ONNX Export
# ---------------------------------------------------------------------------

class TestRejectOptionExport:
    """Test ONNX export with reject_threshold parameter."""

    @pytest.fixture
    def fitted_glvq(self):
        X, y = _make_supervised_data(n=60, d=4, n_classes=2)
        model = GLVQ(n_prototypes_per_class=2, max_iter=50, lr=0.01)
        model.fit(X, y)
        return model, X, y

    @pytest.fixture
    def fitted_gmlvq(self):
        X, y = _make_supervised_data(n=60, d=4, n_classes=2)
        model = GMLVQ(n_prototypes_per_class=2, max_iter=50, lr=0.01)
        model.fit(X, y)
        return model, X, y

    def test_reject_export_has_two_outputs(self, fitted_glvq):
        model, X, y = fitted_glvq
        from prosemble.core.onnx_export import export_onnx
        onnx_model = export_onnx(model, batch_size=60, reject_threshold=0.1)
        output_names = [o.name for o in onnx_model.graph.output]
        assert output_names == ['predictions', 'confidence']

    def test_method_takes_reject_threshold(self, fitted_gmlvq, tmp_path):
        """model.export_onnx gives the same reject graph as the function."""
        model, X, y = fitted_gmlvq
        from prosemble.core.onnx_export import export_onnx
        threshold = 0.3
        path = str(tmp_path / 'reject.onnx')
        model.export_onnx(batch_size=-1, path=path,
                          reject_threshold=threshold)
        via_method = ort.InferenceSession(path).run(None, {'X': np.asarray(X)})
        via_function = ort.InferenceSession(export_onnx(
            model, batch_size=-1, reject_threshold=threshold,
        ).SerializeToString()).run(None, {'X': np.asarray(X)})
        assert len(via_method) == 2
        npt.assert_array_equal(
            via_method[0],
            np.asarray(model.predict_with_rejection(X, threshold=threshold)))
        npt.assert_array_equal(via_method[0], via_function[0])
        npt.assert_array_equal(via_method[1], via_function[1])

    def test_reject_glvq_predictions_match(self, fitted_glvq):
        model, X, y = fitted_glvq
        from prosemble.core.onnx_export import export_onnx
        threshold = 0.3
        onnx_model = export_onnx(model, batch_size=60, reject_threshold=threshold)
        sess = ort.InferenceSession(onnx_model.SerializeToString())
        results = sess.run(None, {'X': np.asarray(X)})
        onnx_preds = results[0]
        jax_preds = np.asarray(model.predict_with_rejection(X, threshold=threshold))
        npt.assert_array_equal(onnx_preds, jax_preds)

    def test_reject_glvq_confidence_match(self, fitted_glvq):
        model, X, y = fitted_glvq
        from prosemble.core.onnx_export import export_onnx
        onnx_model = export_onnx(model, batch_size=60, reject_threshold=0.1)
        sess = ort.InferenceSession(onnx_model.SerializeToString())
        results = sess.run(None, {'X': np.asarray(X)})
        onnx_conf = results[1]
        jax_conf = np.asarray(model.confidence(X))
        npt.assert_allclose(onnx_conf, jax_conf, atol=1e-5)

    def test_reject_gmlvq_predictions_match(self, fitted_gmlvq):
        model, X, y = fitted_gmlvq
        from prosemble.core.onnx_export import export_onnx
        threshold = 0.2
        onnx_model = export_onnx(model, batch_size=60, reject_threshold=threshold)
        sess = ort.InferenceSession(onnx_model.SerializeToString())
        results = sess.run(None, {'X': np.asarray(X)})
        onnx_preds = results[0]
        jax_preds = np.asarray(model.predict_with_rejection(X, threshold=threshold))
        npt.assert_array_equal(onnx_preds, jax_preds)

    def test_reject_gmlvq_confidence_match(self, fitted_gmlvq):
        model, X, y = fitted_gmlvq
        from prosemble.core.onnx_export import export_onnx
        onnx_model = export_onnx(model, batch_size=60, reject_threshold=0.2)
        sess = ort.InferenceSession(onnx_model.SerializeToString())
        results = sess.run(None, {'X': np.asarray(X)})
        onnx_conf = results[1]
        jax_conf = np.asarray(model.confidence(X))
        npt.assert_allclose(onnx_conf, jax_conf, atol=1e-5)

    def test_high_threshold_produces_rejections(self, fitted_glvq):
        model, X, y = fitted_glvq
        from prosemble.core.onnx_export import export_onnx
        onnx_model = export_onnx(model, batch_size=60, reject_threshold=0.9)
        sess = ort.InferenceSession(onnx_model.SerializeToString())
        results = sess.run(None, {'X': np.asarray(X)})
        n_rejected = (results[0] == -1).sum()
        # With threshold 0.9, some samples should be rejected
        assert n_rejected > 0

    def test_reject_not_supported_for_unsupervised(self):
        from prosemble.models import NeuralGas
        from prosemble.core.onnx_export import export_onnx
        X = jnp.array(np.random.randn(30, 4).astype(np.float32))
        model = NeuralGas(n_prototypes=3, max_iter=10, lr=0.1)
        model.fit(X)
        with pytest.raises(ValueError, match="reject_threshold is only supported"):
            export_onnx(model, batch_size=30, reject_threshold=0.1)


# ---------------------------------------------------------------------------
# Wasserstein models: the variance term of each prototype
# ---------------------------------------------------------------------------

class TestWassersteinExport:
    """The exported graph adds the variance term of each prototype to the
    metric distance and reproduces predict, the reject option and, for
    the soft models, the learned width and the calibration."""

    @pytest.fixture
    def iris(self):
        from sklearn.datasets import load_iris
        X, y = load_iris(return_X_y=True)
        X = (X - X.mean(0)) / X.std(0)
        return X.astype(np.float32), y

    @staticmethod
    def _run(model, X, **kwargs):
        from prosemble.core.onnx_export import export_onnx
        exported = export_onnx(model, batch_size=-1, **kwargs)
        return ort.InferenceSession(exported.SerializeToString()).run(None, {'X': X})

    @pytest.mark.parametrize('name', ['WGLVQ', 'WGRLVQ', 'WGMLVQ'])
    def test_hard_models(self, iris, name):
        import prosemble.models as models
        X, y = iris
        model = getattr(models, name)(n_prototypes_per_class=3, max_iter=20).fit(X, y)
        npt.assert_array_equal(self._run(model, X)[0], np.asarray(model.predict(X)))
        labels, _ = self._run(model, X, reject_threshold=0.2)
        npt.assert_array_equal(
            labels, np.asarray(model.predict_with_rejection(X, threshold=0.2)))

    @pytest.mark.parametrize('rule', ['nearest', 'posterior'])
    @pytest.mark.parametrize('name', ['WRSLVQ', 'WMRSLVQ', 'WLMRSLVQ'])
    def test_soft_models(self, iris, name, rule):
        import prosemble.models as models
        X, y = iris
        model = getattr(models, name)(n_prototypes_per_class=3, max_iter=20,
                                      decision_rule=rule).fit(X, y)
        npt.assert_array_equal(self._run(model, X)[0], np.asarray(model.predict(X)))
        model.calibrate(X, y)
        labels, confidence = self._run(model, X, reject_threshold=0.7)
        npt.assert_array_equal(
            labels, np.asarray(model.predict_with_rejection(X, confidence=0.7)))
        # the confidence is the calibrated posterior of the predicted label
        proba = np.asarray(model.predict_proba(X))
        index = np.searchsorted(np.asarray(model.classes_), np.asarray(model.predict(X)))
        npt.assert_allclose(confidence, proba[np.arange(len(X)), index], atol=1e-5)

    @pytest.mark.parametrize('with_outliers', [False, True])
    def test_one_class(self, iris, with_outliers):
        from prosemble.models import OCWRSLVQ
        X, y = iris
        model = OCWRSLVQ(n_prototypes=3, max_iter=20, target_label=0)
        if with_outliers:
            model.fit(X, np.where(y == 0, 0, 1))
        else:
            model.fit(X[y == 0])
        out = self._run(model, X)[0]
        assert out.dtype == np.int32
        npt.assert_array_equal(out, np.asarray(model.predict(X)))
        with pytest.raises(ValueError, match='reject_threshold'):
            self._run(model, X, reject_threshold=0.7)


# ---------------------------------------------------------------------------
# Gaussian kernel soft models
# ---------------------------------------------------------------------------

class TestKernelSoftExport:
    """DKRSLVQ, DKMRSLVQ, DKLMRSLVQ and OCDKRSLVQ: the kernel of the plain,
    mapped or locally mapped difference, the nearest prototype on the
    kernel exponent, the posterior on the kernel distance."""

    @pytest.fixture
    def iris(self):
        from sklearn.datasets import load_iris
        X, y = load_iris(return_X_y=True)
        X = ((X - X.mean(0)) / X.std(0)).astype(np.float32)
        # far from every prototype the kernel distance rounds to 2
        far = (X[:20] + np.float32(25.0)).astype(np.float32)
        return X, y, np.concatenate([X, far])

    @staticmethod
    def _run(model, X, **kwargs):
        from prosemble.core.onnx_export import export_onnx
        exported = export_onnx(model, batch_size=-1, **kwargs)
        return ort.InferenceSession(exported.SerializeToString()).run(None, {'X': X})

    @pytest.mark.parametrize('rule', ['nearest', 'posterior'])
    @pytest.mark.parametrize('name', ['DKRSLVQ', 'DKMRSLVQ', 'DKLMRSLVQ'])
    def test_supervised(self, iris, name, rule):
        import prosemble.models as models
        X, y, X_all = iris
        model = getattr(models, name)(n_prototypes_per_class=3, max_iter=20,
                                      decision_rule=rule).fit(X, y)
        npt.assert_array_equal(self._run(model, X_all)[0],
                               np.asarray(model.predict(X_all)))
        model.calibrate(X, y)
        labels, confidence = self._run(model, X_all, reject_threshold=0.7)
        npt.assert_array_equal(
            labels, np.asarray(model.predict_with_rejection(X_all, confidence=0.7)))
        proba = np.asarray(model.predict_proba(X_all))
        index = np.searchsorted(np.asarray(model.classes_),
                                np.asarray(model.predict(X_all)))
        npt.assert_allclose(confidence, proba[np.arange(len(X_all)), index], atol=1e-5)

    @pytest.mark.parametrize('with_outliers', [False, True])
    def test_one_class(self, iris, with_outliers):
        from prosemble.models import OCDKRSLVQ
        X, y, X_all = iris
        model = OCDKRSLVQ(n_prototypes=3, max_iter=20, target_label=0)
        if with_outliers:
            model.fit(X, np.where(y == 0, 0, 1))
        else:
            model.fit(X[y == 0])
        out = self._run(model, X_all)[0]
        assert out.dtype == np.int32
        npt.assert_array_equal(out, np.asarray(model.predict(X_all)))
