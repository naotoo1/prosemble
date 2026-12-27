# Prosemble

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/prosemble.svg)](https://pypi.org/project/prosemble/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/naotoo1/prosemble/actions/workflows/ci.yml/badge.svg)](https://github.com/naotoo1/prosemble/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/prosemble/badge/?version=latest)](https://prosemble.readthedocs.io/en/latest/)

## Description

This is a JAX-based Python toolbox for research and application of prototype-based machine learning methods and other interpretable models. All models are JIT-compiled and run on CPU, GPU and TPU. The focus of Prosemble is ease-of-use, extensibility and speed.

## Models

Prosemble has over 130 models. Click a family to see its models; every name leads to its API page. [Choosing a model](https://prosemble.readthedocs.io/en/latest/getting_started/choosing_a_model.html) says when to use each one.

<details>
<summary><strong>Prototype classifiers</strong> (7)</summary>

| Model | Name |
| --- | --- |
| [`GLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GLVQ.html) | Generalized Learning Vector Quantization |
| [`GLVQ1`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GLVQ1.html) | GLVQ with LVQ1-style loss |
| [`GLVQ21`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GLVQ21.html) | GLVQ with LVQ2.1-style loss |
| [`CELVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.CELVQ.html) | Cross-Entropy Learning Vector Quantization |
| [`LVQ1`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LVQ1.html) | Learning Vector Quantization 1 |
| [`LVQ21`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LVQ21.html) | Learning Vector Quantization 2.1 |
| [`MedianLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.MedianLVQ.html) | Median Learning Vector Quantization |

</details>
<details>
<summary><strong>Metric learning</strong> (5)</summary>

| Model | Name |
| --- | --- |
| [`GRLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GRLVQ.html) | Generalized Relevance Learning Vector Quantization |
| [`GMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GMLVQ.html) | Generalized Matrix Learning Vector Quantization |
| [`LGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LGMLVQ.html) | Localized Generalized Matrix Learning Vector Quantization |
| [`IRMA`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.IRMA.html) | Iterated Relevance Matrix Analysis |
| [`GTLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GTLVQ.html) | Generalized Tangent Learning Vector Quantization |

</details>
<details>
<summary><strong>Probabilistic classifiers</strong> (4)</summary>

| Model | Name |
| --- | --- |
| [`SLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SLVQ.html) | Soft Learning Vector Quantization |
| [`RSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RSLVQ.html) | Robust Soft Learning Vector Quantization |
| [`MRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.MRSLVQ.html) | Matrix Robust Soft Learning Vector Quantization |
| [`LMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LMRSLVQ.html) | Localized Matrix Robust Soft Learning Vector Quantization |

</details>
<details>
<summary><strong>Neural Gas classifiers</strong> (13)</summary>

| Model | Name |
| --- | --- |
| [`SNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SNG.html) | Supervised Neural Gas |
| [`SRNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SRNG.html) | Supervised Relevance Neural Gas |
| [`SMNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SMNG.html) | Supervised Matrix Neural Gas |
| [`SCMNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SCMNG.html) | Supervised Class-wise Matrix Neural Gas |
| [`SLNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SLNG.html) | Supervised Localized Matrix Neural Gas |
| [`STNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.STNG.html) | Supervised Tangent Neural Gas |
| [`CELVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.CELVQ_NG.html) | Cross-Entropy LVQ with Neural Gas cooperation |
| [`MCELVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.MCELVQ_NG.html) | Matrix Cross-Entropy LVQ with Neural Gas cooperation |
| [`LCELVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LCELVQ_NG.html) | Localized Matrix Cross-Entropy LVQ with Neural Gas cooperation |
| [`TCELVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.TCELVQ_NG.html) | Tangent Cross-Entropy LVQ with Neural Gas cooperation |
| [`RSLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RSLVQ_NG.html) | Robust Soft LVQ with Neural Gas cooperation |
| [`MRSLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.MRSLVQ_NG.html) | Matrix Robust Soft LVQ with Neural Gas cooperation |
| [`LMRSLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LMRSLVQ_NG.html) | Localized Matrix Robust Soft LVQ with Neural Gas cooperation |

</details>
<details>
<summary><strong>Distributional prototypes</strong> (6)</summary>

| Model | Name |
| --- | --- |
| [`WGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.WGLVQ.html) | Wasserstein Generalized Learning Vector Quantization |
| [`WGRLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.WGRLVQ.html) | Wasserstein Generalized Relevance Learning Vector Quantization |
| [`WGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.WGMLVQ.html) | Wasserstein Generalized Matrix Learning Vector Quantization |
| [`WRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.WRSLVQ.html) | Wasserstein Robust Soft LVQ |
| [`WMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.WMRSLVQ.html) | Wasserstein Matrix Robust Soft LVQ |
| [`WLMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.WLMRSLVQ.html) | Wasserstein Local Matrix Robust Soft LVQ |

</details>
<details>
<summary><strong>Deep, Siamese and image models</strong> (10)</summary>

| Model | Name |
| --- | --- |
| [`LVQMLN`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.LVQMLN.html) | LVQ Multi-Layer Network |
| [`PLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.PLVQ.html) | Probabilistic LVQ with learned nonlinear transformation |
| [`SiameseGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SiameseGLVQ.html) | GLVQ with a learned embedding network |
| [`SiameseGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SiameseGMLVQ.html) | GMLVQ with a learned embedding network |
| [`SiameseGTLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SiameseGTLVQ.html) | GTLVQ with a learned embedding network |
| [`ImageGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.ImageGLVQ.html) | GLVQ with a CNN embedding network |
| [`ImageGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.ImageGMLVQ.html) | GMLVQ with a CNN embedding network |
| [`ImageGTLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.ImageGTLVQ.html) | GTLVQ with a CNN embedding network |
| [`CBC`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.CBC.html) | Classification-By-Components |
| [`ImageCBC`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.ImageCBC.html) | CBC with a CNN embedding network |

</details>
<details>
<summary><strong>Differentiating kernels</strong> (9)</summary>

| Model | Name |
| --- | --- |
| [`DKGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKGLVQ.html) | Differentiating Kernel GLVQ |
| [`DKGRLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKGRLVQ.html) | Differentiating Kernel GRLVQ |
| [`DKGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKGMLVQ.html) | Differentiating Kernel GMLVQ with Exponential Kernel |
| [`DKRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKRSLVQ.html) | Differentiable Kernel Robust Soft LVQ |
| [`DKMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKMRSLVQ.html) | Differentiable Kernel Matrix Robust Soft LVQ |
| [`DKLMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKLMRSLVQ.html) | Differentiable Kernel Local Matrix Robust Soft LVQ |
| [`DKGLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKGLVQ_NG.html) | Differentiating Kernel GLVQ with Neural Gas cooperation |
| [`DKGRLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKGRLVQ_NG.html) | Differentiating Kernel GRLVQ with Neural Gas cooperation |
| [`DKGMLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKGMLVQ_NG.html) | Differentiating Kernel GMLVQ with Neural Gas cooperation |

</details>
<details>
<summary><strong>Riemannian manifolds</strong> (18)</summary>

| Model | Name |
| --- | --- |
| [`RiemannianSRNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianSRNG.html) | Supervised Riemannian Neural Gas |
| [`RiemannianSMNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianSMNG.html) | Supervised Riemannian Matrix Neural Gas |
| [`RiemannianSLNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianSLNG.html) | Supervised Riemannian Localized Matrix Neural Gas |
| [`RiemannianSTNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianSTNG.html) | Supervised Riemannian Tangent Neural Gas |
| [`RiemannianRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianRSLVQ.html) | Riemannian Robust Soft LVQ |
| [`RiemannianMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianMRSLVQ.html) | Riemannian Matrix Robust Soft LVQ |
| [`RiemannianDKGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKGLVQ.html) | Riemannian Differentiating Kernel GLVQ |
| [`RiemannianDKGRLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKGRLVQ.html) | Riemannian Differentiating Kernel GRLVQ |
| [`RiemannianDKGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKGMLVQ.html) | Riemannian Differentiating Kernel GMLVQ |
| [`RiemannianDKSMNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKSMNG.html) | Riemannian Differentiating Kernel SMNG |
| [`RiemannianDKSLNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKSLNG.html) | Riemannian Differentiating Kernel SLNG |
| [`RiemannianDKSTNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKSTNG.html) | Riemannian Differentiating Kernel STNG |
| [`RiemannianDKRSMNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKRSMNG.html) | Riemannian Differentiating Kernel Relevance SMNG |
| [`RiemannianDKMSMNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKMSMNG.html) | Riemannian Differentiating Kernel Matrix SMNG |
| [`RiemannianDKRSLNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKRSLNG.html) | Riemannian Differentiating Kernel Relevance SLNG |
| [`RiemannianDKMSLNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKMSLNG.html) | Riemannian Differentiating Kernel Matrix SLNG |
| [`RiemannianDKRSTNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKRSTNG.html) | Riemannian Differentiating Kernel Relevance STNG |
| [`RiemannianDKMSTNG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianDKMSTNG.html) | Riemannian Differentiating Kernel Matrix STNG |

</details>
<details>
<summary><strong>Time series</strong> (3)</summary>

| Model | Name |
| --- | --- |
| [`SoftDTWRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SoftDTWRSLVQ.html) | Soft-DTW Robust Soft LVQ |
| [`SoftDTWMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SoftDTWMRSLVQ.html) | Soft-DTW Matrix Robust Soft LVQ |
| [`OCAlignmentDensity`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCAlignmentDensity.html) | One-class density model of time series under monotone alignment |

</details>
<details>
<summary><strong>Nearest neighbours and nearest prototype</strong> (2)</summary>

| Model | Name |
| --- | --- |
| [`KNN`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KNN.html) | K-Nearest Neighbors |
| [`NPC`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.NPC.html) | Nearest class mean, a simple baseline |

</details>
<details>
<summary><strong>One-class classification</strong> (30)</summary>

| Model | Name |
| --- | --- |
| [`OCGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGLVQ.html) | One-Class Generalized Learning Vector Quantization |
| [`OCGRLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGRLVQ.html) | One-Class GRLVQ with per-feature relevance weighting |
| [`OCGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGMLVQ.html) | One-Class GMLVQ with global Omega projection |
| [`OCLGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCLGMLVQ.html) | One-Class LGMLVQ with per-prototype Omega projections |
| [`OCGTLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGTLVQ.html) | One-Class GTLVQ with per-prototype tangent subspaces |
| [`OCGLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGLVQ_NG.html) | One-Class GLVQ with Neural Gas cooperation |
| [`OCGRLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGRLVQ_NG.html) | One-Class GRLVQ with Neural Gas cooperation |
| [`OCGMLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGMLVQ_NG.html) | One-Class GMLVQ with Neural Gas cooperation |
| [`OCLGMLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCLGMLVQ_NG.html) | One-Class LGMLVQ with Neural Gas cooperation |
| [`OCGTLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCGTLVQ_NG.html) | One-Class GTLVQ with Neural Gas cooperation |
| [`OCRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCRSLVQ.html) | One-Class Robust Soft LVQ |
| [`OCMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCMRSLVQ.html) | One-Class Matrix Robust Soft LVQ |
| [`OCLMRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCLMRSLVQ.html) | One-Class Localized Matrix Robust Soft LVQ |
| [`OCRSLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCRSLVQ_NG.html) | One-Class RSLVQ with Neural Gas cooperation |
| [`OCMRSLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCMRSLVQ_NG.html) | One-Class Matrix RSLVQ with Neural Gas cooperation |
| [`OCLMRSLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCLMRSLVQ_NG.html) | One-Class Local Matrix RSLVQ with Neural Gas cooperation |
| [`SVQOCC`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SVQOCC.html) | Supervised Vector Quantization One-Class Classification |
| [`SVQOCC_R`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SVQOCC_R.html) | Relevance-Weighted SVQ-OCC |
| [`SVQOCC_M`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SVQOCC_M.html) | Matrix SVQ-OCC with global Omega projection |
| [`SVQOCC_LM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SVQOCC_LM.html) | Local Matrix SVQ-OCC with per-prototype Omega projections |
| [`SVQOCC_T`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SVQOCC_T.html) | Tangent SVQ-OCC with per-prototype tangent subspaces |
| [`OCDKRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKRSLVQ.html) | One-class differentiable kernel robust soft LVQ |
| [`OCWRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCWRSLVQ.html) | One-class Wasserstein robust soft LVQ |
| [`OCRiemannianRSLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCRiemannianRSLVQ.html) | One-class Riemannian robust soft LVQ |
| [`OCDKGLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKGLVQ.html) | One-Class Differentiating Kernel GLVQ |
| [`OCDKGRLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKGRLVQ.html) | One-Class Differentiating Kernel GRLVQ |
| [`OCDKGMLVQ`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKGMLVQ.html) | One-Class Differentiating Kernel GMLVQ |
| [`OCDKGLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKGLVQ_NG.html) | One-Class Differentiating Kernel GLVQ with Neural Gas cooperation |
| [`OCDKGRLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKGRLVQ_NG.html) | One-Class Differentiating Kernel GRLVQ with Neural Gas cooperation |
| [`OCDKGMLVQ_NG`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.OCDKGMLVQ_NG.html) | One-Class Differentiating Kernel GMLVQ with Neural Gas cooperation |

</details>
<details>
<summary><strong>Clustering</strong> (18)</summary>

| Model | Name |
| --- | --- |
| [`FCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.FCM.html) | Fuzzy C-Means |
| [`PCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.PCM.html) | Possibilistic C-Means |
| [`FPCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.FPCM.html) | Fuzzy Possibilistic C-Means |
| [`PFCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.PFCM.html) | Possibilistic Fuzzy C-Means |
| [`AFCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.AFCM.html) | Adaptive Fuzzy C-Means |
| [`IPCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.IPCM.html) | Improved Possibilistic C-Means |
| [`IPCM2`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.IPCM2.html) | Improved Possibilistic C-Means 2 |
| [`BGPC`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.BGPC.html) | Basic Graded Possibilistic Clustering |
| [`KFCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KFCM.html) | Kernel Fuzzy C-Means |
| [`KPCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KPCM.html) | Kernel Possibilistic C-Means |
| [`KFPCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KFPCM.html) | Kernel Fuzzy Possibilistic C-Means |
| [`KPFCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KPFCM.html) | Kernel Possibilistic Fuzzy C-Means |
| [`KAFCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KAFCM.html) | Kernel Adaptive Fuzzy C-Means |
| [`KIPCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KIPCM.html) | Kernel Improved Possibilistic C-Means |
| [`KIPCM2`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KIPCM2.html) | Kernel Improved Possibilistic C-Means 2 |
| [`HCM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.HCM.html) | Hard C-Means (K-Means) |
| [`Kmeans`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.Kmeans.html) | Another name for KMeansPlusPlus |
| [`KMeansPlusPlus`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KMeansPlusPlus.html) | K-Means++ |

</details>
<details>
<summary><strong>Topology-preserving maps</strong> (9)</summary>

| Model | Name |
| --- | --- |
| [`NeuralGas`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.NeuralGas.html) | Neural Gas |
| [`GrowingNeuralGas`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.GrowingNeuralGas.html) | Growing Neural Gas |
| [`KohonenSOM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.KohonenSOM.html) | Standard Kohonen Self-Organizing Map |
| [`HeskesSOM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.HeskesSOM.html) | Heskes Self-Organizing Map |
| [`SOM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.SOM.html) | Self-Organizing Map, minimal version |
| [`RiemannianNeuralGas`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.RiemannianNeuralGas.html) | Riemannian Neural Gas |
| [`DKNeuralGas`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKNeuralGas.html) | Differentiating Kernel Neural Gas |
| [`DKKohonenSOM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKKohonenSOM.html) | Differentiating Kernel Kohonen SOM |
| [`DKHeskesSOM`](https://prosemble.readthedocs.io/en/latest/api/generated/prosemble.models.DKHeskesSOM.html) | Differentiating Kernel Heskes SOM |

</details>

## Installation

Prosemble can be installed using pip:

```bash
pip install prosemble
```

JAX is installed automatically. For GPU support (CUDA 12):

```bash
pip install "prosemble[jax-cuda12]"
```

To install the development version:

```bash
git clone https://github.com/naotoo1/prosemble.git
cd prosemble
pip install -e ".[all]"
```

To try Prosemble without installing it, with [uv](https://docs.astral.sh/uv/):

```bash
uv run --with prosemble python
```

## Use with an AI assistant

Prosemble includes an agent skill (from version 2.5.2): a guide that helps AI assistants choose, train, evaluate and interpret its models. With [uv](https://docs.astral.sh/uv/) installed, connect it once from your project folder:

```bash
uvx library-skills install --skill prosemble --yes
```

Without `uv`, take the skill from GitHub, at the tag of your prosemble version:

```bash
# with Node.js
npx skills add naotoo1/prosemble@v2.5.2 --skill prosemble

# with Nix
nix run github:numtide/llm-agents.nix#skills -- add naotoo1/prosemble@v2.5.2 --skill prosemble
```

This copy does not follow the installed version: repeat the command after an update.

<details>
<summary>What the skill covers</summary>

- choosing a model, with the advantages and limits of each family
- preparing the input and splitting the data
- tuning, evaluation and the comparison of models
- reading prototypes and relevances, and what they do not show
- a complete example for each kind of task

</details>

The page [Use with an AI assistant](https://prosemble.readthedocs.io/en/latest/getting_started/ai_assistants.html) shows other ways to connect it and what to check in the results.

## Documentation

The full documentation is available at [prosemble.readthedocs.io](https://prosemble.readthedocs.io).

To build locally:

```bash
cd sphinx-docs && make html
```

## Examples

See the [examples/](examples/) directory.

## Development

Prosemble provides a reproducible development environment using [devenv](https://devenv.sh/getting-started/):

```bash
git clone https://github.com/naotoo1/prosemble.git
cd prosemble
devenv shell
uv sync --extra jax --extra dev
uv run pytest tests/ -x -q
```

## Citation

```bibtex
@misc{Otoo_Prosemble_2022,
  author       = {Otoo, Nana Abeka},
  title        = {Prosemble},
  year         = {2022},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/naotoo1/Prosemble}},
}
```
