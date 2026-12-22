"""
Prosemble models - JAX-based implementations
"""

# JAX-based models (require JAX installation)
try:
    from .base import FuzzyClusteringBase, NotFittedError
    from .prototype_base import SupervisedPrototypeModel, UnsupervisedPrototypeModel

    # Unsupervised clustering models
    from .afcm import AFCM
    from .bgpc import BGPC
    from .fcm import FCM
    from .fpcm import FPCM
    from .hcm import HCM
    from .ipcm import IPCM
    from .ipcm2 import IPCM2
    from .kafcm import KAFCM
    from .kfcm import KFCM
    from .kfpcm import KFPCM
    from .kipcm import KIPCM
    from .kipcm2 import KIPCM2
    from .kmeans import KMeansPlusPlus, Kmeans
    from .knn import KNN
    from .kpcm import KPCM
    from .kpfcm import KPFCM
    from .npc import NPC
    from .pcm import PCM
    from .pfcm import PFCM
    from .som import SOM

    # Supervised prototype models (LVQ family)
    from .glvq import GLVQ, GLVQ1, GLVQ21
    from .relevance_lvq import GRLVQ
    from .sng import SNG
    from .srng import SRNG
    from .smng import SMNG
    from .scmng import SCMNG
    from .slng import SLNG
    from .stng import STNG
    from .matrix_lvq import GMLVQ
    from .irma import IRMA, _OneClassIRMA
    from .local_matrix_lvq import LGMLVQ
    from .tangent_lvq import GTLVQ
    from .crossentropy_lvq import CELVQ
    from .celvq_ng import CELVQ_NG
    from .mcelvq_ng import MCELVQ_NG
    from .lcelvq_ng import LCELVQ_NG
    from .tcelvq_ng import TCELVQ_NG
    from .lvq1 import LVQ1
    from .lvq21 import LVQ21
    from .median_lvq import MedianLVQ
    from .probabilistic_lvq import SLVQ, RSLVQ
    from .matrix_rslvq import MRSLVQ, LMRSLVQ
    from .rslvq_ng import RSLVQ_NG
    from .mrslvq_ng import MRSLVQ_NG, LMRSLVQ_NG
    from .cbc import CBC
    from .lvqmln import LVQMLN
    from .plvq import PLVQ
    from .siamese_lvq import SiameseGLVQ, SiameseGMLVQ, SiameseGTLVQ
    from .image_lvq import ImageGLVQ, ImageGMLVQ, ImageGTLVQ
    from .image_cbc import ImageCBC

    # Supervised Riemannian Neural Gas
    from .riemannian_srng import RiemannianSRNG
    from .riemannian_smng import RiemannianSMNG
    from .riemannian_slng import RiemannianSLNG
    from .riemannian_stng import RiemannianSTNG

    # Riemannian Differentiating Kernel
    from .riemannian_dk_glvq import RiemannianDKGLVQ
    from .riemannian_dk_relevance_lvq import RiemannianDKGRLVQ
    from .riemannian_dk_matrix_lvq import RiemannianDKGMLVQ
    from .riemannian_dk_smng import RiemannianDKSMNG
    from .riemannian_dk_slng import RiemannianDKSLNG
    from .riemannian_dk_stng import RiemannianDKSTNG
    from .riemannian_dk_r_smng import RiemannianDKRSMNG
    from .riemannian_dk_m_smng import RiemannianDKMSMNG
    from .riemannian_dk_r_slng import RiemannianDKRSLNG
    from .riemannian_dk_m_slng import RiemannianDKMSLNG
    from .riemannian_dk_r_stng import RiemannianDKRSTNG
    from .riemannian_dk_m_stng import RiemannianDKMSTNG

    # One-class models
    from .oc_glvq import OCGLVQ
    from .oc_grlvq import OCGRLVQ
    from .oc_gmlvq import OCGMLVQ
    from .oc_lgmlvq import OCLGMLVQ
    from .oc_gtlvq import OCGTLVQ
    from .oc_glvq_ng import OCGLVQ_NG
    from .oc_grlvq_ng import OCGRLVQ_NG
    from .oc_gmlvq_ng import OCGMLVQ_NG
    from .oc_lgmlvq_ng import OCLGMLVQ_NG
    from .oc_gtlvq_ng import OCGTLVQ_NG
    from .oc_rslvq import OCRSLVQ
    from .oc_mrslvq import OCMRSLVQ, OCLMRSLVQ
    from .oc_rslvq_ng import OCRSLVQ_NG
    from .oc_mrslvq_ng import OCMRSLVQ_NG, OCLMRSLVQ_NG
    from .svq_occ import SVQOCC
    from .svq_occ_r import SVQOCC_R
    from .svq_occ_m import SVQOCC_M
    from .svq_occ_lm import SVQOCC_LM
    from .svq_occ_t import SVQOCC_T

    # Unsupervised topology models
    from .neural_gas import NeuralGas
    from .growing_neural_gas import GrowingNeuralGas
    from .kohonen_som import KohonenSOM
    from .heskes_som import HeskesSOM
    from .riemannian_neural_gas import RiemannianNeuralGas

    # Differentiating Kernel models (Villmann, Haase & Kaden, 2015)
    from .dk_glvq import DKGLVQ
    from .dk_relevance_lvq import DKGRLVQ
    from .dk_matrix_lvq import DKGMLVQ
    from .dk_glvq_ng import DKGLVQ_NG
    from .dk_relevance_lvq_ng import DKGRLVQ_NG
    from .dk_matrix_lvq_ng import DKGMLVQ_NG
    from .dk_neural_gas import DKNeuralGas
    from .dk_kohonen_som import DKKohonenSOM
    from .dk_heskes_som import DKHeskesSOM

    # Wasserstein LVQ models
    from .wasserstein_glvq import WGLVQ
    from .wasserstein_gmlvq import WGMLVQ
    from .wasserstein_grlvq import WGRLVQ
    from .wasserstein_rslvq import WRSLVQ
    from .dk_rslvq import DKRSLVQ
    from .riemannian_rslvq import RiemannianRSLVQ
    from .wasserstein_matrix_rslvq import WMRSLVQ, WLMRSLVQ
    from .dk_matrix_rslvq import DKMRSLVQ, DKLMRSLVQ
    from .riemannian_matrix_rslvq import RiemannianMRSLVQ
    from .oc_dk_rslvq import OCDKRSLVQ
    from .oc_wasserstein_rslvq import OCWRSLVQ
    from .oc_riemannian_rslvq import OCRiemannianRSLVQ
    from .soft_dtw_rslvq import SoftDTWRSLVQ
    from .soft_dtw_matrix_rslvq import SoftDTWMRSLVQ
    from .soft_dtw_gmlvq import SoftDTWGMLVQ
    from .oc_alignment_density import OCAlignmentDensity


    # One-Class Differentiating Kernel models
    from .oc_dk_glvq import OCDKGLVQ
    from .oc_dk_relevance_lvq import OCDKGRLVQ
    from .oc_dk_matrix_lvq import OCDKGMLVQ
    from .oc_dk_glvq_ng import OCDKGLVQ_NG
    from .oc_dk_relevance_lvq_ng import OCDKGRLVQ_NG
    from .oc_dk_matrix_lvq_ng import OCDKGMLVQ_NG

    _MODEL_REGISTRY = {
        # Unsupervised clustering
        'FCM': FCM, 'PCM': PCM, 'PFCM': PFCM, 'AFCM': AFCM,
        'FPCM': FPCM, 'HCM': HCM, 'IPCM': IPCM, 'IPCM2': IPCM2,
        'KFCM': KFCM, 'KPCM': KPCM, 'KAFCM': KAFCM, 'KFPCM': KFPCM,
        'KPFCM': KPFCM, 'KIPCM': KIPCM, 'KIPCM2': KIPCM2,
        # Supervised LVQ
        'GLVQ': GLVQ, 'GLVQ1': GLVQ1, 'GLVQ21': GLVQ21,
        'GRLVQ': GRLVQ, 'SNG': SNG, 'SRNG': SRNG, 'SMNG': SMNG, 'SCMNG': SCMNG, 'SLNG': SLNG, 'STNG': STNG,
        'GMLVQ': GMLVQ, 'LGMLVQ': LGMLVQ, 'IRMA': IRMA,
        # IRMA(estimator=OCGMLVQ(...)) builds this one; listed so that saved files load
        '_OneClassIRMA': _OneClassIRMA,
        'GTLVQ': GTLVQ, 'CELVQ': CELVQ, 'CELVQ_NG': CELVQ_NG,
        'MCELVQ_NG': MCELVQ_NG, 'LCELVQ_NG': LCELVQ_NG, 'TCELVQ_NG': TCELVQ_NG,
        'LVQ1': LVQ1, 'LVQ21': LVQ21, 'MedianLVQ': MedianLVQ,
        'SLVQ': SLVQ, 'RSLVQ': RSLVQ,
        'MRSLVQ': MRSLVQ, 'LMRSLVQ': LMRSLVQ,
        'RSLVQ_NG': RSLVQ_NG, 'MRSLVQ_NG': MRSLVQ_NG, 'LMRSLVQ_NG': LMRSLVQ_NG,
        'CBC': CBC,
        'LVQMLN': LVQMLN, 'PLVQ': PLVQ,
        'SiameseGLVQ': SiameseGLVQ, 'SiameseGMLVQ': SiameseGMLVQ,
        'SiameseGTLVQ': SiameseGTLVQ,
        'ImageGLVQ': ImageGLVQ, 'ImageGMLVQ': ImageGMLVQ,
        'ImageGTLVQ': ImageGTLVQ, 'ImageCBC': ImageCBC,
        # Supervised Riemannian NG
        'RiemannianSRNG': RiemannianSRNG, 'RiemannianSMNG': RiemannianSMNG,
        'RiemannianSLNG': RiemannianSLNG, 'RiemannianSTNG': RiemannianSTNG,
        # Riemannian Differentiating Kernel
        'RiemannianDKGLVQ': RiemannianDKGLVQ,
        'RiemannianDKGRLVQ': RiemannianDKGRLVQ,
        'RiemannianDKGMLVQ': RiemannianDKGMLVQ,
        'RiemannianDKSMNG': RiemannianDKSMNG,
        'RiemannianDKSLNG': RiemannianDKSLNG,
        'RiemannianDKSTNG': RiemannianDKSTNG,
        'RiemannianDKRSMNG': RiemannianDKRSMNG,
        'RiemannianDKMSMNG': RiemannianDKMSMNG,
        'RiemannianDKRSLNG': RiemannianDKRSLNG,
        'RiemannianDKMSLNG': RiemannianDKMSLNG,
        'RiemannianDKRSTNG': RiemannianDKRSTNG,
        'RiemannianDKMSTNG': RiemannianDKMSTNG,
        # One-class GLVQ
        'OCGLVQ': OCGLVQ, 'OCGRLVQ': OCGRLVQ, 'OCGMLVQ': OCGMLVQ,
        'OCLGMLVQ': OCLGMLVQ, 'OCGTLVQ': OCGTLVQ,
        'OCGLVQ_NG': OCGLVQ_NG, 'OCGRLVQ_NG': OCGRLVQ_NG,
        'OCGMLVQ_NG': OCGMLVQ_NG, 'OCLGMLVQ_NG': OCLGMLVQ_NG,
        'OCGTLVQ_NG': OCGTLVQ_NG,
        # One-class RSLVQ
        'OCRSLVQ': OCRSLVQ, 'OCMRSLVQ': OCMRSLVQ, 'OCLMRSLVQ': OCLMRSLVQ,
        'OCRSLVQ_NG': OCRSLVQ_NG, 'OCMRSLVQ_NG': OCMRSLVQ_NG,
        'OCLMRSLVQ_NG': OCLMRSLVQ_NG,
        # One-class SVQ-OCC
        'SVQOCC': SVQOCC, 'SVQOCC_R': SVQOCC_R, 'SVQOCC_M': SVQOCC_M,
        'SVQOCC_LM': SVQOCC_LM, 'SVQOCC_T': SVQOCC_T,
        # Unsupervised topology
        'NeuralGas': NeuralGas, 'GrowingNeuralGas': GrowingNeuralGas,
        'KohonenSOM': KohonenSOM, 'HeskesSOM': HeskesSOM,
        'RiemannianNeuralGas': RiemannianNeuralGas,
        # Differentiating Kernel
        'DKGLVQ': DKGLVQ, 'DKGRLVQ': DKGRLVQ, 'DKGMLVQ': DKGMLVQ,
        'DKRSLVQ': DKRSLVQ, 'WRSLVQ': WRSLVQ,
        'RiemannianRSLVQ': RiemannianRSLVQ,
        'DKMRSLVQ': DKMRSLVQ, 'DKLMRSLVQ': DKLMRSLVQ,
        'WMRSLVQ': WMRSLVQ, 'WLMRSLVQ': WLMRSLVQ,
        'RiemannianMRSLVQ': RiemannianMRSLVQ,
        # One-class soft variants
        'OCDKRSLVQ': OCDKRSLVQ, 'OCWRSLVQ': OCWRSLVQ,
        'OCRiemannianRSLVQ': OCRiemannianRSLVQ,
        # Time series
        'SoftDTWRSLVQ': SoftDTWRSLVQ,
        'SoftDTWMRSLVQ': SoftDTWMRSLVQ,
        'SoftDTWGMLVQ': SoftDTWGMLVQ,
        'OCAlignmentDensity': OCAlignmentDensity,
        'DKGLVQ_NG': DKGLVQ_NG, 'DKGRLVQ_NG': DKGRLVQ_NG,
        'DKGMLVQ_NG': DKGMLVQ_NG,
        'DKNeuralGas': DKNeuralGas, 'DKKohonenSOM': DKKohonenSOM,
        'DKHeskesSOM': DKHeskesSOM,
        # One-Class Differentiating Kernel
        'OCDKGLVQ': OCDKGLVQ, 'OCDKGRLVQ': OCDKGRLVQ,
        'OCDKGMLVQ': OCDKGMLVQ,
        'OCDKGLVQ_NG': OCDKGLVQ_NG, 'OCDKGRLVQ_NG': OCDKGRLVQ_NG,
        'OCDKGMLVQ_NG': OCDKGMLVQ_NG,
        # Wasserstein LVQ
        'WGLVQ': WGLVQ, 'WGMLVQ': WGMLVQ, 'WGRLVQ': WGRLVQ,
    }

    JAX_AVAILABLE = True
except ImportError as e:
    JAX_AVAILABLE = False
    import warnings
    warnings.warn(f"JAX models not available. Install JAX to use prosemble models: pip install jax")

__all__ = [
    # Base classes
    'FuzzyClusteringBase',
    'SupervisedPrototypeModel',
    'UnsupervisedPrototypeModel',
    'NotFittedError',
    # Unsupervised clustering models
    'AFCM', 'BGPC', 'FCM', 'FPCM', 'HCM',
    'IPCM', 'IPCM2',
    'KAFCM', 'KFCM', 'KFPCM', 'KIPCM', 'KIPCM2',
    'KMeansPlusPlus', 'Kmeans',
    'KNN', 'KPCM', 'KPFCM', 'NPC',
    'PCM', 'PFCM', 'SOM',
    # Supervised LVQ family
    'GLVQ', 'GLVQ1', 'GLVQ21',
    'GRLVQ', 'SNG', 'SRNG', 'SMNG', 'SCMNG', 'SLNG', 'STNG',
    'GMLVQ', 'LGMLVQ', 'GTLVQ', 'IRMA',
    'CELVQ', 'CELVQ_NG', 'MCELVQ_NG', 'LCELVQ_NG', 'TCELVQ_NG',
    'LVQ1', 'LVQ21', 'MedianLVQ',
    'SLVQ', 'RSLVQ', 'MRSLVQ', 'LMRSLVQ',
    'RSLVQ_NG', 'MRSLVQ_NG', 'LMRSLVQ_NG',
    'CBC',
    'LVQMLN', 'PLVQ',
    'SiameseGLVQ', 'SiameseGMLVQ', 'SiameseGTLVQ',
    'ImageGLVQ', 'ImageGMLVQ', 'ImageGTLVQ', 'ImageCBC',
    # Supervised Riemannian NG
    'RiemannianSRNG', 'RiemannianSMNG', 'RiemannianSLNG', 'RiemannianSTNG',
    # Riemannian Differentiating Kernel
    'RiemannianDKGLVQ', 'RiemannianDKGRLVQ', 'RiemannianDKGMLVQ',
    'RiemannianDKSMNG', 'RiemannianDKSLNG', 'RiemannianDKSTNG',
    'RiemannianDKRSMNG', 'RiemannianDKMSMNG',
    'RiemannianDKRSLNG', 'RiemannianDKMSLNG',
    'RiemannianDKRSTNG', 'RiemannianDKMSTNG',
    # One-class GLVQ
    'OCGLVQ', 'OCGRLVQ', 'OCGMLVQ', 'OCLGMLVQ', 'OCGTLVQ',
    'OCGLVQ_NG', 'OCGRLVQ_NG', 'OCGMLVQ_NG', 'OCLGMLVQ_NG', 'OCGTLVQ_NG',
    # One-class RSLVQ
    'OCRSLVQ', 'OCMRSLVQ', 'OCLMRSLVQ',
    'OCRSLVQ_NG', 'OCMRSLVQ_NG', 'OCLMRSLVQ_NG',
    # One-class SVQ-OCC
    'SVQOCC', 'SVQOCC_R', 'SVQOCC_M', 'SVQOCC_LM', 'SVQOCC_T',
    # Unsupervised topology
    'NeuralGas', 'GrowingNeuralGas', 'KohonenSOM', 'HeskesSOM',
    'RiemannianNeuralGas',
    # Differentiating Kernel
    'DKGLVQ', 'DKGRLVQ', 'DKGMLVQ',
    'DKGLVQ_NG', 'DKGRLVQ_NG', 'DKGMLVQ_NG',
    'DKNeuralGas', 'DKKohonenSOM', 'DKHeskesSOM',
    # One-Class Differentiating Kernel
    'OCDKGLVQ', 'OCDKGRLVQ', 'OCDKGMLVQ',
    'OCDKGLVQ_NG', 'OCDKGRLVQ_NG', 'OCDKGMLVQ_NG',
    # Wasserstein LVQ
    'WGLVQ', 'WGMLVQ', 'WGRLVQ',
    # Soft variants
    'DKRSLVQ', 'WRSLVQ', 'RiemannianRSLVQ',
    'DKMRSLVQ', 'DKLMRSLVQ', 'WMRSLVQ', 'WLMRSLVQ',
    'RiemannianMRSLVQ',
    # One-class soft variants
    'OCDKRSLVQ', 'OCWRSLVQ', 'OCRiemannianRSLVQ',
    # Time series
    'SoftDTWRSLVQ',
    'SoftDTWMRSLVQ',
    'SoftDTWGMLVQ',
    'OCAlignmentDensity',
    # Status
    'JAX_AVAILABLE',
]
