"""sample-amp-pred: predict peptide antibacterial activity with sAMPle's bundled classifier."""

__version__ = "0.1.0"

from .knn import (
    KnnClassificationResult,
    KnnPotencyResult,
    list_knn_models,
    load_knn_index,
    predict_knn_classification,
    predict_knn_potency,
    resolve_knn_model,
)
from .model import (
    DEFAULT_THRESHOLD,
    ModelBundle,
    PredictionResult,
    RegressionModelBundle,
    RegressionPredictionResult,
    list_regression_models,
    load_bundled_model,
    load_regression_model,
    predict,
    predict_regression,
)

__all__ = [
    "__version__",
    "DEFAULT_THRESHOLD",
    "KnnClassificationResult",
    "KnnPotencyResult",
    "ModelBundle",
    "PredictionResult",
    "RegressionModelBundle",
    "RegressionPredictionResult",
    "list_knn_models",
    "list_regression_models",
    "load_bundled_model",
    "load_knn_index",
    "load_regression_model",
    "predict",
    "predict_knn_classification",
    "predict_knn_potency",
    "predict_regression",
    "resolve_knn_model",
]
