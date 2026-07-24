"""Lightweight LSTM-Transformer prediction module for edge-fog-cloud computing.

Reference implementation accompanying:
    D. Yadav and S. Sheoran, "A Lightweight LSTM-Transformer Prediction Module
    for Resource Availability in Edge-Fog-Cloud Computing."

Public API is intentionally small; see the submodules for details.
"""

from .data import EFCData, load_config
from .models import build_model, MODEL_REGISTRY
from .metrics import regression_metrics

__all__ = [
    "EFCData",
    "load_config",
    "build_model",
    "MODEL_REGISTRY",
    "regression_metrics",
]

__version__ = "1.0.0"
