"""odorclf - integer-based odor classification for the LP-enose firmware.

The package trains classifiers on integer electronic-nose features and exports
them in the exact form consumed by the LP-enose ESP32-C6 LP-core firmware
(``main/lp_core/model_params.h``), alongside conventional Python artifacts
(joblib, pickle, ONNX) for host-side inference.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
