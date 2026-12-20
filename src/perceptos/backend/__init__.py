"""Layer 2: the `Backend` interface, its adapters and `BackendRegistry`.

Imports only from the foundation layer.
"""

from perceptos.backend.base import Backend
from perceptos.backend.default_backend import DefaultBackend
from perceptos.backend.easyocr_adapter import EasyOCRAdapter
from perceptos.backend.face_adapter import YuNetFaceAdapter
from perceptos.backend.moderation_adapter import TransformersModerationAdapter
from perceptos.backend.onnx_adapter import OnnxAdapter
from perceptos.backend.registry import BackendRegistry
from perceptos.backend.remote_adapter import RemoteAdapter
from perceptos.backend.restricted.insightface import InsightFaceAdapter
from perceptos.backend.tesseract_adapter import TesseractAdapter
from perceptos.backend.ultralytics_adapter import UltralyticsAdapter

__all__ = [
    "Backend",
    "BackendRegistry",
    "DefaultBackend",
    "EasyOCRAdapter",
    "InsightFaceAdapter",
    "OnnxAdapter",
    "RemoteAdapter",
    "TesseractAdapter",
    "TransformersModerationAdapter",
    "UltralyticsAdapter",
    "YuNetFaceAdapter",
]
