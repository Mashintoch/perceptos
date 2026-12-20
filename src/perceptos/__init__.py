"""PerceptOS Engine: open-source computer vision on ONNX Runtime and MediaPipe.

Applications import from this module. The `foundation`, `models`, `access`,
`backend`, `orchestration` and `plugins` packages are for extension authors and
are not covered by the stability guarantee of the top-level API.

Quick start (local, no keys):
    >>> import perceptos
    >>> perceptos.detect("photo.jpg", conf=0.4).to_dict()     # default Engine
    >>> eng = perceptos.Engine()
    >>> eng.classify("photo.jpg", labels=["forklift", "pallet"])

`Client` (API keys, tiers, quotas) remains for self-hosters who meter local use.
"""

from perceptos.access.keys import ApiKeyValidator, HashedApiKeyValidator, InMemoryApiKeyValidator
from perceptos.access.quota import UsageReport
from perceptos.access.tiers import Tier
from perceptos.api.async_client import AsyncClient
from perceptos.api.client import (
    Client,
    ContentModerator,
    FaceDetector,
    ImageClassifier,
    ObjectDetector,
    TextExtractor,
)
from perceptos.api.engine import (
    Engine,
    classify,
    depth,
    detect,
    faces,
    get_engine,
    moderate,
    ocr,
    pose,
    segment,
)
from perceptos.foundation.config import Config, InputPolicy
from perceptos.foundation.errors import (
    AccessDeniedError,
    AdapterError,
    BackendUnavailableError,
    ConfigurationError,
    ExpiredApiKeyError,
    InvalidApiKeyError,
    ModelDownloadError,
    NoBackendError,
    PerceptosError,
    QuotaExceededError,
    RateLimitedError,
    RemoteError,
    RevokedApiKeyError,
    ValidationError,
    VisualizationUnavailableError,
)
from perceptos.foundation.schemas import (
    SCHEMA_VERSION,
    BatchItem,
    ClassificationResult,
    DepthResult,
    DetectionResult,
    Face,
    FaceResult,
    Image,
    ModerationResult,
    OcrResult,
    PoseResult,
    Result,
    SegmentationResult,
    Task,
    TextRegion,
    Video,
    VideoDetectionResult,
)
from perceptos.pipelines import Pipeline, PipelineResult, PipelineStepError, PipelineValidationError

__version__ = "1.0.0"

__all__ = [
    "SCHEMA_VERSION",
    "AccessDeniedError",
    "AdapterError",
    "ApiKeyValidator",
    "AsyncClient",
    "BackendUnavailableError",
    "BatchItem",
    "ClassificationResult",
    "Client",
    "Config",
    "ConfigurationError",
    "ContentModerator",
    "DepthResult",
    "DetectionResult",
    "Engine",
    "ExpiredApiKeyError",
    "Face",
    "FaceDetector",
    "FaceResult",
    "HashedApiKeyValidator",
    "Image",
    "ImageClassifier",
    "InMemoryApiKeyValidator",
    "InputPolicy",
    "InvalidApiKeyError",
    "ModelDownloadError",
    "ModerationResult",
    "NoBackendError",
    "ObjectDetector",
    "OcrResult",
    "PerceptosError",
    "Pipeline",
    "PipelineResult",
    "PipelineStepError",
    "PipelineValidationError",
    "PoseResult",
    "QuotaExceededError",
    "RateLimitedError",
    "RemoteError",
    "Result",
    "RevokedApiKeyError",
    "SegmentationResult",
    "Task",
    "TextExtractor",
    "TextRegion",
    "Tier",
    "UsageReport",
    "ValidationError",
    "Video",
    "VideoDetectionResult",
    "VisualizationUnavailableError",
    "__version__",
    "classify",
    "depth",
    "detect",
    "faces",
    "get_engine",
    "moderate",
    "ocr",
    "pose",
    "segment",
]
