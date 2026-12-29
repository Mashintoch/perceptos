"""Model registry entries: one :class:`ModelSpec` per model.

Licence classes (docs/MODEL_LICENCES.md):

* **green**: permissive code and weights, training data owned, consented or licensed.
* **amber**: permissive code and weights, but research-only or undisclosed training data.
  Used as defaults where no green model is good enough, and listed with the caveat.
* **red**: weights or code that forbid or restrict commercial or network use.

``commercial_safe`` is what the server checks: ``perceptos serve`` refuses a model
with ``commercial_safe=False`` unless ``PERCEPTOS_ALLOW_NONCOMMERCIAL=1``. Every red
model is not commercial-safe, and neither is YuNet (amber, but trained on WIDER FACE,
which is CC BY-NC-ND).

Keep this module standard-library only: ``scripts/check_model_urls.py`` loads it by path
in CI before perceptos or any of its dependencies are installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LicenceClass(str, Enum):
    GREEN = "green"
    AMBER = "amber"
    RED = "red"


@dataclass(frozen=True)
class ModelFile:
    """One downloadable file of a model.

    Attributes:
        name: File name inside the model's cache directory.
        url: Pinned download URL (a commit or version, never a moving branch).
            ``None`` for our own exports while `EXPORTS_BASE_URL` is unset.
        sha256: Expected SHA-256, lowercase hex. ``None`` only for exports never built;
            ``scripts/export`` then records a local pin.
        size: Expected size in bytes (checked after download).
    """

    name: str
    url: str | None
    sha256: str | None
    size: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    """A model the engine can run.

    Attributes:
        id: Registry id (``perceptos models pull <id>``, the ``model`` request field).
        task: The task it serves (``detect``, ``classify``, ...). Models that serve
            two tasks (SigLIP 2) list the primary one; see `also_tasks`.
        licence_class: green, amber or red.
        licence: The weights' licence (SPDX id where there is one).
        licence_url: Where the weights' licence is stated.
        source_url: The model's home (repository or card).
        files: The files to download. Empty when a third-party package fetches
            its own weights (`managed_by`).
        commercial_safe: Whether the hosted service may serve it.
        extra: The pip extra that installs its runtime, if not in the base install.
        runtime: ``onnxruntime``, ``mediapipe`` or the third-party package used.
        data_note: One line on the training data.
        description: One line for ``perceptos models list``.
        export_script: For our own ONNX exports, the script in ``scripts/export``.
        managed_by: For models whose package downloads its own weights.
        also_tasks: Other tasks this model serves.
        onnx_files: Our ONNX conversion of `files`, for runtimes without MediaPipe (the
            JavaScript package); the Python engine doesn't use it. Order matters: for pose,
            the detector first, then the landmarks.
    """

    id: str
    task: str
    licence_class: LicenceClass
    licence: str
    licence_url: str
    source_url: str
    files: tuple[ModelFile, ...]
    commercial_safe: bool
    extra: str | None = None
    runtime: str = "onnxruntime"
    data_note: str = ""
    description: str = ""
    export_script: str | None = None
    managed_by: str | None = None
    also_tasks: tuple[str, ...] = field(default=())
    onnx_files: tuple[ModelFile, ...] = ()

    @property
    def sha256(self) -> str | None:
        """SHA-256 of the primary (first) file."""
        return self.files[0].sha256 if self.files else None

    @property
    def restricted(self) -> bool:
        """True for models that warn when loaded (red, or not commercial-safe)."""
        return self.licence_class is LicenceClass.RED or not self.commercial_safe

    def serves(self, task: str) -> bool:
        return task == self.task or task in self.also_tasks

    def to_dict(self) -> dict[str, object]:
        """Public description (``GET /v1/models``, ``perceptos models list``)."""
        return {
            "id": self.id,
            "task": self.task,
            "tasks": [self.task, *self.also_tasks],
            "licence": self.licence,
            "class": self.licence_class.value,
            "commercial_safe": self.commercial_safe,
            "licence_url": self.licence_url,
            "source_url": self.source_url,
            "sha256": self.sha256,
            "extra": self.extra,
            "runtime": self.runtime,
        }


#: Public base URL of our own ONNX exports (RF-DETR Nano, RF-DETR-Seg Nano, Marqo NSFW-384)
#: and conversions (`ModelSpec.onnx_files`): a public Cloudflare R2 bucket on a custom domain. Each file lives at
#: ``<base>/<model id>/<sha256>/<file>`` next to its NOTICE.txt and LICENSE.txt, so a URL
#: never changes meaning (see RELEASE.md, "Host the model exports").
#: ``scripts/check_model_urls.py`` checks that every URL downloads and matches its pin.
EXPORTS_BASE_URL: str | None = "https://perceptos-models.mashintoch.com"


def export_url(model_id: str, sha256: str, name: str, base: str | None = None) -> str | None:
    """URL of one of our exports, or ``None`` while no base URL is configured."""
    root = base if base is not None else EXPORTS_BASE_URL
    if root is None:
        return None
    return f"{root.rstrip('/')}/{model_id}/{sha256}/{name}"


def _export_file(model_id: str, sha256: str, size: int, name: str = "model.onnx") -> ModelFile:
    return ModelFile(name, export_url(model_id, sha256, name), sha256, size)


_HF = "https://huggingface.co"
_MP = "https://storage.googleapis.com/mediapipe-models"
_SIGLIP = f"{_HF}/onnx-community/siglip2-base-patch16-224-ONNX/resolve/ba1f3b0843f24bc5417d38e19c37b287d719b2f4"
_DA2_S = f"{_HF}/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d"
_DA2_B = f"{_HF}/onnx-community/depth-anything-v2-base/resolve/dd4557d492cd7b563738ac8d9ccff9094620983c"
_PP_DET = f"{_HF}/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d"
_PP_REC = f"{_HF}/PaddlePaddle/PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622"
_YUNET_COMMIT = "f12e12798e8314f7c074a6656816c048dcc95b7a"

_RFDETR_LICENCE = "https://github.com/roboflow/rf-detr/blob/develop/LICENSE"
_RFDETR_DATA = "DINOv2 backbone; Objects365 (academic only) with SAM2 pseudo-masks; COCO fine-tune"
_SIGLIP_DATA = "WebLI (web-scraped image-text pairs; no consent or licence statement)"

_SPECS: tuple[ModelSpec, ...] = (
    # ---------------------------------------------------------------- defaults
    ModelSpec(
        id="rfdetr-nano",
        task="detect",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url=_RFDETR_LICENCE,
        source_url="https://github.com/roboflow/rf-detr",
        # Our own export (scripts/export/export_rfdetr.py, byte-reproducible).
        files=(
            _export_file("rfdetr-nano", "f40cef2dd2d34d498487fe558f9647a516112b7b3bbaceb2668527ba73711089", 107_826_707),
        ),
        commercial_safe=True,
        data_note=_RFDETR_DATA,
        description="RF-DETR Nano detector, COCO-80 classes, 384 px",
        export_script="scripts/export/export_rfdetr.py --variant nano",
    ),
    ModelSpec(
        id="rfdetr-small",
        task="detect",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url=_RFDETR_LICENCE,
        source_url="https://github.com/roboflow/rf-detr",
        files=(ModelFile("model.onnx", None, None),),
        commercial_safe=True,
        data_note=_RFDETR_DATA,
        description="RF-DETR Small detector (the 'accurate' option), 512 px",
        export_script="scripts/export/export_rfdetr.py --variant small",
    ),
    ModelSpec(
        id="rfdetr-seg-nano",
        task="segment",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url=_RFDETR_LICENCE,
        source_url="https://github.com/roboflow/rf-detr",
        files=(
            _export_file("rfdetr-seg-nano", "b40c2d190e156db85b4aae6fc3f96c935d3b08e170253e755e39731f7916c072", 122_828_184),
        ),
        commercial_safe=True,
        data_note=_RFDETR_DATA,
        description="RF-DETR-Seg Nano instance segmentation, 312 px",
        export_script="scripts/export/export_rfdetr.py --variant seg-nano",
    ),
    ModelSpec(
        id="siglip2-base-224",
        task="classify",
        also_tasks=("moderate",),
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url=f"{_HF}/google/siglip2-base-patch16-224",
        source_url=f"{_HF}/onnx-community/siglip2-base-patch16-224-ONNX",
        files=(
            # fp32 towers. The int8 exports in the same repo were measured against these
            # on 2026-12-06: image embeddings 0.69-0.92 cosine (top-1 label changed on 2 of 3
            # bench photos), text embeddings down to 0.84; both below the 0.99 bar.
            ModelFile(
                "vision_model.onnx",
                f"{_SIGLIP}/onnx/vision_model.onnx",
                "c0573e3f4140c3a7c4e9cc5912bd6b26a033b46a6a8e8af26cbea262b163bcad",
                371_807_752,
            ),
            ModelFile(
                "text_model.onnx",
                f"{_SIGLIP}/onnx/text_model.onnx",
                "baf12d941beabafafb14f7b4adb38dc15be18681b964a84410ec53d9d65e6293",
                1_129_469_657,
            ),
            ModelFile(
                "tokenizer.json",
                f"{_SIGLIP}/tokenizer.json",
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
                34_363_039,
            ),
        ),
        commercial_safe=True,
        data_note=_SIGLIP_DATA,
        description="SigLIP 2 base/16-224 zero-shot (fp32), fixed or custom labels",
    ),
    ModelSpec(
        id="ppocrv5-mobile",
        task="ocr",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url="https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE",
        source_url=f"{_HF}/PaddlePaddle/PP-OCRv5_mobile_det_onnx",
        # PaddlePaddle's own ONNX exports; run through RapidOCR's pipeline.
        files=(
            ModelFile(
                "det.onnx",
                f"{_PP_DET}/inference.onnx",
                "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
                4_826_518,
            ),
            ModelFile(
                "rec.onnx",
                f"{_PP_REC}/inference.onnx",
                "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
                16_534_782,
            ),
            ModelFile(
                "rec.yml",  # holds the recogniser's character dictionary
                f"{_PP_REC}/inference.yml",
                "5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e",
                148_345,
            ),
        ),
        commercial_safe=True,
        runtime="rapidocr (onnxruntime)",
        data_note="PDFs, e-books, synthesis and ERNIE auto-labels; sources not disclosed",
        description="PP-OCRv5 mobile det + rec (PaddlePaddle ONNX) via RapidOCR",
    ),
    ModelSpec(
        id="blazeface-full-range",
        task="face",
        licence_class=LicenceClass.GREEN,
        licence="Apache-2.0",
        licence_url=(
            "https://storage.googleapis.com/mediapipe-assets/"
            "MediaPipe%20BlazeFace%20Model%20Card%20(Full%20Range).pdf"
        ),
        source_url="https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector",
        files=(
            ModelFile(
                "blaze_face_full_range.tflite",
                f"{_MP}/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
                "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b",
                1_083_786,
            ),
        ),
        commercial_safe=True,
        runtime="mediapipe",
        data_note="100K+ consented images (Google)",
        description="MediaPipe BlazeFace full-range face detector, 6 keypoints",
        # scripts/export/convert_mediapipe.py, byte-reproducible.
        onnx_files=(
            _export_file(
                "blazeface-full-range",
                "fa921aa3eaeb7f2134e656a7cba1ae227952f36744406138f79aabd412613d5e",
                1_060_428,
                "blaze_face_full_range.onnx",
            ),
        ),
    ),
    ModelSpec(
        id="marqo-nsfw-384",
        task="moderate",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url=f"{_HF}/Marqo/nsfw-image-detection-384",
        source_url=f"{_HF}/Marqo/nsfw-image-detection-384",
        files=(
            _export_file("marqo-nsfw-384", "d65fd5b12fb202bbf1a0964976ee2cf55ade669a4016c6b4e56b114ccb41f7d6", 22_520_936),
        ),
        commercial_safe=True,
        data_note="Undisclosed fine-tune dataset; base ViT-Tiny pre-trained on ImageNet-21k/1k (augreg)",
        description="Marqo NSFW-384 nudity classifier (paired with SigLIP 2 categories)",
        export_script="scripts/export/export_marqo_nsfw.py",
    ),
    ModelSpec(
        id="mediapipe-pose-full",
        task="pose",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url=(
            "https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf"
        ),
        source_url="https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker",
        files=(
            ModelFile(
                "pose_landmarker_full.task",
                f"{_MP}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
                "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
                9_398_198,
            ),
        ),
        commercial_safe=True,
        runtime="mediapipe",
        data_note="30K consented images; 85K fitness images of unstated source",
        description="MediaPipe Pose Landmarker Full, 33 keypoints, one person per crop",
        # scripts/export/convert_mediapipe.py, byte-reproducible. Detector, then landmarks.
        onnx_files=(
            _export_file(
                "mediapipe-pose-full",
                "a5144b2a6d826327d61f86ade243b1b8cae69fef712c125870f4f23e120a620a",
                5_960_411,
                "pose_detector.onnx",
            ),
            _export_file(
                "mediapipe-pose-full",
                "07f7faa28e2e3e543152a79b2930a1b5efb9d81e41c30ce18993f5bd5934a71c",
                6_379_350,
                "pose_landmarks.onnx",
            ),
        ),
    ),
    ModelSpec(
        id="depth-anything-v2-small",
        task="depth",
        licence_class=LicenceClass.AMBER,
        licence="Apache-2.0",
        licence_url="https://github.com/DepthAnything/Depth-Anything-V2/blob/main/LICENSE",
        source_url=f"{_HF}/onnx-community/depth-anything-v2-small",
        files=(
            ModelFile(
                "model.onnx",
                f"{_DA2_S}/onnx/model.onnx",
                "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
                99_060_839,
            ),
        ),
        commercial_safe=True,
        data_note="Synthetic labels + 62M real unlabeled images including SA-1B (research only)",
        description="Depth Anything V2 Small, relative (inverse) depth",
    ),
    # -------------------------------------------------- opt-in, labelled extras
    ModelSpec(
        id="yunet",
        task="face",
        licence_class=LicenceClass.AMBER,
        licence="MIT",
        licence_url="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
        source_url="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
        files=(
            ModelFile(
                "face_detection_yunet_2023mar.onnx",
                f"https://github.com/opencv/opencv_zoo/raw/{_YUNET_COMMIT}"
                "/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                232_589,
            ),
        ),
        commercial_safe=False,
        extra="yunet",
        runtime="opencv",
        data_note="WIDER FACE (CC BY-NC-ND); local extra only, not served by PerceptOS Cloud",
        description="YuNet face detector (OpenCV Zoo 2023mar), 5 landmarks",
    ),
    ModelSpec(
        id="ultralytics-yolo11",
        task="detect",
        also_tasks=("classify", "segment", "pose"),
        licence_class=LicenceClass.RED,
        licence="AGPL-3.0",
        licence_url="https://github.com/ultralytics/ultralytics/blob/main/LICENSE",
        source_url="https://github.com/ultralytics/ultralytics",
        files=(),
        commercial_safe=False,
        extra="ultralytics",
        runtime="ultralytics (torch)",
        managed_by="ultralytics",
        data_note="COCO / ImageNet",
        description="Ultralytics YOLO11 detect/classify/segment/pose (AGPL: network use triggers it)",
    ),
    ModelSpec(
        id="deepface-demographics",
        task="demographics",
        licence_class=LicenceClass.RED,
        licence="MIT code; model weights inherit their own terms",
        licence_url="https://github.com/serengil/deepface",
        source_url="https://github.com/serengil/deepface",
        files=(),
        commercial_safe=False,
        extra="deepface",
        runtime="deepface (tensorflow)",
        managed_by="deepface",
        data_note="Age models usually trained on IMDB-WIKI (academic research only)",
        description="DeepFace age/gender estimation; never part of detect, never hosted",
    ),
    ModelSpec(
        id="insightface-scrfd",
        task="face",
        licence_class=LicenceClass.RED,
        licence="Non-commercial research only (weights)",
        licence_url="https://github.com/deepinsight/insightface",
        source_url="https://github.com/deepinsight/insightface",
        files=(),
        commercial_safe=False,
        extra="insightface",
        runtime="insightface (onnxruntime)",
        managed_by="insightface",
        data_note="WIDER FACE (CC BY-NC-ND)",
        description="InsightFace SCRFD face detector (buffalo_l pack, detection only)",
    ),
    ModelSpec(
        id="depth-anything-v2-base",
        task="depth",
        licence_class=LicenceClass.RED,
        licence="CC-BY-NC-4.0",
        licence_url="https://github.com/DepthAnything/Depth-Anything-V2#license",
        source_url=f"{_HF}/onnx-community/depth-anything-v2-base",
        files=(
            ModelFile(
                "model.onnx",
                f"{_DA2_B}/onnx/model.onnx",
                "dab40f67d5ead5e0ed52acfae41a717a708b02bc57f6cb761c5de828f26a7289",
                388_917_010,
            ),
        ),
        commercial_safe=False,
        extra="noncommercial",
        data_note="As V2 Small; the Base weights themselves are non-commercial",
        description="Depth Anything V2 Base (non-commercial weights)",
    ),
)

REGISTRY: dict[str, ModelSpec] = {spec.id: spec for spec in _SPECS}

#: The default model per task (docs/MODEL_LICENCES.md).
DEFAULTS: dict[str, str] = {
    "detect": "rfdetr-nano",
    "classify": "siglip2-base-224",
    "ocr": "ppocrv5-mobile",
    "face": "blazeface-full-range",
    "moderate": "marqo-nsfw-384",
    "pose": "mediapipe-pose-full",
    "segment": "rfdetr-seg-nano",
    "depth": "depth-anything-v2-small",
}

#: Models a default pulls in besides its own (moderate = Marqo + SigLIP 2; pose on
#: multi-person images runs detect first).
COMPANIONS: dict[str, tuple[str, ...]] = {
    "marqo-nsfw-384": ("siglip2-base-224",),
    "mediapipe-pose-full": ("rfdetr-nano",),
}
