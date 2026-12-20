"""PerceptOS phase-0 CPU benchmark.

Measures, for the default candidate model of each endpoint:
  * cold-load time (model file already on disk; process already started and imports done)
  * peak resident memory of a process that loaded and ran only that model
  * p50 / p95 wall latency and CPU time over N runs, at 1 and 4 threads
  * model file size
and, separately, the resident memory of one process holding every default model at once.

CPU only. Runtimes: ONNX Runtime and MediaPipe (plus rapidocr, which drives ONNX Runtime).
No torch. Runs unchanged on x86_64 and aarch64 Linux, and on Windows for a dev reading.

Usage:
    python fetch_images.py                       # once: test images + licences
    python bench.py --host-label c7g-xlarge      # downloads models, runs everything
    python bench.py --models detect.rfdetr-nano --runs 10 --threads 1   # a quick subset
    python bench.py --list

Each model runs in its own subprocess per thread setting, so its peak RAM and cold
load are not polluted by the others. The thread setting pins the process to that many
CPUs (one logical CPU per physical core where SMT is detected) AND sets the runtime's
intra-op thread count, so MediaPipe (which has no thread knob) is limited the same way.

Timed region: from a decoded RGB uint8 array to the endpoint's final result
(pre-processing, inference, post-processing). JPEG decode and HTTP are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = Path(os.environ.get("PERCEPTOS_BENCH_CACHE", Path.home() / ".cache" / "perceptos-bench"))
UA = {"User-Agent": "perceptos-bench/1.0"}
HF = "https://huggingface.co"
MP = "https://storage.googleapis.com/mediapipe-models"

# ---------------------------------------------------------------------------
# Model manifest. Every URL is pinned to a commit / version, every file to a SHA-256.
# role: "default" = the proposed default for the endpoint; "extra" = opt-in; "variant" = comparison.
# ---------------------------------------------------------------------------
_RFDETR = f"{HF}/onnx-community/rfdetr_nano-ONNX/resolve/eae21cee0687a91bcf9fa071605c48d7705d2d91"
_SIGLIP = f"{HF}/onnx-community/siglip2-base-patch16-224-ONNX/resolve/ba1f3b0843f24bc5417d38e19c37b287d719b2f4"
_DA2 = f"{HF}/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d"

MODELS: dict[str, dict] = {
    "detect.rfdetr-nano": dict(
        endpoint="detect", role="default", kind="rfdetr", label="RF-DETR Nano fp32 @384",
        files={"model.onnx": (f"{_RFDETR}/onnx/model.onnx", "9cbac6b11ce34a03034e4d5a24cfac5f18632fd6761d1311dd640232088d7fee")},
        images=["street", "storefront", "crowd"]),
    "detect.rfdetr-nano-int8": dict(
        endpoint="detect", role="variant", kind="rfdetr", label="RF-DETR Nano int8 @384",
        files={"model.onnx": (f"{_RFDETR}/onnx/model_int8.onnx", "b7ac65b911fdb07b2f3f17b4a4e3bfada76e202f8b9c536b91159945c9fea7e1")},
        images=["street", "storefront", "crowd"]),
    "classify.siglip2-int8": dict(
        endpoint="classify", role="default", kind="siglip_vision", label="SigLIP 2 B/16-224 image tower int8, 1,000 labels",
        files={"model.onnx": (f"{_SIGLIP}/onnx/vision_model_int8.onnx", "0dd31785a2713f1113ef2272472165c69d580473dae38d7b47568ac587795e70")},
        images=["street", "storefront", "crowd"]),
    "classify.siglip2": dict(
        endpoint="classify", role="variant", kind="siglip_vision", label="SigLIP 2 B/16-224 image tower fp32, 1,000 labels",
        files={"model.onnx": (f"{_SIGLIP}/onnx/vision_model.onnx", "c0573e3f4140c3a7c4e9cc5912bd6b26a033b46a6a8e8af26cbea262b163bcad")},
        images=["street", "storefront", "crowd"]),
    "classify.siglip2-text-int8": dict(
        endpoint="classify", role="default", kind="siglip_text", label="SigLIP 2 text tower int8, 16 custom labels",
        files={"model.onnx": (f"{_SIGLIP}/onnx/text_model_int8.onnx", "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400"),
               "tokenizer.json": (f"{_SIGLIP}/tokenizer.json", None)},
        images=["street"]),
    "ocr.ppocrv5-mobile": dict(
        endpoint="ocr", role="default", kind="rapidocr", label="PP-OCRv5 mobile det+rec (RapidOCR 3.10.0)",
        files={},  # rapidocr downloads its own SHA-256-pinned files into <cache>/ocr.ppocrv5-mobile/
        images=["storefront", "sign"]),
    "faces.blazeface-full": dict(
        endpoint="faces", role="default", kind="mp_face", label="BlazeFace full-range (MediaPipe)",
        files={"model.tflite": (f"{MP}/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
                                "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b")},
        images=["group", "crowd"]),
    "faces.yunet": dict(
        endpoint="faces", role="extra", kind="yunet", label="YuNet 2023mar @640 (ONNX Runtime)",
        files={"model.onnx": (f"{HF}/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
                              "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")},
        images=["group", "crowd"]),
    "moderate.marqo-nsfw-384": dict(
        endpoint="moderate", role="default", kind="marqo", label="Marqo NSFW-384 (+ SigLIP 2 categories, counted separately)",
        files={"model.onnx": (f"{HF}/ICIJ/nsfw-image-detection-384-onnx/resolve/4f63fac119fb24a9d98393e57549b1427530ca52/marqo-nsfw-384.onnx",
                              "50256dde930a4ceeb8953246ba7345158e02cc0a201a173402ab3e6e3a76f40a")},
        images=["street", "storefront", "crowd"]),
    "pose.mediapipe-full": dict(
        endpoint="pose", role="default", kind="mp_pose", label="MediaPipe Pose Landmarker Full, 1 pose",
        files={"model.task": (f"{MP}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
                              "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1")},
        images=["runner"]),
    "segment.rfdetr-seg-nano": dict(
        endpoint="segment", role="default", kind="rfdetr_seg", label="RF-DETR-Seg Nano fp32 @312 + polygons",
        files={"model.onnx": (f"{HF}/PierreMarieCurie/rf-detr-onnx/resolve/94f91976449c187be38e649863e3dadecc312437/rf-detr-seg-nano.onnx",
                              "8d4ee9744d56cbdfe0de410bd248bbc95362c8709926c079e4ff44645f78df6e")},
        images=["street", "storefront", "crowd"]),
    "depth.da2-small": dict(
        endpoint="depth", role="default", kind="depth", label="Depth Anything V2 Small fp32, short side 518",
        files={"model.onnx": (f"{_DA2}/onnx/model.onnx", "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c")},
        images=["street", "storefront", "crowd"]),
    "depth.da2-small-int8": dict(
        endpoint="depth", role="variant", kind="depth", label="Depth Anything V2 Small int8, short side 518",
        files={"model.onnx": (f"{_DA2}/onnx/model_int8.onnx", "01aa7a23de3f4a0ee1a2bb9997e6918104c85a9f95dea46d27b9b3fb0c6b9001")},
        images=["street", "storefront", "crowd"]),
}

# The set a single Cloud API process would hold (both face models: Cloud serves only
# BlazeFace, but a self-hoster with the local extra would load YuNet too).
ALL_IN_ONE = ["detect.rfdetr-nano", "classify.siglip2-int8", "classify.siglip2-text-int8", "ocr.ppocrv5-mobile",
              "faces.blazeface-full", "faces.yunet", "moderate.marqo-nsfw-384", "pose.mediapipe-full",
              "segment.rfdetr-seg-nano", "depth.da2-small"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha: str | None) -> None:
    if dest.exists() and (sha is None or sha256_file(dest) == sha):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url.rsplit('/', 1)[-1]} ...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if sha is not None and (got := sha256_file(tmp)) != sha:
        tmp.unlink()
        raise RuntimeError(f"SHA-256 mismatch for {url}: expected {sha}, got {got}")
    tmp.replace(dest)


def prepare_models(ids: list[str], cache: Path) -> None:
    for mid in ids:
        for name, (url, sha) in MODELS[mid]["files"].items():
            fetch(url, cache / mid / name, sha)
        if MODELS[mid]["kind"] == "rapidocr":
            # Let rapidocr download (and SHA-check) its pinned files once, outside any timing.
            subprocess.run([sys.executable, __file__, "--prepare-ocr", "--cache", str(cache)], check=True)


def model_bytes(mid: str, cache: Path) -> int:
    d = cache / mid
    files = [p for p in d.rglob("*") if p.is_file() and p.suffix in (".onnx", ".tflite", ".task", ".txt")]
    if MODELS[mid]["kind"] == "rapidocr":
        files = [p for p in files if p.suffix == ".onnx" or p.name.endswith("dict.txt")]
    return sum(p.stat().st_size for p in files)


# ---------------------------------------------------------------------------
# Runners: each loader returns fn(rgb_uint8_array) -> small summary (for a sanity check)
# ---------------------------------------------------------------------------
def _ort_session(path: Path, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def _to_chw(img, size_wh, mean=None, std=None, resample=None):
    import numpy as np
    from PIL import Image
    im = Image.fromarray(img).resize(size_wh, resample if resample is not None else Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    if mean is not None:
        x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _sigmoid(x):
    import numpy as np
    return 1.0 / (1.0 + np.exp(-x))


def load_rfdetr(d: Path, threads: int):
    import numpy as np
    sess = _ort_session(d / "model.onnx", threads)

    def run(img):
        h, w = img.shape[:2]
        # onnx-community's preprocessor_config: resize to 384x384, rescale 1/255, no normalisation.
        boxes, logits = sess.run(["pred_boxes", "logits"], {"pixel_values": _to_chw(img, (384, 384))})
        prob = _sigmoid(logits[0])
        scores, labels = prob.max(-1), prob.argmax(-1)
        keep = scores > 0.5
        b = boxes[0][keep] * np.array([w, h, w, h], np.float32)
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], -1)
        return {"detections": int(keep.sum()), "top_label_ids": sorted(set(labels[keep].tolist()))[:6], "_": xyxy.shape}
    return run


def load_rfdetr_seg(d: Path, threads: int):
    import numpy as np
    import cv2
    sess = _ort_session(d / "model.onnx", threads)
    name_in = sess.get_inputs()[0].name

    def run(img):
        h, w = img.shape[:2]
        outs = sess.run(None, {name_in: _to_chw(img, (312, 312), IMAGENET_MEAN, IMAGENET_STD)})
        # This export's output *names* are scrambled; pick by shape.
        boxes = next(o for o in outs if o.ndim == 3 and o.shape[-1] == 4)
        logits = next(o for o in outs if o.ndim == 3 and o.shape[-1] > 4)
        masks = next(o for o in outs if o.ndim == 4)
        prob = _sigmoid(logits[0])
        scores = prob.max(-1)
        keep = np.where(scores > 0.5)[0]
        polys = 0
        for i in keep:
            m = cv2.resize(masks[0, i], (w, h), interpolation=cv2.INTER_LINEAR) > 0
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polys += sum(1 for c in cs if len(c) >= 3)
        _ = boxes[0][keep]
        return {"instances": int(len(keep)), "polygons": polys}
    return run


_LABELS_N = 1000


def load_siglip_vision(d: Path, threads: int):
    import numpy as np
    sess = _ort_session(d / "model.onnx", threads)
    rng = np.random.default_rng(0)
    # Stand-in for the curated 1,000-label list: text embeddings are precomputed at load in production.
    text = rng.standard_normal((_LABELS_N, 768)).astype(np.float32)
    text /= np.linalg.norm(text, axis=1, keepdims=True)

    def run(img):
        x = _to_chw(img, (224, 224), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        emb = sess.run(["pooler_output"], {"pixel_values": x})[0][0]
        emb = emb / np.linalg.norm(emb)
        p = _sigmoid(emb @ text.T * 10.0 - 10.0)
        return {"top5": np.argsort(-p)[:5].tolist(), "emb_norm": 1.0}
    return run


def load_siglip_text(d: Path, threads: int):
    import numpy as np
    from tokenizers import Tokenizer
    sess = _ort_session(d / "model.onnx", threads)
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    tok.enable_padding(length=64, pad_id=0)
    tok.enable_truncation(max_length=64)
    labels = ["a forklift", "a hard hat", "a safety vest", "a pallet", "a ladder", "a fire extinguisher", "a delivery van",
              "a shopping cart", "a bicycle helmet", "a traffic cone", "a wheelchair", "a stroller", "a dog on a leash",
              "a coffee cup", "a laptop", "a backpack"]
    prompts = [f"this is a photo of {lab}." for lab in labels]

    def run(_img):
        ids = np.asarray([e.ids for e in tok.encode_batch(prompts)], dtype=np.int64)
        emb = sess.run(["pooler_output"], {"input_ids": ids})[0]
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        return {"labels": len(labels), "dim": int(emb.shape[1])}
    return run


def load_marqo(d: Path, threads: int):
    import numpy as np
    sess = _ort_session(d / "model.onnx", threads)

    def run(img):
        logits = sess.run(["logits"], {"pixel_values": _to_chw(img, (384, 384), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))})[0][0]
        e = np.exp(logits - logits.max())
        return {"nsfw": round(float(e[0] / e.sum()), 4)}
    return run


def load_depth(d: Path, threads: int):
    import numpy as np
    from PIL import Image
    sess = _ort_session(d / "model.onnx", threads)

    def size_for(h, w, target=518, mult=14):
        # DPTImageProcessor with keep_aspect_ratio: use the scale closer to 1, round to a multiple of 14.
        sh, sw = target / h, target / w
        s = sw if abs(1 - sw) < abs(1 - sh) else sh
        nh = max(mult, int(round(h * s / mult)) * mult)
        nw = max(mult, int(round(w * s / mult)) * mult)
        return nh, nw

    def run(img):
        h, w = img.shape[:2]
        nh, nw = size_for(h, w)
        x = _to_chw(img, (nw, nh), IMAGENET_MEAN, IMAGENET_STD, resample=Image.BICUBIC)
        depth = sess.run(["predicted_depth"], {"pixel_values": x})[0][0]
        lo, hi = float(depth.min()), float(depth.max())
        u8 = ((depth - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
        out = np.asarray(Image.fromarray(u8).resize((w, h), Image.BILINEAR))
        return {"input_hw": [nh, nw], "out_hw": list(out.shape)}
    return run


def load_yunet(d: Path, threads: int):
    import numpy as np
    from PIL import Image
    sess = _ort_session(d / "model.onnx", threads)
    S = 640
    grids = {}
    for s in (8, 16, 32):
        n = S // s
        r, c = np.divmod(np.arange(n * n), n)
        grids[s] = (c.astype(np.float32), r.astype(np.float32))

    def nms(b, sc, thr=0.3):
        x1, y1, x2, y2 = b.T
        area = (x2 - x1) * (y2 - y1)
        order, keep = sc.argsort()[::-1], []
        while order.size:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) <= thr]
        return keep

    def run(img):
        h, w = img.shape[:2]
        scale = S / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((S, S, 3), np.float32)
        canvas[:nh, :nw] = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), np.float32)[:, :, ::-1]  # BGR, 0-255
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"input": canvas.transpose(2, 0, 1)[None]})))
        boxes, scores, kps = [], [], []
        for s in (8, 16, 32):
            cls = np.clip(outs[f"cls_{s}"][0, :, 0], 0, 1); obj = np.clip(outs[f"obj_{s}"][0, :, 0], 0, 1)
            sc = np.sqrt(cls * obj)
            m = sc > 0.6
            if not m.any():
                continue
            gx, gy = grids[s][0][m], grids[s][1][m]
            bb = outs[f"bbox_{s}"][0][m]
            cx, cy = (gx + bb[:, 0]) * s, (gy + bb[:, 1]) * s
            bw, bh = np.exp(bb[:, 2]) * s, np.exp(bb[:, 3]) * s
            boxes.append(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1))
            k = outs[f"kps_{s}"][0][m].reshape(-1, 5, 2)
            kps.append(np.stack([(k[..., 0] + gx[:, None]) * s, (k[..., 1] + gy[:, None]) * s], -1))
            scores.append(sc[m])
        if not boxes:
            return {"faces": 0}
        b, sc, k = np.concatenate(boxes) / scale, np.concatenate(scores), np.concatenate(kps) / scale
        keep = nms(b, sc)
        return {"faces": len(keep), "_": k[keep].shape}
    return run


def load_mp_face(d: Path, threads: int):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(d / "model.tflite")),
        running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5))

    def run(img):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        return {"faces": len(r.detections)}
    return run


def load_mp_pose(d: Path, threads: int):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(d / "model.task")),
        running_mode=vision.RunningMode.IMAGE, num_poses=1, output_segmentation_masks=False))

    def run(img):
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        return {"poses": len(r.pose_landmarks), "keypoints": len(r.pose_landmarks[0]) if r.pose_landmarks else 0}
    return run


def _rapidocr_params(cache: Path, threads: int) -> dict:
    from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion
    return {
        "Global.use_cls": False, "Global.log_level": "error",
        "Global.model_root_dir": str(cache / "ocr.ppocrv5-mobile"),
        "Det.engine_type": EngineType.ONNXRUNTIME, "Det.lang_type": LangDet.CH,
        "Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE,
        "Rec.engine_type": EngineType.ONNXRUNTIME, "Rec.lang_type": LangRec.CH,
        "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }


def load_rapidocr(d: Path, threads: int):
    from rapidocr import RapidOCR
    eng = RapidOCR(params=_rapidocr_params(d.parent, threads))

    def run(img):
        r = eng(img[:, :, ::-1])  # rapidocr takes BGR arrays
        txts = list(r.txts) if r.txts is not None else []
        return {"lines": len(txts), "sample": txts[:3]}
    return run


LOADERS = {"rfdetr": load_rfdetr, "rfdetr_seg": load_rfdetr_seg, "siglip_vision": load_siglip_vision,
           "siglip_text": load_siglip_text, "marqo": load_marqo, "depth": load_depth, "yunet": load_yunet,
           "mp_face": load_mp_face, "mp_pose": load_mp_pose, "rapidocr": load_rapidocr}


# ---------------------------------------------------------------------------
# Process-level measurement helpers
# ---------------------------------------------------------------------------
def rss_bytes() -> int:
    import psutil
    return psutil.Process().memory_info().rss


def peak_rss_bytes() -> int:
    if sys.platform.startswith("win"):
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v if sys.platform == "darwin" else v * 1024


def physical_first_cpus() -> list[int]:
    """Logical CPU ids ordered so the first k are on k distinct physical cores where we can tell."""
    import psutil
    logical = sorted(psutil.Process().cpu_affinity()) if hasattr(psutil.Process(), "cpu_affinity") else list(range(os.cpu_count() or 1))
    if sys.platform.startswith("linux"):
        seen, first, rest = set(), [], []
        for c in logical:
            p = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
            key = p.read_text().strip() if p.exists() else str(c)
            (rest if key in seen else first).append(c)
            seen.add(key)
        return first + rest
    phys = psutil.cpu_count(logical=False) or len(logical)
    if sys.platform.startswith("win") and phys * 2 == len(logical):
        return logical[0::2] + logical[1::2]  # Windows numbers SMT siblings adjacently
    return logical


def pin_cpus(n: int) -> list[int]:
    import psutil
    order = physical_first_cpus()
    cpus = order[: max(1, min(n, len(order)))]
    try:
        psutil.Process().cpu_affinity(cpus)
    except (AttributeError, OSError):  # macOS has no affinity API
        return []
    return cpus


def load_images(names: list[str], img_dir: Path):
    import numpy as np
    from PIL import Image
    out = []
    for n in names:
        with Image.open(img_dir / f"{n}.jpg") as im:
            out.append(np.asarray(im.convert("RGB")))
    return out


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def worker(mid: str, threads: int, runs: int, warmup: int, cache: Path, img_dir: Path) -> dict:
    spec = MODELS[mid]
    cpus = pin_cpus(threads)
    import numpy  # noqa: F401  (import cost is outside the cold-load figure)
    import onnxruntime  # noqa: F401
    if spec["kind"].startswith("mp_"):
        import mediapipe  # noqa: F401
    if spec["kind"] == "rapidocr":
        import rapidocr  # noqa: F401
    imgs = load_images(spec["images"], img_dir)
    base_rss = rss_bytes()

    t0 = time.perf_counter()
    fn = LOADERS[spec["kind"]](cache / mid, threads)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    sample = fn(imgs[0])
    first_ms = (time.perf_counter() - t0) * 1000
    for i in range(warmup):
        fn(imgs[i % len(imgs)])

    wall, cpu = [], []
    for i in range(runs):
        img = imgs[i % len(imgs)]
        c0, t0 = time.process_time(), time.perf_counter()
        fn(img)
        wall.append((time.perf_counter() - t0) * 1000)
        cpu.append((time.process_time() - c0) * 1000)

    peak = peak_rss_bytes()
    return {
        "model": mid, "threads": threads, "cpus_pinned": cpus, "runs": runs,
        "cold_load_s": round(load_s, 3), "first_run_ms": round(first_ms, 1),
        "p50_ms": round(statistics.median(wall), 1), "p95_ms": round(pct(wall, 0.95), 1),
        "mean_ms": round(statistics.fmean(wall), 1),
        "cpu_ms_p50": round(statistics.median(cpu), 1), "cpu_ms_mean": round(statistics.fmean(cpu), 1),
        "baseline_rss_mb": round(base_rss / 2**20, 1), "peak_rss_mb": round(peak / 2**20, 1),
        "model_peak_delta_mb": round((peak - base_rss) / 2**20, 1),
        "sample_output": json.loads(json.dumps(sample, default=str)),
    }


def worker_all(ids: list[str], threads: int, cache: Path, img_dir: Path) -> dict:
    pin_cpus(threads)
    import mediapipe  # noqa: F401
    import onnxruntime  # noqa: F401
    import rapidocr  # noqa: F401
    base = rss_bytes()
    steps, fns = [], {}
    for mid in ids:
        fns[mid] = LOADERS[MODELS[mid]["kind"]](cache / mid, threads)
        imgs = load_images(MODELS[mid]["images"][:1], img_dir)
        fns[mid](imgs[0])
        steps.append({"model": mid, "rss_after_load_and_run_mb": round(rss_bytes() / 2**20, 1)})
    for mid in ids:  # a second pass: steady state once every model has run
        fns[mid](load_images(MODELS[mid]["images"][:1], img_dir)[0])
    return {"threads": threads, "models": ids, "baseline_rss_mb": round(base / 2**20, 1),
            "steps": steps, "final_rss_mb": round(rss_bytes() / 2**20, 1),
            "peak_rss_mb": round(peak_rss_bytes() / 2**20, 1)}


# ---------------------------------------------------------------------------
# Host description and report
# ---------------------------------------------------------------------------
def cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            txt = Path("/proc/cpuinfo").read_text()
            m = re.search(r"^model name\s*:\s*(.+)$", txt, re.M)
            if m:
                return m.group(1).strip()
            out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
            m = re.search(r"^Model name:\s*(.+)$", out, re.M)
            return m.group(1).strip() if m else platform.processor()
        if sys.platform.startswith("win"):
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def host_info() -> dict:
    import psutil
    from importlib.metadata import version
    vers = {}
    for p in ("onnxruntime", "mediapipe", "rapidocr", "numpy", "pillow", "opencv-contrib-python", "tokenizers"):
        try:
            vers[p] = version(p)
        except Exception:
            vers[p] = None
    return {"cpu": cpu_name(), "machine": platform.machine(), "logical_cpus": psutil.cpu_count(),
            "physical_cpus": psutil.cpu_count(logical=False), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "os": platform.platform(), "python": platform.python_version(), "packages": vers}


def render_markdown(res: dict) -> str:
    rows = {}
    for r in res["runs"]:
        rows.setdefault(r["model"], {})[r["threads"]] = r
    L = [f"# Benchmark: {res['host_label']}", "", f"**{res['note']}**" if res["note"] else "", "",
         f"- Date: {res['date']}", f"- CPU: {res['host']['cpu']} ({res['host']['physical_cpus']} cores / "
         f"{res['host']['logical_cpus']} threads, {res['host']['machine']}), RAM {res['host']['ram_gb']} GB",
         f"- OS: {res['host']['os']}, Python {res['host']['python']}",
         f"- onnxruntime {res['host']['packages'].get('onnxruntime')}, mediapipe {res['host']['packages'].get('mediapipe')}, "
         f"rapidocr {res['host']['packages'].get('rapidocr')}",
         f"- {res['runs_per_setting']} timed runs per setting after {res['warmup']} warm-up runs; times in ms; RAM in MB", "",
         "| Endpoint | Model | Role | File MB | Cold load s | Peak RAM (model Δ) | p50 / p95 @1t | p50 / p95 @4t | CPU-ms p50 @1t | CPU-ms p50 @4t |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    t_hi = max(res["threads"])
    for mid, by_t in rows.items():
        spec = MODELS[mid]
        one, many = by_t.get(1), by_t.get(t_hi)
        ref = one or many
        f = lambda r, k: "n/a" if r is None else f"{r[k]:g}"  # noqa: E731
        lat = lambda r: "n/a" if r is None else f"{r['p50_ms']:g} / {r['p95_ms']:g}"  # noqa: E731
        L.append(f"| {spec['endpoint']} | {spec['label']} | {spec['role']} | {res['file_mb'][mid]:g} | "
                 f"{f(ref, 'cold_load_s')} | {ref['peak_rss_mb']:g} ({ref['model_peak_delta_mb']:g}) | "
                 f"{lat(one)} | {lat(many)} | {f(one, 'cpu_ms_p50')} | {f(many, 'cpu_ms_p50')} |")
    if res.get("all_in_one"):
        a = res["all_in_one"]
        L += ["", f"**All defaults in one process** ({len(a['models'])} models, {a['threads']} threads): "
                  f"baseline {a['baseline_rss_mb']:g} MB → resident {a['final_rss_mb']:g} MB after every model ran twice; "
                  f"peak {a['peak_rss_mb']:g} MB.", "",
              "| After loading + one run of | Process RSS MB |", "|---|---:|"]
        L += [f"| {s['model']} | {s['rss_after_load_and_run_mb']:g} |" for s in a["steps"]]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="all", help="comma-separated model ids, or 'all' (default)")
    ap.add_argument("--threads", default="1,4", help="thread settings (default 1,4)")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--host-label", default=re.sub(r"[^A-Za-z0-9_.-]+", "-", platform.node()) or "host",
                    help="name used in results/bench-<label>.json (default: hostname)")
    ap.add_argument("--note", default="", help='free text shown at the top of the report, e.g. "dev PC, indicative only"')
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="model cache dir (env PERCEPTOS_BENCH_CACHE)")
    ap.add_argument("--images", default=str(HERE / "data" / "images"), help="dir with the images from fetch_images.py")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--no-all-in-one", action="store_true", help="skip the combined-RAM run")
    ap.add_argument("--list", action="store_true", help="list model ids and exit")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--worker-all", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--prepare-ocr", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    cache, img_dir = Path(a.cache), Path(a.images)

    if a.list:
        for mid, s in MODELS.items():
            print(f"{mid:28} {s['role']:8} {s['label']}")
        return 0
    if a.prepare_ocr:
        from rapidocr import RapidOCR
        (cache / "ocr.ppocrv5-mobile").mkdir(parents=True, exist_ok=True)
        RapidOCR(params=_rapidocr_params(cache, 1))
        return 0
    if a.worker:
        print("RESULT " + json.dumps(worker(a.worker, int(a.threads), a.runs, a.warmup, cache, img_dir)))
        return 0
    if a.worker_all:
        print("RESULT " + json.dumps(worker_all(a.models.split(","), int(a.threads), cache, img_dir)))
        return 0

    ids = list(MODELS) if a.models == "all" else a.models.split(",")
    unknown = [m for m in ids if m not in MODELS]
    if unknown:
        ap.error(f"unknown model ids: {unknown} (see --list)")
    threads = [int(t) for t in a.threads.split(",")]
    missing = [n for mid in ids for n in MODELS[mid]["images"] if not (img_dir / f"{n}.jpg").exists()]
    if missing:
        print(f"missing images {sorted(set(missing))} in {img_dir}: run fetch_images.py first", file=sys.stderr)
        return 2

    print(f"preparing models in {cache}", flush=True)
    prepare_models(sorted(set(ids) | (set() if a.no_all_in_one else set(ALL_IN_ONE))), cache)

    def sub(args: list[str]) -> dict:
        cmd = [sys.executable, __file__, "--cache", str(cache), "--images", str(img_dir), *args]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if p.returncode != 0 or line is None:
            raise RuntimeError(f"worker failed: {' '.join(args)}\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
        return json.loads(line[len("RESULT "):])

    runs = []
    for mid in ids:
        for t in threads:
            print(f"  {mid:28} threads={t} ...", end=" ", flush=True)
            r = sub(["--worker", mid, "--threads", str(t), "--runs", str(a.runs), "--warmup", str(a.warmup)])
            print(f"p50 {r['p50_ms']} ms, p95 {r['p95_ms']} ms, peak {r['peak_rss_mb']} MB  {r['sample_output']}", flush=True)
            runs.append(r)

    all_in_one = None
    if not a.no_all_in_one:
        print("  all defaults in one process ...", end=" ", flush=True)
        all_in_one = sub(["--worker-all", "--models", ",".join(ALL_IN_ONE), "--threads", str(max(threads))])
        print(f"resident {all_in_one['final_rss_mb']} MB, peak {all_in_one['peak_rss_mb']} MB", flush=True)

    res = {"host_label": a.host_label, "note": a.note, "date": time.strftime("%Y-%m-%d %H:%M"),
           "host": host_info(), "threads": threads, "runs_per_setting": a.runs, "warmup": a.warmup,
           "file_mb": {mid: round(model_bytes(mid, cache) / 1e6, 2) for mid in ids},
           "models": {mid: {k: MODELS[mid][k] for k in ("endpoint", "role", "label", "images")} |
                      {"files": {n: {"url": u, "sha256": s} for n, (u, s) in MODELS[mid]["files"].items()}} for mid in ids},
           "runs": runs, "all_in_one": all_in_one}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bench-{a.host_label}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out / f"bench-{a.host_label}.md").write_text(render_markdown(res), encoding="utf-8")
    print(f"wrote {out / f'bench-{a.host_label}.json'} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
