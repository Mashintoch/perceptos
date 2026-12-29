"""Convert MediaPipe's BlazeFace and Pose Landmarker weights to ONNX, check them, stage them.

    python scripts/export/convert_mediapipe.py [<output dir>] [--cache <dir with the originals>]

For each model it verifies the original file's SHA-256 (the engine's pin), converts it, compares
ONNX Runtime with LiteRT on the same inputs, and writes the bucket layout:

    <out>/<model id>/<sha256>/<file>.onnx  NOTICE.txt  LICENSE.txt
    <out>/manifest.json                    id, file, sha256, size, URL per file

The output directory defaults to ``scripts/export/out``, where ``stage_upload.py`` looks.
Same weights, same model ids, another container. Nothing is uploaded.

The results are pinned as ``onnx_files`` in ``src/perceptos/models/spec.py``, for runtimes
without MediaPipe (the JavaScript package); the Python engine runs the original files.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tflite2onnx import convert

HERE = Path(__file__).resolve().parent
BASE_URL = "https://perceptos-models.mashintoch.com"
_MP = "https://storage.googleapis.com/mediapipe-models"

MODELS = {
    "blazeface-full-range": {
        "url": f"{_MP}/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
        "sha256": "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b",
        "parts": {None: "blaze_face_full_range.onnx"},
        "card": "https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Full%20Range).pdf",
    },
    "mediapipe-pose-full": {
        "url": f"{_MP}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "sha256": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
        "parts": {"pose_detector.tflite": "pose_detector.onnx", "pose_landmarks_detector.tflite": "pose_landmarks.onnx"},
        "card": "https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf",
    },
}

#: Largest |onnx - tflite| allowed, relative to the output's largest value.
REL_TOLERANCE = 2e-3


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(model_id: str, cache: Path | None) -> bytes:
    spec = MODELS[model_id]
    name = spec["url"].rsplit("/", 1)[1]
    local = cache / model_id / name if cache else None
    if local and local.is_file():
        data = local.read_bytes()
    else:
        with urllib.request.urlopen(spec["url"], timeout=60) as response:
            data = response.read()
    if sha256(data) != spec["sha256"]:
        raise SystemExit(f"{model_id}: {name} does not match its pin")
    return data


def parity(tflite: bytes, onnx_bytes: bytes, low: float, high: float) -> float:
    """Worst relative difference between LiteRT and ONNX Runtime on noise, a gradient and a flat input."""
    from ai_edge_litert.interpreter import Interpreter

    reference = Interpreter(model_content=tflite)
    reference.allocate_tensors()
    spec = reference.get_input_details()[0]
    details = reference.get_output_details()
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    names = [d["name"] for d in details]
    shape = tuple(int(n) for n in spec["shape"])
    rng = np.random.default_rng(0)
    ramp = np.linspace(low, high, shape[2], dtype=np.float32)[None, None, :, None]
    inputs = [
        rng.uniform(low, high, shape).astype(np.float32),
        np.broadcast_to(ramp, shape).copy(),
        np.zeros(shape, np.float32),
    ]
    worst = 0.0
    for x in inputs:
        reference.set_tensor(spec["index"], x)
        reference.invoke()
        got = session.run(names, {session.get_inputs()[0].name: x})
        for detail, ours in zip(details, got):
            theirs = reference.get_tensor(detail["index"])
            if ours.shape != theirs.shape:
                raise SystemExit(f"shape mismatch {ours.shape} != {theirs.shape}")
            diff = float(np.abs(ours - theirs).max())
            relative = diff / max(float(np.abs(theirs).max()), 1e-6)
            worst = max(worst, relative)
            print(f"    {detail['name']:<16} max diff {diff:.2e}  relative {relative:.1e}")
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "out")
    parser.add_argument("--cache", type=Path, help="the engine's model cache, to avoid downloads")
    parser.add_argument("--skip-parity", action="store_true", help="don't compare with LiteRT")
    args = parser.parse_args()
    manifest = []
    for model_id, spec in MODELS.items():
        original = fetch(model_id, args.cache)
        archive = zipfile.ZipFile(io.BytesIO(original)) if None not in spec["parts"] else None
        for part, name in spec["parts"].items():
            tflite = archive.read(part) if archive and part else original
            model = convert(tflite, name.removesuffix(".onnx"), {
                "source_url": spec["url"], "source_sha256": spec["sha256"], "licence": "Apache-2.0",
            })
            data = model.SerializeToString(deterministic=True)
            low, high = json.loads(next(p.value for p in model.metadata_props if p.key == "input_range"))
            digest = sha256(data)
            print(f"{model_id}/{name}: {len(data)} bytes, sha256 {digest}, input range [{low}, {high}]")
            if not args.skip_parity:
                worst = parity(tflite, data, low, high)
                if worst > REL_TOLERANCE:
                    raise SystemExit(f"{name}: differs from TFLite by {worst:.1e} (limit {REL_TOLERANCE:.0e})")
            folder = args.out / model_id / digest
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)
            shutil.copyfile(HERE.parents[1] / "LICENSE", folder / "LICENSE.txt")
            (folder / "NOTICE.txt").write_text(
                f"{model_id} ({name})\n\n"
                f"Converted by the PerceptOS project from {part or spec['url'].rsplit('/', 1)[1]} in\n{spec['url']}\n"
                f"(SHA-256 {spec['sha256']}).\n"
                "Copyright Google LLC and The MediaPipe Authors. Licensed under the Apache License,\n"
                "Version 2.0; see LICENSE.txt.\n\n"
                "Changes made: the container was changed from TensorFlow Lite to ONNX, sparse weights were\n"
                "stored densely, and convolutions use the NCHW layout. The weight values are unchanged.\n\n"
                f"Model card: {spec['card']}\n",
                encoding="utf-8", newline="\n",
            )
            manifest.append({
                "id": model_id, "name": name, "sha256": digest, "size": len(data),
                "url": f"{BASE_URL}/{model_id}/{digest}/{name}", "input_range": [low, high],
            })
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"staged in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
