# Model exports

The engine runs every default model on ONNX Runtime or MediaPipe. Three of them are exported
by us instead of taken from third-party conversions:

| Model id | Script | Source |
|---|---|---|
| `rfdetr-nano`, `rfdetr-small` | `export_rfdetr.py --variant nano\|small` | `rfdetr` (Apache-2.0) |
| `rfdetr-seg-nano` | `export_rfdetr.py --variant seg-nano` | `rfdetr` (Apache-2.0) |
| `marqo-nsfw-384` | `export_marqo_nsfw.py` | `Marqo/nsfw-image-detection-384` via timm (Apache-2.0) |

Two more run through MediaPipe here, and are converted to ONNX for runtimes without it (the
JavaScript package). They are pinned as `onnx_files` in the registry; the Python engine doesn't
download or run them:

| Model id | Script | Files |
|---|---|---|
| `blazeface-full-range` | `convert_mediapipe.py` | `blaze_face_full_range.onnx` |
| `mediapipe-pose-full` | `convert_mediapipe.py` | `pose_detector.onnx`, `pose_landmarks.onnx` |

```powershell
python -m venv .venv-export
.venv-export\Scripts\pip install -r scripts/export/requirements.txt
.venv-export\Scripts\python scripts/export/export_rfdetr.py --variant nano
.venv-export\Scripts\python scripts/export/export_rfdetr.py --variant seg-nano
.venv-export\Scripts\python scripts/export/export_marqo_nsfw.py
.venv-export\Scripts\python scripts/export/convert_mediapipe.py
```

Each export script:

1. exports the model to `scripts/export/out/<id>/model.onnx` (git-ignored, never committed),
2. compares ONNX Runtime with torch on a random input and stops on a mismatch,
3. stores metadata the runtime reads (resolution, normalisation, class names),
4. writes `NOTICE.txt` with the source and licence,
5. copies the file into the perceptos model cache and records its SHA-256 in
   `<cache>/local-pins.json`, so the engine can use it on this machine at once.

The SHA-256 and size of each export are pinned in `src/perceptos/models/spec.py`. With the
toolchain in `requirements.txt` the exports are byte-identical to those pins (checked twice
each). The engine downloads the hosted copies from
`https://perceptos-models.mashintoch.com/<id>/<sha256>/model.onnx` (`EXPORTS_BASE_URL` in
`src/perceptos/models/spec.py`); you only need these scripts to rebuild
and verify them, or to build an export that is not hosted (`rfdetr-small`).

`convert_mediapipe.py` downloads the pinned MediaPipe files, converts them with
`tflite2onnx.py` (same float16 weights, another container), compares ONNX Runtime with LiteRT
(largest relative difference allowed: 2e-3) and writes
`scripts/export/out/<id>/<sha256>/<file>.onnx` with its `NOTICE.txt` and `LICENSE.txt`. It needs
only `onnx`, `onnxruntime`, `numpy` and `ai-edge-litert` from `requirements.txt`, and the output
is byte-identical to the pins (checked twice on 2026-12-29, Windows x86-64, Python 3.13).

## Publishing an export

```bash
python scripts/export/stage_upload.py staging/    # checks each pin, lays out <id>/<sha256>/
python scripts/check_model_urls.py --ids rfdetr-nano rfdetr-seg-nano marqo-nsfw-384 blazeface-full-range mediapipe-pose-full
```

`stage_upload.py` writes the ONNX file, `NOTICE.txt` and `LICENSE.txt` for each pinned file; upload
the staging folder's contents as they are. RELEASE.md has the exact upload commands.

## Parity

`python scripts/export/parity.py` compares the original PyTorch models with our ONNX files,
run through the perceptos runtime, on the street, storefront and crowd fixtures
(`scripts/bench/fetch_images.py`). Results on 2026-12-06:

| Model | Detections (torch / onnx) | Max box diff | Max score diff | Masks | Raw outputs, same input tensor |
|---|---|---|---|---|---|
| RF-DETR Nano | 16/16, 4/4, 13/13, all matched | 0.020 px | 0.0001 | | max diff 1.7e-4 |
| RF-DETR-Seg Nano | 16/16, 4/4, 13/13, all matched | 0.002 px | 0.0000 | IoU >= 0.9998 | max diff 1.1e-2 (mask logits; 5.8e-5 relative) |
| Marqo NSFW-384 | P(nsfw) 0.064245 / 0.054391 / 0.064418 | | 4.1e-8 | | |

Tolerances: boxes <= 1 px, scores <= 0.005, mask IoU >= 0.98, Marqo equal to 3 decimals.
