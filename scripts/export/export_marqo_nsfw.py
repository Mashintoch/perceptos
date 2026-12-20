"""Export Marqo/nsfw-image-detection-384 (timm ViT-Tiny, Apache-2.0) to ONNX ourselves.

Usage (separate venv with torch; the runtime never needs it):
    pip install -r scripts/export/requirements.txt
    python scripts/export/export_marqo_nsfw.py [--revision COMMIT]

Downloads config.json and model.safetensors at a pinned revision, builds the timm model,
exports with torch.onnx, stores the preprocessing from the model card (timm's eval transform:
bicubic resize of the shorter side to 384, centre crop 384, mean/std 0.5) and the label
names as metadata, checks ONNX Runtime against torch on a random input, writes NOTICE.txt,
and installs the file into the perceptos cache with a local SHA-256 pin.
``scripts/export/parity_marqo.py`` then compares scores on images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import HERE, add_metadata, install, parity, report, sha256, write_notice

MODEL_ID = "marqo-nsfw-384"
HUB_ID = "Marqo/nsfw-image-detection-384"
REVISION = "0c26ec22111b83f106d72a55f611ec35962bcb65"


def load_torch_model(revision: str) -> tuple[object, dict]:
    """The original PyTorch model and its config.json, at `revision`."""
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    config = json.loads(Path(hf_hub_download(HUB_ID, "config.json", revision=revision)).read_text(encoding="utf-8"))
    weights = hf_hub_download(HUB_ID, "model.safetensors", revision=revision)
    model = timm.create_model(config["architecture"], num_classes=config["num_classes"], pretrained=False)
    model.load_state_dict(load_file(weights))
    return model.eval(), config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--revision", default=REVISION, help="Hub commit to export")
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-install", action="store_true")
    args = parser.parse_args()

    from importlib.metadata import version

    import numpy as np
    import torch

    model, config = load_torch_model(args.revision)
    cfg = config["pretrained_cfg"]
    size = int(cfg["input_size"][-1])
    print(f"exporting {HUB_ID}@{args.revision} ({config['architecture']}, timm {version('timm')})")

    out_dir = args.out / MODEL_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    built = out_dir / "model.onnx"
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    torch.onnx.export(
        model, (torch.from_numpy(x),), str(built), input_names=["pixel_values"], output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}}, opset_version=args.opset, dynamo=False,
    )
    with torch.no_grad():
        expected = [model(torch.from_numpy(x)).numpy()]
    print("  raw parity on a random input (logits):")
    parity(built, {"pixel_values": x}, expected)

    add_metadata(
        built,
        {
            "perceptos_model": MODEL_ID,
            "task": "moderate",
            "resolution": size,
            "mean": cfg["mean"],
            "std": cfg["std"],
            "interpolation": cfg.get("interpolation", "bicubic"),
            "crop_pct": cfg.get("crop_pct", 1.0),
            "crop_mode": cfg.get("crop_mode", "center"),
            "labels": config["label_names"],
            "source": f"{HUB_ID}@{args.revision} timm {version('timm')}",
        },
    )
    write_notice(out_dir, MODEL_ID, f"{HUB_ID}@{args.revision}", "Apache-2.0", f"https://huggingface.co/{HUB_ID}")
    digest = sha256(built) if args.no_install else install(MODEL_ID, built)
    report(MODEL_ID, built, digest)


if __name__ == "__main__":
    main()
