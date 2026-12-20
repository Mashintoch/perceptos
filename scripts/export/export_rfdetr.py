"""Export RF-DETR (detect) and RF-DETR-Seg (segment) to ONNX with Roboflow's `rfdetr`.

Usage (in a separate venv; this needs torch, the runtime never does):
    pip install -r scripts/export/requirements.txt
    python scripts/export/export_rfdetr.py --variant nano       # -> rfdetr-nano
    python scripts/export/export_rfdetr.py --variant small      # -> rfdetr-small
    python scripts/export/export_rfdetr.py --variant seg-nano   # -> rfdetr-seg-nano

Only the Apache-2.0 sizes are exported (Nano, Small, Medium, Large and every Seg size; the
Atto/Femto/Pico/XL/2XL weights are PML 1.0 and excluded, see docs/MODEL_LICENCES.md).

The script exports with ``model.export()`` (which embeds rfdetr's ``rfdetr_inference``
metadata: input size, normalisation, resize mode, class names, postprocess settings; the
runtime follows it), adds our own keys, checks ONNX Runtime against the torch module on a
random input, writes NOTICE.txt, and installs the file into the perceptos cache with a
local SHA-256 pin. ``scripts/export/parity_rfdetr.py`` then compares predictions on images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import HERE, add_metadata, install, parity, report, sha256, write_notice

VARIANTS = {
    # variant: (model id, rfdetr class name, task)
    "nano": ("rfdetr-nano", "RFDETRNano", "detect"),
    "small": ("rfdetr-small", "RFDETRSmall", "detect"),
    "seg-nano": ("rfdetr-seg-nano", "RFDETRSegNano", "segment"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--out", type=Path, default=HERE / "out")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-install", action="store_true", help="do not copy into the perceptos cache")
    args = parser.parse_args()

    from importlib.metadata import version

    import numpy as np
    import onnxruntime as ort
    import rfdetr
    import torch

    RFDETR_VERSION = version("rfdetr")
    model_id, class_name, task = VARIANTS[args.variant]
    out_dir = args.out / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    model = getattr(rfdetr, class_name)()
    print(f"exporting {class_name} (rfdetr {RFDETR_VERSION}) -> {out_dir}")
    exported = Path(model.export(output_dir=str(out_dir), opset_version=args.opset, verbose=False))
    built = out_dir / "model.onnx"
    if exported.resolve() != built.resolve():
        exported.replace(built)

    # Raw parity: the torch module rfdetr exported vs ONNX Runtime, same random input.
    session = ort.InferenceSession(str(built), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    x = np.random.default_rng(0).standard_normal([int(d) for d in inp.shape]).astype(np.float32)
    module = model.model.model.eval().cpu()
    with torch.no_grad():
        raw = module(torch.from_numpy(x))
    keys = [k for k in ("pred_boxes", "pred_logits", "pred_masks") if k in raw]
    expected = [raw[k].numpy() for k in keys]
    print(f"  raw parity on a random input ({', '.join(keys)}):")
    parity(built, {inp.name: x}, expected)

    add_metadata(built, {"perceptos_model": model_id, "task": task, "source": f"rfdetr {RFDETR_VERSION} {class_name}"})
    write_notice(out_dir, model_id, f"rfdetr {RFDETR_VERSION} {class_name}", "Apache-2.0",
                 "https://github.com/roboflow/rf-detr/blob/develop/LICENSE")
    digest = sha256(built) if args.no_install else install(model_id, built)
    report(model_id, built, digest)


if __name__ == "__main__":
    main()
