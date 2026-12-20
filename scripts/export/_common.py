"""Shared helpers for the export scripts: metadata, parity checks, install + pin."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def add_metadata(path: Path, meta: dict[str, object]) -> None:
    """Add `meta` to the ONNX metadata_props (values JSON-encoded), keeping existing keys
    (rfdetr writes its own ``rfdetr_inference`` block, which the runtime reads)."""
    import onnx

    model = onnx.load(str(path))
    existing = {prop.key: prop for prop in model.metadata_props}
    for key, value in meta.items():
        prop = existing.get(key) or model.metadata_props.add()
        prop.key = key
        prop.value = json.dumps(value)
    onnx.save(model, str(path))


def parity(path: Path, feed: dict[str, object], expected: list[object], atol: float = 1e-3, rtol: float = 1e-3) -> None:
    """Run the ONNX file on `feed` and require ``|onnx - torch| <= atol + rtol * |torch|`` per element."""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(None, feed)
    for i, (a, b) in enumerate(zip(got, expected)):
        a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
        diff = np.abs(a32 - b32)
        rel = float(diff.max() / max(float(np.abs(b32).max()), 1e-12))
        ok = bool(np.all(diff <= atol + rtol * np.abs(b32)))
        print(f"  output {i}: shape {a32.shape}, max |onnx - torch| = {float(diff.max()):.2e} "
              f"(relative to max |torch| {rel:.1e}) {'ok' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(f"parity check failed for output {i} (atol {atol}, rtol {rtol})")


def write_notice(out_dir: Path, model_id: str, source: str, licence: str, licence_url: str) -> None:
    (out_dir / "NOTICE.txt").write_text(
        f"{model_id}: ONNX export made by the PerceptOS project from {source}.\n"
        f"Weights licence: {licence} ({licence_url}).\n"
        "Training-data notes: see docs/MODEL_LICENCES.md in the perceptos repository.\n",
        encoding="utf-8",
    )


def install(model_id: str, built: Path, name: str = "model.onnx") -> str:
    """Copy `built` into the perceptos model cache and pin its SHA-256 locally."""
    from perceptos import models

    digest = sha256(built)
    dest = models.model_dir(model_id) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, dest)
    models.record_local_pin(model_id, name, digest)
    print(f"  installed {dest}")
    print(f"  local pin {model_id}/{name} = {digest}")
    pinned = next((f.sha256 for f in models.get_spec(model_id).files if f.name == name), None)
    if pinned and pinned != digest:
        print(f"  WARNING: the registry pins {pinned}; this build differs, so the engine will reject it.\n"
              "  Use the toolchain versions in scripts/export/requirements.txt, or update the pin.")
    elif pinned:
        print("  matches the registry pin")
    return digest


def report(model_id: str, built: Path, digest: str) -> None:
    size = built.stat().st_size / 1e6
    print(
        f"\n{model_id}: {built} ({size:.1f} MB)\n"
        "To publish a new export, pin it in src/perceptos/models/spec.py:\n"
        f'    _export_file("{model_id}", "{digest}", {built.stat().st_size}),\n'
        "then stage and upload it as RELEASE.md describes (scripts/export/stage_upload.py).\n"
    )
