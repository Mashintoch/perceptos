"""Lay out our ONNX exports and conversions for upload, exactly as the public bucket serves them.

    python scripts/export/stage_upload.py <staging dir>

For each export pinned in ``src/perceptos/models/spec.py`` (RF-DETR Nano,
RF-DETR-Seg Nano, Marqo NSFW-384) this checks ``scripts/export/out/<id>/model.onnx``
against its SHA-256 and size pin. For each conversion pinned as ``onnx_files`` (BlazeFace,
MediaPipe Pose) it checks ``scripts/export/out/<id>/<sha256>/<name>``, as
``convert_mediapipe.py`` writes it. Then it writes::

    <staging>/<id>/<sha256>/<name>         (model.onnx for the exports)
    <staging>/<id>/<sha256>/NOTICE.txt     (from the export or conversion script)
    <staging>/<id>/<sha256>/LICENSE.txt    (Apache-2.0, as the weights require)

The same layout as PerceptOS Cloud's private mirror, so one staging folder feeds both.

Files are hard-linked when possible, so staging costs no disk space. Nothing is
uploaded; RELEASE.md has the upload commands.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from perceptos.models.spec import REGISTRY, ModelFile  # pylint: disable=wrong-import-position

OUT = ROOT / "scripts" / "export" / "out"
LICENSE = ROOT / "LICENSE"
CONVERT_SCRIPT = "scripts/export/convert_mediapipe.py"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _place(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("staging", type=Path, help="directory to write <id>/<sha256>/... into")
    args = parser.parse_args(argv)

    # (model id, pinned file, folder it was built in, script that builds it)
    builds: list[tuple[str, ModelFile, Path, str]] = []
    for spec in REGISTRY.values():
        if spec.export_script:
            builds += [(spec.id, f, OUT / spec.id, spec.export_script) for f in spec.files if f.sha256]
        # One folder per file: each conversion has its own NOTICE.txt.
        builds += [
            (spec.id, f, OUT / spec.id / f.sha256, CONVERT_SCRIPT) for f in spec.onnx_files if f.sha256
        ]

    errors = 0
    for model_id, file, built, script in builds:
        src = built / file.name
        notice = built / "NOTICE.txt"
        if not src.is_file() or not notice.is_file():
            print(f"MISSING {model_id}/{file.name}: build it with `python {script}`")
            errors += 1
            continue
        actual = _sha256(src)
        if actual != file.sha256 or (file.size is not None and src.stat().st_size != file.size):
            print(f"MISMATCH {model_id}/{file.name}: sha256 {actual}, pinned {file.sha256}")
            errors += 1
            continue
        folder = args.staging / model_id / actual
        _place(src, folder / file.name)
        _place(notice, folder / "NOTICE.txt")
        _place(LICENSE, folder / "LICENSE.txt")
        print(f"staged  {model_id}/{actual}/{file.name}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
