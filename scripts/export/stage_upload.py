"""Lay out our ONNX exports for upload, exactly as the public bucket serves them.

    python scripts/export/stage_upload.py <staging dir>

For each export pinned in ``src/perceptos/models/spec.py`` (RF-DETR Nano,
RF-DETR-Seg Nano, Marqo NSFW-384) this checks ``scripts/export/out/<id>/model.onnx``
against its SHA-256 and size pin, then writes::

    <staging>/<id>/<sha256>/model.onnx
    <staging>/<id>/<sha256>/NOTICE.txt     (from the export script)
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

from perceptos.models.spec import REGISTRY  # pylint: disable=wrong-import-position

OUT = ROOT / "scripts" / "export" / "out"
LICENSE = ROOT / "LICENSE"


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

    exports = [s for s in REGISTRY.values() if s.export_script and s.files and s.files[0].sha256]
    errors = 0
    for spec in exports:
        for file in spec.files:
            src = OUT / spec.id / file.name
            notice = OUT / spec.id / "NOTICE.txt"
            if not src.is_file() or not notice.is_file():
                print(f"MISSING {spec.id}: build it with `python {spec.export_script}`")
                errors += 1
                continue
            actual = _sha256(src)
            if actual != file.sha256 or (file.size is not None and src.stat().st_size != file.size):
                print(f"MISMATCH {spec.id}/{file.name}: sha256 {actual}, pinned {file.sha256}")
                errors += 1
                continue
            folder = args.staging / spec.id / actual
            _place(src, folder / file.name)
            _place(notice, folder / "NOTICE.txt")
            _place(LICENSE, folder / "LICENSE.txt")
            print(f"staged  {spec.id}/{actual}/{file.name}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
