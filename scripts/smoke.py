"""Clean-install smoke test: pull the default models and run every task for real.

Run it with the Python of a venv where perceptos was installed from a wheel, from
a directory outside the repository (so ``import perceptos`` is the installed copy):

    <venv>/python <repo>/scripts/smoke.py --work /tmp/smoke

It downloads the default models (``perceptos models pull``), fetches the bench photos
listed in scripts/bench/images.json (checked against their SHA-256), renders a text
image for OCR, then runs ``perceptos <task> --json`` for all eight tasks through the
installed console script and checks each result. Exits 1 on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

MANIFEST = Path(__file__).resolve().parent / "bench" / "images.json"
OCR_TEXT = "PERCEPTOS SMOKE 2026"
PHOTOS = ("street", "group", "runner")


def _cli() -> list[str]:
    exe = shutil.which("perceptos", path=str(Path(sys.executable).parent))
    if exe is None:
        raise SystemExit(f"no `perceptos` console script next to {sys.executable}")
    return [exe]


def fetch_photos(dest: Path) -> dict[str, Path]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["images"]
    dest.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in PHOTOS:
        entry = manifest[name]
        path = dest / entry["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            request = urllib.request.Request(
                entry["download_url"], headers={"User-Agent": "perceptos-smoke/1.0 (CI)"}
            )
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        path.write_bytes(response.read())
                    break
                except OSError as exc:
                    if attempt == 3:
                        raise SystemExit(f"cannot fetch {name}: {exc}") from exc
                    time.sleep(5 * (attempt + 1))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise SystemExit(f"{name}: sha256 {digest}, expected {entry['sha256']}")
        paths[name] = path
    return paths


def render_text(dest: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (900, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 50), OCR_TEXT, fill="black", font=ImageFont.load_default(size=56))
    path = dest / "text.png"
    image.save(path)
    return path


def _labels(items: list[dict[str, Any]]) -> list[str]:
    return [str(item["label"]) for item in items]


def check_detect(r: dict[str, Any]) -> str | None:
    labels = _labels(r["detections"])
    if "person" not in labels:
        return f"no person on the street photo: {labels}"
    if any(label.isdigit() for label in labels):
        return f"labels are indices, not names: {labels}"
    width, height = r["image"]["width"], r["image"]["height"]
    for d in r["detections"]:
        b = d["box"]
        if not (-1 <= b["x_min"] < b["x_max"] <= width + 1 and -1 <= b["y_min"] < b["y_max"] <= height + 1):
            return f"box outside the image: {b}"
    return None


def check_classify(r: dict[str, Any]) -> str | None:
    entries = r["entries"]
    if not entries or not all(0 <= e["confidence"]["value"] <= 1 for e in entries):
        return f"bad entries: {entries[:3]}"
    return None


def check_ocr(r: dict[str, Any]) -> str | None:
    text = " ".join(region["text"] for region in r["regions"]).upper()
    return None if "PERCEPTOS" in text.replace(" ", "") or "SMOKE" in text else f"read {text!r}"


def check_faces(r: dict[str, Any]) -> str | None:
    return None if r["faces"] else "no faces on the group photo"


def check_moderate(r: dict[str, Any]) -> str | None:
    if r["flagged"]:
        return f"street photo flagged: {r['labels']}"
    if not all(0 <= item["confidence"]["value"] <= 1 for item in r["labels"]):
        return "scores outside 0..1"
    return None


def check_pose(r: dict[str, Any]) -> str | None:
    posed = [p for p in r["poses"] if p.get("keypoints")]
    return None if posed else f"nobody posed on the runner photo ({len(r['poses'])} people)"


def check_segment(r: dict[str, Any]) -> str | None:
    segments = r["segments"]
    if not segments:
        return "no segments on the street photo"
    if not all(s.get("polygon") for s in segments):
        return "a segment has no polygon"
    return None


def check_depth(r: dict[str, Any]) -> str | None:
    stats = r.get("stats") or {}
    return None if stats else f"no depth stats: {sorted(r)}"


Check = Callable[[dict[str, Any]], "str | None"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--work", type=Path, default=Path("smoke-work"), help="scratch directory")
    parser.add_argument("--skip-pull", action="store_true", help="models are already cached")
    args = parser.parse_args(argv)

    import perceptos

    if Path(perceptos.__file__).resolve().is_relative_to(MANIFEST.parents[2]):
        print("warning: perceptos is imported from the source tree, not an installed wheel")
    print(f"perceptos {perceptos.__version__} from {Path(perceptos.__file__).parent}")

    cli = _cli()
    subprocess.run([*cli, "--version"], check=True)
    if not args.skip_pull:
        subprocess.run([*cli, "models", "pull"], check=True)
    subprocess.run([*cli, "models", "verify"], check=True)

    photos = fetch_photos(args.work / "images")
    text = render_text(args.work)
    runs: list[tuple[str, Path, list[str], Check]] = [
        ("detect", photos["street"], [], check_detect),
        ("classify", photos["street"], [], check_classify),
        ("ocr", text, [], check_ocr),
        ("faces", photos["group"], [], check_faces),
        ("moderate", photos["street"], [], check_moderate),
        ("pose", photos["runner"], [], check_pose),
        ("segment", photos["street"], [], check_segment),
        ("depth", photos["street"], ["--options", '{"output": "stats"}'], check_depth),
    ]
    failures = 0
    for task, image, extra, check in runs:
        started = time.monotonic()
        proc = subprocess.run(
            [*cli, task, str(image), "--json", *extra],
            check=False, capture_output=True, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        took = time.monotonic() - started
        if proc.returncode != 0:
            failures += 1
            print(f"FAIL  {task}: exit {proc.returncode}\n{proc.stderr[-2000:]}")
            continue
        try:
            result = json.loads(proc.stdout)
            error = None if result.get("task") in (task, "face") else f"task is {result.get('task')!r}"
            error = error or check(result)
        except (ValueError, KeyError, TypeError) as exc:
            error = f"unexpected output ({exc}): {proc.stdout[:500]}"
        if error:
            failures += 1
            print(f"FAIL  {task}: {error}")
        else:
            print(f"ok    {task} ({took:.1f}s, model {result['model']['id']})")

    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
