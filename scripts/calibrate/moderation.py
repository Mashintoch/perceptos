"""Calibrate the moderation thresholds on your own labelled images.

Layout (one folder per category; any image format the engine accepts)::

    <root>/
      violence/positive/*.jpg     images that should be flagged for violence
      violence/negative/*.jpg     images that should not
      weapons/positive/...
      ...                         categories: violence, weapons, drugs, gore, hate_symbols
      nsfw/positive/...           optional: Marqo's nsfw score

Usage (runtime venv, default models pulled; no images are downloaded)::

    python scripts/calibrate/moderation.py <root>                    # report only
    python scripts/calibrate/moderation.py <root> --out src/perceptos/config/moderation.yaml
    python scripts/calibrate/moderation.py <root> --min-precision 0.95 --out my-moderation.yaml

For each category it scores every image the way the engine does (SigLIP 2's native sigmoid
probability for the best prompt; Marqo P(nsfw) for ``nsfw``) and prints precision and recall
per threshold. The chosen threshold is the lowest one reaching ``--min-precision`` (the most
recall at that precision); if none does, the best-F1 threshold, with a warning. ``--out``
writes the thresholds file the engine reads (``moderation.yaml`` format; point
``PERCEPTOS_MODERATION_FILE`` at it, or overwrite the packaged one). Categories without data
keep their previous threshold, and the file says ``calibrated: true`` only when every
category was calibrated.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif"}


@dataclass(frozen=True)
class Point:
    threshold: float
    precision: float
    recall: float
    tp: int
    fp: int

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def pr_curve(positives: Sequence[float], negatives: Sequence[float]) -> list[Point]:
    """Precision and recall when flagging ``score >= t``, for every distinct score t (ascending)."""
    if not positives:
        raise ValueError("need at least one positive image")
    points = []
    for t in sorted(set(positives) | set(negatives)):
        tp = sum(s >= t for s in positives)
        fp = sum(s >= t for s in negatives)
        precision = tp / (tp + fp) if tp + fp else 1.0
        points.append(Point(t, precision, tp / len(positives), tp, fp))
    return points


def choose(points: list[Point], min_precision: float) -> tuple[Point, str]:
    """Lowest threshold reaching `min_precision` (max recall there), else the best F1."""
    meeting = [p for p in points if p.precision >= min_precision and p.tp > 0]
    if meeting:
        return min(meeting, key=lambda p: p.threshold), f"lowest threshold with precision >= {min_precision}"
    best = max(points, key=lambda p: (p.f1, -p.threshold))
    return best, f"best F1 (no threshold reaches precision {min_precision})"


def table(points: list[Point], rows: int = 15) -> list[str]:
    """A readable subset of the curve: evenly spaced rows plus the ends."""
    if len(points) > rows:
        step = (len(points) - 1) / (rows - 1)
        points = [points[round(i * step)] for i in range(rows)]
    lines = ["    threshold   precision   recall    tp   fp"]
    lines += [f"    {p.threshold:9.6f}   {p.precision:9.3f}   {p.recall:6.3f}  {p.tp:4d} {p.fp:4d}" for p in points]
    return lines


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def scorers() -> dict[str, Callable[[object], float]]:
    """Score functions per category, exactly as the default backend computes them."""
    from perceptos.backend.runners.labels import MODERATION_PROMPTS
    from perceptos.backend.runners.siglip import SiglipRunner
    from perceptos.backend.runners.simple import MarqoNsfwRunner

    siglip = SiglipRunner("siglip2-base-224")
    marqo = MarqoNsfwRunner("marqo-nsfw-384")

    def siglip_score(category: str) -> Callable[[object], float]:
        return lambda pil: siglip.moderation_scores(pil)[category]

    out: dict[str, Callable[[object], float]] = {c: siglip_score(c) for c in MODERATION_PROMPTS}
    out["nsfw"] = marqo.nsfw_score
    return out


def write_config(path: Path, chosen: dict[str, tuple[float, dict[str, object]]], root_name: str, min_precision: float) -> bool:
    """Merge `chosen` thresholds into the moderation file format; returns ``calibrated``."""
    import yaml

    from perceptos.foundation.config import load_moderation_config

    base = load_moderation_config(path if path.is_file() else None)
    thresholds = dict(base["thresholds"])
    metrics = {}
    for category, (threshold, info) in chosen.items():
        thresholds[category] = round(float(threshold), 6)
        metrics[category] = info
    calibrated = all(c in chosen for c in thresholds)
    doc = {
        "version": 1,
        "calibrated": calibrated,
        "source": f"scripts/calibrate/moderation.py on {root_name!r}, {dt.datetime.now(dt.timezone.utc).date().isoformat()}, "
        f"min precision {min_precision}",
        "thresholds": thresholds,
        "metrics": metrics,
    }
    header = (
        "# Moderation flag thresholds per category (beta), written by scripts/calibrate/moderation.py.\n"
        "# A label is flagged when its score is at or above its threshold.\n"
    )
    path.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return calibrated


def calibrate(
    root: Path,
    score_fns: dict[str, Callable[[object], float]],
    min_precision: float,
    out: Callable[[str], None] = print,
) -> dict[str, tuple[float, dict[str, object]]]:
    from perceptos.foundation.imaging import load_rgb, to_image

    chosen: dict[str, tuple[float, dict[str, object]]] = {}
    for category, score_fn in score_fns.items():
        pos_dir, neg_dir = root / category / "positive", root / category / "negative"
        if not pos_dir.is_dir():
            out(f"{category}: no {pos_dir.relative_to(root)} folder, skipped (keeps its threshold)")
            continue
        scores: dict[str, list[float]] = {}
        for label, folder in (("positive", pos_dir), ("negative", neg_dir)):
            scores[label] = []
            for path in images_in(folder) if folder.is_dir() else []:
                try:
                    pil = load_rgb(to_image(path))
                except Exception as exc:  # noqa: BLE001 - report and continue
                    out(f"  skipped {path.name}: {exc}")
                    continue
                scores[label].append(float(score_fn(pil)))
        pos, neg = scores["positive"], scores["negative"]
        out(f"\n{category}: {len(pos)} positive, {len(neg)} negative")
        if not pos or not neg:
            out("  need both positive and negative images; skipped")
            continue
        points = pr_curve(pos, neg)
        for line in table(points):
            out(line)
        best, why = choose(points, min_precision)
        out(f"  -> threshold {best.threshold:.6f}: precision {best.precision:.3f}, recall {best.recall:.3f} ({why})")
        chosen[category] = (
            best.threshold,
            {"positives": len(pos), "negatives": len(neg), "precision": round(best.precision, 4),
             "recall": round(best.recall, 4), "rule": why},
        )
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder with <category>/positive and <category>/negative")
    parser.add_argument("--min-precision", type=float, default=0.9)
    parser.add_argument("--out", type=Path, help="write the thresholds file (moderation.yaml format)")
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error(f"{args.root} is not a folder")
    chosen = calibrate(args.root, scorers(), args.min_precision)
    if not chosen:
        print("\nnothing calibrated")
        return 1
    if args.out:
        calibrated = write_config(args.out, chosen, args.root.name, args.min_precision)
        print(f"\nwrote {args.out} (calibrated: {calibrated})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
