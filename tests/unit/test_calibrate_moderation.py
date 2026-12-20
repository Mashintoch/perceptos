"""scripts/calibrate/moderation.py: precision/recall, threshold choice, config output."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from perceptos.foundation.config import load_moderation_config
from tests.conftest import png_bytes

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "calibrate" / "moderation.py"
_spec = importlib.util.spec_from_file_location("calibrate_moderation", _PATH)
assert _spec and _spec.loader
cal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cal
_spec.loader.exec_module(cal)


def test_pr_curve_and_choice() -> None:
    points = cal.pr_curve([0.9, 0.8, 0.3], [0.5, 0.1, 0.05])
    at = {p.threshold: p for p in points}
    assert (at[0.8].precision, at[0.8].recall) == (1.0, pytest.approx(2 / 3))
    assert (at[0.3].precision, at[0.3].recall) == (0.75, 1.0)
    best, why = cal.choose(points, 0.9)
    assert best.threshold == 0.8 and "precision >= 0.9" in why  # lowest threshold at >= 90 % precision
    best, why = cal.choose(cal.pr_curve([0.2], [0.9]), 0.9)
    assert "best F1" in why


def _folder(root: Path, category: str, label: str, colours: list[tuple[int, int, int]]) -> None:
    d = root / category / label
    d.mkdir(parents=True)
    for i, c in enumerate(colours):
        (d / f"{i}.png").write_bytes(png_bytes(8, 8, c))


def test_calibrate_folder_and_write_config(tmp_path: Path) -> None:
    root = tmp_path / "set"
    _folder(root, "weapons", "positive", [(250, 0, 0), (200, 0, 0)])
    _folder(root, "weapons", "negative", [(10, 0, 0), (60, 0, 0)])
    scores = {"weapons": lambda pil: pil.getpixel((0, 0))[0] / 255, "violence": lambda pil: 0.0}
    lines: list[str] = []
    chosen = cal.calibrate(root, scores, 0.9, lines.append)
    assert chosen["weapons"][0] == pytest.approx(200 / 255)
    assert any("violence: no" in line for line in lines)  # no data: skipped, keeps its threshold

    out = tmp_path / "moderation.yaml"
    calibrated = cal.write_config(out, chosen, root.name, 0.9)
    assert calibrated is False  # only one category had data
    loaded = load_moderation_config(out)
    assert loaded["thresholds"]["weapons"] == pytest.approx(200 / 255, abs=1e-6)
    assert loaded["thresholds"]["violence"] == 0.5 and loaded["calibrated"] is False
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert doc["metrics"]["weapons"]["precision"] == 1.0 and str(tmp_path) not in doc["source"]


def test_engine_reads_the_moderation_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("calibrated: true\nthresholds:\n  weapons: 0.6\n  nsfw: 0.95\n", encoding="utf-8")
    monkeypatch.setenv("PERCEPTOS_MODERATION_FILE", str(path))
    from perceptos.backend.default_backend import DefaultBackend
    from perceptos.foundation.config import Config
    from perceptos.foundation.schemas import Image, Task
    from tests.unit.test_default_backend import FakeScores

    assert Config.default().moderation_threshold_for("weapons") == 0.6
    fake = FakeScores()  # nsfw 0.9, weapons 0.7
    data = DefaultBackend(runners={"marqo-nsfw-384": fake, "siglip2-base-224": fake}).infer(
        Task.MODERATE, Image.from_bytes(png_bytes())
    ).to_dict()
    flags = {x["category"]: x["flagged"] for x in data["labels"]}
    assert flags == {"nsfw": False, "violence": False, "weapons": True}
    assert data["beta"] is True and data["thresholds_calibrated"] is True
