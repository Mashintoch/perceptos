"""Check the built sdist and wheel contain what a release needs, and nothing else.

    python -m build && python scripts/check_dist.py dist

Wheel: the `perceptos` package only (no `horasis`, no tests), its data files,
LICENSE and NOTICE, and the `perceptos` console script. Sdist: LICENSE, NOTICE,
README, CHANGELOG and pyproject. Neither may contain model weights, build output,
.env files or internal planning docs. Exits 1 on any problem.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN_SUFFIXES = (".onnx", ".pt", ".pth", ".tflite", ".task", ".safetensors", ".npy", ".pyc")
FORBIDDEN_PARTS = ("PLAN.md", "NOTES.md", "/.env", "__pycache__", "scripts/export/out", "bench/data")
WHEEL_REQUIRED = (
    "perceptos/__init__.py",
    "perceptos/py.typed",
    "perceptos/config/default.yaml",
    "perceptos/config/credits.yaml",
    "perceptos/config/moderation.yaml",
    "perceptos/pipelines/schema/pipeline.v1.json",
)
SDIST_REQUIRED = ("LICENSE", "NOTICE", "README.md", "CHANGELOG.md", "pyproject.toml")


def _forbidden(names: list[str]) -> list[str]:
    return [
        n for n in names
        if n.endswith(FORBIDDEN_SUFFIXES) or any(part in "/" + n for part in FORBIDDEN_PARTS)
    ]


def check_wheel(path: Path) -> list[str]:
    problems = []
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        dist_info = next(n.split("/")[0] for n in names if ".dist-info/" in n)
        entry_points = wheel.read(f"{dist_info}/entry_points.txt").decode()
    tops = {n.split("/")[0] for n in names if not n.split("/")[0].endswith(".dist-info")}
    if tops != {"perceptos"}:
        problems.append(f"wheel top-level packages are {sorted(tops)}, expected only perceptos")
    problems += [f"wheel lacks {r}" for r in WHEEL_REQUIRED if r not in names]
    for licence in ("LICENSE", "NOTICE"):
        if f"{dist_info}/licenses/{licence}" not in names:
            problems.append(f"wheel lacks {dist_info}/licenses/{licence}")
    if "perceptos = perceptos.cli:main" not in entry_points:
        problems.append("wheel has no `perceptos = perceptos.cli:main` console script")
    problems += [f"wheel contains {n}" for n in _forbidden(names)]
    return problems


def check_sdist(path: Path) -> list[str]:
    with tarfile.open(path) as sdist:
        names = [m.name.split("/", 1)[1] for m in sdist.getmembers() if "/" in m.name]
    problems = [f"sdist lacks {r}" for r in SDIST_REQUIRED if r not in names]
    problems += [f"sdist contains {n}" for n in _forbidden(names)]
    if any(n.startswith("src/horasis") for n in names):
        problems.append("sdist contains src/horasis")
    return problems


def main(argv: list[str] | None = None) -> int:
    dist = Path((argv or sys.argv[1:] or ["dist"])[0])
    wheels = sorted(dist.glob("perceptos-*.whl"))
    sdists = sorted(dist.glob("perceptos-*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        print(f"expected one perceptos wheel and one sdist in {dist}, found {wheels + sdists}")
        return 1
    problems = check_wheel(wheels[0]) + check_sdist(sdists[0])
    for problem in problems:
        print(f"FAIL  {problem}")
    if not problems:
        print(f"ok    {wheels[0].name}, {sdists[0].name}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
