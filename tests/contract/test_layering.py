"""Architecture guard: a layer may import only from layers at or below it."""

from __future__ import annotations

import ast
from pathlib import Path

import perceptos

# Higher number = higher layer. `viz` imports only from the foundation.
LAYER_RANK = {
    "foundation": 1,
    "viz": 1,
    "models": 1,
    "tracking": 1,
    "backend": 2,
    "plugins": 2,
    "orchestration": 3,
    "access": 4,
    "api": 5,
    "pipelines": 6,
}


def _perceptos_imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            parts = node.module.split(".")
        elif isinstance(node, ast.Import):
            parts = node.names[0].name.split(".")
        else:
            continue
        if parts[0] == "perceptos" and len(parts) > 1:
            found.add(parts[1])
    return found


def test_layers_only_import_downward() -> None:
    root = Path(perceptos.__file__).parent
    violations = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        own = rel.parts[0].removesuffix(".py")
        if own not in LAYER_RANK:
            continue
        for target in _perceptos_imports(path):
            if target in LAYER_RANK and LAYER_RANK[target] > LAYER_RANK[own]:
                violations.append(f"{rel} ({own}) imports perceptos.{target}")
    assert not violations, "\n".join(violations)
