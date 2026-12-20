"""horasis is now perceptos. This package is a compatibility shim.

``import horasis`` warns, then re-exports :mod:`perceptos`. Submodules resolve to
their perceptos counterparts (``horasis.foundation.schemas`` is
``perceptos.foundation.schemas``), ``HorasisError`` is ``PerceptosError``, and
``HORASIS_*`` environment variables are copied to ``PERCEPTOS_*`` when the new
name is unset. Install and import ``perceptos`` instead; this shim gets no
further releases.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import os
import sys
import warnings
from types import ModuleType
from typing import Any

MESSAGE = (
    "horasis is now perceptos: `pip install perceptos` and `import perceptos`. "
    "The horasis package gets no further releases."
)

warnings.warn(MESSAGE, FutureWarning, stacklevel=2)

_OLD_PREFIX = "HORASIS_"
_NEW_PREFIX = "PERCEPTOS_"


def _migrate_env() -> list[str]:
    """Copy ``HORASIS_<x>`` to ``PERCEPTOS_<x>`` where the new name is unset."""
    moved = []
    for key, value in list(os.environ.items()):
        if key.startswith(_OLD_PREFIX):
            new = _NEW_PREFIX + key[len(_OLD_PREFIX):]
            if new not in os.environ:
                os.environ[new] = value
                moved.append(key)
    if moved:
        warnings.warn(
            f"{', '.join(sorted(moved))}: HORASIS_* variables are deprecated; "
            "rename them to PERCEPTOS_*",
            FutureWarning,
            stacklevel=3,
        )
    return moved


_migrate_env()

# Re-export the public API. Imported after the env migration so perceptos sees it.
import perceptos as _perceptos
from perceptos import *
from perceptos import PerceptosError, __version__  # noqa: F401

HorasisError = PerceptosError
__all__ = list(_perceptos.__all__) + ["HorasisError"]


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self._target = target

    def create_module(self, spec: Any) -> ModuleType:
        module = importlib.import_module(self._target)
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module: ModuleType) -> None:
        return None


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Resolve ``horasis.<x>`` to ``perceptos.<x>``."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if not fullname.startswith("horasis.") or fullname == "horasis._cli":
            return None
        new_name = "perceptos" + fullname[len("horasis"):]
        if importlib.util.find_spec(new_name) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new_name))


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
