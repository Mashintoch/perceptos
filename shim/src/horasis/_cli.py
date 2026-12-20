"""The ``horasis`` command: warns on stderr, then runs ``perceptos``."""

from __future__ import annotations

import sys
import warnings


def main() -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        import horasis  # noqa: F401  # pylint: disable=unused-import  (migrates HORASIS_*)
        from perceptos.cli import main as perceptos_main

    print(
        "warning: the `horasis` command is now `perceptos`; "
        "`pip install perceptos` and run `perceptos` instead.",
        file=sys.stderr,
    )
    result = perceptos_main()
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
