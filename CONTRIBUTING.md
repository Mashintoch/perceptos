# Contributing to perceptos

Bug reports, questions and pull requests are welcome. Report bugs and ask questions in
[GitHub issues](https://github.com/Mashintoch/perceptos/issues). For a large change, open an
issue first so we can agree on the approach.

## Setup

You need Python 3.11 to 3.14 and git.

```bash
git clone https://github.com/Mashintoch/perceptos.git
cd perceptos
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,server]"
```

On Linux, also install `libegl1 libgles2 libgl1` (see the README).

## Tests

```bash
pytest
```

The default tests run offline with fake model runners; model downloads are blocked. Tests
that use the real models live in `tests/integration/real/` and run with
`pytest -m integration`. Add or update tests for every change in behaviour.

## Style

```bash
ruff check src tests
mypy
```

- Lines are at most 100 characters.
- Code is fully typed; mypy runs in strict mode.
- Keep docs and messages in plain, short English.
- Do not commit model weights or other large binary files.

## Sending a pull request

1. Fork the repository and create a branch from `main`.
2. Make your change, with tests.
3. Run `pytest`, `ruff check src tests` and `mypy`. All must pass.
4. Add a line under an "Unreleased" heading in `CHANGELOG.md` if users will notice the change.
5. Open a pull request against `main` and describe what changed and why.

By contributing, you agree that your work is licensed under the Apache-2.0 licence.
