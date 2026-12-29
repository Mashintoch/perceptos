"""Check that every model file in the registry downloads and matches its pin.

    python scripts/check_model_urls.py                 # download and hash every file
    python scripts/check_model_urls.py --quick         # HEAD only: reachable, right size
    python scripts/check_model_urls.py --ids rfdetr-nano marqo-nsfw-384
    python scripts/check_model_urls.py --base-url https://other-host.example.com
        # check our exports at another base URL (a staging bucket or a local server)

Covers the files the engine downloads and our ONNX conversions of them (`onnx_files`).
Files are streamed and hashed, never written to disk. Exits 1 if any file is
unreachable, has the wrong size or SHA-256, or has no URL (an export while
EXPORTS_BASE_URL is unset), unless --allow-unhosted.

Needs only the standard library: the registry module (src/perceptos/models/spec.py)
is loaded by path, so this runs before perceptos or its dependencies are installed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType

SPEC_PATH = Path(__file__).resolve().parents[1] / "src" / "perceptos" / "models" / "spec.py"


def _load_registry() -> ModuleType:
    """Import spec.py on its own, without perceptos/__init__.py and its dependencies."""
    module_spec = importlib.util.spec_from_file_location("_perceptos_model_spec", SPEC_PATH)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module  # dataclasses look the module up while building
    module_spec.loader.exec_module(module)
    return module


_registry = _load_registry()
REGISTRY = _registry.REGISTRY
export_url = _registry.export_url

_CHUNK = 1024 * 1024
_TIMEOUT = 60.0
_ATTEMPTS = 3
#: Errors worth retrying (a wrong size or checksum is not).
_NETWORK_ERRORS = ("unreachable", "download failed")


def _request(url: str, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, method=method, headers={"User-Agent": "perceptos-url-check"})


def check_quick(url: str, size: int | None) -> str | None:
    try:
        with urllib.request.urlopen(_request(url, "HEAD"), timeout=_TIMEOUT) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.URLError, OSError) as exc:
        return f"unreachable: {exc}"
    if size is not None and length is not None and int(length) != size:
        return f"size {length}, expected {size}"
    return None


def check_full(url: str, size: int | None, sha256: str | None) -> str | None:
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(_request(url), timeout=_TIMEOUT) as response:
            while chunk := response.read(_CHUNK):
                digest.update(chunk)
                total += len(chunk)
    except (urllib.error.URLError, OSError) as exc:
        return f"download failed after {total} bytes: {exc}"
    if size is not None and total != size:
        return f"size {total}, expected {size}"
    if sha256 is None:
        return "no SHA-256 pin in the registry"
    if digest.hexdigest() != sha256:
        return f"sha256 {digest.hexdigest()}, expected {sha256}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--ids", nargs="+", help="only these model ids (default: all)")
    parser.add_argument("--quick", action="store_true", help="HEAD requests only, no hashing")
    parser.add_argument("--base-url", help="check our exports at this base URL instead")
    parser.add_argument(
        "--allow-unhosted", action="store_true", help="don't fail on exports without a URL"
    )
    args = parser.parse_args(argv)

    unknown = sorted(set(args.ids or ()) - set(REGISTRY))
    if unknown:
        parser.error(f"unknown model ids: {', '.join(unknown)}")
    specs = [REGISTRY[i] for i in args.ids] if args.ids else list(REGISTRY.values())

    failures = 0
    for spec in specs:
        if not spec.files:
            print(f"skip  {spec.id}: downloaded by {spec.managed_by}")
            continue
        for file in (*spec.files, *spec.onnx_files):
            url = file.url
            ours = spec.export_script or file in spec.onnx_files
            if ours and args.base_url and file.sha256:
                url = export_url(spec.id, file.sha256, file.name, base=args.base_url)
            label = f"{spec.id}/{file.name}"
            if url is None:
                if file.sha256 is None:
                    print(f"skip  {label}: never built (no pin)")
                    continue
                status = "skip " if args.allow_unhosted else "FAIL "
                failures += 0 if args.allow_unhosted else 1
                print(f"{status} {label}: no URL (export not hosted; set EXPORTS_BASE_URL)")
                continue
            started = time.monotonic()
            for attempt in range(_ATTEMPTS):
                if args.quick:
                    error = check_quick(url, file.size)
                else:
                    error = check_full(url, file.size, file.sha256)
                if error is None or not error.startswith(_NETWORK_ERRORS):
                    break
                time.sleep(2 * (attempt + 1))
            took = time.monotonic() - started
            if error:
                failures += 1
                print(f"FAIL  {label}: {error}\n      {url}")
            else:
                print(f"ok    {label} ({took:.1f}s)")

    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
