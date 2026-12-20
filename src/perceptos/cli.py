"""Command-line interface: ``perceptos detect photo.jpg --json``.

Commands::

    perceptos detect|classify|ocr|faces|moderate|segment|pose IMAGE [options]
    perceptos backends [--json]
    perceptos models list|pull [--all|ID] [--force]|path ID|verify
    perceptos run PIPELINE.yaml IMAGE [--out result.json] [--annotated out.png]
    perceptos pipelines schema|validate SPEC|plan SPEC
    perceptos serve [--host H] [--port P] [--keys-file FILE] [--concurrency N]   (needs perceptos[server])

The image commands run locally as an internal enterprise-tier principal, so
they need no API key.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from perceptos import __version__, models
from perceptos.access.keys import InMemoryApiKeyValidator
from perceptos.access.stores import redis_backends
from perceptos.access.tiers import Tier
from perceptos.api.client import Client
from perceptos.api.engine import Engine
from perceptos.backend.base import Backend
from perceptos.backend.default_backend import DefaultBackend
from perceptos.backend.easyocr_adapter import EasyOCRAdapter
from perceptos.backend.face_adapter import YuNetFaceAdapter
from perceptos.backend.moderation_adapter import TransformersModerationAdapter
from perceptos.backend.restricted.insightface import InsightFaceAdapter
from perceptos.backend.tesseract_adapter import TesseractAdapter
from perceptos.backend.ultralytics_adapter import UltralyticsAdapter
from perceptos.foundation.config import Config, InputPolicy
from perceptos.foundation.env import getenv
from perceptos.foundation.errors import (
    ModelDownloadError,
    PerceptosError,
    PluginError,
    ValidationError,
)
from perceptos.foundation.schemas import (
    ClassificationResult,
    DetectionResult,
    FaceResult,
    ModerationResult,
    OcrResult,
    PoseResult,
    Result,
    SegmentationResult,
)
from perceptos.plugins.loader import PluginLoader

CLI_KEY = "cli-local"

#: command name -> (capability attribute, method name)
#: Image commands → task (run through the keyless `Engine`).
COMMANDS: dict[str, str] = {
    "detect": "detect",
    "classify": "classify",
    "ocr": "ocr",
    "faces": "face",
    "moderate": "moderate",
    "segment": "segment",
    "pose": "pose",
    "depth": "depth",
}


def _default_backends(args: argparse.Namespace) -> list[Backend]:
    """Return the opt-in backends registered next to the default one; all load lazily.

    They are used only when asked for (``--backend NAME``). The restricted ones
    (ultralytics, yunet, insightface) warn when loaded.
    """
    return [
        UltralyticsAdapter(),
        YuNetFaceAdapter(model_path=getattr(args, "face_model", None)),
        InsightFaceAdapter(),
        EasyOCRAdapter(),
        TesseractAdapter(),
        TransformersModerationAdapter(),
    ]


def _build_client(args: argparse.Namespace) -> tuple[Client, list[tuple[str, str]]]:
    """Build the client and return it with ``(plugin_name, status)`` for each plugin found."""
    config = Config.from_yaml(args.config) if args.config else Config.default()
    update: dict[str, Any] = {"device": args.device}
    if args.allow_urls:
        update["inputs"] = InputPolicy(allow_urls=True)
    config = config.model_copy(update=update)

    validator = InMemoryApiKeyValidator()
    validator.register_simple(CLI_KEY, principal_id="cli", tier=Tier.ENTERPRISE)
    client = Client.build(config=config, validator=validator, backends=_default_backends(args))

    plugins: list[tuple[str, str]] = []
    loader = PluginLoader()
    for ep in loader.discover_entry_points():
        try:
            backend = loader.load(ep)
        except PluginError as exc:
            plugins.append((ep.name, f"failed to load: {exc.message}"))
            continue
        client.registry.register(backend)
        plugins.append((backend.name, "plugin"))
    return client, plugins


def format_result(result: Result) -> str:
    """Format any result as plain text for the terminal."""

    def box(b: Any) -> str:
        return f"[{b.x_min:.0f}, {b.y_min:.0f}, {b.x_max:.0f}, {b.y_max:.0f}]"

    lines: list[str] = []
    if isinstance(result, DetectionResult):
        lines = [f"{d.label:<16} {d.confidence.value:.2f}  {box(d.box)}" for d in result.detections]
    elif isinstance(result, FaceResult):
        lines = [f"face             {f.confidence.value:.2f}  {box(f.box)}" for f in result.faces]
    elif isinstance(result, ClassificationResult):
        lines = [f"{e.label:<24} {e.confidence.value:.3f}" for e in result.entries]
    elif isinstance(result, OcrResult):
        lines = result.text.splitlines()
    elif isinstance(result, ModerationResult):
        lines = [
            f"{lb.category:<20} {lb.confidence.value:.3f}{'  FLAGGED' if lb.flagged else ''}"
            for lb in result.labels
        ]
    elif isinstance(result, SegmentationResult):
        lines = [
            f"{s.label:<16} {s.confidence.value:.2f}  {box(s.box)}  {len(s.polygon)} points"
            for s in result.segments
        ]
    elif isinstance(result, PoseResult):
        lines = [
            f"{p.label:<16} {p.confidence.value:.2f}  {box(p.box)}  {len(p.keypoints)} keypoints"
            for p in result.poses
        ]
    if not lines:
        lines = ["(nothing found)"]
    return "\n".join(lines)


def _add_common(p: argparse.ArgumentParser, *, image: bool) -> None:
    if image:
        p.add_argument("image", help="path to an image file (URLs need --allow-urls)")
        p.add_argument("--backend", help="force a backend by name (see `perceptos backends`)")
        p.add_argument("--model", help="model id (see `perceptos models list`)")
        p.add_argument("--options", help='task options as JSON, e.g. {"conf": 0.4}')
        p.add_argument("--json", action="store_true", help="print the result as JSON")
        p.add_argument("--min-conf", type=float, help="drop results below this confidence")
        p.add_argument("--draw", metavar="OUT", help="also save an annotated copy to OUT")
        p.add_argument("--face-model", help="path to the YuNet .onnx (or set PERCEPTOS_YUNET_MODEL)")
    else:
        p.add_argument("--json", action="store_true", help="print as JSON")
        p.add_argument("--face-model", help=argparse.SUPPRESS)
    p.add_argument("--config", help="YAML config file")
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--allow-urls", action="store_true", help="allow http(s) image URLs")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perceptos", description="computer vision from the shell")
    parser.add_argument("--version", action="version", version=f"perceptos {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        _add_common(sub.add_parser(name, help=f"run {name} on an image"), image=True)
    _add_common(sub.add_parser("backends", help="list registered and plugin backends"), image=False)
    models_parser = sub.add_parser("models", help="manage downloadable model files")
    msub = models_parser.add_subparsers(dest="models_command", required=True)
    msub.add_parser("list", help="show models, licence class and whether they are cached")
    pull = msub.add_parser(
        "pull",
        help="download, verify and prepare models (default: the default models; or --all, or one id)",
    )
    pull.add_argument("name", nargs="?", help="model id (or 'defaults'); default: the default models")
    pull.add_argument("--all", action="store_true", help="every downloadable model in the registry")
    pull.add_argument("--force", action="store_true", help="download again even if cached")
    pull.add_argument(
        "--no-prepare", action="store_true",
        help="only download and verify; skip loading the models and precomputing label embeddings",
    )
    msub.add_parser("path", help="print a model's cache path").add_argument("name")
    msub.add_parser("verify", help="check cached models against their checksums")
    serve = sub.add_parser("serve", help="serve the HTTP API (needs perceptos[server])")
    _add_common(serve, image=False)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="requests running models at once, in this one process "
        "(default: $PERCEPTOS_MAX_CONCURRENCY or half the CPUs, 1-4)",
    )
    serve.add_argument(
        "--redis-url",
        default=getenv("REDIS_URL"),
        help="share quotas and rate limits across several servers through Redis",
    )
    serve.add_argument("--pipelines-dir", default=None, help="folder of named pipelines (default: ./pipelines)")
    serve.add_argument(
        "--keys-file",
        required=False,
        help='optional JSON {"<api key>": {"principal_id": "...", "tier": "pro", "scopes": [...]}}; '
        "without it (or PERCEPTOS_API_KEY) the server needs no keys",
    )
    serve.add_argument(
        "--credits-file",
        default=None,
        help="credits per task (YAML, like perceptos/config/credits.yaml); or PERCEPTOS_CREDITS_FILE",
    )
    serve.add_argument("--warm-up", action="store_true", help="load the default models before serving")

    run = sub.add_parser("run", help="run a pipeline spec on an image")
    run.add_argument("pipeline", help="pipeline spec (YAML or JSON)")
    run.add_argument("image", help="path to an image file (URLs need --allow-urls)")
    run.add_argument("--out", help="write the result JSON here (default: print it)")
    run.add_argument("--annotated", metavar="OUT", help="save the annotated image (PNG) here")
    run.add_argument("--config", help="YAML config file")
    run.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    run.add_argument("--allow-urls", action="store_true", help="allow http(s) image URLs")
    run.add_argument("--face-model", help=argparse.SUPPRESS)
    pipes = sub.add_parser("pipelines", help="pipeline specs: JSON Schema, validation, worst-case plan")
    psub = pipes.add_subparsers(dest="pipelines_command", required=True)
    psub.add_parser("schema", help="print the JSON Schema of the spec format")
    psub.add_parser("validate", help="check a spec").add_argument("pipeline")
    psub.add_parser("plan", help="worst-case model calls and credits of a spec").add_argument("pipeline")
    return parser


def _build_engine(args: argparse.Namespace) -> Engine:
    """Build a keyless `Engine` with the opt-in backends and any plugins registered."""
    config = Config.from_yaml(args.config) if args.config else Config.default()
    update: dict[str, Any] = {"device": args.device}
    if args.allow_urls:
        update["inputs"] = config.inputs.model_copy(update={"allow_urls": True})
    config = config.model_copy(update=update)
    backends = list(_default_backends(args))
    loader = PluginLoader()
    for ep in loader.discover_entry_points():
        try:
            backends.append(loader.load(ep))
        except PluginError:
            continue
    return Engine(config=config, backends=backends)


def _cmd_image(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    engine = _build_engine(args)
    try:
        options = json.loads(args.options) if args.options else {}
    except ValueError as exc:
        raise ValidationError(f"--options is not valid JSON: {exc}") from exc
    if not isinstance(options, dict):
        raise ValidationError("--options must be a JSON object")
    image: Any = args.image
    if image.startswith(("http://", "https://")):
        result: Result = engine.run(
            COMMANDS[args.command], image_url=image, model=args.model, backend=args.backend, **options
        )
    else:
        result = engine.run(COMMANDS[args.command], image, model=args.model, backend=args.backend, **options)
    if args.min_conf is not None:
        result = result.filter(min_conf=args.min_conf)
    if args.draw:
        result.draw(args.image).save(args.draw)
    out(result.to_json(indent=2) if args.json else format_result(result))
    return 0


def _pull_models(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    """Download, verify (SHA-256) and prepare models so no request pays a first-call cost.

    Preparing loads each model that runs in the default backend once and precomputes
    SigLIP's fixed-label text embeddings into the cache. Cloud runs this at image build.
    """
    if args.all and args.name:
        raise ValidationError("pass a model id or --all, not both")
    if args.all:
        names = [s.id for s in models.REGISTRY.values() if s.files]
    elif args.name and args.name != "defaults":
        names = [args.name]
    else:
        names = list(dict.fromkeys(
            mid for d in models.DEFAULTS.values() for mid in (d, *models.COMPANIONS.get(d, ()))
        ))
    failed = 0
    for name in names:
        spec = models.get_spec(name)
        start = time.perf_counter()
        try:
            models.pull(name, force=args.force)
            if not models.verify(name):
                raise ModelDownloadError(f"{name}: cached files do not match their SHA-256 pins")
            prepared = ""
            if not args.no_prepare and name in DefaultBackend.model_ids():
                DefaultBackend().runner(name).precompute()
                prepared = ", prepared"
        except PerceptosError as exc:
            failed += 1
            out(f"{name}: FAILED: {exc.message}")
            continue
        out(f"{name}: ok ({spec.licence_class.value}, verified{prepared}, {time.perf_counter() - start:.1f}s)")
    out(f"cache dir: {models.cache_dir()}")
    return 1 if failed else 0


def _cmd_models(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    if args.models_command == "list":
        defaults = set(models.DEFAULTS.values())
        out(f"{'id':<24} {'task':<10} {'class':<6} {'commercial':<10} {'state':<10} licence")
        for spec in models.REGISTRY.values():
            if spec.files:
                state = "cached" if models.is_cached(spec.id) else "-"
            else:
                state = "external"
            tag = " (default)" if spec.id in defaults else f" [perceptos[{spec.extra}]]" if spec.extra else ""
            out(
                f"{spec.id:<24} {spec.task:<10} {spec.licence_class.value:<6} "
                f"{'yes' if spec.commercial_safe else 'NO':<10} {state:<10} {spec.licence}{tag}"
            )
        out(f"cache dir: {models.cache_dir()}")
    elif args.models_command == "pull":
        return _pull_models(args, out)
    elif args.models_command == "path":
        out(str(models.model_path(args.name)))
    else:
        ok = True
        for spec in models.REGISTRY.values():
            if not spec.files:
                continue
            if not models.is_cached(spec.id):
                out(f"{spec.id}: not cached")
                continue
            good = models.verify(spec.id)
            ok = ok and good
            out(f"{spec.id}: {'ok' if good else 'CHECKSUM MISMATCH'}")
        return 0 if ok else 1
    return 0


def _cmd_backends(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    client, plugins = _build_client(args)
    plugin_status = dict(plugins)
    rows: list[dict[str, Any]] = []
    for name in client.registry.names():
        backend = client.registry.get(name)
        rows.append(
            {
                "name": name,
                "tasks": sorted(p.value for p in backend.supported_tasks),
                "origin": "plugin" if plugin_status.get(name) == "plugin" else "builtin",
                "loaded": backend.is_loaded(),
            }
        )
    failed = [{"name": n, "error": s} for n, s in plugins if s != "plugin"]
    if args.json:
        out(json.dumps({"backends": rows, "failed_plugins": failed}, indent=2))
        return 0
    for row in rows:
        out(f"{row['name']:<16} {row['origin']:<8} {', '.join(row['tasks'])}")
    for f in failed:
        out(f"{f['name']:<16} plugin   {f['error']}")
    return 0


def _serve_client(args: argparse.Namespace) -> Client:
    config = Config.from_yaml(args.config) if args.config else Config.default()
    validator = InMemoryApiKeyValidator()
    if args.keys_file:
        for key, spec in json.loads(Path(args.keys_file).read_text(encoding="utf-8")).items():
            validator.register_simple(
                key,
                principal_id=spec["principal_id"],
                tier=Tier.from_value(spec["tier"]),
                scopes=spec.get("scopes"),
            )
    elif env_key := getenv("API_KEY"):
        validator.register_simple(env_key, principal_id="env", tier=Tier.ENTERPRISE)
    else:
        raise PerceptosError("no API keys configured: pass --keys-file or set PERCEPTOS_API_KEY")
    update: dict[str, Any] = {"device": args.device}
    extra: dict[str, Any] = {}
    if args.redis_url:
        extra["quota_store"], extra["rate_limiter"] = redis_backends(url=args.redis_url)
    client = Client.build(
        config=config.model_copy(update=update),
        validator=validator,
        backends=_default_backends(args),
        **extra,
    )
    return client


def _serve_app(args: argparse.Namespace) -> Any:
    """Build the server app: keyless on an `Engine`, or with local keys on a `Client`.

    Keys are used when ``--keys-file`` or ``PERCEPTOS_API_KEY`` is given; otherwise the
    server is open (bind it to localhost or put it behind your own auth).
    """
    from perceptos.server import CreditCosts, create_app

    costs = CreditCosts.from_file(args.credits_file) if args.credits_file else None
    serving: dict[str, Any] = {
        "max_concurrency": getattr(args, "concurrency", None),
        "pipelines_dir": getattr(args, "pipelines_dir", None),
    }
    if args.keys_file or getenv("API_KEY"):
        return create_app(_serve_client(args), costs=costs, **serving)
    config = Config.from_yaml(args.config) if args.config else Config.default()
    config = config.model_copy(update={"device": args.device})
    if args.allow_urls:
        config = config.model_copy(update={"inputs": config.inputs.model_copy(update={"allow_urls": True})})
    engine = Engine(config=config, backends=_default_backends(args))
    if getattr(args, "warm_up", False):
        engine.warm_up()
    return create_app(engine, costs=costs, **serving)


def _cmd_serve(args: argparse.Namespace, out: Callable[[str], None], argv: Sequence[str]) -> int:
    try:
        import uvicorn
    except ImportError:
        raise PerceptosError("`perceptos serve` needs the server extra: pip install 'perceptos[server]'") from None
    from perceptos.server import serving_defaults

    # One process holds every model; split the CPUs between concurrent calls.
    if args.concurrency:
        os.environ["PERCEPTOS_MAX_CONCURRENCY"] = str(args.concurrency)
    settings = serving_defaults()
    os.environ.setdefault("PERCEPTOS_ORT_THREADS", str(settings["ort_threads"]))
    app = _serve_app(args)
    if not (args.keys_file or getenv("API_KEY")):
        out("no API keys configured: the server is open; bind it to localhost or put it behind your own auth")
    out(
        f"serving on http://{args.host}:{args.port} (one process, {settings['max_concurrency']} concurrent "
        f"calls, {os.environ['PERCEPTOS_ORT_THREADS']} ONNX Runtime threads each)"
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1)
    return 0


def _cmd_run(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    from perceptos.pipelines import Pipeline

    pipeline = Pipeline.from_file(args.pipeline, engine=_build_engine(args))
    result = pipeline.run(args.image, annotate=True if args.annotated else None)
    text = json.dumps(result.to_dict(), indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        out(f"wrote {args.out} ({result.model_calls} model calls, {result.credits} credits, "
            f"{result.latency_ms:.0f} ms)")
    else:
        out(text)
    if args.annotated and result.annotated is not None:
        result.annotated.save(args.annotated)
        out(f"wrote {args.annotated}")
    return 0


def _cmd_pipelines(args: argparse.Namespace, out: Callable[[str], None]) -> int:
    from perceptos.pipelines import Pipeline, PipelineLimits, load_spec, schema_text, validate_spec

    if args.pipelines_command == "schema":
        out(schema_text().rstrip("\n"))
        return 0
    spec = load_spec(Path(args.pipeline))
    if args.pipelines_command == "validate":
        validate_spec(spec, PipelineLimits.from_env())
        out(f"{args.pipeline}: valid ({len(spec.steps)} steps)")
        return 0
    out(json.dumps(Pipeline(spec).plan().to_dict(), indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the exit code: 0 ok, 1 error, 2 bad usage."""
    args = build_parser().parse_args(argv)
    try:
        if args.command in COMMANDS:
            return _cmd_image(args, print)
        if args.command == "models":
            return _cmd_models(args, print)
        if args.command == "backends":
            return _cmd_backends(args, print)
        if args.command == "run":
            return _cmd_run(args, print)
        if args.command == "pipelines":
            return _cmd_pipelines(args, print)
        return _cmd_serve(args, print, sys.argv[1:] if argv is None else argv)
    except PerceptosError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        for item in getattr(exc, "errors", None) or []:
            print(f"  {item['path']}: {item['message']}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
