"""Pipeline specs: the declarative format, its JSON Schema and its semantic checks.

A spec is YAML or JSON::

    version: 1
    name: people-pose
    input: {media: image}
    steps:
      - id: people
        task: detect
        options: {classes: [person], conf: 0.4}
      - id: poses
        task: pose
        crops: {from: people, filter: {min_score: 0.5, top_k: 8}, padding: 0.1}
    output:
      steps: [people, poses]
      annotated: {draw: [people]}

Validation has two layers. The shape (field names, types, ranges) is the JSON Schema in
``perceptos/pipelines/schema/pipeline.v1.json``, generated from the models below
(``perceptos pipelines schema`` prints it). `validate_spec` then checks what a schema
cannot: unique ids, references to earlier steps only, media types, task options and the
limits. Every problem is reported at once, with its path (``steps[2].crops.from``).

Step types live in `STEP_TYPES`, each with the media it accepts and what it produces, so
a new task (video, audio, document or text) is one `register_step_type` call; the spec
format does not change.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError

from perceptos.foundation.errors import ValidationError

SPEC_VERSION = 1
MEDIA = ("image", "video", "audio", "document", "text")
Media = Literal["image", "video", "audio", "document", "text"]
ID_PATTERN = r"^[a-z][a-z0-9_-]{0,47}$"
RESERVED_IDS = frozenset({"input"})


# ----------------------------------------------------------------- step types
@dataclass(frozen=True)
class StepType:
    """What a step type accepts and produces.

    Attributes:
        name: The value of ``task`` (model steps) or ``transform`` (transform steps).
        kind: ``task`` (calls a model and is metered) or ``transform`` (free).
        accepts: Media types the step can take as input.
        regions: True if its results have boxes that later steps can crop, blur or test.
        flags: True if its results carry moderation flags (for ``when: {flagged: ...}``).
        engine_task: The engine task it runs (``faces`` -> ``face``).
    """

    name: str
    kind: Literal["task", "transform"]
    accepts: frozenset[str]
    regions: bool = False
    flags: bool = False
    engine_task: str | None = None


STEP_TYPES: dict[str, StepType] = {}


def register_step_type(step_type: StepType) -> None:
    """Add (or replace) a step type; specs can use it at once."""
    STEP_TYPES[step_type.name] = step_type


_IMAGE = frozenset({"image"})
for _st in (
    StepType("detect", "task", _IMAGE, regions=True, engine_task="detect"),
    StepType("segment", "task", _IMAGE, regions=True, engine_task="segment"),
    StepType("classify", "task", _IMAGE, engine_task="classify"),
    StepType("ocr", "task", _IMAGE, regions=True, engine_task="ocr"),
    StepType("faces", "task", _IMAGE, regions=True, engine_task="face"),
    StepType("pose", "task", _IMAGE, regions=True, engine_task="pose"),
    StepType("moderate", "task", _IMAGE, flags=True, engine_task="moderate"),
    StepType("depth", "task", _IMAGE, engine_task="depth"),
    StepType("blur", "transform", _IMAGE),
    StepType("redact", "transform", _IMAGE),
    StepType("resize", "transform", _IMAGE),
    StepType("crop", "transform", _IMAGE),
):
    register_step_type(_st)


# ---------------------------------------------------------------------- models
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Filter(_Strict):
    """Which regions of a step to use. All given conditions must hold."""

    classes: list[str] | None = Field(default=None, description="Keep regions with one of these labels.")
    min_score: float | None = Field(default=None, ge=0, le=1, description="Keep regions scoring at least this.")
    min_area: float | None = Field(default=None, ge=0, description="Keep regions of at least this many pixels.")
    top_k: int | None = Field(default=None, ge=1, description="Then keep the best k by score.")


class RegionSource(_Strict):
    """Regions from an earlier step, filtered and padded."""

    from_: str = Field(alias="from", description="Id of an earlier step that produces regions.")
    filter: Filter | None = None
    padding: float = Field(default=0.0, ge=0, le=2, description="Grow each box by this fraction of its size.")


class FlaggedCondition(_Strict):
    step: str = Field(description="Id of an earlier moderate step.")
    categories: list[str] | None = Field(default=None, description="Any of these flagged; default: any category.")


class PresentCondition(_Strict):
    step: str = Field(description="Id of an earlier step that produces regions.")
    classes: list[str] | None = None
    min_score: float | None = Field(default=None, ge=0, le=1)
    min_count: int = Field(default=1, ge=1)


class Condition(_Strict):
    """Exactly one of: ``flagged``, ``present``, ``all``, ``any``, ``not``."""

    flagged: FlaggedCondition | None = None
    present: PresentCondition | None = None
    all: list[Condition] | None = None
    any: list[Condition] | None = None
    not_: Condition | None = Field(default=None, alias="not")


class Step(_Strict):
    """One step: a model task or an image transform."""

    id: str = Field(pattern=ID_PATTERN, description="Unique step id; later steps refer to it.")
    task: str | None = Field(default=None, description="A model task: " + ", ".join(
        n for n, t in STEP_TYPES.items() if t.kind == "task"))
    transform: str | None = Field(default=None, description="An image transform: " + ", ".join(
        n for n, t in STEP_TYPES.items() if t.kind == "transform"))
    image: str = Field(default="input", description='"input" or the id of an earlier transform step.')
    crops: RegionSource | None = Field(default=None, description="Run the task once per region of an earlier step.")
    targets: list[RegionSource] | None = Field(
        default=None, description="blur, redact, crop: the regions to act on.")
    when: Condition | None = Field(default=None, description="Run only if this holds; otherwise skipped.")
    model: str | None = Field(default=None, description="A registry model id for the task (default model if omitted).")
    options: dict[str, Any] = Field(default_factory=dict, description="Task or transform options.")


class Annotated(_Strict):
    image: str | None = Field(default=None, description='"input" or a transform step id; default: the last transform.')
    draw: list[str] | None = Field(default=None, description="Steps whose regions to draw; default: every output step.")


class Output(_Strict):
    steps: list[str] | None = Field(default=None, description="Steps to return; default: every task step.")
    annotated: bool | Annotated = Field(default=False, description="Also return an annotated image.")


class Limits(_Strict):
    """Lower the engine's limits for this pipeline (they cannot be raised here)."""

    max_steps: int | None = Field(default=None, ge=1)
    max_crops_per_step: int | None = Field(default=None, ge=1)
    max_model_calls: int | None = Field(default=None, ge=1)


class InputSpec(_Strict):
    media: Media = "image"


class PipelineSpec(_Strict):
    """A declarative pipeline (version 1)."""

    version: Literal[1] = 1
    name: str | None = Field(default=None, pattern=ID_PATTERN)
    description: str | None = None
    input: InputSpec = Field(default_factory=InputSpec)
    steps: list[Step] = Field(min_length=1)
    output: Output = Field(default_factory=Output)
    limits: Limits | None = None

    def step(self, step_id: str) -> Step:
        return next(s for s in self.steps if s.id == step_id)


def produces_regions(step: Step) -> bool:
    """Whether a step's results have boxes: region tasks, and every task run on crops
    (a classify crop step yields each crop box labelled with its top class)."""
    stype = STEP_TYPES.get(step.task or step.transform or "")
    return stype is not None and stype.kind == "task" and (stype.regions or step.crops is not None)


# ---------------------------------------------------------------- limits
@dataclass(frozen=True)
class PipelineLimits:
    """Engine-wide ceilings against fan-out. A spec's ``limits`` can only lower them."""

    max_steps: int = 16
    max_crops_per_step: int = 32
    max_model_calls: int = 64

    @classmethod
    def from_env(cls) -> PipelineLimits:
        """``PERCEPTOS_PIPELINE_MAX_STEPS`` / ``_MAX_CROPS_PER_STEP`` / ``_MAX_MODEL_CALLS``."""
        from perceptos.foundation.env import getenv

        values = {}
        for name in ("max_steps", "max_crops_per_step", "max_model_calls"):
            raw = getenv(f"PIPELINE_{name.upper()}")
            if raw:
                values[name] = max(1, int(raw))
        return cls(**values)

    def narrowed(self, spec_limits: Limits | None) -> PipelineLimits:
        if spec_limits is None:
            return self
        return PipelineLimits(
            **{
                name: min(getattr(self, name), getattr(spec_limits, name) or getattr(self, name))
                for name in ("max_steps", "max_crops_per_step", "max_model_calls")
            }
        )


# ------------------------------------------------------------------ errors
class PipelineValidationError(ValidationError):
    """The spec is malformed. ``errors`` lists ``{"path", "message"}`` for every problem."""

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = errors
        shown = "; ".join(f"{e['path']}: {e['message']}" for e in errors[:5])
        more = f" (and {len(errors) - 5} more)" if len(errors) > 5 else ""
        super().__init__(f"invalid pipeline: {shown}{more}")


# ------------------------------------------------------------ transforms
def _num(lo: float, hi: float) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, int | float) and not isinstance(v, bool) and lo <= v <= hi


def _color(v: Any) -> bool:
    if isinstance(v, str):
        return re.fullmatch(r"#[0-9a-fA-F]{6}", v) is not None
    return isinstance(v, list) and len(v) == 3 and all(isinstance(c, int) and 0 <= c <= 255 for c in v)


def _box(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 4 and all(_num(0, 1e6)(c) for c in v) and v[0] < v[2] and v[1] < v[3]


#: Options per transform: name -> (check, description).
TRANSFORM_OPTIONS: dict[str, dict[str, tuple[Callable[[Any], bool], str]]] = {
    "blur": {"radius": (_num(1, 200), "a number from 1 to 200 (default: 8% of each box's shorter side, at least 6)")},
    "redact": {"color": (_color, 'a "#rrggbb" string or [r, g, b] (default black)')},
    "resize": {
        "max_side": (lambda v: isinstance(v, int) and not isinstance(v, bool) and 16 <= v <= 8192, "an integer 16-8192"),
        "width": (lambda v: isinstance(v, int) and not isinstance(v, bool) and 16 <= v <= 8192, "an integer 16-8192"),
        "height": (lambda v: isinstance(v, int) and not isinstance(v, bool) and 16 <= v <= 8192, "an integer 16-8192"),
    },
    "crop": {
        "box": (_box, "[x_min, y_min, x_max, y_max] in input pixels"),
        "union": (lambda v: isinstance(v, bool), "true to crop to all target regions, false for the best one"),
    },
}


# ---------------------------------------------------------------- loading
def load_spec(source: str | Path | Mapping[str, Any]) -> PipelineSpec:
    """Parse a spec from a mapping, a `Path` to a YAML/JSON file, or YAML/JSON text, and check its shape.

    A ``str`` is always parsed as spec text, so a request can never make the engine read a file.

    Raises:
        PipelineValidationError: on any schema error (semantic checks are `validate_spec`).
    """
    if isinstance(source, Mapping):
        raw: Any = dict(source)
    else:
        text = source
        if isinstance(source, Path):  # a str is always spec text, never a path
            path = source
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise PipelineValidationError([{"path": "", "message": f"cannot read {path}: {exc}"}]) from exc
        try:
            raw = yaml.safe_load(str(text))
        except yaml.YAMLError as exc:
            raise PipelineValidationError([{"path": "", "message": f"not valid YAML or JSON: {exc}"}]) from exc
    if not isinstance(raw, dict):
        raise PipelineValidationError([{"path": "", "message": "a pipeline must be a mapping"}])
    try:
        return PipelineSpec.model_validate(raw)
    except PydanticValidationError as exc:
        raise PipelineValidationError([_pyd_error(e) for e in exc.errors()]) from None


def _pyd_error(err: Mapping[str, Any]) -> dict[str, str]:
    path = ""
    for part in err.get("loc", ()):
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
    message = str(err.get("msg", "invalid"))
    if err.get("type") == "extra_forbidden":
        message = "unknown field"
    return {"path": path or "<root>", "message": message}


# --------------------------------------------------------------- semantics
def validate_spec(spec: PipelineSpec, limits: PipelineLimits | None = None) -> PipelineLimits:
    """Check references, media types, options and limits; return the effective limits.

    Raises:
        PipelineValidationError: listing every problem found.
    """
    from perceptos.backend.default_backend import check_options

    effective = (limits or PipelineLimits()).narrowed(spec.limits)
    errors: list[dict[str, str]] = []

    def err(path: str, message: str) -> None:
        errors.append({"path": path, "message": message})

    if len(spec.steps) > effective.max_steps:
        err("steps", f"{len(spec.steps)} steps; the limit is {effective.max_steps}")
    seen: dict[str, StepType] = {}
    region_steps: set[str] = set()
    for i, step in enumerate(spec.steps):
        at = f"steps[{i}]"
        if step.id in RESERVED_IDS:
            err(f"{at}.id", f"{step.id!r} is reserved")
        if step.id in seen:
            err(f"{at}.id", f"duplicate id {step.id!r}")
        if (step.task is None) == (step.transform is None):
            err(at, "give exactly one of `task` or `transform`")
            continue
        name = step.task or step.transform or ""
        kind = "task" if step.task else "transform"
        stype = STEP_TYPES.get(name)
        if stype is None or stype.kind != kind:
            known = sorted(n for n, t in STEP_TYPES.items() if t.kind == kind)
            err(f"{at}.{kind}", f"unknown {kind} {name!r}; known: {', '.join(known)}")
            continue

        # media: the step's input is the pipeline input or an image made by a transform
        if step.image == "input":
            media = spec.input.media
        elif step.image in seen and seen[step.image].kind == "transform":
            media = "image"
        else:
            err(f"{at}.image", f"{step.image!r} is not \"input\" or an earlier transform step")
            media = None
        if media is not None and media not in stype.accepts:
            err(at, f"{name} accepts {', '.join(sorted(stype.accepts))}, not {media}")

        def region_ref(path: str, ref: str) -> None:
            if ref not in seen:
                err(path, f"{ref!r} is not an earlier step")
            elif ref not in region_steps:
                err(path, f"step {ref!r} ({seen[ref].name}) produces no regions")

        if step.crops is not None:
            if kind != "task":
                err(f"{at}.crops", "only task steps take `crops`; transforms use `targets`")
            region_ref(f"{at}.crops.from", step.crops.from_)
        if step.targets is not None:
            if name not in ("blur", "redact", "crop"):
                err(f"{at}.targets", "only blur, redact and crop take `targets`")
            for j, target in enumerate(step.targets):
                region_ref(f"{at}.targets[{j}].from", target.from_)
        elif name in ("blur", "redact"):
            err(f"{at}.targets", f"{name} needs `targets`")
        if step.model is not None and kind != "task":
            err(f"{at}.model", "only task steps take `model`")
        if step.when is not None:
            _check_condition(step.when, f"{at}.when", seen, region_steps, err)

        if kind == "task":
            options = dict(step.options)
            thresholds = options.pop("thresholds", None) if name == "moderate" else None
            try:
                check_options(stype.engine_task or name, options)
            except ValidationError as exc:
                err(f"{at}.options", exc.message)
            if thresholds is not None and not (
                isinstance(thresholds, dict) and all(_num(0, 1)(v) for v in thresholds.values())
            ):
                err(f"{at}.options.thresholds", "must map categories to numbers between 0 and 1")
        else:
            allowed = TRANSFORM_OPTIONS[name]
            for key, value in step.options.items():
                if key not in allowed:
                    err(f"{at}.options.{key}", f"unknown option for {name}; allowed: {', '.join(sorted(allowed))}")
                elif not allowed[key][0](value):
                    err(f"{at}.options.{key}", f"must be {allowed[key][1]}")
            if name == "resize" and not step.options:
                err(f"{at}.options", "resize needs max_side, or width and/or height")
            if name == "resize" and "max_side" in step.options and len(step.options) > 1:
                err(f"{at}.options", "give max_side, or width/height, not both")
            if name == "crop" and ("box" in step.options) == (step.targets is not None):
                err(at, "crop needs exactly one of options.box or targets")
        seen[step.id] = stype
        if produces_regions(step):
            region_steps.add(step.id)

    out = spec.output
    for j, ref in enumerate(out.steps or []):
        if ref not in seen:
            err(f"output.steps[{j}]", f"{ref!r} is not a step")
    if isinstance(out.annotated, Annotated):
        img = out.annotated.image
        if img is not None and img != "input" and (img not in seen or seen[img].kind != "transform"):
            err("output.annotated.image", f"{img!r} is not \"input\" or a transform step")
        for j, ref in enumerate(out.annotated.draw or []):
            if ref not in seen:
                err(f"output.annotated.draw[{j}]", f"{ref!r} is not a step")
            elif ref not in region_steps and seen[ref].kind == "task":
                err(f"output.annotated.draw[{j}]", f"step {ref!r} produces no regions to draw")
    if errors:
        raise PipelineValidationError(errors)
    return effective


def _check_condition(
    cond: Condition,
    path: str,
    seen: Mapping[str, StepType],
    region_steps: set[str],
    err: Callable[[str, str], None],
) -> None:
    given = [k for k in ("flagged", "present", "all", "any", "not_") if getattr(cond, k) is not None]
    if len(given) != 1:
        err(path, "give exactly one of flagged, present, all, any, not")
        return
    key = given[0]
    if key == "flagged":
        assert cond.flagged is not None
        ref = cond.flagged.step
        if ref not in seen:
            err(f"{path}.flagged.step", f"{ref!r} is not an earlier step")
        elif not seen[ref].flags:
            err(f"{path}.flagged.step", f"step {ref!r} ({seen[ref].name}) has no moderation flags")
    elif key == "present":
        assert cond.present is not None
        ref = cond.present.step
        if ref not in seen:
            err(f"{path}.present.step", f"{ref!r} is not an earlier step")
        elif ref not in region_steps:
            err(f"{path}.present.step", f"step {ref!r} ({seen[ref].name}) produces no regions")
    elif key == "not_":
        assert cond.not_ is not None
        _check_condition(cond.not_, f"{path}.not", seen, region_steps, err)
    else:
        items = getattr(cond, key) or []
        if not items:
            err(f"{path}.{key}", "needs at least one condition")
        for j, sub in enumerate(items):
            _check_condition(sub, f"{path}.{key}[{j}]", seen, region_steps, err)


# ----------------------------------------------------------------- schema
SCHEMA_PATH = Path(__file__).resolve().parent / "schema" / "pipeline.v1.json"
SCHEMA_ID = "https://perceptos.mashintoch.com/schemas/pipeline.v1.json"


def json_schema() -> dict[str, Any]:
    """The published JSON Schema of the spec format (shape only; see `validate_spec`)."""
    schema = PipelineSpec.model_json_schema(by_alias=True)
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "PerceptOS pipeline (version 1)",
        **schema,
    }
    defs = schema.get("$defs", {})
    task_names = sorted(n for n, t in STEP_TYPES.items() if t.kind == "task")
    transform_names = sorted(n for n, t in STEP_TYPES.items() if t.kind == "transform")
    step = defs.get("Step", {}).get("properties", {})
    if "task" in step:
        step["task"]["anyOf"] = [{"enum": task_names, "type": "string"}, {"type": "null"}]
    if "transform" in step:
        step["transform"]["anyOf"] = [{"enum": transform_names, "type": "string"}, {"type": "null"}]
    defs.get("Step", {}).setdefault("description", "One step: a model task or an image transform.")
    defs["Step"]["oneOf"] = [{"required": ["id", "task"]}, {"required": ["id", "transform"]}]
    return schema


def schema_text() -> str:
    return json.dumps(json_schema(), indent=2, sort_keys=True) + "\n"
