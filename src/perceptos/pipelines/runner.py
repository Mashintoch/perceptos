"""Run a validated pipeline spec on one input.

Coordinates: every box in a pipeline result is in the pixels of the pipeline *input*,
whatever image a step ran on (a crop, a resized or blurred copy). Each image carries
its mapping to the input (`Frame`), and results are mapped back as they come in.

Model calls go through one `Engine`, so each model is loaded once and shared by every
step (and, in the server, by every request). The call budget (``max_model_calls``) is
spent in step order: a crop step that would exceed it runs on the first crops only and
says ``truncated: true``; a step with no budget left is skipped with reason
``max_model_calls``. So the worst case is known before anything runs (`Pipeline.plan`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from perceptos.foundation.config import load_credit_costs
from perceptos.foundation.errors import PerceptosError, ValidationError
from perceptos.foundation.schemas import SCHEMA_VERSION, Image
from perceptos.pipelines.spec import (
    STEP_TYPES,
    Annotated,
    Condition,
    Filter,
    PipelineLimits,
    PipelineSpec,
    RegionSource,
    Step,
    load_spec,
    produces_regions,
    validate_spec,
)


class PipelineStepError(PerceptosError):
    """A step failed; nothing from the run is returned. ``step`` is its id, ``cause`` the error."""

    def __init__(self, step: str, cause: BaseException) -> None:
        self.step = step
        self.cause = cause
        detail = cause.message if isinstance(cause, PerceptosError) else f"{type(cause).__name__}: {cause}"
        super().__init__(f"pipeline step {step!r} failed: {detail}", context={"step": step})


# --------------------------------------------------------------------- data
@dataclass(frozen=True)
class Region:
    """A box in input pixels, with its label and score."""

    label: str
    score: float
    box: tuple[float, float, float, float]
    text: str | None = None

    @property
    def area(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    def padded(self, padding: float) -> Region:
        if not padding:
            return self
        x0, y0, x1, y1 = self.box
        dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
        return Region(self.label, self.score, (x0 - dx, y0 - dy, x1 + dx, y1 + dy), self.text)

    def to_dict(self) -> dict[str, Any]:
        x0, y0, x1, y1 = self.box
        out: dict[str, Any] = {
            "label": self.label, "score": round(self.score, 6),
            "box": {"x_min": round(x0, 2), "y_min": round(y0, 2), "x_max": round(x1, 2), "y_max": round(y1, 2)},
        }
        if self.text is not None:
            out["text"] = self.text
        return out


@dataclass(frozen=True)
class Frame:
    """An image and its mapping to the input: ``input = offset + pixel / scale``."""

    pil: Any
    ox: float = 0.0
    oy: float = 0.0
    sx: float = 1.0
    sy: float = 1.0

    def to_input(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + x / self.sx, self.oy + y / self.sy

    def from_input(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.ox) * self.sx, (y - self.oy) * self.sy

    def box_from_input(self, box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        """The box in this image's pixels, clipped to the image."""
        x0, y0 = self.from_input(box[0], box[1])
        x1, y1 = self.from_input(box[2], box[3])
        w, h = self.pil.size
        return (max(0, int(x0)), max(0, int(y0)), min(w, round(x1 + 0.4999)), min(h, round(y1 + 0.4999)))


@dataclass
class StepRecord:
    id: str
    kind: str
    name: str
    status: str = "ok"
    reason: str | None = None
    output: dict[str, Any] = field(default_factory=dict)
    regions: list[Region] = field(default_factory=list)
    flagged: set[str] = field(default_factory=set)
    frame: Frame | None = None
    model_calls: int = 0
    credits: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {self.kind: self.name, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        out.update({"model_calls": self.model_calls, "credits": self.credits, "latency_ms": round(self.latency_ms, 2)})
        out.update(self.output)
        return out


@dataclass(frozen=True)
class StepPlan:
    id: str
    task: str
    max_calls: int
    max_credits: int


@dataclass(frozen=True)
class Plan:
    """The worst case of a run: at most `model_calls` calls costing at most `credits`."""

    steps: tuple[StepPlan, ...]
    model_calls: int
    credits: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_calls": self.model_calls, "credits": self.credits,
            "steps": [{"id": s.id, "task": s.task, "max_calls": s.max_calls, "max_credits": s.max_credits}
                      for s in self.steps],
        }


@dataclass
class PipelineResult:
    """What a run returns. `to_dict` is the JSON response; `annotated` a PIL image or None."""

    name: str | None
    steps: dict[str, StepRecord]
    returned: list[str]
    model_calls: int
    credits: int
    latency_ms: float
    image_size: tuple[int, int] | None
    annotated: Any = None
    request_id: str | None = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self, *, annotated: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "kind": "pipeline",
            "pipeline": self.name,
            "model_calls": self.model_calls,
            "credits": self.credits,
            "latency_ms": round(self.latency_ms, 2),
            "created_at": self.created_at,
            "image": {"width": self.image_size[0], "height": self.image_size[1]} if self.image_size else None,
            "request_id": self.request_id,
            "steps": {sid: self.steps[sid].to_dict() for sid in self.returned},
        }
        if annotated and self.annotated is not None:
            buf = io.BytesIO()
            self.annotated.save(buf, format="PNG")
            out["annotated_image"] = {"format": "png", "data": base64.b64encode(buf.getvalue()).decode("ascii")}
        return out


# ----------------------------------------------------------------- pipeline
class Pipeline:
    """A validated pipeline bound to an engine.

    Args:
        spec: A `PipelineSpec`, a mapping, a `Path` to a spec file, or spec text.
        engine: The engine whose models run the steps (default: the shared `get_engine()`).
        limits: Engine-wide ceilings (default: `PipelineLimits.from_env()`).
        costs: Credits per engine task (default: the credits file).

    Raises:
        PipelineValidationError: if the spec is invalid.
    """

    def __init__(
        self,
        spec: PipelineSpec | str | Path | Mapping[str, Any],
        *,
        engine: Any = None,
        limits: PipelineLimits | None = None,
        costs: Mapping[str, int] | None = None,
    ) -> None:
        self.spec = spec if isinstance(spec, PipelineSpec) else load_spec(spec)
        self.limits = validate_spec(self.spec, limits or PipelineLimits.from_env())
        self._engine = engine
        self._costs = dict(costs) if costs is not None else load_credit_costs()

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> Pipeline:
        return cls(load_spec(Path(path)), **kwargs)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], **kwargs: Any) -> Pipeline:
        return cls(data, **kwargs)

    @property
    def name(self) -> str | None:
        return self.spec.name

    @property
    def engine(self) -> Any:
        if self._engine is None:
            from perceptos.api.engine import get_engine

            self._engine = get_engine()
        return self._engine

    def cost_for(self, task: str) -> int:
        return self._costs.get(task, self._costs.get("default", 1))

    # ----------------------------------------------------------------- plan
    def plan(self) -> Plan:
        """Worst case: every step runs, every crop step gets its maximum crops, in step order."""
        remaining = self.limits.max_model_calls
        steps = []
        for step in self.spec.steps:
            if step.task is None:
                continue
            want = 1
            if step.crops is not None:
                top_k = step.crops.filter.top_k if step.crops.filter and step.crops.filter.top_k else None
                want = min(top_k or self.limits.max_crops_per_step, self.limits.max_crops_per_step)
            calls = min(want, remaining)
            remaining -= calls
            task = _engine_task(step)
            steps.append(StepPlan(step.id, task, calls, calls * self.cost_for(task)))
        return Plan(tuple(steps), sum(s.max_calls for s in steps), sum(s.max_credits for s in steps))

    # ------------------------------------------------------------------ run
    def run(
        self,
        image: Any = None,
        *,
        image_url: str | None = None,
        image_base64: str | None = None,
        annotate: bool | None = None,
        on_call: Callable[[str, str], None] | None = None,
    ) -> PipelineResult:
        """Run on one input and return a `PipelineResult`.

        Args:
            image: The input (path, bytes, PIL image, array or `Image`).
            image_url / image_base64: Instead of `image`, as for the engine.
            annotate: Draw the annotated image (default: the spec's ``output.annotated``).
            on_call: Called as ``on_call(step_id, task)`` before each model call.

        Raises:
            PipelineValidationError: (at construction) for an invalid spec.
            ValidationError: for a bad input.
            PipelineStepError: when a step fails; nothing is returned.
        """
        if self.spec.input.media != "image":
            raise ValidationError(f"this engine runs image pipelines; {self.spec.input.media} input is not supported yet")
        engine = self.engine
        start = time.perf_counter()
        img = image if isinstance(image, Image) and image.pixels is not None else engine.load_image(
            image, image_url=image_url, image_base64=image_base64
        )
        from perceptos.foundation.imaging import load_rgb

        frames: dict[str, Frame] = {"input": Frame(load_rgb(img))}
        records: dict[str, StepRecord] = {}
        budget = [self.limits.max_model_calls]
        last_transform = "input"
        for step in self.spec.steps:
            kind = "task" if step.task else "transform"
            record = StepRecord(step.id, kind, step.task or step.transform or "")
            records[step.id] = record
            t0 = time.perf_counter()
            try:
                skip = self._skip_reason(step, records)
                if skip:
                    record.status, record.reason = "skipped", skip
                elif kind == "task":
                    self._run_task(step, record, frames[step.image], records, budget, on_call)
                else:
                    self._run_transform(step, record, frames[step.image], records)
                    if record.frame is not None:
                        frames[step.id] = record.frame
                        last_transform = step.id
            except PipelineStepError:
                raise
            except Exception as exc:
                raise PipelineStepError(step.id, exc) from exc
            record.latency_ms = (time.perf_counter() - t0) * 1000.0

        out = self.spec.output
        returned = out.steps if out.steps is not None else [s.id for s in self.spec.steps if s.task]
        want_annotated = bool(out.annotated) if annotate is None else annotate
        annotated = None
        if want_annotated:
            opts = out.annotated if isinstance(out.annotated, Annotated) else Annotated()
            base = opts.image or last_transform
            frame = frames.get(base)
            # An annotated image based on a skipped transform (a blur that did not run) is
            # not returned: never fall back to the unprocessed input.
            if frame is not None:
                draw = opts.draw if opts.draw is not None else [
                    sid for sid in returned if produces_regions(self.spec.step(sid))
                ]
                annotated = _annotate(frame, [(sid, records[sid].regions) for sid in draw if sid in records])
        width, height = frames["input"].pil.size
        return PipelineResult(
            name=self.spec.name,
            steps=records,
            returned=list(returned),
            model_calls=sum(r.model_calls for r in records.values()),
            credits=sum(r.credits for r in records.values()),
            latency_ms=(time.perf_counter() - start) * 1000.0,
            image_size=(int(width), int(height)),
            annotated=annotated,
        )

    # ----------------------------------------------------------- internals
    def _skip_reason(self, step: Step, records: Mapping[str, StepRecord]) -> str | None:
        refs = [step.image] if step.image != "input" else []
        if step.crops is not None:
            refs.append(step.crops.from_)
        for ref in refs:
            if records[ref].status != "ok":
                return f"source_skipped:{ref}"
        if step.when is not None and not evaluate(step.when, records):
            return "condition_false"
        return None

    def _call(
        self, step: Step, record: StepRecord, pil: Any, budget: list[int], on_call: Callable[[str, str], None] | None
    ) -> dict[str, Any]:
        task = _engine_task(step)
        budget[0] -= 1
        if on_call is not None:
            on_call(step.id, task)
        record.model_calls += 1
        record.credits += self.cost_for(task)
        width, height = pil.size
        result = self.engine.run(
            task, Image(source=f"<pipeline:{step.id}>", pixels=pil, width=width, height=height),
            model=step.model, **step.options,
        )
        data: dict[str, Any] = result.to_dict()
        return data

    def _run_task(
        self,
        step: Step,
        record: StepRecord,
        frame: Frame,
        records: Mapping[str, StepRecord],
        budget: list[int],
        on_call: Callable[[str, str], None] | None,
    ) -> None:
        stype = STEP_TYPES[record.name]
        if step.crops is None:
            if budget[0] <= 0:
                record.status, record.reason = "skipped", "max_model_calls"
                return
            data = self._call(step, record, frame.pil, budget, on_call)
            _map_result(data, frame)
            record.output["result"] = data
            record.regions = regions_of(data) if stype.regions else []
            record.flagged = flagged_of(data)
            return

        source = select(records[step.crops.from_].regions, step.crops)
        cap = min(len(source), self.limits.max_crops_per_step, max(0, budget[0]))
        record.output["truncated"] = cap < len(source)
        record.output["crops_found"] = len(source)
        crops = []
        for index, region in enumerate(source[:cap]):
            x0, y0, x1, y1 = frame.box_from_input(region.box)
            entry: dict[str, Any] = {"index": index, "source": region.to_dict()}
            if x1 - x0 < 4 or y1 - y0 < 4:
                entry["skipped"] = "too_small"
                crops.append(entry)
                continue
            sub = Frame(frame.pil.crop((x0, y0, x1, y1)), *frame.to_input(x0, y0), frame.sx, frame.sy)
            data = self._call(step, record, sub.pil, budget, on_call)
            _map_result(data, sub)
            entry["result"] = data
            crops.append(entry)
            record.flagged |= flagged_of(data)
            inner = regions_of(data) if stype.regions else []
            if inner:
                record.regions.extend(inner)
            elif not stype.regions:
                # Tasks without boxes yield the crop box: classify labels it with its top class.
                top = (data.get("entries") or [None])[0]
                if top is not None:
                    record.regions.append(Region(top["label"], top["confidence"]["value"], region.box))
                else:
                    record.regions.append(Region(region.label, region.score, region.box))
        record.output["crops"] = crops

    def _run_transform(self, step: Step, record: StepRecord, frame: Frame, records: Mapping[str, StepRecord]) -> None:
        from PIL import ImageDraw, ImageFilter

        name, opts = record.name, step.options
        targets: list[Region] = []
        for target in step.targets or []:
            if records[target.from_].status == "ok":
                targets.extend(select(records[target.from_].regions, target))
        pil = frame.pil
        if name in ("blur", "redact"):
            pil = pil.copy()
            draw = ImageDraw.Draw(pil)
            fill = _rgb(opts.get("color", [0, 0, 0]))
            done = 0
            for region in targets:
                x0, y0, x1, y1 = frame.box_from_input(region.box)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                if name == "redact":
                    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=fill)
                else:
                    radius = float(opts.get("radius") or max(6.0, 0.08 * min(x1 - x0, y1 - y0)))
                    patch = pil.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius))
                    pil.paste(patch, (x0, y0))
                done += 1
            record.frame = Frame(pil, frame.ox, frame.oy, frame.sx, frame.sy)
            record.output["regions"] = done
        elif name == "resize":
            w, h = pil.size
            if "max_side" in opts:
                s = opts["max_side"] / max(w, h)
                nw, nh = max(1, round(w * s)), max(1, round(h * s))
            else:
                nw = opts.get("width") or max(1, round(w * opts["height"] / h))
                nh = opts.get("height") or max(1, round(h * opts["width"] / w))
            from PIL import Image as PILImage

            pil = pil.resize((nw, nh), PILImage.Resampling.BILINEAR)
            record.frame = Frame(pil, frame.ox, frame.oy, frame.sx * nw / w, frame.sy * nh / h)
        elif name == "crop":
            if "box" in opts:
                box = tuple(float(v) for v in opts["box"])
            elif targets:
                chosen = targets if opts.get("union") else [max(targets, key=lambda r: r.score)]
                box = (min(r.box[0] for r in chosen), min(r.box[1] for r in chosen),
                       max(r.box[2] for r in chosen), max(r.box[3] for r in chosen))
            else:
                record.status, record.reason = "skipped", "no_regions"
                return
            x0, y0, x1, y1 = frame.box_from_input(box)  # type: ignore[arg-type]
            if x1 - x0 < 1 or y1 - y0 < 1:
                record.status, record.reason = "skipped", "empty_crop"
                return
            ox, oy = frame.to_input(x0, y0)
            record.frame = Frame(pil.crop((x0, y0, x1, y1)), ox, oy, frame.sx, frame.sy)
            record.output["box"] = Region("crop", 1.0, (ox, oy, *frame.to_input(x1, y1))).to_dict()["box"]
        assert record.frame is not None or record.status != "ok"
        if record.frame is not None:
            w, h = record.frame.pil.size
            record.output["image"] = {"width": w, "height": h}


# -------------------------------------------------------------- helpers
def _engine_task(step: Step) -> str:
    stype = STEP_TYPES[step.task or ""]
    return stype.engine_task or stype.name


def select(regions: Iterable[Region], source: RegionSource | Filter | None) -> list[Region]:
    """Apply a `RegionSource`'s filter and padding (or a bare `Filter`) to regions."""
    flt = source.filter if isinstance(source, RegionSource) else source
    padding = source.padding if isinstance(source, RegionSource) else 0.0
    out = list(regions)
    if flt is not None:
        if flt.classes is not None:
            wanted = {c.lower() for c in flt.classes}
            out = [r for r in out if r.label.lower() in wanted]
        if flt.min_score is not None:
            out = [r for r in out if r.score >= flt.min_score]
        if flt.min_area is not None:
            out = [r for r in out if r.area >= flt.min_area]
        out.sort(key=lambda r: -r.score)
        if flt.top_k is not None:
            out = out[: flt.top_k]
    return [r.padded(padding) for r in out]


def evaluate(cond: Condition, records: Mapping[str, StepRecord]) -> bool:
    """Evaluate a ``when`` condition against the steps run so far (skipped steps count as absent)."""
    if cond.flagged is not None:
        rec = records[cond.flagged.step]
        if rec.status != "ok":
            return False
        wanted = cond.flagged.categories
        return bool(rec.flagged) if wanted is None else bool(rec.flagged & set(wanted))
    if cond.present is not None:
        rec = records[cond.present.step]
        if rec.status != "ok":
            return False
        flt = Filter(classes=cond.present.classes, min_score=cond.present.min_score)
        return len(select(rec.regions, flt)) >= cond.present.min_count
    if cond.all is not None:
        return all(evaluate(c, records) for c in cond.all)
    if cond.any is not None:
        return any(evaluate(c, records) for c in cond.any)
    assert cond.not_ is not None
    return not evaluate(cond.not_, records)


_ITEM_FIELDS = ("detections", "segments", "faces", "poses", "regions")


def regions_of(data: Mapping[str, Any]) -> list[Region]:
    """Boxes of a result dict (already in input pixels)."""
    out = []
    for key in _ITEM_FIELDS:
        for item in data.get(key) or []:
            box = item.get("box")
            if box is None and item.get("polygon"):
                xs = [p["x"] for p in item["polygon"]]
                ys = [p["y"] for p in item["polygon"]]
                box = {"x_min": min(xs), "y_min": min(ys), "x_max": max(xs), "y_max": max(ys)}
            if box is None:
                continue
            text = item.get("text") if key == "regions" else None
            label = item.get("label") or ("text" if key == "regions" else key.rstrip("s"))
            score = float((item.get("confidence") or {}).get("value", 1.0))
            out.append(Region(str(label), score, (box["x_min"], box["y_min"], box["x_max"], box["y_max"]), text))
    return out


def flagged_of(data: Mapping[str, Any]) -> set[str]:
    return {lab["category"] for lab in data.get("labels") or [] if lab.get("flagged")}


def _map_result(data: Any, frame: Frame) -> None:
    """Map every box and point of a result dict from `frame` pixels to input pixels, in place."""
    if frame.ox == frame.oy == 0.0 and frame.sx == frame.sy == 1.0:
        return
    if isinstance(data, dict):
        if {"x_min", "y_min", "x_max", "y_max"} <= data.keys():
            data["x_min"], data["y_min"] = frame.to_input(data["x_min"], data["y_min"])
            data["x_max"], data["y_max"] = frame.to_input(data["x_max"], data["y_max"])
            return
        if {"x", "y"} <= data.keys() and all(isinstance(data[k], int | float) for k in ("x", "y")):
            data["x"], data["y"] = frame.to_input(data["x"], data["y"])
        for key, value in data.items():
            if key not in ("image", "depth", "stats"):
                _map_result(value, frame)
    elif isinstance(data, list):
        for value in data:
            _map_result(value, frame)


def _rgb(value: Any) -> tuple[int, int, int]:
    if isinstance(value, str):
        return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)
    r, g, b = value
    return int(r), int(g), int(b)


def _color(label: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(label.encode()).digest()
    return 64 + digest[0] % 192, 64 + digest[1] % 192, 64 + digest[2] % 192


def _annotate(frame: Frame, layers: list[tuple[str, list[Region]]]) -> Any:
    from PIL import ImageDraw

    pil = frame.pil.copy()
    draw = ImageDraw.Draw(pil)
    width = max(2, round(max(pil.size) / 400))
    for _step, regions in layers:
        for region in regions:
            x0, y0 = frame.from_input(region.box[0], region.box[1])
            x1, y1 = frame.from_input(region.box[2], region.box[3])
            color = _color(region.label)
            draw.rectangle((x0, y0, x1, y1), outline=color, width=width)
            caption = f"{region.text or region.label} {region.score:.2f}"
            tx, ty = x0, max(0.0, y0 - 12)
            draw.rectangle((tx, ty, tx + 6 * len(caption) + 4, ty + 12), fill=color)
            draw.text((tx + 2, ty), caption, fill=(0, 0, 0))
    return pil
