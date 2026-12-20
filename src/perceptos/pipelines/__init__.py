"""Declarative pipelines: chain tasks, crops, filters, conditions and transforms in a spec.

    from perceptos.pipelines import Pipeline

    result = Pipeline.from_file("examples/pipelines/people-pose.yaml").run("street.jpg")
    print(result.to_dict()["steps"]["poses"]["crops"][0]["result"]["poses"])

See `perceptos.pipelines.spec` for the format and ``schema/pipeline.v1.json`` for its
JSON Schema.
"""

from __future__ import annotations

import re
from pathlib import Path

from perceptos.pipelines.runner import (
    Frame,
    Pipeline,
    PipelineResult,
    PipelineStepError,
    Plan,
    Region,
    StepRecord,
    evaluate,
    select,
)
from perceptos.pipelines.spec import (
    MEDIA,
    SCHEMA_PATH,
    STEP_TYPES,
    PipelineLimits,
    PipelineSpec,
    PipelineValidationError,
    StepType,
    json_schema,
    load_spec,
    register_step_type,
    schema_text,
    validate_spec,
)

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def find_named(name: str, folder: str | Path) -> Path:
    """The spec file for `name` in `folder` (``<name>.yaml``, ``.yml`` or ``.json``).

    Names are restricted to ``[a-z0-9_-]`` so a request cannot leave the folder.

    Raises:
        PipelineValidationError: for a bad name or when no such file exists.
    """
    if not _NAME.fullmatch(name):
        raise PipelineValidationError([{"path": "name", "message": "use lowercase letters, digits, '-' and '_'"}])
    base = Path(folder)
    for suffix in (".yaml", ".yml", ".json"):
        path = base / f"{name}{suffix}"
        if path.is_file():
            return path
    raise PipelineValidationError([{"path": "name", "message": f"no pipeline named {name!r}"}])


__all__ = [
    "MEDIA",
    "SCHEMA_PATH",
    "STEP_TYPES",
    "Frame",
    "Pipeline",
    "PipelineLimits",
    "PipelineResult",
    "PipelineSpec",
    "PipelineStepError",
    "PipelineValidationError",
    "Plan",
    "Region",
    "StepRecord",
    "StepType",
    "evaluate",
    "find_named",
    "json_schema",
    "load_spec",
    "register_step_type",
    "schema_text",
    "select",
    "validate_spec",
]
