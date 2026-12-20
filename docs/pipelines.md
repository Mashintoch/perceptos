# Pipelines

A pipeline chains tasks in a YAML or JSON spec: run a step on the whole image or on the
crops of an earlier step's detections, filter regions, run steps only when a condition
holds, blur or redact regions, and choose what to return.

```yaml
# examples/pipelines/plate-blur.yaml
version: 1
name: plate-blur
steps:
  - id: vehicles
    task: detect
    options: {classes: [car, truck, bus, motorcycle], conf: 0.4}
  - id: text
    task: ocr
    crops: {from: vehicles, filter: {min_area: 2500, top_k: 12}, padding: 0.05}
  - id: blurred
    transform: blur
    targets: [{from: text, padding: 0.15}]
output:
  steps: [vehicles, text, blurred]
  annotated: {image: blurred, draw: [vehicles]}
```

```bash
perceptos run examples/pipelines/plate-blur.yaml street.jpg --out result.json --annotated out.png
perceptos pipelines validate my.yaml       # every error, with its path
perceptos pipelines plan my.yaml           # worst-case model calls and credits
perceptos pipelines schema                 # the JSON Schema
```

```python
from perceptos import Pipeline

result = Pipeline.from_file("examples/pipelines/people-pose.yaml").run("street.jpg")
result.to_dict()["steps"]["poses"]["crops"][0]["result"]["poses"]
result.annotated            # a PIL image, when the spec asks for one
```

## Spec reference

| Part | |
|---|---|
| `input.media` | `image` (default), `video`, `audio`, `document` or `text`. Each step type declares the media it accepts; the built-in ones take images. A new task type is one `register_step_type(...)` call and the spec format stays the same. Only image pipelines run today. |
| Task steps | `task`: `detect`, `segment`, `classify`, `ocr`, `faces`, `pose`, `moderate`, `depth`, with `options` (the same options as the task's endpoint) and an optional `model`. `image` picks the input or an earlier transform's output. |
| `crops` | `{from: <step>, filter: {...}, padding: 0.1}`: run the task once per region of an earlier step (detections, segments, faces, poses, OCR regions, or the crops of an earlier crop step). Results are in input pixels. |
| `filter` | `classes`, `min_score`, `min_area` (pixels), `top_k` (best by score, applied last). |
| `when` | `{flagged: {step, categories}}` (a moderate step flagged something), `{present: {step, classes, min_score, min_count}}`, and `all` / `any` / `not` around them. A false condition skips the step (`status: skipped`, `reason: condition_false`); steps that crop a skipped step are skipped too. |
| Transforms | `blur` (`radius`) and `redact` (`color`) on `targets: [{from, filter, padding}]`; `resize` (`max_side`, or `width`/`height`); `crop` (`options.box`, or the best target region, or all of them with `union: true`). They cost no credits. |
| `output` | `steps`: which steps to return (default: every task step). `annotated: true` or `{image, draw}`: an annotated image of the input or a transform's output, with the regions of the `draw` steps. An annotated image based on a transform that was skipped is not returned, never the unprocessed input. |
| `limits` | `max_steps` (16), `max_crops_per_step` (32), `max_model_calls` (64). Engine-wide values come from `PERCEPTOS_PIPELINE_MAX_STEPS`, `_MAX_CROPS_PER_STEP`, `_MAX_MODEL_CALLS`; a spec can only lower them. |

## Validation and budget

Validation has two layers: the JSON Schema
([`pipeline.v1.json`](../src/perceptos/pipelines/schema/pipeline.v1.json), generated from the
spec models) for the shape, then semantic checks (unique ids, references only to earlier
steps, media types, task options, limits). Every problem is reported at once, with its path
(`steps[2].crops.from: 'later' is not an earlier step`).

The call budget is spent in step order: a crop step that would exceed `max_model_calls`
runs on its first crops and says `truncated: true`; a step with nothing left is skipped
with reason `max_model_calls`. So the worst case is known before anything runs
(`Pipeline.plan()`), and it is what the server reserves.

Every model loads once and is shared by all steps and requests. The response is
`{schema_version, kind: "pipeline", pipeline, model_calls, credits, latency_ms, image,
steps: {<id>: {task|transform, status, reason?, model_calls, credits, latency_ms, result |
crops | image}}}`; a crop step has `crops: [{index, source: {label, score, box}, result}]`,
`crops_found` and `truncated`.

## Examples

Each runs on the bench photos: [`plate-blur`](../examples/pipelines/plate-blur.yaml)
(vehicles, text regions, blur), [`people-pose`](../examples/pipelines/people-pose.yaml),
[`store-shelf`](../examples/pipelines/store-shelf.yaml) (detect, then classify each crop
with custom labels) and [`safe-upload`](../examples/pipelines/safe-upload.yaml) (moderate,
then blur faces only if nothing was flagged).
