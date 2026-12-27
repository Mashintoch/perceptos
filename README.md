# PerceptOS

**A unified, open-source computer vision library for Python.**

[![PyPI](https://img.shields.io/pypi/v/perceptos)](https://pypi.org/project/perceptos/)
[![Python](https://img.shields.io/pypi/pyversions/perceptos)](https://pypi.org/project/perceptos/)
[![License](https://img.shields.io/pypi/l/perceptos)](https://github.com/Mashintoch/perceptos/blob/main/LICENSE)
[![CI](https://github.com/Mashintoch/perceptos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mashintoch/perceptos/actions/workflows/ci.yml)

PerceptOS is an open-source computer vision library that provides a unified Python interface for common visual perception tasks. It brings object detection, image classification, optical character recognition, face detection, content moderation, pose estimation, image segmentation and depth estimation into a single library. To use the same tasks without running models yourself, try [PerceptOS Cloud](https://perceptos.mashintoch.com), the hosted API.

PerceptOS runs its models on ONNX Runtime and MediaPipe. It does not need PyTorch.

You can use it from Python, from the command line, or through an HTTP API.

## Features

- **One Python API:** Every task is a function with the same inputs and result format.
- **ONNX Runtime and MediaPipe:** No PyTorch dependency.
- **Eight vision tasks:** Detection, classification, OCR, face detection, moderation, pose estimation, segmentation and depth estimation.
- **HTTP API:** Serve inference through an HTTP interface using `perceptos serve`.
- **Command-line interface:** Run inference, manage models and inspect available commands directly from the terminal.
- **On-demand model downloads:** Models are downloaded when first needed rather than bundled with the Python package.
- **Model integrity checks:** Downloaded model files are verified using SHA-256 checksums.
- **Cross-platform:** Supports Linux, macOS and Windows.
- **Backend plugins:** Add your own backends through a Python entry point.

## Supported Tasks

PerceptOS currently provides eight computer vision tasks.

| Task | Description | Output |
|---|---|---|
| `detect` | Detects and localises objects in an image. | Labels, confidence scores and bounding boxes. |
| `classify` | Classifies images against predefined or user-provided labels. | Class labels and scores. |
| `ocr` | Extracts text from images. | Recognised text, regions and bounding boxes. |
| `faces` | Detects human faces without identifying individuals. | Face bounding boxes and optional keypoints. |
| `moderate` | Evaluates images for potentially unsafe content. | Content scores and moderation flags. |
| `pose` | Estimates human body poses. | 33 body keypoints per person. |
| `segment` | Identifies objects at pixel level. | Object masks represented as polygons. |
| `depth` | Estimates relative depth from an image. | Relative depth maps or depth statistics. |

Each task has its own Python function. All of them take the same kinds of input and return the same kind of result object.

## Installation

PerceptOS requires Python 3.11–3.14.

Install the core package using pip:

```bash
pip install perceptos
```

### System dependencies

On Linux, the face detection and pose estimation models require EGL, GLES and OpenGL system libraries.

These libraries may not be installed by default on minimal Linux distributions, servers or container images.

On Debian and Ubuntu, install them with:

```bash
sudo apt-get update
sudo apt-get install -y libegl1 libgles2 libgl1
```

### Optional dependencies

Additional functionality is available through optional installation extras.

| Extra | Description |
|---|---|
| `server` | Installs dependencies required to run the HTTP server. |
| `remote` | Provides `RemoteAdapter` for connecting to a remote PerceptOS server. |
| `video` | Adds video input support through OpenCV. |
| `viz` | Adds annotated visualisation output through OpenCV. |

Install the HTTP server:

```bash
pip install "perceptos[server]"
```

Install remote adapter support:

```bash
pip install "perceptos[remote]"
```

Install video and visualisation support:

```bash
pip install "perceptos[video,viz]"
```

## Quick Start

### 1. Download the default models

Model weights are distributed separately from the Python package. Download the default models before running inference:

```bash
perceptos models pull
```

Models are also downloaded automatically when first required by an inference task.

### 2. Run object detection

```python
import perceptos

result = perceptos.detect("photo.jpg", conf=0.4)

for detection in result.detections:
    print(
        detection.label,
        detection.confidence.value,
        detection.box,
    )

print(result.to_dict())
```

### 3. Run other vision tasks

The other tasks follow the same general interface:

```python
import perceptos

# Extract text from an image
text = perceptos.ocr("sign.jpg")
print(text.text)

# Detect faces
faces = perceptos.faces("group.jpg")
print(len(faces.faces))

# Estimate relative depth
depth = perceptos.depth("room.jpg", output="stats")
print(depth.stats)
```

Each function returns a structured result object that can be accessed through Python attributes or converted into a dictionary using `to_dict()`.

For detailed information about inputs, configuration options and result structures, see the [Usage Guide](https://github.com/Mashintoch/perceptos/blob/main/docs/usage.md).

## Video: tracking and counting

Install the `video` extra, then follow objects through a video and count them where they cross a line:

```python
from perceptos import Engine
from perceptos.foundation.frames import probe_video, sample_frames
from perceptos.tracking import ByteTracker, Line, LineCounter

engine = Engine()
info = probe_video("street.mp4")
tracker = ByteTracker()
counter = LineCounter([Line("door", (0.1, 0.5), (0.9, 0.5))])  # fractions of the frame size

for frame in sample_frames("street.mp4", fps=10):
    found = engine.detect(frame.bgr[..., ::-1], conf=0.1, classes=["person"])
    tracked = tracker.update(found.detections, frame.t)
    for event in counter.update(tracked, frame.t, (info.width, info.height)):
        print(event)

print(counter.summary())  # {"lines": [{"id": "door", "in": ..., "out": ...}]}
```

- **`ByteTracker`** gives each object a `track_id` that stays the same from frame to frame, including through short occlusions.
- **`LineCounter`** counts objects crossing a line, in each direction.
- **`ZoneCounter`** counts objects in an area and how long they stay.

Tracking runs on numpy alone. See [Tracking and Counting](https://github.com/Mashintoch/perceptos/blob/main/docs/tracking.md) for the settings and the exact algorithm.

## Command-Line Interface

PerceptOS includes a command-line interface for running inference and managing models without writing Python code.

### Object detection

```bash
perceptos detect photo.jpg --json
```

### Image classification

Provide the labels against which the image should be classified:

```bash
perceptos classify photo.jpg --options '{"labels": ["cat", "dog"]}'
```

### Model management

List available models:

```bash
perceptos models list
```

Download the default models:

```bash
perceptos models pull
```

Display available commands and options:

```bash
perceptos --help
```

## HTTP API

PerceptOS can also run as an HTTP service.

Install the server dependencies:

```bash
pip install "perceptos[server]"
```

Start the server:

```bash
perceptos serve
```

The HTTP API offers the same tasks as the Python API. Both return the same versioned JSON schema (`schema_version`), so `result.to_dict()` in Python matches the HTTP response body.

For server configuration, endpoints, request formats and response examples, see the [HTTP Server Documentation](https://github.com/Mashintoch/perceptos/blob/main/docs/server.md).

## PerceptOS Cloud

PerceptOS Cloud is a hosted version of these tasks, with API keys and a free tier of 1,000 credits a month. See the [PerceptOS Cloud documentation](https://perceptos.mashintoch.com/docs).

## Models

Each task has a default model, so you don't have to choose one to get started. Pass `model=` to use another model from the registry (see `perceptos models list`).

### Default models

| Task | Default model | Model licence |
|---|---|---|
| Detection | `rfdetr-nano` | Apache-2.0 |
| Classification | `siglip2-base-224` | Apache-2.0 |
| OCR | `ppocrv5-mobile` | Apache-2.0 |
| Face detection | `blazeface-full-range` | Apache-2.0 |
| Moderation | `marqo-nsfw-384` + `siglip2-base-224` | Apache-2.0 |
| Pose estimation | `mediapipe-pose-full` | Apache-2.0 |
| Segmentation | `rfdetr-seg-nano` | Apache-2.0 |
| Depth estimation | `depth-anything-v2-small` | Apache-2.0 |

### Model downloads

Model weights are not bundled with the PerceptOS package.

They are downloaded when first needed and cached locally.

Downloaded model files are verified against their expected SHA-256 checksums to detect corrupted or modified downloads.

### Model licensing

A model's weight licence does not necessarily establish that the model is suitable for every commercial application.

Some models have restrictions concerning commercial use, network deployment or their training data. Training-data licensing and provenance may also be unclear.

PerceptOS separates models with additional usage restrictions into optional extras.

Before deploying a model commercially, review the [Model Licences Documentation](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md) and the original model's licensing terms.

## Architecture

PerceptOS separates its public API, inference backends, model management and response handling.

At a high level, the library consists of:

- **Public API:** Provides consistent Python functions for the supported vision tasks.
- **Inference backends:** Execute models through ONNX Runtime or MediaPipe.
- **Model management:** Handles model availability, downloads, local caching and integrity verification.
- **Result handling:** Converts inference outputs into structured, versioned result objects.
- **HTTP interface:** Exposes the same inference capabilities through an HTTP server.
- **Backend plugins:** Allow additional inference implementations to be integrated through the plugin architecture.

For more information, see the [Backend Plugins Documentation](https://github.com/Mashintoch/perceptos/blob/main/docs/plugins.md).

## Pipelines

A pipeline is a YAML or JSON spec that runs several steps on one image. Run one from the command line:

```bash
perceptos run examples/pipelines/people-pose.yaml photo.jpg
```

See the [Pipelines Documentation](https://github.com/Mashintoch/perceptos/blob/main/docs/pipelines.md) for supported operations and examples.

## Documentation

Additional documentation is available for specific parts of the library:

| Document | Description |
|---|---|
| [Usage Guide](https://github.com/Mashintoch/perceptos/blob/main/docs/usage.md) | Tasks, inputs, configuration, response schemas, CLI and errors. |
| [Tracking and Counting](https://github.com/Mashintoch/perceptos/blob/main/docs/tracking.md) | Following objects through a video, counting at lines and in zones. |
| [Pipelines](https://github.com/Mashintoch/perceptos/blob/main/docs/pipelines.md) | Composing and executing vision pipelines. |
| [HTTP Server](https://github.com/Mashintoch/perceptos/blob/main/docs/server.md) | Running and configuring the HTTP API. |
| [Model Licences](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md) | Model licences and usage restrictions. |
| [Backend Plugins](https://github.com/Mashintoch/perceptos/blob/main/docs/plugins.md) | Extending PerceptOS with additional backends. |
| [Changelog](https://github.com/Mashintoch/perceptos/blob/main/CHANGELOG.md) | Release history and changes between versions. |

## Known Limitations

- **Model downloads:** Downloads do not currently resume. If a connection is interrupted, the file must be downloaded again.
- **Content moderation:** Moderation is in beta. Default thresholds have not been calibrated for every application or deployment environment.
- **Pose estimation:** Detection accuracy may decrease when people face away from the camera, appear at a distance or are partially occluded.
- **Pipelines:** Pipeline execution currently supports images only.

For additional details, see [Usage: Limits in Detail](https://github.com/Mashintoch/perceptos/blob/main/docs/usage.md#limits-in-detail).

## Migrating from Horasis

Horasis has been discontinued and replaced by PerceptOS. There is no compatibility package; to migrate:

```bash
pip uninstall horasis
pip install perceptos
```

Then, in your code and deployment:

- Replace `import horasis` with `import perceptos`, and `HorasisError` with `PerceptosError`.
- Use the `perceptos` command instead of `horasis`.
- Rename `HORASIS_*` environment variables to `PERCEPTOS_*`.

Default models changed in 1.0.0, so results differ from horasis 1.x. See the [Changelog](https://github.com/Mashintoch/perceptos/blob/main/CHANGELOG.md).

## Contributing

Contributions, bug reports and suggestions are welcome.

If you encounter a problem, have an idea for an improvement or want to contribute a new feature:

1. Check the existing [GitHub Issues](https://github.com/Mashintoch/perceptos/issues) to see whether the issue has already been reported.
2. Open an issue to discuss bugs, questions or proposed changes.
3. Read the [Contributing Guide](https://github.com/Mashintoch/perceptos/blob/main/CONTRIBUTING.md) before submitting a pull request.

Pull requests are welcome. Please include relevant tests and documentation updates when introducing new functionality or changing existing behaviour.

## License

PerceptOS is released under the [Apache License 2.0](https://github.com/Mashintoch/perceptos/blob/main/LICENSE).

Copyright © 2026 Paul Chibueze and the PerceptOS contributors.

See [LICENSE](https://github.com/Mashintoch/perceptos/blob/main/LICENSE) and [NOTICE](https://github.com/Mashintoch/perceptos/blob/main/NOTICE) for additional information.

**Note:** The PerceptOS software licence does not automatically apply to third-party model weights. Individual models are subject to their respective licensing terms.