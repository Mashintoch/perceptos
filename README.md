# perceptos

Open-source computer vision for Python on ONNX Runtime and MediaPipe, with no PyTorch.

[![PyPI](https://img.shields.io/pypi/v/perceptos)](https://pypi.org/project/perceptos/) [![Python](https://img.shields.io/pypi/pyversions/perceptos)](https://pypi.org/project/perceptos/) [![License](https://img.shields.io/pypi/l/perceptos)](https://github.com/Mashintoch/perceptos/blob/main/LICENSE) [![CI](https://github.com/Mashintoch/perceptos/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mashintoch/perceptos/actions/workflows/ci.yml)

perceptos (the PerceptOS Engine) runs eight vision tasks on images with one Python API.
The same API is available over HTTP with `perceptos serve`, and both return the same
versioned JSON. It runs on Linux, macOS and Windows.

| Task | What it returns |
|---|---|
| `detect` | Objects with labels, scores and boxes |
| `classify` | Zero-shot labels from a fixed list or your own |
| `ocr` | Text regions with boxes, as words or lines |
| `faces` | Face boxes and optional keypoints (no recognition) |
| `moderate` | Scores and flags for unsafe content (beta) |
| `pose` | 33 body keypoints per person |
| `segment` | Object outlines as polygons |
| `depth` | A relative depth map or depth statistics |

## Install

```bash
pip install perceptos
```

perceptos needs Python 3.11 to 3.14.

On Linux, the face and pose models need the system EGL, GLES and GL libraries
(`libegl1 libgles2 libgl1`). Servers and slim containers often lack them. On Debian or Ubuntu:

```bash
sudo apt-get install -y libegl1 libgles2 libgl1
```

Optional extras:

| Extra | Adds |
|---|---|
| `server` | The HTTP server (`perceptos serve`) |
| `remote` | `RemoteAdapter`, to call a remote server |
| `video`, `viz` | Video input and annotated output (OpenCV) |

Some models have licences that restrict commercial or network use. They are only available
through their own extras. See
[docs/MODEL_LICENCES.md](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md#restricted-extras).

## Quick start

Download the default models once:

```bash
perceptos models pull
```

Detect objects in an image:

```python
import perceptos

result = perceptos.detect("photo.jpg", conf=0.4)
for d in result.detections:
    print(d.label, d.confidence.value, d.box)
print(result.to_dict())
```

Other tasks work the same way:

```python
print(perceptos.ocr("sign.jpg").text)
print(len(perceptos.faces("group.jpg").faces))
print(perceptos.depth("room.jpg", output="stats").stats)
```

### Command line

```bash
perceptos detect photo.jpg --json
perceptos classify photo.jpg --options '{"labels": ["cat", "dog"]}'
perceptos models list
perceptos --help
```

## Models

| Task | Default model | Licence |
|---|---|---|
| detect | `rfdetr-nano` | Apache-2.0 |
| classify | `siglip2-base-224` | Apache-2.0 |
| ocr | `ppocrv5-mobile` | Apache-2.0 |
| faces | `blazeface-full-range` | Apache-2.0 |
| moderate | `marqo-nsfw-384` + `siglip2-base-224` | Apache-2.0 |
| pose | `mediapipe-pose-full` | Apache-2.0 |
| segment | `rfdetr-seg-nano` | Apache-2.0 |
| depth | `depth-anything-v2-small` | Apache-2.0 |

The weights licence is not the whole story: most models have research-only or undisclosed
training data. Read
[docs/MODEL_LICENCES.md](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md)
before commercial use.

Models are not part of the package. Each one downloads on first use and is checked against
its SHA-256.

## PerceptOS Cloud

PerceptOS Cloud runs this engine as a hosted API, so you do not have to run models yourself.
See [perceptos.mashintoch.com](https://perceptos.mashintoch.com).

## Migrating from horasis

perceptos was called horasis. Install `perceptos`, import `perceptos`, use the `perceptos`
command and rename `HORASIS_*` variables to `PERCEPTOS_*`. The default models changed, so
results differ from horasis 1.x. See the
[1.0.0 changelog](https://github.com/Mashintoch/perceptos/blob/main/CHANGELOG.md#100---2026-12-20).

## Documentation

- [Usage: tasks, inputs, response schema, CLI, errors](https://github.com/Mashintoch/perceptos/blob/main/docs/usage.md)
- [Pipelines](https://github.com/Mashintoch/perceptos/blob/main/docs/pipelines.md)
- [HTTP server](https://github.com/Mashintoch/perceptos/blob/main/docs/server.md)
- [Model licences](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md)
- [Backend plugins](https://github.com/Mashintoch/perceptos/blob/main/docs/plugins.md)
- [Changelog](https://github.com/Mashintoch/perceptos/blob/main/CHANGELOG.md)

## Known limitations

- Model downloads do not resume. A dropped connection starts the file again.
- Moderation is beta. Its default thresholds are not calibrated.
- Pose often misses people who face away, are far off or are partly hidden.
- Pipelines run on images only.
- Video URLs skip the URL safety checks. Accept them only from trusted callers.

Details are in
[docs/usage.md](https://github.com/Mashintoch/perceptos/blob/main/docs/usage.md#limits-in-detail).

## Contributing

Report bugs and ask questions in
[GitHub issues](https://github.com/Mashintoch/perceptos/issues). Pull requests are welcome.
See [CONTRIBUTING.md](https://github.com/Mashintoch/perceptos/blob/main/CONTRIBUTING.md).

## License

`Apache-2.0` © 2026 Paul Chibueze and the perceptos contributors. See
[LICENSE](https://github.com/Mashintoch/perceptos/blob/main/LICENSE) and
[NOTICE](https://github.com/Mashintoch/perceptos/blob/main/NOTICE). Model weights have their
own licences.
