# horasis is now perceptos

This is the final release of `horasis`. The project continues as
[perceptos](https://pypi.org/project/perceptos/) (PerceptOS Engine).

```bash
pip uninstall horasis
pip install perceptos
```

| horasis | perceptos |
|---|---|
| `import horasis` | `import perceptos` |
| `horasis …` command | `perceptos …` |
| `HORASIS_*` environment variables | `PERCEPTOS_*` |
| `HorasisError` | `PerceptosError` |

Installing `horasis` 2.0.0 installs perceptos. `import horasis` and the `horasis` command
still work, but they warn. `HORASIS_*` variables are copied to `PERCEPTOS_*`.

**Default models changed.** perceptos runs on ONNX Runtime and MediaPipe with different default
models, so results differ from horasis 1.x. To keep the old behaviour, pin `horasis<2`.

Source and changelog: https://github.com/Mashintoch/perceptos
