"""Age and gender *estimates* with DeepFace (extra: ``perceptos[deepface]``).

Removed from detect, never served by the HTTP API, and never by PerceptOS Cloud.
The estimates have real error rates and are not facts about anyone;
do not use them as the basis for decisions about people. DeepFace's weights inherit
the terms of their training data, and the usual age data (IMDB-WIKI) is "for
academic research purpose only".
"""

from __future__ import annotations

from typing import Any

import numpy as np

from perceptos import models
from perceptos.foundation.errors import BackendUnavailableError
from perceptos.foundation.imaging import ImageInput, load_rgb, to_image

MODEL_ID = "deepface-demographics"


def _load() -> Any:
    try:
        from deepface import DeepFace
    except ImportError as exc:
        raise BackendUnavailableError(
            "demographic estimation needs deepface: pip install 'perceptos[deepface]'"
        ) from exc
    models.warn_if_restricted(MODEL_ID)
    return DeepFace


def estimate_demographics(image: ImageInput) -> list[dict[str, Any]]:
    """Return one ``{"box", "estimated_age", "estimated_gender", "gender_confidence"}`` per face."""
    deepface = _load()
    bgr = np.ascontiguousarray(np.asarray(load_rgb(to_image(image)))[:, :, ::-1])
    analysis = deepface.analyze(bgr, actions=["age", "gender"], enforce_detection=False, silent=True)
    out: list[dict[str, Any]] = []
    for entry in analysis or []:
        region = entry.get("region") or {}
        gender = entry.get("dominant_gender")
        scores = entry.get("gender") or {}
        out.append(
            {
                "box": {
                    "x_min": float(region.get("x", 0)),
                    "y_min": float(region.get("y", 0)),
                    "x_max": float(region.get("x", 0)) + float(region.get("w", 0)),
                    "y_max": float(region.get("y", 0)) + float(region.get("h", 0)),
                },
                "estimated_age": entry.get("age"),
                "estimated_gender": gender,
                "gender_confidence": float(scores[gender]) / 100.0 if gender in scores else None,
            }
        )
    return out
