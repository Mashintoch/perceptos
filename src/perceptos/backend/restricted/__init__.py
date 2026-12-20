"""Restricted models: opt-in extras that warn when loaded and are never served by Cloud.

* ``perceptos[ultralytics]``: :class:`~perceptos.backend.ultralytics_adapter.UltralyticsAdapter` (AGPL-3.0)
* ``perceptos[yunet]``: :class:`~perceptos.backend.face_adapter.YuNetFaceAdapter` (WIDER FACE, NC-ND data)
* ``perceptos[insightface]``: :class:`~perceptos.backend.restricted.insightface.InsightFaceAdapter`
* ``perceptos[deepface]``: :func:`~perceptos.backend.restricted.deepface.estimate_demographics`
  (age/gender estimates; not part of detect)
* ``perceptos[noncommercial]``: non-commercial weights such as ``depth-anything-v2-base``

``perceptos serve`` refuses all of them unless ``PERCEPTOS_ALLOW_NONCOMMERCIAL=1``.
"""
