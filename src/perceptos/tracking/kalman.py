"""Constant-velocity Kalman filter for one bounding box."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from perceptos.foundation.schemas import BoundingBox

if TYPE_CHECKING:
    import numpy.typing as npt

    Array: TypeAlias = npt.NDArray[np.float64]
else:
    Array = Any

#: The noise weights are per step of 1/30 s, so a time difference is converted to steps.
STEPS_PER_SECOND = 30.0
POSITION_WEIGHT = 1.0 / 20.0
VELOCITY_WEIGHT = 1.0 / 160.0
#: Smallest aspect ratio and height a prediction may reach.
MIN_SHAPE = 1e-3


def _measure(box: BoundingBox) -> Array:
    """``[cx, cy, a, h]`` of `box` (centre, aspect ratio w/h, height)."""
    width = box.x_max - box.x_min
    height = box.y_max - box.y_min
    return np.array(
        [box.x_min + width / 2.0, box.y_min + height / 2.0, width / height, height],
        dtype=np.float64,
    )


def _variance(height: float, weight: float, aspect_std: float) -> Array:
    """Squared noise for ``[cx, cy, a, h]``: `weight` of the height, and `aspect_std` for a."""
    std = weight * max(height, 1.0)
    return np.array([std * std, std * std, aspect_std * aspect_std, std * std], dtype=np.float64)


class KalmanBoxFilter:
    """Kalman filter on ``[cx, cy, a, h, vcx, vcy, va, vh]``.

    Velocities are per step of 1/30 s. All noise matrices are diagonal, so each of
    the four measured values is independent of the others: the 8x8 covariance is
    only ever a variance, a velocity variance and their covariance per value. The
    filter stores those and uses element-wise arithmetic only, which gives the
    same bits on every platform (matrix products through BLAS do not).

    Args:
        box: First observation. Its width and height must be positive.
    """

    def __init__(self, box: BoundingBox) -> None:
        self._pos = _measure(box)
        self._vel: Array = np.zeros(4, dtype=np.float64)
        height = float(self._pos[3])
        self._p_pos = _variance(height, 2.0 * POSITION_WEIGHT, 1e-2)
        self._p_cov: Array = np.zeros(4, dtype=np.float64)
        self._p_vel = _variance(height, 10.0 * VELOCITY_WEIGHT, 1e-5)

    @property
    def mean(self) -> Array:
        """The 8 state values."""
        return np.concatenate([self._pos, self._vel])

    @property
    def covariance(self) -> Array:
        """The full 8x8 state covariance."""
        return np.block(
            [
                [np.diag(self._p_pos), np.diag(self._p_cov)],
                [np.diag(self._p_cov), np.diag(self._p_vel)],
            ]
        )

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        """The current estimate as ``(x_min, y_min, x_max, y_max)``."""
        cx, cy, aspect, height = (float(v) for v in self._pos)
        half_w = aspect * height / 2.0
        half_h = height / 2.0
        return cx - half_w, cy - half_h, cx + half_w, cy + half_h

    def predict(self, dt: float = 1.0 / STEPS_PER_SECOND) -> None:
        """Advance the state by `dt` seconds."""
        n = dt * STEPS_PER_SECOND
        height = float(self._pos[3])
        q_pos = _variance(height, POSITION_WEIGHT, 1e-2)
        q_vel = _variance(height, VELOCITY_WEIGHT, 1e-5)
        self._pos = self._pos + n * self._vel
        self._pos[2:] = np.maximum(self._pos[2:], MIN_SHAPE)
        self._p_pos = self._p_pos + 2.0 * n * self._p_cov + n * n * self._p_vel + n * q_pos
        self._p_cov = self._p_cov + n * self._p_vel
        self._p_vel = self._p_vel + n * q_vel

    def update(self, box: BoundingBox) -> None:
        """Correct the state with an observed `box` of positive width and height."""
        innovation = _measure(box) - self._pos
        total = self._p_pos + self._measurement_noise()
        gain_pos = self._p_pos / total
        gain_vel = self._p_cov / total
        self._pos = self._pos + gain_pos * innovation
        self._vel = self._vel + gain_vel * innovation
        self._p_vel = self._p_vel - gain_vel * self._p_cov
        self._p_cov = self._p_cov - gain_pos * self._p_cov
        self._p_pos = self._p_pos - gain_pos * self._p_pos

    def project(self) -> tuple[Array, Array]:
        """The expected measurement ``[cx, cy, a, h]`` and its 4x4 covariance."""
        return self._pos.copy(), np.diag(self._p_pos + self._measurement_noise())

    def hold_shape(self) -> None:
        """Zero the aspect and height velocities, so an unseen box keeps its size."""
        self._vel[2:] = 0.0

    def _measurement_noise(self) -> Array:
        return _variance(float(self._pos[3]), POSITION_WEIGHT, 1e-1)

    def state_dict(self) -> dict[str, list[float]]:
        """The state as JSON-ready data."""
        return {
            "pos": self._pos.tolist(),
            "vel": self._vel.tolist(),
            "p_pos": self._p_pos.tolist(),
            "p_cov": self._p_cov.tolist(),
            "p_vel": self._p_vel.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict[str, list[float]]) -> KalmanBoxFilter:
        """Rebuild a filter from `state_dict`."""
        self = cls.__new__(cls)
        self._pos = np.array(state["pos"], dtype=np.float64)
        self._vel = np.array(state["vel"], dtype=np.float64)
        self._p_pos = np.array(state["p_pos"], dtype=np.float64)
        self._p_cov = np.array(state["p_cov"], dtype=np.float64)
        self._p_vel = np.array(state["p_vel"], dtype=np.float64)
        return self
