from __future__ import annotations

import math


def round_ms(seconds: float) -> float:
    """Round to milliseconds, halves up. Python's `round` would round halves to even."""
    return math.floor(seconds * 1000.0 + 0.5) / 1000.0
