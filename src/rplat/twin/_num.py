"""The one number check every twin input goes through: scene values, references, tolerances, evidence, rates, counts.

A number is a Python ``int`` or ``float`` or a NumPy integer or floating scalar. A bool (Python's or NumPy's) is not
a number here, and neither is text: both are refused as given, before anything converts them to 1.0, 0.0 or a parsed
value. An integer beyond 2**53 is refused too: it has no exact float, so 2**53 and 2**53 + 1 would compare equal and a
real residual would vanish. A whole number (a count) is an ``int`` or a NumPy integer only.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

_BOOLS = (bool, np.bool_)
_NUMBERS = (int, float, np.integer, np.floating)
_WHOLE = (int, np.integer)
#: the largest integer magnitude every float represents exactly
MAX_EXACT_INT = 2 ** 53


def is_whole(x: Any) -> bool:
    return isinstance(x, _WHOLE) and not isinstance(x, _BOOLS) and -MAX_EXACT_INT <= int(x) <= MAX_EXACT_INT


def is_number(x: Any) -> bool:
    if isinstance(x, _BOOLS) or not isinstance(x, _NUMBERS):
        return False
    return is_whole(x) if isinstance(x, _WHOLE) else True


def finite(x: Any) -> float | None:
    """``x`` as a finite Python float, or None when it is not a number or not finite (an int too big for a float
    included)."""
    if not is_number(x):
        return None
    try:
        f = float(x)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def whole(x: Any) -> int | None:
    """``x`` as a Python int, or None when it is not a whole number."""
    return int(x) if is_whole(x) else None
