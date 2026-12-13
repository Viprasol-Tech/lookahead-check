"""lookahead-check: find look-ahead bias in indicator and feature functions.

Part of lookahead-check by Viprasol Tech Private Limited (https://viprasol.com).
"""

from lookahead_check.core import (
    Leak,
    LookaheadCheckError,
    LookaheadError,
    Report,
    assert_no_lookahead,
    check,
    describe,
)

__version__ = "0.1.0"

__all__ = [
    "Leak",
    "LookaheadCheckError",
    "LookaheadError",
    "Report",
    "__version__",
    "assert_no_lookahead",
    "check",
    "describe",
]
