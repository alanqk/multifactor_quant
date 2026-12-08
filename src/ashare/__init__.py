"""A-share small-cap multi-factor strategy (independent of ``mf``).

Implements the V2 rule set dated 2026-12-03: monthly signal, 20-name equal-weight
book, dynamic IC weights, a full-position shadow account whose 60-day realised
volatility sets the live account's equity exposure.

Nothing here imports :mod:`mf`; the package reads its own inputs from
``data/ashare/`` and writes its own outputs to ``reports/ashare/``.  See
``docs/ashare/README.md`` for the data contract and where to download each file.
"""

from __future__ import annotations

__all__ = ["schema", "data", "universe", "fundamentals", "factors", "residual",
           "screen", "weights", "engine", "performance", "multimarket"]

__version__ = "0.1.0"
