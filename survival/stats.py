"""Performance statistics on a daily net worth series: returns, volatility, Sharpe ratio, max drawdown.

The bot steps once per calendar day (crypto trades every day), so annualising uses 365 periods.
Net worth already has the cost of living taken out, so these numbers are after living costs.
The risk-free rate is taken as zero.
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Sequence

PERIODS_PER_YEAR = 365


def daily_returns(values: Sequence[float]) -> list[float]:
    """Simple returns between consecutive values, skipping any step that starts at or below zero.

    Args:
        values: Net worth at the end of each day, oldest first.

    Returns:
        One return per consecutive pair.
    """
    return [b / a - 1 for a, b in itertools.pairwise(values) if a > 0]


def volatility(
    returns: Sequence[float], periods: int = PERIODS_PER_YEAR
) -> float | None:
    """Annualised standard deviation of returns, or None with fewer than two returns."""
    if len(returns) < 2:
        return None
    return statistics.stdev(returns) * math.sqrt(periods)


def sharpe(returns: Sequence[float], periods: int = PERIODS_PER_YEAR) -> float | None:
    """Annualised Sharpe ratio (mean over standard deviation, risk-free rate zero).

    Returns None with fewer than two returns or when returns never vary.
    """
    if len(returns) < 2:
        return None
    sd = statistics.stdev(returns)
    if sd == 0:
        return None
    return statistics.fmean(returns) / sd * math.sqrt(periods)


def max_drawdown(values: Sequence[float], start: float | None = None) -> float:
    """Largest fall from a running peak, as a fraction of that peak (0.25 = 25%).

    Args:
        values: Net worth over time, oldest first.
        start: Optional starting value that counts as the first peak.
    """
    peak = start if start is not None else (values[0] if values else 0.0)
    worst = 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, (peak - v) / peak)
    return worst
