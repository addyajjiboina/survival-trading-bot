"""Volatility targeting: run any strategy, but size its trades down when the whole market is stressed.

The bot already sizes each trade by its own volatility (a fixed risk with a stop set from the average true
range). This adds a market-wide layer on top: when the market is far more volatile than usual, every new trade
takes less risk, and when it is calm, trades go back to full size.

Market stress:
- crypto: BTC's 30-day realised volatility against its median over the past year
- everything else: the VIX against its median over the past year
Scale = median / today, kept between `vt_min` and `vt_max`. So a VIX at twice its usual level halves the size.

Use it from a config, naming the strategy to wrap in `inner`:

    [strategy]
    name = "strategies/vol_target.py:VolTarget"

    [strategy.params]
    inner = "strategies/dual_momentum.py:DualMomentum"     # or "breakout", or any other strategy
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import statistics
from datetime import datetime

from survival.config import StrategyConfig
from survival.strategy import load_strategy
from survival.strategy.base import Signal, completed
from survival.types import Bar, Instrument


def realised_vols(closes: list[float], window: int = 30) -> list[float]:
    """Rolling standard deviations of daily log returns, one per day once `window` returns exist.

    Uses running sums, so it is linear in the number of closes (it runs every simulated day in a backtest).
    """
    rets = [math.log(b / a) for a, b in itertools.pairwise(closes) if a > 0 and b > 0]
    if window < 2 or len(rets) < window:
        return []
    total = sum(rets[:window])
    squares = sum(r * r for r in rets[:window])

    def sd() -> float:
        return math.sqrt(max((squares - total * total / window) / (window - 1), 0.0))

    out = [sd()]
    for i in range(window, len(rets)):
        total += rets[i] - rets[i - window]
        squares += rets[i] * rets[i] - rets[i - window] * rets[i - window]
        out.append(sd())
    return out


def stress_scale(series: list[float], lookback: int, low: float, high: float) -> float:
    """Median of the last `lookback` values over the latest one, clamped to [low, high]; 1.0 without data."""
    window = series[-lookback:]
    if len(window) < 20 or window[-1] <= 0:
        return 1.0
    return min(max(statistics.median(window) / window[-1], low), high)


class VolTarget:
    """Wraps another strategy and scales each of its trades by market-wide stress."""

    def __init__(self, cfg: StrategyConfig) -> None:
        p = cfg.params
        inner = str(p.get("inner", "breakout"))
        if "VolTarget" in inner:
            raise ValueError("strategy.params.inner must name a different strategy")
        self.inner = load_strategy(dataclasses.replace(cfg, name=inner))
        self.vix_symbol = str(p.get("vix_symbol", "VIX"))
        self.crypto_ref = str(p.get("vt_crypto_ref", "BTC-USD"))
        self.lookback = int(p.get("vt_lookback", 252))
        self.low = float(p.get("vt_min", 0.25))
        self.high = float(p.get("vt_max", 1.0))
        if not 0 < self.low <= self.high:
            raise ValueError("strategy.params: need 0 < vt_min <= vt_max")
        self.history_days = max(self.inner.history_days, int(self.lookback * 1.5) + 60)
        self._scale_crypto = 1.0
        self._scale_other = 1.0
        self._crypto: set[str] = set()

    def prepare(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        now: datetime,
        entries: dict[str, str] | None = None,
    ) -> None:
        """Measure today's market stress, then let the wrapped strategy prepare."""
        vix = [b.close for b in completed(bars.get(self.vix_symbol, []), now)]
        btc = [b.close for b in completed(bars.get(self.crypto_ref, []), now)]
        self._scale_other = stress_scale(vix, self.lookback, self.low, self.high)
        self._scale_crypto = stress_scale(realised_vols(btc), 365, self.low, self.high)
        self._crypto = {i.symbol for i in instruments if i.asset_class == "crypto"}
        prepare = getattr(self.inner, "prepare", None)
        if prepare is not None:
            prepare(bars, instruments, now, entries or {})

    def signals(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        skip: set[str],
        now: datetime,
    ) -> list[Signal]:
        """The wrapped strategy's signals, each with its size scaled by market stress."""
        out = []
        for s in self.inner.signals(
            bars, [i for i in instruments if i.tradable], skip, now
        ):
            scale = (
                self._scale_crypto if s.symbol in self._crypto else self._scale_other
            )
            note = f" (size x{scale:.2f}, market stress)" if scale < 0.999 else ""
            out.append(
                dataclasses.replace(s, scale=s.scale * scale, reason=s.reason + note)
            )
        return out

    def exit_due(
        self, symbol: str, bars: list[Bar], direction: int, now: datetime
    ) -> bool:
        """Exits are the wrapped strategy's."""
        return self.inner.exit_due(symbol, bars, direction, now)
