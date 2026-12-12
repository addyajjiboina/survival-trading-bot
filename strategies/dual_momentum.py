"""Dual momentum: hold the markets that have risen most, but only while they are actually rising.

Relative momentum ranks the tradable markets by their return over the last `lookback_days`. Absolute momentum
then asks whether each winner beat cash (taken as a 0% return): a market that fell is not bought, however well it
ranks. So in a broad sell-off the strategy mostly sits in cash.

Entry, on completed daily bars:
- long the `top_n` best-ranked markets whose return is above `min_momentum`
- optionally (`allow_short`), short the `top_n` worst markets whose return is below -`min_momentum`, where the
  instrument can be shorted
- stop at `stop_atr` x the 14-day average true range from the close

Fallback (`fallback_scale` above 0): on days when no market is rising, hold the single best-ranked market at
`fallback_scale` x the normal size, so the bot keeps some exposure instead of sitting fully in cash. It is
sold once it drops below second place, or once some market is rising again and it isn't one of the leaders.
Setting `min_momentum` to -1 instead makes the strategy always hold the top `top_n`, rising or not.

Exit at the close when the market's momentum turns (a long's return falls to `min_momentum` or below, a short's
rises to -`min_momentum` or above) or it drops out of the best (or worst) `exit_rank` markets. Holding on until
`exit_rank`, a little wider than `top_n`, stops it trading back and forth around the cut-off.

Use it from a config:

    [strategy]
    name = "strategies/dual_momentum.py:DualMomentum"

    [strategy.params]
    lookback_days = 90
    top_n = 3
"""

from __future__ import annotations

import bisect
from datetime import datetime, timedelta

from survival.config import StrategyConfig
from survival.strategy.base import Signal, average_true_range, completed
from survival.types import Bar, Instrument


def momentum(bars: list[Bar], now: datetime, lookback_days: int) -> float | None:
    """Return from the last close on or before `lookback_days` ago to the latest completed close."""
    done = completed(bars, now)
    if not done:
        return None
    cutoff = (now - timedelta(days=lookback_days)).timestamp()
    starts = [b.start for b in done]
    i = bisect.bisect_right(starts, cutoff) - 1
    if i < 0 or done[i].close <= 0:
        return None
    return done[-1].close / done[i].close - 1


class DualMomentum:
    """Relative plus absolute momentum across the tradable markets."""

    def __init__(self, cfg: StrategyConfig) -> None:
        p = cfg.params
        self.lookback_days = int(p.get("lookback_days", 90))
        self.top_n = int(p.get("top_n", 3))
        self.exit_rank = int(p.get("exit_rank", self.top_n + 2))
        self.min_momentum = float(p.get("min_momentum", 0.0))
        self.allow_short = bool(p.get("allow_short", False))
        self.stop_atr = float(p.get("stop_atr", 3.0))
        self.fallback_scale = float(p.get("fallback_scale", 0.0))  # 0 = off
        if self.top_n < 1 or self.exit_rank < self.top_n or self.lookback_days < 5:
            raise ValueError(
                "strategy.params: need top_n >= 1, exit_rank >= top_n and lookback_days >= 5"
            )
        self.history_days = int(self.lookback_days * 1.1) + 60
        self._mom: dict[str, float] = {}
        self._rank_up: dict[str, int] = {}
        self._rank_down: dict[str, int] = {}
        self._any_rising = False

    def prepare(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        now: datetime,
        entries: dict[str, str] | None = None,
    ) -> None:
        """Rank today's tradable markets by momentum, best first and worst first."""
        mom = {}
        for inst in instruments:
            if inst.tradable and inst.symbol in bars:
                m = momentum(bars[inst.symbol], now, self.lookback_days)
                if m is not None:
                    mom[inst.symbol] = m
        best = sorted(mom, key=mom.__getitem__, reverse=True)
        self._mom = mom
        self._rank_up = {s: i + 1 for i, s in enumerate(best)}
        self._rank_down = {s: i + 1 for i, s in enumerate(reversed(best))}
        self._any_rising = any(m > self.min_momentum for m in mom.values())

    def signals(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        skip: set[str],
        now: datetime,
    ) -> list[Signal]:
        """Longs for the top-ranked rising markets, and shorts for the worst falling ones if allowed."""
        if not self._mom:
            self.prepare(bars, instruments, now)
        out = []
        for inst in instruments:
            s = inst.symbol
            if not inst.tradable or s in skip or s not in self._mom:
                continue
            m = self._mom[s]
            scale = 1.0
            if self._rank_up[s] <= self.top_n and m > self.min_momentum:
                direction = 1
            elif (
                self.fallback_scale > 0
                and not self._any_rising
                and self._rank_up[s] == 1
            ):
                direction, scale = 1, self.fallback_scale
            elif (
                self.allow_short
                and inst.shortable
                and self._rank_down[s] <= self.top_n
                and m < -self.min_momentum
            ):
                direction = -1
            else:
                continue
            done = completed(bars[s], now)
            atr = average_true_range(done, 14)
            if not atr:
                continue
            stop = done[-1].close - direction * self.stop_atr * atr
            word = "rose" if m > 0 else "fell"
            reason = f"momentum: {word} {abs(m):.0%} in {self.lookback_days} days"
            if scale != 1.0:
                reason += f" (fallback: least-bad market, size x{scale:g})"
            out.append(Signal(s, direction, abs(m), stop, reason, scale=scale))
        return sorted(out, key=lambda x: x.strength, reverse=True)

    def exit_due(
        self, symbol: str, bars: list[Bar], direction: int, now: datetime
    ) -> bool:
        """Close once momentum turns or the market drops out of the leaders (or laggards, for shorts)."""
        m = self._mom.get(symbol)
        if m is None:
            return False
        if direction > 0:
            if m <= self.min_momentum:
                # A fallback holding may stay while nothing is rising and it is still near the top.
                fallback_ok = (
                    self.fallback_scale > 0
                    and not self._any_rising
                    and self._rank_up[symbol] <= 2
                )
                return not fallback_ok
            return self._rank_up[symbol] > self.exit_rank
        return m >= -self.min_momentum or self._rank_down[symbol] > self.exit_rank
