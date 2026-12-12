"""Fear rebound: buy markets that panic has pushed too far, and sell once the fear fades.

The idea: when fear is extreme, people sell on emotion and prices overshoot below what they are worth. Once the
panic passes, prices tend to recover. This strategy tests that idea; it does not assume it.

Fear gauges (data-only instruments in the config, never traded):
- crypto: the Crypto Fear & Greed Index (0 = extreme fear, 100 = extreme greed)
- everything else: the VIX, the stock market's fear index

Entry (long only), on completed daily bars:
- the market's fear gauge is extreme: Fear & Greed at or below `fng_fear`, or the VIX in the top
  `vix_fear_pct` of its last `vix_lookback` trading days
- and the market itself is oversold: RSI(`rsi_days`) at or below `rsi_max`
- and, if `trend_filter_days` is set, its long-term trend is still up: the close is above its
  `trend_filter_days`-day average. This avoids "catching a falling knife" in a market that keeps falling.
- stop at `stop_atr` x the 14-day average true range below the close

Exit at the close when any of these happens:
- the fear has faded: Fear & Greed at or above `fng_calm`, or the VIX back at or below its median
- the price is back at its `mean_days`-day average (only if `exit_on_mean` is true; false lets winners run)
- `max_hold` days have passed since the market was last oversold

FearPlusTrend, below, runs this alongside the built-in breakout: the breakout earns in trends, fear rebound in
panics, so the money isn't left idle between panics. Each position is closed by the rule that opened it.

Use it from a config:

    [strategy]
    name = "strategies/fear_rebound.py:FearRebound"     # or :FearPlusTrend for both strategies
"""

from __future__ import annotations

import statistics
from datetime import datetime

from survival.config import StrategyConfig
from survival.strategy.base import Signal, average_true_range, completed, rsi, sma
from survival.strategy.breakout import Breakout
from survival.types import Bar, Instrument


class FearRebound:
    """Contrarian strategy that buys extreme fear plus oversold prices."""

    def __init__(self, cfg: StrategyConfig) -> None:
        p = cfg.params
        self.vix_symbol = str(p.get("vix_symbol", "VIX"))
        self.fng_symbol = str(p.get("fng_symbol", "CRYPTO_FNG"))
        self.vix_lookback = int(p.get("vix_lookback", 252))
        self.vix_fear_pct = float(p.get("vix_fear_pct", 0.9))
        self.fng_fear = float(p.get("fng_fear", 20))
        self.fng_calm = float(p.get("fng_calm", 50))
        self.rsi_days = int(p.get("rsi_days", 14))
        self.rsi_max = float(p.get("rsi_max", 30))
        self.mean_days = int(p.get("mean_days", 20))
        self.max_hold = int(p.get("max_hold", 20))
        self.stop_atr = float(p.get("stop_atr", 3.0))
        self.exit_on_mean = bool(p.get("exit_on_mean", True))
        self.trend_filter_days = int(p.get("trend_filter_days", 0))  # 0 = off
        if (
            not 0 < self.vix_fear_pct < 1
            or not 0 <= self.fng_fear < self.fng_calm <= 100
        ):
            raise ValueError(
                "strategy.params: need 0 < vix_fear_pct < 1 and 0 <= fng_fear < fng_calm <= 100"
            )
        # Calendar days of bars to fetch: enough trading days for the VIX window, plus weekends and indicators.
        self.history_days = int(max(self.vix_lookback, self.trend_filter_days) * 1.5) + 60
        self._vix: list[float] = []
        self._fng: list[float] = []
        self._crypto: set[str] = set()

    def prepare(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        now: datetime,
        entries: dict[str, str] | None = None,
    ) -> None:
        """Read today's fear gauges, from completed bars only."""
        self._vix = [b.close for b in completed(bars.get(self.vix_symbol, []), now)]
        self._fng = [b.close for b in completed(bars.get(self.fng_symbol, []), now)]
        self._crypto = {i.symbol for i in instruments if i.asset_class == "crypto"}

    def _fear(self, symbol: str) -> tuple[bool, float, str]:
        """(is fear extreme, how extreme from 0 to 1, a description) for the gauge that covers `symbol`."""
        if symbol in self._crypto:
            if not self._fng:
                return False, 0.0, "no Fear & Greed data"
            v = self._fng[-1]
            return (
                v <= self.fng_fear,
                max(0.0, (self.fng_fear - v) / max(self.fng_fear, 1)),
                f"Fear & Greed {v:.0f}",
            )
        window = self._vix[-self.vix_lookback :]
        if len(window) < 20:
            return False, 0.0, "not enough VIX data"
        v = window[-1]
        rank = sum(x < v for x in window) / len(
            window
        )  # share of the year the VIX was lower than today
        return (
            rank >= self.vix_fear_pct,
            rank,
            f"VIX {v:.1f} (higher than {rank:.0%} of the past year)",
        )

    def _calm(self, symbol: str) -> bool:
        """Has the fear faded for the gauge that covers `symbol`?"""
        if symbol in self._crypto:
            return bool(self._fng) and self._fng[-1] >= self.fng_calm
        window = self._vix[-self.vix_lookback :]
        return len(window) >= 20 and window[-1] <= statistics.median(window)

    def signals(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        skip: set[str],
        now: datetime,
    ) -> list[Signal]:
        """Buy signals where fear is extreme and the market is oversold, most extreme first."""
        out = []
        for inst in instruments:
            if not inst.tradable or inst.symbol in skip or inst.symbol not in bars:
                continue
            done = completed(bars[inst.symbol], now)
            closes = [b.close for b in done]
            r, atr = rsi(closes, self.rsi_days), average_true_range(done, 14)
            if r is None or not atr or r > self.rsi_max:
                continue
            if self.trend_filter_days:
                long_mean = sma(closes, self.trend_filter_days)
                if long_mean is None or closes[-1] <= long_mean:
                    continue  # long-term trend is down: don't catch a falling knife
            afraid, extremity, gauge = self._fear(inst.symbol)
            if not afraid:
                continue
            strength = extremity + (self.rsi_max - r) / self.rsi_max
            stop = closes[-1] - self.stop_atr * atr
            out.append(
                Signal(
                    inst.symbol, 1, strength, stop, f"panic buy: {gauge}, RSI {r:.0f}"
                )
            )
        return sorted(out, key=lambda s: s.strength, reverse=True)

    def _days_since_oversold(self, closes: list[float]) -> int:
        """Bars since RSI was last at or below `rsi_max` (a large number if not within max_hold)."""
        for back in range(self.max_hold + 1):
            r = rsi(closes[: len(closes) - back], self.rsi_days)
            if r is not None and r <= self.rsi_max:
                return back
        return self.max_hold + 1

    def exit_due(
        self, symbol: str, bars: list[Bar], direction: int, now: datetime
    ) -> bool:
        """Sell once fear fades, the price recovers to its average, or the panic is too long ago."""
        closes = [b.close for b in completed(bars, now)]
        if not closes:
            return False
        mean = sma(closes, self.mean_days)
        return (
            self._calm(symbol)
            or (self.exit_on_mean and mean is not None and closes[-1] >= mean)
            or self._days_since_oversold(closes) > self.max_hold
        )


FEAR_TAG = "[fear] "
TREND_TAG = "[trend] "


class FearPlusTrend:
    """Fear rebound plus the built-in breakout, sharing one bankroll.

    Fear signals go first (they are rarer), then breakout signals. Entry reasons are tagged [fear] or [trend],
    and each open position is closed by the strategy whose tag it carries (untagged ones count as trend).
    The breakout uses the [strategy] settings (entry_days, exit_days, trend_days, stop_atr, regime); the fear
    rebound uses [strategy.params].
    """

    def __init__(self, cfg: StrategyConfig) -> None:
        self.fear = FearRebound(cfg)
        self.trend = Breakout(cfg)
        self.history_days = max(self.fear.history_days, self.trend.history_days)
        self._entries: dict[str, str] = {}

    def prepare(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        now: datetime,
        entries: dict[str, str] | None = None,
    ) -> None:
        """Pass the gauges to the fear rebound and remember which rule opened each position."""
        self.fear.prepare(bars, instruments, now)
        self._entries = dict(entries or {})

    def signals(
        self,
        bars: dict[str, list[Bar]],
        instruments: list[Instrument],
        skip: set[str],
        now: datetime,
    ) -> list[Signal]:
        """Fear rebound signals first, then breakout signals for the remaining tradable markets."""
        tradable = [i for i in instruments if i.tradable]
        fear = [
            Signal(s.symbol, s.direction, s.strength, s.stop, FEAR_TAG + s.reason)
            for s in self.fear.signals(bars, tradable, skip, now)
        ]
        taken = skip | {s.symbol for s in fear}
        trend = [
            Signal(s.symbol, s.direction, s.strength, s.stop, TREND_TAG + s.reason)
            for s in self.trend.signals(bars, tradable, taken, now)
        ]
        return fear + trend

    def exit_due(
        self, symbol: str, bars: list[Bar], direction: int, now: datetime
    ) -> bool:
        """Ask the strategy that opened the position."""
        if self._entries.get(symbol, "").startswith(FEAR_TAG):
            return self.fear.exit_due(symbol, bars, direction, now)
        return self.trend.exit_due(symbol, bars, direction, now)
