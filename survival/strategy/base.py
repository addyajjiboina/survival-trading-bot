"""The strategy contract, plus helpers every strategy needs.

A strategy is any object with these three things:

    history_days: int
        How many daily bars it wants per instrument.

    signals(bars, instruments, skip, now) -> list[Signal]
        bars: {symbol: daily bars, oldest first}. The newest bar may still be forming; use completed() to drop it.
        Return entry signals, strongest first. Skip symbols in `skip` (already held, just exited, or blocked).
        Each Signal needs a protective stop: the survival instinct sizes the trade by its distance to the stop.

    exit_due(symbol, bars, direction, now) -> bool
        Should the open position in `symbol` (direction 1 long, -1 short) be closed at today's close?

    prepare(bars, instruments, now, entries) -> None   (optional)
        Called once a day with every instrument's bars, before exit_due and signals. `entries` maps each
        open position's symbol to the reason its entry signal gave. Use it when exits depend on another
        instrument (such as a data-only fear gauge) or on which rule opened the position.

The bot handles everything else: sizing, caps, stops, the cost of living, death. Strategies never place orders.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from survival.types import Bar, Instrument


@dataclass(frozen=True)
class Signal:
    symbol: str
    direction: int  # 1 long, -1 short
    strength: float  # bigger = more conviction; used to rank signals when room is limited
    stop: float  # protective stop price: below the price for longs, above for shorts
    reason: str
    scale: float = 1.0  # multiplies the risk this trade takes (e.g. 0.5 = half size); still capped by max_risk_pct


class Strategy(Protocol):
    history_days: int

    def signals(self, bars: dict[str, list[Bar]], instruments: list[Instrument], skip: set[str],
                now: datetime) -> list[Signal]: ...

    def exit_due(self, symbol: str, bars: list[Bar], direction: int, now: datetime) -> bool: ...


def completed(bars: list[Bar], now: datetime) -> list[Bar]:
    """Only bars whose period has ended. Deciding on an unfinished bar is look-ahead bias in a backtest."""
    cutoff = now.timestamp()
    return sorted((b for b in bars if b.start + b.seconds <= cutoff), key=lambda b: b.start)


def sma(values: list[float], n: int) -> float | None:
    return sum(values[-n:]) / n if n > 0 and len(values) >= n else None


def average_true_range(bars: list[Bar], n: int = 14) -> float | None:
    if len(bars) < n + 1:
        return None
    ranges = []
    for i in range(len(bars) - n, len(bars)):
        hi, lo, prev = bars[i].high, bars[i].low, bars[i - 1].close
        ranges.append(max(hi - lo, abs(hi - prev), abs(lo - prev)))
    return sum(ranges) / n


def rsi(closes: list[float], n: int = 14) -> float | None:
    """Wilder's relative strength index of the last close, 0 to 100; None without n + 1 closes."""
    if n <= 0 or len(closes) < n + 1:
        return None
    gains = [max(b - a, 0.0) for a, b in zip(closes, closes[1:])]
    losses = [max(a - b, 0.0) for a, b in zip(closes, closes[1:])]
    avg_gain, avg_loss = sum(gains[:n]) / n, sum(losses[:n]) / n
    for g, l in zip(gains[n:], losses[n:]):
        avg_gain = (avg_gain * (n - 1) + g) / n
        avg_loss = (avg_loss * (n - 1) + l) / n
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100 - 100 / (1 + avg_gain / avg_loss)
