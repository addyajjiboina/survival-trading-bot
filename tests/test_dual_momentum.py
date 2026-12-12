from datetime import UTC, datetime

import pytest

from survival.config import StrategyConfig
from survival.strategy import load_strategy
from survival.types import Bar, Instrument

DAY = 86400
NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


def daily(closes: list[float]) -> list[Bar]:
    last = int(NOW.timestamp()) // DAY * DAY - DAY
    start = last - (len(closes) - 1) * DAY
    return [Bar(start + i * DAY, c, c * 1.01, c * 0.99, c) for i, c in enumerate(closes)]


def trend(start: float, step: float, n: int = 120) -> list[float]:
    return [start + step * i for i in range(n)]


INSTRUMENTS = [Instrument(s, "etf", "yahoo", "paper") for s in ("A", "B", "C", "D", "E")]


def make(**params: object) -> object:
    cfg = StrategyConfig(name="strategies/dual_momentum.py:DualMomentum", params={"lookback_days": 60, **params})
    return load_strategy(cfg)


def signals(strategy: object, bars: dict[str, list[Bar]]) -> dict[str, float]:
    strategy.prepare(bars, INSTRUMENTS, NOW)  # type: ignore[attr-defined]
    return {s.symbol: s.scale for s in strategy.signals(bars, INSTRUMENTS, set(), NOW)}  # type: ignore[attr-defined]


FALLING = {s: daily(trend(200, -0.5 - i * 0.2)) for i, s in enumerate("ABCDE")}  # A falls least
MIXED = {**FALLING, "D": daily(trend(100, 0.5)), "E": daily(trend(100, 0.2))}  # D, E rising


@pytest.mark.parametrize(
    ("params", "bars", "expected"),
    [
        ({}, FALLING, {}),  # cash when nothing rises
        ({}, MIXED, {"D": 1.0, "E": 1.0}),  # only the rising markets, even with room for three
        ({"min_momentum": -1.0}, FALLING, {"A": 1.0, "B": 1.0, "C": 1.0}),  # always hold the top 3
        ({"fallback_scale": 0.5}, FALLING, {"A": 0.5}),  # least-bad market at half size
        ({"fallback_scale": 0.5}, MIXED, {"D": 1.0, "E": 1.0}),  # no fallback while something rises
    ],
)
def test_entry_modes(params: dict[str, object], bars: dict[str, list[Bar]], expected: dict[str, float]) -> None:
    assert signals(make(**params), bars) == expected


@pytest.mark.parametrize(
    ("params", "bars", "expected"),
    [
        ({}, FALLING, True),  # falling: sell
        ({"fallback_scale": 0.5}, FALLING, False),  # fallback holding stays while nothing rises
        ({"fallback_scale": 0.5}, MIXED, True),  # something rises again: drop the fallback
    ],
)
def test_exit_of_a_falling_holding(params: dict[str, object], bars: dict[str, list[Bar]], expected: bool) -> None:
    strategy = make(**params)
    strategy.prepare(bars, INSTRUMENTS, NOW)  # type: ignore[attr-defined]
    assert strategy.exit_due("A", bars["A"], 1, NOW) is expected  # type: ignore[attr-defined]
