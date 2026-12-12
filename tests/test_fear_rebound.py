from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from survival.config import StrategyConfig
from survival.data.feargreed import FearGreed
from survival.strategy import load_strategy, rsi
from survival.types import Bar, Instrument

DAY = 86400
NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


def daily(closes: list[float], end: datetime = NOW) -> list[Bar]:
    """Completed daily bars ending the day before `end`, oldest first."""
    last = int(end.timestamp()) // DAY * DAY - DAY
    start = last - (len(closes) - 1) * DAY
    return [
        Bar(start + i * DAY, c, c * 1.01, c * 0.99, c) for i, c in enumerate(closes)
    ]


@pytest.fixture
def strategy() -> object:
    cfg = StrategyConfig(
        name="strategies/fear_rebound.py:FearRebound", params={"vix_lookback": 60}
    )
    return load_strategy(cfg)


@pytest.fixture
def instruments() -> list[Instrument]:
    return [
        Instrument("BTC-USD", "crypto", "coinbase", "paper"),
        Instrument("SPY", "etf", "yahoo", "paper"),
        Instrument("VIX", "index", "yahoo", "paper", tradable=False),
        Instrument("CRYPTO_FNG", "index", "feargreed", "paper", tradable=False),
    ]


@pytest.mark.parametrize(
    ("closes", "low", "high"),
    [
        ([float(x) for x in range(1, 30)], 99.9, 100.0),  # only gains
        ([float(x) for x in range(30, 1, -1)], 0.0, 0.1),  # only losses
        ([10.0, 11.0] * 15, 45.0, 55.0),  # back and forth
    ],
)
def test_rsi(closes: list[float], low: float, high: float) -> None:
    value = rsi(closes, 14)
    assert value is not None and low <= value <= high


def test_rsi_needs_enough_closes() -> None:
    assert rsi([1.0] * 14, 14) is None


def test_feargreed_parses_and_drops_future_days() -> None:
    today = int(NOW.timestamp()) // DAY * DAY
    payload = {
        "data": [
            {"value": "12", "timestamp": str(today + DAY)},
            {"value": "15", "timestamp": str(today)},
            {"value": "40", "timestamp": str(today - DAY)},
        ],
        "metadata": {"error": None},
    }
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
    )
    bars = FearGreed(client, sleep=lambda s: None).daily_bars("CRYPTO_FNG", NOW, 10)
    assert [b.close for b in bars] == [40.0, 15.0]


def _bars(
    btc: list[float], spy: list[float], vix: list[float], fng: list[float]
) -> dict[str, list[Bar]]:
    return {
        "BTC-USD": daily(btc),
        "SPY": daily(spy),
        "VIX": daily(vix),
        "CRYPTO_FNG": daily(fng),
    }


CRASH = [100.0] * 40 + [
    100.0 - 2 * i for i in range(1, 21)
]  # steady, then 20 straight down days


@pytest.mark.parametrize(
    ("fng_today", "vix_today", "expected"),
    [
        (10.0, 15.0, {"BTC-USD"}),  # crypto fear only
        (60.0, 40.0, {"SPY"}),  # stock fear only
        (10.0, 40.0, {"BTC-USD", "SPY"}),
        (60.0, 15.0, set()),  # oversold but nobody is afraid
    ],
)
def test_buys_only_oversold_markets_whose_own_gauge_shows_fear(
    strategy: object,
    instruments: list[Instrument],
    fng_today: float,
    vix_today: float,
    expected: set[str],
) -> None:
    bars = _bars(CRASH, CRASH, [15.0] * 59 + [vix_today], [50.0] * 59 + [fng_today])
    strategy.prepare(bars, instruments, NOW)  # type: ignore[attr-defined]
    signals = strategy.signals(bars, instruments, set(), NOW)  # type: ignore[attr-defined]
    assert {s.symbol for s in signals} == expected
    assert all(s.direction == 1 and s.stop < bars[s.symbol][-1].close for s in signals)


def test_never_signals_a_data_only_gauge(
    strategy: object, instruments: list[Instrument]
) -> None:
    bars = _bars(CRASH, CRASH, CRASH, [5.0] * 60)
    strategy.prepare(bars, instruments, NOW)  # type: ignore[attr-defined]
    signals = strategy.signals(bars, instruments, set(), NOW)  # type: ignore[attr-defined]
    assert "VIX" not in {s.symbol for s in signals} and "CRYPTO_FNG" not in {
        s.symbol for s in signals
    }


@pytest.mark.parametrize(
    ("fng_today", "btc", "expected"),
    [
        (10.0, CRASH, False),  # still afraid, still oversold: hold
        (55.0, CRASH, True),  # fear faded
        (10.0, CRASH + [100.0], True),  # price back above its 20-day average
    ],
)
def test_exit_rules(
    strategy: object,
    instruments: list[Instrument],
    fng_today: float,
    btc: list[float],
    expected: bool,
) -> None:
    bars = _bars(btc, CRASH, [15.0] * 60, [50.0] * 59 + [fng_today])
    strategy.prepare(bars, instruments, NOW)  # type: ignore[attr-defined]
    assert strategy.exit_due("BTC-USD", bars["BTC-USD"], 1, NOW) is expected  # type: ignore[attr-defined]


def test_research_config_loads() -> None:
    from survival.config import load

    cfg = load(Path("research/fear_rebound.toml"))
    assert {i.symbol for i in cfg.instruments if not i.tradable} == {
        "VIX",
        "CRYPTO_FNG",
    }
