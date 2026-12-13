"""Compare strategies over many lives, on the training period or on the unseen test periods.

    uv run python research/compare.py --tune     # dual momentum settings, training period only
    uv run python research/compare.py --final    # finalists on the two test periods

Periods:
- train:  Dec 2023 - Jun 2025, 180-day lives (settings are chosen here and nowhere else)
- test A: Jan 2019 - Nov 2023, 365-day lives
- test B: Jul 2025 - Dec 2026, 180-day lives
Each life starts with $100, and a new one starts every 14 days.

Trading P&L is what the trades made after fees, before the cost of living: final net worth - $100 + living
costs paid. Net worth is after the cost of living.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import itertools
import logging
import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

from survival.app import build_data
from survival.backtest import HistoricalData, Result, fetch_history, odds
from survival.config import Config, load
from survival.stats import daily_returns, max_drawdown, sharpe, volatility
from survival.types import Instrument

# The 11 S&P 500 sector ETFs: together they cover the whole US stock market, chosen without hindsight.
SECTOR_ETFS = [
    "XLK",
    "XLF",
    "XLE",
    "XLV",
    "XLI",
    "XLY",
    "XLP",
    "XLU",
    "XLB",
    "XLRE",
    "XLC",
]
CONFIG = Path(
    "research/fear_rebound.toml"
)  # all eight markets plus the VIX and Fear & Greed gauges


@dataclasses.dataclass(frozen=True)
class Period:
    """A stretch of history and the length of each life run on it."""

    name: str
    start: datetime
    end: datetime
    horizon: int


TRAIN = Period(
    "train Dec23-Jun25",
    datetime(2023, 12, 1, tzinfo=UTC),
    datetime(2025, 6, 30, tzinfo=UTC),
    180,
)
TEST_A = Period(
    "test A 2019-Nov23",
    datetime(2019, 1, 1, tzinfo=UTC),
    datetime(2023, 11, 30, tzinfo=UTC),
    365,
)
TEST_B = Period(
    "test B Jul25-Dec26",
    datetime(2025, 7, 1, tzinfo=UTC),
    datetime(2026, 12, 1, tzinfo=UTC),
    180,
)

FEAR = {
    "vix_fear_pct": 0.8,
    "fng_fear": 25,
    "rsi_max": 40,
    "stop_atr": 2.0,
    "exit_on_mean": False,
    "max_hold": 20,
}
# Best on the training period (--tune): 62% of lives grew, median trading P&L +11.74, Sharpe 0.35.
DM_CHOSEN = {"lookback_days": 60, "top_n": 3, "allow_short": False}


def strategy(cfg: Config, name: str, **params: object) -> Config:
    """Copy of cfg running strategy `name` with extra [strategy.params]."""
    s = dataclasses.replace(
        cfg.strategy, name=name, params={**cfg.strategy.params, **params}
    )
    instruments = (
        cfg.instruments
        if name != "breakout"
        else [i for i in cfg.instruments if i.tradable]
    )
    return dataclasses.replace(cfg, strategy=s, instruments=instruments)


def summary(label: str, lives: list[Result], start_capital: float) -> str:
    """One line: lives, share that grew, median net worth, median trading P&L, drawdown and Sharpe."""
    if not lives:
        return f"{label:<40} no complete lives"
    grew = sum(
        r.died_at is None and r.final_net_worth > start_capital for r in lives
    ) / len(lives)
    nw = statistics.median(r.final_net_worth for r in lives)
    pnl = statistics.median(
        r.final_net_worth - start_capital + r.costs_paid for r in lives
    )
    dd = statistics.median(r.max_drawdown for r in lives)
    sharpes = [r.sharpe for r in lives if r.sharpe is not None]
    sharpe = f"{statistics.median(sharpes):6.2f}" if sharpes else "   n/a"
    return f"{label:<40} {len(lives):5d} {grew:5.0%} {nw:8.2f} {pnl:+8.2f} {dd:6.0%} {sharpe:>7}"


def hold_lives(
    closes: list[tuple[float, float]], period: Period, capital: float
) -> list[Result]:
    """Buy-and-hold lives on a (time, close) series, on the same schedule as backtest lives (every 14 days).

    Each life buys at the last close at or before its start and holds to its end, with no fees and no cost of
    living, so its trade P&L equals its net worth change.
    """
    times = [t for t, _ in closes]
    out = []
    t = period.start
    while t + timedelta(days=period.horizon) <= period.end:
        end = t + timedelta(days=period.horizon)
        i0 = bisect.bisect_right(times, t.timestamp()) - 1
        i1 = bisect.bisect_right(times, end.timestamp()) - 1
        if i0 >= 0 and i1 > i0:
            # One value per calendar day, carrying the last close over weekends, as the bot's lives are valued.
            values, j, day = [], i0, t
            while day <= end:
                while j + 1 < len(times) and times[j + 1] <= day.timestamp():
                    j += 1
                values.append(capital * closes[j][1] / closes[i0][1])
                day += timedelta(days=1)
            rets = daily_returns(values)
            out.append(
                Result(
                    start=t,
                    end=end,
                    final_net_worth=values[-1],
                    peak_net_worth=max(values),
                    max_drawdown=max_drawdown(values),
                    died_at=None,
                    trades=0,
                    wins=0,
                    costs_paid=0.0,
                    sharpe=sharpe(rets),
                    volatility=volatility(rets),
                )
            )
        t += timedelta(days=14)
    return out


def table(
    period: Period,
    history: HistoricalData,
    candidates: list[tuple[str, Config]],
    capital: float,
) -> None:
    """Print one period's comparison."""
    print(f"\n{period.name}  ({period.horizon}-day lives)")
    print(
        f"{'strategy':<40} {'lives':>5} {'grew':>5} {'net $':>8} {'trade P&L':>9} {'maxDD':>6} {'Sharpe':>7}"
    )
    for label, c in candidates:
        lives, _ = odds(c, history, period.start, period.end, period.horizon)
        print(summary(label, lives, capital))


def main() -> None:
    """Run --tune or --final."""
    logging.basicConfig(level=logging.ERROR)
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--final", action="store_true")
    mode.add_argument(
        "--cash",
        action="store_true",
        help="dual momentum: cash vs always invested vs fallback",
    )
    mode.add_argument(
        "--universe",
        action="store_true",
        help="the paper bot with and without the 11 sector ETFs",
    )
    mode.add_argument(
        "--bench", action="store_true", help="the paper bot vs buy & hold SPY and QAI"
    )
    mode.add_argument(
        "--risk",
        action="store_true",
        help="dual momentum, always invested, at 1%%, 2%% and 3%% risk",
    )
    ap.add_argument(
        "--only",
        default="",
        help="--final: only strategies whose label contains this text",
    )
    ap.add_argument(
        "--period",
        choices=["T", "A", "B"],
        help="only this period (T = training, --cash only)",
    )
    args = ap.parse_args()
    cfg = load(CONFIG)
    capital = cfg.starting_capital

    if args.tune:
        history = fetch_history(cfg, TRAIN.start, TRAIN.end)
        candidates = [("built-in breakout", strategy(cfg, "breakout"))]
        for lookback, top_n, short in itertools.product(
            (60, 90, 180), (2, 3), (False, True)
        ):
            label = f"dual momentum {lookback}d top{top_n}{' +short' if short else ''}"
            params = {"lookback_days": lookback, "top_n": top_n, "allow_short": short}
            candidates.append(
                (
                    label,
                    strategy(cfg, "strategies/dual_momentum.py:DualMomentum", **params),
                )
            )
        table(TRAIN, history, candidates, capital)
        return

    dm = "strategies/dual_momentum.py:DualMomentum"
    if args.universe:
        live = load(Path("paper/config.toml"))
        spy = next(i for i in live.instruments if i.symbol == "SPY")
        sectors = [
            dataclasses.replace(spy, symbol=s, data_symbol="") for s in SECTOR_ETFS
        ]
        wider = dataclasses.replace(live, instruments=[*live.instruments, *sectors])
        candidates = [
            ("8 markets (live)", live),
            ("8 markets + 11 US sector ETFs", wider),
        ]
        chosen = {"T": [TRAIN], "A": [TEST_A], "B": [TEST_B]}.get(
            args.period or "", [TRAIN, TEST_A, TEST_B]
        )
        for period in chosen:
            table(
                period,
                fetch_history(wider, period.start, period.end),
                candidates,
                capital,
            )
        return
    if args.bench:
        live = load(Path("paper/config.toml"))
        candidates = [("the paper bot (always top 3, 2% risk)", live)]
        chosen = {"T": [TRAIN], "A": [TEST_A], "B": [TEST_B]}.get(
            args.period or "", [TRAIN, TEST_A, TEST_B]
        )
        data = build_data(cfg)
        for period in chosen:
            table(
                period,
                fetch_history(live, period.start, period.end),
                candidates,
                capital,
            )
            for label, symbol in (
                ("buy & hold SPY", "SPY"),
                ("buy & hold hedge funds (QAI)", "QAI"),
            ):
                inst = Instrument(symbol, "etf", "yahoo", "paper")
                days = (period.end - period.start).days + 30
                bars = data.bars(inst, period.end, days)
                closes = sorted((float(b.start + b.seconds), b.close) for b in bars)
                print(summary(label, hold_lives(closes, period, capital), capital))
        return
    if args.risk:
        always = strategy(cfg, dm, **DM_CHOSEN, min_momentum=-1.0)
        risk_candidates = [
            (
                f"always top 3, {pct:g}% risk per trade",
                dataclasses.replace(
                    always,
                    instinct=dataclasses.replace(always.instinct, base_risk_pct=pct),
                ),
            )
            for pct in (1.0, 2.0, 3.0)
        ]
        chosen = {"T": [TRAIN], "A": [TEST_A], "B": [TEST_B]}.get(
            args.period or "", [TRAIN, TEST_A, TEST_B]
        )
        for period in chosen:
            table(
                period,
                fetch_history(cfg, period.start, period.end),
                risk_candidates,
                capital,
            )
        return
    if args.cash:
        cash_candidates = [
            ("dual momentum: cash when nothing rises", strategy(cfg, dm, **DM_CHOSEN)),
            (
                "dual momentum: always hold top 3",
                strategy(cfg, dm, **DM_CHOSEN, min_momentum=-1.0),
            ),
            (
                "dual momentum: fallback best one, half size",
                strategy(cfg, dm, **DM_CHOSEN, fallback_scale=0.5),
            ),
        ]
        cash_candidates = [
            (label, c) for label, c in cash_candidates if args.only in label
        ]
        chosen = {"T": [TRAIN], "A": [TEST_A], "B": [TEST_B]}.get(
            args.period or "", [TRAIN, TEST_A, TEST_B]
        )
        for period in chosen:
            table(
                period,
                fetch_history(cfg, period.start, period.end),
                cash_candidates,
                capital,
            )
        return
    fpt = "strategies/fear_rebound.py:FearPlusTrend"
    vt = "strategies/vol_target.py:VolTarget"
    candidates = [
        ("built-in breakout", strategy(cfg, "breakout")),
        ("fear + trend", strategy(cfg, fpt, **FEAR)),
        ("dual momentum", strategy(cfg, dm, **DM_CHOSEN)),
        ("vol target + breakout", strategy(cfg, vt, inner="breakout")),
        ("vol target + fear + trend", strategy(cfg, vt, inner=fpt, **FEAR)),
        ("vol target + dual momentum", strategy(cfg, vt, inner=dm, **DM_CHOSEN)),
    ]
    candidates = [(label, c) for label, c in candidates if args.only in label]
    periods = {"A": [TEST_A], "B": [TEST_B]}.get(args.period or "", [TEST_A, TEST_B])
    for period in periods:
        history = fetch_history(cfg, period.start, period.end)
        table(period, history, candidates, capital)


if __name__ == "__main__":
    main()
