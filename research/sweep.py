"""Backtest the fear rebound strategy across a small grid of settings on one period.

Prices are fetched once and every combination is replayed on them. Tune on the training period only, then
judge the chosen settings once on the test period, so the result isn't fitted to the data it is scored on.

Run from the repo root:
    uv run python research/sweep.py --start 2023-12-01 --end 2025-06-30
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import logging
import statistics
from datetime import UTC, datetime
from pathlib import Path

from survival.backtest import Result, fetch_history, odds, run
from survival.config import Config, load

CONFIG = Path("research/fear_rebound.toml")
GRID: dict[str, list[float]] = {
    "rsi_max": [30, 35, 40],
    "vix_fear_pct": [0.8, 0.9],
    "fng_fear": [20, 25],
    "stop_atr": [2.0, 3.0],
}
# Best fear settings on the training period (Dec 2023 - Jun 2025), held fixed while comparing exit styles.
CHOSEN: dict[str, object] = {
    "rsi_max": 40,
    "vix_fear_pct": 0.8,
    "fng_fear": 25,
    "stop_atr": 2.0,
}
VARIANTS: list[tuple[str, str, dict[str, object]]] = []
for _cls, _name in (("FearRebound", "fear only"), ("FearPlusTrend", "fear + trend")):
    for _on_mean, _exit in ((True, "sell at average"), (False, "let winners run")):
        for _hold in (20, 40):
            _extra: dict[str, object] = {"exit_on_mean": _on_mean, "max_hold": _hold}
            VARIANTS.append((f"{_name}, {_exit}, max_hold={_hold}", _cls, _extra))


def with_params(cfg: Config, cls: str = "FearRebound", **params: object) -> Config:
    """Copy of cfg using strategy class `cls` from strategies/fear_rebound.py, with some params replaced."""
    strategy = dataclasses.replace(
        cfg.strategy,
        name=f"strategies/fear_rebound.py:{cls}",
        params={**cfg.strategy.params, **params},
    )
    return dataclasses.replace(cfg, strategy=strategy)


def row(label: str, r: Result) -> str:
    """One line of the results table."""
    sharpe = "n/a" if r.sharpe is None else f"{r.sharpe:6.2f}"
    win = f"{r.wins / r.trades:4.0%}" if r.trades else "  - "
    return f"{label:<50} {r.final_net_worth:8.2f} {r.trades:6d} {win:>5} {r.max_drawdown:6.0%} {sharpe:>7}"


def lives_row(label: str, results: list[Result], start_capital: float) -> str:
    """One line summarising many lives: share died, share grew, medians."""
    if not results:
        return f"{label:<50} no complete lives"
    died = sum(r.died_at is not None for r in results) / len(results)
    grew = sum(
        r.died_at is None and r.final_net_worth > start_capital for r in results
    ) / len(results)
    final = statistics.median(r.final_net_worth for r in results)
    sharpes = [r.sharpe for r in results if r.sharpe is not None]
    sharpe = f"{statistics.median(sharpes):6.2f}" if sharpes else "   n/a"
    dd = statistics.median(r.max_drawdown for r in results)
    return f"{label:<50} {len(results):5d} {died:5.0%} {grew:5.0%} {final:8.2f} {dd:6.0%} {sharpe:>7}"


def main() -> None:
    """Run the chosen comparison and print it, best first."""
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument(
        "--grid",
        action="store_true",
        help="sweep the fear settings instead of the exit variants",
    )
    ap.add_argument(
        "--validate",
        action="store_true",
        help="compare the uptrend filter on and off, chosen settings",
    )
    ap.add_argument(
        "--horizon",
        type=int,
        default=0,
        help="days per life: run many lives (every 14 days) instead of one",
    )
    args = ap.parse_args()
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)

    cfg = load(CONFIG)
    history = fetch_history(cfg, start, end)
    candidates: list[tuple[str, Config]] = [
        (
            "baseline: built-in breakout",
            dataclasses.replace(
                cfg,
                strategy=dataclasses.replace(cfg.strategy, name="breakout"),
                instruments=[i for i in cfg.instruments if i.tradable],
            ),
        )
    ]
    if args.validate:
        for cls, name in (
            ("FearRebound", "fear only"),
            ("FearPlusTrend", "fear + trend"),
        ):
            for days in (0, 200):
                label = (
                    f"{name}, winners run, uptrend filter {'200d' if days else 'off'}"
                )
                candidates.append(
                    (
                        label,
                        with_params(
                            cfg,
                            cls,
                            **CHOSEN,
                            exit_on_mean=False,
                            max_hold=20,
                            trend_filter_days=days,
                        ),
                    )
                )
    elif args.grid:
        for values in itertools.product(*GRID.values()):
            params = dict(zip(GRID, values, strict=True))
            label = " ".join(f"{k}={v:g}" for k, v in params.items())
            candidates.append((label, with_params(cfg, "FearRebound", **params)))
    else:
        for label, cls, extra in VARIANTS:
            candidates.append((label, with_params(cfg, cls, **CHOSEN, **extra)))

    if args.horizon:
        print(
            f"{'settings':<50} {'lives':>5} {'died':>5} {'grew':>5} {'median$':>8} {'maxDD':>6} {'Sharpe':>7}"
        )
        for label, c in candidates:
            lives, _ = odds(c, history, start, end, args.horizon)
            print(lives_row(label, lives, cfg.starting_capital))
        return
    print(
        f"{'settings':<50} {'final $':>8} {'trades':>6} {'win':>5} {'maxDD':>6} {'Sharpe':>7}"
    )
    scored = [(label, run(c, history, start, end)) for label, c in candidates]
    print(row(*scored[0]))
    for label, r in sorted(
        scored[1:], key=lambda x: x[1].final_net_worth, reverse=True
    ):
        print(row(label, r))


if __name__ == "__main__":
    main()
