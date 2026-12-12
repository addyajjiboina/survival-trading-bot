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
from datetime import UTC, datetime
from pathlib import Path

from survival.backtest import Result, fetch_history, run
from survival.config import Config, load

CONFIG = Path("research/fear_rebound.toml")
GRID: dict[str, list[float]] = {
    "rsi_max": [30, 35, 40],
    "vix_fear_pct": [0.8, 0.9],
    "fng_fear": [20, 25],
    "stop_atr": [2.0, 3.0],
}


def with_params(cfg: Config, **params: float) -> Config:
    """Copy of cfg with some [strategy.params] replaced."""
    strategy = dataclasses.replace(
        cfg.strategy, params={**cfg.strategy.params, **params}
    )
    return dataclasses.replace(cfg, strategy=strategy)


def row(label: str, r: Result) -> str:
    """One line of the results table."""
    sharpe = "n/a" if r.sharpe is None else f"{r.sharpe:6.2f}"
    win = f"{r.wins / r.trades:4.0%}" if r.trades else "  - "
    return f"{label:<44} {r.final_net_worth:8.2f} {r.trades:6d} {win:>5} {r.max_drawdown:6.0%} {sharpe:>7}"


def main() -> None:
    """Run the grid and print it, best final net worth first."""
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    args = ap.parse_args()
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)

    cfg = load(CONFIG)
    history = fetch_history(cfg, start, end)
    baseline_cfg = dataclasses.replace(
        cfg,
        strategy=dataclasses.replace(cfg.strategy, name="breakout"),
        instruments=[i for i in cfg.instruments if i.tradable],
    )
    print(
        f"{'settings':<44} {'final $':>8} {'trades':>6} {'win':>5} {'maxDD':>6} {'Sharpe':>7}"
    )
    print(row("baseline: built-in breakout", run(baseline_cfg, history, start, end)))
    results = []
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values, strict=True))
        label = " ".join(f"{k}={v:g}" for k, v in params.items())
        results.append((label, run(with_params(cfg, **params), history, start, end)))
    for label, r in sorted(results, key=lambda x: x[1].final_net_worth, reverse=True):
        print(row(label, r))


if __name__ == "__main__":
    main()
