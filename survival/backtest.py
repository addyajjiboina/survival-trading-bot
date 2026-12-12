"""Replay history through the real Bot: same strategy, same instinct, same rising cost of living.

One step per day, just after the daily close: stops are checked against that day's high/low (gaps fill at
the open), then exits and entries run at the close. Funding, borrow costs and partial fills are not modelled.
`odds` runs many start dates to answer the question that matters here: how often does this life survive?
"""

from __future__ import annotations

import bisect
import dataclasses
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from survival.bot import Bot
from survival.brokers.paper import PaperBroker
from survival.config import Config
from survival.data.base import DataRouter
from survival.ledger import Ledger
from survival.notify import RecordingNotifier
from survival.stats import Payoff, daily_returns, max_drawdown, payoff, sharpe, volatility
from survival.types import Bar, Quote


class HistoricalData:
    name = "history"

    def __init__(self, bars_by_id: dict[str, list[Bar]]):
        self.bars = {k: sorted(v, key=lambda b: b.start) for k, v in bars_by_id.items()}
        self.ends = {k: [b.start + b.seconds for b in v] for k, v in self.bars.items()}

    def _done(self, symbol: str, now: datetime) -> int:
        return bisect.bisect_right(self.ends.get(symbol, []), now.timestamp())

    def daily_bars(self, symbol: str, now: datetime, days: int) -> list[Bar]:
        n = self._done(symbol, now)
        return self.bars.get(symbol, [])[max(0, n - days):n]

    def quote(self, symbol: str, now: datetime) -> Quote:
        n = self._done(symbol, now)
        if n == 0:
            raise ValueError(f"no history for {symbol} at {now}")
        c = self.bars[symbol][n - 1].close
        return Quote(symbol, c, c, now)

    def day_range(self, symbol: str, now: datetime) -> tuple[float, float, float] | None:
        n = self._done(symbol, now)
        if n == 0:
            return None
        b = self.bars[symbol][n - 1]
        return b.open, b.high, b.low


@dataclass
class Result:
    start: datetime
    end: datetime
    final_net_worth: float
    peak_net_worth: float
    max_drawdown: float
    died_at: datetime | None
    trades: int
    wins: int
    costs_paid: float
    sharpe: float | None = None
    volatility: float | None = None
    payoff: Payoff | None = None

    def summary(self) -> str:
        fate = f"DIED {self.died_at:%Y-%m-%d}" if self.died_at else "alive"
        return (f"{self.start:%Y-%m-%d} -> {self.end:%Y-%m-%d}: {fate}, net worth {self.final_net_worth:.2f} "
                f"(peak {self.peak_net_worth:.2f}, max drawdown {self.max_drawdown:.0%}), {self.trades} trades "
                f"({self.wins} wins), cost of living paid {self.costs_paid:.2f}, "
                f"Sharpe {_fmt(self.sharpe, '.2f')}, volatility {_fmt(self.volatility, '.0%')}"
                + (f"\n  avg win {_fmt(self.payoff.avg_win, '.2f')}, avg loss {_fmt(self.payoff.avg_loss, '.2f')}, "
                   f"break-even win rate {_fmt(self.payoff.breakeven_win_rate, '.0%')} "
                   f"(actual {_fmt(self.payoff.win_rate, '.0%')})" if self.payoff and self.trades else ""))


def _fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def run(cfg: Config, history: HistoricalData, start: datetime, end: datetime) -> Result:
    cfg = dataclasses.replace(cfg, mode="paper", kill_file=Path("/nonexistent/survival-backtest-kill"))
    born = start.replace(hour=0, minute=cfg.eval_minute, second=0, microsecond=0)
    ledger = Ledger(":memory:", cfg.starting_capital, born=born)
    data = DataRouter({name: history for name in {i.data for i in cfg.instruments}}, ttl_seconds=0)
    now = [born]
    bot = Bot(cfg, ledger, data, {"paper": PaperBroker()}, RecordingNotifier(), clock=lambda: now[0])
    while now[0] <= end:
        bot.cycle()
        if ledger.dead:
            break
        now[0] += timedelta(days=1)
    rows = ledger.conn.execute("SELECT net_worth FROM snapshots ORDER BY rowid").fetchall()
    values = [r["net_worth"] for r in rows]
    peak = max([cfg.starting_capital, *values])
    mdd = max_drawdown(values, start=cfg.starting_capital)
    rets = daily_returns(values)
    trades = ledger.trades()
    died = datetime.fromisoformat(ledger.get("died_at")) if ledger.dead else None
    final = rows[-1]["net_worth"] if rows else cfg.starting_capital
    if ledger.dead:
        final = ledger.net_worth({})
    return Result(born, min(now[0], end), final, peak, mdd, died, len(trades),
                  sum(1 for t in trades if t["pnl"] > 0), ledger.costs_total(), sharpe(rets), volatility(rets),
                  payoff([t["pnl"] for t in trades]))


def odds(cfg: Config, history: HistoricalData, first: datetime, last: datetime, horizon_days: int,
         every_days: int = 14) -> tuple[list[Result], str]:
    results = []
    t = first
    while t + timedelta(days=horizon_days) <= last:
        results.append(run(cfg, history, t, t + timedelta(days=horizon_days)))
        t += timedelta(days=every_days)
    if not results:
        return results, "no complete runs in that window"
    died = [r for r in results if r.died_at]
    alive = [r for r in results if not r.died_at]
    grew = [r for r in alive if r.final_net_worth > cfg.starting_capital]
    days_to_death = [(r.died_at - r.start).days for r in died]
    text = (
        f"{len(results)} lives of {horizon_days} days, starts every {every_days} days from {first:%Y-%m-%d}:\n"
        f"  died: {len(died) / len(results):.0%}"
        + (f" (median {statistics.median(days_to_death):.0f} days in)" if died else "")
        + f"\n  alive and grew: {len(grew) / len(results):.0%}\n"
        + (f"  median net worth if alive: {statistics.median(r.final_net_worth for r in alive):.2f} "
           f"(start {cfg.starting_capital:.2f})" if alive else "  no survivors")
    )
    sharpes = [r.sharpe for r in results if r.sharpe is not None]
    if sharpes:
        text += (f"\n  median Sharpe: {statistics.median(sharpes):.2f}, "
                 f"median max drawdown: {statistics.median(r.max_drawdown for r in results):.0%}")
    return results, text


def fetch_history(cfg: Config, start: datetime, end: datetime) -> HistoricalData:
    from survival.app import PROVIDERS

    from survival.strategy import load_strategy

    lookback = max(cfg.strategy.trend_days, load_strategy(cfg.strategy).history_days) + 60
    days = (end - start).days + lookback
    out: dict[str, list[Bar]] = {}
    providers = {}
    for inst in cfg.instruments:
        p = providers.setdefault(inst.data, PROVIDERS[inst.data]())
        out[inst.data_id] = p.daily_bars(inst.data_id, end.astimezone(timezone.utc), days)
    return HistoricalData(out)
