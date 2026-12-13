from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from survival import config as config_mod
from survival.backtest import HistoricalData, odds, run
from survival.bot import Bot
from survival.brokers import PaperBroker
from survival.config import BurnConfig, InstinctConfig
from survival.data.base import DataRouter
from survival.ledger import Ledger
from survival.notify import RecordingNotifier
from tests.conftest import T0, cfg, crypto, perp, series


def make_bot(tmp_path, bars_by_symbol, instruments, now, born=None, **kw):
    c = cfg(tmp_path, instruments=instruments, **kw)
    hist = HistoricalData(bars_by_symbol)
    ledger = Ledger(c.db_path, c.starting_capital, born=born or now)
    clock = [now]
    notes = RecordingNotifier()
    bot = Bot(c, ledger, DataRouter({"hist": hist}, ttl_seconds=0), {"paper": PaperBroker()}, notes, lambda: clock[0])
    return bot, clock, notes


def day_after(bars, i=-1):
    return datetime.fromtimestamp(bars[i].start + 86400, timezone.utc) + timedelta(minutes=10)


def test_daily_cycle_opens_a_breakout_once_and_stops_it_out(tmp_path):
    bars = series([100] * 130 + [110] + [104] + [80])
    bot, clock, notes = make_bot(tmp_path, {"BTC-USD": bars[:131]}, [crypto()], day_after(bars, 130))
    life = bot.cycle()
    [pos] = bot.ledger.positions().values()
    assert pos.qty > 0 and pos.stop < 110 and life.phase in {"thriving", "steady"}
    assert any("OPENED LONG BTC-USD" in m for m in notes.messages)
    bot.cycle()  # same day: no second evaluation
    assert sum("Daily" in m for m in notes.messages) == 1
    # two days later the price gaps below the stop
    bot.data.providers["hist"] = HistoricalData({"BTC-USD": bars})
    clock[0] = day_after(bars)
    bot.cycle()
    assert bot.ledger.positions() == {}
    assert any(m.startswith("STOP BTC-USD") for m in notes.messages)


def test_rising_cost_of_living_kills_a_bot_that_does_not_grow(tmp_path):
    flat = series([100.0] * 200)
    burn = BurnConfig(base_per_day=5.0, escalation="daily", rate=0.10)
    bot, clock, notes = make_bot(tmp_path, {"BTC-USD": flat}, [crypto()], day_after(flat, 130), burn=burn)
    for _ in range(40):
        bot.cycle()
        clock[0] += timedelta(days=1)
        if bot.ledger.dead:
            break
    assert bot.ledger.dead
    assert any(m.startswith("DEAD.") for m in notes.messages)
    assert bot.cycle().dead  # stays dead


def test_pressure_grows_position_size(tmp_path):
    up = series([100] * 130 + [110])
    calm, _, _ = make_bot(tmp_path / "a", {"GOLD": up}, [perp()], day_after(up))
    calm.cycle()
    calm_qty = calm.ledger.positions()["GOLD"].qty
    burn = BurnConfig(base_per_day=0.0, escalation="none", rate=0.0)
    inst = InstinctConfig(comfort_runway_days=100000, max_size_multiplier=3.0, max_risk_pct=10.0)
    hot, _, _ = make_bot(tmp_path / "b", {"GOLD": up}, [perp()], day_after(up), burn=BurnConfig(base_per_day=0.5),
                         instinct=inst)
    hot.cycle()
    assert hot.ledger.positions()["GOLD"].qty > calm_qty * 1.5


def test_kill_file_blocks_entries(tmp_path):
    up = series([100] * 130 + [110])
    bot, _, notes = make_bot(tmp_path, {"BTC-USD": up}, [crypto()], day_after(up))
    bot.cfg.kill_file.write_text("stop")
    bot.cycle()
    assert bot.ledger.positions() == {} and any("Kill file" in m for m in notes.messages)


def test_backtest_and_odds_run_the_same_bot(tmp_path):
    import math

    closes = [100 * (1 + 0.3 * math.sin(i / 15)) for i in range(400)]
    hist = HistoricalData({"BTC-USD": series(closes)})
    c = cfg(tmp_path, instruments=[crypto()], burn=BurnConfig(base_per_day=0.05, escalation="weekly", rate=0.05))
    start = T0 + timedelta(days=130)
    res = run(c, hist, start, start + timedelta(days=200))
    assert res.trades > 0 and res.costs_paid > 0
    results, text = odds(c, hist, start, start + timedelta(days=260), horizon_days=60, every_days=30)
    assert len(results) >= 5 and "lives of 60 days" in text


def test_backtest_runs_a_user_strategy_from_a_file(tmp_path):
    import math

    from survival.config import StrategyConfig

    root = Path(__file__).parent.parent
    strat = StrategyConfig(name=f"{root}/strategies/sma_cross.py:SmaCross", params={"fast": 10, "slow": 30})
    closes = [100 * (1 + 0.3 * math.sin(i / 20)) for i in range(500)]
    c = cfg(tmp_path, instruments=[crypto()], strategy=strat)
    start = T0 + timedelta(days=100)
    res = run(c, HistoricalData({"BTC-USD": series(closes)}), start, start + timedelta(days=300))
    assert res.trades > 0


class Sloppy:
    """A strategy that ignores `skip` and repeats itself; the bot must still never double up."""

    history_days = 5

    def signals(self, bars, instruments, skip, now):
        from survival.strategy import Signal

        return [Signal("GOLD", 1, 1.0, 50.0, "again"), Signal("GOLD", 1, 0.9, 50.0, "and again"),
                Signal("NOPE", 1, 0.5, 1.0, "unknown symbol")]

    def exit_due(self, symbol, bars, direction, now):
        return False


def test_bot_guards_against_a_sloppy_strategy(tmp_path):
    bars = series([100.0] * 10)
    c = cfg(tmp_path, instruments=[perp()])
    ledger = Ledger(c.db_path, c.starting_capital, born=day_after(bars))
    clock = [day_after(bars)]
    bot = Bot(c, ledger, DataRouter({"hist": HistoricalData({"GOLD": bars})}, ttl_seconds=0),
              {"paper": PaperBroker()}, RecordingNotifier(), lambda: clock[0], strategy=Sloppy())
    bot.cycle()
    assert len(bot.ledger.positions()) == 1
    clock[0] += timedelta(days=1)
    bot.cycle()  # next day the same signals again
    assert len(bot.ledger.trades()) == 0 and len(bot.ledger.positions()) == 1
    fills = bot.ledger.conn.execute("SELECT COUNT(*) AS n FROM fills").fetchone()["n"]
    assert fills == 1


def test_example_config_loads():
    c = config_mod.load(Path(__file__).parent.parent / "config.example.toml", env_path=Path("/nonexistent"))
    assert c.mode == "paper" and len(c.instruments) == 8
    assert {i.asset_class for i in c.instruments} >= {"crypto", "etf", "stock", "commodity", "fx"}


def test_live_needs_the_confirm_phrase(tmp_path):
    with pytest.raises(ValueError, match="SURVIVAL_LIVE_CONFIRM"):
        cfg(tmp_path, mode="live")


def test_stale_market_is_left_out_but_fresh_ones_still_trade(tmp_path):
    bars = series([100] * 130 + [110])
    now = day_after(bars, 130)
    frozen = bars[:120]  # this feed stopped 10 days ago
    bot, _, notes = make_bot(
        tmp_path, {"BTC-USD": bars, "ETH-USD": frozen}, [crypto(), crypto("ETH-USD")], now, stale_days=5.0
    )
    bot.cycle()
    assert set(bot.ledger.positions()) == {"BTC-USD"}
    assert any("Stale data, left out today: ETH-USD" in m for m in notes.messages)


def test_per_instrument_stale_limit_overrides_the_default(tmp_path):
    bars = series([100] * 130 + [110])
    now = day_after(bars, 130) + timedelta(days=3)  # newest bar ended 3 days ago
    bot, _, notes = make_bot(tmp_path, {"BTC-USD": bars}, [crypto(stale_days=2.0)], now, stale_days=5.0)
    bot.cycle()
    assert bot.ledger.positions() == {}
    assert any("No fresh price data" in m for m in notes.messages)


def test_when_every_market_is_stale_the_day_is_retried(tmp_path):
    bars = series([100] * 130 + [110])
    stale_now = day_after(bars, 130) + timedelta(days=10)
    bot, clock, notes = make_bot(tmp_path, {"BTC-USD": bars}, [crypto()], stale_now, stale_days=5.0)
    bot.cycle()
    assert bot.ledger.positions() == {}
    assert any("No fresh price data" in m and "will retry" in m for m in notes.messages)
    # the feed comes back later the same day: the strategy runs then
    fresh = series([100] * 140 + [110])
    bot.data.providers["hist"] = HistoricalData({"BTC-USD": fresh})
    clock[0] = datetime.fromtimestamp(fresh[-1].start + 86400, timezone.utc) + timedelta(hours=1)
    assert clock[0].date() == stale_now.date()
    bot.cycle()
    assert set(bot.ledger.positions()) == {"BTC-USD"}
