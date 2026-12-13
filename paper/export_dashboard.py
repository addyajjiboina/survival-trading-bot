"""Export the paper bot's books as JSON files for the tracker dashboard.

Reads paper/survival.sqlite (read-only) and paper/config.toml, values open positions at
current mid prices, and writes trades.json, positions.json and history.json to
paper/dashboard/. Each file is {"rows": [...], "meta": [...]}, and meta carries this
script's own source so every number on the dashboard can be traced back to it.

Run from the repo root: uv run python paper/export_dashboard.py
"""

from __future__ import annotations

import bisect
import json
import logging
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from survival.app import build_data
from survival.config import Config, load
from survival.types import Instrument

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "paper" / "config.toml"
OUT = ROOT / "paper" / "dashboard"

GROUPS: dict[str, str] = {
    "crypto": "Crypto",
    "stock": "Stocks & ETFs",
    "etf": "Stocks & ETFs",
    "commodity": "Commodities",
    "fx": "FX",
}

log = logging.getLogger("export")


@dataclass(frozen=True)
class TradeRow:
    """One closed trade, P&L after entry and exit fees."""

    id: int
    symbol: str
    group: str
    strategy: str
    direction: str
    qty: float
    entry: float
    exit: float
    pnl: float
    opened_at: str
    closed_at: str
    reason: str


@dataclass(frozen=True)
class PositionRow:
    """One open position, valued at the latest mid price."""

    symbol: str
    group: str
    strategy: str
    direction: str
    qty: float
    avg_price: float
    mark: float | None
    stop: float | None
    opened_at: str
    unrealized_pnl: float | None


@dataclass(frozen=True)
class HistoryRow:
    """The bot's state at the end of one cycle."""

    ts: str
    net_worth: float
    equity: float
    cash: float
    costs: float
    phase: str
    spy_value: (
        float | None
    )  # what $100 put into SPY at the bot's start was worth at this time
    hf_value: float | None  # the same for QAI, an ETF that tracks hedge fund returns


def group_of(by_symbol: dict[str, Instrument], symbol: str) -> str:
    """Return the dashboard group (Crypto, Stocks & ETFs, ...) for a symbol."""
    inst = by_symbol.get(symbol)
    return GROUPS.get(inst.asset_class, "Other") if inst else "Other"


def strategy_of(conn: sqlite3.Connection, symbol: str, opened_at: str) -> str:
    """Which rule opened the position, from the reason on its opening fill."""
    row = conn.execute(
        "SELECT reason FROM fills WHERE symbol = ? AND ts = ? ORDER BY id LIMIT 1",
        (symbol, opened_at),
    ).fetchone()
    reason = str(row[0]) if row else ""
    if reason.startswith("momentum"):
        return "momentum"
    if reason.startswith("[fear]"):
        return "fear"
    return "breakout"


def read_trades(
    conn: sqlite3.Connection, by_symbol: dict[str, Instrument]
) -> list[TradeRow]:
    """Read every closed trade, oldest first."""
    rows = conn.execute(
        "SELECT id, symbol, direction, qty, entry, exit, pnl, opened_at, closed_at, reason FROM trades ORDER BY id"
    ).fetchall()
    return [
        TradeRow(
            r[0],
            r[1],
            group_of(by_symbol, r[1]),
            strategy_of(conn, r[1], r[7]),
            r[2],
            r[3],
            r[4],
            r[5],
            round(r[6], 4),
            r[7],
            r[8],
            r[9],
        )
        for r in rows
    ]


def mark_price(cfg: Config, inst: Instrument) -> float | None:
    """Fetch the current mid price, or None if the data provider fails."""
    try:
        return build_data(cfg).quote(inst, datetime.now(UTC)).mid
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        log.warning("quote %s failed: %s", inst.symbol, exc)
        return None


def read_positions(
    conn: sqlite3.Connection, cfg: Config, by_symbol: dict[str, Instrument]
) -> list[PositionRow]:
    """Read open positions and value each one; unrealized P&L is net of entry fees."""
    out: list[PositionRow] = []
    for symbol, qty, avg, stop, fees, opened in conn.execute(
        "SELECT symbol, qty, avg_price, stop, fees, opened_at FROM positions ORDER BY symbol"
    ).fetchall():
        inst = by_symbol.get(symbol)
        mark = mark_price(cfg, inst) if inst else None
        pnl = round(qty * (mark - avg) - fees, 4) if mark is not None else None
        out.append(
            PositionRow(
                symbol,
                group_of(by_symbol, symbol),
                strategy_of(conn, symbol, opened),
                "long" if qty > 0 else "short",
                abs(qty),
                avg,
                mark,
                stop,
                opened,
                pnl,
            )
        )
    return out


# Benchmarks: $100 bought at the bot's start, held. Neither pays a cost of living, unlike the bot.
BENCHMARKS: dict[str, str] = {"spy_value": "SPY", "hf_value": "QAI"}


def benchmark_prices(
    cfg: Config, born: datetime, now: datetime
) -> dict[str, list[tuple[float, float]]]:
    """(time, price) points per benchmark field from just before `born` up to now, oldest first.

    Daily closes are stamped at each bar's end; the latest live mid price is added as a final point.
    """
    data = build_data(cfg)
    days = (now - born).days + 10
    out: dict[str, list[tuple[float, float]]] = {}
    for field, symbol in BENCHMARKS.items():
        inst = Instrument(symbol, "etf", "yahoo", "paper")
        try:
            bars = [
                b
                for b in data.bars(inst, now, days)
                if b.start + b.seconds <= now.timestamp()
            ]
            points = [(float(b.start + b.seconds), b.close) for b in bars]
            points.append((now.timestamp(), data.quote(inst, now).mid))
            out[field] = sorted(points)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            log.warning("benchmark %s failed: %s", symbol, exc)
    return out


def value_at(
    points: list[tuple[float, float]], base: float, when: float
) -> float | None:
    """Value of $100 bought at `base` time, at time `when`, using the latest price at or before each time."""
    times = [t for t, _ in points]
    i0 = bisect.bisect_right(times, base) - 1
    i1 = bisect.bisect_right(times, when) - 1
    if i0 < 0 or i1 < 0 or points[i0][1] <= 0:
        return None
    return round(100 * points[i1][1] / points[i0][1], 4)


def read_history(
    conn: sqlite3.Connection,
    benchmarks: dict[str, list[tuple[float, float]]] | None = None,
) -> list[HistoryRow]:
    """Read the last snapshot of each UTC day, so the chart has one point per day, with benchmark values."""
    rows = conn.execute(
        "SELECT ts, net_worth, equity, cash, costs, phase FROM snapshots ORDER BY ts"
    ).fetchall()
    benchmarks = benchmarks or {}
    born = datetime.fromisoformat(rows[0][0]).timestamp() if rows else 0.0
    by_day: dict[str, HistoryRow] = {}
    for ts, nw, eq, cash, costs, phase in rows:
        when = datetime.fromisoformat(ts).timestamp()
        values = {
            f: value_at(benchmarks[f], born, when) if f in benchmarks else None
            for f in BENCHMARKS
        }
        by_day[ts[:10]] = HistoryRow(
            ts,
            round(nw, 4),
            round(eq, 4),
            round(cash, 4),
            round(costs, 4),
            phase,
            values["spy_value"],
            values["hf_value"],
        )
    return list(by_day.values())


def write(
    name: str,
    rows: list[TradeRow] | list[PositionRow] | list[HistoryRow],
    meta: list[dict[str, str]],
) -> None:
    """Write one dashboard file as {rows, meta}."""
    payload = {"rows": [asdict(r) for r in rows], "meta": meta}
    (OUT / name).write_text(json.dumps(payload, indent=1))


def main() -> None:
    """Export all three files."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load(CONFIG)
    by_symbol = {i.symbol: i for i in cfg.instruments}
    db = (ROOT / cfg.db_path).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = [
        {
            "label": "export_dashboard.py",
            "value": Path(__file__).read_text(),
            "type": "code",
            "lang": "python",
        },
        {
            "label": "Input",
            "value": "paper/survival.sqlite in github.com/addyajjiboina/survival-trading-bot",
        },
        {"label": "Exported", "value": datetime.now(UTC).isoformat(timespec="seconds")},
    ]
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        write("trades.json", read_trades(conn, by_symbol), meta)
        write("positions.json", read_positions(conn, cfg, by_symbol), meta)
        first = conn.execute("SELECT MIN(ts) FROM snapshots").fetchone()[0]
        now = datetime.now(UTC)
        bench = (
            benchmark_prices(cfg, datetime.fromisoformat(first), now) if first else {}
        )
        write("history.json", read_history(conn, bench), meta)
    finally:
        conn.close()
    log.info("wrote %s", ", ".join(p.name for p in sorted(OUT.glob("*.json"))))


if __name__ == "__main__":
    main()
