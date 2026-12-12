"""The bot's own books in SQLite: cash, signed positions (long > 0, short < 0), fills, costs of living, trades.

equity    = cash + sum(qty * price)
net worth = equity - every cost charged so far (the burn plus any recorded real costs)
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from survival.life.burn import CostOfLiving

EPS = 1e-12

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
    qty REAL NOT NULL, price REAL NOT NULL, fee REAL NOT NULL, reason TEXT NOT NULL,
    broker TEXT NOT NULL, broker_order_id TEXT, client_id TEXT
);
CREATE TABLE IF NOT EXISTS positions (
    symbol TEXT PRIMARY KEY, qty REAL NOT NULL, avg_price REAL NOT NULL, stop REAL,
    fees REAL NOT NULL DEFAULT 0, opened_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, amount REAL NOT NULL, kind TEXT NOT NULL, note TEXT
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, direction TEXT NOT NULL, qty REAL NOT NULL,
    entry REAL NOT NULL, exit REAL NOT NULL, pnl REAL NOT NULL, opened_at TEXT NOT NULL, closed_at TEXT NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    ts TEXT NOT NULL, equity REAL NOT NULL, net_worth REAL NOT NULL, cash REAL NOT NULL, costs REAL NOT NULL,
    pressure REAL NOT NULL, phase TEXT NOT NULL
);
"""


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float
    stop: float | None
    fees: float
    opened_at: str

    @property
    def direction(self) -> int:
        return 1 if self.qty > 0 else -1


def _sign(x: float) -> int:
    return 1 if x > 0 else -1


class Ledger:
    def __init__(self, path: Path | str, starting_capital: float, born: datetime | None = None):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        if self.get("starting_capital") is None:
            born = born or datetime.now(UTC)
            self.set("starting_capital", repr(float(starting_capital)))
            self.set("cash", repr(float(starting_capital)))
            self.set("born", born.isoformat())
            self.set("last_burn_at", born.isoformat())
            self.set("peak_net_worth", repr(float(starting_capital)))
            self.set("dead", "0")

    # ---- meta ---------------------------------------------------------------------------------
    def get(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else row["value"]

    def set(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    @property
    def starting_capital(self) -> float:
        return float(self.get("starting_capital"))

    @property
    def born(self) -> datetime:
        return datetime.fromisoformat(self.get("born"))

    @property
    def cash(self) -> float:
        return float(self.get("cash"))

    @property
    def dead(self) -> bool:
        return self.get("dead") == "1"

    def mark_dead(self, when: datetime, why: str) -> None:
        self.set("dead", "1")
        self.set("died_at", when.isoformat())
        self.set("cause_of_death", why)

    # ---- positions and fills ------------------------------------------------------------------
    def positions(self) -> dict[str, Position]:
        rows = self.conn.execute("SELECT * FROM positions").fetchall()
        return {r["symbol"]: Position(r["symbol"], r["qty"], r["avg_price"], r["stop"], r["fees"], r["opened_at"]) for r in rows}

    def entry_reason(self, symbol: str) -> str | None:
        """The reason given on the fill that opened the current position in `symbol`, if any."""
        pos = self.positions().get(symbol)
        if pos is None:
            return None
        row = self.conn.execute(
            "SELECT reason FROM fills WHERE symbol = ? AND ts = ? ORDER BY id LIMIT 1", (symbol, pos.opened_at)
        ).fetchone()
        return row["reason"] if row else None

    def set_stop(self, symbol: str, stop: float | None) -> None:
        self.conn.execute("UPDATE positions SET stop = ? WHERE symbol = ?", (stop, symbol))

    def apply_fill(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        fee: float,
        reason: str,
        broker: str,
        ts: datetime,
        broker_order_id: str = "",
        client_id: str = "",
        stop: float | None = None,
    ) -> float:
        """Book one fill. Returns the net P&L of any position it closed (0 when it only opens or adds)."""
        if qty <= 0 or price <= 0:
            raise ValueError("fill qty and price must be positive")
        signed = qty if side == "buy" else -qty
        stamp = ts.isoformat()
        self.conn.execute("BEGIN")
        try:
            self.conn.execute(
                "INSERT INTO fills (ts, symbol, side, qty, price, fee, reason, broker, broker_order_id, client_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (stamp, symbol, side, qty, price, fee, reason, broker, broker_order_id, client_id),
            )
            self.set("cash", repr(self.cash - signed * price - fee))
            pos = self.positions().get(symbol)
            old = pos.qty if pos else 0.0
            new = old + signed
            realized = 0.0
            if abs(old) < EPS or _sign(old) == _sign(signed):
                total = abs(old) + qty
                avg = ((abs(old) * pos.avg_price) if pos else 0.0) + qty * price
                fees = (pos.fees if pos else 0.0) + fee
                self.conn.execute(
                    "INSERT INTO positions (symbol, qty, avg_price, stop, fees, opened_at) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(symbol) DO UPDATE SET qty = excluded.qty, avg_price = excluded.avg_price, "
                    "fees = excluded.fees, stop = COALESCE(excluded.stop, positions.stop)",
                    (symbol, new, avg / total, stop, fees, pos.opened_at if pos else stamp),
                )
            else:
                closing = min(qty, abs(old))
                share = closing / abs(old)
                entry_fee = pos.fees * share
                exit_fee = fee * (closing / qty)
                realized = closing * (price - pos.avg_price) * _sign(old) - entry_fee - exit_fee
                self.conn.execute(
                    "INSERT INTO trades (symbol, direction, qty, entry, exit, pnl, opened_at, closed_at, reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (symbol, "long" if old > 0 else "short", closing, pos.avg_price, price, realized, pos.opened_at, stamp, reason),
                )
                if abs(new) < EPS:
                    self.conn.execute("DELETE FROM positions WHERE symbol = ?", (symbol,))
                elif _sign(new) == _sign(old):
                    self.conn.execute(
                        "UPDATE positions SET qty = ?, fees = ? WHERE symbol = ?", (new, pos.fees - entry_fee, symbol)
                    )
                else:  # flipped through zero: the remainder opens a new position at this price
                    self.conn.execute(
                        "UPDATE positions SET qty = ?, avg_price = ?, fees = ?, stop = ?, opened_at = ? WHERE symbol = ?",
                        (new, price, fee - exit_fee, stop, stamp, symbol),
                    )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return realized

    # ---- costs of living ----------------------------------------------------------------------
    def record_cost(self, amount: float, kind: str, ts: datetime, note: str = "") -> None:
        if amount:
            self.conn.execute(
                "INSERT INTO costs (ts, amount, kind, note) VALUES (?, ?, ?, ?)", (ts.isoformat(), amount, kind, note)
            )

    def accrue_burn(self, living: CostOfLiving, now: datetime) -> float:
        last = datetime.fromisoformat(self.get("last_burn_at"))
        amount = living.cost_between(last, now)
        if now > last:
            self.record_cost(amount, "burn", now)
            self.set("last_burn_at", now.isoformat())
        return amount

    def costs_total(self) -> float:
        row = self.conn.execute("SELECT COALESCE(SUM(amount), 0) AS s FROM costs").fetchone()
        return float(row["s"])

    # ---- valuation ----------------------------------------------------------------------------
    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(p.qty * prices.get(s, p.avg_price) for s, p in self.positions().items())

    def net_worth(self, prices: dict[str, float]) -> float:
        return self.equity(prices) - self.costs_total()

    def gross_exposure(self, prices: dict[str, float]) -> float:
        return sum(abs(p.qty * prices.get(s, p.avg_price)) for s, p in self.positions().items())

    def snapshot(self, ts: datetime, prices: dict[str, float], pressure: float, phase: str) -> None:
        eq = self.equity(prices)
        nw = eq - self.costs_total()
        self.conn.execute(
            "INSERT INTO snapshots (ts, equity, net_worth, cash, costs, pressure, phase) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ts.isoformat(), eq, nw, self.cash, self.costs_total(), pressure, phase),
        )
        if nw > float(self.get("peak_net_worth")):
            self.set("peak_net_worth", repr(nw))

    def trades(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM trades ORDER BY id").fetchall()]

    def close(self) -> None:
        self.conn.close()
