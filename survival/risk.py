"""Position sizing: the instinct picks how much to risk, and these limits decide how much it is allowed to.

qty = (net worth * risk %) / distance to the stop, then cut to:
- one position's notional <= net worth * max_position_fraction
- all positions' notional  <= net worth * max_gross_exposure
- cash-only (margin = false) accounts: notional + fee <= cash
- whole units where qty_step says so; nothing below the instrument's min_order
Shorts need an instrument with shortable = true and margin = true.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from survival.config import InstinctConfig
from survival.life.instinct import LifeState
from survival.types import Instrument


@dataclass(frozen=True)
class Sizing:
    qty: float
    notional: float
    risk: float
    reason: str

    @property
    def ok(self) -> bool:
        return self.qty > 0


def _skip(reason: str) -> Sizing:
    return Sizing(0.0, 0.0, 0.0, reason)


def size_entry(
    inst: Instrument,
    direction: int,
    price: float,
    stop: float,
    state: LifeState,
    cfg: InstinctConfig,
    cash: float,
    gross_exposure: float,
    open_positions: int,
    scale: float = 1.0,
) -> Sizing:
    if state.dead:
        return _skip("dead")
    if open_positions >= cfg.max_positions:
        return _skip("max positions reached")
    if direction < 0 and not (inst.shortable and inst.margin):
        return _skip("not shortable here")
    distance = abs(price - stop)
    if price <= 0 or distance <= 0 or (direction > 0 and stop >= price) or (direction < 0 and stop <= price):
        return _skip("stop is on the wrong side of the price")
    # `scale` lets a strategy size a trade down (or up) from the instinct's risk, still under max_risk_pct.
    risk_dollars = state.net_worth * min(state.risk_pct * max(scale, 0.0), cfg.max_risk_pct) / 100
    if risk_dollars <= 0:
        return _skip("strategy scaled this trade to zero")
    notional = risk_dollars / distance * price
    notional = min(notional, state.net_worth * cfg.max_position_fraction)
    room = max(0.0, state.net_worth * cfg.max_gross_exposure - gross_exposure)
    if room <= 0:
        return _skip("no room under max_gross_exposure")
    notional = min(notional, room)
    if not inst.margin:
        if cash <= 0:
            return _skip("no cash left (cash-only account)")
        notional = min(notional, cash / (1 + inst.fee_rate))
    qty = notional / price
    if inst.qty_step > 0:
        qty = math.floor(qty / inst.qty_step + 1e-9) * inst.qty_step
    notional = qty * price
    if qty <= 0 or notional < inst.min_order:
        return _skip(f"size {notional:.2f} is below the minimum order {inst.min_order}")
    return Sizing(qty, notional, qty * distance, "ok")
