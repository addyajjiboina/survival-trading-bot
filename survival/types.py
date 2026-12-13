"""Plain data types shared by every module."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

ASSET_CLASSES = {"crypto", "stock", "etf", "commodity", "fx", "index"}


@dataclass(frozen=True)
class Instrument:
    """One tradable thing. `symbol` is the bot's own name; data and broker may spell it differently."""

    symbol: str
    asset_class: str
    data: str  # data provider name: coinbase | yahoo | any registered provider
    broker: str  # broker name: paper | manual | coinbase | alpaca | any registered broker
    data_symbol: str = ""
    broker_symbol: str = ""
    shortable: bool = False  # can the bot sell it short here? (perps, futures, margin stocks)
    margin: bool = False  # can a position be larger than the cash it ties up? False = cash-only spot account
    fee_rate: float = 0.001  # per side, used by paper/manual accounting and backtests
    slippage: float = 0.0005  # per side, paper/backtest only
    qty_step: float = 0.0  # 0 = any size; 1 = whole units (shares you can't split)
    min_order: float = 5.0  # smallest order in quote currency
    tradable: bool = True  # False = a data feed strategies read (VIX, a sentiment index); the bot never trades it
    stale_days: float | None = None  # overrides Config.stale_days for this instrument (e.g. 2 for 24/7 crypto)

    def __post_init__(self) -> None:
        if self.asset_class not in ASSET_CLASSES:
            raise ValueError(f"{self.symbol}: asset_class must be one of {sorted(ASSET_CLASSES)}")

    @property
    def data_id(self) -> str:
        return self.data_symbol or self.symbol

    @property
    def broker_id(self) -> str:
        return self.broker_symbol or self.symbol


@dataclass(frozen=True)
class Bar:
    start: int  # unix seconds, period start
    open: float
    high: float
    low: float
    close: float
    seconds: int = 86400


@dataclass(frozen=True)
class Quote:
    symbol: str
    bid: float
    ask: float
    ts: datetime

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


@dataclass(frozen=True)
class OrderRequest:
    instrument: Instrument
    side: str  # buy | sell
    qty: float
    reason: str
    client_id: str


@dataclass
class OrderResult:
    status: str  # filled | rejected | pending
    filled_qty: float = 0.0
    avg_price: float = 0.0
    fee: float = 0.0
    broker_order_id: str = ""
    message: str = ""
    raw: dict = field(default_factory=dict)
