"""Load config.toml (settings) and the environment (secrets). Secrets never live in the TOML file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from survival.types import Instrument

LIVE_CONFIRM_PHRASE = "I_UNDERSTAND_REAL_MONEY"


@dataclass
class BurnConfig:
    base_per_day: float = 0.10  # cost of living on day 0, in quote currency
    escalation: str = "weekly"  # none | daily | weekly | monthly
    rate: float = 0.10  # growth per period (0.10 = +10%)
    mode: str = "compound"  # compound | linear

    def __post_init__(self) -> None:
        if self.escalation not in {"none", "daily", "weekly", "monthly"}:
            raise ValueError("life.burn.escalation must be none, daily, weekly or monthly")
        if self.mode not in {"compound", "linear"}:
            raise ValueError("life.burn.mode must be compound or linear")
        if self.base_per_day < 0 or self.rate < 0:
            raise ValueError("life.burn values cannot be negative")


@dataclass
class InstinctConfig:
    death_line: float = 10.0  # net worth at or below this is death
    comfort_runway_days: float = 180.0  # runway at or above this means no pressure
    base_risk_pct: float = 1.0  # % of net worth risked per trade with no pressure
    max_size_multiplier: float = 3.0  # risk multiplier at full pressure
    max_risk_pct: float = 5.0  # hard cap per trade, whatever the pressure
    max_position_fraction: float = 0.5  # one position's notional vs net worth
    max_gross_exposure: float = 1.5  # all positions' notional vs net worth
    max_positions: int = 6


@dataclass
class StrategyConfig:
    # "breakout" (built in), "path/to/file.py:ClassName", or "module.path:ClassName". See survival/strategy/__init__.py.
    name: str = "breakout"
    # settings used by the built-in breakout
    entry_days: int = 20
    exit_days: int = 10
    trend_days: int = 100
    stop_atr: float = 2.0
    regime: str = "self"  # "self" = each market's own trend average, or a symbol such as "BTC-USD"
    # anything your own strategy needs: [strategy.params] in config.toml
    params: dict = field(default_factory=dict)


@dataclass
class Secrets:
    telegram_token: str = ""
    telegram_chat_id: str = ""
    coinbase_key: str = ""
    coinbase_secret: str = ""
    alpaca_key_id: str = ""
    alpaca_secret: str = ""
    alpaca_paper: bool = True
    live_confirm: str = ""


@dataclass
class Config:
    mode: str = "paper"
    starting_capital: float = 50.0
    db_path: Path = Path("data/survival.sqlite")
    kill_file: Path = Path("data/KILL")
    cycle_seconds: float = 60.0
    eval_minute: int = 5  # daily strategy run, minutes after 00:00 UTC (daily candles close at midnight UTC)
    stale_days: float = 5.0  # a market whose newest completed daily bar ended longer ago than this is left out
    burn: BurnConfig = field(default_factory=BurnConfig)
    instinct: InstinctConfig = field(default_factory=InstinctConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    instruments: list[Instrument] = field(default_factory=list)
    secrets: Secrets = field(default_factory=Secrets)

    @property
    def live(self) -> bool:
        return self.mode == "live"

    def instrument(self, symbol: str) -> Instrument:
        for item in self.instruments:
            if item.symbol == symbol:
                return item
        raise KeyError(symbol)

    def check(self) -> None:
        if self.mode not in {"paper", "live"}:
            raise ValueError("mode must be paper or live")
        if self.live and self.secrets.live_confirm != LIVE_CONFIRM_PHRASE:
            raise ValueError(f"live mode needs SURVIVAL_LIVE_CONFIRM={LIVE_CONFIRM_PHRASE} in the environment")
        if self.stale_days <= 0 or any(i.stale_days is not None and i.stale_days <= 0 for i in self.instruments):
            raise ValueError("stale_days must be positive")
        if self.starting_capital <= self.instinct.death_line:
            raise ValueError("starting_capital must be above life.instinct.death_line")
        symbols = [i.symbol for i in self.instruments]
        if len(symbols) != len(set(symbols)):
            raise ValueError("instrument symbols must be unique")
        if not self.instruments:
            raise ValueError("add at least one [[instruments]] entry")


def _env_file(path: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        found[key.strip()] = value.strip().strip('"').strip("'")
    return found


def load_secrets(env_path: Path | None = None) -> Secrets:
    env = {**_env_file(env_path or Path(".env")), **os.environ}
    return Secrets(
        telegram_token=env.get("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=env.get("TELEGRAM_CHAT_ID", ""),
        coinbase_key=env.get("COINBASE_API_KEY", ""),
        coinbase_secret=env.get("COINBASE_API_SECRET", "").replace("\\n", "\n"),
        alpaca_key_id=env.get("ALPACA_KEY_ID", ""),
        alpaca_secret=env.get("ALPACA_SECRET_KEY", ""),
        alpaca_paper=env.get("ALPACA_PAPER", "true").strip().lower() not in {"0", "false", "no"},
        live_confirm=env.get("SURVIVAL_LIVE_CONFIRM", ""),
    )


def from_dict(raw: dict, secrets: Secrets | None = None) -> Config:
    life = raw.get("life", {})
    cfg = Config(
        mode=str(raw.get("mode", "paper")).lower(),
        starting_capital=float(raw.get("starting_capital", 50.0)),
        db_path=Path(raw.get("db_path", "data/survival.sqlite")),
        kill_file=Path(raw.get("kill_file", "data/KILL")),
        cycle_seconds=float(raw.get("cycle_seconds", 60.0)),
        eval_minute=int(raw.get("eval_minute", 5)),
        stale_days=float(raw.get("stale_days", 5.0)),
        burn=BurnConfig(**life.get("burn", {})),
        instinct=InstinctConfig(**life.get("instinct", {})),
        strategy=StrategyConfig(**raw.get("strategy", {})),
        instruments=[Instrument(**item) for item in raw.get("instruments", [])],
        secrets=secrets or Secrets(),
    )
    cfg.check()
    return cfg


def load(path: Path | str = "config.toml", env_path: Path | None = None) -> Config:
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    return from_dict(raw, load_secrets(env_path))
