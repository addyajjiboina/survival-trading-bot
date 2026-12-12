"""Builds a bot from a config. To add a wallet or data source, add a factory to BROKERS or PROVIDERS."""

from __future__ import annotations

import logging
from typing import Callable

from survival.bot import Bot
from survival.brokers.manual import ManualBroker
from survival.brokers.paper import PaperBroker
from survival.config import Config
from survival.data.base import DataRouter
from survival.data.coinbase import CoinbasePublic
from survival.data.feargreed import FearGreed
from survival.data.yahoo import Yahoo
from survival.ledger import Ledger
from survival.notify import Notifier, TelegramNotifier

log = logging.getLogger("survival")


def _coinbase(cfg: Config, notifier: Notifier):
    from survival.brokers.coinbase import CoinbaseBroker

    return CoinbaseBroker(cfg.secrets.coinbase_key, cfg.secrets.coinbase_secret)


def _alpaca(cfg: Config, notifier: Notifier):
    from survival.brokers.alpaca import AlpacaBroker

    return AlpacaBroker(cfg.secrets.alpaca_key_id, cfg.secrets.alpaca_secret, paper=cfg.secrets.alpaca_paper)


# name -> factory(cfg, notifier). Live brokers are only built in live mode, and only if an instrument uses them.
BROKERS: dict[str, Callable] = {
    "paper": lambda cfg, n: PaperBroker(),
    "manual": lambda cfg, n: ManualBroker(n),
    "coinbase": _coinbase,
    "alpaca": _alpaca,
}

PROVIDERS: dict[str, Callable] = {
    "coinbase": CoinbasePublic,
    "yahoo": Yahoo,
    "feargreed": FearGreed,
}


def notifier_for(cfg: Config) -> Notifier:
    if cfg.secrets.telegram_token and cfg.secrets.telegram_chat_id:
        return TelegramNotifier(cfg.secrets.telegram_token, cfg.secrets.telegram_chat_id)
    log.info("Telegram not configured; messages go to the log only.")
    return Notifier()


def build_brokers(cfg: Config, notifier: Notifier) -> dict:
    names = {"paper"} | ({i.broker for i in cfg.instruments} if cfg.live else set())
    brokers = {}
    for name in names:
        if name not in BROKERS:
            raise KeyError(f"unknown broker {name!r}; add it to survival/app.py BROKERS")
        brokers[name] = BROKERS[name](cfg, notifier)
    return brokers


def build_data(cfg: Config) -> DataRouter:
    providers = {}
    for name in {i.data for i in cfg.instruments}:
        if name not in PROVIDERS:
            raise KeyError(f"unknown data provider {name!r}; add it to survival/app.py PROVIDERS")
        providers[name] = PROVIDERS[name]()
    return DataRouter(providers)


def build_bot(cfg: Config) -> Bot:
    notifier = notifier_for(cfg)
    ledger = Ledger(cfg.db_path, cfg.starting_capital)
    if cfg.live:
        log.warning("LIVE MODE: real orders will be sent through %s", sorted({i.broker for i in cfg.instruments}))
    else:
        log.warning("PAPER MODE: every order is simulated, whatever broker the instruments name.")
    return Bot(cfg, ledger, build_data(cfg), build_brokers(cfg, notifier), notifier)
