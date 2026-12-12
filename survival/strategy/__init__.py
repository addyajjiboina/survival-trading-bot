"""Strategies turn daily bars into entry signals and exit decisions. Bring your own.

`load_strategy` picks one from the config's [strategy] name:
    name = "breakout"                          a built-in strategy
    name = "strategies/sma_cross.py:SmaCross"  a class in a .py file (path relative to where you run the bot)
    name = "my_package.momentum:Momentum"      a class in an importable module
The class is called with the StrategyConfig, so its own settings can live under [strategy.params].
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

from survival.config import StrategyConfig
from survival.strategy.base import Signal, Strategy, average_true_range, completed, rsi, sma
from survival.strategy.breakout import Breakout, View, view

BUILTIN = {"breakout": Breakout}


def load_strategy(cfg: StrategyConfig) -> Strategy:
    name = cfg.name
    if name in BUILTIN:
        return BUILTIN[name](cfg)
    if ":" not in name:
        raise ValueError(f"unknown strategy {name!r}: use a built-in ({', '.join(BUILTIN)}) or 'module:Class' / 'file.py:Class'")
    target, cls_name = name.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target).resolve()
        spec = importlib.util.spec_from_file_location(f"survival_user_strategy_{path.stem}", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load strategy file {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    strategy = getattr(module, cls_name)(cfg)
    for attr in ("history_days", "signals", "exit_due"):
        if not hasattr(strategy, attr):
            raise TypeError(f"{name} is missing {attr!r}; see survival/strategy/base.py for the contract")
    return strategy


__all__ = ["Breakout", "BUILTIN", "Signal", "Strategy", "View", "average_true_range", "completed", "load_strategy", "rsi",
           "sma", "view"]
