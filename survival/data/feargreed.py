"""Crypto Fear & Greed Index from alternative.me: a daily sentiment gauge from 0 (extreme fear) to 100 (extreme greed).

Keyless and free. Each day's value is stamped 00:00 UTC of that day. The strategy's `completed()` only uses a bar
once its day has ended, so a value is acted on a day after its stamp: a little late, never early. Bars carry the
value as open, high, low and close. Meant for a data-only instrument (tradable = false), not for trading.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime

import httpx

from survival.data.http import get_json
from survival.types import Bar, Quote

URL = "https://api.alternative.me/fng/"


class FearGreed:
    """Market data provider for the Crypto Fear & Greed Index. The symbol is ignored: there is one index."""

    name = "feargreed"

    def __init__(
        self,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client or httpx.Client(timeout=20)
        self.sleep = sleep

    def _points(self, limit: int) -> list[tuple[int, float]]:
        """(day start in unix seconds, value) pairs, oldest first."""
        body = get_json(
            self.client, URL, {"limit": limit, "format": "json"}, sleep=self.sleep
        )
        error = (body.get("metadata") or {}).get("error")
        if error:
            raise ValueError(f"fear and greed index: {error}")
        points = {
            int(d["timestamp"]) // 86400 * 86400: float(d["value"])
            for d in body.get("data") or []
        }
        if not points:
            raise ValueError("fear and greed index returned no data")
        return sorted(points.items())

    def daily_bars(self, symbol: str, now: datetime, days: int) -> list[Bar]:
        """Daily index values up to `now`, oldest first."""
        cutoff = now.timestamp()
        return [Bar(ts, v, v, v, v) for ts, v in self._points(0) if ts <= cutoff][
            -days:
        ]

    def quote(self, symbol: str, now: datetime) -> Quote:
        """The latest published value."""
        _ts, value = self._points(1)[-1]
        return Quote(symbol, value, value, now)
