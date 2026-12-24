"""Request pacing — a concurrency cap plus a fixed minimum gap between requests.

The header-driven :class:`~liquid.sync.rate_limiter.RateLimiter` only throttles
once an API *tells* it the budget (``X-RateLimit-*``). Plenty of real APIs never
send those headers yet still reject parallel or back-to-back calls (Mercado
Público / ChileCompra answers concurrent requests with a ``10500`` error). A
:class:`RequestPacer` enforces the declared politeness up front, with no header
needed:

- ``max_concurrency`` caps how many requests are in flight at once (``1`` is a
  strict sequential mode; ``None`` = unlimited);
- ``min_interval_seconds`` is the minimum time between the *starts* of two
  consecutive requests that go through the pacer.

One pacer is shared by every request to the same adapter (the client keeps one
per adapter), so separate ``fetch`` calls, sync pages and HTML detail pages all
queue through the same gate.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from liquid.models.schema import RateLimits


class RequestPacer:
    """Concurrency cap + minimum start-to-start interval for outbound requests."""

    def __init__(
        self,
        *,
        max_concurrency: int | None = None,
        min_interval_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_concurrency is not None and max_concurrency < 1:
            msg = f"max_concurrency must be >= 1 or None, got {max_concurrency}"
            raise ValueError(msg)
        if min_interval_seconds < 0:
            msg = f"min_interval_seconds must be >= 0, got {min_interval_seconds}"
            raise ValueError(msg)
        self.max_concurrency = max_concurrency
        self.min_interval_seconds = float(min_interval_seconds)
        self._clock = clock
        self._sleep = sleep
        self._sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        self._start_lock = asyncio.Lock()
        self._next_start: float | None = None

    @classmethod
    def from_rate_limits(cls, limits: RateLimits | None) -> RequestPacer | None:
        """Build a pacer from a schema's declared limits, or ``None`` if nothing is declared."""
        if limits is None:
            return None
        interval = limits.min_interval_seconds or 0.0
        if limits.max_concurrency is None and interval <= 0:
            return None
        return cls(max_concurrency=limits.max_concurrency, min_interval_seconds=interval)

    @property
    def active(self) -> bool:
        return self._sem is not None or self.min_interval_seconds > 0

    async def _wait_for_turn(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        # Serialize the start bookkeeping so N waiters get N distinct slots.
        async with self._start_lock:
            now = self._clock()
            start = now if self._next_start is None else max(now, self._next_start)
            self._next_start = start + self.min_interval_seconds
        delay = start - now
        if delay > 0:
            await self._sleep(delay)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """Hold one request slot: waits for concurrency and the minimum gap."""
        if self._sem is None:
            await self._wait_for_turn()
            yield
            return
        async with self._sem:
            await self._wait_for_turn()
            yield
