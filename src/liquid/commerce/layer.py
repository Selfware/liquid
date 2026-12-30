"""One read-only entry point for any shop, whatever protocol it speaks.

:class:`CommerceLayer` asks its adapters in order — UCP first, then the non-UCP readers
(WooCommerce Store API today) — and uses the first one whose probe is ready. Callers only
see :class:`~liquid.commerce.offer.ChannelProbe` and
:class:`~liquid.commerce.offer.CatalogResult`; adding an adapter changes no calling code::

    async with CommerceHTTP() as http:
        layer = CommerceLayer.default(http)
        probe = await layer.probe("shop.example.com")     # never raises for shop problems
        result = await layer.search("shop.example.com", CatalogQuery(text="desk lamp"))

An adapter is any object with ``name``, ``async probe(domain)`` and
``async search(domain, query, probe)`` (:class:`CommerceAdapter`).

There is no buy, cart, checkout or order method anywhere in this package.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from liquid.commerce.net import ChannelError, CommerceHTTP, check_url, normalize_domain
from liquid.commerce.offer import CatalogQuery, CatalogResult, ChannelProbe
from liquid.commerce.ucp import UCPAdapter
from liquid.commerce.woocommerce import WooCommerceAdapter

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# A probe status that means "this adapter does not apply — ask the next one".
_TRY_NEXT = frozenset({"no_protocol", "unsupported_version", "invalid_response", "error"})


@runtime_checkable
class CommerceAdapter(Protocol):
    name: str

    async def probe(self, domain: str) -> ChannelProbe: ...

    async def search(self, domain: str, query: CatalogQuery, probe: ChannelProbe | None = None) -> CatalogResult: ...


def _now() -> datetime:
    return datetime.now(UTC)


class CommerceLayer:
    def __init__(
        self,
        adapters: Iterable[CommerceAdapter],
        *,
        closed_hosts: Iterable[str] = (),
        now: Callable[[], datetime] = _now,
    ) -> None:
        self.adapters: list[CommerceAdapter] = list(adapters)
        self.closed_hosts = tuple(closed_hosts)
        self.now = now

    @classmethod
    def default(
        cls,
        http: CommerceHTTP,
        *,
        platforms: Iterable[str] = (),
        prefer: Iterable[str] = ("mcp", "rest"),
        agent_profile: str | None = None,
        operations: Iterable[str] | None = None,
    ) -> CommerceLayer:
        """UCP (MCP + REST), then WooCommerce. ``operations`` can only narrow the read lists."""
        return cls(
            [
                UCPAdapter(
                    http, platforms=platforms, prefer=prefer, agent_profile=agent_profile, operations=operations
                ),
                WooCommerceAdapter(http, operations=operations),
            ],
            closed_hosts=http.closed_hosts,
        )

    def register(self, adapter: CommerceAdapter) -> None:
        """Add a non-UCP reader after the existing ones."""
        self.adapters.append(adapter)

    async def probe(self, domain: str) -> ChannelProbe:
        probe, _ = await self._probe(domain)
        return probe

    async def search(self, domain: str, query: CatalogQuery) -> CatalogResult:
        probe, adapter = await self._probe(domain)
        if adapter is None or not probe.ready:
            return CatalogResult(domain=probe.domain, probe=probe)
        return await adapter.search(probe.domain, query, probe)

    async def _probe(self, domain: str) -> tuple[ChannelProbe, CommerceAdapter | None]:
        started = time.monotonic()
        try:
            host = normalize_domain(domain)
            check_url(f"https://{host}/", self.closed_hosts)  # closed hosts: before any DNS
        except ChannelError as e:
            return self._final(str(domain)[:253], e.status, started, reason=e.code), None
        attempts: list[dict] = []
        for adapter in self.adapters:
            probe = await adapter.probe(host)
            attempts.append({"adapter": adapter.name, "status": probe.status, "reason": probe.reason})
            if probe.ready:
                return self._merge(probe, attempts, started), adapter
            if probe.status not in _TRY_NEXT:
                # refused, closed, robots, challenge, busy, unreachable: stop, don't probe around it
                return self._merge(probe, attempts, started), None
        status = "unsupported_version" if any(a["status"] == "unsupported_version" for a in attempts) else "no_protocol"
        reason = "no_adapters" if not attempts else "no_supported_protocol"
        return self._final(host, status, started, reason=reason, attempts=attempts), None

    def _merge(self, probe: ChannelProbe, attempts: list[dict], started: float, **override: object) -> ChannelProbe:
        return probe.model_copy(
            update={"attempts": attempts, "duration_ms": int((time.monotonic() - started) * 1000), **override}
        )

    def _final(self, domain: str, status: str, started: float, **fields: object) -> ChannelProbe:
        return ChannelProbe(
            domain=domain,
            status=status,  # type: ignore[arg-type]
            checked_at=self.now(),
            duration_ms=int((time.monotonic() - started) * 1000),
            **fields,  # type: ignore[arg-type]
        )
