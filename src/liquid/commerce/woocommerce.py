"""WooCommerce Store API adapter — the first reader for shops without UCP.

Many independent shops run WooCommerce, whose Store API exposes the public catalog as open
JSON at ``/wp-json/wc/store/v1/products`` (the same data the storefront shows any visitor).
This adapter reads only that collection: no cart, checkout, account or batch routes are
reachable (:data:`READ_OPERATIONS`). Prices arrive as digit strings in the store's own minor
unit (``currency_minor_unit``) and are rescaled to ISO 4217 minor units exactly.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from liquid.commerce.catalog import parse_woocommerce_products
from liquid.commerce.net import ChannelError, CommerceHTTP, ensure_read_only, narrow
from liquid.commerce.offer import CatalogQuery, CatalogResult, ChannelProbe, Provenance
from liquid.exceptions import BotChallengeError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

PRODUCTS_PATH = "/wp-json/wc/store/v1/products"
CATALOG_MAX_BYTES = 1_000_000
PER_PAGE_MAX = 50
# Closed allowlist: the public product collection only.
READ_OPERATIONS: frozenset[str] = frozenset({"products"})


def _now() -> datetime:
    return datetime.now(UTC)


class WooCommerceAdapter:
    name = "woocommerce"
    protocol = "woocommerce_store_api"

    def __init__(
        self,
        http: CommerceHTTP,
        *,
        operations: Iterable[str] | None = None,
        now: Callable[[], datetime] = _now,
    ) -> None:
        self.http = http
        self.operations = narrow(READ_OPERATIONS, operations)
        self.now = now

    async def _get(self, domain: str, params: dict[str, Any]) -> tuple[Any, Provenance]:
        ensure_read_only("products", self.operations)
        query = "&".join(f"{k}={_quote(v)}" for k, v in params.items())
        url = f"https://{domain}{PRODUCTS_PATH}" + (f"?{query}" if query else "")
        fetched = await self.http.request(
            "GET", url, headers={"Accept": "application/json"}, max_bytes=CATALOG_MAX_BYTES
        )
        if fetched.status in (401, 403, 404, 410):
            raise ChannelError(f"http_{fetched.status}", "no_protocol")
        if fetched.status != 200:
            raise ChannelError(f"http_{fetched.status}", "error")
        if "json" not in fetched.content_type:
            raise ChannelError("not_json", "no_protocol")
        document = fetched.json()
        if not isinstance(document, list):
            raise ChannelError("not_a_store_api_list", "no_protocol")
        provenance = Provenance(
            kind="woocommerce_store_api",
            url=fetched.url,
            tool="products",
            fetched_at=self.now(),
            response_sha256=fetched.sha256,
        )
        return document, provenance

    async def probe(self, domain: str) -> ChannelProbe:
        try:
            await self._get(domain, {"per_page": 1})
        except ChannelError as e:
            return self._probe(domain, e.status, reason=e.code, retry_after=e.retry_after)
        except BotChallengeError as e:
            return self._probe(domain, "challenge", reason=f"challenge_{e.kind}")
        return self._probe(domain, "ready", transport="http", endpoint=f"https://{domain}{PRODUCTS_PATH}")

    def _probe(self, domain: str, status: str, **fields: Any) -> ChannelProbe:
        return ChannelProbe(
            domain=domain,
            status=status,  # type: ignore[arg-type]
            adapter=self.name,
            protocol=self.protocol if status == "ready" else None,
            checked_at=self.now(),
            **fields,
        )

    async def search(self, domain: str, query: CatalogQuery, probe: ChannelProbe | None = None) -> CatalogResult:
        probe = probe or await self.probe(domain)
        if not probe.ready:
            return CatalogResult(domain=domain, probe=probe)
        try:
            document, provenance = await self._get(
                domain, {"search": query.text, "per_page": min(query.limit, PER_PAGE_MAX)}
            )
        except ChannelError as e:
            return CatalogResult(domain=domain, probe=probe, error=e.code)
        except BotChallengeError as e:
            return CatalogResult(domain=domain, probe=probe, error=f"challenge_{e.kind}")
        offers, rejected = parse_woocommerce_products(document, domain, query, provenance)
        return CatalogResult(domain=domain, probe=probe, offers=offers, rejected=rejected)


def _quote(value: Any) -> str:
    return quote(str(value), safe="")
