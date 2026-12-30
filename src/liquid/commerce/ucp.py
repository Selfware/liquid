"""UCP adapter — read a shop's catalog over its declared MCP **or** REST binding.

1. ``GET https://<shop>/.well-known/ucp`` with **no** redirects and a 128 KB limit.
2. Version negotiation: the highest version the shop offers (profile and service entries)
   that we support — ``2026-01-23``, ``2026-04-08``, ``2026-08-25``. Both profile forms are
   read: the list form (``"dev.ucp.shopping": [{"transport": "mcp", "endpoint": …}]``) and
   the older nested form (``"dev.ucp.shopping": {"rest": {"endpoint": …}, "mcp": {…}}``).
3. The ``endpoint`` must sit on the shop's own domain (or a subdomain) or on an explicitly
   allowlisted platform domain; anything else is ``foreign_endpoint``. Schema URLs from the
   profile are never fetched.
4. Only operations in :data:`READ_OPERATIONS` are reachable — catalog search, lookup and
   product detail (plus MCP ``tools/list``). ``complete_checkout``, ``create_checkout``,
   carts, orders and any other method are refused before anything is sent; settings can
   only narrow the list.
5. MCP calls are plain JSON-RPC ``tools/call`` over HTTPS through the same guarded client
   (results unwrapped the way :mod:`liquid.transport.mcp_driver` does: ``structuredContent``
   first, then JSON text blocks). REST calls are ``POST {endpoint}/catalog/search`` etc.

Shop text is data, never instructions: only typed fields reach the ``Offer``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from liquid.commerce.catalog import parse_ucp_catalog, policies_of
from liquid.commerce.net import (
    ChannelError,
    CommerceHTTP,
    Fetched,
    check_url,
    ensure_read_only,
    narrow,
    site_of,
    within,
)
from liquid.commerce.offer import CatalogQuery, CatalogResult, ChannelProbe, Provenance
from liquid.exceptions import BotChallengeError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

SOURCE = "ucp_merchant"
SERVICE = "dev.ucp.shopping"
PROFILE_PATH = "/.well-known/ucp"
PROFILE_MAX_BYTES = 128 * 1024
CATALOG_MAX_BYTES = 1_000_000
SUPPORTED_VERSIONS: tuple[str, ...] = ("2026-01-23", "2026-04-08", "2026-08-25")
TRANSPORTS = ("mcp", "rest")

# Closed allowlist. Extending it needs a code change with a test — never configuration.
READ_OPERATIONS: frozenset[str] = frozenset({"tools/list", "search_catalog", "lookup_catalog", "get_product"})
REST_PATHS: dict[str, str] = {
    "search_catalog": "/catalog/search",
    "lookup_catalog": "/catalog/lookup",
    "get_product": "/catalog/product",
}
PROFILE_TTL_MIN, PROFILE_TTL_MAX, PROFILE_TTL_DEFAULT = 60, 3600, 300
SEARCH_LIMIT_MAX = 50


@dataclass(frozen=True)
class Binding:
    transport: str  # "mcp" | "rest"
    endpoint: str
    version: str


@dataclass(frozen=True)
class UCPProfile:
    version: str  # negotiated
    binding: Binding
    offered_versions: tuple[str, ...]
    capabilities: frozenset[str] = field(default_factory=frozenset)


def _entries(services: Any) -> list[tuple[str, str, str | None]]:
    """(transport, endpoint, version) for every ``dev.ucp.shopping`` binding, both profile forms."""
    raw = services.get(SERVICE) if isinstance(services, dict) else None
    found: list[tuple[str, str, str | None]] = []
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            transport = entry.get("transport")
            endpoint = entry.get("endpoint")
            if not endpoint and isinstance(entry.get(transport), dict):  # {"transport": "mcp", "mcp": {...}}
                endpoint = entry[transport].get("endpoint")
            if isinstance(transport, str) and isinstance(endpoint, str) and endpoint:
                found.append((transport, endpoint, _str(entry.get("version"))))
    elif isinstance(raw, dict):  # older nested form: {"version", "rest": {...}, "mcp": {...}}
        version = _str(raw.get("version"))
        for transport in TRANSPORTS:
            nested = raw.get(transport)
            if isinstance(nested, dict) and isinstance(nested.get("endpoint"), str) and nested["endpoint"]:
                found.append((transport, nested["endpoint"], _str(nested.get("version")) or version))
    return found


def _capabilities(raw: Any) -> frozenset[str]:
    if isinstance(raw, dict):
        return frozenset(k for k in raw if isinstance(k, str))
    if isinstance(raw, list):  # older form: [{"name": "dev.ucp.shopping.checkout", …}]
        return frozenset(c["name"] for c in raw if isinstance(c, dict) and isinstance(c.get("name"), str))
    return frozenset()


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def parse_profile(
    document: Any,
    shop_host: str,
    *,
    prefer: Iterable[str] = TRANSPORTS,
    platforms: Iterable[str] = (),
    supported: Iterable[str] = SUPPORTED_VERSIONS,
    closed_hosts: Iterable[str] = (),
) -> UCPProfile:
    """Negotiate a version and pick a binding. Raises :class:`ChannelError` with a probe status."""
    ucp = document.get("ucp") if isinstance(document, dict) else None
    if not isinstance(ucp, dict):
        raise ChannelError("not_a_ucp_profile", "invalid_response")
    profile_version = _str(ucp.get("version"))
    entries = _entries(ucp.get("services"))
    if not entries:
        raise ChannelError("no_shopping_service", "no_protocol")
    order = [t for t in prefer if t in TRANSPORTS]
    supported_set = set(supported)
    offered = tuple(sorted({v for v in [profile_version, *(e[2] for e in entries)] if v}))
    candidates = [
        Binding(transport, endpoint, version or profile_version or "")
        for transport, endpoint, version in entries
        if transport in order and (version or profile_version) in supported_set
    ]
    if not candidates:
        if any(t in order for t, _, _ in entries):
            raise ChannelError("no_common_version", "unsupported_version")
        raise ChannelError("no_supported_transport", "no_protocol")
    # Highest common version first, then the caller's transport preference.
    candidates.sort(key=lambda b: (b.version, -order.index(b.transport)), reverse=True)
    allowed_platforms = tuple(p.lower().strip(".") for p in platforms if p)
    shop_site = site_of(shop_host)
    for binding in candidates:
        host = check_url(binding.endpoint, closed_hosts)
        if within(host, shop_site) or any(within(host, p) for p in allowed_platforms):
            return UCPProfile(binding.version, binding, offered, _capabilities(ucp.get("capabilities")))
    raise ChannelError("foreign_endpoint", "foreign_endpoint")


def _max_age(cache_control: str) -> int:
    for part in (cache_control or "").lower().split(","):
        name, _, value = part.strip().partition("=")
        if name == "no-store":
            return PROFILE_TTL_MIN
        if name == "max-age" and value.strip().isdigit():
            return max(PROFILE_TTL_MIN, min(int(value), PROFILE_TTL_MAX))
    return PROFILE_TTL_DEFAULT


def _now() -> datetime:
    return datetime.now(UTC)


class UCPAdapter:
    """UCP shops, MCP or REST. Stateless per shop apart from a short profile cache."""

    name = "ucp"
    protocol = "ucp"

    def __init__(
        self,
        http: CommerceHTTP,
        *,
        prefer: Iterable[str] = TRANSPORTS,
        platforms: Iterable[str] = (),
        operations: Iterable[str] | None = None,
        agent_profile: str | None = None,
        now: Callable[[], datetime] = _now,
    ) -> None:
        self.http = http
        self.prefer = tuple(prefer)
        self.platforms = tuple(platforms)
        self.operations = narrow(READ_OPERATIONS, operations)
        self.agent_profile = agent_profile
        self.now = now
        self._profiles: dict[str, tuple[float, UCPProfile]] = {}
        self._rpc_id = 0

    # --- discovery -------------------------------------------------------------------

    async def profile(self, domain: str) -> UCPProfile:
        cached = self._profiles.get(domain)
        if cached and cached[0] > self.http.clock():
            return cached[1]
        fetched = await self.http.request(
            "GET",
            f"https://{domain}{PROFILE_PATH}",
            headers={"Accept": "application/json"},
            max_bytes=PROFILE_MAX_BYTES,
            redirects=0,  # a redirected profile is refused (SPEC §6)
        )
        if fetched.status in (404, 410):
            raise ChannelError("no_ucp_profile", "no_protocol")
        if fetched.status != 200:
            raise ChannelError(f"http_{fetched.status}", "error")
        profile = parse_profile(
            fetched.json(),
            domain,
            prefer=self.prefer,
            platforms=self.platforms,
            closed_hosts=self.http.closed_hosts,
        )
        ttl = _max_age(fetched.headers.get("cache-control", ""))
        self._profiles[domain] = (self.http.clock() + ttl, profile)
        return profile

    async def probe(self, domain: str) -> ChannelProbe:
        try:
            profile = await self.profile(domain)
        except ChannelError as e:
            return self._probe(domain, e.status, reason=e.code, retry_after=e.retry_after)
        except BotChallengeError as e:
            return self._probe(domain, "challenge", reason=f"challenge_{e.kind}")
        return self._probe(
            domain,
            "ready",
            transport=profile.binding.transport,
            ucp_version=profile.version,
            endpoint=profile.binding.endpoint,
        )

    def _probe(self, domain: str, status: str, **fields: Any) -> ChannelProbe:
        return ChannelProbe(
            domain=domain,
            status=status,  # type: ignore[arg-type]
            adapter=self.name,
            protocol=self.protocol if status == "ready" else None,
            checked_at=self.now(),
            **fields,
        )

    # --- calls ----------------------------------------------------------------------

    async def call(
        self, domain: str, operation: str, arguments: dict[str, Any] | None = None
    ) -> tuple[Any, Provenance]:
        """One read operation. Anything outside the closed allowlist never reaches the network."""
        ensure_read_only(operation, self.operations)
        profile = await self.profile(domain)
        if profile.binding.transport == "mcp":
            fetched, document = await self._mcp(profile, operation, arguments or {})
        else:
            if operation not in REST_PATHS:
                raise ChannelError("operation_not_on_rest", "error")
            fetched, document = await self._rest(profile, operation, arguments or {})
        provenance = Provenance(
            kind="ucp",
            url=fetched.url,
            tool=operation,
            fetched_at=self.now(),
            response_sha256=fetched.sha256,
            ucp_version=profile.version,
        )
        return document, provenance

    def _agent_headers(self) -> dict[str, str]:
        if not self.agent_profile:
            return {}
        return {"UCP-Agent": f'profile="{self.agent_profile}"'}

    async def _rest(self, profile: UCPProfile, operation: str, arguments: dict) -> tuple[Fetched, Any]:
        url = profile.binding.endpoint.rstrip("/") + REST_PATHS[operation]
        fetched = await self.http.request(
            "POST",
            url,
            json_body=arguments,
            headers={"Accept": "application/json", **self._agent_headers()},
            max_bytes=CATALOG_MAX_BYTES,
        )
        if fetched.status != 200:
            raise ChannelError(f"http_{fetched.status}", "error")
        return fetched, fetched.json()

    async def _mcp(self, profile: UCPProfile, operation: str, arguments: dict) -> tuple[Fetched, Any]:
        self._rpc_id += 1
        meta = {"ucp-agent": {"profile": self.agent_profile}} if self.agent_profile else None
        if operation == "tools/list":
            rpc: dict[str, Any] = {"jsonrpc": "2.0", "id": self._rpc_id, "method": "tools/list", "params": {}}
            if meta:
                rpc["params"] = {"_meta": meta}
        else:
            args = dict(arguments)
            if meta:
                args["meta"] = meta
            rpc = {
                "jsonrpc": "2.0",
                "id": self._rpc_id,
                "method": "tools/call",
                "params": {"name": operation, "arguments": args},
            }
        fetched = await self.http.request(
            "POST",
            profile.binding.endpoint,
            json_body=rpc,
            headers={"Accept": "application/json, text/event-stream", **self._agent_headers()},
            max_bytes=CATALOG_MAX_BYTES,
        )
        if fetched.status != 200:
            raise ChannelError(f"http_{fetched.status}", "error")
        answer = fetched.json()
        if not isinstance(answer, dict) or not isinstance(answer.get("result"), dict):
            raise ChannelError("rpc_error" if isinstance(answer, dict) else "bad_rpc_answer", "error")
        result = answer["result"]
        if operation == "tools/list":
            return fetched, result
        if result.get("isError"):
            raise ChannelError("tool_error", "error")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return fetched, structured
        return fetched, _text_document(result)

    # --- read operations -------------------------------------------------------------

    async def tools(self, domain: str) -> list[str]:
        document, _ = await self.call(domain, "tools/list")
        tools = document.get("tools") if isinstance(document, dict) else None
        return sorted({t["name"] for t in tools or [] if isinstance(t, dict) and isinstance(t.get("name"), str)})

    async def search(self, domain: str, query: CatalogQuery, probe: ChannelProbe | None = None) -> CatalogResult:
        probe = probe or await self.probe(domain)
        if not probe.ready:
            return CatalogResult(domain=domain, probe=probe)
        request = _search_request(query)
        profile = await self.profile(domain)
        arguments = {"catalog": request} if profile.binding.transport == "mcp" else request
        try:
            document, provenance = await self.call(domain, "search_catalog", arguments)
        except ChannelError as e:
            return CatalogResult(domain=domain, probe=probe, error=e.code)
        except BotChallengeError as e:
            return CatalogResult(domain=domain, probe=probe, error=f"challenge_{e.kind}")
        offers, rejected, cursor = parse_ucp_catalog(document, domain, query, provenance)
        return CatalogResult(
            domain=domain,
            probe=probe,
            offers=offers,
            rejected=rejected,
            policies=policies_of(document, domain),
            next_cursor=cursor,
        )


def _search_request(query: CatalogQuery) -> dict[str, Any]:
    context = {
        key: value
        for key, value in (
            ("address_country", query.country),
            ("address_region", query.region),
            ("currency", query.currency),
            ("language", query.language),
        )
        if value
    }
    request: dict[str, Any] = {"query": query.text, "pagination": {"limit": min(query.limit, SEARCH_LIMIT_MAX)}}
    if context:
        request["context"] = context
    return request


def _text_document(result: dict) -> Any:
    for part in result.get("content") or []:
        if isinstance(part, dict) and part.get("type") == "text":
            try:
                found = json.loads(part.get("text") or "")
            except (ValueError, RecursionError):
                continue
            if isinstance(found, dict):
                return found
    return {}
