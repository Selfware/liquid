"""A fake internet for the commerce layer: ``httpx.MockTransport`` + a fake resolver.

Requests arrive pinned to an IP, so routes are matched on the ``Host`` header (the name the
guard checked) plus method and path. Every request is logged; unknown routes answer 404.
"""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx

from liquid.commerce import CommerceHTTP

PUBLIC_IP = "93.184.216.34"
FIXED_NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)

Route = httpx.Response | Callable[[httpx.Request], httpx.Response]


@dataclass
class FakeNet:
    routes: dict[tuple[str, str, str], Route] = field(default_factory=dict)
    dns: dict[str, list[str]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)

    def add(self, method: str, host: str, path: str, route: Route) -> FakeNet:
        self.routes[(method, host, path)] = route
        return self

    def json(self, method: str, host: str, path: str, body: Any, status: int = 200, **headers: str) -> FakeNet:
        return self.add(method, host, path, httpx.Response(status, json=body, headers=headers))

    async def resolve(self, host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
        self.resolved.append(host)
        return [ipaddress.ip_address(ip) for ip in self.dns.get(host, [PUBLIC_IP])]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.headers["host"]
        route = self.routes.get((request.method, host, request.url.path))
        if route is None:
            return httpx.Response(404, text="not found")
        return route(request) if callable(route) else route

    def paths(self, *, include_robots: bool = False) -> list[str]:
        return [
            f"{r.method} {r.headers['host']}{r.url.path}"
            for r in self.requests
            if include_robots or r.url.path != "/robots.txt"
        ]

    def http(self, **kwargs: Any) -> CommerceHTTP:
        return CommerceHTTP(transport=httpx.MockTransport(self.handler), resolver=self.resolve, **kwargs)


def ucp_profile(
    version: str,
    bindings: list[tuple[str, str]],
    *,
    capabilities: tuple[str, ...] = ("dev.ucp.shopping.catalog.search",),
) -> dict[str, Any]:
    """Current list form: ``services["dev.ucp.shopping"] = [{transport, endpoint, …}]``."""
    return {
        "ucp": {
            "version": version,
            "services": {
                "dev.ucp.shopping": [
                    {
                        "version": version,
                        "spec": f"https://ucp.dev/{version}/specification/overview",
                        "transport": transport,
                        "endpoint": endpoint,
                        "schema": f"https://ucp.dev/{version}/services/shopping/{transport}.json",
                    }
                    for transport, endpoint in bindings
                ]
            },
            "capabilities": {
                name: [{"version": version, "spec": "https://ucp.dev/x", "schema": "https://ucp.dev/y"}]
                for name in capabilities
            },
            "payment_handlers": {},
        }
    }


def ucp_profile_nested(version: str, **endpoints: str) -> dict[str, Any]:
    """Older nested form: ``services["dev.ucp.shopping"] = {"version", "rest": {"endpoint"}}``."""
    return {
        "ucp": {
            "version": version,
            "services": {
                "dev.ucp.shopping": {
                    "version": version,
                    "spec": "https://ucp.dev/specification/overview",
                    **{t: {"schema": f"https://ucp.dev/{t}.json", "endpoint": e} for t, e in endpoints.items()},
                }
            },
            "capabilities": [{"name": "dev.ucp.shopping.checkout", "version": version}],
        }
    }


def catalog(*products: dict[str, Any], cursor: str | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {"ucp": {"version": "2026-08-25"}, "products": list(products)}
    if cursor:
        doc["pagination"] = {"cursor": cursor, "has_next_page": True}
    return doc


def product(pid: str, title: str, *variants: dict[str, Any]) -> dict[str, Any]:
    return {"id": pid, "title": title, "variants": list(variants)}


def variant(vid: str, title: str, amount: Any, currency: str, available: bool | None = True, **extra: Any) -> dict:
    out: dict[str, Any] = {"id": vid, "title": title, "price": {"amount": amount, "currency": currency}, **extra}
    if available is not None:
        out["availability"] = {"available": available}
    return out


def rpc_result(structured: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": structured, "content": []}}


def rpc_text_result(document: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps(document)}]}}


def woo_product(pid: int, name: str, price: str, code: str, minor: int, **extra: Any) -> dict[str, Any]:
    return {
        "id": pid,
        "name": name,
        "type": extra.pop("type", "simple"),
        "prices": {"price": price, "regular_price": price, "currency_code": code, "currency_minor_unit": minor},
        "is_in_stock": extra.pop("is_in_stock", True),
        **extra,
    }
