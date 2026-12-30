"""Hard limits of the commerce layer: read-only, SSRF, closed hosts, robots, challenges, pacing."""

from __future__ import annotations

import asyncio
import ipaddress
import pathlib
import re

import httpx
import pytest

import liquid.commerce as commerce
from liquid.commerce import (
    CatalogQuery,
    CommerceLayer,
    ReadOnlyError,
    UCPAdapter,
    WooCommerceAdapter,
    is_closed_host,
)
from liquid.commerce.net import ChannelError, parse_retry_after
from liquid.commerce.ucp import PROFILE_MAX_BYTES, READ_OPERATIONS
from liquid.runtime.ssrf import SSRFError, SSRFGuardTransport, is_non_public_ip

from .helpers import FakeNet, catalog, product, ucp_profile, variant

SHOP = "shop.example.com"
Q = CatalogQuery(text="lamp")


def _profile(net: FakeNet, host: str = SHOP, transport: str = "rest") -> None:
    endpoint = f"https://{host}/ucp" if transport == "rest" else f"https://{host}/mcp"
    net.json("GET", host, "/.well-known/ucp", ucp_profile("2026-08-25", [(transport, endpoint)]))


# --- read-only by construction ----------------------------------------------------------


@pytest.mark.parametrize(
    "operation",
    ["complete_checkout", "create_checkout", "update_checkout", "create_order", "get_order", "create_cart"],
)
async def test_write_operations_never_reach_the_network(operation):
    net = FakeNet()
    _profile(net, transport="mcp")
    adapter = UCPAdapter(net.http())
    with pytest.raises(ReadOnlyError) as err:
        await adapter.call(SHOP, operation, {"checkout": {"id": "x"}})
    assert err.value.operation == operation
    assert net.requests == [] and net.resolved == []  # not even the profile or DNS


async def test_settings_can_only_narrow_the_read_list():
    net = FakeNet()
    _profile(net, transport="mcp")
    adapter = UCPAdapter(net.http(), operations=["search_catalog", "complete_checkout", "get_order"])
    assert adapter.operations == frozenset({"search_catalog"})
    with pytest.raises(ReadOnlyError):
        await adapter.call(SHOP, "complete_checkout")
    with pytest.raises(ReadOnlyError):
        await adapter.call(SHOP, "get_product", {"id": "1"})  # narrowed away
    assert net.requests == []
    woo = WooCommerceAdapter(net.http(), operations=["cart", "checkout"])
    probe = await woo.probe("tienda.example.com")
    assert probe.status == "refused" and probe.reason == "operation_not_read_only"
    assert net.requests == []


def test_closed_allowlist_has_only_read_operations():
    assert frozenset({"tools/list", "search_catalog", "lookup_catalog", "get_product"}) == READ_OPERATIONS
    assert WooCommerceAdapter.__init__  # the Store API adapter exposes only the product collection
    from liquid.commerce import woocommerce

    assert frozenset({"products"}) == woocommerce.READ_OPERATIONS


def test_no_purchase_surface_in_the_public_api():
    forbidden = re.compile(r"checkout|order|cart|pay|purchase|buy", re.IGNORECASE)
    surfaces = [commerce.CommerceLayer, commerce.UCPAdapter, commerce.WooCommerceAdapter, commerce.CommerceHTTP]
    for cls in surfaces:
        public = [name for name in dir(cls) if not name.startswith("_")]
        assert not [name for name in public if forbidden.search(name)], cls


def test_commerce_code_has_no_country_specific_hardcoding():
    root = pathlib.Path(commerce.__file__).parent
    pattern = re.compile(r"\b(CL|CLP|RUT)\b|gid://shopify")
    hits = [
        f"{path.name}:{n}"
        for path in sorted(root.glob("*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


# --- closed hosts -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain",
    ["mercadolibre.cl", "www.mercadolibre.com.ar", "articulo.mercadolibre.com.mx", "mercadolivre.com.br"],
)
async def test_mercado_libre_is_a_closed_host_before_dns(domain):
    net = FakeNet()
    layer = CommerceLayer.default(net.http())
    probe = await layer.probe(domain)
    assert probe.status == "closed_host" and probe.reason == "closed_host"
    result = await layer.search(domain, Q)
    assert result.offers == [] and result.probe.status == "closed_host"
    assert net.requests == [] and net.resolved == []


def test_closed_host_matching():
    assert is_closed_host("listado.mercadolibre.com.co")
    assert not is_closed_host("mercadolibrelike.example.com")
    assert is_closed_host("shop.blocked.example.org", ["blocked.example.org"])
    assert not is_closed_host("notblocked.example.org", ["blocked.example.org"])


async def test_extra_closed_hosts_extend_the_list():
    net = FakeNet()
    layer = CommerceLayer.default(net.http(closed_hosts=["shop.example.com"]))
    assert (await layer.probe("www.shop.example.com")).status == "closed_host"
    assert net.requests == []


async def test_redirect_into_a_closed_host_is_refused():
    net = FakeNet()
    _profile(net)
    net.add("POST", SHOP, "/ucp/catalog/search", httpx.Response(307, headers={"location": "https://mercadolibre.cl/x"}))
    result = await UCPAdapter(net.http()).search(SHOP, Q)
    assert result.error == "closed_host"
    assert "mercadolibre.cl" not in net.resolved


# --- SSRF ---------------------------------------------------------------------------


@pytest.mark.parametrize("ip", ["10.0.0.5", "127.0.0.1", "169.254.169.254", "100.64.1.1", "::1", "::ffff:10.0.0.1"])
async def test_dns_answer_into_internal_network_is_refused(ip):
    net = FakeNet(dns={SHOP: [ip]})
    _profile(net)
    probe = await CommerceLayer.default(net.http()).probe(SHOP)
    assert probe.status == "refused" and probe.reason == "internal_address"
    assert net.requests == []  # the inner transport is never reached


async def test_one_internal_address_among_public_ones_is_enough_to_refuse():
    net = FakeNet(dns={SHOP: ["93.184.216.34", "192.168.1.10"]})
    _profile(net)
    assert (await UCPAdapter(net.http()).probe(SHOP)).status == "refused"
    assert net.requests == []


@pytest.mark.parametrize(
    "domain",
    [
        "shop.example.com:8443",
        "http://shop.example.com",
        "10.0.0.5",
        "localhost",
        "intranet.corp",
        "user:pw@shop.example.com",
    ],
)
async def test_non_https_443_or_internal_names_are_refused(domain):
    net = FakeNet()
    probe = await CommerceLayer.default(net.http()).probe(domain)
    assert probe.status == "refused"
    assert net.requests == [] and net.resolved == []


async def test_catalog_redirect_to_internal_ip_is_refused():
    net = FakeNet(dns={"cdn.example.net": ["10.1.2.3"]})
    _profile(net)
    net.add("POST", SHOP, "/ucp/catalog/search", httpx.Response(307, headers={"location": "https://cdn.example.net/s"}))
    result = await UCPAdapter(net.http()).search(SHOP, Q)
    assert result.probe.ready and result.error == "internal_address"
    assert all(r.headers["host"] != "cdn.example.net" for r in net.requests)


async def test_redirect_to_plain_http_is_refused():
    net = FakeNet()
    _profile(net)
    net.add("POST", SHOP, "/ucp/catalog/search", httpx.Response(308, headers={"location": "http://shop.example.com/x"}))
    assert (await UCPAdapter(net.http()).search(SHOP, Q)).error == "not_https_443"


async def test_profile_redirect_is_refused_even_on_the_same_host():
    net = FakeNet()
    net.add("GET", SHOP, "/.well-known/ucp", httpx.Response(301, headers={"location": f"https://{SHOP}/ucp.json"}))
    net.json("GET", SHOP, "/ucp.json", ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp")]))
    probe = await UCPAdapter(net.http()).probe(SHOP)
    assert probe.status == "refused" and probe.reason == "redirect_refused"
    assert f"GET {SHOP}/ucp.json" not in net.paths()


async def test_catalog_follows_at_most_two_redirects():
    def chain(n: int):
        def route(request: httpx.Request) -> httpx.Response:
            return httpx.Response(307, headers={"location": f"https://{SHOP}/hop{n}"})

        return route

    doc = catalog(product("p", "Lamp", variant("v", "x", 100, "USD")))
    two = FakeNet()
    _profile(two)
    two.add("POST", SHOP, "/ucp/catalog/search", chain(1))
    two.add("POST", SHOP, "/hop1", chain(2))
    two.json("POST", SHOP, "/hop2", doc)
    assert len((await UCPAdapter(two.http()).search(SHOP, Q)).offers) == 1

    three = FakeNet()
    _profile(three)
    three.add("POST", SHOP, "/ucp/catalog/search", chain(1))
    three.add("POST", SHOP, "/hop1", chain(2))
    three.add("POST", SHOP, "/hop2", chain(3))
    three.json("POST", SHOP, "/hop3", doc)
    assert (await UCPAdapter(three.http()).search(SHOP, Q)).error == "too_many_redirects"
    assert f"POST {SHOP}/hop3" not in three.paths()


async def test_post_redirect_that_changes_method_is_refused():
    net = FakeNet()
    _profile(net)
    net.add("POST", SHOP, "/ucp/catalog/search", httpx.Response(302, headers={"location": f"https://{SHOP}/x"}))
    assert (await UCPAdapter(net.http()).search(SHOP, Q)).error == "redirect_changes_method"


def test_client_ignores_proxy_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    http = FakeNet().http()
    assert http._client.trust_env is False


async def test_profile_size_limit():
    net = FakeNet()
    big = {"ucp": {"version": "2026-08-25", "padding": "x" * (PROFILE_MAX_BYTES + 10)}}
    net.json("GET", SHOP, "/.well-known/ucp", big)
    probe = await UCPAdapter(net.http()).probe(SHOP)
    assert probe.status == "invalid_response" and probe.reason == "too_large"


async def test_catalog_size_limit():
    net = FakeNet()
    _profile(net)
    net.add("POST", SHOP, "/ucp/catalog/search", httpx.Response(200, content=b"[" + b" " * 1_000_001 + b"]"))
    assert (await UCPAdapter(net.http()).search(SHOP, Q)).error == "too_large"


async def test_timeout_is_a_structured_probe():
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json={})

    net = FakeNet()
    http = commerce.CommerceHTTP(transport=httpx.MockTransport(slow), resolver=net.resolve, timeout=0.05)
    probe = await UCPAdapter(http).probe(SHOP)
    assert probe.status == "unreachable" and probe.reason == "timeout"


def test_strict_ip_check():
    for raw in ["100.64.0.1", "::ffff:127.0.0.1", "64:ff9b::a00:1", "2002:a00:1::1", "192.0.2.1", "0.0.0.0", "fe80::1"]:
        assert is_non_public_ip(ipaddress.ip_address(raw)), raw
    for raw in ["93.184.216.34", "2606:4700:4700::1111"]:
        assert not is_non_public_ip(ipaddress.ip_address(raw)), raw


async def test_guard_pins_the_connection_to_the_checked_ip():
    seen: list[httpx.Request] = []

    async def resolver(host, port):
        return [ipaddress.ip_address("93.184.216.34")]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    guard = SSRFGuardTransport(httpx.MockTransport(handler), pin=True, resolver=resolver)
    async with httpx.AsyncClient(transport=guard) as client:
        await client.get("https://shop.example.com/x")
    assert seen[0].url.host == "93.184.216.34"
    assert seen[0].headers["host"] == "shop.example.com"
    assert seen[0].extensions["sni_hostname"] == "shop.example.com"

    async def rebinding(host, port):
        return [ipaddress.ip_address("10.0.0.1")]

    guard = SSRFGuardTransport(httpx.MockTransport(handler), pin=True, resolver=rebinding)
    with pytest.raises(SSRFError):
        async with httpx.AsyncClient(transport=guard) as client:
            await client.get("https://shop.example.com/x")
    assert len(seen) == 1


# --- robots.txt, CAPTCHA, login ---------------------------------------------------------


async def test_robots_txt_is_respected():
    net = FakeNet()
    net.add("GET", SHOP, "/robots.txt", httpx.Response(200, text="User-agent: LiquidBot\nDisallow: /\n"))
    _profile(net)
    probe = await CommerceLayer.default(net.http()).probe(SHOP)
    assert probe.status == "robots_disallowed"
    assert net.paths() == []  # only robots.txt itself was read
    assert [a["adapter"] for a in probe.attempts] == ["ucp"]  # stops — doesn't probe around it


async def test_robots_txt_allowing_other_paths():
    net = FakeNet()
    net.add("GET", SHOP, "/robots.txt", httpx.Response(200, text="User-agent: *\nDisallow: /private/\n"))
    _profile(net)
    assert (await UCPAdapter(net.http()).probe(SHOP)).ready


@pytest.mark.parametrize(
    "html",
    [
        '<div class="g-recaptcha" data-sitekey="x"></div>',
        '<script src="https://challenges.cloudflare.com/turnstile/v0/api.js"></script>',
        '<div class="h-captcha"></div>',
    ],
)
async def test_captcha_stops_the_probe(html):
    net = FakeNet()
    net.add("GET", SHOP, "/.well-known/ucp", httpx.Response(403, text=html, headers={"content-type": "text/html"}))
    probe = await CommerceLayer.default(net.http()).probe(SHOP)
    assert probe.status == "challenge" and probe.reason.startswith("challenge_")
    assert not any("/wp-json/" in p for p in net.paths())  # no attempt to get around it


async def test_captcha_on_store_catalog_stops_the_search():
    net = FakeNet()
    page = httpx.Response(200, text='<div class="cf-turnstile"></div>', headers={"content-type": "text/html"})
    net.add("GET", "tienda.example.com", "/wp-json/wc/store/v1/products", page)
    probe = await WooCommerceAdapter(net.http()).probe("tienda.example.com")
    assert probe.status == "challenge" and probe.reason == "challenge_turnstile"


async def test_login_redirect_is_a_challenge():
    net = FakeNet()
    _profile(net)
    net.add(
        "POST", SHOP, "/ucp/catalog/search", httpx.Response(307, headers={"location": f"https://{SHOP}/account/login"})
    )
    result = await UCPAdapter(net.http()).search(SHOP, Q)
    assert result.error == "challenge_login"
    assert f"POST {SHOP}/account/login" not in net.paths()


# --- Retry-After --------------------------------------------------------------------------


async def test_retry_after_pauses_the_host():
    clock = [1000.0]
    net = FakeNet()
    net.add("GET", SHOP, "/.well-known/ucp", httpx.Response(429, headers={"retry-after": "120"}))
    http = net.http(clock=lambda: clock[0])
    adapter = UCPAdapter(http)
    first = await adapter.probe(SHOP)
    assert first.status == "busy" and first.retry_after == 120
    sent = len(net.requests)
    clock[0] += 30
    second = await adapter.probe(SHOP)
    assert second.status == "busy" and second.retry_after == pytest.approx(90)
    assert len(net.requests) == sent  # nothing went out during the pause
    clock[0] += 91
    await adapter.probe(SHOP)
    assert len(net.requests) > sent


async def test_busy_stops_the_layer_from_trying_other_adapters():
    net = FakeNet()
    net.add("GET", SHOP, "/.well-known/ucp", httpx.Response(503, headers={"retry-after": "5"}))
    probe = await CommerceLayer.default(net.http()).probe(SHOP)
    assert probe.status == "busy" and probe.as_event()["retry_after"] == 5
    assert not any("/wp-json/" in p for p in net.paths())


def test_retry_after_parsing():
    from datetime import UTC, datetime

    now = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
    assert parse_retry_after("30") == 30
    assert parse_retry_after("Wed, 30 Dec 2026 12:01:00 GMT", now) == 60
    assert parse_retry_after("999999999") == 24 * 3600
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


def test_channel_error_carries_probe_status():
    err = ChannelError("closed_host", "closed_host")
    assert err.code == "closed_host" and err.status == "closed_host"
