"""UCP adapter: MCP and REST bindings, version negotiation, endpoint ownership, provenance."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from liquid.commerce import CatalogQuery, CommerceLayer, UCPAdapter, parse_profile
from liquid.commerce.net import ChannelError

from .helpers import (
    FIXED_NOW,
    PUBLIC_IP,
    FakeNet,
    catalog,
    product,
    rpc_result,
    rpc_text_result,
    ucp_profile,
    ucp_profile_nested,
    variant,
)

SHOP = "shop.example.com"
QUERY = CatalogQuery(text="desk lamp", currency="USD", country="US")


def _adapter(net: FakeNet, **kwargs) -> UCPAdapter:
    return UCPAdapter(net.http(), now=lambda: FIXED_NOW, **kwargs)


def _lamp_catalog(currency: str = "USD", amount: int = 4599) -> dict:
    return catalog(
        product(
            "prod_1",
            "Desk lamp",
            variant("var_1", "Black", amount, currency, gtin="0012345678905"),
            variant("var_2", "White", amount + 100, currency, available=False),
        ),
        cursor="next-page",
    )


# --- MCP ------------------------------------------------------------------------------


async def test_ucp_mcp_search_returns_offers_with_provenance():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("mcp", f"https://{SHOP}/api/ucp/mcp")]))
    answer = rpc_result(_lamp_catalog())
    body = json.dumps(answer).encode()
    sent: list[dict] = []

    def mcp(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    net.add("POST", SHOP, "/api/ucp/mcp", mcp)
    result = await _adapter(net, agent_profile="https://agent.example.org/ucp.json").search(SHOP, QUERY)

    assert result.probe.ready and result.probe.transport == "mcp" and result.probe.ucp_version == "2026-08-25"
    rpc = sent[0]
    assert rpc["method"] == "tools/call" and rpc["params"]["name"] == "search_catalog"
    args = rpc["params"]["arguments"]
    assert args["catalog"]["query"] == "desk lamp"
    assert args["catalog"]["context"] == {"address_country": "US", "currency": "USD"}
    assert args["meta"] == {"ucp-agent": {"profile": "https://agent.example.org/ucp.json"}}

    assert [o.item.variant for o in result.offers] == ["var_1", "var_2"]
    first = result.offers[0]
    assert first.source == "ucp_merchant"
    assert first.unit_price.amount == 4599 and first.unit_price.currency == "USD"
    assert isinstance(first.unit_price.amount, int)
    assert first.item.gtin == "0012345678905"
    assert first.item.title == "Desk lamp — Black"
    assert first.availability == "in_stock" and result.offers[1].availability == "out_of_stock"
    assert first.shipping is None and first.tax.included is None
    assert {"shipping", "tax", "valid_until", "seller.country"} <= set(first.unknowns)
    prov = first.provenance
    assert prov.kind == "ucp" and prov.tool == "search_catalog" and prov.ucp_version == "2026-08-25"
    assert prov.url == f"https://{SHOP}/api/ucp/mcp"
    assert prov.fetched_at == FIXED_NOW
    assert prov.response_sha256 == hashlib.sha256(body).hexdigest()
    assert result.next_cursor == "next-page"


async def test_ucp_mcp_requests_are_pinned_to_the_checked_ip():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("mcp", f"https://{SHOP}/mcp")]))
    net.json("POST", SHOP, "/mcp", rpc_result(_lamp_catalog()))
    await _adapter(net).search(SHOP, QUERY)
    shop_requests = [r for r in net.requests if r.url.path != "/robots.txt"]
    assert shop_requests
    for request in shop_requests:
        assert request.url.host == PUBLIC_IP  # connection goes to the vetted address
        assert request.headers["host"] == SHOP  # the name stays for HTTP and TLS
        assert request.extensions["sni_hostname"] == SHOP


async def test_ucp_mcp_text_and_event_stream_answers():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("mcp", f"https://{SHOP}/mcp")]))
    stream = "event: message\ndata: " + json.dumps(rpc_text_result(_lamp_catalog())) + "\n\n"
    net.add("POST", SHOP, "/mcp", httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"}))
    result = await _adapter(net).search(SHOP, QUERY)
    assert len(result.offers) == 2


async def test_ucp_mcp_tool_error_is_a_result_not_an_exception():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("mcp", f"https://{SHOP}/mcp")]))
    net.json("POST", SHOP, "/mcp", {"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": []}})
    result = await _adapter(net).search(SHOP, QUERY)
    assert result.probe.ready and result.offers == [] and result.error == "tool_error"


async def test_ucp_mcp_tools_list():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("mcp", f"https://{SHOP}/mcp")]))
    tools = {"tools": [{"name": "search_catalog"}, {"name": "complete_checkout"}, {"name": "get_product"}]}
    net.json("POST", SHOP, "/mcp", {"jsonrpc": "2.0", "id": 1, "result": tools})
    assert await _adapter(net).tools(SHOP) == ["complete_checkout", "get_product", "search_catalog"]


# --- REST -----------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["2026-01-23", "2026-04-08", "2026-08-25"])
async def test_ucp_rest_search_for_each_supported_version(version):
    net = FakeNet()
    if version == "2026-01-23":  # the older nested profile form
        profile = ucp_profile_nested(version, rest=f"https://api.{SHOP}/ucp")
    else:
        profile = ucp_profile(version, [("rest", f"https://api.{SHOP}/ucp")])
    net.json("GET", SHOP, "/.well-known/ucp", profile)
    sent: list[dict] = []

    def search(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        assert request.headers["content-type"] == "application/json"
        return httpx.Response(200, json=_lamp_catalog())

    net.add("POST", f"api.{SHOP}", "/ucp/catalog/search", search)
    result = await _adapter(net).search(SHOP, QUERY)

    assert result.probe.ready and result.probe.transport == "rest" and result.probe.ucp_version == version
    assert sent == [
        {"query": "desk lamp", "pagination": {"limit": 10}, "context": {"address_country": "US", "currency": "USD"}}
    ]
    assert [o.unit_price.amount for o in result.offers] == [4599, 4699]
    assert {o.provenance.ucp_version for o in result.offers} == {version}
    assert result.offers[0].provenance.url == f"https://api.{SHOP}/ucp/catalog/search"


async def test_ucp_rest_reads_policy_links():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp")]))
    doc = catalog(
        product(
            "p1",
            "Chair",
            variant(
                "v1",
                "Oak",
                10000,
                "EUR",
                seller={"name": "Chairs Ltd", "links": [{"type": "refund_policy", "url": f"https://{SHOP}/refunds"}]},
            ),
        )
    )
    net.json("POST", SHOP, "/ucp/catalog/search", doc)
    result = await _adapter(net).search(SHOP, CatalogQuery(text="chair"))
    assert result.offers[0].seller.name == "Chairs Ltd"
    assert [(p.type, p.url) for p in result.policies] == [("refund_policy", f"https://{SHOP}/refunds")]


async def test_ucp_rest_product_lookup_uses_its_path():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp")]))
    net.json("POST", SHOP, "/ucp/catalog/product", {"product": product("p1", "Chair", variant("v1", "Oak", 1, "EUR"))})
    document, provenance = await _adapter(net).call(SHOP, "get_product", {"id": "p1"})
    assert document["product"]["id"] == "p1" and provenance.tool == "get_product"


# --- negotiation and endpoint ownership -----------------------------------------------


def test_negotiation_picks_highest_common_version():
    profile = ucp_profile("2027-03-01", [("rest", f"https://{SHOP}/ucp")])
    profile["ucp"]["services"]["dev.ucp.shopping"].append(
        {"version": "2026-04-08", "transport": "rest", "endpoint": f"https://{SHOP}/ucp/v0408"}
    )
    profile["ucp"]["services"]["dev.ucp.shopping"].append(
        {"version": "2026-01-23", "transport": "rest", "endpoint": f"https://{SHOP}/ucp/v0123"}
    )
    parsed = parse_profile(profile, SHOP)
    assert parsed.version == "2026-04-08" and parsed.binding.endpoint.endswith("/v0408")
    assert "2027-03-01" in parsed.offered_versions


def test_negotiation_without_common_version():
    with pytest.raises(ChannelError) as err:
        parse_profile(ucp_profile("2025-01-01", [("mcp", f"https://{SHOP}/mcp")]), SHOP)
    assert err.value.status == "unsupported_version"


def test_transport_preference():
    profile = ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp"), ("mcp", f"https://{SHOP}/mcp")])
    assert parse_profile(profile, SHOP).binding.transport == "mcp"
    assert parse_profile(profile, SHOP, prefer=("rest", "mcp")).binding.transport == "rest"
    assert parse_profile(profile, SHOP, prefer=("rest",)).binding.transport == "rest"


def test_endpoint_must_belong_to_the_shop_or_an_allowlisted_platform():
    foreign = ucp_profile("2026-08-25", [("mcp", "https://shop.example.com.evil.example.net/mcp")])
    with pytest.raises(ChannelError) as err:
        parse_profile(foreign, SHOP)
    assert err.value.status == "foreign_endpoint"
    platform = ucp_profile("2026-08-25", [("mcp", "https://ucp.platform.example.net/s/123/mcp")])
    assert parse_profile(platform, SHOP, platforms=("platform.example.net",)).binding.transport == "mcp"
    # www. on the shop domain does not narrow the site: api.<site> belongs to it
    own = ucp_profile("2026-08-25", [("rest", "https://api.example.com/ucp")])
    assert parse_profile(own, "www.example.com").binding.endpoint == "https://api.example.com/ucp"


@pytest.mark.parametrize(
    "endpoint",
    ["http://shop.example.com/mcp", "https://shop.example.com:8443/mcp", "https://10.0.0.1/mcp"],
)
def test_endpoint_url_policy(endpoint):
    with pytest.raises(ChannelError) as err:
        parse_profile(ucp_profile("2026-08-25", [("mcp", endpoint)]), SHOP)
    assert err.value.status == "refused"


async def test_probe_foreign_endpoint_is_structured():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("mcp", "https://other.example.org/mcp")]))
    probe = await _adapter(net).probe(SHOP)
    assert probe.status == "foreign_endpoint" and not probe.ready
    assert net.paths() == [f"GET {SHOP}/.well-known/ucp"]  # nothing sent to the foreign endpoint


async def test_profile_is_cached_by_cache_control():
    net = FakeNet()
    net.add(
        "GET",
        SHOP,
        "/.well-known/ucp",
        httpx.Response(
            200,
            json=ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp")]),
            headers={"cache-control": "public, max-age=600"},
        ),
    )
    net.json("POST", SHOP, "/ucp/catalog/search", _lamp_catalog())
    adapter = _adapter(net)
    await adapter.search(SHOP, QUERY)
    await adapter.search(SHOP, QUERY)
    assert net.paths().count(f"GET {SHOP}/.well-known/ucp") == 1


async def test_bad_prices_are_rejected_never_zero():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp")]))
    doc = catalog(
        product(
            "p1",
            "Lamp",
            variant("float", "x", 45.99, "USD"),
            variant("string", "x", "4599", "USD"),
            variant("nocur", "x", 4599, ""),
            variant("lower", "x", 4599, "usd!"),
            variant("neg", "x", -1, "USD"),
            {"id": "noprice", "title": "x"},
            variant("ok", "Fine", 4599, "USD", available=None),
            variant("eur", "Other", 4599, "EUR"),
        )
    )
    net.json("POST", SHOP, "/ucp/catalog/search", doc)
    result = await _adapter(net).search(SHOP, QUERY)
    assert [o.item.variant for o in result.offers] == ["ok"]
    assert result.rejected == {"bad_price": 6, "other_currency": 1}
    ok = result.offers[0]
    assert ok.availability == "unknown" and "availability" in ok.unknowns


async def test_layer_reads_ucp_first():
    net = FakeNet()
    net.json("GET", SHOP, "/.well-known/ucp", ucp_profile("2026-08-25", [("rest", f"https://{SHOP}/ucp")]))
    net.json("POST", SHOP, "/ucp/catalog/search", _lamp_catalog())
    layer = CommerceLayer.default(net.http())
    result = await layer.search(f"https://{SHOP.upper()}/some/page", QUERY)
    assert result.probe.adapter == "ucp" and len(result.offers) == 2
    assert result.probe.attempts == [{"adapter": "ucp", "status": "ready", "reason": None}]
    assert not any("/wp-json/" in p for p in net.paths())
