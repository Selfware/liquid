"""WooCommerce Store API adapter and the fallback from UCP to non-UCP readers."""

from __future__ import annotations

import httpx
import pytest

from liquid.commerce import CatalogQuery, CommerceLayer, WooCommerceAdapter
from liquid.commerce.catalog import rescale_minor

from .helpers import FIXED_NOW, FakeNet, woo_product

SHOP = "tienda.example.com"
PRODUCTS = "/wp-json/wc/store/v1/products"


def _layer(net: FakeNet) -> CommerceLayer:
    layer = CommerceLayer.default(net.http())
    layer.now = lambda: FIXED_NOW
    for adapter in layer.adapters:
        adapter.now = lambda: FIXED_NOW
    return layer


@pytest.mark.parametrize(
    ("digits", "store_minor", "code", "expected"),
    [
        ("19990", 0, "CLP", 19990),  # zero-decimal currency stays whole
        ("1999000", 2, "CLP", 19990),  # store keeps 2 decimals, ISO has none: exact division
        ("150000", 2, "JPY", 1500),
        ("1500", 0, "JPY", 1500),
        ("1999", 2, "USD", 1999),
        ("20", 0, "USD", 2000),  # store with whole dollars → cents
        ("12500", 3, "KWD", 12500),  # three-decimal currency
        ("125", 2, "KWD", 1250),
    ],
)
def test_rescale_to_iso_minor_units(digits, store_minor, code, expected):
    amount = rescale_minor(digits, store_minor, code)
    assert amount is not None and amount.amount == expected and amount.currency == code
    assert type(amount.amount) is int


@pytest.mark.parametrize(
    ("digits", "store_minor", "code"),
    [
        ("1999050", 2, "CLP"),  # 19990.50 CLP can't be expressed — rejected, not rounded
        ("19.99", 2, "USD"),  # decimals are never parsed as floats
        ("-100", 2, "USD"),
        ("", 2, "USD"),
        ("100", 2, "usd1"),
        ("100", "2", "USD"),
        (19.99, 2, "USD"),
        (True, 2, "USD"),
    ],
)
def test_rescale_rejects_inexact_or_malformed(digits, store_minor, code):
    assert rescale_minor(digits, store_minor, code) is None


async def test_store_api_search_and_normalisation():
    net = FakeNet()
    net.add("GET", SHOP, "/.well-known/ucp", httpx.Response(404))
    seen: list[httpx.URL] = []

    def products(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        if request.url.params.get("per_page") == "1":
            return httpx.Response(200, json=[woo_product(1, "x", "1", "USD", 2)])
        return httpx.Response(
            200,
            json=[
                woo_product(10, "L&aacute;mpara &#8211; negra", "24990", "CLP", 0, sku="LMP-1", ean="7801234567897"),
                woo_product(11, "Agotada", "9990", "CLP", 0, is_in_stock=False),
                woo_product(
                    12, "Encargo", "5000", "CLP", 0, is_in_stock=False, stock_availability={"class": "on-backorder"}
                ),
                woo_product(13, "Variable", "1000", "CLP", 0, type="variable", variations=[{"id": 131}]),
                woo_product(14, "Sin precio", "", "CLP", 0),
                woo_product(15, "Fraccion", "100050", "CLP", 2),
            ],
        )

    net.add("GET", SHOP, PRODUCTS, products)
    result = await _layer(net).search(SHOP, CatalogQuery(text="lámpara negra", limit=5))

    assert result.probe.ready and result.probe.adapter == "woocommerce"
    assert result.probe.protocol == "woocommerce_store_api"
    assert [a["adapter"] for a in result.probe.attempts] == ["ucp", "woocommerce"]
    assert result.probe.attempts[0]["status"] == "no_protocol"
    assert seen[-1].params["search"] == "lámpara negra" and seen[-1].params["per_page"] == "5"

    by_ref = {o.item.ref: o for o in result.offers}
    assert set(by_ref) == {"10", "11", "12", "13"}
    assert result.rejected == {"bad_price": 2}
    lamp = by_ref["10"]
    assert lamp.source == "woocommerce"
    assert lamp.item.title == "L\u00e1mpara \u2013 negra"  # HTML entities decoded
    assert lamp.item.gtin == "7801234567897"
    assert lamp.unit_price.amount == 24990 and lamp.unit_price.currency == "CLP"
    assert lamp.availability == "in_stock"
    assert lamp.shipping is None and lamp.tax.included is None
    assert {"shipping", "tax", "valid_until", "seller.country"} <= set(lamp.unknowns)
    assert by_ref["11"].availability == "out_of_stock"
    assert by_ref["12"].availability == "on_request"
    assert "item.variant" in by_ref["13"].unknowns
    prov = lamp.provenance
    assert prov.kind == "woocommerce_store_api" and prov.tool == "products" and prov.ucp_version is None
    assert prov.url.startswith(f"https://{SHOP}{PRODUCTS}?") and len(prov.response_sha256) == 64
    assert prov.fetched_at == FIXED_NOW


async def test_currency_filter_and_kwd():
    net = FakeNet()
    net.add(
        "GET",
        SHOP,
        PRODUCTS,
        lambda r: httpx.Response(
            200, json=[woo_product(1, "Tea", "12500", "KWD", 3), woo_product(2, "Tea", "999", "USD", 2)]
        ),
    )
    result = await WooCommerceAdapter(net.http()).search(SHOP, CatalogQuery(text="tea", currency="KWD"))
    assert [(o.unit_price.amount, o.unit_price.currency) for o in result.offers] == [(12500, "KWD")]
    assert result.rejected == {"other_currency": 1}


async def test_shop_without_any_supported_protocol_gets_a_structured_probe():
    net = FakeNet()
    net.add("GET", SHOP, "/", httpx.Response(200, text="<html>shop</html>", headers={"content-type": "text/html"}))
    layer = _layer(net)
    probe = await layer.probe(SHOP)  # no exception
    assert probe.status == "no_protocol" and not probe.ready
    assert probe.reason == "no_supported_protocol"
    assert [a["adapter"] for a in probe.attempts] == ["ucp", "woocommerce"]
    result = await layer.search(SHOP, CatalogQuery(text="x"))
    assert result.offers == [] and result.probe.status == "no_protocol"
    event = probe.as_event()
    assert event["event"] == "commerce.channel_probe" and event["status"] == "no_protocol"
    assert event["ready"] is False and event["checked_at"] == FIXED_NOW.isoformat()
    assert event["attempts"][1] == {"adapter": "woocommerce", "status": "no_protocol", "reason": "http_404"}


async def test_html_answer_on_the_store_route_is_not_a_store():
    net = FakeNet()
    net.add("GET", SHOP, PRODUCTS, httpx.Response(200, text="<html>hi</html>", headers={"content-type": "text/html"}))
    probe = await WooCommerceAdapter(net.http()).probe(SHOP)
    assert probe.status == "no_protocol" and probe.reason == "not_json"


async def test_new_non_ucp_adapter_plugs_in_without_caller_changes():
    from liquid.commerce import CatalogResult, ChannelProbe

    class FeedAdapter:
        name = "feed"

        async def probe(self, domain):
            return ChannelProbe(domain=domain, status="ready", adapter="feed", protocol="feed", checked_at=FIXED_NOW)

        async def search(self, domain, query, probe=None):
            return CatalogResult(domain=domain, probe=probe)

    net = FakeNet()
    layer = _layer(net)
    layer.register(FeedAdapter())
    result = await layer.search(SHOP, CatalogQuery(text="x"))
    assert result.probe.adapter == "feed"
    assert [a["adapter"] for a in result.probe.attempts] == ["ucp", "woocommerce", "feed"]
