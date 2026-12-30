"""Shop documents → :class:`~liquid.commerce.offer.Offer`. Pure functions, no I/O.

Rules shared by every adapter:

- a price that isn't an exact integer amount in minor units of an ISO 4217 currency is
  **rejected** (counted in ``rejected``), never rounded and never read as ``0``;
- anything the shop did not state goes into ``unknowns`` and stays empty;
- only typed fields are copied; free text is trimmed and never interpreted.
"""

from __future__ import annotations

import html
import re
from typing import Any

from liquid.commerce.offer import (
    Amount,
    Availability,
    CatalogQuery,
    Item,
    Offer,
    PolicyLink,
    Provenance,
    Seller,
    Tax,
)
from liquid.normalize.money import currency_exponent

_ISO_4217 = re.compile(r"[A-Z]{3}")
_DIGITS = re.compile(r"\d{1,18}")
_GTIN = re.compile(r"\d{8}|\d{12,14}")
ALWAYS_UNKNOWN_IN_CATALOG = ("shipping", "tax", "valid_until")


def text(value: Any, limit: int = 200) -> str:
    """Trimmed, single-line text (or ``""``)."""
    if value is None or isinstance(value, bool | dict | list):
        return ""
    return " ".join(str(value).split())[:limit]


def currency(value: Any) -> str | None:
    code = text(value, 8).upper()
    return code if _ISO_4217.fullmatch(code) else None


def minor_amount(raw: Any) -> Amount | None:
    """UCP money ``{"amount": int, "currency": "XXX"}`` (already minor units) or ``None``."""
    if not isinstance(raw, dict):
        return None
    amount, code = raw.get("amount"), currency(raw.get("currency"))
    if type(amount) is not int or amount < 0 or code is None:
        return None
    return Amount(amount=amount, currency=code)


def rescale_minor(digits: Any, store_exponent: Any, code: Any) -> Amount | None:
    """An amount the store gives in *its* minor unit → ISO 4217 minor units, exactly.

    WooCommerce sends ``"1990"`` with ``currency_minor_unit`` (the store's configured
    decimals). When the store keeps more decimals than ISO 4217 has, the value must divide
    exactly; otherwise it is rejected rather than rounded.
    """
    code = currency(code)
    if code is None or not isinstance(digits, str | int) or isinstance(digits, bool):
        return None
    if type(store_exponent) is not int or not 0 <= store_exponent <= 6:
        return None
    raw = str(digits).strip()
    if not _DIGITS.fullmatch(raw):
        return None
    value = int(raw)
    shift = currency_exponent(code) - store_exponent
    if shift >= 0:
        return Amount(amount=value * 10**shift, currency=code)
    factor = 10**-shift
    if value % factor:
        return None
    return Amount(amount=value // factor, currency=code)


def gtin_of(variant: dict) -> str | None:
    for key in ("gtin", "gtin13", "gtin12", "gtin14", "gtin8", "ean", "upc"):
        found = text(variant.get(key), 20)
        if _GTIN.fullmatch(found):
            return found
    for barcode in variant.get("barcodes") or []:
        if isinstance(barcode, dict):
            found = text(barcode.get("value"), 20)
            if _GTIN.fullmatch(found):
                return found
    return None


def _ucp_availability(raw: Any) -> Availability:
    if isinstance(raw, dict):
        available = raw.get("available")
        if available is True:
            return "in_stock"
        if available is False:
            return "out_of_stock"
    return "unknown"


def _unknowns(availability: str, seller_country: str | None, extra: tuple[str, ...] = ()) -> list[str]:
    found = list(ALWAYS_UNKNOWN_IN_CATALOG)
    if availability == "unknown":
        found.append("availability")
    if seller_country is None:
        found.append("seller.country")
    found.extend(extra)
    return found


def parse_ucp_catalog(
    document: Any, domain: str, query: CatalogQuery, provenance: Provenance
) -> tuple[list[Offer], dict[str, int], str | None]:
    """Offers from a UCP ``search_catalog`` / ``lookup_catalog`` / ``get_product`` answer."""
    offers: list[Offer] = []
    rejected: dict[str, int] = {}
    if not isinstance(document, dict):
        return offers, {"bad_document": 1}, None
    products = document.get("products")
    if products is None and isinstance(document.get("product"), dict):
        products = [document["product"]]
    for product in products if isinstance(products, list) else []:
        if not isinstance(product, dict):
            rejected["bad_product"] = rejected.get("bad_product", 0) + 1
            continue
        variants = product.get("variants")
        variants = variants if isinstance(variants, list) and variants else [product]
        for variant in variants:
            if not isinstance(variant, dict):
                rejected["bad_variant"] = rejected.get("bad_variant", 0) + 1
                continue
            price = minor_amount(variant.get("price"))
            if price is None:
                rejected["bad_price"] = rejected.get("bad_price", 0) + 1
                continue
            if query.currency and price.currency != query.currency.upper():
                rejected["other_currency"] = rejected.get("other_currency", 0) + 1
                continue
            seller_raw = variant.get("seller") if isinstance(variant.get("seller"), dict) else {}
            availability = _ucp_availability(variant.get("availability") or product.get("availability"))
            product_title = text(product.get("title"), 160)
            variant_title = text(variant.get("title"), 160)
            title = product_title or variant_title
            if variant is not product and variant_title and variant_title != product_title:
                title = f"{product_title} — {variant_title}"[:200]
            ref = text(product.get("id"), 120) or text(variant.get("id"), 120)
            if not ref:
                rejected["no_ref"] = rejected.get("no_ref", 0) + 1
                continue
            offers.append(
                Offer(
                    source="ucp_merchant",
                    seller=Seller(name=text(seller_raw.get("name"), 120) or domain, domain=domain),
                    item=Item(
                        ref=ref,
                        title=title or ref,
                        variant=text(variant.get("id"), 120) if variant is not product else None,
                        gtin=gtin_of(variant),
                        qty=query.quantity,
                    ),
                    unit_price=price,
                    shipping=None,
                    tax=Tax(),
                    availability=availability,
                    unknowns=_unknowns(availability, None),
                    provenance=provenance,
                )
            )
    pagination = document.get("pagination") if isinstance(document.get("pagination"), dict) else {}
    cursor = text(pagination.get("cursor"), 500) if pagination.get("has_next_page") else ""
    return offers, rejected, cursor or None


def policies_of(document: Any, domain: str) -> list[PolicyLink]:
    """Policy links the catalog mentions (refunds, shipping …), deduplicated, https only."""
    seen: dict[tuple[str, str], PolicyLink] = {}
    products = document.get("products") if isinstance(document, dict) else None
    if products is None and isinstance(document, dict) and isinstance(document.get("product"), dict):
        products = [document["product"]]
    for product in products if isinstance(products, list) else []:
        if not isinstance(product, dict):
            continue
        variants = product.get("variants") if isinstance(product.get("variants"), list) else []
        for holder in [product, *variants]:
            seller = holder.get("seller") if isinstance(holder, dict) else None
            links = seller.get("links") if isinstance(seller, dict) else None
            for link in links if isinstance(links, list) else []:
                if not isinstance(link, dict):
                    continue
                kind, url = text(link.get("type"), 60), text(link.get("url"), 500)
                if kind and url.startswith("https://"):
                    seen.setdefault((kind, url), PolicyLink(type=kind, url=url))
    return list(seen.values())


def _woo_availability(product: dict) -> Availability:
    stock = product.get("stock_availability")
    klass = text(stock.get("class"), 40).lower() if isinstance(stock, dict) else ""
    if "backorder" in klass:
        return "on_request"
    if product.get("is_in_stock") is True:
        return "in_stock"
    if product.get("is_in_stock") is False:
        return "out_of_stock"
    return "unknown"


def parse_woocommerce_products(
    document: Any, domain: str, query: CatalogQuery, provenance: Provenance
) -> tuple[list[Offer], dict[str, int]]:
    """Offers from ``GET /wp-json/wc/store/v1/products`` (a JSON list of products)."""
    offers: list[Offer] = []
    rejected: dict[str, int] = {}
    if not isinstance(document, list):
        return offers, {"bad_document": 1}
    for product in document:
        if not isinstance(product, dict):
            rejected["bad_product"] = rejected.get("bad_product", 0) + 1
            continue
        prices = product.get("prices") if isinstance(product.get("prices"), dict) else {}
        price = rescale_minor(prices.get("price"), prices.get("currency_minor_unit"), prices.get("currency_code"))
        if price is None:
            rejected["bad_price"] = rejected.get("bad_price", 0) + 1
            continue
        if query.currency and price.currency != query.currency.upper():
            rejected["other_currency"] = rejected.get("other_currency", 0) + 1
            continue
        ref = text(product.get("id"), 120)
        if not ref:
            rejected["no_ref"] = rejected.get("no_ref", 0) + 1
            continue
        availability = _woo_availability(product)
        extra: tuple[str, ...] = ()
        if product.get("variations") or product.get("type") == "variable":
            extra = ("item.variant",)  # the list price of a variable product is its lowest variation
        offers.append(
            Offer(
                source="woocommerce",
                seller=Seller(name=domain, domain=domain),
                item=Item(
                    ref=ref,
                    title=text(html.unescape(text(product.get("name"), 400)), 200) or ref,
                    gtin=gtin_of(product),
                    qty=query.quantity,
                ),
                unit_price=price,
                shipping=None,
                tax=Tax(),
                availability=availability,
                unknowns=_unknowns(availability, None, extra),
                provenance=provenance,
            )
        )
    return offers, rejected
