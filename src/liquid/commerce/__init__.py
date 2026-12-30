"""Read-only commerce layer: one ``Offer`` contract over UCP (MCP and REST) and non-UCP shops.

Connect to any shop by domain — whether or not it speaks UCP — and read its catalog as
normalised :class:`Offer` records, with a structured :class:`ChannelProbe` for channel-health
sensors. Strictly read-only: payment, checkout, cart and order operations are unreachable by
construction (closed allowlists in code; settings can only narrow them).

See :mod:`liquid.commerce.layer` for usage.
"""

from liquid.commerce.layer import CommerceAdapter, CommerceLayer
from liquid.commerce.net import (
    CLOSED_HOST_LABELS,
    ChannelError,
    CommerceHTTP,
    ReadOnlyError,
    is_closed_host,
)
from liquid.commerce.offer import (
    Amount,
    CatalogQuery,
    CatalogResult,
    ChannelProbe,
    Item,
    Offer,
    PolicyLink,
    Provenance,
    Seller,
    Tax,
)
from liquid.commerce.ucp import SUPPORTED_VERSIONS, UCPAdapter, parse_profile
from liquid.commerce.woocommerce import WooCommerceAdapter

__all__ = [
    "CLOSED_HOST_LABELS",
    "SUPPORTED_VERSIONS",
    "Amount",
    "CatalogQuery",
    "CatalogResult",
    "ChannelError",
    "ChannelProbe",
    "CommerceAdapter",
    "CommerceHTTP",
    "CommerceLayer",
    "Item",
    "Offer",
    "PolicyLink",
    "Provenance",
    "ReadOnlyError",
    "Seller",
    "Tax",
    "UCPAdapter",
    "WooCommerceAdapter",
    "is_closed_host",
    "parse_profile",
]
