"""The ``Offer`` contract and the channel ``probe`` event of the commerce layer.

Every adapter — UCP (MCP or REST), WooCommerce Store API, or one added later — returns the
same shapes, so a comparison engine never needs to know which protocol a shop speaks:

- :class:`Offer` — one purchasable line as the shop states it, in integer minor units of an
  ISO 4217 currency. What the shop did not say is listed in ``unknowns`` and left empty; it
  is never filled in with ``0``.
- :class:`ChannelProbe` — how a shop can be read (ready, which protocol, or why not), shaped
  as a flat event for channel-health sensors.
"""

from __future__ import annotations

import re
from datetime import datetime  # noqa: TC003 — pydantic resolves annotations at runtime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Availability = Literal["in_stock", "out_of_stock", "held", "on_request", "unknown"]

_ISO_4217 = re.compile(r"[A-Z]{3}")


class Amount(BaseModel):
    """Money in integer minor units of an ISO 4217 currency (no ``float`` anywhere)."""

    model_config = ConfigDict(frozen=True, strict=True)

    amount: int = Field(ge=0)
    currency: str

    @field_validator("currency")
    @classmethod
    def _iso(cls, value: str) -> str:
        if not _ISO_4217.fullmatch(value):
            raise ValueError("currency must be an ISO 4217 code (three upper-case letters)")
        return value


class Tax(BaseModel):
    """Tax as far as the shop says it; every field may be unknown (``None``)."""

    model_config = ConfigDict(frozen=True)

    amount: int | None = Field(default=None, ge=0)
    currency: str | None = None
    included: bool | None = None


class Seller(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    domain: str
    country: str | None = None
    tax_id: str | None = None


class Item(BaseModel):
    model_config = ConfigDict(frozen=True)

    ref: str
    title: str
    variant: str | None = None
    gtin: str | None = None
    unit: str | None = None
    qty: int = Field(default=1, ge=1)


class Provenance(BaseModel):
    """Where an offer came from: enough to re-read it and to prove what was read."""

    model_config = ConfigDict(frozen=True)

    kind: str  # "ucp" | "woocommerce_store_api" | … (one per adapter family)
    url: str
    tool: str
    fetched_at: datetime
    response_sha256: str
    ucp_version: str | None = None


class Offer(BaseModel):
    """One line a shop offers, normalised. Compare ``unit_price`` only with the same currency."""

    model_config = ConfigDict(frozen=True)

    source: str
    seller: Seller
    item: Item
    unit_price: Amount
    shipping: Amount | None = None  # None = unknown, never "free"
    tax: Tax = Field(default_factory=Tax)
    valid_until: datetime | None = None
    availability: Availability = "unknown"
    unknowns: list[str] = Field(default_factory=list)
    provenance: Provenance


class PolicyLink(BaseModel):
    """A shop policy the catalog points to (refunds, shipping, terms …). Read, never accepted."""

    model_config = ConfigDict(frozen=True)

    type: str
    url: str


class CatalogQuery(BaseModel):
    """What to look for. ``country`` / ``currency`` are passed to the shop as context only."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=10, ge=1, le=50)
    quantity: int = Field(default=1, ge=1)
    country: str | None = None
    region: str | None = None
    currency: str | None = None
    language: str | None = None


ProbeStatus = Literal[
    "ready",  # a supported protocol answered; the shop can be read
    "no_protocol",  # reachable, but no supported read protocol
    "unsupported_version",  # UCP profile, but no version in common
    "closed_host",  # on the closed-host list — nothing was sent
    "refused",  # address refused by the network policy (scheme, port, internal IP, redirect …)
    "foreign_endpoint",  # the profile points outside the shop's domain and the platform allowlist
    "robots_disallowed",  # robots.txt forbids our user-agent
    "challenge",  # CAPTCHA / bot check / login wall — stopped, not bypassed
    "busy",  # 429/503 or an active Retry-After pause
    "unreachable",  # DNS, timeout, connection error
    "invalid_response",  # not JSON, too large, wrong shape
    "error",  # any other HTTP failure
]


class ChannelProbe(BaseModel):
    """Structured readiness of one shop — never an exception.

    ``as_event()`` gives the flat record channel-health and comparison sensors consume.
    """

    model_config = ConfigDict(frozen=True)

    domain: str
    status: ProbeStatus
    adapter: str | None = None  # "ucp" | "woocommerce" | …
    protocol: str | None = None  # "ucp" | "woocommerce_store_api"
    transport: str | None = None  # "mcp" | "rest" | "http"
    ucp_version: str | None = None
    endpoint: str | None = None
    reason: str | None = None  # short machine code, e.g. "profile_redirect", "http_404"
    retry_after: float | None = None
    checked_at: datetime
    duration_ms: int = 0
    attempts: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def as_event(self) -> dict[str, Any]:
        return {
            "event": "commerce.channel_probe",
            "domain": self.domain,
            "status": self.status,
            "ready": self.ready,
            "adapter": self.adapter,
            "protocol": self.protocol,
            "transport": self.transport,
            "ucp_version": self.ucp_version,
            "reason": self.reason,
            "retry_after": self.retry_after,
            "checked_at": self.checked_at.isoformat(),
            "duration_ms": self.duration_ms,
            "attempts": [dict(a) for a in self.attempts],
        }


class CatalogResult(BaseModel):
    """Offers read from one shop, plus why anything was left out."""

    model_config = ConfigDict(frozen=True)

    domain: str
    probe: ChannelProbe
    offers: list[Offer] = Field(default_factory=list)
    rejected: dict[str, int] = Field(default_factory=dict)  # reason → count (e.g. "bad_price")
    policies: list[PolicyLink] = Field(default_factory=list)
    next_cursor: str | None = None
    error: str | None = None  # machine code when the read itself failed after a ready probe
