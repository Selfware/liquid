"""Outbound HTTPS for the commerce layer — every rule applied on every hop.

- ``https`` on port ``443`` only, no credentials in the URL, a host name (not an IP literal);
- closed hosts (marketplaces that forbid automated access, internal names) are refused
  **before** DNS — nothing is resolved or sent;
- after DNS a single non-public address (private, loopback, link-local, reserved, multicast,
  unspecified, CGNAT, IPv4-mapped/NAT64 forms) refuses the request, and the connection goes
  to the checked IP itself (:class:`~liquid.runtime.ssrf.SSRFGuardTransport` with ``pin``),
  so a DNS-rebinding answer can't swap the target;
- proxies from the environment are ignored (``trust_env=False``);
- redirects are followed by hand, only as many as the caller allows, each target checked
  again from scratch; a redirect to a sign-in page stops with
  :class:`~liquid.exceptions.BotChallengeError`, as does a CAPTCHA page;
- one deadline (10 s) covers robots.txt, DNS, redirects and the body; the body is cut at a
  per-request byte limit;
- ``robots.txt`` is honoured for our declared user-agent (:mod:`liquid.runtime.robots`);
- ``429`` / ``503`` pause the host for ``Retry-After`` — no request goes out before then.

Failures surface as :class:`ChannelError` with a short ``code`` and the probe ``status`` it
maps to; adapters turn them into a :class:`~liquid.commerce.offer.ChannelProbe` instead of
letting them escape.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

import httpx

from liquid.exceptions import BotChallengeError
from liquid.runtime.challenge import detect_captcha, is_login_redirect
from liquid.runtime.robots import RobotsGate
from liquid.runtime.ssrf import Resolver, SSRFError, SSRFGuardTransport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

TIMEOUT = 10.0
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 2
RETRY_AFTER_DEFAULT = 60.0
RETRY_AFTER_MAX = 24 * 3600.0
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

# Marketplaces whose terms forbid automated access: refused whatever the TLD or subdomain.
CLOSED_HOST_LABELS: frozenset[str] = frozenset({"mercadolibre", "mercadolivre"})
_INTERNAL_NAMES = frozenset({"localhost", "metadata", "metadata.google.internal", "metadata.goog", "instance-data"})
_INTERNAL_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".intranet",
    ".lan",
    ".home",
    ".corp",
    ".arpa",
    ".test",
    ".invalid",
    ".example",
    ".localdomain",
)
_HOST_RE = re.compile(r"(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}")


class ChannelError(Exception):
    """A shop could not be read. ``status`` is the :class:`ChannelProbe` status it maps to."""

    def __init__(self, code: str, status: str = "error", *, retry_after: float | None = None) -> None:
        super().__init__(code)
        self.code = code[:60]
        self.status = status
        self.retry_after = retry_after


class ReadOnlyError(ChannelError):
    """A write / checkout operation was asked for. It never reaches the network."""

    def __init__(self, operation: str) -> None:
        super().__init__("operation_not_read_only", "refused")
        self.operation = operation


def ensure_read_only(operation: str, allowed: frozenset[str]) -> None:
    """Gate every outbound operation through the adapter's closed read-only allowlist."""
    if operation not in allowed:
        raise ReadOnlyError(operation)


def narrow(closed: frozenset[str], requested: Iterable[str] | None) -> frozenset[str]:
    """Settings may only shrink the closed allowlist — never add to it."""
    return closed if requested is None else closed & frozenset(requested)


def site_of(host: str) -> str:
    return host[4:] if host.startswith("www.") else host


def within(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def normalize_domain(domain: str) -> str:
    """``Shop.Example.com`` / ``https://shop.example.com/x`` → ``shop.example.com``."""
    raw = domain.strip()
    if "://" not in raw:
        raw = f"https://{raw}"
    return check_url(raw)


def check_url(url: str, closed_hosts: Iterable[str] = ()) -> str:
    """The checked host of ``url``. Anything not allowed raises before DNS."""
    if not isinstance(url, str) or len(url) > 2048 or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        raise ChannelError("bad_url", "refused")
    try:
        parts = urlsplit(url)
        port = parts.port
        host = (parts.hostname or "").rstrip(".").lower()
    except ValueError:
        raise ChannelError("bad_url", "refused") from None
    if parts.scheme != "https" or port not in (None, 443):
        raise ChannelError("not_https_443", "refused")
    if parts.username is not None or parts.password is not None:
        raise ChannelError("credentials_in_url", "refused")
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass
    else:
        raise ChannelError("ip_literal", "refused")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise ChannelError("bad_host", "refused") from None
    if host in _INTERNAL_NAMES or host.endswith(_INTERNAL_SUFFIXES) or "." not in host:
        raise ChannelError("internal_host", "refused")
    if not _HOST_RE.fullmatch(host):
        raise ChannelError("bad_host", "refused")
    if is_closed_host(host, closed_hosts):
        raise ChannelError("closed_host", "closed_host")
    return host


def is_closed_host(host: str, extra: Iterable[str] = ()) -> bool:
    """Closed-host list: any label in :data:`CLOSED_HOST_LABELS`, or a listed domain (and its subdomains)."""
    labels = host.lower().split(".")
    if any(label in CLOSED_HOST_LABELS for label in labels):
        return True
    return any(within(host, d.lower().strip(".")) for d in extra if d)


def parse_retry_after(raw: str | None, now: datetime | None = None) -> float | None:
    """``Retry-After`` in seconds or as an HTTP date → seconds (capped at a day)."""
    value = (raw or "").strip()
    if not value:
        return None
    if value.isdigit():
        return min(float(value), RETRY_AFTER_MAX)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    seconds = (when - (now or datetime.now(UTC))).total_seconds()
    return min(max(seconds, 0.0), RETRY_AFTER_MAX)


@dataclass(frozen=True)
class Fetched:
    status: int
    headers: dict[str, str]
    body: bytes
    url: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.body).hexdigest()

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "").lower()

    def json(self) -> Any:
        """JSON body, or the JSON-RPC message of a ``text/event-stream`` reply."""
        text = self.body.decode("utf-8", errors="replace")
        try:
            if "text/event-stream" in self.content_type:
                for line in text.splitlines():
                    if line.startswith("data:") and line[5:].strip():
                        message = json.loads(line[5:])
                        if isinstance(message, dict) and ("result" in message or "error" in message):
                            return message
                raise ChannelError("bad_event_stream", "invalid_response")
            return json.loads(text)
        except (ValueError, RecursionError):
            raise ChannelError("not_json", "invalid_response") from None


class _PolicyTransport(httpx.AsyncBaseTransport):
    """Outermost transport: URL policy on every request (robots.txt fetches included)."""

    def __init__(self, inner: httpx.AsyncBaseTransport, closed_hosts: tuple[str, ...]) -> None:
        self._inner = inner
        self._closed = closed_hosts

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        check_url(str(request.url), self._closed)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class CommerceHTTP:
    """The one HTTP client of the commerce layer. Share it between adapters.

    ``transport`` is the innermost transport (``httpx.MockTransport`` in tests); the SSRF
    guard with IP pinning always wraps it. ``resolver`` replaces DNS. ``closed_hosts``
    extends the built-in closed list (it can't shrink it).
    """

    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: Resolver | None = None,
        closed_hosts: Iterable[str] = (),
        timeout: float = TIMEOUT,
        user_agent: str | None = None,
        respect_robots: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.closed_hosts = tuple(h.lower() for h in closed_hosts)
        self.timeout = timeout
        self.clock = clock
        self.respect_robots = respect_robots
        self.robots = RobotsGate(user_agent)
        inner = transport or httpx.AsyncHTTPTransport(retries=0)
        guarded = SSRFGuardTransport(inner, pin=True, strict=True, resolver=resolver)
        self._client = httpx.AsyncClient(
            transport=_PolicyTransport(guarded, self.closed_hosts),
            trust_env=False,
            follow_redirects=False,
            max_redirects=MAX_REDIRECTS,
            timeout=timeout,
            headers={"User-Agent": self.robots.user_agent},
        )
        self._paused: dict[str, float] = {}

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> CommerceHTTP:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def paused_for(self, host: str) -> float | None:
        until = self._paused.get(host)
        if until is None:
            return None
        left = until - self.clock()
        return left if left > 0 else None

    async def request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        max_bytes: int = MAX_BYTES,
        redirects: int = MAX_REDIRECTS,
    ) -> Fetched:
        redirects = max(0, min(redirects, MAX_REDIRECTS))
        body = None if json_body is None else json.dumps(json_body).encode("utf-8")
        send_headers = dict(headers or {})
        if body is not None:
            send_headers.setdefault("Content-Type", "application/json")
        requested = url
        try:
            async with asyncio.timeout(self.timeout):
                for hop in range(redirects + 1):
                    host = check_url(url, self.closed_hosts)
                    left = self.paused_for(host)
                    if left is not None:
                        raise ChannelError("retry_after", "busy", retry_after=left)
                    if self.respect_robots and not await self.robots.allowed(self._client, url):
                        raise ChannelError("robots_disallowed", "robots_disallowed")
                    fetched = await self._send_once(method, url, body, send_headers, max_bytes)
                    if fetched.status in _REDIRECT_STATUSES:
                        target = urljoin(url, fetched.headers.get("location", ""))
                        if is_login_redirect(requested, target):
                            raise BotChallengeError("redirected to a sign-in page", kind="login", url=target)
                        if not redirects:
                            raise ChannelError("redirect_refused", "refused")
                        if hop == redirects:
                            raise ChannelError("too_many_redirects", "refused")
                        if method != "GET" and fetched.status not in (307, 308):
                            raise ChannelError("redirect_changes_method", "refused")
                        url = target
                        continue
                    if fetched.status in (429, 503):
                        wait = parse_retry_after(fetched.headers.get("retry-after"))
                        wait = RETRY_AFTER_DEFAULT if wait is None else wait
                        self._paused[host] = self.clock() + wait
                        raise ChannelError(f"http_{fetched.status}", "busy", retry_after=wait)
                    if "html" in fetched.content_type:
                        kind = detect_captcha(fetched.body[:200_000].decode("utf-8", errors="replace"))
                        if kind is not None:
                            raise BotChallengeError(f"{kind} challenge", kind=kind, url=fetched.url)
                    return fetched
        except TimeoutError:
            raise ChannelError("timeout", "unreachable") from None
        raise ChannelError("unreachable", "unreachable")  # pragma: no cover — the loop always exits

    async def _send_once(
        self, method: str, url: str, body: bytes | None, headers: dict[str, str], max_bytes: int
    ) -> Fetched:
        try:
            async with self._client.stream(method, url, content=body, headers=headers) as response:
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > max_bytes:
                    raise ChannelError("too_large", "invalid_response")
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw += chunk
                    if len(raw) > max_bytes:
                        raise ChannelError("too_large", "invalid_response")
                return Fetched(
                    status=response.status_code,
                    headers={k.lower(): v for k, v in response.headers.items()},
                    body=bytes(raw),
                    url=url,
                )
        except SSRFError:
            raise ChannelError("internal_address", "refused") from None
        except httpx.TimeoutException:
            raise ChannelError("timeout", "unreachable") from None
        except httpx.HTTPError:
            raise ChannelError("unreachable", "unreachable") from None
