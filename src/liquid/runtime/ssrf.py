"""SSRF guard for outbound discovery/fetch traffic.

Liquid's job is to fetch arbitrary, caller-supplied URLs server-side — which is
exactly the SSRF primitive. When Liquid runs as a hosted, multi-tenant service
(or an agent acts on untrusted input), a caller could point it at internal
services or the cloud metadata endpoint (``169.254.169.254``) and read the
response back. This transport resolves each request's host and refuses to
connect to loopback / private / link-local / reserved addresses.

Defense-in-depth note: this blocks the realistic attacks (metadata, localhost,
RFC1918 literals, and hostnames that resolve into those ranges). By default a
determined DNS-rebinding attacker can still race the resolve/connect window.
``SSRFGuardTransport(..., pin=True)`` closes it: the connection goes to the very
address that was checked (the ``Host`` header and TLS SNI keep the original name,
so the certificate is still verified against it). ``strict=True`` also refuses
every non-global address (CGNAT, IPv4-mapped / NAT64 forms of internal ranges,
6to4 and Teredo). Network egress isolation remains the durable fix — use both.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable

import httpx

_BLOCKED_HOSTNAMES = {"metadata.google.internal", "metadata.goog"}


class SSRFError(Exception):
    """Raised when an outbound request targets a disallowed address."""


def is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for addresses an outbound API call must never reach."""
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local  # covers 169.254.0.0/16 (cloud metadata) + fe80::/10
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_multicast
    )


_NAT64 = ipaddress.ip_network("64:ff9b::/96")

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str, int], Awaitable[list[IPAddress]]]


def is_non_public_ip(ip: IPAddress) -> bool:
    """Stricter than :func:`is_blocked_ip`: True for anything that is not a global unicast address.

    Adds carrier-grade NAT (``100.64.0.0/10``), documentation and benchmark ranges, and
    unwraps IPv6 forms that can smuggle an internal IPv4 address (IPv4-mapped, NAT64);
    6to4 and Teredo addresses are refused outright.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_non_public_ip(ip.ipv4_mapped)
        if ip in _NAT64:
            return is_non_public_ip(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip.sixtofour is not None or ip.teredo is not None:
            return True
    return is_blocked_ip(ip) or not ip.is_global


async def _resolve(host: str, port: int) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]  # already a literal
    except ValueError:
        pass
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    return [ipaddress.ip_address(info[4][0]) for info in infos]


class SSRFGuardTransport(httpx.AsyncBaseTransport):
    """Wraps a transport, rejecting requests to internal/metadata addresses.

    ``pin=True`` sends the request to the checked IP itself (no second DNS lookup, so
    no rebinding window); ``strict=True`` uses :func:`is_non_public_ip`; ``resolver``
    replaces the system DNS lookup (tests, custom resolvers).
    """

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        pin: bool = False,
        strict: bool = False,
        resolver: Resolver | None = None,
    ) -> None:
        self._inner = inner
        self._pin = pin
        self._strict = strict
        self._resolver = resolver or _resolve

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if not host:
            raise SSRFError("request has no host")
        if host.lower() in _BLOCKED_HOSTNAMES:
            raise SSRFError(f"blocked metadata host: {host}")
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        try:
            ips = await self._resolver(host, port)
        except (OSError, UnicodeError, ValueError) as e:
            raise SSRFError(f"could not resolve {host}: {e}") from e
        if not ips:
            raise SSRFError(f"could not resolve {host}")
        check = is_non_public_ip if self._strict else is_blocked_ip
        for ip in ips:
            if check(ip):
                raise SSRFError(f"blocked address {ip} for host {host} (internal/metadata)")
        if self._pin:
            request = _pinned(request, host, ips[0])
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _pinned(request: httpx.Request, host: str, ip: IPAddress) -> httpx.Request:
    """The same request aimed at ``ip``; ``Host`` and TLS SNI keep the checked name."""
    if str(ip) == host.strip("[]"):
        return request  # already a literal — nothing to pin
    request.url = request.url.copy_with(host=str(ip))
    request.headers["Host"] = request.headers.get("Host") or host
    request.extensions = {**request.extensions, "sni_hostname": host}
    return request


def guarded_transport(*, local_address: str | None = None) -> SSRFGuardTransport:
    """An SSRF-guarded async transport, optionally pinned to a local egress IP."""
    return SSRFGuardTransport(httpx.AsyncHTTPTransport(local_address=local_address))
