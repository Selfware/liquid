"""HTTP/REST transport driver — the default protocol.

This is the behaviour the Fetcher had inline before the transport split: build
``base_url + path``, issue the request through the shared httpx client (so the
SSRF guard, redirects, and connection pool all still apply), then on success
unwrap records via the configured selector and read the next pagination cursor.

It never raises on an HTTP error status — it returns the raw response in
:attr:`DriverResponse.raw` and lets :func:`liquid.sync.fetcher._check_response`
map it to a recovery exception, preserving the exact prior error semantics.
"""

from __future__ import annotations

import httpx

from liquid.runtime.redact import redact_text
from liquid.transport.base import DriverResponse, FetchContext


class HTTPDriver:
    scheme = "http"

    async def fetch(self, ctx: FetchContext) -> DriverResponse:
        assert ctx.http_client is not None, "HTTP driver requires an http_client"
        url = f"{ctx.base_url.rstrip('/')}{ctx.endpoint.path}"
        try:
            response = await ctx.http_client.request(
                method=ctx.endpoint.method,
                url=url,
                params=ctx.params,
                headers=ctx.headers,
                auth=ctx.auth,
                follow_redirects=True,
            )
        except httpx.RequestError as e:
            raise _redacted(e) from None
        headers = dict(response.headers)
        if not response.is_success:
            return DriverResponse(
                status_code=response.status_code,
                headers=headers,
                error_body=redact_text(response.text[:500]),
                raw=response,
            )
        data = response.json()
        return DriverResponse(
            status_code=response.status_code,
            headers=headers,
            records=ctx.selector.select(data),
            next_cursor=ctx.pagination.extract_next_cursor(response),
            raw=response,
        )


def _redacted(exc: httpx.RequestError) -> httpx.RequestError:
    """The same network error with query-string secrets masked in its message."""
    message = str(exc)
    masked = redact_text(message)
    if masked == message:
        return exc
    try:
        request = exc.request
    except RuntimeError:  # error raised before a request was attached
        request = None
    try:
        return type(exc)(masked, request=request)
    except Exception:  # unusual subclass signature — fall back to the base type
        return httpx.RequestError(masked, request=request)
