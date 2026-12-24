"""HTML-grid transport driver — turn any list/detail website into records.

Where the HTTP driver expects a JSON body, this driver expects HTML and a
:class:`~liquid.transport._html.GridSchema` in ``Endpoint.transport_meta``. It
fetches the grid page, enumerates records, and — when fields live on each
record's own page — fans out the N+1 detail fetches through the shared httpx
client (so the SSRF guard, redirects and pool all still apply). The output is
the same protocol-agnostic ``list[dict]`` every other driver returns, so
mapping, query, ``to_tools`` and sync above it are entirely unchanged: a scraped
catalogue is indistinguishable from a JSON API once it reaches the Fetcher.

The schema is field-generic (see :mod:`liquid.transport._html`), so the driver
is modality-agnostic — news feed, product catalogue, job board all flow through
the same code. The only HTML-specific logic in Liquid lives here and in the
matching discovery strategy.

Two modes:

- **grid** (default) — a list/detail page described by a :class:`GridSchema`;
- **page** — ``transport_meta["mode"] = "page"`` (or a ``"page": {...}`` block):
  one open document (a notice, a resolution, a profile) parsed without a
  site-specific schema into ``{title, fields, tables, sections, text}`` by
  :mod:`liquid.transport._page`. ``records`` = ``"page"`` (one record),
  ``"sections"`` or ``"tables"`` (one record per table row).

``transport_meta["pii"]`` (``true`` or ``{"kinds": [...], "fields": [...]}``)
masks e-mails, phones and RUTs in the records (see :mod:`liquid.runtime.pii`).

Politeness and safety gates (all on by default):

- **robots.txt** — disallowed pages are not fetched; a ``Crawl-delay`` paces
  every request to that origin, on one-off ``fetch`` as well as in ``sense``
  (sequential, at least that many seconds apart, across calls);
- **pacing** — the adapter's :class:`~liquid.sync.pacing.RequestPacer`
  (``RateLimits.max_concurrency`` / ``min_interval_seconds``) and
  ``transport_meta["max_concurrency"]`` / ``["min_interval_seconds"]`` cap the
  grid + detail fan-out (``max_concurrency=1`` = strictly sequential);
- **CAPTCHA / login gate** — a reCAPTCHA / hCaptcha / Turnstile / captcha-form
  page or a redirect to a sign-in page stops the fetch immediately with
  :class:`~liquid.exceptions.BotChallengeError`. Challenges are never solved,
  bypassed or retried;
- **honest User-Agent** — ``LiquidBot/<version>`` by default, configurable via
  ``transport_meta["user_agent"]``, a ``User-Agent`` header, or the
  ``LIQUID_USER_AGENT`` env var. robots.txt rules are matched against the
  configured agent's product token.

Requires the ``scrape`` extra (``pip install 'liquid-api[scrape]'``); BeautifulSoup
is imported lazily inside the parse path so the core stays dependency-free.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

from liquid.exceptions import BotChallengeError
from liquid.runtime.challenge import detect_challenge
from liquid.runtime.pii import masker_from_config
from liquid.runtime.redact import redact_text
from liquid.runtime.robots import RobotsGate, default_user_agent, respect_robots
from liquid.runtime.ssrf import SSRFError
from liquid.sync.pacing import RequestPacer
from liquid.transport._html import (
    GridSchema,
    enumerate_rows,
    extract_field,
    normalize_schema,
    parse_html,
)
from liquid.transport._page import PageSchema, page_records, parse_page
from liquid.transport.base import DriverResponse, FetchContext, SenseEvent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from liquid.transport.base import SenseContext

logger = logging.getLogger(__name__)

# Default cap on concurrent detail-page fetches per grid so a 50-row feed doesn't
# open 50 sockets at once against one host. ``transport_meta["max_concurrency"]``
# (or the adapter's pacer) lowers it — ``1`` fetches detail pages one by one.
_DETAIL_CONCURRENCY = 8

# Floor for the sense poll interval. Scraping a live site every couple of seconds
# is abusive; perception of a feed/grid doesn't need sub-minute latency anyway, so
# a too-eager caller interval is raised to this.
_MIN_SENSE_INTERVAL = 15.0

# Bound the per-stream seen-set so a long-running sense over a high-churn feed
# can't grow memory without limit — feeds rotate, so old keys won't reappear.
_SEEN_CAP = 10_000

# Honest, identifiable bot UA — never a spoofed browser. Respecting robots.txt is
# meaningless if you lie about who you are to dodge the rules aimed at you.
_UA = default_user_agent()


def is_page_mode(meta: dict) -> bool:
    """``transport_meta`` asks for single-document parsing (``mode="page"`` or a ``page`` block)."""
    return meta.get("mode") == "page" or isinstance(meta.get("page"), dict)


def resolve_user_agent(meta: dict | None, headers: dict[str, str] | None = None) -> str:
    """The User-Agent for a scrape: ``transport_meta`` > request header > env > default."""
    configured = (meta or {}).get("user_agent")
    if configured:
        return str(configured)
    for k, v in (headers or {}).items():
        if k.lower() == "user-agent" and v:
            return v
    env = os.environ.get("LIQUID_USER_AGENT", "").strip()
    return env or _UA


def _origin(url: str) -> str:
    split = urlsplit(url)
    return f"{split.scheme}://{split.netloc}"


class _Session:
    """One fetch/sense run: shared client, UA, pacers and the challenge gate."""

    def __init__(
        self,
        driver: HTMLScrapeDriver,
        client: httpx.AsyncClient,
        meta: dict,
        headers: dict[str, str] | None,
        *,
        adapter_pacer: RequestPacer | None,
        respect: bool,
    ) -> None:
        self.driver = driver
        self.client = client
        self.user_agent = resolve_user_agent(meta, headers)
        self.headers = {k: v for k, v in (headers or {}).items() if k.lower() != "user-agent"}
        self.gate: RobotsGate | None = driver.gate_for(self.user_agent) if respect else None
        self.login_patterns = list(meta.get("login_url_patterns") or [])
        self._pacers: list[RequestPacer] = [p for p in (adapter_pacer, driver.meta_pacer(meta)) if p and p.active]
        conc = meta.get("max_concurrency") or (adapter_pacer.max_concurrency if adapter_pacer else None)
        self.detail_concurrency = max(1, min(int(conc), _DETAIL_CONCURRENCY)) if conc else _DETAIL_CONCURRENCY

    async def allowed(self, url: str) -> bool:
        return self.gate is None or await self.gate.allowed(self.client, url)

    async def crawl_delay(self, url: str) -> float | None:
        if self.gate is None:
            return None
        return await self.gate.crawl_delay(self.client, url)

    async def get(self, url: str, params: dict | None) -> tuple[str | None, int, str | None]:
        """GET a page through every applicable pacer, then run the challenge gate.

        Raises :class:`BotChallengeError` on a CAPTCHA / login-wall page.
        """
        pacers = list(self._pacers)
        delay = await self.crawl_delay(url)
        if delay:
            pacers.append(self.driver.origin_pacer(_origin(url), delay))
        async with AsyncExitStack() as stack:
            for pacer in pacers:  # always the same order → no lock-order deadlock
                await stack.enter_async_context(pacer.slot())
            text, status, err, final_url, body = await _get(self.client, url, params, self.headers, self.user_agent)
        challenge = detect_challenge(body, requested_url=url, final_url=final_url, login_patterns=self.login_patterns)
        if challenge is not None:
            safe_url = redact_text(challenge.url)
            logger.warning("html_scrape stopped: %s at %s (%s)", challenge.kind, safe_url, challenge.evidence)
            raise BotChallengeError(
                f"Stopped at a {challenge.kind} page on {safe_url} ({challenge.evidence}). "
                "Liquid does not solve or bypass CAPTCHAs or sign-in walls.",
                kind=challenge.kind,
                url=safe_url,
                details={"status": status},
            )
        return text, status, err


class HTMLScrapeDriver:
    scheme = "html_scrape"
    # Several requests per fetch (grid + detail pages): the driver takes a pacer
    # slot per request itself instead of the Fetcher holding one for the call.
    paces_requests = True

    def __init__(self) -> None:
        # One robots cache per user-agent (the driver is registered once), so
        # robots.txt is fetched at most hourly per origin across all calls.
        self._robots = RobotsGate(_UA)
        self._gates: dict[str, RobotsGate] = {_UA: self._robots}
        # Crawl-delay pacers per origin and transport_meta pacers, shared across
        # calls so separate one-off fetches are spaced out too.
        self._origin_pacers: dict[str, RequestPacer] = {}
        self._meta_pacers: dict[tuple[int | None, float], RequestPacer] = {}

    def gate_for(self, user_agent: str) -> RobotsGate:
        gate = self._gates.get(user_agent)
        if gate is None:
            gate = self._gates[user_agent] = RobotsGate(user_agent)
        return gate

    def origin_pacer(self, origin: str, delay: float) -> RequestPacer:
        pacer = self._origin_pacers.get(origin)
        if pacer is None or pacer.min_interval_seconds != delay:
            pacer = self._origin_pacers[origin] = RequestPacer(max_concurrency=1, min_interval_seconds=delay)
        return pacer

    def meta_pacer(self, meta: dict) -> RequestPacer | None:
        conc = meta.get("max_concurrency")
        interval = float(meta.get("min_interval_seconds") or 0.0)
        if not conc and interval <= 0:
            return None
        key = (int(conc) if conc else None, interval)
        pacer = self._meta_pacers.get(key)
        if pacer is None:
            pacer = self._meta_pacers[key] = RequestPacer(max_concurrency=key[0], min_interval_seconds=interval)
        return pacer

    def reset(self) -> None:
        """Drop cached robots.txt files and pacer state (tests, long-lived processes)."""
        for gate in self._gates.values():
            gate._cache.clear()
            gate._delays.clear()
        self._origin_pacers.clear()
        self._meta_pacers.clear()

    async def fetch(self, ctx: FetchContext) -> DriverResponse:
        assert ctx.http_client is not None, "html_scrape driver requires an http_client"
        meta = ctx.endpoint.transport_meta or {}
        if is_page_mode(meta):
            return await self._fetch_page(ctx, meta)
        schema = normalize_schema(meta)
        if not schema.link_selector and not schema.row_selector:
            return DriverResponse(
                status_code=400,
                error_body="html_scrape schema has neither row_selector nor link_selector",
            )

        respect = respect_robots(meta)
        session = _Session(self, ctx.http_client, meta, ctx.headers, adapter_pacer=ctx.pacer, respect=respect)
        grid_url = f"{ctx.base_url.rstrip('/')}{ctx.endpoint.path}"
        if not await session.allowed(grid_url):
            return DriverResponse(
                status_code=403,
                error_body=(
                    f"blocked by robots.txt: {grid_url} — set LIQUID_RESPECT_ROBOTS=false "
                    "or transport_meta['respect_robots']=false to override if you have permission"
                ),
            )

        page_text, status, err = await session.get(grid_url, ctx.params)
        if page_text is None:
            return DriverResponse(status_code=status, error_body=err)

        page = parse_html(page_text)
        rows = enumerate_rows(page, schema, grid_url)
        if not rows:
            # The grid selector matched nothing — almost always a re-skin since
            # discovery. Report it as 410 Gone (the records we discovered are no
            # longer there) so the Fetcher raises EndpointGoneError: a
            # non-retryable signal to re-discover, not a transient 5xx that would
            # be blindly retried. This is the self-healing escalation hook.
            return DriverResponse(
                status_code=410,
                error_body=(
                    f"stale schema: {'row_selector' if schema.row_selector else 'link_selector'} "
                    f"matched 0 elements on {grid_url} — re-discovery recommended"
                ),
            )

        records = await _extract_records(session, schema, rows, grid_url)

        # If every record came back empty, the per-field selectors (not the row
        # selector) have drifted — same stale-schema escalation.
        if records and not any(_non_empty(r) for r in records):
            return DriverResponse(
                status_code=410,
                error_body=(
                    f"stale schema: all {len(records)} records extracted empty on {grid_url} — re-discovery recommended"
                ),
            )

        if (masker := masker_from_config(meta.get("pii"))) is not None:
            records = masker(records)
        return DriverResponse(status_code=200, records=records, next_cursor=None)

    async def _fetch_page(self, ctx: FetchContext, meta: dict) -> DriverResponse:
        """Single-document mode: one page → structured record(s), no grid schema needed."""
        respect = respect_robots(meta)
        session = _Session(self, ctx.http_client, meta, ctx.headers, adapter_pacer=ctx.pacer, respect=respect)
        url = f"{ctx.base_url.rstrip('/')}{ctx.endpoint.path}"
        if not await session.allowed(url):
            return DriverResponse(
                status_code=403,
                error_body=(
                    f"blocked by robots.txt: {url} — set LIQUID_RESPECT_ROBOTS=false "
                    "or transport_meta['respect_robots']=false to override if you have permission"
                ),
            )
        text, status, err = await session.get(url, ctx.params)
        if text is None:
            return DriverResponse(status_code=status, error_body=err)
        page_schema = PageSchema.from_meta(meta)
        records = page_records(parse_page(text, page_schema, url=redact_text(url)), page_schema)
        if (masker := masker_from_config(meta.get("pii"))) is not None:
            records = masker(records)
        return DriverResponse(status_code=200, records=records, next_cursor=None)

    async def sense(self, ctx: SenseContext) -> AsyncIterator[SenseEvent]:
        """Perceive new records as the grid updates — afferent delta-poll.

        Unlike the SQL backends (which watch a monotonic key), a grid has no
        ordering guarantee — new articles/products are prepended — so the
        watermark here is record *identity* (the detail URL, else a content
        hash). The first poll establishes a baseline and emits nothing; every
        subsequent poll yields only records whose key wasn't seen before, with
        their fields fully extracted (detail pages fetched for new items only).
        So ``sense`` perceives *updates from now on*, not a backfill of the
        current page. Each event is ``modality="data"``; its cursor is the
        record key. The loop owns polling, bounds (``max_events`` /
        ``max_seconds``) and politeness (interval floored to keep scraping civil).
        A CAPTCHA or login wall ends the stream with :class:`BotChallengeError`.
        """
        assert ctx.http_client is not None, "html_scrape driver requires an http_client"
        schema = normalize_schema(ctx.endpoint.transport_meta or {})
        if not schema.link_selector and not schema.row_selector:
            return

        meta = ctx.endpoint.transport_meta or {}
        respect = respect_robots(meta)
        session = _Session(self, ctx.http_client, meta, None, adapter_pacer=ctx.pacer, respect=respect)
        grid_url = f"{ctx.base_url.rstrip('/')}{ctx.endpoint.path}"
        if not await session.allowed(grid_url):
            logger.info("html_scrape sense declined: %s is disallowed by robots.txt", grid_url)
            return

        # Politeness floor — overridable per schema (a discovered grid knows its
        # own cadence via cron_frequency and can opt into faster/slower polling).
        # A robots Crawl-delay raises the floor further: an unattended poll loop is
        # exactly the recurring traffic that directive is meant to pace.
        floor = float(meta.get("min_poll_interval", _MIN_SENSE_INTERVAL))
        if (delay := await session.crawl_delay(grid_url)) is not None:
            floor = max(floor, delay)
        interval = max(ctx.poll_interval, floor)
        masker = masker_from_config(meta.get("pii"))
        seen: set[str] = set()
        baseline = True
        emitted = 0
        loop = asyncio.get_running_loop()
        deadline = (loop.time() + ctx.max_seconds) if ctx.max_seconds is not None else None

        while True:
            text, _status, _err = await session.get(grid_url, ctx.params)
            if text is not None:
                rows = enumerate_rows(parse_html(text), schema, grid_url)
                # Newest-first feeds list the latest record at the top; reverse
                # the freshly-seen ones so events arrive oldest→newest.
                fresh = []
                for row in rows:
                    key = row.url or _content_key(row, schema)
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    fresh.append((key, row))
                if len(seen) > _SEEN_CAP:  # keep only the most recent keys
                    seen = {k for k, _ in fresh}

                if not baseline and fresh:
                    new_rows = [row for _key, row in reversed(fresh)]
                    records = await _extract_records(session, schema, new_rows, grid_url)
                    if masker is not None:
                        records = masker(records)
                    for (key, _row), record in zip(reversed(fresh), records, strict=False):
                        yield SenseEvent(source=ctx.endpoint.path, payload=record, cursor=key)
                        emitted += 1
                        if ctx.max_events is not None and emitted >= ctx.max_events:
                            return
                baseline = False

            if deadline is not None and loop.time() >= deadline:
                return
            await asyncio.sleep(interval)


def _content_key(row: object, schema: GridSchema) -> str:
    """Identity for a record with no detail URL — a hash of its row-scope text."""
    node = getattr(row, "node", None)
    text = node.get_text(" ", strip=True)[:200] if node is not None else ""
    return str(hash(text)) if text else ""


async def _extract_records(
    session: _Session,
    schema: GridSchema,
    rows: list,
    grid_url: str,
) -> list[dict]:
    """Build one dict per row, fetching detail pages (bounded concurrency) when needed.

    A detail page disallowed by robots.txt is skipped (the record keeps its
    row-scope fields) rather than failing the whole grid. A detail page that is a
    CAPTCHA / login wall stops everything: no further detail requests are made and
    :class:`BotChallengeError` is raised.
    """
    detail_pages: dict[int, object] = {}
    if schema.has_detail_fields:
        sem = asyncio.Semaphore(session.detail_concurrency)
        challenges: list[BotChallengeError] = []

        async def load(idx: int, url: str) -> None:
            if challenges:
                return
            if not await session.allowed(url):
                logger.debug("skipping detail page disallowed by robots.txt: %s", url)
                return
            async with sem:
                if challenges:  # another page hit a challenge while we waited
                    return
                try:
                    text, _status, _err = await session.get(url, None)
                except BotChallengeError as e:
                    challenges.append(e)
                    return
            if text is not None:
                detail_pages[idx] = parse_html(text)

        await asyncio.gather(
            *(load(i, r.url) for i, r in enumerate(rows) if r.url),
            return_exceptions=True,
        )
        if challenges:
            raise challenges[0]

    treat_as_row = not schema.detail
    records: list[dict] = []
    for i, row in enumerate(rows):
        detail_node = detail_pages.get(i)
        rec: dict[str, object] = {}
        for name, spec in schema.fields.items():
            rec[name] = extract_field(
                spec,
                row_node=row.node,
                detail_node=detail_node,
                row_url=grid_url,
                detail_url=row.url,
                treat_as_row=treat_as_row,
            )
        if row.url:
            rec.setdefault("url", row.url)
        records.append(rec)
    return records


async def _get(
    client: httpx.AsyncClient,
    url: str,
    params: dict | None,
    headers: dict[str, str] | None,
    user_agent: str = _UA,
) -> tuple[str | None, int, str | None, str | None, str]:
    """GET a page through the shared client.

    Returns ``(text, status, error, final_url, body)``: ``text`` only on success,
    ``body`` always (the full response text, also on an error status, so the
    challenge gate sees a CAPTCHA served with a 403/429/503).
    """
    req_headers = {"Accept-Language": "en,es,pt;q=0.8"}
    if headers:
        req_headers.update(headers)
    req_headers["User-Agent"] = user_agent
    try:
        resp = await client.request("GET", url, params=params or None, headers=req_headers, follow_redirects=True)
    except (httpx.HTTPError, httpx.InvalidURL, SSRFError, OSError) as e:  # network/SSRF — map like a 503
        # Anything else (e.g. a budget hook refusing the request) propagates.
        return None, 503, redact_text(f"{type(e).__name__}: {e}")[:500], None, ""
    final_url = str(resp.url)
    body = resp.text
    if not resp.is_success:
        return None, resp.status_code, redact_text(body[:500]), final_url, body
    return body, resp.status_code, None, final_url, body


def _non_empty(record: dict) -> bool:
    """A record counts as extracted if any field other than ``url`` is set."""
    return any(v for k, v in record.items() if k != "url")
