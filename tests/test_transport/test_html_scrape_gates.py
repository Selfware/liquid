"""html_scrape safety gates: CAPTCHA / login walls stop at once (0 bypasses,
0 retries), Crawl-delay paces one-off fetches, detail fan-out honours
max_concurrency, and the User-Agent is configurable. Hermetic (MockTransport).
"""

from __future__ import annotations

import asyncio
import itertools

import httpx
import pytest

from liquid.exceptions import AuthError, BotChallengeError, RateLimitError, ServiceDownError
from liquid.models.schema import Endpoint
from liquid.runtime.challenge import detect_captcha, detect_challenge, is_login_redirect
from liquid.sync.fetcher import Fetcher
from liquid.sync.pacing import RequestPacer
from liquid.transport import get_driver


class FakeVault:
    async def store(self, key, value): ...
    async def get(self, key):
        return "tok"

    async def delete(self, key): ...


@pytest.fixture(autouse=True)
def _reset_driver(monkeypatch):
    monkeypatch.delenv("LIQUID_USER_AGENT", raising=False)
    get_driver("html_scrape").reset()
    yield
    get_driver("html_scrape").reset()


FEED = """<html><body><ul>
<li class="item"><a class="ttl" href="/a/1">One</a></li>
<li class="item"><a class="ttl" href="/a/2">Two</a></li>
<li class="item"><a class="ttl" href="/a/3">Three</a></li>
</ul></body></html>"""

ARTICLE = "<html><body><h1>Headline {n}</h1><p class='b'>Body {n}</p></body></html>"

RECAPTCHA = """<html><head><script src="https://www.google.com/recaptcha/api.js" async defer></script></head>
<body><form action="/verify"><div class="g-recaptcha" data-sitekey="x"></div></form></body></html>"""

HCAPTCHA = """<html><body><div class="h-captcha" data-sitekey="y"></div>
<script src="https://js.hcaptcha.com/1/api.js"></script></body></html>"""

ARTICLE_ABOUT_CAPTCHAS = """<html><body><h1>Why CAPTCHA tests annoy everyone</h1>
<p class='b'>A captcha is a challenge-response test. reCAPTCHA and hCaptcha are popular.</p></body></html>"""

META_DETAIL = {
    "row_selector": "li.item",
    "link_selector": "a.ttl",
    "detail": True,
    "fields": {"title": {"selector": "h1", "scope": "detail"}, "body": {"selector": "p.b", "scope": "detail"}},
}
META_ROW = {
    "row_selector": "li.item",
    "link_selector": "a.ttl",
    "detail": False,
    "fields": {"title": {"selector": "a.ttl", "scope": "row"}},
}


def _endpoint(meta: dict, path: str = "/news") -> Endpoint:
    return Endpoint(path=path, protocol="html_scrape", transport_meta=meta)


def _site(robots: str | None = None, pages: dict | None = None, log: list | None = None):
    pages = pages or {}

    def handler(req: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(req)
        path = req.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text=robots) if robots else httpx.Response(404)
        if path in pages:
            page = pages[path]
            return page if isinstance(page, httpx.Response) else httpx.Response(200, text=page)
        if path == "/news":
            return httpx.Response(200, text=FEED)
        if path.startswith("/a/"):
            return httpx.Response(200, text=ARTICLE.format(n=path.rsplit("/", 1)[-1]))
        return httpx.Response(404, text="nope")

    return handler


async def _fetch(handler, endpoint, *, pacer: RequestPacer | None = None, headers=None):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = Fetcher(http_client=client, vault=FakeVault(), pacer=pacer, extra_headers=headers)
        return await fetcher.fetch(endpoint=endpoint, base_url="https://site.test", auth_ref="k")


def _paths(log: list[httpx.Request]) -> list[str]:
    return [r.url.path for r in log if r.url.path != "/robots.txt"]


# --- CAPTCHA / login gate ----------------------------------------------------


async def test_recaptcha_grid_stops_immediately_without_retry():
    log: list[httpx.Request] = []
    handler = _site(pages={"/news": RECAPTCHA}, log=log)
    with pytest.raises(BotChallengeError) as ei:
        await _fetch(handler, _endpoint(META_DETAIL))
    assert ei.value.kind == "recaptcha"
    assert ei.value.recovery is not None and ei.value.recovery.retry_safe is False
    assert _paths(log) == ["/news"]  # one request, no detail pages, no second attempt
    # Not something the default retry policy would retry.
    assert not isinstance(ei.value, (ServiceDownError, RateLimitError))


async def test_hcaptcha_served_with_403_is_a_challenge_not_an_auth_error():
    handler = _site(pages={"/news": httpx.Response(403, text=HCAPTCHA)})
    with pytest.raises(BotChallengeError) as ei:
        await _fetch(handler, _endpoint(META_ROW))
    assert ei.value.kind == "hcaptcha"


async def test_redirect_to_login_page_stops():
    pages = {
        "/news": httpx.Response(302, headers={"location": "https://site.test/users/sign_in?next=/news"}),
        "/users/sign_in": "<html><body><form><input type='password' name='p'></form></body></html>",
    }
    with pytest.raises(BotChallengeError) as ei:
        await _fetch(_site(pages=pages), _endpoint(META_ROW))
    assert ei.value.kind == "login"
    assert "/users/sign_in" in ei.value.url


async def test_captcha_on_a_detail_page_stops_the_whole_fetch():
    log: list[httpx.Request] = []
    handler = _site(pages={"/a/1": RECAPTCHA}, log=log)
    meta = {**META_DETAIL, "max_concurrency": 1}
    with pytest.raises(BotChallengeError):
        await _fetch(handler, _endpoint(meta))
    # Sequential detail fetches: the challenge on /a/1 means /a/2 and /a/3 are never requested.
    assert _paths(log) == ["/news", "/a/1"]


async def test_article_about_captchas_is_not_a_challenge():
    handler = _site(pages={"/a/1": ARTICLE_ABOUT_CAPTCHAS})
    result = await _fetch(handler, _endpoint(META_DETAIL))
    assert result.records[0]["title"] == "Why CAPTCHA tests annoy everyone"


@pytest.mark.parametrize(
    ("html", "kind"),
    [
        (RECAPTCHA, "recaptcha"),
        (HCAPTCHA, "hcaptcha"),
        ('<div class="cf-turnstile" data-sitekey="z"></div>', "turnstile"),
        ("<script>window._cf_chl_opt={cvId:'3'}</script>", "cloudflare_challenge"),
        ('<form><img src="/captcha.php?id=4"><input name="captcha_code"></form>', "captcha_form"),
        ("<p>Plain page that mentions a captcha in prose.</p>", None),
        ("", None),
    ],
)
def test_detect_captcha_markers(html, kind):
    assert detect_captcha(html) == kind


def test_login_redirect_detection():
    assert is_login_redirect("https://s.test/data", "https://s.test/login?next=/data")
    assert is_login_redirect("https://s.test/data", "https://s.test/es/iniciar-sesion")
    assert not is_login_redirect("https://s.test/login", "https://s.test/login")  # asked for it directly
    assert not is_login_redirect("https://s.test/a", "https://s.test/b")
    assert is_login_redirect("https://s.test/a", "https://idp.test/portal", ["idp\\.test/portal"])
    assert detect_challenge("<p>ok</p>", requested_url="https://s.test/a") is None


async def test_sense_stream_ends_on_challenge():
    from liquid.transport.base import SenseContext

    handler = _site(pages={"/news": RECAPTCHA})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ctx = SenseContext(
            endpoint=_endpoint(META_ROW),
            base_url="https://site.test",
            params={},
            vault=FakeVault(),
            auth_ref="k",
            max_seconds=1,
            http_client=client,
        )
        with pytest.raises(BotChallengeError):
            async for _ in get_driver("html_scrape").sense(ctx):
                pass


# --- Crawl-delay on one-off fetch, max_concurrency ----------------------------


async def test_crawl_delay_paces_a_one_off_fetch_and_separate_calls():
    log: list[httpx.Request] = []
    times: list[float] = []
    inner = _site(robots="User-agent: *\nCrawl-delay: 0.05\n", log=log)
    loop = asyncio.get_running_loop()

    def handler(req):
        if req.url.path != "/robots.txt":
            times.append(loop.time())
        return inner(req)

    await _fetch(handler, _endpoint(META_DETAIL))  # grid + 3 detail pages
    await _fetch(handler, _endpoint(META_ROW))  # a second, separate call
    assert len(times) == 5
    gaps = [b - a for a, b in itertools.pairwise(times)]
    assert all(g >= 0.045 for g in gaps), gaps


async def test_detail_fanout_respects_max_concurrency_one():
    in_flight = peak = 0
    inner = _site()

    async def handler(req):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return inner(req)

    result = await _fetch(handler, _endpoint({**META_DETAIL, "max_concurrency": 1}))
    assert [r["title"] for r in result.records] == ["Headline 1", "Headline 2", "Headline 3"]
    assert peak == 1


async def test_adapter_pacer_applies_to_every_scrape_request():
    in_flight = peak = 0
    inner = _site()

    async def handler(req):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return inner(req)

    # The adapter-level pacer (RateLimits.max_concurrency=1) must not deadlock the
    # multi-request driver and must keep detail pages sequential.
    await _fetch(handler, _endpoint(META_DETAIL), pacer=RequestPacer(max_concurrency=1))
    assert peak == 1


async def test_default_detail_fanout_is_still_parallel():
    in_flight = peak = 0
    inner = _site()

    async def handler(req):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return inner(req)

    await _fetch(handler, _endpoint(META_DETAIL))
    assert peak > 1


# --- configurable User-Agent ------------------------------------------------


async def test_user_agent_from_transport_meta_drives_requests_and_robots():
    log: list[httpx.Request] = []
    robots = "User-agent: AcmeBot\nDisallow: /news\n\nUser-agent: *\nDisallow:\n"
    handler = _site(robots=robots, log=log)

    # Default LiquidBot is allowed…
    await _fetch(handler, _endpoint(META_ROW))
    assert log[-1].headers["user-agent"].startswith("LiquidBot/")

    # …a configured AcmeBot is matched against its own robots group and blocked.
    with pytest.raises(AuthError, match=r"robots\.txt"):
        await _fetch(handler, _endpoint({**META_ROW, "user_agent": "AcmeBot/2.0 (+https://acme.test/bot)"}))
    assert log[-1].url.path == "/robots.txt"
    assert log[-1].headers["user-agent"] == "AcmeBot/2.0 (+https://acme.test/bot)"


async def test_user_agent_from_env_and_header(monkeypatch):
    log: list[httpx.Request] = []
    monkeypatch.setenv("LIQUID_USER_AGENT", "EnvBot/1.0")
    await _fetch(_site(log=log), _endpoint(META_ROW))
    assert log[-1].headers["user-agent"] == "EnvBot/1.0"
    await _fetch(_site(log=log), _endpoint(META_ROW), headers={"User-Agent": "HeaderBot/1.0"})
    assert log[-1].headers["user-agent"] == "HeaderBot/1.0"


def test_fractional_crawl_delay_is_parsed():
    from liquid.runtime.robots import parse_crawl_delay

    text = "User-agent: AcmeBot\nCrawl-delay: 2.5\n\nUser-agent: *\nDisallow: /x\nCrawl-delay: 0.5\n"
    assert parse_crawl_delay(text, "AcmeBot") == 2.5
    assert parse_crawl_delay(text, "LiquidBot") == 0.5
    assert parse_crawl_delay("User-agent: *\nCrawl-delay: soon\n", "LiquidBot") is None
    assert parse_crawl_delay("User-agent: *\nDisallow:\n", "LiquidBot") is None
