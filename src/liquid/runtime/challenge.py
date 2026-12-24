"""Detect bot challenges (CAPTCHA) and login walls on scraped pages.

Liquid never solves, bypasses or retries a CAPTCHA. When a fetched page is a
challenge — reCAPTCHA, hCaptcha, Cloudflare Turnstile/managed challenge, a
generic captcha form — or the request was redirected to a sign-in page, the
HTML driver stops at once and raises
:class:`~liquid.exceptions.BotChallengeError`. The caller decides what to do
(usually: stop, or get permission / an official API).

Detection works on markup structure (script/iframe sources, widget classes,
form fields), not on the word "captcha" in prose, so an article *about*
CAPTCHAs is not mistaken for one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

_FLAGS = re.IGNORECASE

# (kind, pattern) — first match wins. Patterns look at markup, not prose.
_CAPTCHA_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("recaptcha", re.compile(r"(google\.com|recaptcha\.net)/recaptcha/", _FLAGS)),
    ("recaptcha", re.compile(r"class\s*=\s*[\"'][^\"']*\bg-recaptcha\b", _FLAGS)),
    ("recaptcha", re.compile(r"\bgrecaptcha\.(render|execute|ready)\b", _FLAGS)),
    ("hcaptcha", re.compile(r"(js\.|api\.|newassets\.)?hcaptcha\.com/", _FLAGS)),
    ("hcaptcha", re.compile(r"class\s*=\s*[\"'][^\"']*\bh-captcha\b", _FLAGS)),
    ("turnstile", re.compile(r"challenges\.cloudflare\.com/", _FLAGS)),
    ("turnstile", re.compile(r"class\s*=\s*[\"'][^\"']*\bcf-turnstile\b", _FLAGS)),
    ("cloudflare_challenge", re.compile(r"/cdn-cgi/challenge-platform/|\bcf-chl-|window\._cf_chl_opt", _FLAGS)),
    ("captcha_form", re.compile(r"<(input|img|iframe|div)\b[^>]*\b(name|id|src)\s*=\s*[\"'][^\"']*captcha", _FLAGS)),
)

# Paths that mean "you were sent to sign in". Matched on the final URL's path
# after redirects; English + Spanish/Portuguese variants.
_LOGIN_PATH = re.compile(
    r"/(login|log-in|logon|signin|sign-in|sign_in|sso|oauth2?/authorize|auth/login|session/new|"
    r"accounts?/login|users?/sign_in|iniciar-?sesion|acceso|ingresar|entrar)(/|$|\.|\?)",
    _FLAGS,
)


@dataclass(frozen=True, slots=True)
class Challenge:
    """A detected challenge: ``kind`` is ``recaptcha`` / ``hcaptcha`` / ``turnstile`` /
    ``cloudflare_challenge`` / ``captcha_form`` / ``login``."""

    kind: str
    url: str
    evidence: str


def detect_captcha(html: str) -> str | None:
    """Return the challenge kind if ``html`` is a CAPTCHA / bot-challenge page."""
    if not html:
        return None
    for kind, pattern in _CAPTCHA_MARKERS:
        if pattern.search(html):
            return kind
    return None


def is_login_redirect(requested_url: str, final_url: str, extra_patterns: list[str] | None = None) -> bool:
    """True when a request for ``requested_url`` ended up on a sign-in page.

    Only a *redirect* counts: requesting a login page directly is not a wall.
    ``extra_patterns`` are site-specific regexes matched against the final URL.
    """
    if not final_url or final_url == requested_url:
        return False
    req_path = urlsplit(requested_url).path
    final = urlsplit(final_url)
    if final.path == req_path and final.netloc == urlsplit(requested_url).netloc:
        return False
    if _LOGIN_PATH.search(final.path or "/"):
        return True
    for pat in extra_patterns or ():
        try:
            if re.search(pat, final_url, _FLAGS):
                return True
        except re.error:
            continue
    return False


def detect_challenge(
    html: str,
    *,
    requested_url: str,
    final_url: str | None = None,
    login_patterns: list[str] | None = None,
) -> Challenge | None:
    """Classify a fetched page: a CAPTCHA, a login wall, or ``None`` (a normal page)."""
    kind = detect_captcha(html)
    if kind is not None:
        return Challenge(kind=kind, url=final_url or requested_url, evidence=f"{kind} markup on the page")
    if final_url and is_login_redirect(requested_url, final_url, login_patterns):
        return Challenge(kind="login", url=final_url, evidence="redirected to a sign-in page")
    return None
