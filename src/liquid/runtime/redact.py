"""Mask query-string secrets in URLs, logs and exception messages.

``ApiKeyAuth(query_param=...)`` puts the credential in the URL itself
(``?ticket=<key>``), and a URL travels much further than a header: httpx logs
every request line at INFO, ``raise_for_status`` quotes the URL in its message,
network errors and debug payloads repeat it. Everything Liquid emits goes
through :func:`redact_text` first, and :func:`install_log_redaction` adds a
logging filter to the ``httpx`` and ``liquid`` loggers so third-party log lines
are masked too.

The set of secret parameter names is a small default list plus every
``query_param`` an :class:`~liquid.auth.schemes.ApiKeyAuth` declares (it
registers itself on construction), so a provider-specific name such as
``ticket`` is masked as soon as an adapter uses it.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

MASK = "***"

_DEFAULT_SECRET_PARAMS = frozenset(
    {
        "api_key",
        "apikey",
        "api-key",
        "key",
        "access_token",
        "token",
        "auth",
        "secret",
        "client_secret",
        "password",
        "signature",
        "sig",
    }
)

_lock = threading.Lock()
_secret_params: set[str] = set(_DEFAULT_SECRET_PARAMS)
_pattern: re.Pattern[str] | None = None


def register_secret_param(name: str | None) -> None:
    """Treat ``name`` as a secret query parameter from now on (case-insensitive)."""
    global _pattern
    if not name:
        return
    key = name.strip().lower()
    if not key:
        return
    with _lock:
        if key not in _secret_params:
            _secret_params.add(key)
            _pattern = None


def secret_params() -> frozenset[str]:
    with _lock:
        return frozenset(_secret_params)


def _compiled() -> re.Pattern[str]:
    global _pattern
    with _lock:
        if _pattern is None:
            names = "|".join(sorted((re.escape(n) for n in _secret_params), key=len, reverse=True))
            # ``?name=value`` / ``&name=value`` up to the next separator, quote or space.
            _pattern = re.compile(rf"([?&;](?:{names})=)[^&;#\s\"'<>]*", re.IGNORECASE)
        return _pattern


def redact_text(text: Any) -> str:
    """Return ``text`` with the value of every secret query parameter masked."""
    s = str(text)
    if "=" not in s:
        return s
    return _compiled().sub(rf"\1{MASK}", s)


def redact_url(url: Any) -> str:
    """Mask secret query values in a URL (``str`` or :class:`httpx.URL`)."""
    return redact_text(url)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks secret query values in the rendered message."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        masked = redact_text(message)
        if masked != message:
            record.msg = masked
            record.args = None
        return True


_FILTER = SecretRedactingFilter()
_installed: set[str] = set()


def install_log_redaction(logger_names: tuple[str, ...] = ("httpx", "liquid")) -> None:
    """Attach the redacting filter to the given loggers (idempotent).

    Logger filters don't propagate to child loggers, so the filter goes on each
    ``liquid.*`` logger that already exists as well as on ``httpx`` (which logs
    every request URL at INFO).
    """
    names = set(logger_names)
    names.update(n for n in logging.Logger.manager.loggerDict if n.startswith("liquid."))
    with _lock:
        todo = names - _installed
        _installed.update(todo)
    for name in todo:
        logging.getLogger(name).addFilter(_FILTER)
