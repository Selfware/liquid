"""Optional masking of personal data (PII) in fetched records.

Two ways in, both opt-in, so existing adapters behave exactly as before:

- the built-in masker :func:`mask_pii` for common PII — e-mail addresses,
  phone numbers and national IDs (Chilean RUT/RUN, validated by its check
  digit) — switched on declaratively with ``APISchema.pii`` (a
  :class:`~liquid.models.schema.PIIMaskConfig`) or, for the HTML driver,
  ``transport_meta["pii"]``;
- any callable sanitizer, ``Liquid(record_sanitizer=fn)``, which receives the
  list of records and the endpoint and returns the records to keep.

Masking runs on the raw records before mapping and before the cache, so masked
data is what gets cached and returned. The masker walks nested dicts/lists and
only rewrites strings.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

PII_KINDS = ("email", "phone", "rut")
DEFAULT_PLACEHOLDER = "[{kind}]"

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")

# RUT/RUN: 1.234.567-8, 12.345.678-K, 12345678-5 (dots optional, hyphen + check digit required).
_RUT = re.compile(r"(?<![\w.])(\d{1,2}(?:\.?\d{3}){2})-([\dkK])(?![\w])")

# Phones, conservatively (amounts like 12.345.678 and dates must survive):
# international "+56 9 1234 5678" / "+1 (415) 555-0100", an area code in
# parentheses "(2) 2345 6789", or three space/hyphen separated groups of 3-4
# digits "912 345 678". Dots are not accepted as separators.
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"\+\d{1,3}(?:[\s-]?\(?\d{1,4}\)?)(?:[\s-]?\d{2,4}){2,4}"
    r"|\(\d{1,4}\)[\s-]?\d{3,4}[\s-]?\d{3,4}"
    r"|\d{3,4}[\s-]\d{3,4}[\s-]\d{3,4}"
    r")(?![\w])"
)


def rut_is_valid(body: str, dv: str) -> bool:
    """Check a RUT's mod-11 check digit (``body`` may contain dots)."""
    digits = body.replace(".", "")
    if not digits.isdigit():
        return False
    total, factor = 0, 2
    for d in reversed(digits):
        total += int(d) * factor
        factor = 2 if factor == 7 else factor + 1
    rest = 11 - (total % 11)
    expected = "0" if rest == 11 else "K" if rest == 10 else str(rest)
    return dv.upper() == expected


def _mask_str(text: str, kinds: frozenset[str], placeholder: str, extra: list[tuple[str, re.Pattern[str]]]) -> str:
    if "email" in kinds:
        text = _EMAIL.sub(placeholder.format(kind="email"), text)
    if "rut" in kinds:
        text = _RUT.sub(lambda m: placeholder.format(kind="rut") if rut_is_valid(m[1], m[2]) else m[0], text)
    if "phone" in kinds:
        text = _PHONE.sub(placeholder.format(kind="phone"), text)
    for name, pattern in extra:
        text = pattern.sub(placeholder.format(kind=name), text)
    return text


def make_pii_masker(
    kinds: Iterable[str] = PII_KINDS,
    *,
    placeholder: str = DEFAULT_PLACEHOLDER,
    fields: Iterable[str] | None = None,
    extra_patterns: dict[str, str] | None = None,
) -> Callable[[Any], Any]:
    """Build a masker for a record / list of records / any JSON-like value.

    ``kinds`` picks the built-in detectors (``email``, ``phone``, ``rut``);
    ``fields`` limits masking to those top-level keys (``None`` = every string);
    ``extra_patterns`` adds named regexes (``{"dni": r"\\b\\d{8}[A-Z]\\b"}``);
    ``placeholder`` may use ``{kind}``.
    """
    chosen = frozenset(kinds)
    unknown = chosen - set(PII_KINDS)
    if unknown:
        msg = f"unknown PII kinds {sorted(unknown)}; expected some of {PII_KINDS}"
        raise ValueError(msg)
    extra = [(name, re.compile(rx)) for name, rx in (extra_patterns or {}).items()]
    only = frozenset(fields) if fields is not None else None

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return _mask_str(value, chosen, placeholder, extra)
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, tuple):
            return tuple(walk(v) for v in value)
        return value

    def mask(value: Any) -> Any:
        if only is None:
            return walk(value)
        if isinstance(value, list):
            return [mask(v) for v in value]
        if isinstance(value, dict):
            return {k: (walk(v) if k in only else v) for k, v in value.items()}
        return value

    return mask


def mask_pii(value: Any, kinds: Iterable[str] = PII_KINDS, *, placeholder: str = DEFAULT_PLACEHOLDER) -> Any:
    """Mask common PII in ``value`` (a string, record, or nested structure)."""
    return make_pii_masker(kinds, placeholder=placeholder)(value)


def masker_from_config(config: Any) -> Callable[[Any], Any] | None:
    """Masker from a :class:`PIIMaskConfig`, a ``transport_meta["pii"]`` dict / ``True``, or ``None``."""
    if config is None or config is False:
        return None
    if config is True:
        return make_pii_masker()
    if isinstance(config, dict):
        if config.get("enabled", True) is False:
            return None
        return make_pii_masker(
            config.get("kinds") or PII_KINDS,
            placeholder=config.get("placeholder") or DEFAULT_PLACEHOLDER,
            fields=config.get("fields"),
            extra_patterns=config.get("extra_patterns"),
        )
    if not getattr(config, "enabled", True):
        return None
    return make_pii_masker(
        config.kinds,
        placeholder=config.placeholder,
        fields=config.fields,
        extra_patterns=config.extra_patterns,
    )
