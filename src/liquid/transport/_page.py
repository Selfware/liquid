"""Generic single-page HTML parser — structure out of one open document page.

The grid engine (:mod:`liquid.transport._html`) turns *repeating* records into
rows. Many public sources are instead one document per URL: a tender notice,
a resolution, a company profile, a regulation. This module reads such a page
without a site-specific parser and returns:

- ``title`` — the ``<h1>`` (else ``<title>``);
- ``fields`` — label → value pairs from ``<dl><dt>/<dd>``, two-cell table rows
  (``<th>Label</th><td>Value</td>``), and emphasised labels in running text
  (``<p><strong>Estado:</strong> Publicada</p>``, ``<span class="label">``);
- ``tables`` — every data table as ``{caption, headers, rows}``, rows as dicts
  keyed by header when the table has a header row;
- ``sections`` — the document split by headings (``h1`` to ``h6``), each with its
  ``heading``, ``level``, ``text`` and its own ``fields``;
- ``text`` — the readable body text, one block per line.

It is deterministic and site-agnostic (no LLM), and works with the stdlib parser
when ``lxml`` isn't installed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from liquid.transport._html import parse_html, select_one

if TYPE_CHECKING:
    from bs4 import Tag

_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_BLOCKS = ("p", "li", "dd", "dt", "tr", "td", "th", "pre", "blockquote", "address", "figcaption", "caption", *_HEADINGS)
_NOISE = ("script", "style", "noscript", "template", "svg", "nav", "footer", "iframe", "button")
_LABEL_CLASS = re.compile(r"(^|[-_\s])(label|key|field-name|etiqueta|title)([-_\s]|$)", re.IGNORECASE)
_COLONS = ":\uff1a"  # ASCII and full-width colon
_MAX_LABEL = 80  # a "label" longer than this is prose, not a key


@dataclass(slots=True)
class PageSchema:
    """How to read one page. Every option is optional; defaults suit most documents."""

    root_selector: str | None = None
    drop_selectors: list[str] = field(default_factory=list)
    field_labels: dict[str, str] = field(default_factory=dict)
    records: str = "page"  # "page" | "sections" | "tables"

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> PageSchema:
        page = meta.get("page") if isinstance(meta.get("page"), dict) else meta
        return cls(
            root_selector=page.get("root_selector"),
            drop_selectors=list(page.get("drop_selectors") or []),
            field_labels=dict(page.get("field_labels") or {}),
            records=str(page.get("records") or "page"),
        )


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_label(label: str) -> str:
    """Case-, accent- and punctuation-insensitive key for matching labels."""
    s = unicodedata.normalize("NFKD", label)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _label_text(text: str) -> str | None:
    label = _clean(text).rstrip(_COLONS).strip()
    if not label or len(label) > _MAX_LABEL:
        return None
    return label


def _put(fields: dict[str, str], label: str | None, value: str | None) -> None:
    if not label:
        return
    value = _clean(value)
    if not value or label in fields:
        return
    fields[label] = value


def _root(page: Any, schema: PageSchema) -> Any:
    for sel in schema.drop_selectors:
        try:
            for el in page.select(sel):
                el.decompose()
        except Exception:
            continue
    for name in _NOISE:
        for el in page.find_all(name):
            el.decompose()
    if schema.root_selector:
        found = select_one(page, schema.root_selector)
        if found is not None:
            return found
    for sel in ("main", "article", '[role="main"]', "#content", ".content", "body"):
        found = select_one(page, sel)
        if found is not None and _clean(found.get_text(" ")):
            return found
    return page


# --- label → value pairs -----------------------------------------------------


def _dl_pairs(node: Any, fields: dict[str, str]) -> None:
    for dl in node.find_all("dl"):
        label: str | None = None
        for child in dl.find_all(["dt", "dd"]):
            if child.name == "dt":
                label = _label_text(child.get_text(" "))
            elif label:
                _put(fields, label, child.get_text(" "))
                label = None


def _row_pairs(table: Tag, fields: dict[str, str]) -> bool:
    """Read a key/value table (every row = label cell + value cell). True if it was one."""
    rows = [r for r in table.find_all("tr") if r.find_parent("table") is table]
    if not rows:
        return False
    pairs: list[tuple[str, str]] = []
    for row in rows:
        cells = row.find_all(["th", "td"], recursive=False)
        if len(cells) != 2:
            return False
        label = _label_text(cells[0].get_text(" "))
        if label is None:
            return False
        pairs.append((label, cells[1].get_text(" ")))
    # A header row of two <th> followed by data is a 2-column data table, not pairs.
    first = rows[0].find_all(["th", "td"], recursive=False)
    if len(rows) > 1 and all(c.name == "th" for c in first) and rows[1].find("th") is None:
        return False
    for label, value in pairs:
        _put(fields, label, value)
    return True


def _inline_pairs(node: Any, fields: dict[str, str]) -> None:
    """``<p><strong>Estado:</strong> Publicada</p>`` and ``<span class="label">``-style pairs."""
    for el in node.find_all(["strong", "b", "span", "label", "em"]):
        text = _clean(el.get_text(" "))
        is_label_class = any(_LABEL_CLASS.search(c) for c in el.get("class") or [])
        if not text or (not text.endswith(tuple(_COLONS)) and not is_label_class):
            continue
        label = _label_text(text)
        if label is None:
            continue
        # Value = the rest of the parent block after the label element.
        parent = el.parent
        if parent is None:
            continue
        rest: list[str] = []
        seen = False
        for sib in parent.children:
            if sib is el:
                seen = True
                continue
            if seen:
                rest.append(sib.get_text(" ") if hasattr(sib, "get_text") else str(sib))
        value = _clean(" ".join(rest)).lstrip(_COLONS).strip()
        if not value and is_label_class:
            nxt = el.find_next_sibling()
            value = _clean(nxt.get_text(" ")) if nxt is not None else ""
        _put(fields, label, value)


def extract_fields(node: Any) -> dict[str, str]:
    fields: dict[str, str] = {}
    _dl_pairs(node, fields)
    for table in node.find_all("table"):
        _row_pairs(table, fields)
    _inline_pairs(node, fields)
    return fields


# --- tables ------------------------------------------------------------------


def _data_table(table: Tag) -> dict[str, Any] | None:
    rows = [r for r in table.find_all("tr") if r.find_parent("table") is table]
    if not rows:
        return None
    probe: dict[str, str] = {}
    if _row_pairs(table, probe):
        return None  # a key/value table is reported as fields
    caption_el = table.find("caption")
    caption = _clean(caption_el.get_text(" ")) if caption_el else None
    headers: list[str] = []
    thead = table.find("thead")
    header_row = thead.find("tr") if thead else None
    if header_row is None and rows[0].find("td") is None:
        header_row = rows[0]
    if header_row is not None:
        headers = [_clean(c.get_text(" ")) for c in header_row.find_all(["th", "td"])]
    body_rows = [r for r in rows if r is not header_row]
    out_rows: list[Any] = []
    for row in body_rows:
        cells = [_clean(c.get_text(" ")) for c in row.find_all(["td", "th"])]
        if not any(cells):
            continue
        if headers and len(cells) == len(headers):
            out_rows.append({h or f"col{i + 1}": v for i, (h, v) in enumerate(zip(headers, cells, strict=True))})
        else:
            out_rows.append(cells)
    if not out_rows:
        return None
    return {"caption": caption, "headers": headers, "rows": out_rows}


def extract_tables(node: Any) -> list[dict[str, Any]]:
    return [t for t in (_data_table(tbl) for tbl in node.find_all("table")) if t is not None]


# --- text & sections ---------------------------------------------------------


def _blocks(node: Any) -> list[str]:
    out: list[str] = []
    for el in node.find_all(_BLOCKS):
        # Skip blocks nested in another block we already emit (li > p, td > p …).
        if el.find_parent(_BLOCKS) is not None and el.name not in _HEADINGS:
            continue
        if el.name == "tr":
            cells = [_clean(c.get_text(" ")) for c in el.find_all(["th", "td"], recursive=False)]
            text = " | ".join(c for c in cells if c)
        else:
            text = _clean(el.get_text(" "))
        if text:
            out.append(text)
    if not out:
        text = _clean(node.get_text(" "))
        if text:
            out.append(text)
    return out


def extract_sections(root: Any) -> list[dict[str, Any]]:
    """Split the document at headings; content before the first heading is an untitled section."""
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] = {"heading": None, "level": 0, "nodes": []}

    def flush() -> None:
        nodes = current["nodes"]
        if not nodes and current["heading"] is None:
            return
        html = "".join(str(n) for n in nodes)
        frag = parse_html(f"<div>{html}</div>")
        body = frag.find("div") or frag
        text = "\n".join(_blocks(body)) if nodes else ""
        sections.append(
            {
                "heading": current["heading"],
                "level": current["level"],
                "text": text,
                "fields": extract_fields(body) if nodes else {},
            }
        )

    for el in _walk(root):
        if getattr(el, "name", None) in _HEADINGS:
            flush()
            current = {"heading": _clean(el.get_text(" ")), "level": int(el.name[1]), "nodes": []}
        else:
            current["nodes"].append(el)
    flush()
    return [s for s in sections if s["heading"] or s["text"]]


def _walk(root: Any) -> list[Any]:
    """Top-level content nodes in document order, descending into wrappers that hold headings."""
    out: list[Any] = []
    for child in getattr(root, "children", []):
        name = getattr(child, "name", None)
        if name is None:
            if _clean(str(child)):
                out.append(child)
            continue
        if name in _HEADINGS:
            out.append(child)
        elif child.find(_HEADINGS) is not None and name not in ("table", "dl", "ul", "ol"):
            out.extend(_walk(child))
        else:
            out.append(child)
    return out


# --- entry point ---------------------------------------------------------------


def parse_page(html: str, schema: PageSchema | None = None, *, url: str | None = None) -> dict[str, Any]:
    """Parse one HTML document into ``{url, title, fields, tables, sections, text}``.

    ``schema.field_labels`` (``{"estado": "Estado", "cierre": "Fecha de cierre"}``)
    adds those names as top-level keys, matched against the extracted labels
    case-, accent- and punctuation-insensitively; missing ones are ``None``.
    """
    schema = schema or PageSchema()
    page = parse_html(html)
    title_el = select_one(page, "h1") or select_one(page, "title")
    title = _clean(title_el.get_text(" ")) if title_el is not None else None
    root = _root(page, schema)

    fields = extract_fields(root)
    record: dict[str, Any] = {
        "url": url,
        "title": title or None,
        "fields": fields,
        "tables": extract_tables(root),
        "sections": extract_sections(root),
        "text": "\n".join(_blocks(root)),
    }
    if schema.field_labels:
        index = {normalize_label(k): v for k, v in fields.items()}
        for name, label in schema.field_labels.items():
            record[name] = index.get(normalize_label(label))
    return record


def page_records(record: dict[str, Any], schema: PageSchema) -> list[dict[str, Any]]:
    """Shape the parsed page into driver records per ``schema.records``."""
    if schema.records == "sections":
        return [{"url": record["url"], "title": record["title"], **s} for s in record["sections"]]
    if schema.records == "tables":
        rows: list[dict[str, Any]] = []
        for i, table in enumerate(record["tables"]):
            for row in table["rows"]:
                data = row if isinstance(row, dict) else {f"col{j + 1}": v for j, v in enumerate(row)}
                rows.append({**data, "_table": table["caption"] or i, "url": record["url"]})
        return rows
    return [record]
