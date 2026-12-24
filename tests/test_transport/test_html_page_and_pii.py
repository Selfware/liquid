"""Stage 2: single-document HTML parsing (no site-specific schema) and opt-in
PII masking — in the parser, the html_scrape driver (page + grid modes) and
the Liquid client (``schema.pii`` / ``record_sanitizer``). Hermetic.
"""

from __future__ import annotations

import httpx
import pytest

from liquid.client import Liquid
from liquid.exceptions import BotChallengeError
from liquid.models.adapter import AdapterConfig, FieldMapping, SyncConfig
from liquid.models.schema import APISchema, AuthRequirement, Endpoint, PIIMaskConfig
from liquid.runtime.pii import make_pii_masker, mask_pii, masker_from_config, rut_is_valid
from liquid.sync.fetcher import Fetcher
from liquid.transport import get_driver
from liquid.transport._page import PageSchema, normalize_label, page_records, parse_page


class FakeVault:
    async def store(self, key, value): ...
    async def get(self, key):
        return "tok"

    async def delete(self, key): ...


class FakeSink:
    async def deliver(self, records):
        from liquid.models.llm import DeliveryResult

        return DeliveryResult(delivered=len(records), failed=0)


@pytest.fixture(autouse=True)
def _reset_driver():
    get_driver("html_scrape").reset()
    yield


NOTICE = """<html><head><title>Licitación 1-L1 | Portal</title><script>var x = 1;</script></head><body>
<nav><a href="/">Inicio</a> <a href="/buscar">Buscar</a></nav>
<form id="aspnetForm"><main>
<h1>Adquisición de insumos médicos</h1>
<p><strong>Estado:</strong> Publicada</p>
<p>Contacto: juan.perez@example.cl, +56 9 1234 5678</p>
<h2>Antecedentes</h2>
<dl><dt>Número de adquisición</dt><dd>1-L1</dd><dt>Fecha de cierre</dt><dd>30-12-2026 15:00</dd></dl>
<table><tr><th>Organismo</th><td>Hospital Regional</td></tr>
<tr><th>RUT responsable</th><td>12.345.678-5</td></tr></table>
<p><span class="label">Monto estimado</span><span>$12.345.678</span></p>
<h2>Ítems</h2>
<table><caption>Productos</caption><thead><tr><th>Código</th><th>Producto</th><th>Cantidad</th></tr></thead>
<tbody><tr><td>42131</td><td>Guantes</td><td>500</td></tr><tr><td>42132</td><td>Mascarillas</td><td>1000</td></tr></tbody></table>
<h3>Resolución</h3><p>Visto lo dispuesto en la ley 19.886.</p><p>Resuelvo: aprobar las bases.</p>
</main></form><footer>© 2026 Portal</footer></body></html>"""


# --- the page parser ------------------------------------------------------------


def test_parse_page_extracts_title_fields_tables_sections_text():
    page = parse_page(NOTICE, url="https://portal.test/ficha?id=1")
    assert page["title"] == "Adquisición de insumos médicos"
    f = page["fields"]
    assert f["Estado"] == "Publicada"  # <strong>Label:</strong> value
    assert f["Número de adquisición"] == "1-L1"  # <dl>
    assert f["Fecha de cierre"] == "30-12-2026 15:00"
    assert f["Organismo"] == "Hospital Regional"  # two-cell table row
    assert f["Monto estimado"] == "$12.345.678"  # span.label + sibling
    [table] = page["tables"]  # the key/value table is fields, not a data table
    assert table["caption"] == "Productos"
    assert table["headers"] == ["Código", "Producto", "Cantidad"]
    assert table["rows"][1] == {"Código": "42132", "Producto": "Mascarillas", "Cantidad": "1000"}
    headings = [(s["heading"], s["level"]) for s in page["sections"]]
    assert headings == [
        ("Adquisición de insumos médicos", 1),
        ("Antecedentes", 2),
        ("Ítems", 2),
        ("Resolución", 3),
    ]
    resolucion = page["sections"][-1]
    assert resolucion["text"] == "Visto lo dispuesto en la ley 19.886.\nResuelvo: aprobar las bases."
    assert page["sections"][1]["fields"]["Organismo"] == "Hospital Regional"
    assert "42131 | Guantes | 500" in page["text"]  # table rows read as one line
    # Navigation, scripts and footer are not content.
    assert "Buscar" not in page["text"] and "var x" not in page["text"] and "© 2026" not in page["text"]


def test_field_labels_match_case_and_accent_insensitively():
    page = parse_page(NOTICE, PageSchema(field_labels={"numero": "numero de ADQUISICION", "falta": "No existe"}))
    assert page["numero"] == "1-L1"
    assert page["falta"] is None
    assert normalize_label("Fecha de Cierre:") == "fecha de cierre"


def test_root_and_drop_selectors():
    page = parse_page(NOTICE, PageSchema(root_selector="main", drop_selectors=["table"]))
    assert page["tables"] == []
    assert "Organismo" not in page["fields"]


def test_two_column_data_table_is_a_table_not_pairs():
    html = """<table><tr><th>Fecha</th><th>Evento</th></tr>
    <tr><td>01-12</td><td>Publicación</td></tr><tr><td>30-12</td><td>Cierre</td></tr></table>"""
    page = parse_page(html)
    assert page["fields"] == {}
    assert page["tables"][0]["rows"] == [
        {"Fecha": "01-12", "Evento": "Publicación"},
        {"Fecha": "30-12", "Evento": "Cierre"},
    ]


def test_page_records_shapes():
    parsed = parse_page(NOTICE, url="u")
    assert len(page_records(parsed, PageSchema())) == 1
    sections = page_records(parsed, PageSchema(records="sections"))
    assert [s["heading"] for s in sections][:2] == ["Adquisición de insumos médicos", "Antecedentes"]
    rows = page_records(parsed, PageSchema(records="tables"))
    assert rows[0]["Producto"] == "Guantes" and rows[0]["_table"] == "Productos"


# --- the PII masker -----------------------------------------------------------


def test_mask_pii_builtins():
    text = "Contacto: juan.perez@example.cl, +56 9 1234 5678 o (2) 2345 6789. RUT 12.345.678-5."
    assert mask_pii(text) == "Contacto: [email], [phone] o [phone]. RUT [rut]."


def test_mask_pii_leaves_amounts_dates_codes_and_invalid_ruts():
    text = "Monto $12.345.678, cierre 30-12-2026 15:00, código 1057-12-LE26, ley 19.886, RUT 11.111.111-2"
    assert mask_pii(text) == text


def test_rut_check_digit():
    assert rut_is_valid("12.345.678", "5")
    assert rut_is_valid("11111111", "1")
    assert not rut_is_valid("11.111.111", "2")


def test_masker_options_fields_kinds_placeholder_extra():
    masker = make_pii_masker(
        ["email"],
        fields=["contacto"],
        placeholder="***",
        extra_patterns={"folio": r"FOL-\d{4}"},
    )
    rec = {"contacto": "a@b.cl FOL-1234 +56 9 1234 5678", "otro": "c@d.cl"}
    assert masker([rec]) == [{"contacto": "*** *** +56 9 1234 5678", "otro": "c@d.cl"}]
    with pytest.raises(ValueError, match="unknown PII kinds"):
        make_pii_masker(["passport"])
    assert masker_from_config(None) is None and masker_from_config(False) is None
    assert masker_from_config({"enabled": False}) is None
    assert masker_from_config(True)({"x": ["e@f.cl"]}) == {"x": ["[email]"]}


# --- html_scrape page mode ------------------------------------------------------


def _handler(pages: dict[str, str | httpx.Response]):
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        page = pages.get(req.url.path)
        if page is None:
            return httpx.Response(404, text="nope")
        return page if isinstance(page, httpx.Response) else httpx.Response(200, text=page)

    return handler


async def _fetch(handler, meta: dict, path: str = "/ficha", params: dict | None = None):
    endpoint = Endpoint(path=path, protocol="html_scrape", transport_meta=meta)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = Fetcher(http_client=client, vault=FakeVault())
        return await fetcher.fetch(endpoint=endpoint, base_url="https://portal.test", auth_ref="k", extra_params=params)


async def test_driver_page_mode_returns_one_structured_record():
    meta = {"mode": "page", "page": {"field_labels": {"estado": "Estado"}}}
    result = await _fetch(_handler({"/ficha": NOTICE}), meta)
    [rec] = result.records
    assert rec["title"] == "Adquisición de insumos médicos"
    assert rec["estado"] == "Publicada"
    assert rec["url"] == "https://portal.test/ficha"
    assert rec["tables"][0]["caption"] == "Productos"


async def test_driver_page_mode_with_pii_masking():
    result = await _fetch(_handler({"/ficha": NOTICE}), {"page": {}, "pii": {"kinds": ["email", "phone", "rut"]}})
    rec = result.records[0]
    assert "juan.perez@example.cl" not in str(rec) and "1234 5678" not in str(rec) and "12.345.678-5" not in str(rec)
    assert rec["fields"]["RUT responsable"] == "[rut]"
    assert rec["fields"]["Monto estimado"] == "$12.345.678"  # amounts survive


async def test_driver_page_mode_sections_records():
    result = await _fetch(_handler({"/ficha": NOTICE}), {"mode": "page", "page": {"records": "sections"}})
    assert [r["heading"] for r in result.records][-1] == "Resolución"


async def test_driver_page_mode_keeps_the_captcha_gate():
    captcha = '<html><body><div class="g-recaptcha" data-sitekey="x"></div></body></html>'
    with pytest.raises(BotChallengeError):
        await _fetch(_handler({"/ficha": captcha}), {"mode": "page"})


async def test_driver_grid_mode_pii_masking():
    feed = """<ul><li class="i"><span class="n">Ana Soto</span><span class="m">ana@x.cl</span></li></ul>"""
    meta = {
        "row_selector": "li.i",
        "detail": False,
        "pii": True,
        "fields": {"name": {"selector": ".n", "scope": "row"}, "mail": {"selector": ".m", "scope": "row"}},
    }
    result = await _fetch(_handler({"/lista": feed}), meta, path="/lista")
    assert result.records == [{"name": "Ana Soto", "mail": "[email]"}]


async def test_existing_grid_adapters_unchanged_without_pii():
    feed = """<ul><li class="i"><span class="m">ana@x.cl</span></li></ul>"""
    meta = {"row_selector": "li.i", "detail": False, "fields": {"mail": {"selector": ".m", "scope": "row"}}}
    result = await _fetch(_handler({"/lista": feed}), meta, path="/lista")
    assert result.records == [{"mail": "ana@x.cl"}]


# --- client: schema.pii and record_sanitizer ---------------------------------------


def _adapter(pii: PIIMaskConfig | None = None) -> AdapterConfig:
    schema = APISchema(
        source_url="https://api.test",
        service_name="Proveedores",
        discovery_method="openapi",
        endpoints=[Endpoint(path="/proveedores", record_path="Listado")],
        auth=AuthRequirement(type="bearer", tier="A"),
        pii=pii,
    )
    return AdapterConfig(
        schema=schema,
        auth_ref="vault/p",
        mappings=[
            FieldMapping(source_path="Nombre", target_field="nombre"),
            FieldMapping(source_path="Correo", target_field="correo"),
            FieldMapping(source_path="Rut", target_field="rut"),
        ],
        sync=SyncConfig(endpoints=["/proveedores"]),
    )


def _api(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"Listado": [{"Nombre": "Ana Soto", "Correo": "ana@x.cl", "Rut": "12.345.678-5"}]})


async def test_client_schema_pii_masks_before_mapping():
    liquid = Liquid(llm=None, vault=FakeVault(), sink=FakeSink(), transport=httpx.MockTransport(_api))
    out = await liquid.fetch(_adapter(PIIMaskConfig(kinds=["email", "rut"])), auto_repair=False)
    assert out == [{"nombre": "Ana Soto", "correo": "[email]", "rut": "[rut]"}]
    # Without the config the adapter behaves exactly as before.
    plain = await liquid.fetch(_adapter(), auto_repair=False)
    assert plain == [{"nombre": "Ana Soto", "correo": "ana@x.cl", "rut": "12.345.678-5"}]


async def test_client_record_sanitizer_hook_runs_after_builtin_masking():
    calls = []

    def drop_names(records, endpoint):
        calls.append(endpoint.path)
        return [{**r, "Nombre": "[nombre]"} for r in records]

    liquid = Liquid(
        llm=None,
        vault=FakeVault(),
        sink=FakeSink(),
        transport=httpx.MockTransport(_api),
        record_sanitizer=drop_names,
    )
    out = await liquid.fetch(_adapter(PIIMaskConfig(kinds=["email"])), auto_repair=False)
    assert out == [{"nombre": "[nombre]", "correo": "[email]", "rut": "12.345.678-5"}]
    assert calls == ["/proveedores"]


async def test_masked_records_are_what_gets_cached():
    from liquid.cache import InMemoryCache

    hits = 0

    def handler(request):
        nonlocal hits
        hits += 1
        return _api(request)

    cache = InMemoryCache()
    liquid = Liquid(llm=None, vault=FakeVault(), sink=FakeSink(), transport=httpx.MockTransport(handler), cache=cache)
    config = _adapter(PIIMaskConfig())
    await liquid.fetch(config, cache=60, auto_repair=False)
    again = await liquid.fetch(config, cache=60, auto_repair=False)
    assert hits == 1 and again[0]["correo"] == "[email]"
    assert "ana@x.cl" not in str(cache._data)
