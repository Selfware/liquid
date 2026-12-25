"""HTTP/API layer, stage 1: pacing, body-level errors, per-call params, the
network hook points (transport / proxy / before_request) and secret masking.

All hermetic: every request goes to an ``httpx.MockTransport``.
"""

from __future__ import annotations

import asyncio
import itertools
import logging

import httpx
import pytest

from liquid.auth.schemes import ApiKeyAuth
from liquid.cache import InMemoryCache
from liquid.client import Liquid
from liquid.exceptions import (
    APIBusinessError,
    RetryableAPIBusinessError,
    ServiceDownError,
)
from liquid.models.adapter import AdapterConfig, FieldMapping, SyncConfig
from liquid.models.schema import APISchema, AuthRequirement, BodyErrorRule, Endpoint, RateLimits
from liquid.runtime.redact import redact_text, register_secret_param
from liquid.sync.pacing import RequestPacer
from liquid.sync.retry import RetryPolicy, with_retry

SECRET = "SECRET-TICKET-123"


class FakeVault:
    async def store(self, key: str, value: str) -> None: ...

    async def get(self, key: str) -> str:
        return SECRET

    async def delete(self, key: str) -> None: ...


class FakeSink:
    async def deliver(self, records):
        from liquid.models.llm import DeliveryResult

        return DeliveryResult(delivered=len(records), failed=0)


CHILECOMPRA_RULE = BodyErrorRule(code_path="Codigo", message_path="Mensaje", success_codes=[], retry_codes=[10500])


def _adapter(
    *,
    rate_limits: RateLimits | None = None,
    error_rule: BodyErrorRule | None = None,
    endpoint_rule: BodyErrorRule | None = None,
    query_key: bool = True,
) -> AdapterConfig:
    schema = APISchema(
        source_url="https://api.test",
        service_name="Compras",
        discovery_method="openapi",
        endpoints=[Endpoint(path="/licitaciones.json", record_path="Listado", error_rule=endpoint_rule)],
        auth=AuthRequirement(type="api_key", tier="A"),
        rate_limits=rate_limits,
        error_rule=error_rule,
    )
    return AdapterConfig(
        schema=schema,
        auth_ref="vault/compras",
        mappings=[FieldMapping(source_path="Codigo", target_field="codigo")],
        sync=SyncConfig(endpoints=["/licitaciones.json"]),
        auth_scheme=ApiKeyAuth(query_param="ticket") if query_key else None,
    )


def _liquid(handler, **kwargs) -> Liquid:
    return Liquid(llm=None, vault=FakeVault(), sink=FakeSink(), transport=httpx.MockTransport(handler), **kwargs)


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"Cantidad": 1, "Listado": [{"Codigo": "1-L1"}]})


# --- 1. pacing: max_concurrency / min_interval_seconds ----------------------


async def test_pacer_strict_sequential_mode():
    pacer = RequestPacer(max_concurrency=1)
    in_flight = peak = 0

    async def work():
        nonlocal in_flight, peak
        async with pacer.slot():
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1

    await asyncio.gather(*(work() for _ in range(5)))
    assert peak == 1


async def test_pacer_min_interval_spaces_request_starts():
    now = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 6))

    pacer = RequestPacer(min_interval_seconds=1.5, clock=lambda: now[0], sleep=fake_sleep)
    for _ in range(3):
        async with pacer.slot():
            pass
    # First request goes at once; the next two wait for their 1.5 s slots.
    assert sleeps == [1.5, 3.0]


def test_pacer_from_rate_limits():
    assert RequestPacer.from_rate_limits(None) is None
    assert RequestPacer.from_rate_limits(RateLimits(requests_per_minute=60)) is None
    p = RequestPacer.from_rate_limits(RateLimits(max_concurrency=1, min_interval_seconds=0.5))
    assert p is not None and p.max_concurrency == 1 and p.min_interval_seconds == 0.5
    with pytest.raises(ValueError):
        RequestPacer(max_concurrency=0)


async def test_fetch_is_sequential_without_rate_limit_headers():
    in_flight = peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return _ok(request)  # no X-RateLimit-* headers at all

    liquid = _liquid(handler)
    config = _adapter(rate_limits=RateLimits(max_concurrency=1))
    await asyncio.gather(*(liquid.fetch(config, auto_repair=False) for _ in range(4)))
    assert peak == 1


async def test_fetch_min_interval_between_separate_calls():
    starts: list[float] = []
    loop = asyncio.get_running_loop()

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(loop.time())
        return _ok(request)

    liquid = _liquid(handler)
    config = _adapter(rate_limits=RateLimits(max_concurrency=1, min_interval_seconds=0.05))
    for _ in range(3):
        await liquid.fetch(config, auto_repair=False)
    gaps = [b - a for a, b in itertools.pairwise(starts)]
    assert all(g >= 0.045 for g in gaps), gaps


# --- 2. business errors in the body (incl. HTTP 2xx) -------------------------


async def test_body_error_on_http_200():
    def handler(request):
        return httpx.Response(200, json={"Codigo": 203, "Mensaje": "Ticket no válido."})

    liquid = _liquid(handler)
    with pytest.raises(APIBusinessError) as ei:
        await liquid.fetch(_adapter(error_rule=CHILECOMPRA_RULE), auto_repair=False)
    err = ei.value
    assert err.code == 203
    assert err.api_message == "Ticket no válido."
    assert err.http_status == 200
    assert not isinstance(err, ServiceDownError)
    assert err.recovery is not None and err.recovery.retry_safe is False


async def test_body_error_on_http_500_is_retryable_code():
    def handler(request):
        body = {"Codigo": 10500, "Mensaje": "Lo sentimos. Hemos detectado peticiones simultáneas."}
        return httpx.Response(500, json=body)

    liquid = _liquid(handler)
    with pytest.raises(RetryableAPIBusinessError) as ei:
        await liquid.fetch(_adapter(error_rule=CHILECOMPRA_RULE), auto_repair=False)
    err = ei.value
    assert err.code == 10500 and err.http_status == 500
    # Still a ServiceDownError, so the default retry policy backs off and retries it.
    assert isinstance(err, ServiceDownError)
    assert err.recovery is not None and err.recovery.retry_safe is True
    assert isinstance(err, RetryPolicy().retryable_exceptions)


async def test_retry_policy_recovers_from_transient_body_error():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500, json={"Codigo": 10500, "Mensaje": "simultáneas"})
        return _ok(request)

    liquid = _liquid(handler)
    config = _adapter(error_rule=CHILECOMPRA_RULE)
    out = await with_retry(lambda: liquid.fetch(config, auto_repair=False), RetryPolicy(base_delay=0.0))
    assert out == [{"codigo": "1-L1"}] and calls == 2


async def test_body_without_error_code_passes():
    liquid = _liquid(_ok)
    out = await liquid.fetch(_adapter(error_rule=CHILECOMPRA_RULE), auto_repair=False)
    assert out == [{"codigo": "1-L1"}]


async def test_success_codes_and_endpoint_override():
    def handler(request):
        return httpx.Response(200, json={"Codigo": 0, "Listado": [{"Codigo": "X"}]})

    liquid = _liquid(handler)
    # Schema-level rule would flag code 0; the endpoint's own rule says 0 is OK.
    out = await liquid.fetch(
        _adapter(error_rule=CHILECOMPRA_RULE, endpoint_rule=BodyErrorRule(code_path="Codigo", success_codes=[0])),
        auto_repair=False,
    )
    assert out == [{"codigo": "X"}]


async def test_error_codes_whitelist_and_nested_path():
    rule = BodyErrorRule(code_path="status.code", message_path="status.msg", error_codes=["E1"])

    def handler(request):
        return httpx.Response(200, json={"status": {"code": "E1", "msg": "bad date"}, "Listado": []})

    with pytest.raises(APIBusinessError, match="bad date"):
        await _liquid(handler).fetch(_adapter(error_rule=rule), auto_repair=False)

    def other(request):
        return httpx.Response(200, json={"status": {"code": "W9"}, "Listado": [{"Codigo": "Y"}]})

    assert await _liquid(other).fetch(_adapter(error_rule=rule), auto_repair=False) == [{"codigo": "Y"}]


def test_error_rule_round_trips_in_adapter_json():
    config = _adapter(error_rule=CHILECOMPRA_RULE, rate_limits=RateLimits(max_concurrency=1, min_interval_seconds=1))
    restored = AdapterConfig.model_validate_json(config.model_dump_json(by_alias=True))
    assert restored.schema_.error_rule == CHILECOMPRA_RULE
    assert restored.schema_.rate_limits.max_concurrency == 1


# --- 3. per-call query params on Liquid.fetch --------------------------------


async def test_fetch_params_reach_the_request_and_cache_key():
    seen: list[httpx.URL] = []

    def handler(request):
        seen.append(request.url)
        return httpx.Response(200, json={"Listado": [{"Codigo": request.url.params.get("fecha")}]})

    liquid = _liquid(handler, cache=InMemoryCache())
    config = _adapter()
    a = await liquid.fetch(config, params={"fecha": "24122026", "estado": "activas"}, cache=60, auto_repair=False)
    b = await liquid.fetch(config, params={"fecha": "23122026"}, cache=60, auto_repair=False)
    again = await liquid.fetch(config, params={"fecha": "24122026", "estado": "activas"}, cache=60, auto_repair=False)
    assert a == [{"codigo": "24122026"}] and b == [{"codigo": "23122026"}] and again == a
    assert len(seen) == 2  # third call is a cache hit; different params never collide
    assert seen[0].params["estado"] == "activas"
    assert seen[0].params["ticket"] == SECRET  # auth query param still applied


async def test_fetch_with_meta_forwards_params():
    seen = []

    def handler(request):
        seen.append(request.url.params.get("CodigoOrganismo"))
        return _ok(request)

    resp = await _liquid(handler).fetch_with_meta(_adapter(), params={"CodigoOrganismo": "7248"})
    assert seen == ["7248"] and resp.meta.total_items == 1


# --- 4. transport / proxy / before_request hook points -----------------------


async def test_custom_transport_is_used_without_patching():
    hits = []

    def handler(request):
        hits.append(request.url.path)
        return _ok(request)

    await _liquid(handler).fetch(_adapter(), auto_repair=False)
    assert hits == ["/licitaciones.json"]


async def test_caller_transport_is_not_closed_between_calls():
    class CountingTransport(httpx.AsyncBaseTransport):
        closed = 0

        async def handle_async_request(self, request):
            return _ok(request)

        async def aclose(self):
            CountingTransport.closed += 1

    transport = CountingTransport()
    liquid = Liquid(llm=None, vault=FakeVault(), sink=FakeSink(), transport=transport)
    await liquid.fetch(_adapter(), auto_repair=False)
    await liquid.fetch(_adapter(), auto_repair=False)
    assert CountingTransport.closed == 0  # the caller owns its transport


async def test_before_request_hook_sync_and_budget_abort():
    seen = []

    class BudgetExceededError(Exception):
        pass

    def budget(request: httpx.Request) -> None:
        seen.append(request.method)
        if len(seen) > 2:
            raise BudgetExceededError("daily request budget spent")

    liquid = _liquid(_ok, before_request=budget)
    config = _adapter()
    await liquid.fetch(config, auto_repair=False)
    await liquid.fetch(config, auto_repair=False)
    with pytest.raises(BudgetExceededError):  # propagates unchanged, not wrapped as a 5xx
        await liquid.fetch(config, auto_repair=False)
    assert seen == ["GET", "GET", "GET"]


async def test_before_request_hook_async():
    seen = []

    async def hook(request):
        seen.append(str(request.url.path))

    await _liquid(_ok, before_request=hook).fetch(_adapter(), auto_repair=False)
    assert seen == ["/licitaciones.json"]


def test_proxy_and_http_client_exclusive():
    liquid = Liquid(llm=None, vault=FakeVault(), sink=FakeSink(), proxy="http://proxy.internal:3128")
    client = liquid._new_http_client()
    assert client._mounts  # proxy mount installed for the owned client
    with pytest.raises(ValueError, match="either http_client"):
        Liquid(
            llm=None,
            vault=FakeVault(),
            sink=FakeSink(),
            http_client=httpx.AsyncClient(),
            transport=httpx.MockTransport(_ok),
        )


# --- secret masking in logs and exceptions -----------------------------------


def test_redact_text_masks_registered_and_default_params():
    register_secret_param("ticket")
    text = "GET https://api.test/x.json?fecha=1&ticket=abc123&api_key=zz&page_token=keepme"
    out = redact_text(text)
    assert "abc123" not in out and "zz" not in out
    assert "ticket=***" in out and "fecha=1" in out and "page_token=keepme" in out


async def test_query_secret_is_masked_in_httpx_logs(caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    await _liquid(_ok).fetch(_adapter(), auto_repair=False)
    assert "HTTP Request" in caplog.text
    assert SECRET not in caplog.text
    assert "ticket=***" in caplog.text


async def test_query_secret_is_masked_in_status_error():
    def handler(request):
        return httpx.Response(418, text=f"teapot for {request.url}")

    with pytest.raises(httpx.HTTPStatusError) as ei:
        await _liquid(handler).fetch(_adapter(), auto_repair=False)
    assert SECRET not in str(ei.value)
    assert "ticket=***" in str(ei.value)


async def test_query_secret_is_masked_in_echoed_error_body():
    def handler(request):
        return httpx.Response(502, text=f"upstream failed for {request.url}")

    with pytest.raises(ServiceDownError) as ei:
        await _liquid(handler).fetch(_adapter(), auto_repair=False)
    assert SECRET not in str(ei.value) and SECRET not in str(ei.value.details)


async def test_query_secret_is_masked_in_network_error():
    def handler(request):
        raise httpx.ConnectError(f"cannot connect to {request.url}", request=request)

    with pytest.raises(httpx.ConnectError) as ei:
        await _liquid(handler).fetch(_adapter(), auto_repair=False)
    assert SECRET not in str(ei.value)
    assert ei.value.__suppress_context__  # original (unmasked) error not chained into the traceback


async def test_query_secret_is_masked_in_debug_payload():
    out = await _liquid(_ok).fetch(_adapter(), verbosity="debug", auto_repair=False)
    assert SECRET not in str(out)
