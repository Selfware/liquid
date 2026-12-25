from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from liquid.body import preferred_encoding

if TYPE_CHECKING:
    from liquid.body import BodyEncoding


class PaginationType(StrEnum):
    CURSOR = "cursor"
    OFFSET = "offset"
    PAGE_NUMBER = "page_number"
    LINK_HEADER = "link_header"
    NONE = "none"


class ParameterLocation(StrEnum):
    QUERY = "query"
    PATH = "path"
    HEADER = "header"
    BODY = "body"


class Parameter(BaseModel):
    name: str
    location: ParameterLocation
    required: bool = False
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    description: str | None = None

    model_config = {"populate_by_name": True}


class OAuthConfig(BaseModel):
    authorize_url: str
    token_url: str
    scopes: list[str] = Field(default_factory=list)
    client_registration_url: str | None = None


class RateLimits(BaseModel):
    requests_per_second: float | None = None
    requests_per_minute: float | None = None
    requests_per_hour: float | None = None
    requests_per_day: float | None = None
    burst: int | None = None
    retry_after_header: str | None = None
    max_concurrency: int | None = Field(default=None, ge=1)
    """Most requests to this API allowed in flight at once (``1`` = strictly
    sequential). Enforced up front, with or without ``X-RateLimit-*`` headers."""
    min_interval_seconds: float | None = Field(default=None, ge=0)
    """Minimum gap between the starts of two consecutive requests, in seconds."""


class PIIMaskConfig(BaseModel):
    """Opt-in masking of personal data in fetched records (see :mod:`liquid.runtime.pii`).

    ``kinds`` picks the built-in detectors: ``email``, ``phone`` and ``rut``
    (Chilean RUT/RUN, check-digit validated — this also masks company RUTs).
    ``fields`` limits masking to those top-level record keys (``None`` = every
    string value). ``extra_patterns`` adds named regexes. ``placeholder`` may use
    ``{kind}``.
    """

    enabled: bool = True
    kinds: list[Literal["email", "phone", "rut"]] = Field(default_factory=lambda: ["email", "phone", "rut"])
    fields: list[str] | None = None
    placeholder: str = "[{kind}]"
    extra_patterns: dict[str, str] = Field(default_factory=dict)


class BodyErrorRule(BaseModel):
    """Declarative detector for business errors encoded in a response body.

    Some APIs report failures inside the JSON body, sometimes with HTTP 200
    (``{"Codigo": 203, "Mensaje": "..."}``) and sometimes with a 5xx
    (``{"Codigo": 10500, "Mensaje": "..."}``). When the rule matches, the fetch
    raises :class:`~liquid.exceptions.APIBusinessError` with the code and
    message instead of returning an empty/garbage success.

    Matching: ``code_path`` (a dot-path) must resolve in the JSON body. Then, if
    ``error_codes`` is set, the code must be one of them; otherwise any code not
    in ``success_codes`` is an error. Codes compare as strings, so ``203`` and
    ``"203"`` are the same. ``retry_codes`` marks transient codes (raised as
    :class:`~liquid.exceptions.RetryableAPIBusinessError`, retried by the default
    retry policy).
    """

    code_path: str
    message_path: str | None = None
    error_codes: list[str | int] | None = None
    success_codes: list[str | int] = Field(default_factory=list)
    retry_codes: list[str | int] = Field(default_factory=list)


class EndpointKind(StrEnum):
    READ = "read"
    WRITE = "write"
    DELETE = "delete"


class Endpoint(BaseModel):
    path: str
    method: str = "GET"
    description: str = ""
    protocol: str = "http"
    """Wire protocol used to reach this endpoint. Selects the transport driver
    at fetch time (``http`` for REST/JSON, ``graphql``, ``soap``, ``grpc``,
    ``ws`` …). Defaults to ``http`` so existing adapters keep REST behaviour."""
    kind: EndpointKind = EndpointKind.READ
    parameters: list[Parameter] = Field(default_factory=list)
    request_schema: dict[str, Any] | None = None
    request_content_types: list[str] = Field(default_factory=list)
    """Media types the endpoint accepts as a request body, as declared by the spec
    (OpenAPI ``requestBody.content`` keys / Swagger ``consumes``), in declared order —
    e.g. ``["multipart/form-data"]`` or ``["audio/wav", "application/octet-stream"]``.
    Empty when the spec says nothing (treated as JSON). Tells a caller which body
    encoding the endpoint expects; see :meth:`preferred_body_encoding`."""
    response_schema: dict[str, Any] = Field(default_factory=dict)
    pagination: PaginationType | None = None
    idempotency_header: str | None = None
    record_path: str | None = None
    """Dot-path to the record array inside the response envelope (e.g.
    ``"instances"`` for ``{"instances": [...]}``). ``None`` means the response
    is a bare list or single object. Discovery infers this; fetch uses it to
    unwrap enveloped payloads before mapping."""
    transport_meta: dict[str, Any] = Field(default_factory=dict)
    """Protocol-specific data the transport driver needs that doesn't fit the
    generic fields — e.g. a GraphQL operation/selection-set, a SOAP action and
    namespace, a gRPC service/method. Empty for plain REST."""
    error_rule: BodyErrorRule | None = None
    """Body-level error detector for this endpoint; overrides ``APISchema.error_rule``."""

    def preferred_body_encoding(self) -> BodyEncoding | None:
        """The body encoding this endpoint expects (JSON wins when offered), or ``None`` if undeclared."""
        return preferred_encoding(self.request_content_types)

    def __repr__(self) -> str:
        return f"Endpoint({self.method} {self.path}, protocol={self.protocol!r}, kind={self.kind.value})"

    def __eq__(self, other: object) -> bool:
        # A route's identity is (path, method): two descriptions of the same route
        # are the same endpoint regardless of param/schema detail. Lets endpoints
        # be used in sets and de-duplicated (see diff_schemas).
        if not isinstance(other, Endpoint):
            return NotImplemented
        return (self.path, self.method) == (other.path, other.method)

    def __hash__(self) -> int:
        return hash((self.path, self.method))


class AuthRequirement(BaseModel):
    type: Literal["oauth2", "api_key", "basic", "bearer", "custom"]
    tier: Literal["A", "B", "C"]
    oauth_config: OAuthConfig | None = None
    docs_url: str | None = None


class APISchema(BaseModel):
    source_url: str
    service_name: str
    discovery_method: Literal[
        "mcp",
        "openapi",
        "graphql",
        "rest_heuristic",
        "browser",
        "html_scrape",
        "soap",
        "grpc",
        "websocket",
        "sse",
        "a2a",
        "plugin",
        "postgres",
        "mysql",
        "sqlite",
        "neo4j",
        "duckdb",
        "mssql",
        "mongodb",
        "redis",
        "mqtt",
        "modbus",
        "opcua",
        "adb",
        "bacnet",
        "email",
        "manifest",
    ]
    endpoints: list[Endpoint] = Field(default_factory=list)
    auth: AuthRequirement
    rate_limits: RateLimits | None = None
    error_rule: BodyErrorRule | None = None
    """Body-level error detector applied to every endpoint (see :class:`BodyErrorRule`)."""
    pii: PIIMaskConfig | None = None
    """Opt-in PII masking of every fetched record, applied before mapping and caching."""
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    api_version: str | None = None
    """Provider-reported API version at discovery time. When set, every
    subsequent response is compared against it — mismatch surfaces as an
    :class:`~liquid.evolution.EvolutionKind.VERSION_DRIFT` signal."""

    def __repr__(self) -> str:
        return (
            f"APISchema(service={self.service_name!r}, method={self.discovery_method}, "
            f"endpoints={len(self.endpoints)}, auth={self.auth.type})"
        )


class SchemaDiff(BaseModel):
    """Structured diff between two APISchema versions."""

    added_endpoints: list[Endpoint] = Field(default_factory=list)
    removed_endpoints: list[Endpoint] = Field(default_factory=list)
    unchanged_endpoints: list[Endpoint] = Field(default_factory=list)
    added_fields: list[str] = Field(default_factory=list)
    removed_fields: list[str] = Field(default_factory=list)
    unchanged_fields: list[str] = Field(default_factory=list)
    modified_request_schemas: list[str] = Field(default_factory=list)
    removed_write_endpoints: list[str] = Field(default_factory=list)
    has_breaking_changes: bool = False
