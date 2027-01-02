"""Request schemas. Unknown fields are rejected, not ignored, because
providers differ exactly on the fields a gateway might quietly drop."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Message(Strict):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ToolFunction(Strict):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class Tool(Strict):
    type: Literal["function"] = "function"
    function: ToolFunction


class JsonSchema(Strict):
    name: str
    description: str | None = None
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool | None = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ResponseFormat(Strict):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: JsonSchema | None = None


class StreamOptions(Strict):
    include_usage: bool = False


class ChatRequest(Strict):
    model: str
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    tools: list[Tool] | None = None
    tool_choice: Any | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None
    seed: int | None = None
    n: int = 1
    user: str | None = None

    @property
    def output_limit(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


class EmbeddingRequest(Strict):
    model: str
    input: str | list[str]
    dimensions: int | None = Field(default=None, gt=0, le=384)
    encoding_format: Literal["float", "base64"] = "float"
    user: str | None = None


class TenantCreate(Strict):
    name: str = Field(min_length=1, max_length=120)
    budget_microunits: int | None = Field(default=None, ge=0)


class BudgetUpdate(Strict):
    budget_microunits: int | None = Field(default=None, ge=0)


class KeyCreate(Strict):
    name: str = Field(default="", max_length=120)
    scopes: list[Literal["chat", "embeddings", "usage"]] | None = None
    models: list[str] | None = None
    budget_microunits: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, gt=0)
    tpm_limit: int | None = Field(default=None, gt=0)
    expires_at: str | None = None


class KillSwitchUpdate(Strict):
    enabled: bool


class CachePurge(Strict):
    tenant_id: str | None = None
