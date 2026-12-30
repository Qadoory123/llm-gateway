"""Model aliases, equivalence classes and the capability matrix.

An alias is the name clients send. It maps to an ordered list of provider
and model pairs inside one equivalence class. Failover (added with the real
provider adapters) may only move inside the class, so a request that needs
tools or a strict schema can never land on a model that lacks them.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    context_tokens: int
    max_output_tokens: int
    tools: bool
    strict_schema: bool
    streaming: bool
    streaming_usage: bool
    embeddings: bool
    seed: bool


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    capabilities: Capabilities


@dataclass(frozen=True)
class Alias:
    name: str
    equivalence_class: str
    class_version: int
    routes: tuple[Route, ...]

    @property
    def primary(self) -> Route:
        return self.routes[0]


SIM_CAPS = Capabilities(
    context_tokens=8192,
    max_output_tokens=1024,
    tools=True,
    strict_schema=True,
    streaming=True,
    streaming_usage=True,
    embeddings=True,
    seed=True,
)

ALIASES: dict[str, Alias] = {
    "sim-fast": Alias(
        name="sim-fast",
        equivalence_class="simulator-chat",
        class_version=1,
        routes=(Route("simulator", "simulator-1", SIM_CAPS),),
    ),
    "demo-fast": Alias(
        name="demo-fast",
        equivalence_class="simulator-chat",
        class_version=1,
        routes=(Route("simulator", "simulator-1", SIM_CAPS),),
    ),
    "sim-embed": Alias(
        name="sim-embed",
        equivalence_class="simulator-embeddings",
        class_version=1,
        routes=(Route("simulator", "simulator-embed-1", SIM_CAPS),),
    ),
}
