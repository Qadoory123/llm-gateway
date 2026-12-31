"""Model aliases and what each route can do.

Clients send an alias. The alias maps to an ordered list of provider
and model pairs inside one equivalence class, meaning every route in
the class supports the same features. That matters once failover
exists: a request that needs tools must never land on a model without
them.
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
    "sim-fast": Alias("sim-fast", "simulator-chat", 1,
                      (Route("simulator", "simulator-1", SIM_CAPS),)),
    "demo-fast": Alias("demo-fast", "simulator-chat", 1,
                       (Route("simulator", "simulator-1", SIM_CAPS),)),
    "sim-embed": Alias("sim-embed", "simulator-embeddings", 1,
                       (Route("simulator", "simulator-embed-1", SIM_CAPS),)),
}
