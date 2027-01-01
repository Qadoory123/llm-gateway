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

# The demo class is the intersection of what its routes can do, not the
# best route. Tools and strict schemas differ across these providers, so
# the class does not offer them and a request that needs them fails at
# the gateway instead of landing somewhere that cannot do it. Context
# and output limits are set well inside every route, and the demo caps
# in app/demo.py cut output further before anything is dispatched.
DEMO_CAPS = Capabilities(
    context_tokens=8192,
    max_output_tokens=512,
    tools=False,
    strict_schema=False,
    streaming=True,
    streaming_usage=False,
    embeddings=False,
    seed=False,
)

SIMULATOR_ROUTE = Route("simulator", "simulator-1", SIM_CAPS)

ALIASES: dict[str, Alias] = {
    "sim-fast": Alias("sim-fast", "simulator-chat", 1, (SIMULATOR_ROUTE,)),
    # Order is deliberate. Workers AI has the most free headroom, Groq
    # and OpenRouter free are scarce, so they are spent last. The
    # simulator is not in this list: it is the labelled fallback when
    # the demo budget is gone, not a silent substitute.
    "demo-fast": Alias("demo-fast", "demo-chat", 1, (
        Route("workers_ai", "@cf/meta/llama-3.1-8b-instruct-fp8-fast",
              DEMO_CAPS),
        Route("groq", "openai/gpt-oss-20b", DEMO_CAPS),
        Route("openrouter", "minimax/minimax-m2.7:free", DEMO_CAPS),
    )),
    "sim-embed": Alias("sim-embed", "simulator-embeddings", 1,
                       (Route("simulator", "simulator-embed-1", SIM_CAPS),)),
}
