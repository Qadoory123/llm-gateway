"""Gateway overhead baseline against the simulator.

Measures, in one process, the direct simulator call and the full HTTP
path through the ASGI app (routing, validation, serialisation). The
difference is the gateway overhead a real provider call would add on top
of provider latency. Raw numbers land in results/benchmark.json.

Run: python scripts/benchmark.py
"""
import asyncio
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app import simulator
from app.main import app
from app.schemas import ChatRequest

ITERATIONS = 300
BODY = {"model": "sim-fast",
        "messages": [{"role": "user", "content": "benchmark prompt for the gateway"}]}


def percentiles(samples_ms: list[float]) -> dict:
    ordered = sorted(samples_ms)

    def pick(q: float) -> float:
        index = min(len(ordered) - 1, int(q * len(ordered)))
        return round(ordered[index], 3)

    return {"p50_ms": pick(0.50), "p95_ms": pick(0.95), "p99_ms": pick(0.99),
            "mean_ms": round(statistics.fmean(ordered), 3)}


async def main() -> None:
    request = ChatRequest(**BODY)
    direct = []
    for _ in range(ITERATIONS):
        start = time.perf_counter()
        simulator.complete(request)
        direct.append((time.perf_counter() - start) * 1000)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport,
                                 base_url="http://gateway.test") as client:
        for _ in range(20):  # warm-up, excluded
            await client.post("/v1/chat/completions", json=BODY)
        via_gateway = []
        for _ in range(ITERATIONS):
            start = time.perf_counter()
            response = await client.post("/v1/chat/completions", json=BODY)
            assert response.status_code == 200
            via_gateway.append((time.perf_counter() - start) * 1000)

    result = {
        "measured_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "iterations": ITERATIONS,
        "warmup_iterations": 20,
        "workload": "POST /v1/chat/completions, simulator provider, short prompt",
        "direct_simulator": percentiles(direct),
        "via_gateway_asgi": percentiles(via_gateway),
        "note": "In-process ASGI transport, no network. Overhead is the "
                "difference between the two rows.",
    }
    out = Path("results/benchmark.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
