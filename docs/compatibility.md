# Compatibility

The gateway implements a deliberate subset of the OpenAI API. Anything
outside the subset fails loudly instead of being ignored, so client bugs
surface at the gateway rather than inside a provider.

## Endpoints

| Endpoint | Status |
| --- | --- |
| `POST /v1/chat/completions` | Supported, streaming and non-streaming |
| `POST /v1/embeddings` | Supported, float and base64 encodings |
| `GET /v1/models` | Supported, includes capability matrix per alias |
| `GET /v1/models/{id}` | Supported |
| `GET /healthz`, `GET /readyz` | Supported |

## Chat completions

| Feature | Simulator route |
| --- | --- |
| Streaming SSE with `data: [DONE]` | Yes |
| `stream_options.include_usage` | Yes |
| Tool calls, including streamed argument fragments | Yes |
| `response_format` `json_object` | Yes |
| `response_format` `json_schema` with `strict` | Yes |
| `seed` | Yes, deterministic |
| `temperature`, `top_p` | Accepted and validated, no effect on the simulator |
| `stop` | Yes |
| `max_tokens` / `max_completion_tokens` | Yes, capped by the model limit |
| `n` greater than 1 | Rejected, `capability_not_supported` |
| Unknown fields | Rejected, 400 |

## Deviations worth knowing

- `model` in responses is the served model, not the alias sent. The
  alias, provider and served model are also in response headers.
- Errors use the OpenAI envelope plus a `request_id` field, and the same
  ID is returned in the `x-request-id` header.
- A mid-stream provider failure is sent as one in-band SSE error event
  and the stream closes without `[DONE]`. Output already sent is never
  replayed or duplicated.
- Embeddings are hash-derived unit vectors. They satisfy the API shape
  and determinism, not semantic similarity.
