# Compatibility

The gateway implements part of the OpenAI API. Anything outside that
part fails with an error instead of being ignored, so client bugs show
up at the gateway rather than inside a provider.

| Endpoint | Notes |
| --- | --- |
| `POST /v1/chat/completions` | Streaming and non-streaming |
| `POST /v1/embeddings` | Float and base64 encodings |
| `GET /v1/models` | Includes the capability matrix per alias |
| `GET /v1/models/{id}` | |
| `GET /v1/usage` | Needs a gateway key, see [auth-and-ledger.md](auth-and-ledger.md) |
| `GET /healthz`, `GET /readyz` | |

Chat support on the simulator route: streaming SSE ending in
`data: [DONE]`, `stream_options.include_usage`, tool calls with
streamed argument fragments, `json_object` and strict `json_schema`
response formats, and a deterministic `seed`. `temperature` and `top_p`
are accepted and validated but do nothing to the simulator. `n` above
1 is rejected, and so are unknown fields.

A few things differ from OpenAI on purpose. The `model` in a response
is the model that actually answered, not the alias that was sent, and
the provider and served model are also in response headers. Errors use
the OpenAI envelope plus a `request_id`, which is also returned in the
`x-request-id` header. If a stream fails part way, one error event is
sent in band and the stream closes without `[DONE]`. Output already
sent is not replayed.

Embeddings are hash-derived unit vectors. They match the API shape and
are deterministic, but they carry no semantic similarity.
