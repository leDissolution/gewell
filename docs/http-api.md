# HTTP API

OpenAI-compatible Chat Completions, Completions, and Embeddings over HTTP/1.1.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Readiness (`200` once loaded) |
| `GET /v1/models` | List served model |
| `GET /v1/models/{id}` | Retrieve model info |
| `POST /v1/chat/completions` | Text/image chat (buffered or SSE) |
| `POST /v1/completions` | Raw text or token-ID prompt (buffered or SSE) |
| `POST /v1/cache/prefill` | Warm a prefix without generating tokens |
| `POST /v1/cache/finish` | Release a named prefix owner |
| `GET /v1/cache/stats` | Cache capacity and occupancy |
| `GET /v1/cache/index` | Retained checkpoints and active executions |
| `GET /metrics` | Prometheus metrics |
| `POST /v1/embeddings` | Text/image/video/audio embeddings (`serve-embeddings` mode only) |

## Embeddings

```bash
curl http://127.0.0.1:6311/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"google/embeddinggemma-2","input":["task: search result | query: What causes auroras?","title: none | text: Charged particles from the sun cause auroras."],"dimensions":768}'
```

- `input`: nonempty string, `{"content":[...]}`, or nonempty array of either.
  Task prefixes are passed verbatim; BOS/EOS are added automatically.
- `dimensions`: `128`, `256`, `512`, or `768` (default).
- `encoding_format`: `float` (default) or `base64` (little-endian FP32).
- `usage` counts actual tokens including BOS/EOS and media features (no vision
  padding). Limit is 8192 tokens per input by default, with no truncation.

Multimodal inputs require `--vision` (images/video) and/or `--audio`:

| Part | Shape | Formats |
|---|---|---|
| Text | `{"type":"text","text":"..."}` | UTF-8 |
| Image | `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` | PNG, JPEG |
| Video | `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,..."}}` | H.264 MP4, VP8/VP9 WebM |
| Audio | `{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,..."}}` | WAV, MP3 (`audio/mpeg`), FLAC (downmixed to 16 kHz mono, ~25 tok/s) |

Only inline base64 data URLs are accepted (max 8 MiB per data URL, 8192 px max
side, 16,777,216 decoded pixels per image/frame). Top-level
`mm_processor_kwargs.max_soft_tokens` (`70`, `140`, `280` default, `560`,
`1120`) applies to still images. Video samples at 1 FPS, capped uniformly at 32
frames and 140 soft tokens/frame (no timestamps, rotation, or audio track;
changing frame dimensions are rejected).

Errors: `400` (`invalid_image`, `invalid_video`, `invalid_audio`,
`context_length_exceeded`), `404` (unknown model), `503` (queue full or
`capacity_exceeded`).

## Generation

- **Chat (`POST /v1/chat/completions`):** supports `system`, `developer`,
  `user`, `assistant` (with optional `reasoning_content` and `tool_calls`), and
  `tool` (matching `tool_call_id`).
- **Completions (`POST /v1/completions`):** `prompt` takes a string or a
  token-ID array.
- **Sampling & limits:** `temperature`, `top_p`, `top_k`, uint64 `seed`,
  `max_tokens` (or `max_completion_tokens` on chat). Context horizon is up to
  262,144 tokens (subject to KV budget).
- **Streaming:** `stream: true` emits SSE; add
  `stream_options: {"include_usage": true}` for the final usage chunk. Buffered
  responses always include `usage` and `prompt_tokens_details.cached_tokens`.
- **Stop strings:** `stop` takes a string or array; matched text is stripped.
- **Thinking:** `chat_template_kwargs` supports `enable_thinking` (default
  `false`) and `preserve_thinking`. `reasoning_effort` (`none` = off; `low` /
  `medium` / `high` = on) overrides `enable_thinking`. Reasoning is returned in
  `reasoning_content`.
- **Logprobs (chat only):** `logprobs: true` with optional `top_logprobs`
  (`0..20`).

## Tools and JSON answers

Chat supports function `tools`, `tool_calls`, and `tool_choice` (`auto`, `none`,
`required`, named function, `allowed_tools`). `parallel_tool_calls: false` caps
output to one call. `strict: true` enforces JSON Schema on tool arguments
(requires `additionalProperties: false` and all properties in `required`; use
nullable types for optional fields).

`response_format` supports `text`, `json_object`, and `json_schema`:

```json
{
  "model": "gemma-4-31b",
  "messages": [{"role": "user", "content": "Return a short greeting."}],
  "max_tokens": 128,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "greeting",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"greeting": {"type": "string"}},
        "required": ["greeting"],
        "additionalProperties": false
      }
    }
  }
}
```

Grammar constraints apply to the answer channel and work with MTP. `stop` cannot
be combined with a constrained `response_format`.

## Images

Requires `--vision PATH`. User messages accept `text` and inline base64 PNG/JPEG
`image_url` parts across multiple images and turns (remote/file URLs are not
fetched).

Per-image soft-token budgets are `70`, `140`, `280` (default), `560`, or `1120`.
Change the server default with `--image-max-soft-tokens N`, or override per
request with `mm_processor_kwargs.max_soft_tokens` (in the OpenAI Python SDK,
pass `extra_body={"mm_processor_kwargs": {"max_soft_tokens": 1120}}`):

```json
{
  "model": "gemma-4-31b",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Read the small text in this picture."},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BASE64_IMAGE_BYTES"}}
  ]}],
  "mm_processor_kwargs": {"max_soft_tokens": 1120},
  "max_tokens": 128
}
```

`image_url.detail` accepts omitted, `null`, or `"auto"` (`"low"`/`"high"` are
rejected). Aspect-ratio-preserving resize may emit fewer tokens than the budget
(e.g. a square image uses 256 tokens at 280 and 1089 at 1120).

Memory notes:
- Prepared host tensors: ~7.4 MiB/image at 280, ~29.6 MiB at 1120 (counted
  against `--max-body-total-bytes`, default 256 MiB; exhaustion returns `503`).
- Retained GPU vision workspace: ~112 MiB at 280, ~449 MiB at 1120, plus up to
  21–42 MiB for packed prefill image features.
- Image tensor hashes participate in prefix caching (changing the budget changes
  the cache identity).

## Cache

Prefix reuse is automatic. Optional `cache` controls `mode` (`auto` or
`reuse_only`), `prompt_id`, `priority`, and `finished`. `/v1/cache/prefill`
takes `prompt_id` inside `cache`; `/v1/cache/finish` takes `prompt_id` at the
top level. See the [cache guide](cache.md).

## Transport and validation

- HTTP/1.1 with `Content-Length` bodies and `Connection: close` (no chunked
  uploads or keep-alive). Client disconnect cancels active work.
- Neutral-only fields: `n: 1`, zero `frequency_penalty`/`presence_penalty`,
  empty `logit_bias`, `store: false`, `modalities: ["text"]`.
- Rejected fields: `functions`, `function_call`, `audio`, `moderation`,
  `prediction`, `prompt_cache_retention`, `service_tier`, `verbosity`,
  `web_search_options`, and cross-endpoint fields. Unknown top-level fields are
  ignored. No `/v1/responses` endpoint.
- Errors include an `x-request-id` header matching server logs; mid-stream errors
  are emitted inside the SSE stream.
