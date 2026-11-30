# Launch and first request

With a [built binary](build.md) and a [model bundle](models.md), start the HTTP
server:

```bash
MODEL_DIR=/absolute/path/to/gemma-4-31b-bundle
build/gewell serve-http --model-dir "$MODEL_DIR" --max-batch 1 \
  --kv-cache-gpu-mib 8192 --model gemma-4-31b
```

This binds `127.0.0.1:6311`, allows 1 active request, and reserves 8 GiB for
KV cache (weights and executor scratch sit outside that budget). Startup prints
memory accounting and readiness.

In another terminal, check health and send a streaming chat request:

```bash
curl --fail http://127.0.0.1:6311/health
curl --fail http://127.0.0.1:6311/v1/models

curl --fail-with-body --no-buffer http://127.0.0.1:6311/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31b","messages":[{"role":"user","content":"Explain what a GPU does in two sentences."}],"max_tokens":128,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
```

Streaming returns Server-Sent Events ending with `data: [DONE]`; pass
`"stream":false` for a single JSON response. Requests must match `--model`.

OpenAI-compatible clients can point their base URL at `http://127.0.0.1:6311/v1`.
There is no built-in authentication; use `--host` to bind another IPv4 address
only behind your own network controls. See [HTTP API](http-api.md) for the full
endpoint surface.

## Common runtime options

Enable batching and CPU prefix spill:

```bash
build/gewell serve-http --model-dir "$MODEL_DIR" --max-batch 4 \
  --kv-cache-gpu-mib 8192 --kv-cache-cpu-mib 1024 --model gemma-4-31b
```

- **MTP speculative decoding:** `--assistant /path/to/model.safetensors --mtp-depth 3`
  (BF16 or W8 assistant; omitting `--assistant` forces depth `0`).
- **Vision input:** `--vision /path/to/vision.safetensors` (BF16 or W8 vision).
  Images default to 280 soft tokens each; change the default with
  `--image-max-soft-tokens N` or per request via
  `"mm_processor_kwargs":{"max_soft_tokens":1120}`. Supported budgets:
  `70`, `140`, `280`, `560`, `1120`.
- **FP8 KV & attention:** `--kv-local-format fp8 --kv-global-format fp8`
  compresses KV storage. `--attention-local-compute fp8` and
  `--attention-global-compute fp8` opt into FP8 attention matmuls for text
  prefill, decode, and MTP (image chunks stay BF16). Weight precision comes from
  the bundle itself.

## Logs, metrics, and shutdown

Logs default to human-readable text; pass `--log-format json` for JSONL.
`GET /metrics` exposes Prometheus metrics, and `GET /v1/cache/index` shows
retained prefixes and active executions. Stop with Ctrl-C or `SIGTERM` to cancel
pending work and release GPU memory cleanly.
