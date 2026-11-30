# Command-line interface

Run `gewell --help` for the command summary. Memory flags ending in `-mib` or
`_MIB` use MiB (1,048,576 bytes). Pass option values separately (`--mtp-depth 3`,
not `--mtp-depth=3`).

- `--assistant PATH`: BF16 or W8 assistant safetensors (loaded only when
  `--mtp-depth > 0`; positive depth without it warns and falls back to `0`).
- `--vision PATH`: BF16 or W8 vision + projector safetensors (without it, image
  requests return 400 / fail).
- Both are optional for text-only runs and may appear before or after the
  command.

## Commands

| Command | Arguments and purpose |
|---|---|
| `serve-http` | `--model-dir DIR --max-batch N --kv-cache-gpu-mib N [OPTIONS]` — HTTP generation server |
| `serve-embeddings` | `MODEL_DIR [OPTIONS]` — EmbeddingGemma 2 text/image/video/audio server |
| `generate` | `ARTIFACT PROMPT.u32 NEW_TOKENS OUTPUT.u32 [LOGITS.bf16]` — single token-file generation |
| `caption` | `ARTIFACT PROMPT.u32 PIXELS.f32 POSITIONS.i32 MAX_NEW_TOKENS OUTPUT.u32 [LOGITS.bf16]` — single prepared image |
| `generate-batch` | `ARTIFACT REQUESTS.tsv MAX_BATCH KV_MIB OUTPUT_DIR [EVENTS.tsv]` — offline request queue |
| `run-jobs` | `ARTIFACT MAX_BATCH KV_MIB [OPTIONS]` — persistent JSONL jobs on stdin/stdout |
| `replay-rollout` | `ARTIFACT REQUESTS.tsv CHUNK_ROWS HEAD_ROWS OUTPUT_DIR` — teacher-forced replay |
| `inspect` | `PATH` — print weight header and tensor-table metadata |
| `verify` | `PATH` — full payload SHA-256 and padding check |
| `probe` | `PATH` — full verification plus GPU roundtrip check |
| `load` | `PATH` — benchmark GPU weight loading |
| `text-codec` | `MODEL_DIR` — JSONL prompt rendering, tokenization, and decoding |

## Option placement

`--log-format human|json` works before or after any command. `--version`,
`--help`, and `-h` are top-level only.

Put `serve-http` options after the command, `run-jobs` options after its
positional arguments, and `generate`/`caption`/`generate-batch` execution
options before the command:

```bash
build/gewell serve-http --model-dir MODEL_DIR --max-batch 4 --kv-cache-gpu-mib 8192 \
  --assistant ASSISTANT.safetensors --mtp-depth 3 --model gemma-4-31b
build/gewell --temperature 0.8 --top-p 0.95 --seed 73 \
  generate ARTIFACT prompt.u32 128 output.u32
build/gewell --assistant ASSISTANT.safetensors --mtp-depth 3 --kv-global-format fp8 \
  generate-batch ARTIFACT requests.tsv 4 8192 output-directory
```

## Execution and cache

The first seven flags apply to all generation/serving commands; prefill batch
cap, prefill budget, adaptive MTP, and MTP stats apply to `serve-http`,
`run-jobs`, and `generate-batch`; cache budget/checkpoint flags apply to
`serve-http` and `run-jobs`.

| Option | Default | Meaning |
|---|---|---|
| `--mtp-depth N` | `0` | Max assistant proposal depth (`0..4095`; `0` disables MTP) |
| `--prefill-chunk-tokens N` | 26B `4096`, 31B `1024` | Per-prompt text chunk cap (`1..4096`); images stay in complete spans |
| `--nvfp4-activation-policy POLICY` | `always` | `always` or `prefill` (`prefill` keeps NVFP4 decode/MTP activations BF16) |
| `--kv-local-format FORMAT` | `bf16` | Local KV storage: `bf16` or `fp8` |
| `--kv-global-format FORMAT` | `bf16` | Compact global KV storage: `bf16` or `fp8` |
| `--attention-local-compute FORMAT` | `bf16` | Local text attention compute: `bf16` or `fp8` |
| `--attention-global-compute FORMAT` | `bf16` | Global text attention compute: `bf16` or `fp8` |
| `--prefill-batch-tokens N` | 26B `4096`, 31B `2048` | Combined projection/MLP rows per forward (26B `1..8192`, 31B `1..4096`, ≥ chunk cap) |
| `--prefill-budget-tokens N` | `0` | Soft prefill token budget between decode steps (`0` = decode after each packed forward) |
| `--mtp-min-depth N` | `0` | Minimum adaptive MTP depth (`0..mtp_depth`) |
| `--decode-width N` | `0` | Target pending + proposal rows; `0` keeps fixed `--mtp-depth` |
| `--mtp-stats PATH` | disabled | Append windowed MTP acceptance histograms and decode timings to JSONL |
| `--mtp-stats-window N` | `64` | Decode cycles per stats window (active with `--mtp-stats`) |
| `--kv-cache-gpu-mib N` | required | GPU KV pool budget |
| `--kv-cache-cpu-mib N` | `0` | Host prefix-cache budget (`0` disables CPU spill) |
| `--kv-cache-index-mib N` | `512` | Host cache-index budget |
| `--kv-checkpoint-interval-tokens N` | `8192` | Periodic checkpoint interval (`0` disables periodic captures) |

Packed prefill combines ready text chunks and image spans into one dense
projection/MLP forward while keeping attention histories independent. Setting
only one of `--prefill-chunk-tokens` / `--prefill-batch-tokens` adjusts the
other automatically. Vision tower passes run serially before the packed decoder
forward; an image larger than the batch cap runs alone.

With `--decode-width W > 0`, each decode step chooses
`clamp(max(0, floor(W / B) - 1), mtp_min_depth, mtp_depth)` for ready batch
size `B`. Staging is still reserved for `capacity * (mtp_depth + 1) <= 4096`.

## `serve-http` options

All options follow `serve-http`:

| Option | Default | Meaning |
|---|---|---|
| `--model-dir DIR` | required | Serving bundle directory |
| `--max-batch N` | required | Maximum concurrent active requests |
| `--host HOST` | `127.0.0.1` | IPv4 bind address |
| `--port N` | `6311` | HTTP port |
| `--model NAME` | `gewell-gemma-4-31b-bf16` | Public model ID |
| `--image-max-soft-tokens N` | `280` | Default per-image budget (`70`, `140`, `280`, `560`, `1120`) |
| `--max-connections N` | `64` | Accepted connection limit |
| `--max-body-bytes N` | `8388608` | Per-request body limit |
| `--max-body-total-bytes N` | `268435456` | Combined request-body and prepared-image buffer limit |
| `--max-output-bytes N` | `8388608` | Buffered output limit per connection |
| `--socket-timeout-seconds N` | `60` | Connection timeout |
| `--verbose` | off | Log decoded prompt for each request (with `--log-format json`, emits `server_request_prompt` matching `x-request-id`) |

## `serve-embeddings` options

`build/gewell serve-embeddings MODEL_DIR [OPTIONS]` shares the host, port,
model (default `google/embeddinggemma-2`), connection, body, output, and timeout
options above, plus:

| Option | Default | Meaning |
|---|---|---|
| `--vision` | off | Load vision tower for images and video |
| `--audio` | off | Load audio tower for audio parts |
| `--max-inputs N` | `32` | Max inputs per request (`1..256`) |
| `--max-pending N` | `8` | Active + queued requests (`1..256`; overflow returns 503) |
| `--max-batch-tokens N` | `8192` | Per-input token limit and scratch size (`3..8192`, including BOS/EOS) |
| `--max-body-total-bytes N` | `1073741824` | Combined request bodies and prepared media (exhaustion returns 503) |

Requests run sequentially; short inputs within a request pack into shared masked
encoder forwards (and images/video frames share vision forwards). Disconnects
cancel at layer boundaries. Exposes `/v1/embeddings`, `/health`, `/metrics`
(`gewell:embedding_*`), and `/v1/models`.

## Single-request sampling

Place before `generate` or `caption`:

| Option | Default | Values |
|---|---|---|
| `--temperature T` | `0` | Nonnegative float |
| `--top-p P` | `1` | `0..1` |
| `--top-k K` | `0` | `0..262144` (`0` = full vocabulary) |
| `--seed S` | random | Unsigned 64-bit integer |

`temperature == 0`, `top_p == 0`, or `top_k == 1` selects greedy decoding
(lowest token ID breaks ties).

## `text-codec`

Reads JSONL on stdin and writes one JSON result per line. Operations: `encode`,
`decode`, `completion`, `chat`, `chat_decode`.

```bash
build/gewell text-codec MODEL_DIR <<'JSONL'
{"operation":"encode","text":"Hello"}
{"operation":"chat","messages":[{"role":"user","content":"Hello"}]}
{"operation":"decode","tokens":[2,105]}
JSONL
```

Exits nonzero if any line failed.

## Diagnostics (`--qdq-mask`)

`--qdq-mask PATH` applies in-place weight quantize/dequantize masks on GPU BF16
storage without modifying the artifact (useful for precision sensitivity checks;
not supported on G32). Place it after leading execution options on
`generate`/`generate-batch`/`replay-rollout`, or after the command on
`serve-http`/`run-jobs`.

Rules are `LAYER PROJECTION RECIPE` (31B: `0..59`; 26B: `0..29`, plus optional
fourth field `0..127` or `*` for `expert_gate_proj`, `expert_up_proj`,
`expert_down_proj`):

```text
* gate_proj fp8
0 expert_gate_proj nvfp4 0
29 expert_down_proj fp8 127
```

`fp8` and `nvfp4` apply QDQ in BF16; `fp8_w8a8` and `nvfp4_w4a4` assert matching
native packed storage.
