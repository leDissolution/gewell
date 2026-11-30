# Offline generation

Use HTTP for chat rendering and PNG/JPEG images. The offline commands below take
pre-tokenized `.u32` files (and prepared image tensors) for batch jobs or custom
pipelines.

## Single token file (`generate`)

`PROMPT.u32` is a nonempty stream of little-endian `uint32` token IDs in
`0..262143`. Output files use the same format and exclude the prompt. Total
processed tokens must satisfy `prompt_tokens + new_tokens - 1 <= 262144`.

```bash
build/gewell generate ARTIFACT PROMPT.u32 128 OUTPUT.u32
```

`generate` defaults to greedy decoding, ignores EOS, and writes exactly
`NEW_TOKENS` IDs. Output paths must not exist. Optional `LOGITS.bf16` writes
post-softcap `[new_tokens, 262144]` BF16 rows (512 KiB/token).

## TSV batches (`generate-batch`)

```bash
build/gewell generate-batch ARTIFACT requests.tsv 4 8192 output-directory
```

Each tab-separated line has 9 fields (no header):

```text
id	prompt_file	max_new_tokens	temperature	top_p	top_k	seed	honor_eos	capture_logits
```

IDs must be unique, ≤128 chars, matching `[A-Za-z0-9_-][A-Za-z0-9_.-]*`. Relative
prompt paths resolve against the TSV directory. `honor_eos` and `capture_logits`
are `0` or `1`; when EOS stopping is enabled, the stop token is included in the
output. The output directory must not exist.

## Resident JSONL jobs (`run-jobs`)

```bash
build/gewell run-jobs ARTIFACT 4 8192 --kv-cache-cpu-mib 1024
```

Reads one JSON object per line on stdin (IDs nonempty, ≤256 UTF-8 bytes, unique
while active):

```json
{"op":"generate","id":"sample-1","prompt_path":"/tmp/prompt.u32","max_tokens":32,"temperature":0.8,"top_p":0.95,"seed":73,"honor_eos":true,"outputs":{"tokens":"/tmp/sample-1.u32"}}
{"op":"prefill","id":"warm","prompt_path":"/tmp/prompt.u32","cache":{"prompt_id":"document"},"checkpoint_offsets":[17,33]}
{"op":"finish","id":"release","prompt_id":"document"}
{"op":"stats","id":"inventory"}
{"op":"cancel","id":"sample-1"}
```

Defaults: `honor_eos: true`, `temperature: 0`, `top_p: 1`, `top_k: 0`. Output
paths must not exist; `outputs.logits` optionally writes BF16 logits. `cache`
uses the same fields as the [cache API](cache.md).

Stdout emits `offline_ready`, `offline_tokens`, and terminal `offline_result`,
`offline_cancelled`, or `offline_error` events; diagnostics go to stderr. Failed
or cancelled jobs clean up partial outputs. EOF drains active work;
`SIGINT`/`SIGTERM` cancels pending work and exits cleanly.

## Prepared images

Start `run-jobs` with `--vision VISION.safetensors` to pass `prepared_images` on
`generate` or `prefill` jobs:

```json
{"prepared_images":[{"pixel_values":"/tmp/image.pixels.f32","position_ids":"/tmp/image.positions.i32","max_soft_tokens":280}]}
```

Budgets are `70`, `140`, `280`, `560`, or `1120` soft tokens, listed in prompt
order matching each image placeholder span.

For a single image:

```bash
build/gewell --vision VISION.safetensors caption \
  ARTIFACT PROMPT.u32 PIXELS.f32 POSITIONS.i32 MAX_NEW_TOKENS OUTPUT.u32 [LOGITS.bf16]
```

`caption` stops on EOS and includes the stop token in the output.
