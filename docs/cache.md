# Prefix caching and KV memory

Gewell automatically reuses matching prefixes across requests within a running
server. Each request still sends its full input and uses its own sampling
settings.

Three independent concepts govern caching: **matching** (content-based),
**retention** (`prompt_id` and `priority`), and **tiering** (GPU vs optional CPU
spill). `prompt_id` controls ownership/release—it never partitions sharing or
pins a GPU slot.

| Goal | What to send |
|---|---|
| Default automatic reuse and retention | Omit `cache`, or `"cache":{"mode":"auto"}` |
| Reuse existing prefixes without retaining new state | `"cache":{"mode":"reuse_only"}` |
| Attach a releasable retention owner | `"cache":{"prompt_id":"document"}` |
| Warm a prefix without generating tokens | `POST /v1/cache/prefill` (optional `cache.prompt_id`) |
| Release an owner's retained state | `POST /v1/cache/finish` with top-level `prompt_id` |
| Generate final answer and release owner | `"cache":{"prompt_id":"document","finished":true}` |

The cache is in-memory per process (no disk or cross-server persistence).

## How matching works

After rendering chat and tokenizing, the scheduler matches the token stream (and
ordered prepared-image hashes) against retained checkpoints and in-flight shared
prefill:

```mermaid
flowchart TD
    Input["Full request input"] --> Prepare["Render, tokenize, identify images"]
    Prepare --> Match["Find a usable matching prefix"]
    Match --> Retained["Restore a retained checkpoint"]
    Match --> Shared["Join unfinished shared prefix work"]
    Match --> Cold["No usable prefix: start at zero"]
    Retained --> Remaining["Compute remaining input"]
    Shared --> Remaining
    Cold --> Remaining
    Remaining --> Operation{"Operation"}
    Operation -->|generation| Decode["Sample and decode with this request's settings"]
    Operation -->|prefill| Endpoint["Retain exact input endpoint and return"]
    Remaining -.-> Retention["Retain selected checkpoints if allowed"]
    Decode -.-> Retention
```

Matching starts at token 0. Changing any early token, template option, tool
definition, or image invalidates the suffix. Among fitting checkpoints, the
scheduler picks the longest match (breaking ties in favor of GPU residency).
Sampling settings (`temperature`, `seed`) never affect matching.

## What a checkpoint contains

A checkpoint captures everything needed to resume at an exact processed-token
boundary:

| Component | Purpose |
|---|---|
| Prefix-index entry | Token/image history identity |
| Global KV page refs | 256-token compact global pages (shared across branches, copy-on-write on partial tail extension) |
| Local KV snapshot | Valid sliding window (up to 1,024 tokens) at that boundary |
| Terminal hidden vector | Feeds the output head directly on a full prompt hit |
| Retention metadata | Owners, automatic lifetime, active refs, priority |

```mermaid
flowchart LR
    A["Checkpoint at token p"] --> Pages["Shared full global KV pages"]
    A --> TailA["Partial tail page, if any"]
    A --> LocalA["Local snapshot at p"]
    A --> HiddenA["Terminal hidden vector at p"]
    B["Continuation checkpoint at q"] --> Pages
    B --> Added["Private tail and additional global pages"]
    B --> LocalB["Local snapshot at q"]
    B --> HiddenB["Terminal hidden vector at q"]
```

Because local sliding windows cannot be reconstructed backwards, resumption only
happens at a saved checkpoint boundary. On a full prompt hit, the saved terminal
hidden vector computes next-token logits directly without replaying the last
token.

## Prefill (`POST /v1/cache/prefill`)

Runs the prompt and retains its exact endpoint without generating tokens:

```bash
curl -fsS http://127.0.0.1:6311/v1/cache/prefill \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma-4-31b",
    "messages": [{"role":"user","content":"Explain how a rainbow forms."}],
    "cache": {"prompt_id":"document","priority":"high"}
  }'
```

A follow-up request can reuse it without adding new cached state:

```bash
curl -fsS http://127.0.0.1:6311/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma-4-31b",
    "messages": [{"role":"user","content":"Explain how a rainbow forms."}],
    "max_tokens": 128,
    "cache": {"mode":"reuse_only"}
  }'
```

Accepts `messages` (same chat/tool/image fields as Chat Completions) or `prompt`
(string or token-ID array), optional `model`, and `cache` (`mode:"auto"`,
`finished:false`, optional `prompt_id` and `priority`). Rejects generation
controls (`max_tokens`, `temperature`, `stream`, etc.) and top-level
`prompt_id`.

Response fields: `usage` (`prompt_tokens`, `completion_tokens: 0`,
`total_tokens`, `prompt_tokens_details.cached_tokens`), `checkpoint_tokens`,
`retained: true`, `prompt_id`.

To warm a shared prefix cleanly, warm an exact prefix of the tokenized input
(raw string concatenation or separate system-only chat renders can differ at
template/BPE boundaries). For arbitrary mid-prompt checkpoint offsets, use
[resident JSONL jobs](offline.md#resident-jsonl-jobs-run-jobs).

## Named retention and release

| `cache` field | Default | Meaning |
|---|---|---|
| `mode` | `"auto"` | `"auto"` (reuse + retain) or `"reuse_only"` |
| `prompt_id` | `null` | Owner label (nonempty UTF-8, ≤128 bytes, no NUL) |
| `priority` | `"normal"` | `"low"`, `"normal"`, or `"high"` |
| `finished` | `false` | Release this owner when the request ends |

One owner can hold multiple checkpoints/branches, and multiple owners (plus
automatic retention) can share a checkpoint:

```mermaid
flowchart LR
    A["Owner: document"] --> Shared["Shared checkpoint"]
    B["Owner: conversation"] --> Shared
    Auto["Automatic retention"] --> Shared
    A --> Exclusive["Checkpoint owned only by document"]
    Shared --> Pages["Shared global pages"]
    Exclusive --> Pages
    Exclusive --> Private["Exclusive snapshot and pages"]
```

Release an owner explicitly with `POST /v1/cache/finish` (top-level
`prompt_id`, idempotent):

```bash
curl -fsS http://127.0.0.1:6311/v1/cache/finish \
  -H 'Content-Type: application/json' \
  -d '{"prompt_id":"document"}'
```

`cache.finished: true` on a generation request suppresses new retention and
releases the owner when the request ends (even on cancellation or failure).
Operations for the same `prompt_id` execute in acceptance order. Explicitly
released state with no remaining owners is dropped from both GPU and CPU.

## `reuse_only`

`"cache":{"mode":"reuse_only"}` reuses existing checkpoints and shared prefill
but retains no new state for the request (useful for repeated sampling or
one-off branches). Cannot be combined with `prompt_id`, non-default `priority`,
or `finished: true`.

## Sharing unfinished prefixes

Overlapping requests with a common prefix share a single live prefill execution
up to their exact branch boundary, splitting text chunks cleanly (image spans
stay atomic). The last dependent inherits the live execution without copying.
Cancelling the original producer keeps surviving consumers alive.

```mermaid
flowchart TD
    A["Request A: common prefix + question A"] --> Work["One shared prefill execution"]
    B["Request B: common prefix + question B"] --> Work
    Work --> Boundary["Exact common-prefix boundary"]
    Boundary --> BranchA["Private suffix and decode for A"]
    Boundary --> BranchB["Private suffix and decode for B"]
```

## Checkpoint policy

Checkpoints are captured at:
- **Input endpoints** (retry/regenerate from the same prompt)
- **Continuation endpoints** (multi-turn conversations; boundary is `P + N - 1`
  processed tokens since the final sampled token hasn't been fed back yet)
- **Learned branches** (divergence boundaries between prompts)
- **Periodic intervals** (default every 8,192 tokens via
  `--kv-checkpoint-interval-tokens`; `0` disables; thinned to at most 8 unreused
  periodic entries per unbranched path)

Ordinary automatic full-window captures skip if another checkpoint exists within
1,024 tokens. Rejected MTP drafts stay in private staging and never enter the
cache.

## GPU/CPU tiering and eviction

```mermaid
flowchart LR
    Run["GPU execution"] -->|capture| Hot["Retained GPU checkpoint"]
    Hot -->|reuse| Run
    Hot -->|pressure and CPU space| Cold["Retained CPU checkpoint"]
    Cold -->|restore on reuse| Run
    Hot -->|eviction or final release| Drop["Reclaim unreferenced state"]
    Cold -->|eviction or final release| Drop
```

Under GPU pressure, idle checkpoints are reclaimed by first thinning redundant
unreused periodic entries, then running a priority-aware CLOCK scan (`low` →
`normal` → `high`, favoring probationary over reused entries with a soft 75%
reused target). Eligible evicted GPU checkpoints spill to CPU if
`--kv-cache-cpu-mib` has room; otherwise they are dropped.

| Flag | Default | Pays for |
|---|---|---|
| `--kv-cache-gpu-mib` | required | GPU KV pool, prefix hidden vectors, MTP staging |
| `--kv-cache-cpu-mib` | `0` | Host retained KV (`0` disables spill) |
| `--kv-cache-index-mib` | `512` | Host prefix index and page/owner metadata |
| `--kv-local-format`, `--kv-global-format` | `bf16` | `bf16` or `fp8` KV storage |

Admission reserves room for the request's worst-case horizon (`prompt +
max_tokens`), so oversized `max_tokens` reduces concurrency even if generation
stops early.

## Comparison with vLLM

| Aspect | vLLM (V1 built-in GPU APC) | Gewell |
|---|---|---|
| Reuse boundary | Full KV blocks hashed by prefix + input identity | Selected checkpoints (global pages + local snapshot + terminal hidden); can fall inside a page |
| Sliding window | Independent per-group block caching | Live local ring + saved snapshots at checkpoint boundaries |
| GPU eviction | LRU free-block queue | Thin redundant periodic entries, then priority-aware CLOCK with probationary/reused classes |
| Ownership | `cache_salt` partitions sharing | `prompt_id` adds releasable ownership without partitioning sharing; explicit `prefill`/`reuse_only`/`finish` |

## Inspecting cache behavior

- `usage.prompt_tokens_details.cached_tokens`: tokens supplied by retained
  checkpoints plus shared in-flight prefill (bounded by `prompt_tokens`).
- `GET /v1/cache/stats`: aggregate GPU/CPU/index capacity, occupancy,
  checkpoints, executions, and COW count.
- `GET /v1/cache/index`: per-checkpoint lengths, tiers, priorities, reuse counts,
  and active executions. (`referenced_bytes` includes shared global pages, so
  use pool totals and `reclaimable_bytes` for actual occupancy.)
- `GET /metrics`: `gewell:shared_prompt_tokens_total`,
  `gewell:prefill_tokens_total`, spill/restore traffic, and `vllm:` series.
