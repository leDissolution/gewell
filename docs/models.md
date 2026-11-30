# Model bundles and conversion

## EmbeddingGemma 2

A pre-extracted BF16 bundle with all three towers (text, vision, audio) is
available at [LeDissolution/EmbeddingGemma-2-Gewell](https://huggingface.co/LeDissolution/EmbeddingGemma-2-Gewell):

```bash
hf download LeDissolution/EmbeddingGemma-2-Gewell --local-dir EMBEDDING_DIR
build/gewell serve-embeddings EMBEDDING_DIR --vision --audio
```

Omit `--vision` or `--audio` to leave those towers unloaded. To extract from a
Hugging Face snapshot (including fine-tunes):

```bash
python3 tools/extract_embeddinggemma2.py --snapshot SOURCE_DIR \
  --vision --audio --output EMBEDDING_DIR
```

Omit `--vision` or `--audio` during extraction if you don't need them. Text
supports up to 8192 tokens (including BOS/EOS) and `128`/`256`/`512`/`768`
dimensions; supply task prefixes explicitly. Token embeddings stay in host RAM.
Explicit GPU allocations at 8192-token capacity (excluding CUDA/cuBLAS/cuDNN
overhead):

| Loaded towers | Weights | Scratch |
|---|---:|---:|
| Text only | 262 MiB | 160 MiB |
| Text + vision | 582 MiB | 170 MiB |
| Text + vision + audio | 1,167 MiB | 981 MiB |

---

## Gemma 4 generation bundles

A serving bundle is a directory with three files:

```text
model-directory/
  manifest.json
  weights.gwt
  tokenizer.json
```

All precisions use `weights.gwt`; the binary header and per-tensor metadata
identify the format. Startup validates structure and hashes, and
`gewell verify WEIGHT_FILE` scans the full payload and padding. Fine-tunes and
repacked checkpoints work as long as tensor names, shapes, and dtypes match.

`tokenizer.json` supplies vocabulary and BPE merges. Chat rendering, model
geometry, and generation defaults live in the runtime.

### Download a prepared bundle

```bash
hf download organization/model-bundle --local-dir /path/to/model-bundle
```

Once downloaded, serving runs completely offline.

### Convert safetensors (BF16 / FP8 / NVFP4)

`tools/convert.py` requires Python 3.10+ and NumPy. It reads a Gemma 4 31B or
26B A4B safetensors directory or single file (`--snapshot`), or an existing
`.gwt` file (`--artifact`). Supported source dtypes are BF16, FP16, FP32, E4M3
FP8, and packed NVFP4.

```bash
python3 tools/convert.py --snapshot "$SOURCE_DIR" --plan
python3 tools/convert.py --snapshot "$SOURCE_DIR" --output "$MODEL_DIR"
build/gewell verify "$MODEL_DIR/weights.gwt"
```

Pass `--serving-snapshot DIR` if `tokenizer.json` is stored separately.
Conversion streams one tensor at a time and refuses to overwrite existing output.
BF16 text weights are ~57.2 GiB for 31B and ~47.0 GiB for 26B A4B.

#### Arbitrary-depth dense 31B layouts

`gemma4_31b` supports any layer count and local/global pattern matching the
31B block geometry (5376 hidden, 21504 MLP)—including upscales like
Spectre-37B's 72 layers, reordered blocks, or homogeneous local/global stacks.
MTP works on any variable dense layout with at least one local and one global
layer (binding to the final local/global KV caches); `--mtp-head` is specific
to standard 60-layer models.

#### Gemma 4 26B A4B

Pass `--architecture gemma4_26b_a4b`. Supports both Google's stacked BF16
experts and per-expert checkpoints (including NVIDIA's packed NVFP4):

```bash
python3 tools/convert.py --architecture gemma4_26b_a4b \
  --snapshot /path/to/gemma4-26b-a4b --output /path/to/26b-bundle
```

Mask rules use layers `0..29` (or `*`), plain `gate_proj`/`up_proj`/`down_proj`
for the shared MLP, and `experts.*.gate_proj` or `experts.7.down_proj` for
routed experts. Each projection can be `bf16`, `fp8_w8a8`, or `nvfp4_w4a4`;
router, norms, embeddings, and tied head stay BF16. Both
`--nvfp4-activation-policy always` and `prefill` apply to 26B.

#### Precision masks (31B)

A mask file has `LAYER PROJECTION STORAGE` lines (`LAYER`: `*` or `0..59`;
`PROJECTION`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
`down_proj`; `STORAGE`: `bf16`, `fp8_w8a8`, `nvfp4_w4a4`). Later rules win, and
omitted projections keep their source format:

```text
* gate_proj nvfp4_w4a4
* up_proj fp8_w8a8
* down_proj bf16
```

```bash
python3 tools/convert.py --snapshot "$SOURCE_DIR" \
  --mask /path/to/recipe.mask --output /path/to/converted-model
```

`tools/masks/g0.mask` provides the G0 reference layout (**266 FP8 W8A8 + 144
NVFP4 W4A4**): Q/K/V in FP8 throughout; O and MLP in FP8 on layers `0-5` plus
every global layer and its preceding local layer (`10-11`, `16-17`, ...,
`58-59`), and NVFP4 elsewhere.

#### Activation calibration

For quantized FP8/NVFP4 projections, `convert.py` resolves activation
dequantization scales in order:

1. `--input-scales FILE` (JSON mapping tensor name → FP32 dequant multiplier,
   e.g. `{"layers.0.mlp.gate_proj.weight": 0.125}`).
2. Source `input_scale` when keeping the same quantization format.
3. Bundled reference calibration (`tools/default_calibration.json` for 31B,
   `tools/gemma4_26b_default_calibration.json` for 26B; derived as
   `input_amax / 448` for FP8 and `input_amax / 2688` for NVFP4). On 26B, 42
   unobserved expert projections have no default scale and need a source scale,
   override, or BF16 mask entry.

### Convrot G32 bundles (SM 8.0+ and SM 12.0)

Gemma 4 31B convrot G32 bundles (`gemma4-31b-g32-v1`, using the standard
`weights.gwt`, `manifest.json` `schema_version: 7`, and `tokenizer.json` layout)
run on **SM 8.0+** (Ampere, Ada, Hopper, etc., e.g. RTX 3090/4090, A100, H100)
and **SM 12.0** (Blackwell). They
apply H256 Hadamard rotation with group-32 symmetric INT4 (`uint8` group scales
+ FP32 row scales) for most projections and an untied quantized `lm_head`, keep
`k_proj`, `v_proj`, and sensitive `down_proj` layers in H256-rotated per-row
INT8, and keep embeddings/norms in BF16.

Quantize directly from a 31B BF16 safetensors snapshot (requires PyTorch and
NumPy; runs data-less MSE-fitted by default, or Block-256 GPTQ with
`--harvest-dir`):

```bash
python3 tools/quantize_g32.py --snapshot "$SOURCE_DIR" \
  --output /path/to/gemma4-31b-g32
build/gewell verify /path/to/gemma4-31b-g32/weights.gwt
```

If you already have separate G32 u8 projection and head directories,
`tools/pack_g32_artifact.py` packs them into a single `gemma4-31b-g32-v1` bundle.

### Optional assistant and vision components

Both BF16 and rotated W8 safetensors are auto-detected at load time on 31B
(26B A4B uses BF16 components):

- **MTP assistant:** pass `--assistant /path/to/model.safetensors --mtp-depth 3`.
  To pack a data-less H256-rotated W8 assistant (~460 MiB vs 896 MiB BF16):

  ```bash
  python3 tools/pack_mtp_assistant_w8.py \
    --source /path/to/bf16-assistant \
    --output /path/to/assistant-h256-w8
  ```

- **Vision tower:** extract BF16 vision weights with `tools/extract_vision.py`,
  and optionally quantize to data-less H128/H256 W8 (~575 MiB vs 1,098 MiB BF16):

  ```bash
  python3 tools/extract_vision.py --snapshot "$SOURCE_DIR" \
    --output /path/to/vision-bf16.safetensors
  python3 tools/pack_vision_w8.py \
    --source /path/to/vision-bf16.safetensors \
    --output /path/to/vision-h128-w8
  ```

Pass `--vision /path/to/vision.safetensors` to enable image input. Omitting
`--vision` rejects image requests; omitting `--assistant` forces `--mtp-depth 0`.
