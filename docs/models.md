# Model bundles and conversion

## Prebuilt bundles

Ready-to-serve bundles are published on Hugging Face:

| Model | Format | GPU | Hugging Face repo |
|---|---|---|---|
| Gemma 4 31B IT | Convrot G32 (~18.8 GiB disk, 16.2 GiB VRAM; includes W8 vision) | SM 8.0+ / SM 12.0 | [LeDissolution/Gemma-4-31B-it-Gewell_G32](https://huggingface.co/LeDissolution/Gemma-4-31B-it-Gewell_G32) |
| Gemma 4 31B IT | G0 mixed FP8/NVFP4 (~24.2 GiB) | SM 12.0 | [LeDissolution/Gemma-4-31B-it-Gewell_G0](https://huggingface.co/LeDissolution/Gemma-4-31B-it-Gewell_G0) |
| Gemma 4 31B IT | BF16 (~57.2 GiB) | SM 12.0 | [LeDissolution/Gemma-4-31B-it-Gewell_BF16](https://huggingface.co/LeDissolution/Gemma-4-31B-it-Gewell_BF16) |
| Gemma 4 26B A4B IT | Mixed NVFP4/FP8 | SM 12.0 | [LeDissolution/Gemma-4-26B-A4B-it-Gewell_NVFP4](https://huggingface.co/LeDissolution/Gemma-4-26B-A4B-it-Gewell_NVFP4) |
| Gemma 4 26B A4B IT | BF16 (~47.0 GiB) | SM 12.0 | [LeDissolution/Gemma-4-26B-A4B-it-Gewell_BF16](https://huggingface.co/LeDissolution/Gemma-4-26B-A4B-it-Gewell_BF16) |
| Gemma 4 31B MTP assistant | Rotated W8 (~460 MiB) | SM 8.0+ / SM 12.0 | [LeDissolution/Gemma-4-31B-it-assistant-Gewell_W8](https://huggingface.co/LeDissolution/Gemma-4-31B-it-assistant-Gewell_W8) |
| Gemma 4 31B vision tower | Rotated W8 (~575 MiB) | SM 8.0+ / SM 12.0 | [LeDissolution/Gemma-4-31B-it-vision-Gewell_W8](https://huggingface.co/LeDissolution/Gemma-4-31B-it-vision-Gewell_W8) |
| EmbeddingGemma 2 | BF16 (text + vision + audio) | SM 12.0 | [LeDissolution/EmbeddingGemma-2-Gewell](https://huggingface.co/LeDissolution/EmbeddingGemma-2-Gewell) |

```bash
hf download LeDissolution/Gemma-4-31B-it-Gewell_G32 --local-dir /path/to/model-bundle
```

Once downloaded, serving runs completely offline. Every generation bundle
contains `weights.gwt`, `manifest.json`, and `tokenizer.json`; run
`build/gewell verify /path/to/model-bundle/weights.gwt` to check payload hashes.

---

## Quantize Gemma 4 31B to Convrot G32 (SM 8.0+ and SM 12.0)

Convrot G32 (`gemma4-31b-g32-v1`, ~18.84 GiB on disk / ~16.22 GiB VRAM) runs on
Ampere and newer GPUs (RTX 3090/4090, A100, H100, Blackwell). The default recipe
quantizes all 60 `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, and an
untied `lm_head` to H256-rotated group-32 INT4 (`uint8` group scales + FP32 row
scales), keeps all 60 `k_proj` and 50 `v_proj` in H256-rotated per-row INT8, and
keeps token embeddings (hosted in system RAM), norms, and layer scalars in BF16.

Requires Python 3.10+, NumPy, and PyTorch. `tools/quantize_g32.py` streams one
tensor at a time (~4.3 GiB VRAM, ~5.5 min on an RTX 3090) from any BF16/FP16/FP32
Gemma 4 31B safetensors checkpoint or fine-tune.

Download the base Block-256 GPTQ calibration harvest (2.40 GiB) and quantize:

```bash
hf download --repo-type dataset LeDissolution/Gemma-4-31B-it-Gewell_G32_Calibration \
  --local-dir /path/to/gemma4-31b-harvest

python3 tools/quantize_g32.py \
  --snapshot "$SOURCE_DIR" \
  --harvest-dir /path/to/gemma4-31b-harvest \
  --output /path/to/gemma4-31b-g32

build/gewell verify /path/to/gemma4-31b-g32/weights.gwt
```

- **Fine-tunes:** Reusing the base calibration harvest works on fine-tunes that
  keep the standard 60-layer architecture, including untied checkpoints that
  provide their own `lm_head.weight` (e.g. `tie_word_embeddings: false` /
  StyleTune), which `quantize_g32.py` automatically detects and quantizes into
  the separate `lm_head` tensor using the `head_in` calibration stream. For
  heavier fine-tunes or continued pretraining, consider bumping `--damp` from
  `0.01` to `0.02–0.05`.
- **Data-less mode:** Omit `--harvest-dir` to run data-less MSE-fitted
  quantization (lower quality on long-context and multilingual tasks).
- **Optional overrides:** Pass `--w8-down-layers 1,2,...` to keep selected
  `down_proj` layers in INT8.

---

## Convert BF16 / FP8 / NVFP4 bundles (SM 12.0)

`tools/convert.py` requires Python 3.10+ and NumPy. It converts a Gemma 4 31B or
26B A4B safetensors directory/file (`--snapshot`) or existing `.gwt`
(`--artifact`) with BF16, FP16, FP32, E4M3 FP8, or packed NVFP4 weights,
streaming one tensor at a time:

```bash
python3 tools/convert.py --snapshot "$SOURCE_DIR" --output "$MODEL_DIR"
build/gewell verify "$MODEL_DIR/weights.gwt"
```

Pass `--serving-snapshot DIR` if `tokenizer.json` lives in a separate directory.

### Precision masks (31B)

Apply a mixed-precision recipe with `--mask FILE`. Each line is
`LAYER PROJECTION STORAGE` (`LAYER`: `*` or `0..59`; `PROJECTION`: `q_proj`,
`k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; `STORAGE`:
`bf16`, `fp8_w8a8`, `nvfp4_w4a4`), with later lines overriding earlier ones:

```bash
python3 tools/convert.py --snapshot "$SOURCE_DIR" \
  --mask tools/masks/g0.mask --output /path/to/gemma4-31b-g0
```

`tools/masks/g0.mask` is the G0 reference layout (**266 FP8 W8A8 + 144 NVFP4
W4A4**): Q/K/V in FP8 throughout; O and MLP in FP8 on layers `0–5` plus every
global layer and its preceding local layer, and NVFP4 elsewhere.

For quantized FP8/NVFP4 projections, activation scales resolve in order:
`--input-scales FILE` (JSON mapping tensor name → FP32 dequant scale) → source
`input_scale` → bundled reference calibration (`tools/default_calibration.json`
for 31B, `tools/gemma4_26b_default_calibration.json` for 26B).

### Gemma 4 26B A4B

Pass `--architecture gemma4_26b_a4b` (supports both Google's stacked BF16
experts and per-expert checkpoints, including NVIDIA's packed NVFP4):

```bash
python3 tools/convert.py --architecture gemma4_26b_a4b \
  --snapshot "$SOURCE_DIR" --output /path/to/26b-bundle
```

Mask rules use layers `0..29` (or `*`), plain `gate_proj`/`up_proj`/`down_proj`
for the shared MLP, and `experts.*.gate_proj` or `experts.7.down_proj` for
routed experts; router, norms, embeddings, and tied head stay BF16.

### Arbitrary-depth dense 31B layouts

`gemma4_31b` supports any layer count and local/global pattern matching the 31B
block geometry (5376 hidden, 21504 MLP)—including upscales such as 72-layer
checkpoints or reordered stacks. MTP works on any dense layout with at least one
local and one global layer.

---

## Optional assistant and vision components

Both BF16 and rotated W8 safetensors are auto-detected at load time on 31B (26B
A4B uses BF16 components). Prebuilt W8 packages are listed in the table above
(`LeDissolution/Gemma-4-31B-it-Gewell_G32` already bundles `vision.safetensors`).

To build them yourself from BF16 checkpoints:

```bash
# Rotated W8 MTP assistant (~460 MiB vs 896 MiB BF16)
python3 tools/pack_mtp_assistant_w8.py \
  --source /path/to/bf16-assistant --output /path/to/assistant-h256-w8

# Vision tower (BF16 ~1,098 MiB, optional rotated W8 ~575 MiB)
python3 tools/extract_vision.py --snapshot "$SOURCE_DIR" \
  --output /path/to/vision-bf16.safetensors
python3 tools/pack_vision_w8.py \
  --source /path/to/vision-bf16.safetensors --output /path/to/vision-h128-w8
```

Pass `--assistant /path/to/model.safetensors --mtp-depth 3` and/or
`--vision /path/to/vision.safetensors` when launching `serve-http`.

---

## EmbeddingGemma 2

Download the pre-extracted BF16 bundle (text, vision, and audio towers):

```bash
hf download LeDissolution/EmbeddingGemma-2-Gewell --local-dir EMBEDDING_DIR
build/gewell serve-embeddings EMBEDDING_DIR --vision --audio
```

To extract from a Hugging Face snapshot (including fine-tunes), omitting
`--vision` or `--audio` for towers you don't need:

```bash
python3 tools/extract_embeddinggemma2.py --snapshot SOURCE_DIR \
  --vision --audio --output EMBEDDING_DIR
```

Text supports up to 8192 tokens and `128`/`256`/`512`/`768` dimensions (supply
task prefixes explicitly; token embeddings stay in host RAM). Explicit GPU
allocations at 8192-token capacity (excluding CUDA/cuBLAS/cuDNN overhead):

| Loaded towers | Weights | Scratch |
|---|---:|---:|
| Text only | 262 MiB | 160 MiB |
| Text + vision | 582 MiB | 170 MiB |
| Text + vision + audio | 1,167 MiB | 981 MiB |
