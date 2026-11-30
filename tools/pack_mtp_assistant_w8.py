#!/usr/bin/env python3
"""Pack a standalone H256-rotated INT8 Gemma 4 31B MTP assistant safetensors artifact.

All 22 2D linear projections except pre_projection.weight are H256-rotated along K
and symmetrically quantized per output row to signed INT8 [-127, 127] with FP32 scales.
pre_projection.weight (21 MiB) and all 25 1D norms/scalars remain original BF16.

The resulting directory is self-contained and ready to upload to HuggingFace; point
`gewell --assistant <dir>/model.safetensors` directly at it.
"""
import argparse
import hashlib
import math
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "gewell-mtp-assistant-h256-w8-v1"
SOURCE_REPO = "google/gemma-4-31B-it-assistant"
BF16_KEEP = {"pre_projection.weight"}
COPY_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_h256(device: torch.device) -> torch.Tensor:
    """Regular 256x256 Hadamard matching gewell::gemma4_31b::g32::rotate_h256."""
    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    ) * 0.5
    h16 = torch.kron(h4, h4)
    return torch.kron(h16, h16)


def staged_h256_rotate(w: torch.Tensor, h4: torch.Tensor) -> torch.Tensor:
    """Exact 4-stage radix-4 H256 rotation in FP32 followed by BF16 rounding."""
    n, k = w.shape
    assert k % 256 == 0, f"width {k} must be divisible by 256"
    x = w.float().view(n, k // 256, 4, 4, 4, 4)
    # Stage 1: stride 1 (axis 5), Stage 2: stride 4 (axis 4),
    # Stage 3: stride 16 (axis 3), Stage 4: stride 64 (axis 2).
    x = torch.einsum("...i,ji->...j", x, h4)
    x = torch.einsum("...ab,ca->...cb", x, h4)
    x = torch.einsum("...abc,da->...dbc", x, h4)
    x = torch.einsum("...abcd,ea->...ebcd", x, h4)
    return x.reshape(n, k).to(torch.bfloat16).float()


def quantize_h256_w8_chunked(
    tensor: torch.Tensor, device: torch.device, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor, float]:
    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    ) * 0.5
    n, k = tensor.shape
    codes_out = torch.empty((n, k), dtype=torch.int8)
    scales_out = torch.empty((n,), dtype=torch.float32)
    err_sq = 0.0
    ref_sq = 0.0
    for start in range(0, n, chunk_rows):
        end = min(n, start + chunk_rows)
        chunk = tensor[start:end].to(device=device)
        rot = staged_h256_rotate(chunk, h4)
        amax = rot.abs().amax(dim=-1)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        q = (
            torch.round(rot.double() / scale.double().unsqueeze(-1))
            .clamp(-127, 127)
            .to(torch.int8)
        )
        dq = q.float() * scale.unsqueeze(-1)
        err_sq += (rot - dq).pow(2).sum().item()
        ref_sq += rot.pow(2).sum().item()
        codes_out[start:end] = q.cpu()
        scales_out[start:end] = scale.cpu()
    snr_db = -10.0 * math.log10(max(err_sq / max(ref_sq, 1e-30), 1e-30))
    return codes_out, scales_out, snr_db


def write_readme(out_dir: Path, source_sha256: str, out_bytes: int, source_repo: str = SOURCE_REPO) -> None:
    readme = f"""# Gemma 4 31B MTP Assistant — H256 Rotated INT8 (`{FORMAT}`)

Standalone quantized Multi-Token Prediction (MTP) assistant for **Gemma 4 31B IT**,
natively compatible with Gewell on both **SM86 (RTX 3090)** and **SM120 (RTX PRO 6000 / Blackwell)**.

## Format Summary

- **Format tag (`__metadata__.format`)**: `{FORMAT}`
- **Source**: `{source_repo}` (SHA256 `{source_sha256[:16]}…`)
- **Size**: `{out_bytes / (1024**2):.2f} MiB` (down from `895.54 MiB` BF16 — **−435.8 MiB VRAM**)
- **Quantization** (data-less, zero calibration/GPTQ):
  - All 22 2D linear projections (`model.embed_tokens.weight`, `post_projection.weight`, and
    all 4 layers' `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`):
    exact radix-4 H256 Hadamard rotation along `K` + symmetric per-row `I8` (`[-127, 127]`)
    with per-row `F32` scales (`<name>_scale`). Runtime uses dynamic per-token H256 + INT8 activations (W8A8).
  - `pre_projection.weight` (`[1024, 10752]`, `21.0 MiB`) and all 25 1D norms/scalars remain exact original `BF16`.

## Usage with Gewell

Just point `--assistant` at `model.safetensors`:

```bash
gewell --assistant /path/to/gemma4-31b-assistant-h256-w8-v1/model.safetensors \\
       --mtp-depth 5 ...
```
"""
    (out_dir / "README.md").write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Path to BF16 assistant snapshot dir or model.safetensors")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for HF-ready quantized assistant artifact")
    parser.add_argument("--source-repo", type=str, default=SOURCE_REPO)
    parser.add_argument("--source-revision", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    src_dir = args.source if args.source.is_dir() else args.source.parent
    src_file = args.source / "model.safetensors" if args.source.is_dir() else args.source
    if not src_file.is_file():
        raise FileNotFoundError(f"Source safetensors not found: {src_file}")

    device = torch.device(args.device)
    print(f"Hashing source: {src_file}", flush=True)
    source_sha = sha256_file(src_file)

    out_tensors: dict[str, torch.Tensor] = {}
    w8_count = 0
    bf16_count = 0
    with safe_open(str(src_file), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        if len(keys) != 48:
            raise ValueError(f"Expected 48 assistant tensors, found {len(keys)}")
        for k in keys:
            t = f.get_tensor(k)
            if t.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 source tensor {k}, got {t.dtype}")
            if t.ndim == 2 and k not in BF16_KEEP:
                codes, scales, snr_db = quantize_h256_w8_chunked(t, device)
                out_tensors[k] = codes
                out_tensors[f"{k}_scale"] = scales
                w8_count += 1
                print(f"  [W8  H256] {k:46s} {str(list(t.shape)):16s} SNR={snr_db:5.2f} dB", flush=True)
            else:
                out_tensors[k] = t.contiguous()
                bf16_count += 1
                print(f"  [BF16    ] {k:46s} {str(list(t.shape)):16s}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    out_file = args.output / "model.safetensors"
    metadata = {
        "format": FORMAT,
        "architecture": "gemma4-31b-assistant",
        "source_repository": args.source_repo,
        "source_revision": args.source_revision,
        "source_sha256": source_sha,
        "rotation": "h256",
        "quantization": "w8a8-row-fp32-bf16-pre",
    }
    tmp_file = args.output / "model.safetensors.tmp"
    save_file(out_tensors, str(tmp_file), metadata=metadata)
    tmp_file.replace(out_file)

    for fname in COPY_FILES:
        src_extra = src_dir / fname
        if src_extra.is_file():
            shutil.copy2(src_extra, args.output / fname)

    out_bytes = out_file.stat().st_size
    out_sha = sha256_file(out_file)
    write_readme(args.output, source_sha, out_bytes, args.source_repo)

    print(
        f"\nWrote {out_file} ({out_bytes / (1024**2):.2f} MiB, {w8_count} W8 + {bf16_count} BF16 + {w8_count} F32 scales)",
        flush=True,
    )
    print(f"SHA256: {out_sha}", flush=True)


if __name__ == "__main__":
    main()
