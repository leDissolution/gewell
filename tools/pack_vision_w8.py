#!/usr/bin/env python3
"""Pack a standalone rotated INT8 Gemma 4 31B vision + projector safetensors artifact.

- 163 linear weights with K=1152 (27x q/k/v/o/gate/up + embedding_projection):
  exact radix-4/2 H128 rotation along K + symmetric per-row I8 [-127, 127] + F32 scales.
- 27 mlp.down_proj weights with K=4304:
  zero-padded to K=4352 (17*256), exact radix-4 H256 rotation + symmetric per-row I8 + F32 scales.
- patch_embedder.input_proj (1.7 MiB), position_embedding_table (45 MiB), std_bias/std_scale,
  and all 162 layer norms remain exact original BF16.

Point `gewell --vision <dir>/model.safetensors` directly at the baked file.
"""
import argparse
import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "gewell-vision-h128-w8-v1"
BF16_KEEP = {"model.vision_tower.patch_embedder.input_proj.weight"}
MLP_K = 4304
MLP_K_PAD = 4352


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_h4(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    ) * 0.5


def make_h2(device: torch.device) -> torch.Tensor:
    s = 0.70710678118654752440
    return torch.tensor([[s, s], [s, -s]], dtype=torch.float32, device=device)


def staged_h128_rotate(w: torch.Tensor, h4: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    assert k % 128 == 0
    x = w.float().view(n, k // 128, 2, 4, 4, 4)
    x = torch.einsum("...i,ji->...j", x, h4)
    x = torch.einsum("...ab,ca->...cb", x, h4)
    x = torch.einsum("...abc,da->...dbc", x, h4)
    x = torch.einsum("...abcd,ea->...ebcd", x, h2)
    return x.reshape(n, k).to(torch.bfloat16).float()


def staged_h256_rotate_padded(w: torch.Tensor, h4: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    assert k == MLP_K
    x = F.pad(w.float(), (0, MLP_K_PAD - k)).view(n, MLP_K_PAD // 256, 4, 4, 4, 4)
    x = torch.einsum("...i,ji->...j", x, h4)
    x = torch.einsum("...ab,ca->...cb", x, h4)
    x = torch.einsum("...abc,da->...dbc", x, h4)
    x = torch.einsum("...abcd,ea->...ebcd", x, h4)
    return x.reshape(n, MLP_K_PAD).to(torch.bfloat16).float()


def quantize_rows_i8(rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    amax = rot.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = (
        torch.round(rot.double() / scale.double().unsqueeze(-1))
        .clamp(-127, 127)
        .to(torch.int8)
    )
    dq = q.float() * scale.unsqueeze(-1)
    err_sq = (rot - dq).pow(2).sum().item()
    ref_sq = rot.pow(2).sum().item()
    snr_db = -10.0 * math.log10(max(err_sq / max(ref_sq, 1e-30), 1e-30))
    return q.cpu(), scale.cpu(), snr_db


def write_readme(out_dir: Path, source_sha: str, out_bytes: int) -> None:
    readme = f"""# Gemma 4 31B Vision Tower + Projector — Rotated INT8 (`{FORMAT}`)

Standalone quantized vision encoder + multimodal projector for **Gemma 4 31B IT**,
natively compatible with Gewell on both **SM86 (RTX 3090)** and **SM120 (RTX PRO 6000 / Blackwell)**.

## Format Summary

- **Format tag (`__metadata__.format`)**: `{FORMAT}`
- **Source SHA256**: `{source_sha[:16]}…`
- **Size**: `{out_bytes / (1024**2):.2f} MiB` (down from `1,098.14 MiB` BF16 — **−522.8 MiB VRAM**)
- **Quantization** (data-less, zero calibration/GPTQ):
  - 163 linear weights with `K = 1152` (27× `q/k/v/o/gate/up_proj` + `embedding_projection`):
    radix-4/2 H128 rotation along `K` + symmetric per-row `I8` (`[-127, 127]`) + `F32` `<name>_scale`.
  - 27 `mlp.down_proj` weights (`K = 4304`):
    zero-padded to `K = 4352` (`17 × 256`), radix-4 H256 rotation + symmetric per-row `I8` + `F32` `<name>_scale`.
  - `patch_embedder.input_proj.weight` (`1.7 MiB`), `position_embedding_table` (`45.0 MiB`),
    `std_bias`, `std_scale`, and all 162 layer norms remain exact original `BF16`.

## Usage with Gewell

Just point `--vision` at `model.safetensors`:

```bash
gewell --vision /path/to/gemma4-31b-vision-h128-w8-v1/model.safetensors ...
```
"""
    (out_dir / "README.md").write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Path to BF16 vision safetensors file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.source.is_file():
        raise FileNotFoundError(f"Source vision safetensors not found: {args.source}")

    device = torch.device(args.device)
    h4 = make_h4(device)
    h2 = make_h2(device)
    print(f"Hashing source: {args.source}", flush=True)
    source_sha = sha256_file(args.source)

    out_tensors: dict[str, torch.Tensor] = {}
    w8_h128 = 0
    w8_h256 = 0
    bf16_count = 0
    min_snr = 1e9
    with safe_open(str(args.source), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        if len(keys) != 356:
            raise ValueError(f"Expected 356 vision tensors, found {len(keys)}")
        for k in keys:
            t = f.get_tensor(k)
            if t.dtype != torch.bfloat16:
                raise ValueError(f"Expected BF16 source tensor {k}, got {t.dtype}")
            if t.ndim == 2 and k not in BF16_KEEP:
                tg = t.to(device=device)
                if t.shape[1] == MLP_K:
                    rot = staged_h256_rotate_padded(tg, h4)
                    w8_h256 += 1
                else:
                    rot = staged_h128_rotate(tg, h4, h2)
                    w8_h128 += 1
                codes, scales, snr_db = quantize_rows_i8(rot)
                min_snr = min(min_snr, snr_db)
                out_tensors[k] = codes
                out_tensors[f"{k}_scale"] = scales
            else:
                out_tensors[k] = t.contiguous()
                bf16_count += 1

    args.output.mkdir(parents=True, exist_ok=True)
    out_file = args.output / "model.safetensors"
    metadata = {
        "format": FORMAT,
        "architecture": "gemma4-31b-vision",
        "source_sha256": source_sha,
        "rotation": "h128-k1152-h256-k4352pad",
        "quantization": "w8a8-row-fp32-bf16-patch-pos",
    }
    tmp_file = args.output / "model.safetensors.tmp"
    save_file(out_tensors, str(tmp_file), metadata=metadata)
    tmp_file.replace(out_file)

    out_bytes = out_file.stat().st_size
    out_sha = sha256_file(out_file)
    write_readme(args.output, source_sha, out_bytes)
    print(
        f"Wrote {out_file} ({out_bytes / (1024**2):.2f} MiB; "
        f"{w8_h128} H128-W8 + {w8_h256} H256-W8 + {bf16_count} BF16 + {w8_h128 + w8_h256} F32 scales; "
        f"min SNR={min_snr:.2f} dB)",
        flush=True,
    )
    print(f"SHA256: {out_sha}", flush=True)


if __name__ == "__main__":
    main()
