#!/usr/bin/env python3
"""Quantize a Gemma 4 31B BF16 checkpoint into a self-contained Gewell G32 serving bundle.

Produces `gemma4-31b-g32-v1` (`weights.gwt`, `manifest.json`, `tokenizer.json`)
compatible with both SM80+ (e.g. RTX 3090) and SM120 (Blackwell):
  - All 60 `k_proj` and 50 `v_proj` layers (plus optional `--w8-down-layers`):
    H256-rotated per-row INT8 (`[-127, 127]`) + FP32 scales.
  - All 60 `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` layers (unless
    promoted via `--w8-down-layers`) and the untied `lm_head`:
    H256-rotated group-32 symmetric INT4 (`[-7, 7]`) with uint8 group scales
    and FP32 per-row scales (MSE-fitted data-less by default, or Block-256 GPTQ
    when `--harvest-dir` is supplied).
  - Token embeddings, norms, and layer scalars remain original BF16.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import bf16_artifact as bf16
from tools import manifest_v7
from tools import pack_g32_artifact as g32
from tools import safetensors_source as st_src

DEFAULT_W8_DOWN_LAYERS: tuple[int, ...] = ()

PROJECTION_ROLES = {
    bf16.Role.Q_PROJ: "q_proj",
    bf16.Role.K_PROJ: "k_proj",
    bf16.Role.V_PROJ: "v_proj",
    bf16.Role.O_PROJ: "o_proj",
    bf16.Role.GATE_PROJ: "gate_proj",
    bf16.Role.UP_PROJ: "up_proj",
    bf16.Role.DOWN_PROJ: "down_proj",
}

ROLE_TO_STREAM = {
    "q_proj": "attn_in",
    "k_proj": "attn_in",
    "v_proj": "attn_in",
    "o_proj": "o_in",
    "gate_proj": "mlp_in",
    "up_proj": "mlp_in",
    "down_proj": "down_in",
}


def pack_int4(codes: np.ndarray) -> np.ndarray:
    """Pack signed INT4 codes in [-8, 7] (shape [N, K], K even) into uint8 pairs."""
    arr = np.asarray(codes)
    if arr.ndim != 2 or arr.shape[1] % 2 != 0:
        raise ValueError(f"pack_int4 expects 2D array with even K, got {arr.shape}")
    if arr.min() < -8 or arr.max() > 7:
        raise ValueError("INT4 codes out of range [-8, 7]")
    nibbles = arr.astype(np.int16) & 0x0F
    lo = nibbles[:, 0::2]
    hi = nibbles[:, 1::2]
    return (lo | (hi << 4)).astype(np.uint8)


def staged_h256_rotate(x_bf16: torch.Tensor) -> torch.Tensor:
    """Exact 4-stage radix-4 H256 rotation in FP32 followed by BF16 rounding.

    Matches `gewell::gemma4_31b::g32::rotate_h256`.
    """
    val = x_bf16.to(torch.float32)
    orig_shape = val.shape
    if orig_shape[-1] % 256 != 0:
        raise ValueError(f"width {orig_shape[-1]} must be divisible by 256")
    stride = 1
    while stride < 256:
        src = val.reshape(-1, 4, stride)
        s0, s1, s2, s3 = src[:, 0], src[:, 1], src[:, 2], src[:, 3]
        r0 = (s0 + s1 + s2 - s3) * 0.5
        r1 = (s0 + s1 - s2 + s3) * 0.5
        r2 = (s0 - s1 + s2 + s3) * 0.5
        r3 = (-s0 + s1 + s2 + s3) * 0.5
        val = torch.stack((r0, r1, r2, r3), dim=1).reshape(orig_shape)
        stride *= 4
    return val.to(torch.bfloat16).to(torch.float32)


def quantize_w8_row_fp32(w_rot: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 [-127, 127] with FP32 scale."""
    x = w_rot.to(torch.float64)
    amax = x.abs().amax(dim=-1)
    min_f32 = float(np.nextafter(np.float32(0), np.float32(1)))
    scales_f32 = torch.where(amax > 0, (amax / 127.0).clamp(min=min_f32), torch.ones_like(amax)).to(torch.float32)
    codes = torch.clamp(torch.round(x / scales_f32.to(torch.float64).unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    return codes.cpu().numpy(), scales_f32.cpu().numpy().astype("<f4")


def fit_group_scale_fp16(w_group: torch.Tensor) -> torch.Tensor:
    """Batched MSE-fitted FP16 scale for symmetric INT4 [-7, 7]."""
    x = w_group.to(torch.float32)
    maximum = x.abs().amax(dim=-1)
    best_err = torch.full_like(maximum, float("inf"))
    best_s = torch.ones_like(maximum, dtype=torch.float16)
    best_q = torch.zeros_like(x, dtype=torch.float32)
    zero_mask = maximum == 0

    def consider(prop: torch.Tensor) -> None:
        nonlocal best_err, best_s, best_q
        s16 = torch.clamp(prop, min=2.0 ** -24, max=65504.0).to(torch.float16)
        s16 = torch.where(zero_mask, torch.ones_like(s16), s16)
        s32 = s16.to(torch.float32)
        q = torch.clamp(torch.round(x / s32.unsqueeze(-1)), -7.0, 7.0)
        err = ((x - q * s32.unsqueeze(-1)) ** 2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s16, best_s)
        best_q = torch.where(better.unsqueeze(-1), q, best_q)

    for i in range(33):
        consider((maximum / 7.0) * (1.0 - i / 64.0))
    for _ in range(4):
        num = (x * best_q).sum(dim=-1)
        den = (best_q * best_q).sum(dim=-1)
        prop = torch.where(den > 0, num / torch.clamp(den, min=1e-12), torch.ones_like(num))
        consider(prop)
    return best_s


def _cholesky_upper_inv(h_blocks: torch.Tensor, damp_perc: float = 0.01) -> torch.Tensor:
    b_count = h_blocks.shape[0]
    h = h_blocks.to(torch.float64)
    h = 0.5 * (h + h.transpose(-1, -2))
    eye = torch.eye(256, device=h.device, dtype=torch.float64).unsqueeze(0)
    diag = torch.diagonal(h, dim1=-2, dim2=-1)
    dead = diag <= 0
    if dead.any():
        h = h.clone()
        for b in range(b_count):
            if dead[b].any():
                idx = torch.nonzero(dead[b], as_tuple=False).squeeze(-1)
                h[b, idx, :] = 0.0
                h[b, :, idx] = 0.0
                h[b, idx, idx] = 1.0
        diag = torch.diagonal(h, dim1=-2, dim2=-1)

    mean_diag = diag.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-12)
    for mult in (1.0, 5.0, 20.0, 100.0):
        damp = damp_perc * mult * mean_diag
        l_mat, info = torch.linalg.cholesky_ex(h + damp * eye)
        if int(info.abs().max().item()) == 0:
            h_inv = torch.cholesky_inverse(l_mat)
            u_mat, info2 = torch.linalg.cholesky_ex(h_inv, upper=True)
            if int(info2.abs().max().item()) == 0:
                return u_mat.to(torch.float32)
    raise RuntimeError("Cholesky failed even with 100x damping")


def quantize_w4_g32_u8(
    w_rot: torch.Tensor,
    h_blocks: torch.Tensor | None = None,
    damp_perc: float = 0.01,
    act_order: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [N, K] rotated matrix into packed INT4 G32 + uint8 group scales + FP32 row scales."""
    n, k = w_rot.shape
    group = 32
    if k % 256 != 0:
        raise ValueError(f"K={k} must be divisible by 256")
    b_count = k // 256
    groups_per_block = 256 // group

    if h_blocks is None:
        w_g = w_rot.reshape(n, k // group, group)
        s16 = fit_group_scale_fp16(w_g)
        s32 = s16.to(torch.float32)
        codes_t = torch.clamp(torch.round(w_g / s32.unsqueeze(-1)), -7.0, 7.0).to(torch.int8).reshape(n, k)
        scales_f32 = s32.cpu().numpy().astype("<f4")
    else:
        w = w_rot.reshape(n, b_count, 256).permute(1, 0, 2).contiguous().clone()
        if act_order:
            s_out = fit_group_scale_fp16(w.reshape(b_count, n, groups_per_block, group))
            s_col = s_out.to(torch.float32).repeat_interleave(group, dim=-1)
            diag_h = torch.diagonal(h_blocks, dim1=-2, dim2=-1)
            perm = torch.argsort(diag_h, dim=-1, descending=True)
            inv_perm = torch.argsort(perm, dim=-1)
            idx_b = torch.arange(b_count, device=w.device)[:, None, None]
            h_p = h_blocks[idx_b, perm[:, :, None], perm[:, None, :]]
            u_mat = _cholesky_upper_inv(h_p, damp_perc=damp_perc)
            perm_exp = perm.unsqueeze(1).expand(b_count, n, 256)
            w_p = torch.gather(w, 2, perm_exp).clone()
            s_p = torch.gather(s_col, 2, perm_exp)
            q_p = torch.empty((b_count, n, 256), device=w.device, dtype=torch.int8)
            for j in range(256):
                w_col = w_p[:, :, j]
                sc = s_p[:, :, j]
                q_col = torch.clamp(torch.round(w_col / sc), -7.0, 7.0)
                q_p[:, :, j] = q_col.to(torch.int8)
                if j + 1 < 256:
                    err = (w_col - q_col * sc) / u_mat[:, j, j].unsqueeze(-1)
                    w_p[:, :, j + 1:] -= err.unsqueeze(-1) * u_mat[:, j, j + 1:].unsqueeze(1)
            q_codes = torch.gather(q_p, 2, inv_perm.unsqueeze(1).expand(b_count, n, 256))
        else:
            u_mat = _cholesky_upper_inv(h_blocks, damp_perc=damp_perc)
            q_codes = torch.empty((b_count, n, 256), device=w.device, dtype=torch.int8)
            s_out = torch.empty((b_count, n, groups_per_block), device=w.device, dtype=torch.float16)
            for g_idx in range(groups_per_block):
                c0 = g_idx * group
                c1 = c0 + group
                s_g = fit_group_scale_fp16(w[:, :, c0:c1])
                s_out[:, :, g_idx] = s_g
                s_g_f32 = s_g.to(torch.float32)
                for local_j in range(group):
                    j = c0 + local_j
                    w_col = w[:, :, j]
                    q_col = torch.clamp(torch.round(w_col / s_g_f32), -7.0, 7.0)
                    q_codes[:, :, j] = q_col.to(torch.int8)
                    if j + 1 < 256:
                        err = (w_col - q_col * s_g_f32) / u_mat[:, j, j].unsqueeze(-1)
                        w[:, :, j + 1:] -= err.unsqueeze(-1) * u_mat[:, j, j + 1:].unsqueeze(1)
        codes_t = q_codes.permute(1, 0, 2).contiguous().reshape(n, k)
        scales_f32 = s_out.permute(1, 0, 2).contiguous().reshape(n, k // group).to(torch.float32).cpu().numpy().astype("<f4")

    if not np.isfinite(scales_f32).all() or not (scales_f32 > 0).all():
        raise ValueError("invalid non-positive or non-finite G32 scales")
    packed = pack_int4(codes_t.cpu().numpy())
    row_scales = (np.maximum(scales_f32.max(axis=1), 1e-12) / 255.0).astype("<f4")
    u8_scales = np.clip(np.rint(scales_f32 / row_scales[:, None]), 0, 255).astype(np.uint8)
    return packed, u8_scales, row_scales


def _bf16_bytes_to_tensor(raw: bytes, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    words = np.frombuffer(raw, dtype=np.uint16).copy().reshape(shape)
    return torch.from_numpy(words).view(torch.bfloat16).to(device=device)


LM_HEAD_CANDIDATES: tuple[str, ...] = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.lm_head.weight",
    "model.language_model.lm_head.weight",
)


def _resolve_source_tensor_name(source: st_src.SourceFiles, spec: bf16.TensorSpec) -> str:
    if spec.source_name in source.records:
        return spec.source_name
    for candidate in (f"model.{spec.name}", spec.name):
        if candidate in source.records:
            return candidate
    return spec.source_name


def _config_declares_untied_embeddings(config_path: Path | None) -> bool:
    if config_path is None or not config_path.is_file():
        return False
    config = bf16.load_json_object(config_path)
    scopes = [config]
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        scopes.append(text_config)
    for scope in scopes:
        val = scope.get("tie_word_embeddings")
        if val is not None and not isinstance(val, bool):
            raise ValueError(f"invalid tie_word_embeddings value in {config_path}: {val!r}")
        if val is False:
            return True
    return False


def _resolve_lm_head_source_name(
    source: st_src.SourceFiles,
    embed_spec: bf16.TensorSpec,
    config_path: Path | None = None,
) -> tuple[str, bool]:
    """Resolve the source tensor for physical tensor 832 (lm_head).

    Returns `(tensor_name, is_untied)`. Uses an explicit source `lm_head` tensor
    when present, fails up front if `config.json` sets `tie_word_embeddings=false`
    without an `lm_head` tensor, and otherwise derives the head from `embed_tokens`.
    """
    found = [name for name in LM_HEAD_CANDIDATES if name in source.records]
    if len(found) > 1:
        raise ValueError(f"ambiguous source lm_head tensors: {found}")
    untied_config = _config_declares_untied_embeddings(config_path)
    if found:
        return found[0], True
    if untied_config:
        raise ValueError(
            f"{config_path} sets tie_word_embeddings=false, but no lm_head tensor "
            f"({', '.join(LM_HEAD_CANDIDATES)}) was found in source safetensors"
        )
    return _resolve_source_tensor_name(source, embed_spec), False


def _read_tensor_bf16_bytes(
    source: st_src.SourceFiles,
    tensor_name: str,
    shape: tuple[int, ...],
) -> bytes:
    weight = source.weight(tensor_name, shape)
    if weight.dtype not in ("BF16", "F16", "F32"):
        raise ValueError(f"G32 quantization requires floating-point source weights; {tensor_name} is {weight.dtype}")
    with weight.tensor.path.open("rb") as f:
        f.seek(weight.tensor.offset)
        raw = bf16._read_exact(f, weight.tensor.byte_length, tensor_name)
    if weight.dtype == "BF16":
        return raw
    dtype = np.float16 if weight.dtype == "F16" else np.float32
    arr = torch.from_numpy(np.frombuffer(raw, dtype=dtype).copy()).to(torch.bfloat16)
    return arr.view(torch.uint16).numpy().tobytes()


def _read_source_bf16_bytes(source: st_src.SourceFiles, spec: bf16.TensorSpec) -> bytes:
    tensor_name = _resolve_source_tensor_name(source, spec)
    return _read_tensor_bf16_bytes(source, tensor_name, spec.shape)


def quantize_g32_serving_directory(
    snapshot_path: Path,
    output_dir: Path,
    *,
    tokenizer_path: Path | None = None,
    harvest_dir: Path | None = None,
    w8_down_layers: set[int] | None = None,
    local_k4: bool = False,
    local_v4: bool = False,
    damp: float = 0.01,
    act_order: bool = False,
    device_name: str = "cuda:0",
    repository: str = "google/gemma-4-31B-it",
) -> Path:
    if output_dir.exists():
        raise RuntimeError(f"output directory already exists: {output_dir}")

    w8_down = set(DEFAULT_W8_DOWN_LAYERS) if w8_down_layers is None else set(w8_down_layers)
    device = torch.device(device_name)
    source = st_src.SourceFiles(snapshot_path)
    specs = bf16.expected_tensor_specs()
    if len(specs) != 832:
        raise RuntimeError(f"expected standard 60-layer Gemma 4 31B layout (832 tensors), got {len(specs)}")

    tok_src = tokenizer_path or (source.directory / "tokenizer.json")
    if not tok_src.is_file():
        raise FileNotFoundError(f"tokenizer.json not found: {tok_src}")

    config_path = source.directory / "config.json"
    lm_head_source_name, lm_head_is_untied = _resolve_lm_head_source_name(
        source, specs[0], config_path if config_path.is_file() else None
    )
    head_weight = source.weight(lm_head_source_name, specs[0].shape)
    if head_weight.dtype not in ("BF16", "F16", "F32"):
        raise ValueError(
            f"G32 quantization requires floating-point source weights; "
            f"{lm_head_source_name} is {head_weight.dtype}"
        )
    if lm_head_is_untied:
        print(f"lm_head: quantizing untied source tensor '{lm_head_source_name}'", flush=True)
    else:
        print(f"lm_head: deriving from tied '{lm_head_source_name}'", flush=True)

    config_sha = hashlib.sha256(config_path.read_bytes()).digest() if config_path.is_file() else hashlib.sha256(b"gemma4-31b").digest()
    index_sha = hashlib.sha256(source.index_path.read_bytes()).digest() if source.index_path is not None else hashlib.sha256(b"single-shard").digest()

    stream_lookup = None
    hess_mmap = None
    if harvest_dir is not None:
        hm = json.loads((harvest_dir / "manifest.json").read_text())
        if hm.get("complete") is False:
            raise RuntimeError(f"incomplete harvest directory: {harvest_dir}")
        stream_lookup = {(s["layer"], s["name"]): s for s in hm["streams"]}
        if not any(s["name"] == "head_in" for s in stream_lookup.values()):
            raise RuntimeError(f"harvest manifest is missing 'head_in' stream: {harvest_dir / 'manifest.json'}")
        hess_mmap = np.memmap(harvest_dir / "rot_hessian_256.f32", dtype="<f4", mode="r")

    physical_count = 833  # 832 text tensors + physical tensor 832 = quantized lm_head
    data_offset = bf16.align_up(bf16.HEADER_BYTES + physical_count * bf16.ENTRY_BYTES)

    output_dir.mkdir(parents=True, exist_ok=False)
    tok_dst = output_dir / "tokenizer.json"
    shutil.copyfile(tok_src, tok_dst)
    tok_sha, tok_bytes = g32.sha256_file(tok_dst)

    artifact_path = output_dir / g32.ARTIFACT_FILENAME
    entries_encoded = bytearray()
    manifest_tensors = []
    payload_digest = hashlib.sha256()
    logical_bytes = 0
    cursor = data_offset
    t0 = time.monotonic()

    def write_payload(out_f, chunks: list[bytes]) -> tuple[int, int, bytes]:
        nonlocal cursor, logical_bytes
        t_digest = hashlib.sha256()
        total = 0
        for chunk in chunks:
            out_f.write(chunk)
            t_digest.update(chunk)
            payload_digest.update(chunk)
            total += len(chunk)
        aligned = bf16.align_up(total)
        pad = aligned - total
        if pad:
            zeros = b"\0" * pad
            out_f.write(zeros)
            payload_digest.update(zeros)
        offset = cursor
        cursor += aligned
        logical_bytes += total
        return offset, total, t_digest.digest()

    with artifact_path.open("wb") as out, torch.no_grad():
        out.write(b"\0" * data_offset)

        for idx, spec in enumerate(specs):
            raw = _read_source_bf16_bytes(source, spec)
            role_name = PROJECTION_ROLES.get(spec.role)
            if role_name is None:
                storage = g32.StorageType.BF16
                offset, nbytes, sha_bytes = write_payload(out, [raw])
            else:
                is_local = (spec.layer % 6) != 5
                use_w8 = (
                    (role_name == "k_proj" and not (local_k4 and is_local))
                    or (role_name == "v_proj" and not (local_v4 and is_local))
                    or (role_name == "down_proj" and spec.layer in w8_down)
                )
                w_bf16 = _bf16_bytes_to_tensor(raw, spec.shape, device)
                w_rot = staged_h256_rotate(w_bf16)
                if use_w8:
                    storage = g32.StorageType.INT8_ROW_FP32
                    codes, scales = quantize_w8_row_fp32(w_rot)
                    offset, nbytes, sha_bytes = write_payload(out, [codes.tobytes(), scales.tobytes()])
                else:
                    storage = g32.StorageType.INT4_G32_U8
                    h_gpu = None
                    if stream_lookup is not None and hess_mmap is not None:
                        sm = stream_lookup[(spec.layer, ROLE_TO_STREAM[role_name])]
                        if sm["k"] != spec.shape[1]:
                            raise ValueError(
                                f"harvest K mismatch for layer {spec.layer} {role_name}: {sm['k']} != {spec.shape[1]}"
                            )
                        ho, nb = sm["hess_offset"], sm["blocks_256"]
                        h_np = np.array(hess_mmap[ho:ho + nb * 256 * 256]).reshape(nb, 256, 256)
                        h_gpu = torch.from_numpy(h_np).to(device=device, dtype=torch.float32)
                    packed, u8_scales, row_scales = quantize_w4_g32_u8(
                        w_rot, h_blocks=h_gpu, damp_perc=damp, act_order=act_order
                    )
                    offset, nbytes, sha_bytes = write_payload(
                        out, [packed.tobytes(), u8_scales.tobytes(), row_scales.tobytes()]
                    )

            dims = list(spec.shape) + [0] * (3 - len(spec.shape))
            entries_encoded.extend(bf16.ENTRY_STRUCT.pack(
                idx, spec.layer, int(spec.role), len(spec.shape), int(storage),
                dims[0], dims[1], dims[2], offset, nbytes, sha_bytes,
            ))
            manifest_tensors.append({
                "physical_id": idx,
                "name": spec.name,
                "layer": spec.layer,
                "role": int(spec.role),
                "storage_type": int(storage),
                "shape": list(spec.shape),
                "file_offset": offset,
                "byte_length": nbytes,
                "sha256": sha_bytes.hex(),
            })
            if idx % 100 == 0 or idx == len(specs) - 1:
                print(f"quantized {idx + 1}/{physical_count} ({cursor / (1024 ** 3):.2f} GiB, {time.monotonic() - t0:.1f}s)", flush=True)

        # Physical tensor 832: quantized H256 W4 G32 u8 lm_head (untied source
        # lm_head.weight when present, otherwise derived from embed_tokens.weight).
        embed_spec = specs[0]
        head_raw = _read_tensor_bf16_bytes(source, lm_head_source_name, embed_spec.shape)
        n_vocab, k_hidden = embed_spec.shape
        h_head = None
        if stream_lookup is not None and hess_mmap is not None:
            sm = [s for s in stream_lookup.values() if s["name"] == "head_in"][0]
            if sm["k"] != k_hidden:
                raise ValueError(f"harvest K mismatch for head_in: {sm['k']} != {k_hidden}")
            ho, nb = sm["hess_offset"], sm["blocks_256"]
            h_head = torch.from_numpy(
                np.array(hess_mmap[ho:ho + nb * 256 * 256]).reshape(nb, 256, 256)
            ).to(device=device, dtype=torch.float32)

        packed_parts: list[bytes] = []
        u8_parts: list[bytes] = []
        row_parts: list[bytes] = []
        chunk_rows = 16384
        row_bytes = k_hidden * 2
        for first in range(0, n_vocab, chunk_rows):
            cnt = min(chunk_rows, n_vocab - first)
            chunk_raw = head_raw[first * row_bytes:(first + cnt) * row_bytes]
            w_bf16 = _bf16_bytes_to_tensor(chunk_raw, (cnt, k_hidden), device)
            w_rot = staged_h256_rotate(w_bf16)
            packed, u8_scales, row_scales = quantize_w4_g32_u8(
                w_rot, h_blocks=h_head, damp_perc=damp, act_order=act_order
            )
            packed_parts.append(packed.tobytes())
            u8_parts.append(u8_scales.tobytes())
            row_parts.append(row_scales.tobytes())

        head_offset, head_bytes, head_sha = write_payload(out, packed_parts + u8_parts + row_parts)
        entries_encoded.extend(bf16.ENTRY_STRUCT.pack(
            832, -1, g32.ROLE_LM_HEAD, 2, int(g32.StorageType.INT4_G32_U8),
            n_vocab, k_hidden, 0, head_offset, head_bytes, head_sha,
        ))
        manifest_tensors.append({
            "physical_id": 832,
            "name": "lm_head",
            "layer": -1,
            "role": g32.ROLE_LM_HEAD,
            "storage_type": int(g32.StorageType.INT4_G32_U8),
            "shape": [n_vocab, k_hidden],
            "file_offset": head_offset,
            "byte_length": head_bytes,
            "sha256": head_sha.hex(),
        })

        payload_bytes = cursor - data_offset
        file_bytes = cursor
        table_sha_bytes = hashlib.sha256(entries_encoded).digest()
        payload_sha_bytes = payload_digest.digest()

        header = bytearray(bf16.HEADER_STRUCT.pack(
            g32.G32_MAGIC,
            g32.G32_FORMAT_VERSION,
            bf16.HEADER_BYTES,
            bf16.ENTRY_BYTES,
            physical_count,
            physical_count,
            0,
            bf16.ALIGNMENT,
            bf16.SCALAR_TYPE_BF16_LE,
            bf16.LAYOUT_C_ORDER,
            g32.TARGET_SM86_OR_SM120,
            bf16.HEADER_BYTES,
            data_offset,
            logical_bytes,
            payload_bytes,
            file_bytes,
            physical_count - 1,
            physical_count - 1,
            bytes(32),
            bytes(40),
            config_sha,
            index_sha,
            table_sha_bytes,
            payload_sha_bytes,
            b"\0" * 32,
        ))
        header.extend(b"\0" * (bf16.HEADER_BYTES - len(header)))
        header_sha_bytes = hashlib.sha256(header).digest()
        header[bf16.HEADER_HASH_OFFSET:bf16.HEADER_HASH_OFFSET + 32] = header_sha_bytes

        out.seek(0)
        out.write(header)
        out.write(entries_encoded)
        index_pad = data_offset - bf16.HEADER_BYTES - len(entries_encoded)
        if index_pad:
            out.write(b"\0" * index_pad)

    precision = manifest_v7.build_precision_summary(
        (t["name"], t["layer"], t["storage_type"], t["shape"]) for t in manifest_tensors
    )
    serving_manifest = manifest_v7.build_v7_manifest(
        architecture="gemma4_31b",
        format_name=g32.G32_FORMAT_NAME,
        weights_file=g32.ARTIFACT_FILENAME,
        weights_bytes=file_bytes,
        header_sha256=header_sha_bytes.hex(),
        tokenizer_bytes=tok_bytes,
        tokenizer_sha256=tok_sha,
        precision=precision,
    )
    (output_dir / "manifest.json").write_text(json.dumps(serving_manifest, indent=2) + "\n")
    print(f"wrote {output_dir} ({file_bytes / (1024 ** 3):.2f} GiB in {time.monotonic() - t0:.1f}s)", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Gemma 4 31B BF16 safetensors directory or file")
    parser.add_argument("--output", type=Path, required=True, help="New G32 serving directory to create")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Override path to tokenizer.json")
    parser.add_argument("--harvest-dir", type=Path, default=None, help="Optional Block-256 Hessian harvest directory for GPTQ")
    parser.add_argument("--w8-down-layers", type=str, default=",".join(str(i) for i in DEFAULT_W8_DOWN_LAYERS),
                        help="Optional comma-separated layer indices to keep down_proj in W8 (default: none)")
    parser.add_argument("--local-k4", action="store_true", help="Quantize local k_proj layers to W4 instead of W8")
    parser.add_argument("--local-v4", action="store_true", help="Quantize local v_proj layers to W4 instead of W8")
    parser.add_argument("--damp", type=float, default=0.01, help="GPTQ Hessian damping factor")
    parser.add_argument("--act-order", action="store_true", help="Use descending diagonal activation ordering in GPTQ")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repository", default="google/gemma-4-31B-it")
    args = parser.parse_args()

    w8_down = {int(x) for x in args.w8_down_layers.split(",") if x.strip()}
    quantize_g32_serving_directory(
        args.snapshot,
        args.output,
        tokenizer_path=args.tokenizer,
        harvest_dir=args.harvest_dir,
        w8_down_layers=w8_down,
        local_k4=args.local_k4,
        local_v4=args.local_v4,
        damp=args.damp,
        act_order=args.act_order,
        device_name=args.device,
        repository=args.repository,
    )


if __name__ == "__main__":
    main()
