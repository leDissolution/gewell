"""Unit tests for public convrot G32, W8 MTP assistant, and W8 vision quantizers."""
from __future__ import annotations

import numpy as np
import pytest


def test_pack_int4_wire_format_and_bounds():
    torch = pytest.importorskip("torch")
    from tools.quantize_g32 import pack_int4

    values = np.arange(-8, 8, dtype=np.int8).reshape(2, 8)
    expected = np.array([[0x98, 0xBA, 0xDC, 0xFE], [0x10, 0x32, 0x54, 0x76]], dtype=np.uint8)
    np.testing.assert_array_equal(pack_int4(values), expected)

    with pytest.raises(ValueError, match="out of range"):
        pack_int4(np.array([[8, 0]], dtype=np.int16))
    with pytest.raises(ValueError, match="even K"):
        pack_int4(np.array([[1, 2, 3]], dtype=np.int8))


def test_h256_rotation_matches_mtp_packer_and_preserves_norm():
    torch = pytest.importorskip("torch")
    from tools.pack_mtp_assistant_w8 import build_h256, staged_h256_rotate as mtp_rotate
    from tools.quantize_g32 import staged_h256_rotate as g32_rotate

    gen = torch.Generator().manual_seed(123)
    w = torch.randn((4, 512), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
    ) * 0.5

    r_g32 = g32_rotate(w)
    r_mtp = mtp_rotate(w, h4)
    torch.testing.assert_close(r_g32, r_mtp, atol=0.0, rtol=0.0)

    # Dense H256 matrix multiplication should match staged radix-4 rotation.
    h256 = build_h256(torch.device("cpu"))
    r_ref = (w.float().reshape(4, 2, 256) @ h256.T).reshape(4, 512).to(torch.bfloat16).float()
    torch.testing.assert_close(r_g32, r_ref, atol=1e-2, rtol=1e-2)


def test_w8_and_w4_g32_u8_mse_and_gptq_quantization():
    torch = pytest.importorskip("torch")
    from tools.quantize_g32 import (
        quantize_w4_g32_u8,
        quantize_w8_row_fp32,
        staged_h256_rotate,
    )

    gen = torch.Generator().manual_seed(7)
    w = torch.randn((8, 512), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w_rot = staged_h256_rotate(w)

    # W8 per-row quantization
    codes8, scales8 = quantize_w8_row_fp32(w_rot)
    assert codes8.shape == (8, 512) and codes8.dtype == np.int8
    assert scales8.shape == (8,) and scales8.dtype == np.float32
    dq8 = codes8.astype(np.float32) * scales8[:, None]
    rel_err8 = np.linalg.norm(w_rot.numpy() - dq8) / np.linalg.norm(w_rot.numpy())
    assert rel_err8 < 0.02

    # W4 G32 u8 data-less MSE-fitted
    packed, u8_scales, row_scales = quantize_w4_g32_u8(w_rot)
    assert packed.shape == (8, 256) and packed.dtype == np.uint8
    assert u8_scales.shape == (8, 16) and u8_scales.dtype == np.uint8
    assert row_scales.shape == (8,) and row_scales.dtype == np.float32
    assert np.all(row_scales > 0)

    # W4 G32 u8 with Block-256 GPTQ (both standard and act_order)
    x = torch.randn((64, 2, 256), generator=gen, dtype=torch.float32)
    h_blocks = torch.einsum("nbi,nbj->bij", x, x)
    for act_order in (False, True):
        p_g, u_g, r_g = quantize_w4_g32_u8(w_rot, h_blocks=h_blocks, act_order=act_order)
        assert p_g.shape == (8, 256)
        assert u_g.shape == (8, 16)
        assert r_g.shape == (8,) and np.all(np.isfinite(r_g)) and np.all(r_g > 0)


def test_mtp_and_vision_w8_packers_snr():
    torch = pytest.importorskip("torch")
    from tools.pack_mtp_assistant_w8 import quantize_h256_w8_chunked
    from tools.pack_vision_w8 import (
        MLP_K,
        MLP_K_PAD,
        make_h2,
        make_h4,
        quantize_rows_i8,
        staged_h128_rotate,
        staged_h256_rotate_padded,
    )

    device = torch.device("cpu")
    gen = torch.Generator().manual_seed(99)

    w_mtp = torch.randn((16, 512), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    codes, scales, snr = quantize_h256_w8_chunked(w_mtp, device, chunk_rows=8)
    assert codes.shape == (16, 512) and codes.dtype == torch.int8
    assert scales.shape == (16,) and scales.dtype == torch.float32
    assert snr > 35.0

    h4 = make_h4(device)
    h2 = make_h2(device)
    w_vis_128 = torch.randn((8, 1152), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    rot_128 = staged_h128_rotate(w_vis_128, h4, h2)
    c128, s128, snr128 = quantize_rows_i8(rot_128)
    assert c128.shape == (8, 1152) and s128.shape == (8,)
    assert snr128 > 35.0

    w_vis_mlp = torch.randn((8, MLP_K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    rot_mlp = staged_h256_rotate_padded(w_vis_mlp, h4)
    assert rot_mlp.shape == (8, MLP_K_PAD)
    c_mlp, s_mlp, snr_mlp = quantize_rows_i8(rot_mlp)
    assert c_mlp.shape == (8, MLP_K_PAD) and s_mlp.shape == (8,)
    assert snr_mlp > 35.0


def test_manifest_v7_precision_summary_and_schema():
    from tools import manifest_v7

    assert manifest_v7.compress_layer_ranges([0, 1, 2, 4, 6, 7, 9]) == "0-2,4,6-7,9"
    tensors = [
        ("embed_tokens.weight", -1, 0, [262144, 5376]),
        ("layers.0.input_layernorm.weight", 0, 0, [5376]),
        ("layers.0.layer_scalar", 0, 0, [1]),
        ("layers.0.self_attn.q_proj.weight", 0, 3, [8192, 5376]),
        ("layers.1.self_attn.q_proj.weight", 1, 3, [8192, 5376]),
        ("layers.0.self_attn.k_proj.weight", 0, 4, [4096, 5376]),
        ("layers.5.self_attn.k_proj.weight", 5, 4, [2048, 5376]),
        ("lm_head", -1, 3, [262144, 5376]),
    ]
    precision = manifest_v7.build_precision_summary(tensors)
    assert precision["bf16"]["embed_tokens"] == {"shape": [262144, 5376]}
    assert precision["bf16"]["norms_and_scalars"] == {"count": 2}
    assert precision["int4_g32_u8"]["q_proj"] == {"layers": "0-1", "count": 2, "shape": [8192, 5376]}
    assert precision["int4_g32_u8"]["lm_head"] == {"shape": [262144, 5376]}
    assert precision["int8_row_fp32"]["k_proj"] == {
        "layers": "0,5",
        "count": 2,
        "shapes": [[4096, 5376], [2048, 5376]],
    }

    doc = manifest_v7.build_v7_manifest(
        architecture="gemma4_31b",
        format_name="gemma4-31b-g32-v1",
        weights_file="weights.gwt",
        weights_bytes=1234,
        header_sha256="a" * 64,
        tokenizer_bytes=567,
        tokenizer_sha256="b" * 64,
        precision=precision,
    )
    assert set(doc) == {"schema_version", "architecture", "format", "weights", "tokenizer", "precision"}
    assert doc["schema_version"] == 7
    assert doc["weights"]["file"] == "weights.gwt"


def test_g32_defaults_and_source_name_resolution(tmp_path):
    pytest.importorskip("torch")
    import json
    import struct
    from tools import bf16_artifact as bf16
    from tools import quantize_g32
    from tools import safetensors_source as st_src

    assert quantize_g32.DEFAULT_W8_DOWN_LAYERS == ()

    # Verify _read_source_bf16_bytes resolves spec.source_name (model.language_model.*)
    # as well as text-only model.* checkpoints.
    spec = bf16.TensorSpec(
        physical_id=831,
        layer=-1,
        role=bf16.Role.FINAL_NORM,
        name="norm.weight",
        source_name="model.language_model.norm.weight",
        shape=(4,),
    )
    payload = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype="<u2").tobytes()
    for key in ("model.language_model.norm.weight", "model.norm.weight"):
        shard = tmp_path / f"{key.replace('.', '_')}.safetensors"
        header = json.dumps({
            key: {"dtype": "BF16", "shape": [4], "data_offsets": [0, len(payload)]},
        }).encode()
        shard.write_bytes(struct.pack("<Q", len(header)) + header + payload)
        src = st_src.SourceFiles(shard)
        assert quantize_g32._read_source_bf16_bytes(src, spec) == payload

